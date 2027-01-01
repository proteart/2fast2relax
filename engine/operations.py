from __future__ import annotations

import math
import re
from collections.abc import Iterable

import numpy as np
from pyrosetta import rosetta
from pyrosetta.rosetta.core.chemical import VariantType
from pyrosetta.rosetta.core.conformation import Residue, disulfide_bonds
from pyrosetta.rosetta.core.pose import Pose, pdbslice, remove_variant_type_from_pose_residue
from pyrosetta.rosetta.protocols.moves import DsspMover
from pyrosetta.rosetta.protocols.rigid import RigidBodyPerturbMover
from pyrosetta.rosetta.utility import (
    vector1_std_pair_unsigned_long_unsigned_long_t,
    vector1_unsigned_long,
)

from core.cli import parse_chain_group
from core.console import print_warn
from core.constants import (
    INTERFACE_ANALYSIS_CUTOFF,
    INTERFACE_DISTANCE_CUTOFF,
    METAL_COORDINATION_CUTOFF,
    METAL_DONOR_ELEMENTS,
    NATIVE_PTM_RESIDUES,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
)
from engine.constraints import collect_interface_residues
from engine.primitives import (
    _parse_site_fields,
    is_chromophore,
    is_ligand,
    is_metal,
    is_water,
)


def is_ptm(res: Residue) -> bool:
    """Return True if residue is a protein residue carrying a native side-chain PTM patch."""
    if res.is_virtual_residue() or not res.is_protein() or is_chromophore(res):
        return False
    variants = {v.upper() for v in res.type().properties().get_list_of_variants()}
    non_term = {v for v in variants if "TERM" not in v and "LOWER" not in v and "UPPER" not in v}
    if res.name3().strip().upper() in NATIVE_PTM_RESIDUES:
        return True
    return any(
        kw in v
        for v in non_term
        for kw in ("PHOSPHO", "ACETYL", "METHYL", "HYDROXYL", "CARBOXYL", "SULFAT")
    )


def get_residue_sets(pose: Pose) -> dict[str, set[int]]:
    """Partition pose residue indices by molecular class for protocol-level selection."""
    sets: dict[str, set[int]] = {
        "all": set(),
        "protein": set(),
        "chromophore": set(),
        "nucleic": set(),
        "dna": set(),
        "rna": set(),
        "polymer": set(),
        "ligand": set(),
        "metal": set(),
        "water": set(),
        "virtual": set(),
    }

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        sets["all"].add(i)
        if res.is_virtual_residue():
            sets["virtual"].add(i)
        elif is_water(res):
            sets["water"].add(i)
        elif is_metal(res):
            sets["metal"].add(i)
        elif is_chromophore(res):
            sets["chromophore"].add(i)
            if res.is_polymer():
                sets["polymer"].add(i)
        elif is_ligand(res):
            sets["ligand"].add(i)
        else:
            if res.is_polymer():
                sets["polymer"].add(i)
            if res.is_protein():
                sets["protein"].add(i)
            elif res.is_DNA():
                sets["nucleic"].add(i)
                sets["dna"].add(i)
            elif res.is_RNA():
                sets["nucleic"].add(i)
                sets["rna"].add(i)

    return sets


def get_residues_by_chain(
    pose: Pose,
    chain_ids: Iterable[str],
    *,
    exclude_waters: bool = True,
) -> set[int]:
    """Select all non-virtual residue indices belonging to the given PDB chain ID(s)."""
    target_chains = set(chain_ids)
    pdb_info = pose.pdb_info()
    return {
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue()
        and (not exclude_waters or not is_water(pose.residue(i)))
        and (pdb_info.chain(i) if pdb_info is not None else str(pose.chain(i))) in target_chains
    }


def _select_residues_within_cutoff_vec(
    pose: Pose,
    target_indices: list[int],
    candidate_indices: list[int],
    distance_cutoff: float,
) -> set[int]:
    """Vectorized heavy-atom cutoff selection using neighbor-sphere prefiltering and NumPy."""
    if not target_indices or not candidate_indices:
        return set()

    t_nbr = np.empty((len(target_indices), 3), dtype=np.float64)
    t_rad = np.empty(len(target_indices), dtype=np.float64)
    for idx, r_idx in enumerate(target_indices):
        res = pose.residue(r_idx)
        v = res.nbr_atom_xyz()
        t_nbr[idx, 0] = v.x
        t_nbr[idx, 1] = v.y
        t_nbr[idx, 2] = v.z
        t_rad[idx] = res.nbr_radius()

    c_nbr = np.empty((len(candidate_indices), 3), dtype=np.float64)
    c_rad = np.empty(len(candidate_indices), dtype=np.float64)
    for idx, r_idx in enumerate(candidate_indices):
        res = pose.residue(r_idx)
        v = res.nbr_atom_xyz()
        c_nbr[idx, 0] = v.x
        c_nbr[idx, 1] = v.y
        c_nbr[idx, 2] = v.z
        c_rad[idx] = res.nbr_radius()

    nbr_diff = t_nbr[:, None, :] - c_nbr[None, :, :]
    nbr_d2 = np.sum(nbr_diff * nbr_diff, axis=2)
    max_nbr_d = t_rad[:, None] + c_rad[None, :] + float(distance_cutoff) + 2.0
    candidate_pairs = np.argwhere(nbr_d2 <= max_nbr_d * max_nbr_d)

    cutoff_sq = float(distance_cutoff) ** 2
    heavy_cache: dict[int, np.ndarray | None] = {}

    def _get_heavy(res_idx: int) -> np.ndarray | None:
        if res_idx not in heavy_cache:
            res = pose.residue(res_idx)
            n_heavy = res.nheavyatoms()
            if n_heavy <= 0:
                heavy_cache[res_idx] = None
            else:
                coords = [[v.x, v.y, v.z] for k in range(1, n_heavy + 1) for v in (res.xyz(k),)]
                heavy_cache[res_idx] = np.asarray(coords, dtype=np.float64)
        return heavy_cache[res_idx]

    hit: set[int] = set()
    for ti, ci in candidate_pairs:
        c_res_idx = candidate_indices[ci]
        if c_res_idx in hit:
            continue
        t_res_idx = target_indices[ti]
        ha_t = _get_heavy(t_res_idx)
        ha_c = _get_heavy(c_res_idx)
        if ha_t is None or ha_c is None:
            continue
        diff = ha_t[:, None, :] - ha_c[None, :, :]
        if float(np.min(np.sum(diff * diff, axis=2))) <= cutoff_sq:
            hit.add(c_res_idx)

    return hit


def get_residues_within_cutoff(
    pose: Pose,
    target_residues: Iterable[int],
    distance_cutoff: float,
    *,
    include_targets: bool = True,
    exclude_virtual: bool = True,
    exclude_waters: bool = False,
) -> set[int]:
    """Find all residues having any heavy atom within distance_cutoff (Å) of target_residues."""
    pose.update_residue_neighbors()
    target_set = set(target_residues)
    selected: set[int] = set(target_set) if include_targets else set()
    if not target_set:
        return selected

    candidate_indices = [
        r_idx
        for r_idx in range(1, pose.total_residue() + 1)
        if r_idx not in target_set
        and not (exclude_virtual and pose.residue(r_idx).is_virtual_residue())
        and not (exclude_waters and is_water(pose.residue(r_idx)))
    ]
    selected.update(
        _select_residues_within_cutoff_vec(
            pose,
            sorted(target_set),
            candidate_indices,
            distance_cutoff,
        )
    )
    return selected


def get_jump_map(pose: Pose, virtual_root: int) -> dict[int, int]:
    """Map each FoldTree jump ID to its downstream child residue index."""
    jump_map: dict[int, int] = {}
    for j in range(1, pose.num_jump() + 1):
        edge = pose.fold_tree().jump_edge(j)
        child_res = edge.start() if edge.stop() == virtual_root else edge.stop()
        jump_map[j] = child_res
    return jump_map


def get_jump_downstream_residues(pose: Pose, virtual_root: int) -> dict[int, set[int]]:
    """Map each FoldTree jump ID to all residue indices downstream of that jump."""
    ft = pose.fold_tree()
    n_res = pose.total_residue()
    adj: dict[int, list[int]] = {r: [] for r in range(1, n_res + 1)}
    for c in range(1, pose.num_chains() + 1):
        b, e = pose.chain_begin(c), pose.chain_end(c)
        for r in range(b, e):
            if r < virtual_root and (r + 1) < virtual_root and not ft.is_cutpoint(r):
                adj[r].append(r + 1)
                adj[r + 1].append(r)

    dir_children: dict[int, list[int]] = {}
    for edge in ft.get_chemical_edges():
        dir_children.setdefault(edge.start(), []).append(edge.stop())

    for j in range(1, pose.num_jump() + 1):
        edge = ft.jump_edge(j)
        parent, child = (
            (edge.stop(), edge.start())
            if edge.stop() == virtual_root
            else (edge.start(), edge.stop())
        )
        dir_children.setdefault(parent, []).append(child)

    downstream: dict[int, set[int]] = {}
    for j in range(1, pose.num_jump() + 1):
        edge = ft.jump_edge(j)
        parent, child = (
            (edge.stop(), edge.start())
            if edge.stop() == virtual_root
            else (edge.start(), edge.stop())
        )
        visited: set[int] = {child}
        stack = [child]
        while stack:
            cur = stack.pop()
            for nb in adj.get(cur, ()):
                if nb != parent and nb != virtual_root and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
            for dc in dir_children.get(cur, ()):
                if dc != parent and dc != virtual_root and dc not in visited:
                    visited.add(dc)
                    stack.append(dc)
        downstream[j] = visited
    return downstream


def select_jumps(
    pose: Pose,
    virtual_root: int,
    target_residues: Iterable[int],
    *,
    include_downstream: bool = False,
) -> set[int]:
    """
    Return jump IDs whose child residue (or any downstream residue)
    belongs to target_residues.
    """
    targets = set(target_residues)
    if not targets:
        return set()
    if include_downstream:
        return {
            j for j, ds in get_jump_downstream_residues(pose, virtual_root).items() if ds & targets
        }
    return {j for j, child_res in get_jump_map(pose, virtual_root).items() if child_res in targets}


def get_secondary_structure(pose: Pose) -> str:
    """Assign DSSP secondary structure and return per-residue string."""
    try:
        dssp = DsspMover()
        dssp.apply(pose)
    except RuntimeError:
        pass
    return pose.secstruct()


def get_pocket_residues(
    pose: Pose,
    distance_cutoff: float = POCKET_RESIDUE_DISTANCE_CUTOFF,
    extra_target_indices: Iterable[int] | None = None,
) -> set[int]:
    """Find standard residues within distance_cutoff of ligand, metal, or chromophore."""
    pose.update_residue_neighbors()
    extra_targets = set(extra_target_indices or ())
    ligand_metal_indices: list[int] = []
    standard_indices: list[int] = []

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue
        if i in extra_targets or is_ligand(res) or is_metal(res) or is_chromophore(res):
            ligand_metal_indices.append(i)
        elif not is_water(res):
            standard_indices.append(i)

    return _select_residues_within_cutoff_vec(
        pose,
        ligand_metal_indices,
        standard_indices,
        distance_cutoff,
    )


def get_coordinating_residues(
    pose: Pose,
    distance_cutoff: float = METAL_COORDINATION_CUTOFF,
    donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
) -> set[int]:
    """Find residue indices that donate coordination bonds to metals."""
    donor_set = {el.upper() for el in donor_elements}
    coordinating_residues: set[int] = set()

    metal_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_metal(pose.residue(i))
    ]

    for m_idx in metal_indices:
        m_res = pose.residue(m_idx)
        m_xyz = m_res.xyz(1)

        for r_idx in range(1, pose.total_residue() + 1):
            if r_idx == m_idx or pose.residue(r_idx).is_virtual_residue():
                continue

            res = pose.residue(r_idx)
            if m_xyz.distance(res.nbr_atom_xyz()) > (res.nbr_radius() + distance_cutoff + 2.0):
                continue

            for atom_idx in range(1, res.nheavyatoms() + 1):
                if (
                    res.atom_type(atom_idx).element().upper() in donor_set
                    and (res.xyz(atom_idx) - m_xyz).norm() <= distance_cutoff
                ):
                    coordinating_residues.add(r_idx)
                    break

    return coordinating_residues


def delete_residues_fast(pose: Pose, residue_indices: Iterable[int]) -> int:
    """Delete 1-based residue indices in contiguous descending ranges."""
    sorted_idx = sorted(set(residue_indices), reverse=True)
    if not sorted_idx:
        return 0
    hi = lo = sorted_idx[0]
    for idx in sorted_idx[1:]:
        if idx == lo - 1:
            lo = idx
        else:
            pose.conformation().delete_residue_range_slow(lo, hi)
            hi = lo = idx
    pose.conformation().delete_residue_range_slow(lo, hi)
    return len(sorted_idx)


def _get_disulfide_pairs(pose: Pose) -> list[tuple[int, int]]:
    """Return all 1-based ``(res_i, res_j)`` disulfide bond pairs recorded on ``pose``."""
    pairs = vector1_std_pair_unsigned_long_unsigned_long_t()
    disulfide_bonds(pose.conformation(), pairs)
    return [(int(r1), int(r2)) for r1, r2 in pairs]


def _restore_disulfides(target: Pose, pairs: Iterable[tuple[int, int]]) -> None:
    """Re-link disulfide bonds on ``target`` and strip orphaned ``DISULFIDE`` variants."""
    valid_pairs = [(int(r1), int(r2)) for r1, r2 in pairs if r1 != r2]
    bonded: set[int] = set()
    for r1, r2 in valid_pairs:
        bonded.add(r1)
        bonded.add(r2)

    for r_idx in range(1, target.total_residue() + 1):
        if r_idx not in bonded and target.residue(r_idx).has_variant_type(VariantType.DISULFIDE):
            remove_variant_type_from_pose_residue(target, VariantType.DISULFIDE, r_idx)

    if valid_pairs:
        vec = vector1_std_pair_unsigned_long_unsigned_long_t()
        for r1, r2 in valid_pairs:
            vec.append((r1, r2))
        target.conformation().fix_disulfides(vec)


def extract_subpose_by_residues(pose: Pose, res_indices: Iterable[int]) -> Pose:
    """Return a sliced subpose containing the given sorted 1-based residue indices."""
    ordered = sorted({int(i) for i in res_indices})
    if not ordered:
        raise ValueError("No residue indices provided for subpose extraction.")
    orig_disulfs = _get_disulfide_pairs(pose)
    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(ordered, start=1)}
    kept_disulfs = [
        (old_to_new[r1], old_to_new[r2])
        for r1, r2 in orig_disulfs
        if r1 in old_to_new and r2 in old_to_new
    ]
    vec = vector1_unsigned_long(len(ordered))
    for k, idx in enumerate(ordered, start=1):
        vec[k] = idx
    subpose = Pose()
    pdbslice(subpose, pose, vec)
    _restore_disulfides(subpose, kept_disulfs)
    return subpose


def extract_subpose_by_chains(
    pose: Pose,
    chain_list: Iterable[str],
    *,
    exclude_waters: bool = True,
) -> Pose:
    """Return a sliced subpose containing only non-virtual residues in `chain_list`."""
    target_chains = set(chain_list)
    pdb_info = pose.pdb_info()
    res_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue()
        and (not exclude_waters or not is_water(pose.residue(i)))
        and (pdb_info.chain(i) if pdb_info is not None else str(pose.chain(i))) in target_chains
    ]
    if not res_indices:
        raise ValueError(f"No residues found for chains {sorted(target_chains)}.")
    return extract_subpose_by_residues(pose, res_indices)


def partition_interface_waters(
    pose: Pose,
    group_a: Iterable[str],
    group_b: Iterable[str],
) -> tuple[list[int], list[int]]:
    """
    Assign each water to Partner A or Partner B via FoldTree parent anchor,
    else nearest heavy atom.
    """
    res_a = get_residues_by_chain(pose, group_a)
    res_b = get_residues_by_chain(pose, group_b)
    water_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_water(pose.residue(i))
    ]
    if not water_indices:
        return [], []

    ft = pose.fold_tree()
    parent_of: dict[int, int] = {}
    for j in range(1, ft.num_jump() + 1):
        edge = ft.jump_edge(j)
        parent_of[edge.stop()] = edge.start()

    pts_a = [
        pose.residue(r).xyz(a)
        for r in res_a
        if not is_water(pose.residue(r))
        for a in range(1, pose.residue(r).nheavyatoms() + 1)
    ]
    pts_b = [
        pose.residue(r).xyz(a)
        for r in res_b
        if not is_water(pose.residue(r))
        for a in range(1, pose.residue(r).nheavyatoms() + 1)
    ]
    pts_other = [
        pose.residue(r).xyz(a)
        for r in range(1, pose.total_residue() + 1)
        if r not in res_a
        and r not in res_b
        and not pose.residue(r).is_virtual_residue()
        and not is_water(pose.residue(r))
        and not is_metal(pose.residue(r))
        for a in range(1, pose.residue(r).nheavyatoms() + 1)
    ]

    waters_a: list[int] = []
    waters_b: list[int] = []
    for w_idx in water_indices:
        parent = parent_of.get(w_idx)
        if parent in res_a:
            waters_a.append(w_idx)
            continue
        if parent in res_b:
            waters_b.append(w_idx)
            continue

        w_res = pose.residue(w_idx)
        probe = next((w_res.xyz(an) for an in ("O", "OW", "V") if w_res.has(an)), w_res.xyz(1))
        d2_a = min(((probe - p).norm_squared() for p in pts_a), default=float("inf"))
        d2_b = min(((probe - p).norm_squared() for p in pts_b), default=float("inf"))
        d2_other = min(((probe - p).norm_squared() for p in pts_other), default=float("inf"))
        if d2_other < min(d2_a, d2_b):
            continue
        if d2_a <= d2_b:
            waters_a.append(w_idx)
        else:
            waters_b.append(w_idx)

    return waters_a, waters_b


def get_group_centroid(pose: Pose, chain_ids: Iterable[str]) -> np.ndarray | None:
    """Compute heavy-atom geometric centroid for non-water residues in `chain_ids`."""
    res_indices = get_residues_by_chain(pose, chain_ids)
    coords = [
        [v.x, v.y, v.z]
        for r in res_indices
        if not is_water(pose.residue(r))
        for a in range(1, pose.residue(r).nheavyatoms() + 1)
        for v in (pose.residue(r).xyz(a),)
    ]
    if not coords:
        return None
    return np.mean(np.asarray(coords, dtype=np.float64), axis=0)


def perturb_jump(
    pose: Pose,
    jump_id: int,
    translation_amplitude: float = 0.0,
    rotation_amplitude: float = 0.0,
    *,
    n_iter: int = 1,
) -> None:
    """
    Apply center-of-mass rigid-body translation (Å) and rotation (°) jitter
    via RigidBodyPerturbMover.
    """
    if translation_amplitude <= 0.0 and rotation_amplitude <= 0.0:
        return
    mover = RigidBodyPerturbMover(
        int(jump_id),
        float(rotation_amplitude),
        float(translation_amplitude),
    )
    for _ in range(n_iter):
        mover.apply(pose)
    pose.update_residue_neighbors()


def separate_jump(
    pose: Pose,
    jump_id: int,
    group_a_chains: Iterable[str],
    group_b_chains: Iterable[str],
    distance: float,
    *,
    interface_residues: Iterable[int] | None = None,
    pull_mode: str = "svd",
) -> None:
    """
    Translate `jump_id` by `distance` Å along SVD interface normal ('svd')
    or partner COM vector ('com').
    """
    mode = pull_mode.strip().lower()
    if mode not in ("svd", "com"):
        raise ValueError(f"Invalid pull_mode={pull_mode!r}; expected 'svd' or 'com'.")

    com_a = get_group_centroid(pose, group_a_chains)
    com_b = get_group_centroid(pose, group_b_chains)
    global_vec = (com_b - com_a) if (com_a is not None and com_b is not None) else None

    direction = None
    if mode == "svd" and interface_residues is not None:
        iface_set = set(interface_residues)
        res_a = get_residues_by_chain(pose, group_a_chains) & iface_set
        res_b = get_residues_by_chain(pose, group_b_chains) & iface_set
        pts_a = [
            [v.x, v.y, v.z]
            for r in res_a
            if not is_water(pose.residue(r))
            for a in range(1, pose.residue(r).nheavyatoms() + 1)
            for v in (pose.residue(r).xyz(a),)
        ]
        pts_b = [
            [v.x, v.y, v.z]
            for r in res_b
            if not is_water(pose.residue(r))
            for a in range(1, pose.residue(r).nheavyatoms() + 1)
            for v in (pose.residue(r).xyz(a),)
        ]
        if pts_a and pts_b:
            arr_a = np.asarray(pts_a, dtype=np.float64)
            arr_b = np.asarray(pts_b, dtype=np.float64)
            iface_vec = np.mean(arr_b, axis=0) - np.mean(arr_a, axis=0)
            iface_norm = float(np.linalg.norm(iface_vec))
            if iface_norm > 1e-6:
                iface_dir = iface_vec / iface_norm
                direction = iface_dir
                all_pts = np.vstack((arr_a, arr_b))
                centered = all_pts - np.mean(all_pts, axis=0)
                if centered.shape[0] >= 3:
                    _, s, vh = np.linalg.svd(centered, full_matrices=False)
                    if s[1] > 1e-6 and (s[2] / s[1]) < 0.75:
                        normal = vh[2]
                        dot_val = float(np.dot(normal, iface_dir))
                        if abs(dot_val) >= 0.5:
                            direction = -normal if dot_val < 0.0 else normal

    if direction is None:
        if global_vec is not None and float(np.linalg.norm(global_vec)) > 1e-6:
            direction = global_vec / float(np.linalg.norm(global_vec))
        else:
            direction = np.array([1.0, 0.0, 0.0])

    world_shift = rosetta.numeric.xyzVector_double_t(
        float(direction[0] * distance),
        float(direction[1] * distance),
        float(direction[2] * distance),
    )
    up_stub = pose.conformation().upstream_jump_stub(int(jump_id))
    local_shift = up_stub.M.transposed() * world_shift

    jump = pose.jump(jump_id)
    jump.set_translation(jump.get_translation() + local_shift)
    pose.set_jump(jump_id, jump)
    pose.update_residue_neighbors()


def aggregate_group_interface_residues(
    pairwise_dict: dict[str, dict],
    group_a: Iterable[str],
    group_b: Iterable[str],
) -> list[int]:
    """
    Collect all unique interface residues between any chain in `group_a`
    and any chain in `group_b`.
    """
    agg: set[int] = set()
    for c1 in group_a:
        for c2 in group_b:
            for key in (f"interface_{c1}_{c2}", f"interface_{c2}_{c1}"):
                if key in pairwise_dict:
                    agg.update(pairwise_dict[key]["residues"])
    return sorted(agg)


def collect_group_interface_residues(
    pose: Pose,
    chain_ids: list[str],
    group_a: Iterable[str],
    group_b: Iterable[str],
    cutoff: float = INTERFACE_ANALYSIS_CUTOFF,
    *,
    require_nonempty: bool = False,
) -> tuple[dict[str, dict], list[int]]:
    """Collect pairwise interfaces and aggregated residues between `group_a` and `group_b`."""
    pairwise = collect_interface_residues(pose, chain_ids, cutoff=cutoff)
    residues = aggregate_group_interface_residues(pairwise, group_a, group_b)
    if require_nonempty and not residues:
        raise ValueError(
            f"No interface residues found between {list(group_a)} and {list(group_b)} "
            f"within {cutoff:.1f} Å."
        )
    return pairwise, residues


def build_separated_interface_dict(
    pose: Pose,
    chain_ids: list[str],
    group_a: Iterable[str],
    group_b: Iterable[str],
    *,
    cutoff: float = INTERFACE_DISTANCE_CUTOFF,
) -> dict[str, dict]:
    """Return intra-partner interface pairs (within Partner A or within Partner B only)."""
    group_a_set = set(group_a)
    group_b_set = set(group_b)
    pairwise_cstr = collect_interface_residues(pose, chain_ids, cutoff=cutoff)
    return {
        k: v
        for k, v in pairwise_cstr.items()
        if (v["chains"][0] in group_a_set and v["chains"][1] in group_a_set)
        or (v["chains"][0] in group_b_set and v["chains"][1] in group_b_set)
    }


def residue_composition(residue_indices: Iterable[int], pose: Pose) -> dict[str, int]:
    """Classify protein interface residues into hydrophobic, polar, and charged counts."""
    hydrophobic = set("AVLIMFWY")
    polar = set("STNQCGP")
    charged = set("DEKRH")
    comp = {"hydrophobic": 0, "polar": 0, "charged": 0}
    for idx in residue_indices:
        aa = pose.residue(idx).name1()
        if aa in hydrophobic:
            comp["hydrophobic"] += 1
        elif aa in polar:
            comp["polar"] += 1
        elif aa in charged:
            comp["charged"] += 1
    return comp


def get_solute_chains(pose: Pose, chain_ids: Iterable[str]) -> list[str]:
    """Return unique non-virtual, non-water chain IDs in pose chain order."""
    solute_chains: list[str] = []
    for i, cid in enumerate(chain_ids):
        c_res = pose.residue(pose.chain_begin(i + 1))
        if not c_res.is_virtual_residue() and not is_water(c_res) and cid not in solute_chains:
            solute_chains.append(cid)
    return solute_chains


def resolve_interface_chains(
    pose: Pose,
    chain_ids: Iterable[str],
    group_a: list[str] | str | None,
    group_b: list[str] | str | None,
) -> tuple[list[str], list[str]]:
    """Normalize, infer (for 2-chain poses), and validate partner chain groups."""
    parsed_a = parse_chain_group([group_a]) if isinstance(group_a, str) else list(group_a or [])
    parsed_b = parse_chain_group([group_b]) if isinstance(group_b, str) else list(group_b or [])
    parsed_a = list(dict.fromkeys(parsed_a))
    parsed_b = list(dict.fromkeys(parsed_b))
    solute_chains = get_solute_chains(pose, chain_ids)

    if not parsed_a and not parsed_b:
        if len(solute_chains) == 2:
            parsed_a, parsed_b = [solute_chains[0]], [solute_chains[1]]
        else:
            raise ValueError(
                f"Detected {len(solute_chains)} solute chains ({solute_chains}); "
                "specify --group-a and --group-b explicitly."
            )
    elif not parsed_a or not parsed_b:
        raise ValueError("Specify both --group-a and --group-b.")

    overlap = sorted(set(parsed_a) & set(parsed_b))
    if overlap:
        raise ValueError(f"Chains cannot appear in both --group-a and --group-b: {overlap}.")

    missing = [c for c in (parsed_a + parsed_b) if c not in solute_chains]
    if missing:
        raise ValueError(
            f"Requested chain(s) {missing} not found in pose "
            f"(available solute chains: {solute_chains})."
        )
    return parsed_a, parsed_b


def resolve_mobility_selection(
    pose: Pose,
    *,
    mobile_labels: Iterable[str] | None = None,
    fixed_labels: Iterable[str] | None = None,
    relax_shell: float | None = None,
    default_seed_residues: Iterable[int] | None = None,
    verbose: bool = True,
) -> set[int] | None:
    """
    Resolve --mobile-residues, --fixed-residues, and optional --shell-cutoff
    into a mobile index set (None = all).
    """
    if relax_shell is not None and (
        not math.isfinite(float(relax_shell)) or float(relax_shell) <= 0.0
    ):
        raise ValueError(f"--shell-cutoff must be finite and > 0 (got {relax_shell}).")

    base_set: set[int] | None = None
    if mobile_labels:
        resolved = pdb_labels_to_indices(pose, mobile_labels, verbose=verbose)
        if not resolved:
            raise ValueError("No valid residues resolved from --mobile-residues.")
        base_set = set(resolved)

    fixed_set: set[int] = set()
    if fixed_labels:
        resolved_fixed = pdb_labels_to_indices(pose, fixed_labels, verbose=verbose)
        has_discrete = any(
            tok.strip().lower() not in _RESIDUE_CLASS_ALIAS_MAP
            for tok in fixed_labels
            if tok.strip()
        )
        if not resolved_fixed and has_discrete:
            raise ValueError("No valid residues resolved from --fixed-residues.")
        fixed_set = set(resolved_fixed)

    if relax_shell is not None:
        seed = base_set if base_set is not None else set(default_seed_residues or ())
        if not seed:
            raise ValueError(
                "--shell-cutoff requires --mobile-residues or detectable target residues "
                "(pocket/interface/mutated sites) in this pose."
            )
        base_set = get_residues_within_cutoff(
            pose,
            seed,
            float(relax_shell),
            include_targets=True,
            exclude_virtual=True,
            exclude_waters=False,
        )

    if fixed_set:
        if base_set is None:
            base_set = {
                i
                for i in range(1, pose.total_residue() + 1)
                if not pose.residue(i).is_virtual_residue()
            }
        base_set = base_set - fixed_set
        if not base_set:
            raise ValueError("No mobile residues remain after applying --fixed-residues.")

    return base_set


_RESIDUE_CLASS_ALIAS_MAP: dict[str, str] = {
    "protein": "protein",
    "proteins": "protein",
    "ligand": "ligand",
    "ligands": "ligand",
    "metal": "metal",
    "metals": "metal",
    "water": "water",
    "waters": "water",
    "solvent": "water",
    "nucleic": "nucleic",
    "nucleics": "nucleic",
    "dna": "dna",
    "rna": "rna",
    "chromophore": "chromophore",
    "chromophores": "chromophore",
    "polymer": "polymer",
    "polymers": "polymer",
}


def pdb_labels_to_indices(
    pose: Pose,
    labels: Iterable[str],
    *,
    verbose: bool = True,
) -> list[int]:
    """
    Convert PDB residue labels or ranges (e.g. 'E166', 'E:166', 'E166A', 'A:10-25')
    to 1-based pose indices.
    """
    pdb_info = pose.pdb_info()
    if pdb_info is None:
        raise ValueError("Pose has no PDBInfo; cannot resolve PDB residue labels.")
    solute_chains = _pose_solute_chains(pose)
    all_chains = {
        pdb_info.chain(r)
        for r in range(1, pose.total_residue() + 1)
        if not pose.residue(r).is_virtual_residue()
    }
    indices: list[int] = []
    seen: set[int] = set()

    res_sets = get_residue_sets(pose)

    def _add_idx(idx: int, label_desc: str) -> None:
        if idx > 0:
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        elif verbose:
            print_warn(f"Could not find residue '{label_desc}' in pose")

    for raw in labels:
        tok = raw.strip()
        if not tok:
            continue

        low_tok = tok.lower()
        class_key = _RESIDUE_CLASS_ALIAS_MAP.get(low_tok)
        if class_key is not None:
            matched = sorted(res_sets[class_key])
            if not matched and verbose:
                print_warn(f"No '{tok}' residues found in pose")
            for r_idx in matched:
                if r_idx not in seen:
                    seen.add(r_idx)
                    indices.append(r_idx)
            continue

        m_range = re.fullmatch(
            r"(?:([A-Za-z0-9]):|([A-Za-z]))?(-?\d+)-(?:([A-Za-z0-9]):|([A-Za-z]))?(-?\d+)",
            tok,
        )
        if m_range:
            c1_col, c1_let, s_num, c2_col, c2_let, e_num = m_range.groups()
            c1 = c1_col or c1_let
            c2 = c2_col or c2_let
            chain = c1 or c2
            if chain is None:
                if len(solute_chains) == 1:
                    chain = solute_chains[0]
                else:
                    raise ValueError(
                        f"Range '{raw}' lacks chain ID, "
                        f"but pose has multiple chains: {solute_chains}."
                    )
            if c1 and c2 and c1 != c2:
                raise ValueError(f"Cross-chain range not supported: '{raw}'.")
            start_n, end_n = int(s_num), int(e_num)
            if start_n > end_n:
                start_n, end_n = end_n, start_n
            matched_any = False
            for r_idx in range(1, pose.total_residue() + 1):
                if pose.residue(r_idx).is_virtual_residue():
                    continue
                if pdb_info.chain(r_idx) == chain and start_n <= pdb_info.number(r_idx) <= end_n:
                    matched_any = True
                    if r_idx not in seen:
                        seen.add(r_idx)
                        indices.append(r_idx)
            if not matched_any and verbose:
                print_warn(f"Could not find any residues in range '{raw}' in pose")
            continue

        if len(tok) == 1 and tok in all_chains:
            is_solute_chain = tok in solute_chains
            for r_idx in range(1, pose.total_residue() + 1):
                res = pose.residue(r_idx)
                if (
                    not res.is_virtual_residue()
                    and (not is_solute_chain or not is_water(res))
                    and pdb_info.chain(r_idx) == tok
                ) and r_idx not in seen:
                    seen.add(r_idx)
                    indices.append(r_idx)
            continue

        parsed = _parse_site_fields(tok)
        if parsed is None:
            if verbose:
                print_warn(f"Could not parse residue label '{raw}'")
            continue

        kind, groups = parsed
        wt_hint: str | None = None
        if kind in ("colon", "two"):
            chain, wt_hint, rnum_s, ic = groups
        elif kind == "num":
            if len(solute_chains) != 1:
                raise ValueError(
                    f"Label '{raw}' lacks chain ID, but pose has multiple chains: {solute_chains}."
                )
            chain = solute_chains[0]
            rnum_s, ic = groups
        else:
            first, rnum_s, ic = groups
            if first in all_chains or (first is not None and first.isalpha()):
                chain = first
                if len(solute_chains) == 1:
                    if chain not in all_chains:
                        wt_hint = chain
                        chain = solute_chains[0]
                    elif chain not in solute_chains and first is not None and first.isalpha():
                        assert rnum_s is not None
                        cand_idx = pdb_info.pdb2pose(
                            solute_chains[0], int(rnum_s), ic if ic else " "
                        )
                        if cand_idx > 0 and pose.residue(cand_idx).name1().upper() == first.upper():
                            wt_hint = first
                            chain = solute_chains[0]
            else:
                if verbose:
                    print_warn(f"Could not parse residue label '{raw}'")
                continue

        assert chain is not None and rnum_s is not None
        idx = pdb_info.pdb2pose(chain, int(rnum_s), ic if ic else " ")
        if idx > 0 and wt_hint is not None:
            actual_wt = pose.residue(idx).name1().upper()
            if actual_wt != wt_hint.upper():
                raise ValueError(
                    f"WT mismatch at '{raw}': expected {wt_hint.upper()}, found {actual_wt} "
                    f"({pose.residue(idx).name3().strip()})."
                )
        _add_idx(idx, raw)
    return indices


def compute_patch_normal_frame(
    pose: Pose,
    hotspot_indices: Iterable[int],
    group_a_chains: Iterable[str],
    group_b_chains: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (patch_com, outward_unit_normal) from SVD of hotspot heavy atoms."""
    pts = np.asarray(
        [
            [v.x, v.y, v.z]
            for r in hotspot_indices
            if not is_water(pose.residue(r))
            for a in range(1, pose.residue(r).nheavyatoms() + 1)
            for v in (pose.residue(r).xyz(a),)
        ],
        dtype=np.float64,
    )
    if pts.size == 0:
        raise ValueError("No valid heavy atoms found for --tether hotspot residues.")

    patch_com = np.mean(pts, axis=0)
    com_a = get_group_centroid(pose, group_a_chains)
    com_b = get_group_centroid(pose, group_b_chains)

    if com_a is not None and float(np.linalg.norm(patch_com - com_a)) > 1e-3:
        outward_ref = patch_com - com_a
    elif com_b is not None and float(np.linalg.norm(com_b - patch_com)) > 1e-3:
        outward_ref = com_b - patch_com
    else:
        outward_ref = np.array([1.0, 0.0, 0.0])
    outward_ref = outward_ref / float(np.linalg.norm(outward_ref))

    normal = outward_ref
    centered = pts - patch_com
    if centered.shape[0] >= 3:
        _, s, vh = np.linalg.svd(centered, full_matrices=False)
        if s[1] > 1e-6 and (s[2] / s[1]) < 0.75:
            cand = vh[2]
            normal = -cand if float(np.dot(cand, outward_ref)) < 0.0 else cand

    return patch_com, normal


def residue_pdb_key(pose: Pose, res_idx: int) -> tuple[str, int, str]:
    """Return canonical (chain, resnum, icode) identifier for a 1-based pose residue index."""
    pdb_info = pose.pdb_info()
    if pdb_info is not None:
        return (
            pdb_info.chain(res_idx),
            int(pdb_info.number(res_idx)),
            pdb_info.icode(res_idx).strip(),
        )
    return (str(pose.chain(res_idx)), res_idx, "")


def _pose_solute_chains(pose: Pose) -> list[str]:
    """Return unique non-virtual, non-water PDB chain IDs directly from pose."""
    pdb_info = pose.pdb_info()
    chains: list[str] = []
    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue() or is_water(res):
            continue
        cid = pdb_info.chain(i) if pdb_info is not None else str(pose.chain(i))
        if cid not in chains:
            chains.append(cid)
    return chains
