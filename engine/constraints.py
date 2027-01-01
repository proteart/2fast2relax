from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from pyrosetta import rosetta
from pyrosetta.rosetta.core.id import AtomID
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring.constraints import (
    AngleConstraint,
    AtomPairConstraint,
    CoordinateConstraint,
    DihedralConstraint,
)
from pyrosetta.rosetta.core.scoring.func import (
    CircularHarmonicFunc,
    FlatHarmonicFunc,
    HarmonicFunc,
)
from pyrosetta.rosetta.numeric import xyzVector_double_t

from core.constants import (
    CHROMOPHORE_COORDINATE_TOLERANCE,
    CHROMOPHORE_LINK_ANGLE_STDDEV,
    CHROMOPHORE_LINK_ANGLE_TOLERANCE,
    CHROMOPHORE_LINK_DISTANCE_STDDEV,
    CHROMOPHORE_LINK_DISTANCE_TOLERANCE,
    CHROMOPHORE_LINK_OMEGA_STDDEV,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_SCALE_CHROMOPHORE,
    COORDINATE_CONSTRAINT_SCALE_HELIX,
    COORDINATE_CONSTRAINT_SCALE_LIGAND,
    COORDINATE_CONSTRAINT_SCALE_LOOP,
    COORDINATE_CONSTRAINT_SCALE_NUCLEIC,
    COORDINATE_CONSTRAINT_SCALE_POCKET,
    COORDINATE_CONSTRAINT_SCALE_SHEET,
    COORDINATE_CONSTRAINT_SCALE_WATER,
    COORDINATE_CONSTRAINT_STDDEV,
    COORDINATE_CONSTRAINT_TOLERANCE,
    COORDINATE_CONSTRAINT_TOLERANCE_TERMINUS,
    DOCK_TETHER_STDDEV,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_CUTOFF,
    INTERFACE_DISTANCE_STDDEV,
    INTERFACE_DISTANCE_TOLERANCE,
    INTERFACE_PREFILTER_MARGIN,
    LIGAND_CONSTRAINT_SCALE,
    METAL_ANGLE_STDDEV,
    METAL_ANGLE_TOLERANCE,
    METAL_COORDINATION_CUTOFF,
    METAL_COORDINATION_PREFILTER_PAD,
    METAL_COORDINATION_STDDEV,
    METAL_COORDINATION_TOLERANCE,
    METAL_DIHEDRAL_STDDEV,
    METAL_DONOR_ELEMENTS,
    NUCLEIC_BASE_MAP,
    POCKET_CONSTRAINT_SCALE,
    WATSON_CRICK_COPLANARITY_STDDEV,
    WATSON_CRICK_DISTANCE_CUTOFF,
    WATSON_CRICK_DISTANCE_STDDEV,
    WATSON_CRICK_DISTANCE_TOLERANCE,
    WATSON_CRICK_HBOND_IDEAL_DISTANCE,
    WATSON_CRICK_HBOND_MAX_VALID,
    WATSON_CRICK_HBOND_MIN_VALID,
    WATSON_CRICK_PATTERNS,
)
from engine.primitives import is_chromophore as is_chromophore
from engine.primitives import is_ligand as is_ligand
from engine.primitives import is_metal as is_metal
from engine.primitives import is_water as is_water


def detect_residue_types(pose: Pose) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
    """Detect residue classes present in the pose."""
    has_protein = False
    has_nucleic = False
    has_dna = False
    has_rna = False
    has_water = False
    has_metal = False
    has_ligand = False

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_protein():
            has_protein = True
        elif res.is_DNA():
            has_nucleic = True
            has_dna = True
        elif res.is_RNA():
            has_nucleic = True
            has_rna = True
        elif is_water(res):
            has_water = True
        elif is_metal(res):
            has_metal = True
        elif is_ligand(res):
            has_ligand = True

    return (
        has_protein,
        has_nucleic,
        has_dna,
        has_rna,
        has_water,
        has_metal,
        has_ligand,
    )


def get_interface_residues(
    pose: Pose,
    chain_indices: list[int],
    cutoff: float | None = INTERFACE_DISTANCE_CUTOFF,
    prefilter_margin: float = INTERFACE_PREFILTER_MARGIN,
) -> set[int]:
    """Fast interface residue detection between two chains."""
    if cutoff is None:
        return set()

    pdb_info = pose.pdb_info()
    chain_of = pdb_info.chain if pdb_info is not None else (lambda r: str(pose.chain(r)))
    chain_a_id = chain_of(chain_indices[0])
    chain_b_id = chain_of(chain_indices[1])

    def _rep_atom(res) -> str | None:
        if is_chromophore(res):
            return res.atom_name(res.nbr_atom()).strip()
        if res.is_protein():
            if res.has("CA"):
                return "CA"
            return "C" if res.has("C") else res.atom_name(res.nbr_atom()).strip()
        if res.is_DNA() or res.is_RNA():
            return "C4'" if res.has("C4'") else "P"
        if res.nheavyatoms() >= 1:
            return res.atom_name(1).strip()
        return None

    def _collect_coords(indices: list[int]) -> tuple[list[list[float]], list[int]]:
        coords = []
        res_indices = []
        for idx in indices:
            res = pose.residue(idx)
            atom = _rep_atom(res)
            if atom and res.has(atom):
                v = res.xyz(atom)
                coords.append([v.x, v.y, v.z])
                res_indices.append(idx)
        return coords, res_indices

    total = pose.total_residue()
    group_a = [
        i
        for i in range(1, total + 1)
        if chain_of(i) == chain_a_id
        and not pose.residue(i).is_virtual_residue()
        and not is_water(pose.residue(i))
    ]
    group_b = [
        i
        for i in range(1, total + 1)
        if chain_of(i) == chain_b_id
        and not pose.residue(i).is_virtual_residue()
        and not is_water(pose.residue(i))
    ]

    a_coords, a_res_indices = _collect_coords(group_a)
    b_coords, b_res_indices = _collect_coords(group_b)

    if not a_coords or not b_coords:
        return set()

    a_arr = np.asarray(a_coords, dtype=np.float64)
    b_arr = np.asarray(b_coords, dtype=np.float64)
    diff = a_arr[:, None, :] - b_arr[None, :, :]
    d2 = np.sum(diff * diff, axis=2)

    cutoff_prefilter_sq = (cutoff + prefilter_margin) ** 2
    candidate_pairs = np.argwhere(d2 <= cutoff_prefilter_sq)

    interface_res: set[int] = set()
    cutoff_sq = cutoff**2
    heavy_cache: dict[int, np.ndarray | None] = {}

    def _get_heavy(res_idx: int) -> np.ndarray | None:
        if res_idx not in heavy_cache:
            res = pose.residue(res_idx)
            coords = [
                [v.x, v.y, v.z] for k in range(1, res.nheavyatoms() + 1) for v in (res.xyz(k),)
            ]
            heavy_cache[res_idx] = np.asarray(coords, dtype=np.float64) if coords else None
        return heavy_cache[res_idx]

    for a_idx, b_idx in candidate_pairs:
        res_a = a_res_indices[a_idx]
        res_b = b_res_indices[b_idx]

        if res_a in interface_res and res_b in interface_res:
            continue

        ha_a = _get_heavy(res_a)
        ha_b = _get_heavy(res_b)
        if ha_a is None or ha_b is None:
            continue

        diff_ab = ha_a[:, None, :] - ha_b[None, :, :]
        dist2_min = np.min(np.sum(diff_ab * diff_ab, axis=2))
        if dist2_min <= cutoff_sq:
            interface_res.add(res_a)
            interface_res.add(res_b)

    return interface_res


def collect_interface_residues(
    pose: Pose,
    chain_ids: list[str],
    cutoff: float = INTERFACE_DISTANCE_CUTOFF,
) -> dict[str, dict]:
    """Detect pairwise interfaces across all unique non-virtual, non-water PDB chains."""
    unique_pdb_chains: list[str] = []
    unique_chain_begins: list[int] = []
    for i, cid in enumerate(chain_ids):
        chain_begin = pose.chain_begin(i + 1)
        chain_res = pose.residue(chain_begin)
        if chain_res.is_virtual_residue() or is_water(chain_res):
            continue
        if cid not in unique_pdb_chains:
            unique_pdb_chains.append(cid)
            unique_chain_begins.append(chain_begin)

    interface_residues_dict: dict[str, dict] = {}
    for i in range(len(unique_pdb_chains)):
        for j in range(i + 1, len(unique_pdb_chains)):
            residues = get_interface_residues(
                pose,
                [unique_chain_begins[i], unique_chain_begins[j]],
                cutoff=cutoff,
            )
            key = f"interface_{unique_pdb_chains[i]}_{unique_pdb_chains[j]}"
            interface_residues_dict[key] = {
                "residues": list(residues),
                "chains": (unique_pdb_chains[i], unique_pdb_chains[j]),
            }
    return interface_residues_dict


def add_interface_constraints(
    pose: Pose,
    interface_residues_dict: dict[str, dict],
    distance_stddev: float = INTERFACE_DISTANCE_STDDEV,
    distance_cutoff: float = INTERFACE_DISTANCE_CUTOFF,
    tolerance: float = INTERFACE_DISTANCE_TOLERANCE,
    scale: float | None = INTERFACE_CONSTRAINT_SCALE,
    verbose: bool = True,
) -> int:
    """Add flat-bottom AtomPair constraints for interface residue pairs."""
    if scale is None:
        if verbose:
            print("Interfaces - disabled (--interface-scale off)")
        return 0
    if float(scale) < 0.0:
        raise ValueError(f"interface_scale must be >= 0 or None (got {scale}).")
    eff_tol = float(tolerance) * float(scale)
    pdb_info = pose.pdb_info()
    chain_of = pdb_info.chain if pdb_info is not None else (lambda r: str(pose.chain(r)))

    nres_total = pose.total_residue()

    def _rep_atom_name(res) -> str | None:
        if is_chromophore(res):
            return None
        if res.is_protein():
            if res.name3().strip() == "GLY":
                return "CA"
            return "CB" if res.has("CB") else "CA"
        if res.is_DNA() or res.is_RNA():
            return "C4'" if res.has("C4'") else "P"
        return None

    residue_cache: dict[int, tuple[int | None, np.ndarray | None]] = {}

    def _get_atom_data(res_idx: int) -> tuple[int | None, np.ndarray | None]:
        if res_idx < 1 or res_idx > nres_total:
            return None, None
        if res_idx in residue_cache:
            return residue_cache[res_idx]

        res = pose.residue(res_idx)
        atom_name = _rep_atom_name(res)
        if atom_name is None or not res.has(atom_name):
            data = (None, None)
        else:
            v = res.xyz(atom_name)
            data = (
                res.atom_index(atom_name),
                np.array([v.x, v.y, v.z], dtype=np.float64),
            )

        residue_cache[res_idx] = data
        return data

    def _collect_atoms(indices: list[int]) -> tuple[list[int], list[int], list[np.ndarray]]:
        res_list: list[int] = []
        atom_idx_list: list[int] = []
        xyz_list: list[np.ndarray] = []
        for idx in indices:
            atom_idx, xyz = _get_atom_data(idx)
            if atom_idx is not None and xyz is not None:
                res_list.append(idx)
                atom_idx_list.append(atom_idx)
                xyz_list.append(xyz)
        return res_list, atom_idx_list, xyz_list

    n_constraints = 0
    added_pairs: set[tuple[int, int]] = set()

    for key, value in interface_residues_dict.items():
        if not key.startswith("interface_"):
            continue

        chain_a, chain_b = value.get("chains", (None, None))
        if chain_a is None or chain_b is None:
            continue

        residues = sorted(set(value.get("residues", [])))
        group_a = [i for i in residues if 1 <= i <= nres_total and chain_of(i) == chain_a]
        group_b = [j for j in residues if 1 <= j <= nres_total and chain_of(j) == chain_b]
        if not group_a or not group_b:
            continue

        a_res, a_atom_idx, a_xyz = _collect_atoms(group_a)
        b_res, b_atom_idx, b_xyz = _collect_atoms(group_b)
        if not a_res or not b_res:
            continue

        a_arr = np.stack(a_xyz, axis=0)
        b_arr = np.stack(b_xyz, axis=0)
        dist = np.linalg.norm(a_arr[:, None, :] - b_arr[None, :, :], axis=2)
        dist_masked = np.where(dist <= distance_cutoff, dist, np.inf)

        best_b_for_a = np.argmin(dist_masked, axis=1)
        best_dist_for_a = dist_masked[np.arange(dist_masked.shape[0]), best_b_for_a]
        best_a_for_b = np.argmin(dist_masked, axis=0)
        best_dist_for_b = dist_masked[best_a_for_b, np.arange(dist_masked.shape[1])]

        for ia, ib in enumerate(best_b_for_a):
            d = best_dist_for_a[ia]
            if not np.isfinite(d):
                continue

            if best_a_for_b[ib] != ia or not np.isfinite(best_dist_for_b[ib]):
                continue

            a = a_res[ia]
            b = b_res[ib]
            pair_key = (a, b) if a < b else (b, a)
            if pair_key in added_pairs:
                continue

            id1 = AtomID(a_atom_idx[ia], a)
            id2 = AtomID(b_atom_idx[ib], b)
            func = FlatHarmonicFunc(float(d), float(distance_stddev), eff_tol)
            pose.add_constraint(AtomPairConstraint(id1, id2, func))
            added_pairs.add(pair_key)
            n_constraints += 1

    if verbose:
        print(f"Interfaces - {n_constraints} constraints added")
    return n_constraints


def identify_watson_crick_pairs_by_criteria(
    pose: Pose,
    distance_cutoff: float = WATSON_CRICK_DISTANCE_CUTOFF,
) -> list[tuple[int, int, str, float, str]]:
    """Identify Watson-Crick base pairs using atom distances and chain criteria."""

    def _get_base_type(residue) -> str:
        name = str(residue.name3()).strip()
        return NUCLEIC_BASE_MAP.get(name, name)

    def _get_chain_id(pose_obj: Pose, res_idx: int) -> str:
        pdb_info = pose_obj.pdb_info()
        return (
            str(pdb_info.chain(res_idx)) if pdb_info is not None else str(pose_obj.chain(res_idx))
        )

    def _check_base_pair_distance(res1, res2, atom1: str, atom2: str) -> tuple[bool, float]:
        if not (res1.has(atom1) and res2.has(atom2)):
            return False, 0.0
        distance = (res1.xyz(atom1) - res2.xyz(atom2)).norm()
        return distance <= distance_cutoff, distance

    def _meets_chain_criteria(
        pose_obj: Pose,
        res1_idx: int,
        res2_idx: int,
    ) -> tuple[bool, str]:
        chain1 = _get_chain_id(pose_obj, res1_idx)
        chain2 = _get_chain_id(pose_obj, res2_idx)

        if chain1 != chain2:
            return True, f"({chain1}-{chain2})"

        if abs(res1_idx - res2_idx) < 4:
            return False, "adjacent"

        return True, f"({chain1})"

    def _is_watson_crick_pair(
        pose_obj: Pose,
        res1_idx: int,
        res2_idx: int,
    ) -> tuple[bool, str | None, float, str | None]:
        res1 = pose_obj.residue(res1_idx)
        res2 = pose_obj.residue(res2_idx)

        if not ((res1.is_DNA() or res1.is_RNA()) and (res2.is_DNA() or res2.is_RNA())):
            return False, None, 0.0, None

        meets_criteria, criteria_type = _meets_chain_criteria(pose_obj, res1_idx, res2_idx)
        if not meets_criteria:
            return False, None, 0.0, criteria_type

        base1 = _get_base_type(res1)
        base2 = _get_base_type(res2)
        required_bonds = WATSON_CRICK_PATTERNS.get((base1, base2))
        if required_bonds is None:
            return False, None, 0.0, criteria_type

        valid_bonds = 0
        min_distance = float("inf")
        for atom1, atom2 in required_bonds:
            is_valid, distance = _check_base_pair_distance(res1, res2, atom1, atom2)
            if is_valid:
                valid_bonds += 1
                min_distance = min(min_distance, distance)

        min_bonds_required = min(2, len(required_bonds))
        if valid_bonds >= min_bonds_required:
            return True, f"{base1}-{base2}", min_distance, criteria_type

        return False, None, 0.0, criteria_type

    nucleic_residues = [
        i
        for i in range(1, pose.total_residue() + 1)
        if pose.residue(i).is_DNA() or pose.residue(i).is_RNA()
    ]

    protected_pairs: list[tuple[int, int, str, float, str]] = []
    for i, res1_idx in enumerate(nucleic_residues):
        for res2_idx in nucleic_residues[i + 1 :]:
            is_wc, pair_type, distance, criteria_type = _is_watson_crick_pair(
                pose, res1_idx, res2_idx
            )
            if is_wc and pair_type is not None and criteria_type is not None:
                protected_pairs.append((res1_idx, res2_idx, pair_type, distance, criteria_type))

    return protected_pairs


def add_coordinate_constraints(
    pose: Pose,
    anchor_atom_id_obj: AtomID,
    coordinate_stddev: float = COORDINATE_CONSTRAINT_STDDEV,
    initial: Pose | None = None,
    current: Pose | None = None,
    alpha: float = 0.0,
    pocket_res_indices: set[int] | None = None,
    coordinating_res_indices: set[int] | None = None,
    chromophore_res_indices: set[int] | None = None,
    chain_starts: list[int] | None = None,
    chain_ends: list[int] | None = None,
    include_residues: Iterable[int] | None = None,
    exclude_residues: Iterable[int] | None = None,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE,
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE,
    scale_chromophore: float = COORDINATE_CONSTRAINT_SCALE_CHROMOPHORE,
    tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE,
    terminus_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE_TERMINUS,
    verbose: bool = True,
) -> int:
    """
    Add coordinate constraints (optionally scoped to a residue subset),
    leaving water hydrogens unconstrained.
    """
    if coordinate_scale is None:
        if verbose:
            print("Coordinates - disabled (--coordinate-scale off)")
        return 0
    if float(coordinate_scale) < 0.0:
        raise ValueError(f"coordinate_scale must be >= 0 or None (got {coordinate_scale}).")
    if scale_pocket is not None and float(scale_pocket) < 0.0:
        raise ValueError(f"scale_pocket must be >= 0 or None (got {scale_pocket}).")
    if scale_ligand is not None and float(scale_ligand) < 0.0:
        raise ValueError(f"scale_ligand must be >= 0 or None (got {scale_ligand}).")
    if initial is None:
        initial = pose
    if current is None:
        current = initial

    if chain_starts is None or chain_ends is None:
        n_chains = pose.num_chains()
        chain_starts = [pose.chain_begin(i + 1) for i in range(n_chains)]
        chain_ends = [pose.chain_end(i + 1) for i in range(n_chains)]
    coordinating_res_indices = coordinating_res_indices or set()
    chromophore_res_indices = chromophore_res_indices or set()

    include_set = set(include_residues) if include_residues is not None else None
    exclude_set = set(exclude_residues) if exclude_residues is not None else set()

    try:
        secondary_structure = pose.secstruct()
    except Exception:
        secondary_structure = None

    def _main_atom(res) -> str | None:
        if res.is_protein() and res.has("CA"):
            return "CA"
        if res.is_DNA() or res.is_RNA():
            if res.has("C4'"):
                return "C4'"
            if res.has("P"):
                return "P"
        if is_water(res):
            for name in ("O", "OW", "V"):
                if res.has(name):
                    return name
        return None

    def _residue_scale(res, idx: int) -> float:
        if res.is_protein():
            if secondary_structure and len(secondary_structure) >= idx:
                ss = secondary_structure[idx - 1]
                if ss == "H":
                    return COORDINATE_CONSTRAINT_SCALE_HELIX
                if ss == "E":
                    return COORDINATE_CONSTRAINT_SCALE_SHEET
                return COORDINATE_CONSTRAINT_SCALE_LOOP
            return 1.0
        if res.is_DNA() or res.is_RNA():
            return COORDINATE_CONSTRAINT_SCALE_NUCLEIC
        if is_water(res):
            return COORDINATE_CONSTRAINT_SCALE_WATER
        if is_ligand(res):
            return COORDINATE_CONSTRAINT_SCALE_LIGAND
        return 1.0

    n_constraints = 0
    for i in range(1, pose.total_residue() + 1):
        if i in exclude_set or (include_set is not None and i not in include_set):
            continue

        res = pose.residue(i)
        if res.is_virtual_residue() or is_metal(res):
            continue

        is_chrom = (i in chromophore_res_indices) or is_chromophore(res)
        if is_chrom:
            if scale_chromophore <= 0.0:
                continue
            for a in range(1, res.nheavyatoms() + 1):
                atom_name = res.atom_name(a).strip()
                if not res.has(atom_name) or not initial.residue(i).has(atom_name):
                    continue
                atom_id = AtomID(res.atom_index(atom_name), i)
                xyz = initial.residue(i).xyz(atom_name)
                func = FlatHarmonicFunc(
                    0.0,
                    coordinate_stddev * scale_chromophore,
                    CHROMOPHORE_COORDINATE_TOLERANCE,
                )
                pose.add_constraint(CoordinateConstraint(atom_id, anchor_atom_id_obj, xyz, func))
                n_constraints += 1
            continue

        scale = _residue_scale(res, i)

        is_term = res.is_terminus() or (res.is_polymer() and (i in chain_starts or i in chain_ends))
        base_tol = terminus_tolerance if is_term else tolerance
        tol = base_tol * scale * float(coordinate_scale)

        if is_ligand(res):
            if scale_ligand is None:
                continue
            tol *= float(scale_ligand)
        elif pocket_res_indices and i in pocket_res_indices and not is_water(res):
            if i in coordinating_res_indices:
                scale *= COORDINATE_CONSTRAINT_SCALE_POCKET
                tol *= COORDINATE_CONSTRAINT_SCALE_POCKET
            else:
                if scale_pocket is None:
                    continue
                scale *= COORDINATE_CONSTRAINT_SCALE_POCKET
                tol *= COORDINATE_CONSTRAINT_SCALE_POCKET * float(scale_pocket)
        if scale <= 0.0:
            continue

        eff_stddev = float(coordinate_stddev) * scale

        if is_ligand(res):
            atoms_to_constrain = [res.atom_name(a).strip() for a in range(1, res.nheavyatoms() + 1)]
        else:
            m_atom = _main_atom(res)
            atoms_to_constrain = [m_atom] if m_atom else []

        for atom_name in atoms_to_constrain:
            if (
                not res.has(atom_name)
                or not initial.residue(i).has(atom_name)
                or not current.residue(i).has(atom_name)
            ):
                continue

            atom_id = AtomID(res.atom_index(atom_name), i)
            xyz_init = initial.residue(i).xyz(atom_name)
            xyz_curr = current.residue(i).xyz(atom_name)

            xyz_init_np = np.array([xyz_init.x, xyz_init.y, xyz_init.z])
            xyz_curr_np = np.array([xyz_curr.x, xyz_curr.y, xyz_curr.z])
            xyz_np = xyz_init_np * alpha + xyz_curr_np * (1.0 - alpha)
            xyz = xyzVector_double_t(*(float(c) for c in xyz_np))

            func = FlatHarmonicFunc(0.0, eff_stddev, tol)
            pose.add_constraint(CoordinateConstraint(atom_id, anchor_atom_id_obj, xyz, func))
            n_constraints += 1

    if verbose:
        print(f"Coordinates - {n_constraints} constraints added")
    return n_constraints


def add_basepair_constraints(
    pose: Pose,
    ref_pose: Pose | None = None,
    hbond_stddev: float = WATSON_CRICK_DISTANCE_STDDEV,
    coplanarity_stddev_deg: float = WATSON_CRICK_COPLANARITY_STDDEV,
    hbond_tolerance: float = WATSON_CRICK_DISTANCE_TOLERANCE,
    verbose: bool = True,
) -> tuple[int, int]:
    """Add Watson-Crick H-bond constraints and coplanarity constraints."""
    if ref_pose is None:
        ref_pose = pose

    pose.update_residue_neighbors()
    coplanarity_stddev_rad = math.radians(coplanarity_stddev_deg)

    protected_pairs = identify_watson_crick_pairs_by_criteria(
        ref_pose, distance_cutoff=WATSON_CRICK_DISTANCE_CUTOFF
    )

    def _base_atoms(res) -> tuple[str, str]:
        return ("N9", "C8") if res.is_purine() else ("N1", "C6")

    hbond_count = 0
    coplanarity_count = 0

    for res1_idx, res2_idx, pair_type, _, _ in protected_pairs:
        res1 = pose.residue(res1_idx)
        res2 = pose.residue(res2_idx)
        ref_res1 = ref_pose.residue(res1_idx)
        ref_res2 = ref_pose.residue(res2_idx)

        parts = pair_type.split("-") if pair_type else []
        if len(parts) != 2:
            continue
        pair_key = (parts[0], parts[1])

        for atom1_name, atom2_name in WATSON_CRICK_PATTERNS.get(pair_key, []):
            if not (
                res1.has(atom1_name)
                and res2.has(atom2_name)
                and ref_res1.has(atom1_name)
                and ref_res2.has(atom2_name)
            ):
                continue

            atom1_id = AtomID(res1.atom_index(atom1_name), res1_idx)
            atom2_id = AtomID(res2.atom_index(atom2_name), res2_idx)
            ref_distance = (ref_res1.xyz(atom1_name) - ref_res2.xyz(atom2_name)).norm()

            if WATSON_CRICK_HBOND_MIN_VALID <= ref_distance <= WATSON_CRICK_HBOND_MAX_VALID:
                center = float(ref_distance)
            else:
                center = WATSON_CRICK_HBOND_IDEAL_DISTANCE

            func = FlatHarmonicFunc(center, hbond_stddev, hbond_tolerance)
            pose.add_constraint(AtomPairConstraint(atom1_id, atom2_id, func))
            hbond_count += 1

        a1_i, a2_i = _base_atoms(res1)
        a1_j, a2_j = _base_atoms(res2)
        if (
            res1.has(a1_i)
            and res1.has(a2_i)
            and res2.has(a1_j)
            and res2.has(a2_j)
            and ref_res1.has(a1_i)
            and ref_res1.has(a2_i)
            and ref_res2.has(a1_j)
            and ref_res2.has(a2_j)
        ):
            ids = [
                AtomID(res1.atom_index(a1_i), res1_idx),
                AtomID(res1.atom_index(a2_i), res1_idx),
                AtomID(res2.atom_index(a1_j), res2_idx),
                AtomID(res2.atom_index(a2_j), res2_idx),
            ]
            ref_dihedral = rosetta.numeric.dihedral_degrees(
                ref_res1.xyz(a1_i),
                ref_res1.xyz(a2_i),
                ref_res2.xyz(a1_j),
                ref_res2.xyz(a2_j),
            )
            target_angle = 0.0 if abs(ref_dihedral) < 90.0 else 180.0
            func = CircularHarmonicFunc(math.radians(target_angle), coplanarity_stddev_rad)
            pose.add_constraint(DihedralConstraint(ids[0], ids[1], ids[2], ids[3], func))
            coplanarity_count += 1

    criteria_counts: dict[str, int] = {}
    for _, _, _, _, criteria_type in protected_pairs:
        criteria_counts[criteria_type] = criteria_counts.get(criteria_type, 0) + 1

    if verbose:
        print(
            "Base-pairing - "
            f"{hbond_count} H-bonds and "
            f"{coplanarity_count} coplanarity constraints added"
        )
        if criteria_counts:
            print()
            for criteria, count_pairs in criteria_counts.items():
                print(f"{criteria}: {count_pairs} pairs")

    return hbond_count, coplanarity_count


def add_metal_coordination_constraints(
    pose: Pose,
    ref_pose: Pose | None = None,
    distance_cutoff: float = METAL_COORDINATION_CUTOFF,
    stddev: float = METAL_COORDINATION_STDDEV,
    tolerance: float = METAL_COORDINATION_TOLERANCE,
    angle_stddev_deg: float = METAL_ANGLE_STDDEV,
    angle_tolerance_deg: float = METAL_ANGLE_TOLERANCE,
    prefilter_pad: float = METAL_COORDINATION_PREFILTER_PAD,
    donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
    chi_stddev_deg: float = METAL_DIHEDRAL_STDDEV,
    constrain_proton_chi: bool = False,
    verbose: bool = True,
) -> tuple[int, int, int]:
    """
    Add:
      1. Flat-harmonic AtomPairConstraints (distance) between metal and donors.
      2. Flat-harmonic AngleConstraints (donor1-metal-donor2) to preserve coordination geometry.
      3. CircularHarmonic DihedralConstraints on coordinating residue side-chain chi angles.
    """
    if ref_pose is None:
        ref_pose = pose

    pose.update_residue_neighbors()
    donor_set = {element.upper() for element in donor_elements}
    n_pair_constraints = 0
    n_angle_constraints = 0
    n_dihedral_constraints = 0
    coordinating_residues: set[int] = set()

    angle_stddev_rad = math.radians(angle_stddev_deg)
    angle_tolerance_rad = math.radians(angle_tolerance_deg)

    metal_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_metal(pose.residue(i))
    ]

    for m_idx in metal_indices:
        if m_idx > ref_pose.total_residue():
            continue
        pose_metal_res = pose.residue(m_idx)
        ref_metal_res = ref_pose.residue(m_idx)
        if (
            pose_metal_res.is_virtual_residue()
            or not is_metal(pose_metal_res)
            or pose_metal_res.natoms() < 1
        ):
            continue
        if (
            ref_metal_res.is_virtual_residue()
            or not is_metal(ref_metal_res)
            or ref_metal_res.natoms() < 1
        ):
            continue
        metal_atom_name = ref_metal_res.atom_name(1).strip()
        pose_metal_atom = (
            pose_metal_res.atom_index(metal_atom_name) if pose_metal_res.has(metal_atom_name) else 1
        )
        metal_xyz_ref = ref_metal_res.xyz(1)
        metal_id = AtomID(pose_metal_atom, m_idx)
        coordinating_donors = []

        for r_idx in range(1, pose.total_residue() + 1):
            if (
                r_idx == m_idx
                or r_idx > ref_pose.total_residue()
                or pose.residue(r_idx).is_virtual_residue()
            ):
                continue

            pose_res = pose.residue(r_idx)
            ref_res = ref_pose.residue(r_idx)
            nbr_dist = ref_metal_res.nbr_atom_xyz().distance(ref_res.nbr_atom_xyz())
            max_prefilter = (
                ref_metal_res.nbr_radius() + ref_res.nbr_radius() + distance_cutoff + prefilter_pad
            )
            if nbr_dist > max_prefilter:
                continue

            for atom_idx in range(1, ref_res.nheavyatoms() + 1):
                element = ref_res.atom_type(atom_idx).element().upper()
                if element not in donor_set:
                    continue

                d_xyz = ref_res.xyz(atom_idx)
                distance = (d_xyz - metal_xyz_ref).norm()
                if distance > distance_cutoff:
                    continue

                donor_atom_name = ref_res.atom_name(atom_idx).strip()
                if not pose_res.has(donor_atom_name):
                    continue

                donor_id = AtomID(pose_res.atom_index(donor_atom_name), r_idx)
                dist_func = FlatHarmonicFunc(float(distance), stddev, tolerance)
                pose.add_constraint(AtomPairConstraint(donor_id, metal_id, dist_func))
                n_pair_constraints += 1
                coordinating_residues.add(r_idx)
                coordinating_donors.append((donor_id, d_xyz))

        n_donors = len(coordinating_donors)
        if n_donors >= 2:
            for d1 in range(n_donors):
                for d2 in range(d1 + 1, n_donors):
                    id1, xyz1 = coordinating_donors[d1]
                    id2, xyz2 = coordinating_donors[d2]

                    v1 = xyz1 - metal_xyz_ref
                    v2 = xyz2 - metal_xyz_ref
                    denom = v1.norm() * v2.norm()
                    if denom < 1e-6:
                        continue
                    cos_theta = max(-1.0, min(1.0, v1.dot(v2) / denom))
                    ref_angle_rad = math.acos(cos_theta)

                    ang_func = FlatHarmonicFunc(
                        ref_angle_rad, angle_stddev_rad, angle_tolerance_rad
                    )
                    pose.add_constraint(AngleConstraint(id1, metal_id, id2, ang_func))
                    n_angle_constraints += 1

    chi_stddev_rad = math.radians(chi_stddev_deg)
    for r_idx in coordinating_residues:
        if r_idx > ref_pose.total_residue() or r_idx > pose.total_residue():
            continue
        ref_res = ref_pose.residue(r_idx)
        pose_res = pose.residue(r_idx)
        if pose_res.name3().strip().upper() != ref_res.name3().strip().upper():
            continue
        for chi_idx in range(1, ref_res.nchi() + 1):
            atom_indices = list(ref_res.chi_atoms(chi_idx))
            if len(atom_indices) != 4:
                continue
            if not constrain_proton_chi and ref_res.atom_is_hydrogen(int(atom_indices[-1])):
                continue
            atom_names = [ref_res.atom_name(int(a_idx)).strip() for a_idx in atom_indices]
            if not all(pose_res.has(an) for an in atom_names):
                continue
            ids = [AtomID(pose_res.atom_index(an), r_idx) for an in atom_names]

            ref_chi_rad = math.radians(ref_res.chi(chi_idx))
            func = CircularHarmonicFunc(ref_chi_rad, chi_stddev_rad)
            pose.add_constraint(DihedralConstraint(ids[0], ids[1], ids[2], ids[3], func))
            n_dihedral_constraints += 1

    if verbose:
        print(
            "Metal coordination - "
            f"{n_pair_constraints} distances, {n_angle_constraints} angles, and "
            f"{n_dihedral_constraints} internal dihedrals constraints added"
        )
    return n_pair_constraints, n_angle_constraints, n_dihedral_constraints


def add_chromophore_link_constraints(
    pose: Pose,
    chromophore_res_indices: Iterable[int],
    ref_pose: Pose | None = None,
    dist_stddev: float = CHROMOPHORE_LINK_DISTANCE_STDDEV,
    dist_tol: float = CHROMOPHORE_LINK_DISTANCE_TOLERANCE,
    angle_stddev_deg: float = CHROMOPHORE_LINK_ANGLE_STDDEV,
    angle_tol_deg: float = CHROMOPHORE_LINK_ANGLE_TOLERANCE,
    omega_stddev_deg: float = CHROMOPHORE_LINK_OMEGA_STDDEV,
    verbose: bool = True,
) -> tuple[int, int, int]:
    """
    Preserve exact covalent peptide bond lengths, flanking bond angles, and omega torsions
    entering/leaving each fixed polymer chromophore during Cartesian minimization.
    """
    if ref_pose is None:
        ref_pose = pose

    angle_std_rad = math.radians(angle_stddev_deg)
    angle_tol_rad = math.radians(angle_tol_deg)
    omega_std_rad = math.radians(omega_stddev_deg)

    n_bonds = 0
    n_angles = 0
    n_dihedrals = 0

    def _add_link_pair(res_a_idx: int, atom_a: int, res_b_idx: int, atom_b: int) -> None:
        nonlocal n_bonds, n_angles, n_dihedrals
        if (
            res_a_idx < 1
            or res_a_idx > ref_pose.total_residue()
            or res_b_idx < 1
            or res_b_idx > ref_pose.total_residue()
        ):
            return
        pose_a = pose.residue(res_a_idx)
        pose_b = pose.residue(res_b_idx)
        ref_a = ref_pose.residue(res_a_idx)
        ref_b = ref_pose.residue(res_b_idx)

        name_a = pose_a.atom_name(atom_a).strip()
        name_b = pose_b.atom_name(atom_b).strip()
        if not (ref_a.has(name_a) and ref_b.has(name_b)):
            return
        ref_atom_a = int(ref_a.atom_index(name_a))
        ref_atom_b = int(ref_b.atom_index(name_b))

        xyz_a = ref_a.xyz(ref_atom_a)
        xyz_b = ref_b.xyz(ref_atom_b)
        d_ref = (xyz_a - xyz_b).norm()
        id_a = AtomID(atom_a, res_a_idx)
        id_b = AtomID(atom_b, res_b_idx)
        pose.add_constraint(
            AtomPairConstraint(id_a, id_b, FlatHarmonicFunc(float(d_ref), dist_stddev, dist_tol))
        )
        n_bonds += 1

        nbrs_a: list[tuple[int, int, str]] = []
        for nb in pose_a.bonded_neighbor(atom_a):
            pose_nb = int(nb)
            if 1 <= pose_nb <= pose_a.nheavyatoms():
                nb_name = pose_a.atom_name(pose_nb).strip()
                if ref_a.has(nb_name):
                    nbrs_a.append((pose_nb, int(ref_a.atom_index(nb_name)), nb_name))

        nbrs_b: list[tuple[int, int, str]] = []
        for nb in pose_b.bonded_neighbor(atom_b):
            pose_nb = int(nb)
            if 1 <= pose_nb <= pose_b.nheavyatoms():
                nb_name = pose_b.atom_name(pose_nb).strip()
                if ref_b.has(nb_name):
                    nbrs_b.append((pose_nb, int(ref_b.atom_index(nb_name)), nb_name))

        for pose_nb_a, ref_nb_a, _ in nbrs_a:
            v1 = ref_a.xyz(ref_nb_a) - xyz_a
            v2 = xyz_b - xyz_a
            denom = v1.norm() * v2.norm()
            if denom > 1e-6:
                ang = math.acos(max(-1.0, min(1.0, v1.dot(v2) / denom)))
                pose.add_constraint(
                    AngleConstraint(
                        AtomID(pose_nb_a, res_a_idx),
                        id_a,
                        id_b,
                        FlatHarmonicFunc(ang, angle_std_rad, angle_tol_rad),
                    )
                )
                n_angles += 1

        for pose_nb_b, ref_nb_b, _ in nbrs_b:
            v1 = xyz_a - xyz_b
            v2 = ref_b.xyz(ref_nb_b) - xyz_b
            denom = v1.norm() * v2.norm()
            if denom > 1e-6:
                ang = math.acos(max(-1.0, min(1.0, v1.dot(v2) / denom)))
                pose.add_constraint(
                    AngleConstraint(
                        id_a,
                        id_b,
                        AtomID(pose_nb_b, res_b_idx),
                        FlatHarmonicFunc(ang, angle_std_rad, angle_tol_rad),
                    )
                )
                n_angles += 1

        if nbrs_a and nbrs_b:
            pose_nb_a0, ref_nb_a0, _ = next(
                (entry for entry in nbrs_a if entry[2] == "CA"), nbrs_a[0]
            )
            pose_nb_b0, ref_nb_b0, _ = next(
                (entry for entry in nbrs_b if entry[2] == "CA"), nbrs_b[0]
            )
            dih_deg = rosetta.numeric.dihedral_degrees(
                ref_a.xyz(ref_nb_a0), xyz_a, xyz_b, ref_b.xyz(ref_nb_b0)
            )
            pose.add_constraint(
                DihedralConstraint(
                    AtomID(pose_nb_a0, res_a_idx),
                    id_a,
                    id_b,
                    AtomID(pose_nb_b0, res_b_idx),
                    CircularHarmonicFunc(math.radians(dih_deg), omega_std_rad),
                )
            )
            n_dihedrals += 1

    for c_idx in sorted(set(chromophore_res_indices)):
        if c_idx < 1 or c_idx > pose.total_residue():
            continue
        res = pose.residue(c_idx)
        if not res.is_polymer():
            continue

        if res.type().lower_connect_id() != 0 and not res.is_lower_terminus():
            low_res_idx = res.connected_residue_at_lower()
            if low_res_idx > 0 and low_res_idx != c_idx:
                low_res = pose.residue(low_res_idx)
                low_atom = (
                    low_res.upper_connect_atom()
                    if low_res.type().upper_connect_id() != 0
                    else (low_res.atom_index("C") if low_res.has("C") else 0)
                )
                if low_atom > 0:
                    _add_link_pair(low_res_idx, low_atom, c_idx, res.lower_connect_atom())

        if res.type().upper_connect_id() != 0 and not res.is_upper_terminus():
            up_res_idx = res.connected_residue_at_upper()
            if up_res_idx > 0 and up_res_idx != c_idx:
                up_res = pose.residue(up_res_idx)
                up_atom = (
                    up_res.lower_connect_atom()
                    if up_res.type().lower_connect_id() != 0
                    else (up_res.atom_index("N") if up_res.has("N") else 0)
                )
                if up_atom > 0:
                    _add_link_pair(c_idx, res.upper_connect_atom(), up_res_idx, up_atom)

    if verbose:
        print(
            "Chromophore links - "
            f"{n_bonds} bonds, {n_angles} angles, and {n_dihedrals} omegas constrained"
        )
    return n_bonds, n_angles, n_dihedrals


def add_tether_constraints(
    pose: Pose,
    anchor_atom_id: AtomID,
    binder_res_indices: Iterable[int],
    patch_com: np.ndarray,
    patch_normal: np.ndarray,
    *,
    offset: float | None = None,
    stddev: float = DOCK_TETHER_STDDEV,
    verbose: bool = True,
) -> int:
    """Guide Partner B toward `patch_com + offset * patch_normal` via zero-torque CA/nbr tether."""
    if float(stddev) <= 0.0:
        raise ValueError(f"tether stddev must be > 0 (got {stddev}).")

    res_list = sorted(set(binder_res_indices))
    rep_pts: list[list[float]] = []
    targets: list[tuple[int, int]] = []
    for r_idx in res_list:
        res = pose.residue(r_idx)
        if res.is_virtual_residue() or is_water(res):
            continue
        if res.is_protein() and res.has("CA"):
            aname = "CA"
        elif (res.is_DNA() or res.is_RNA()) and res.has("C4'"):
            aname = "C4'"
        elif res.nheavyatoms() >= 1:
            aname = res.atom_name(res.nbr_atom()).strip()
        else:
            continue
        if res.has(aname):
            v = res.xyz(aname)
            rep_pts.append([v.x, v.y, v.z])
            targets.append((r_idx, res.atom_index(aname)))

    if not targets:
        return 0

    arr = np.asarray(rep_pts, dtype=np.float64)
    if offset is None:
        com = np.mean(arr, axis=0)
        rg = float(np.sqrt(np.mean(np.sum((arr - com) ** 2, axis=1))))
        offset = max(5.0, min(12.0, rg))

    hover_xyz = patch_com + float(offset) * patch_normal
    target_vec = xyzVector_double_t(float(hover_xyz[0]), float(hover_xyz[1]), float(hover_xyz[2]))

    eff_stddev = float(stddev) * math.sqrt(len(targets))
    func = HarmonicFunc(0.0, eff_stddev)

    for r_idx, a_idx in targets:
        pose.add_constraint(
            CoordinateConstraint(AtomID(a_idx, r_idx), anchor_atom_id, target_vec, func)
        )

    if verbose:
        print(
            f"Tether - {len(targets)} Partner B atoms guided along patch normal "
            f"(+{offset:.1f} Å, eff_stddev={eff_stddev:.2f} Å)"
        )
    return len(targets)


def add_constraints(
    pose: Pose,
    interface_residues_dict: dict[str, dict],
    anchor_atom_id: AtomID,
    add_coordinate: bool = True,
    add_interface: bool = True,
    add_metal: bool = True,
    add_basepair: bool = True,
    add_chromophore: bool = True,
    initial: Pose | None = None,
    current: Pose | None = None,
    alpha: float = 0.0,
    pocket_res_indices: set[int] | None = None,
    coordinating_res_indices: set[int] | None = None,
    chromophore_res_indices: set[int] | None = None,
    chain_starts: list[int] | None = None,
    chain_ends: list[int] | None = None,
    coord_include_residues: Iterable[int] | None = None,
    coord_exclude_residues: Iterable[int] | None = None,
    coord_stddev: float = COORDINATE_CONSTRAINT_STDDEV,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
    coord_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE,
    coord_terminus_tolerance: float | None = None,
    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE,
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE,
    interface_stddev: float = INTERFACE_DISTANCE_STDDEV,
    interface_cutoff: float = INTERFACE_DISTANCE_CUTOFF,
    interface_tolerance: float = INTERFACE_DISTANCE_TOLERANCE,
    interface_scale: float | None = INTERFACE_CONSTRAINT_SCALE,
    verbose: bool = True,
    detailed: bool = False,
) -> dict:
    """
    Meta constraint setter: attach coordinate, interface, metal, base-pair,
    and chromophore link constraints as applicable. Returns counts breakdown dict.
    """
    child_verbose = bool(verbose and detailed)
    _, has_nucleic, _, _, _, has_metal, _ = detect_residue_types(pose)

    chrom_indices = set(chromophore_res_indices or ()) | {
        i for i in range(1, pose.total_residue() + 1) if is_chromophore(pose.residue(i))
    }

    if coord_terminus_tolerance is None:
        eff_term_tol = float(coord_tolerance) * (
            COORDINATE_CONSTRAINT_TOLERANCE_TERMINUS / COORDINATE_CONSTRAINT_TOLERANCE
        )
    else:
        eff_term_tol = float(coord_terminus_tolerance)

    n_coord = 0
    n_iface = 0
    metal_counts: tuple[int, int, int] = (0, 0, 0)
    bp_counts: tuple[int, int] = (0, 0)
    chrom_counts: tuple[int, int, int] = (0, 0, 0)
    disabled: list[str] = []

    if coordinate_scale is not None and float(coordinate_scale) < 0.0:
        raise ValueError(f"coordinate_scale must be >= 0 or None (got {coordinate_scale}).")
    eff_coord_on = add_coordinate and (coordinate_scale is not None)

    if eff_coord_on and coordinate_scale is not None:
        n_coord = add_coordinate_constraints(
            pose,
            anchor_atom_id,
            coordinate_stddev=coord_stddev,
            initial=initial,
            current=current,
            alpha=alpha,
            pocket_res_indices=pocket_res_indices,
            coordinating_res_indices=coordinating_res_indices,
            chromophore_res_indices=chrom_indices,
            chain_starts=chain_starts,
            chain_ends=chain_ends,
            include_residues=coord_include_residues,
            exclude_residues=coord_exclude_residues,
            coordinate_scale=float(coordinate_scale),
            scale_pocket=scale_pocket,
            scale_ligand=scale_ligand,
            tolerance=float(coord_tolerance),
            terminus_tolerance=eff_term_tol,
            verbose=child_verbose,
        )
    elif not eff_coord_on:
        disabled.append("coord")
        if child_verbose:
            print("Coordinates - disabled (--coordinate-scale off)")

    if interface_scale is not None and float(interface_scale) < 0.0:
        raise ValueError(f"interface_scale must be >= 0 or None (got {interface_scale}).")
    eff_interface_on = add_interface and (interface_scale is not None)

    has_interface_residues = bool(
        interface_residues_dict and any(v.get("residues") for v in interface_residues_dict.values())
    )
    if eff_interface_on and interface_scale is not None and has_interface_residues:
        n_iface = add_interface_constraints(
            pose,
            interface_residues_dict,
            distance_stddev=interface_stddev,
            distance_cutoff=interface_cutoff,
            tolerance=interface_tolerance,
            scale=float(interface_scale),
            verbose=child_verbose,
        )
    elif eff_interface_on and child_verbose:
        print("No interacting partner detected - skipping interface constraints")
    elif not eff_interface_on:
        disabled.append("iface")
        if child_verbose:
            print("Interfaces - disabled (--interface-scale off)")

    if add_metal and has_metal:
        metal_counts = add_metal_coordination_constraints(
            pose,
            ref_pose=initial,
            verbose=child_verbose,
        )
    elif add_metal and child_verbose:
        print("No metal residues detected - skipping metal coordination constraints")
    elif not add_metal:
        disabled.append("metal")
        if child_verbose:
            print("Metal coordination - disabled (--metal-constraint off)")

    if add_basepair and has_nucleic:
        bp_counts = add_basepair_constraints(
            pose,
            ref_pose=initial,
            hbond_stddev=WATSON_CRICK_DISTANCE_STDDEV,
            coplanarity_stddev_deg=WATSON_CRICK_COPLANARITY_STDDEV,
            verbose=child_verbose,
        )
    elif add_basepair and child_verbose:
        print("No nucleic acid residues detected - skipping base-pairing constraints")
    elif not add_basepair:
        disabled.append("basepair")
        if child_verbose:
            print("Base-pairing - disabled (--basepair-constraint off)")

    if add_chromophore and chrom_indices:
        chrom_counts = add_chromophore_link_constraints(
            pose,
            chrom_indices,
            ref_pose=initial,
            verbose=child_verbose,
        )

    return {
        "coord": n_coord,
        "iface": n_iface,
        "metal": metal_counts,
        "basepair": bp_counts,
        "chromophore": chrom_counts,
        "disabled": disabled,
    }
