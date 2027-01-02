from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, Literal, overload

import numpy as np
from pyrosetta import rosetta
from pyrosetta.rosetta.core.pose import Pose, append_pose_to_pose
from pyrosetta.rosetta.core.scoring import ScoreFunction, ScoreFunctionFactory, score_type_from_name
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

from core.console import format_table, print_section, print_warn
from core.constants import (
    ANGLE,
    ATOM_PAIR,
    CHAIN_ID_POOL,
    COORDINATE,
    COORDINATE_CONSTRAINT_SCALE,
    DDG_LOCAL_SHELL_CUTOFF,
    DIHEDRAL,
    DNA_BB_TORSION,
    DNA_SUGAR_CLOSE,
    FA_STACK,
    LIGAND_POLAR_CONTACT_CUTOFF,
    LIGAND_POLAR_ELEMENTS,
    METAL_COORDINATION_CUTOFF,
    METAL_DONOR_ELEMENTS,
    RNA_SUGAR_CLOSE,
    RNA_TORSION,
    SCORE_DEFAULT_SCOREFXN,
)
from engine.operations import (
    _get_disulfide_pairs,
    _restore_disulfides,
    delete_residues_fast,
    extract_subpose_by_chains,
    extract_subpose_by_residues,
    get_residues_by_chain,
    get_residues_within_cutoff,
    is_ptm,
    partition_interface_waters,
    residue_composition,
    residue_pdb_key,
)
from engine.primitives import (
    _residue_display_label,
    is_chromophore,
    is_ligand,
    is_metal,
    is_water,
)
from engine.primitives import (
    compute_dissociation_metrics as compute_dissociation_metrics,
)
from engine.primitives import (
    rank_dock_poses as rank_dock_poses,
)
from engine.reporting import print_rmsd_report


def resolve_scorefunction_names(
    scorefxn_name: str | None = None,
) -> tuple[str, str, str]:
    """Resolve (torsion_name, cartesian_name, requested_name) from a user --scorefunction name."""
    requested = (scorefxn_name or SCORE_DEFAULT_SCOREFXN).strip()
    if requested.endswith("_cart"):
        cart_name = requested
        base_cand = requested[:-5]
        try:
            ScoreFunctionFactory.create_score_function(base_cand)
            torsion_name = base_cand
        except Exception:
            torsion_name = requested
    else:
        torsion_name = requested
        cart_cand = f"{requested}_cart"
        try:
            ScoreFunctionFactory.create_score_function(cart_cand)
            cart_name = cart_cand
        except Exception:
            cart_name = requested
    return torsion_name, cart_name, requested


def create_base_scorefunctions(
    scorefxn_name: str | None = None,
) -> tuple[ScoreFunction, ScoreFunction]:
    """Create fresh base torsion and Cartesian score functions (default: ref2015 / ref2015_cart)."""
    torsion_name, cart_name, _ = resolve_scorefunction_names(scorefxn_name)
    return (
        ScoreFunctionFactory.create_score_function(torsion_name),
        ScoreFunctionFactory.create_score_function(cart_name),
    )


def resolve_base_scorefunctions(
    prepared,
    scorefxn_name: str | None = None,
) -> tuple[str, ScoreFunction, ScoreFunction]:
    """Resolve effective scorefunction name and base (torsion, Cartesian) ScoreFunctions."""
    eff_name = scorefxn_name or prepared.scorefxn_name or SCORE_DEFAULT_SCOREFXN
    if (
        (scorefxn_name is not None and scorefxn_name != prepared.scorefxn_name)
        or prepared.base_scorefxn_torsion is None
        or prepared.base_scorefxn_cartesian is None
    ):
        sfxn_t, sfxn_c = create_base_scorefunctions(eff_name)
    else:
        sfxn_t, sfxn_c = prepared.base_scorefxn_torsion, prepared.base_scorefxn_cartesian
    return eff_name, sfxn_t, sfxn_c


def reset_score_weights(
    base_sfxn: ScoreFunction,
    is_cartesian: bool = False,
    weight_overrides: dict[str, float] | None = None,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
) -> ScoreFunction:
    """Clone base score function, apply custom/constraint weights, and apply optional overrides."""
    if coordinate_scale is not None and float(coordinate_scale) < 0.0:
        raise ValueError(f"coordinate_scale must be >= 0 or None (got {coordinate_scale}).")
    scorefxn = base_sfxn.clone()
    scorefxn.set_weight(score_type_from_name("dna_bb_torsion"), DNA_BB_TORSION)
    scorefxn.set_weight(score_type_from_name("rna_torsion"), RNA_TORSION)
    scorefxn.set_weight(score_type_from_name("fa_stack"), FA_STACK)

    if is_cartesian:
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded, 2.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_length, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_angle, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_ring, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_torsion, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_improper, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded_proper, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.pro_close, 0.0)
        scorefxn.set_weight(score_type_from_name("dna_sugar_close"), 0.0)
        scorefxn.set_weight(score_type_from_name("rna_sugar_close"), 0.0)
    else:
        scorefxn.set_weight(rosetta.core.scoring.cart_bonded, 0.0)
        scorefxn.set_weight(rosetta.core.scoring.pro_close, 1.25)
        scorefxn.set_weight(score_type_from_name("dna_sugar_close"), DNA_SUGAR_CLOSE)
        scorefxn.set_weight(score_type_from_name("rna_sugar_close"), RNA_SUGAR_CLOSE)

    scorefxn.set_weight(rosetta.core.scoring.dihedral_constraint, DIHEDRAL)
    scorefxn.set_weight(rosetta.core.scoring.atom_pair_constraint, ATOM_PAIR)
    scorefxn.set_weight(
        rosetta.core.scoring.coordinate_constraint,
        COORDINATE if coordinate_scale is not None else 0.0,
    )
    scorefxn.set_weight(rosetta.core.scoring.angle_constraint, ANGLE)

    if weight_overrides:
        for term_name, weight in weight_overrides.items():
            scorefxn.set_weight(score_type_from_name(term_name), float(weight))

    return scorefxn


def make_dry_pose(pose: Pose, *, include_waters: bool = False) -> Pose:
    """Return a cloned pose with constraints removed and (unless include_waters) waters stripped."""
    clean_pose = pose.clone()
    clean_pose.remove_constraints()
    if not include_waters:
        water_indices = [
            i for i in range(1, clean_pose.total_residue() + 1) if is_water(clean_pose.residue(i))
        ]
        delete_residues_fast(clean_pose, water_indices)
    return clean_pose


_CLEAN_SCOREFXN_CACHE: dict[tuple[Any, str], ScoreFunction] = {}


def _get_clean_scorefxn(
    scorefxn_name: str,
    base_scorefxn: ScoreFunction | None = None,
) -> ScoreFunction:
    """Return an isolated clean ScoreFunction clone without repeated factory construction."""
    if base_scorefxn is not None:
        return base_scorefxn.clone()
    factory = ScoreFunctionFactory.create_score_function
    key = (factory, scorefxn_name)
    cached = _CLEAN_SCOREFXN_CACHE.get(key)
    if cached is None:
        cached = factory(scorefxn_name)
        _CLEAN_SCOREFXN_CACHE[key] = cached
    return cached.clone()


def score_pose_dry(
    pose: Pose,
    scorefxn_name: str = "ref2015_cart",
    *,
    include_waters: bool = False,
    base_scorefxn: ScoreFunction | None = None,
) -> tuple[float, Pose, ScoreFunction]:
    """
    Score a cloned pose (dry by default, or hydrated when include_waters=True)
    with zero side effects.
    """
    scorefxn_clean = _get_clean_scorefxn(scorefxn_name, base_scorefxn=base_scorefxn)
    clean_pose = make_dry_pose(pose, include_waters=include_waters)
    clean_pose.remove_constraints()
    clean_pose.energies().clear()
    score_clean = scorefxn_clean(clean_pose)
    return score_clean, clean_pose, scorefxn_clean


def compute_contact_delta_metrics(
    ref_pose: Pose,
    current_pose: Pose,
    *,
    metal_cutoff: float = METAL_COORDINATION_CUTOFF,
    metal_donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
    ligand_polar_cutoff: float = LIGAND_POLAR_CONTACT_CUTOFF,
    ligand_polar_elements: tuple[str, ...] = LIGAND_POLAR_ELEMENTS,
    include_waters: bool = True,
) -> dict[str, float]:
    """
    Compute translation/rotation-invariant contact distance drift |d_curr - d_ref| (Å)
    for contacts defined on `ref_pose`:
      - Metal coordination contacts (metal -> donor heavy atom <= metal_cutoff)
      - Small-molecule polar contacts (ligand polar heavy atom -> non-metal polar heavy atom
        <= ligand_polar_cutoff)
    """
    n_res = min(current_pose.total_residue(), ref_pose.total_residue())
    metal_donors = {el.upper() for el in metal_donor_elements}
    polar_elems = {el.upper() for el in ligand_polar_elements}

    metal_indices: list[int] = []
    ligand_indices: list[int] = []
    for i in range(1, n_res + 1):
        ref_res = ref_pose.residue(i)
        cur_res = current_pose.residue(i)
        if ref_res.is_virtual_residue() or cur_res.is_virtual_residue():
            continue
        if is_metal(ref_res) and is_metal(cur_res):
            metal_indices.append(i)
        elif is_ligand(ref_res) and is_ligand(cur_res):
            ligand_indices.append(i)

    metal_dds: list[float] = []
    for m_idx in metal_indices:
        ref_m = ref_pose.residue(m_idx)
        cur_m = current_pose.residue(m_idx)
        ref_m_xyz = ref_m.xyz(1)
        cur_m_xyz = cur_m.xyz(1)

        for r_idx in range(1, n_res + 1):
            if r_idx == m_idx:
                continue
            ref_r = ref_pose.residue(r_idx)
            cur_r = current_pose.residue(r_idx)
            if ref_r.is_virtual_residue() or cur_r.is_virtual_residue():
                continue
            if not include_waters and (is_water(ref_r) or is_water(cur_r)):
                continue
            if ref_r.name3().strip() != cur_r.name3().strip():
                continue
            if ref_m_xyz.distance(ref_r.nbr_atom_xyz()) > (ref_r.nbr_radius() + metal_cutoff + 2.0):
                continue

            n_heavy = min(ref_r.nheavyatoms(), cur_r.nheavyatoms())
            for a_idx in range(1, n_heavy + 1):
                if ref_r.atom_type(a_idx).element().upper() not in metal_donors:
                    continue
                d_ref = (ref_r.xyz(a_idx) - ref_m_xyz).norm()
                if d_ref <= metal_cutoff:
                    d_cur = (cur_r.xyz(a_idx) - cur_m_xyz).norm()
                    metal_dds.append(abs(float(d_cur - d_ref)))

    ligand_polar_dds: list[float] = []
    for l_idx in ligand_indices:
        ref_l = ref_pose.residue(l_idx)
        cur_l = current_pose.residue(l_idx)
        n_heavy_l = min(ref_l.nheavyatoms(), cur_l.nheavyatoms())
        lig_polar_atoms = [
            a
            for a in range(1, n_heavy_l + 1)
            if ref_l.atom_type(a).element().upper() in polar_elems
        ]
        if not lig_polar_atoms:
            continue

        for r_idx in range(1, n_res + 1):
            if r_idx == l_idx:
                continue
            ref_r = ref_pose.residue(r_idx)
            cur_r = current_pose.residue(r_idx)
            if ref_r.is_virtual_residue() or cur_r.is_virtual_residue() or is_metal(ref_r):
                continue
            if is_ligand(ref_r) and r_idx <= l_idx:
                continue
            if not include_waters and (is_water(ref_r) or is_water(cur_r)):
                continue
            if ref_r.name3().strip() != cur_r.name3().strip():
                continue
            if ref_l.nbr_atom_xyz().distance(ref_r.nbr_atom_xyz()) > (
                ref_l.nbr_radius() + ref_r.nbr_radius() + ligand_polar_cutoff + 2.0
            ):
                continue

            n_heavy_r = min(ref_r.nheavyatoms(), cur_r.nheavyatoms())
            partner_polar_atoms = [
                a
                for a in range(1, n_heavy_r + 1)
                if ref_r.atom_type(a).element().upper() in polar_elems
            ]
            if not partner_polar_atoms:
                continue

            for a_l in lig_polar_atoms:
                xyz_l_ref = ref_l.xyz(a_l)
                xyz_l_cur = cur_l.xyz(a_l)
                for a_r in partner_polar_atoms:
                    d_ref = (xyz_l_ref - ref_r.xyz(a_r)).norm()
                    if 1.9 <= d_ref <= ligand_polar_cutoff:
                        d_cur = (xyz_l_cur - cur_r.xyz(a_r)).norm()
                        ligand_polar_dds.append(abs(float(d_cur - d_ref)))

    metrics: dict[str, float] = {}
    if metal_dds:
        metrics["metal_contact_mean_dd"] = float(sum(metal_dds) / len(metal_dds))
        metrics["metal_contact_max_dd"] = float(max(metal_dds))
    if ligand_polar_dds:
        metrics["ligand_polar_contact_mean_dd"] = float(
            sum(ligand_polar_dds) / len(ligand_polar_dds)
        )
        metrics["ligand_polar_contact_max_dd"] = float(max(ligand_polar_dds))
    return metrics


def _aligned_ca_rmsd(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Compute Kabsch-aligned RMSD between two (N, 3) coordinate arrays."""
    if coords_a.shape[0] == 0:
        return 0.0
    ca = coords_a - np.mean(coords_a, axis=0)
    cb = coords_b - np.mean(coords_b, axis=0)
    if coords_a.shape[0] >= 3:
        h = cb.T @ ca
        u, _, vt = np.linalg.svd(h)
        det_sign = -1.0 if np.linalg.det(vt.T @ u.T) < 0.0 else 1.0
        rot = vt.T @ np.diag([1.0, 1.0, det_sign]) @ u.T
        cb = cb @ rot.T
    return float(np.sqrt(np.mean(np.sum((ca - cb) ** 2, axis=1))))


def _aligned_ca_rmsd_by_pdb_key(ref_pose: Pose, cur_pose: Pose) -> float:
    """Kabsch-aligned protein Cα RMSD matched by (chain, resnum, icode) PDB key."""
    ref_ca: dict[tuple[str, int, str], list[float]] = {}
    for i in range(1, ref_pose.total_residue() + 1):
        res = ref_pose.residue(i)
        if res.is_protein() and not is_chromophore(res) and res.has("CA"):
            v = res.xyz("CA")
            ref_ca[residue_pdb_key(ref_pose, i)] = [v.x, v.y, v.z]

    pts_a: list[list[float]] = []
    pts_b: list[list[float]] = []
    for i in range(1, cur_pose.total_residue() + 1):
        res = cur_pose.residue(i)
        if res.is_protein() and not is_chromophore(res) and res.has("CA"):
            key = residue_pdb_key(cur_pose, i)
            if key in ref_ca:
                v = res.xyz("CA")
                pts_a.append(ref_ca[key])
                pts_b.append([v.x, v.y, v.z])

    if not pts_a:
        return 0.0
    return _aligned_ca_rmsd(
        np.asarray(pts_a, dtype=np.float64),
        np.asarray(pts_b, dtype=np.float64),
    )


def _aligned_interface_rmsd_by_pdb_key(ref_pose: Pose, cur_pose: Pose) -> float:
    """Kabsch-aligned interface RMSD with protein Cα, nucleic C4'/P, and heavy-atom fallbacks."""
    # Priority 1: protein CA (excluding chromophores)
    ref_ca: dict[tuple[str, int, str], list[float]] = {}
    for i in range(1, ref_pose.total_residue() + 1):
        res = ref_pose.residue(i)
        if res.is_protein() and not is_chromophore(res) and res.has("CA"):
            v = res.xyz("CA")
            ref_ca[residue_pdb_key(ref_pose, i)] = [v.x, v.y, v.z]

    pts_a: list[list[float]] = []
    pts_b: list[list[float]] = []
    for i in range(1, cur_pose.total_residue() + 1):
        res = cur_pose.residue(i)
        if res.is_protein() and not is_chromophore(res) and res.has("CA"):
            key = residue_pdb_key(cur_pose, i)
            if key in ref_ca:
                v = res.xyz("CA")
                pts_a.append(ref_ca[key])
                pts_b.append([v.x, v.y, v.z])
    if pts_a:
        return _aligned_ca_rmsd(
            np.asarray(pts_a, dtype=np.float64),
            np.asarray(pts_b, dtype=np.float64),
        )

    # Priority 2: nucleic backbone C4' (or P fallback)
    ref_nuc: dict[tuple[str, int, str], object] = {}
    for i in range(1, ref_pose.total_residue() + 1):
        res = ref_pose.residue(i)
        if res.is_DNA() or res.is_RNA():
            ref_nuc[residue_pdb_key(ref_pose, i)] = res

    for i in range(1, cur_pose.total_residue() + 1):
        res = cur_pose.residue(i)
        if res.is_DNA() or res.is_RNA():
            key = residue_pdb_key(cur_pose, i)
            ref_res = ref_nuc.get(key)
            if ref_res is None:
                continue
            atom_name: str | None = None
            if ref_res.has("C4'") and res.has("C4'"):  # type: ignore[attr-defined]
                atom_name = "C4'"
            elif ref_res.has("P") and res.has("P"):  # type: ignore[attr-defined]
                atom_name = "P"
            if atom_name is not None:
                va = ref_res.xyz(atom_name)  # type: ignore[attr-defined]
                vb = res.xyz(atom_name)
                pts_a.append([va.x, va.y, va.z])
                pts_b.append([vb.x, vb.y, vb.z])
    if pts_a:
        return _aligned_ca_rmsd(
            np.asarray(pts_a, dtype=np.float64),
            np.asarray(pts_b, dtype=np.float64),
        )

    # Priority 3: non-virtual, non-water heavy atoms
    ref_heavy: dict[tuple[str, int, str, str], list[float]] = {}
    for i in range(1, ref_pose.total_residue() + 1):
        res = ref_pose.residue(i)
        if res.is_virtual_residue() or is_water(res):
            continue
        rkey = residue_pdb_key(ref_pose, i)
        for a in range(1, res.nheavyatoms() + 1):
            v = res.xyz(a)
            ref_heavy[(*rkey, res.atom_name(a).strip())] = [v.x, v.y, v.z]

    for i in range(1, cur_pose.total_residue() + 1):
        res = cur_pose.residue(i)
        if res.is_virtual_residue() or is_water(res):
            continue
        rkey = residue_pdb_key(cur_pose, i)
        for a in range(1, res.nheavyatoms() + 1):
            akey = (*rkey, res.atom_name(a).strip())
            if akey in ref_heavy:
                v = res.xyz(a)
                pts_a.append(ref_heavy[akey])
                pts_b.append([v.x, v.y, v.z])
    if not pts_a:
        return 0.0
    return _aligned_ca_rmsd(
        np.asarray(pts_a, dtype=np.float64),
        np.asarray(pts_b, dtype=np.float64),
    )


def compute_rmsd_metrics(
    ref_pose: Pose,
    current_pose: Pose,
) -> dict[str, float]:
    """Compute per-class RMSD metrics (Å) between `ref_pose` and `current_pose`."""
    prot_heavy_d2: list[float] = []
    chrom_heavy_d2: list[float] = []
    nuc_heavy_d2: list[float] = []
    lig_heavy_d2: list[float] = []
    all_heavy_d2: list[float] = []

    n_res = min(current_pose.total_residue(), ref_pose.total_residue())
    for i in range(1, n_res + 1):
        res = current_pose.residue(i)
        ref_res = ref_pose.residue(i)
        if res.is_virtual_residue() or ref_res.is_virtual_residue() or is_water(res):
            continue

        if is_metal(res):
            all_heavy_d2.append((res.xyz(1) - ref_res.xyz(1)).norm_squared())
        elif is_chromophore(res):
            for a in range(1, min(res.nheavyatoms(), ref_res.nheavyatoms()) + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                chrom_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif is_ligand(res):
            for a in range(1, min(res.nheavyatoms(), ref_res.nheavyatoms()) + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                lig_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif res.is_DNA() or res.is_RNA():
            for a in range(1, min(res.nheavyatoms(), ref_res.nheavyatoms()) + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                nuc_heavy_d2.append(d2)
                all_heavy_d2.append(d2)
        elif res.is_protein():
            for a in range(1, min(res.nheavyatoms(), ref_res.nheavyatoms()) + 1):
                d2 = (res.xyz(a) - ref_res.xyz(a)).norm_squared()
                prot_heavy_d2.append(d2)
                all_heavy_d2.append(d2)

    metrics: dict[str, float] = {}
    if prot_heavy_d2:
        if ref_pose is current_pose:
            ca_aligned = 0.0
        else:
            try:
                ca_aligned = float(rosetta.core.scoring.CA_rmsd(ref_pose, current_pose))
            except Exception:
                ca_aligned = _aligned_ca_rmsd_by_pdb_key(ref_pose, current_pose)
            if not math.isfinite(ca_aligned):
                ca_aligned = _aligned_ca_rmsd_by_pdb_key(ref_pose, current_pose)
        metrics["ca_rmsd"] = ca_aligned
        metrics["protein_heavy_rmsd"] = math.sqrt(sum(prot_heavy_d2) / len(prot_heavy_d2))
    if chrom_heavy_d2:
        metrics["chromophore_rmsd"] = math.sqrt(sum(chrom_heavy_d2) / len(chrom_heavy_d2))
    if nuc_heavy_d2:
        metrics["nucleic_heavy_rmsd"] = math.sqrt(sum(nuc_heavy_d2) / len(nuc_heavy_d2))
    if lig_heavy_d2:
        metrics["ligand_heavy_rmsd"] = math.sqrt(sum(lig_heavy_d2) / len(lig_heavy_d2))
    metrics.update(compute_contact_delta_metrics(ref_pose, current_pose))
    metrics["overall_heavy_rmsd"] = (
        math.sqrt(sum(all_heavy_d2) / len(all_heavy_d2)) if all_heavy_d2 else 0.0
    )
    return metrics


@overload
def score_and_report_dry(
    pose: Pose,
    initial: Pose | None = ...,
    terms: Any = ...,
    leading_blank: bool = ...,
    scorefxn_name: str = ...,
    verbose: bool = ...,
    show_rmsd: bool = ...,
    include_waters: bool = ...,
    header: str = ...,
    pre_scored: tuple[float, Pose, ScoreFunction] | None = ...,
    return_breakdown: Literal[False] = False,
) -> tuple[float, Any]: ...


@overload
def score_and_report_dry(
    pose: Pose,
    initial: Pose | None = ...,
    terms: Any = ...,
    leading_blank: bool = ...,
    scorefxn_name: str = ...,
    verbose: bool = ...,
    show_rmsd: bool = ...,
    include_waters: bool = ...,
    header: str = ...,
    pre_scored: tuple[float, Pose, ScoreFunction] | None = ...,
    *,
    return_breakdown: Literal[True],
) -> tuple[float, Any, dict[str, float], dict[str, float]]: ...


def score_and_report_dry(
    pose: Pose,
    initial: Pose | None = None,
    terms=None,
    leading_blank: bool = False,
    scorefxn_name: str = "ref2015_cart",
    verbose: bool = True,
    show_rmsd: bool = True,
    include_waters: bool = False,
    header: str = "SCORE DECOMPOSITION",
    pre_scored: tuple[float, Pose, ScoreFunction] | None = None,
    return_breakdown: bool = False,
):
    """
    Score a clean pose (dry unless include_waters=True) and optionally print
    decomposition + RMSD.
    """
    if pre_scored is not None:
        score_clean, pose_for_scoring, scorefxn_clean = pre_scored
    else:
        score_clean, pose_for_scoring, scorefxn_clean = score_pose_dry(
            pose, scorefxn_name=scorefxn_name, include_waters=include_waters
        )

    if terms is None:
        terms = scorefxn_clean.get_nonzero_weighted_scoretypes()

    term_rows = [
        (
            str(term).replace("ScoreType.", ""),
            float(
                scorefxn_clean.get_weight(term) * pose_for_scoring.energies().total_energies()[term]
            ),
        )
        for term in terms
    ]
    rmsd_metrics = (
        compute_rmsd_metrics(initial, pose)
        if (
            initial is not None
            and (return_breakdown or (verbose and show_rmsd and pose is not initial))
        )
        else {}
    )

    if verbose:
        clean_header = header.strip().rstrip(":")
        if clean_header.startswith("=== ") and clean_header.endswith(" ==="):
            clean_header = clean_header[4:-4]
        print_section(clean_header, leading_blank=leading_blank, trailing_blank=True)
        print(
            format_table(
                ("Term", "Score (REU)"),
                [(term_name, f"{weighted_val:.3f}") for term_name, weighted_val in term_rows],
                alignments=("<", ">"),
                footer_row=("Total score", f"{score_clean:.3f}"),
            ),
            flush=True,
        )
        if show_rmsd and initial is not None and pose is not initial:
            print_rmsd_report(rmsd_metrics, leading_blank=True)

    if return_breakdown:
        return score_clean, terms, dict(term_rows), rmsd_metrics
    return score_clean, terms


def _score_subpose_with_map(
    pose: Pose,
    res_indices: Iterable[int],
    scorefxn: ScoreFunction,
) -> tuple[float, Pose, list[int]]:
    """Extract residue subpose, score cleanly, and return (score, subpose, ordered_full_indices)."""
    ordered = sorted({int(i) for i in res_indices})
    subpose = extract_subpose_by_residues(pose, ordered)
    subpose.remove_constraints()
    subpose.energies().clear()
    score = float(scorefxn(subpose))
    return score, subpose, ordered


def compute_interface_metrics(
    pose_complexed: Pose,
    pose_separated: Pose,
    interface_config: dict[str, dict],
    interface_residues_dict: dict[str, dict],
    scorefxn: ScoreFunction,
    *,
    include_waters: bool = False,
    verbose: bool = True,
) -> dict[str, dict]:
    """
    Compute ΔG, exact additive per-residue ΔG (bound - sep = pair + reorg),
    interface size, and residue composition.
    """
    results: dict[str, dict] = {}
    active_terms = list(scorefxn.get_nonzero_weighted_scoretypes())

    for interface_name, config in interface_config.items():
        group_a = config["group_a"]
        group_b = config["group_b"]

        res_a_c = sorted(get_residues_by_chain(pose_complexed, group_a))
        res_b_c = sorted(get_residues_by_chain(pose_complexed, group_b))
        res_a_s = sorted(get_residues_by_chain(pose_separated, group_a))
        res_b_s = sorted(get_residues_by_chain(pose_separated, group_b))

        waters_a_c: list[int] = []
        waters_b_c: list[int] = []
        if include_waters:
            waters_a_c, waters_b_c = partition_interface_waters(pose_complexed, group_a, group_b)
            waters_a_s, waters_b_s = partition_interface_waters(pose_separated, group_a, group_b)
            idx_comp = res_a_c + res_b_c + waters_a_c + waters_b_c
            idx_a_sep = res_a_s + waters_a_s
            idx_b_sep = res_b_s + waters_b_s
        else:
            idx_comp = res_a_c + res_b_c
            idx_a_sep = res_a_s
            idx_b_sep = res_b_s

        complexed_score, subpose_complexed, ord_comp = _score_subpose_with_map(
            pose_complexed, idx_comp, scorefxn
        )
        group_a_score_sep, subpose_a_sep, ord_a_sep = _score_subpose_with_map(
            pose_separated, idx_a_sep, scorefxn
        )
        group_b_score_sep, subpose_b_sep, ord_b_sep = _score_subpose_with_map(
            pose_separated, idx_b_sep, scorefxn
        )
        separated_score = group_a_score_sep + group_b_score_sep
        delta_g = complexed_score - separated_score

        # Exact bound - separated energy per residue
        # (sums identically to delta_g for decomposable scorefxns)
        e_comp_by_full = {
            full_idx: float(subpose_complexed.energies().residue_total_energy(sub_i))
            for sub_i, full_idx in enumerate(ord_comp, start=1)
        }
        e_sep_by_full = {
            full_idx: float(subpose_a_sep.energies().residue_total_energy(sub_i))
            for sub_i, full_idx in enumerate(ord_a_sep, start=1)
        }
        e_sep_by_full.update(
            {
                full_idx: float(subpose_b_sep.energies().residue_total_energy(sub_i))
                for sub_i, full_idx in enumerate(ord_b_sep, start=1)
            }
        )

        all_full_indices = sorted(set(e_comp_by_full) | set(e_sep_by_full))
        all_residue_total_dg = {
            f: e_comp_by_full.get(f, 0.0) - e_sep_by_full.get(f, 0.0) for f in all_full_indices
        }

        # Direct cross-interface two-body interaction energy (uses all active scorefxn terms)
        orig_residues = list(interface_residues_dict[interface_name]["residues"])
        orig_set = set(orig_residues)
        full_to_sub = {full_idx: sub_i for sub_i, full_idx in enumerate(ord_comp, start=1)}
        missing = [f for f in orig_residues if f not in full_to_sub]
        if missing and verbose:
            print_warn(
                f"{len(missing)} residues could not be mapped into subpose "
                f"for interface '{interface_name}': {sorted(missing)}"
            )

        weights = scorefxn.weights()
        eg = subpose_complexed.energies().energy_graph()

        set_a_c = set(res_a_c) | (set(waters_a_c) if include_waters else set())
        set_b_c = set(res_b_c) | (set(waters_b_c) if include_waters else set())
        side_a_full = [f for f in ord_comp if f in set_a_c]
        side_b_full = [f for f in ord_comp if f in set_b_c]

        pair_all = {f: 0.0 for f in all_full_indices}
        for full_r in side_a_full:
            sub_r = full_to_sub[full_r]
            for full_p in side_b_full:
                if full_r == full_p:
                    continue
                sub_p = full_to_sub[full_p]
                edge = eg.find_energy_edge(sub_r, sub_p)
                if edge is None:
                    continue
                emap = edge.fill_energy_map()
                weighted_sum = sum(emap[st] * weights[st] for st in active_terms)
                if weighted_sum != 0.0:
                    half = weighted_sum * 0.5
                    pair_all[full_r] += half
                    pair_all[full_p] += half

        per_residue_dg = {f: all_residue_total_dg.get(f, 0.0) for f in orig_residues}
        per_residue_pair_dg = {f: pair_all.get(f, 0.0) for f in orig_residues}
        per_residue_reorg_dg = {
            f: per_residue_dg[f] - per_residue_pair_dg[f] for f in orig_residues
        }
        interface_res_sum = sum(per_residue_dg.values())
        non_interface_reorg = sum(v for f, v in all_residue_total_dg.items() if f not in orig_set)
        whole_body_residual = delta_g - (interface_res_sum + non_interface_reorg)

        subpose_indices = [full_to_sub[f] for f in orig_residues if f in full_to_sub]
        comp = (
            residue_composition(subpose_indices, subpose_complexed)
            if subpose_indices
            else {"hydrophobic": 0, "polar": 0, "charged": 0}
        )

        results[interface_name] = {
            "interface_ΔG": delta_g,
            "complexed_score": complexed_score,
            "separated_score": separated_score,
            "group_a_score_sep": group_a_score_sep,
            "group_b_score_sep": group_b_score_sep,
            "per_residue_ΔG": per_residue_dg,
            "per_residue_pair_ΔG": per_residue_pair_dg,
            "per_residue_reorg_ΔG": per_residue_reorg_dg,
            "interface_res_sum": interface_res_sum,
            "non_interface_reorg": non_interface_reorg,
            "whole_body_residual": whole_body_residual,
            "size": len(orig_residues),
            "composition": comp,
            "chains": (group_a, group_b),
            "residues": orig_residues,
        }
    return results


def score_subpose_residues(
    pose: Pose,
    res_indices: Iterable[int],
    scorefxn: ScoreFunction,
) -> float:
    """Extract residue subpose, clear constraints/energies, and return its score in REU."""
    subpose = extract_subpose_by_residues(pose, res_indices)
    subpose.remove_constraints()
    subpose.energies().clear()
    return float(scorefxn(subpose))


def score_subpose_chains(
    pose: Pose,
    chain_list: Iterable[str],
    scorefxn: ScoreFunction,
    *,
    exclude_waters: bool = True,
) -> float:
    """Extract dry chain subpose, clear constraints/energies, and return its score in REU."""
    subpose = extract_subpose_by_chains(pose, chain_list, exclude_waters=exclude_waters)
    subpose.remove_constraints()
    subpose.energies().clear()
    return float(scorefxn(subpose))


def compute_dock_metrics(
    pose: Pose,
    initial_subpose: Pose,
    group_a: list[str],
    group_b: list[str],
    scorefxn_clean: ScoreFunction,
    *,
    include_waters: bool = False,
) -> dict[str, float]:
    """Evaluate InterfaceAnalyzerMover metrics (dG_separated, sc, dSASA, hb_bb, fa_rep, rmsd)."""
    combined_chains = list(group_a) + list(group_b)
    if include_waters:
        waters_a, waters_b = partition_interface_waters(pose, group_a, group_b)
        if not waters_a and not waters_b:
            dry_pose = extract_subpose_by_chains(pose, combined_chains, exclude_waters=True)
            interface_str = f"{''.join(group_a)}_{''.join(group_b)}"
        else:
            used = set(combined_chains)
            free_cids = [c for c in CHAIN_ID_POOL if c not in used]
            need_cids = int(bool(waters_a)) + int(bool(waters_b))
            if len(free_cids) < need_cids:
                raise RuntimeError(
                    f"Insufficient free PDB chain IDs to separate interface waters "
                    f"(need {need_cids}, available {len(free_cids)})."
                )
            wa_cid = free_cids[0] if waters_a else ""
            wb_cid = free_cids[1 if waters_a else 0] if waters_b else ""

            def _append_with_pdb_info(
                dst: Pose, src: Pose, override_chain: str | None = None
            ) -> None:
                start_idx = dst.total_residue()
                if override_chain is not None:
                    for r in range(1, src.total_residue() + 1):
                        dst.append_residue_by_jump(src.residue(r), 1, "", "", r == 1)
                else:
                    dst_disulfs = _get_disulfide_pairs(dst)
                    src_disulfs = _get_disulfide_pairs(src)
                    append_pose_to_pose(dst, src, True)
                    if dst_disulfs or src_disulfs:
                        _restore_disulfides(
                            dst,
                            dst_disulfs
                            + [(start_idx + r1, start_idx + r2) for r1, r2 in src_disulfs],
                        )
                dst_info = dst.pdb_info()
                src_info = src.pdb_info()
                if dst_info is None:
                    return
                for r in range(1, src.total_residue() + 1):
                    cid = (
                        override_chain
                        if override_chain is not None
                        else (src_info.chain(r) if src_info is not None else str(src.chain(r)))
                    )
                    rnum = (
                        r
                        if override_chain is not None
                        else (src_info.number(r) if src_info is not None else r)
                    )
                    ic = (
                        " "
                        if override_chain is not None
                        else ((src_info.icode(r) or " ") if src_info is not None else " ")
                    )
                    dst_info.set_resinfo(start_idx + r, cid[0], int(rnum), ic[0])
                dst_info.obsolete(False)

            dry_pose = extract_subpose_by_chains(pose, group_a, exclude_waters=True)
            if waters_a:
                _append_with_pdb_info(
                    dry_pose, extract_subpose_by_residues(pose, waters_a), override_chain=wa_cid
                )
            _append_with_pdb_info(
                dry_pose, extract_subpose_by_chains(pose, group_b, exclude_waters=True)
            )
            if waters_b:
                _append_with_pdb_info(
                    dry_pose, extract_subpose_by_residues(pose, waters_b), override_chain=wb_cid
                )
            interface_str = f"{''.join(group_a)}{wa_cid}_{''.join(group_b)}{wb_cid}"
    else:
        dry_pose = extract_subpose_by_chains(pose, combined_chains, exclude_waters=True)
        interface_str = f"{''.join(group_a)}_{''.join(group_b)}"

    dry_pose.remove_constraints()
    dry_pose.energies().clear()
    total_score = float(scorefxn_clean(dry_pose))

    te = dry_pose.energies().total_energies()
    weights = scorefxn_clean.weights()
    hbond_bb = float(
        weights[rosetta.core.scoring.hbond_sr_bb] * te[rosetta.core.scoring.hbond_sr_bb]
        + weights[rosetta.core.scoring.hbond_lr_bb] * te[rosetta.core.scoring.hbond_lr_bb]
    )
    fa_rep_val = float(weights[rosetta.core.scoring.fa_rep] * te[rosetta.core.scoring.fa_rep])
    iam = InterfaceAnalyzerMover()
    iam.set_interface(interface_str)
    iam.set_pack_separated(False)
    iam.set_compute_interface_energy(True)
    iam.set_compute_interface_sc(True)
    iam.set_scorefunction(scorefxn_clean)
    iam.apply(dry_pose)

    dsasa = float(iam.get_interface_delta_sasa())
    ie = float(iam.get_interface_dG())
    sc_val = float(iam.get_all_data().sc_value)
    nres_int = int(iam.get_num_interface_residues()) or (
        max(0, int(dsasa / 50.0)) if math.isfinite(dsasa) else 0
    )
    rmsd_pose = (
        extract_subpose_by_chains(pose, combined_chains, exclude_waters=True)
        if include_waters
        else dry_pose
    )
    has_protein_ca = any(
        rmsd_pose.residue(i).is_protein()
        and not is_chromophore(rmsd_pose.residue(i))
        and rmsd_pose.residue(i).has("CA")
        for i in range(1, rmsd_pose.total_residue() + 1)
    )
    rmsd = float("nan")
    if has_protein_ca:
        try:
            rmsd = float(rosetta.core.scoring.CA_rmsd(initial_subpose, rmsd_pose))
        except Exception:
            rmsd = float("nan")
    if not math.isfinite(rmsd):
        rmsd = _aligned_interface_rmsd_by_pdb_key(initial_subpose, rmsd_pose)

    return {
        "total_score": total_score,
        "interface_energy": ie,
        "sc": sc_val,
        "dSASA": dsasa,
        "nres_int": nres_int,
        "hbond_bb": hbond_bb,
        "fa_rep": fa_rep_val,
        "rmsd": rmsd,
    }


def compare_interface_metrics(
    wt_metrics: dict[str, float],
    mut_metrics: dict[str, float],
) -> dict:
    """Build WT-vs-Mutant interface comparison dictionary with Δi_e, Δs_c, and ΔdSASA."""
    return {
        "wt": wt_metrics,
        "mut": mut_metrics,
        "ddg_ie": mut_metrics["interface_energy"] - wt_metrics["interface_energy"],
        "d_sc": mut_metrics["sc"] - wt_metrics["sc"],
        "d_dsasa": mut_metrics["dSASA"] - wt_metrics["dSASA"],
    }


def compute_per_residue_energies(
    dry_pose: Pose,
    scorefxn: ScoreFunction,
    *,
    include_waters: bool = False,
) -> list[dict]:
    """Extract weighted per-residue total and key component energies from an already-scored pose."""
    energies = dry_pose.energies()
    weights = scorefxn.weights()
    st = rosetta.core.scoring

    rows: list[dict] = []
    for i in range(1, dry_pose.total_residue() + 1):
        res = dry_pose.residue(i)
        if res.is_virtual_residue() or (not include_waters and is_water(res)):
            continue
        chain, resnum, icode = residue_pdb_key(dry_pose, i)
        emap = energies.residue_total_energies(i)

        def _w(term, emap=emap) -> float:
            return float(emap[term] * weights[term]) if weights[term] != 0.0 else 0.0

        hbond_sum = _w(st.hbond_sr_bb) + _w(st.hbond_lr_bb) + _w(st.hbond_bb_sc) + _w(st.hbond_sc)
        rows.append(
            {
                "res_idx": i,
                "key": (chain, resnum, icode),
                "chain": chain,
                "resnum": resnum,
                "icode": icode,
                "name1": res.name1(),
                "name3": res.name3().strip(),
                "is_ptm": is_ptm(res),
                "label": _residue_display_label(res, resnum, icode),
                "is_protein": bool(res.is_protein() and not is_chromophore(res)),
                "total": float(energies.residue_total_energy(i)),
                "ref": _w(st.ref),
                "fa_atr": _w(st.fa_atr),
                "fa_rep": _w(st.fa_rep),
                "fa_sol": _w(st.fa_sol),
                "fa_elec": _w(st.fa_elec),
                "hbond": hbond_sum,
                "fa_dun": _w(st.fa_dun),
                "cart_bonded": _w(st.cart_bonded),
            }
        )
    return rows


def compute_pose_ddg(
    wt_pose: Pose,
    mut_pose: Pose,
    *,
    scorefxn_name: str = SCORE_DEFAULT_SCOREFXN,
    shell_cutoff: float = DDG_LOCAL_SHELL_CUTOFF,
    include_waters: bool = False,
    shell_seed_keys: Iterable[tuple[str, int, str]] | None = None,
) -> dict:
    """Score WT and Mutant poses and compute whole-pose, shell, and per-residue ΔΔG (Mut - WT)."""
    wt_score, dry_wt, sfxn = score_pose_dry(
        wt_pose, scorefxn_name=scorefxn_name, include_waters=include_waters
    )
    mut_score, dry_mut, _ = score_pose_dry(
        mut_pose,
        scorefxn_name=scorefxn_name,
        include_waters=include_waters,
        base_scorefxn=sfxn,
    )

    terms = sfxn.get_nonzero_weighted_scoretypes()
    wt_te = dry_wt.energies().total_energies()
    mut_te = dry_mut.energies().total_energies()
    term_breakdown: list[dict] = []
    for term in terms:
        w = float(sfxn.get_weight(term))
        wt_val = w * float(wt_te[term])
        mut_val = w * float(mut_te[term])
        term_breakdown.append(
            {
                "term": str(term).replace("ScoreType.", ""),
                "wt": wt_val,
                "mut": mut_val,
                "ddg": mut_val - wt_val,
            }
        )

    # Extract per-residue energies before any neighbor-graph queries
    wt_res_rows = compute_per_residue_energies(dry_wt, sfxn, include_waters=include_waters)
    mut_res_rows = compute_per_residue_energies(dry_mut, sfxn, include_waters=include_waters)

    wt_by_key = {r["key"]: r for r in wt_res_rows}
    mut_by_key = {r["key"]: r for r in mut_res_rows}

    common_keys = [r["key"] for r in wt_res_rows if r["key"] in mut_by_key]
    wt_only_rows = [r for r in wt_res_rows if r["key"] not in mut_by_key]
    mut_only_rows = [r for r in mut_res_rows if r["key"] not in wt_by_key]

    mutated_keys: set[tuple[str, int, str]] = set()
    for k in common_keys:
        if wt_by_key[k]["name3"].upper() != mut_by_key[k]["name3"].upper() or wt_by_key[k].get(
            "is_ptm", False
        ) != mut_by_key[k].get("is_ptm", False):
            mutated_keys.add(k)

    # Local shell: union of residues within `shell_cutoff` Å of mutated sites in WT and Mutant
    seed_keys = mutated_keys if mutated_keys else (set(shell_seed_keys or ()) & set(common_keys))
    shell_keys: set[tuple[str, int, str]] = set(seed_keys)
    if seed_keys and shell_cutoff > 0.0:
        wt_mut_indices = [wt_by_key[k]["res_idx"] for k in seed_keys]
        mut_mut_indices = [mut_by_key[k]["res_idx"] for k in seed_keys]
        wt_shell_idx = get_residues_within_cutoff(
            dry_wt,
            wt_mut_indices,
            shell_cutoff,
            include_targets=True,
            exclude_virtual=True,
            exclude_waters=not include_waters,
        )
        mut_shell_idx = get_residues_within_cutoff(
            dry_mut,
            mut_mut_indices,
            shell_cutoff,
            include_targets=True,
            exclude_virtual=True,
            exclude_waters=not include_waters,
        )
        shell_keys |= {residue_pdb_key(dry_wt, i) for i in wt_shell_idx}
        shell_keys |= {residue_pdb_key(dry_mut, i) for i in mut_shell_idx}

    per_residue_ddg: list[dict] = []
    ca_wt_pts: list[list[float]] = []
    ca_mut_pts: list[list[float]] = []

    for k in common_keys:
        w_r = wt_by_key[k]
        m_r = mut_by_key[k]
        is_mut = k in mutated_keys
        in_shell = k in shell_keys
        if is_mut:
            if w_r["is_protein"] and m_r["is_protein"]:
                res_lbl = f"{w_r['name1']}{w_r['resnum']}{w_r['icode']}{m_r['name1']}"
            else:
                res_lbl = f"{w_r['label']}->{m_r['label']}"
        else:
            res_lbl = w_r["label"]

        ddg_val = m_r["total"] - w_r["total"]
        d_ref = m_r["ref"] - w_r["ref"]
        per_residue_ddg.append(
            {
                "key": k,
                "chain": w_r["chain"],
                "residue": res_lbl,
                "wt_label": w_r["label"],
                "mut_label": m_r["label"],
                "wt": w_r["total"],
                "mut": m_r["total"],
                "ddg": ddg_val,
                "d_ref": d_ref,
                "ddg_no_ref": ddg_val - d_ref,
                "d_fa_atr": m_r["fa_atr"] - w_r["fa_atr"],
                "d_fa_rep": m_r["fa_rep"] - w_r["fa_rep"],
                "d_fa_sol": m_r["fa_sol"] - w_r["fa_sol"],
                "d_fa_elec": m_r["fa_elec"] - w_r["fa_elec"],
                "d_hbond": m_r["hbond"] - w_r["hbond"],
                "d_fa_dun": m_r["fa_dun"] - w_r["fa_dun"],
                "is_mutated": is_mut,
                "in_shell": in_shell,
            }
        )

        wt_res = dry_wt.residue(w_r["res_idx"])
        mut_res = dry_mut.residue(m_r["res_idx"])
        if w_r["is_protein"] and m_r["is_protein"] and wt_res.has("CA") and mut_res.has("CA"):
            vw = wt_res.xyz("CA")
            vm = mut_res.xyz("CA")
            ca_wt_pts.append([vw.x, vw.y, vw.z])
            ca_mut_pts.append([vm.x, vm.y, vm.z])

    ca_rmsd = _aligned_ca_rmsd(
        np.asarray(ca_wt_pts, dtype=np.float64) if ca_wt_pts else np.empty((0, 3)),
        np.asarray(ca_mut_pts, dtype=np.float64) if ca_mut_pts else np.empty((0, 3)),
    )

    mut_rows = [r for r in per_residue_ddg if r["is_mutated"]]
    shell_rows = [r for r in per_residue_ddg if r["in_shell"]]
    remote_rows = [r for r in per_residue_ddg if not r["in_shell"]]

    return {
        "scorefxn_name": scorefxn_name,
        "wt_score": float(wt_score),
        "mut_score": float(mut_score),
        "total_ddg": float(mut_score - wt_score),
        "term_breakdown": term_breakdown,
        "per_residue": per_residue_ddg,
        "mutated_residues": mut_rows,
        "shell_cutoff": float(shell_cutoff),
        "mut_site_ddg": sum(r["ddg"] for r in mut_rows),
        "mut_site_d_ref": sum(r["d_ref"] for r in mut_rows),
        "shell_ddg": sum(r["ddg"] for r in shell_rows),
        "shell_nres": len(shell_rows),
        "remote_ddg": sum(r["ddg"] for r in remote_rows),
        "remote_nres": len(remote_rows),
        "wt_only_rows": wt_only_rows,
        "mut_only_rows": mut_only_rows,
        "ca_rmsd": ca_rmsd,
    }
