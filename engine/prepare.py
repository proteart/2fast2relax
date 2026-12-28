from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field

import pyrosetta
from pyrosetta import PyMOLMover, init
from pyrosetta.rosetta.core.chemical import (
    ResidueProperties,
    ResidueTypeFinder,
    VariantType,
)
from pyrosetta.rosetta.core.conformation import ResidueFactory
from pyrosetta.rosetta.core.id import AtomID
from pyrosetta.rosetta.core.kinematics import FoldTree
from pyrosetta.rosetta.core.pose import (
    Pose,
    addVirtualResAsRoot,
    remove_variant_type_from_pose_residue,
)
from pyrosetta.rosetta.core.scoring import ScoreFunction
from pyrosetta.rosetta.utility import vector1_core_chemical_VariantType

from core.cli import is_cif_path, windows_to_wsl_path
from core.console import print_warn
from core.constants import (
    METAL_COORDINATION_CUTOFF,
    METAL_COORDINATION_PREFILTER_PAD,
    METAL_DEPROTONATE_RESIDUES,
    METAL_DONOR_ELEMENTS,
    METAL_UNPROTONATE_RESIDUES,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
    SCORE_DEFAULT_SCOREFXN,
    WATER_HBOND_CUTOFF,
    WATER_METAL_CUTOFF,
    WATER_MIN_POLAR_RESIDUES,
    WATER_POLAR_ELEMENTS,
)
from engine.constraints import (
    detect_residue_types,
    is_chromophore,
    is_ligand,
    is_metal,
    is_water,
)
from engine.operations import (
    delete_residues_fast,
    get_coordinating_residues,
    get_pocket_residues,
    is_ptm,
)
from engine.scoring import create_base_scorefunctions
from engine.structures import (
    discover_fixed_chromophore_remarks,
    discover_rosetta_params,
)

PYROSETTA_MUTE_CHANNELS = (
    "core.scoring.etable",
    "core.scoring.P_AA",
    "core.scoring.elec.util",
    "core.pack.dunbrack.RotamerLibrary",
    "basic.io.database",
    "core.chemical.GlobalResidueTypeSet",
    "core.import_pose.import_pose",
    "core.io.pdb.file_data",
    "core.io.pose_from_sfr.PoseFromSFRBuilder",
    "core.io.pose_from_sfr.chirality_resolution",
    "core.energy_methods.CartesianBondedEnergy",
    "protocols.DsspMover",
    "core.kinematics.FoldTree",
    "core.optimization.Minimizer",
    "core.optimization.LineMinimizer",
    "core.scoring.ramachandran",
    "core.pack.task",
    "core.pack.pack_rotamers",
    "core.pack.interaction_graph.interaction_graph_factory",
    "protocols.analysis.InterfaceAnalyzerMover",
    "protocols.evaluation.ChiWellRmsdEvaluatorCreator",
    "core.scoring.ScoreFunctionFactory",
    "core.scoring.sc.MolecularSurfaceCalculator",
    "core.conformation.Conformation",
    "core.io.mmcif.cif_reader",
    "core.pose.util",
    "core.init",
    "basic.random.init_random_generator",
)

_LOADED_INIT_PARAMS: set[str] = set()


@dataclass
class PreparedPose:
    """Container holding a fully prepared PyRosetta pose and its structural metadata."""

    pose: Pose
    initial: Pose
    input_pdb_path: str
    extra_params: list[str]
    anchor_atom_id: AtomID
    virtual_root: int
    chain_starts: list[int]
    chain_ends: list[int]
    chain_ids: list[str]
    coordinating_res_indices: set[int]
    pocket_res_indices: set[int]
    chromophore_res_indices: set[int] = field(default_factory=set)
    base_scorefxn_torsion: ScoreFunction | None = None
    base_scorefxn_cartesian: ScoreFunction | None = None
    pmm: PyMOLMover | None = None
    score_waters: bool = False
    scorefxn_name: str = SCORE_DEFAULT_SCOREFXN
    relax_history: list[dict] = field(default_factory=list)
    prep_summary: dict = field(default_factory=dict)

    def clone(self) -> PreparedPose:
        """Return an independent copy suitable for branching (e.g., bound/unbound or WT/mutant)."""
        return PreparedPose(
            pose=self.pose.clone(),
            initial=self.initial.clone(),
            input_pdb_path=self.input_pdb_path,
            extra_params=list(self.extra_params),
            anchor_atom_id=AtomID(self.anchor_atom_id.atomno(), self.anchor_atom_id.rsd()),
            virtual_root=self.virtual_root,
            chain_starts=list(self.chain_starts),
            chain_ends=list(self.chain_ends),
            chain_ids=list(self.chain_ids),
            coordinating_res_indices=set(self.coordinating_res_indices),
            pocket_res_indices=set(self.pocket_res_indices),
            chromophore_res_indices=set(self.chromophore_res_indices),
            base_scorefxn_torsion=(
                self.base_scorefxn_torsion.clone()
                if self.base_scorefxn_torsion is not None
                else None
            ),
            base_scorefxn_cartesian=(
                self.base_scorefxn_cartesian.clone()
                if self.base_scorefxn_cartesian is not None
                else None
            ),
            pmm=self.pmm,
            score_waters=self.score_waters,
            scorefxn_name=self.scorefxn_name,
            relax_history=[dict(row) for row in self.relax_history],
            prep_summary=dict(self.prep_summary),
        )


def _find_builtin_fa_standard_names(target_names: set[str]) -> set[str]:
    """Check whether any requested .params NAME already exists in Rosetta's fa_standard database."""
    if not target_names:
        return set()
    found: set[str] = set()
    db_candidates = [
        os.path.join(os.path.dirname(pyrosetta.__file__), "database"),
        os.environ.get("PYROSETTA_DATABASE", ""),
    ]
    rts_dir = None
    for db_root in db_candidates:
        if not db_root:
            continue
        cand = os.path.join(db_root, "chemical", "residue_type_sets", "fa_standard")
        if os.path.isfile(os.path.join(cand, "residue_types.txt")):
            rts_dir = cand
            break

    if rts_dir is None:
        return target_names & {"CRO"}

    with open(os.path.join(rts_dir, "residue_types.txt"), encoding="utf-8", errors="replace") as f:
        for raw in f:
            rel = raw.split("#", 1)[0].strip()
            if not rel or not rel.endswith(".params"):
                continue
            pfile = os.path.join(rts_dir, rel)
            if not os.path.isfile(pfile):
                continue
            with open(pfile, encoding="utf-8", errors="replace") as pf:
                for pline in pf:
                    toks = pline.split("#", 1)[0].strip().split()
                    if len(toks) >= 2 and toks[0].upper() == "NAME":
                        if toks[1].upper() in target_names:
                            found.add(toks[1].upper())
                        break
    return found


def _read_params_name(params_path: str) -> str | None:
    """Return the uppercase NAME record from a Rosetta .params file, or None."""
    if not os.path.isfile(params_path):
        return None
    with open(params_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            toks = line.split("#", 1)[0].strip().split()
            if len(toks) >= 2 and toks[0].upper() == "NAME":
                return toks[1].upper()
    return None


def _read_params_io_code(params_path: str) -> str | None:
    """Return the uppercase 3-letter IO_STRING code (or NAME fallback) from a .params file."""
    if not os.path.isfile(params_path):
        return None
    name_fallback = None
    with open(params_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            toks = line.split("#", 1)[0].strip().split()
            if len(toks) >= 2:
                tag = toks[0].upper()
                if tag == "IO_STRING":
                    return toks[1].upper()[:3]
                if tag == "NAME" and name_fallback is None:
                    name_fallback = toks[1].upper()[:3]
    return name_fallback


def _resolve_colliding_params(
    extra_params: list[str],
    existing_names: set[str] | None = None,
) -> list[str]:
    """
    If an auto-loaded .params file shares NAME with a built-in Rosetta fa_standard ResidueType
    (e.g. CRO) or an already-registered ResidueType, emit a temp copy with NAME <NAME>_EXT
    while preserving IO_STRING so PyRosetta never crashes with a duplicate ResidueType name error.
    """
    if not extra_params:
        return []

    parsed_names = [_read_params_name(ppath) for ppath in extra_params]

    builtin_collisions = _find_builtin_fa_standard_names({n for n in parsed_names if n})
    seen_names: set[str] = set(existing_names or ())
    resolved: list[str] = []

    for ppath, pname in zip(extra_params, parsed_names, strict=True):
        if pname is not None and (pname in builtin_collisions or pname in seen_names):
            new_name = f"{pname}_EXT"
            suffix = 2
            while new_name in seen_names or new_name in builtin_collisions:
                new_name = f"{pname}_EXT{suffix}"
                suffix += 1
            seen_names.add(new_name)

            with open(ppath, encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            out_lines = []
            replaced = False
            for line in raw_text.splitlines(keepends=True):
                toks = line.split("#", 1)[0].strip().split()
                if not replaced and len(toks) >= 2 and toks[0].upper() == "NAME":
                    out_lines.append(f"NAME {new_name}\n")
                    replaced = True
                else:
                    out_lines.append(line)

            digest = hashlib.md5(os.path.abspath(ppath).encode("utf-8")).hexdigest()[:8]
            tmp_path = os.path.join(tempfile.gettempdir(), f"pyrosetta_{digest}_{new_name}.params")
            with open(tmp_path, "w", encoding="utf-8") as tf:
                tf.writelines(out_lines)
            resolved.append(tmp_path)
        else:
            if pname is not None:
                seen_names.add(pname)
            resolved.append(ppath)

    return resolved


def init_pyrosetta(
    extra_params: list[str] | None = None,
    *,
    threads: int = 1,
    seed: int | None = None,
    extra_flags: str = "",
    verbose: bool = True,
    detailed: bool = False,
) -> None:
    """
    Initialize PyRosetta with multithreading, water retention, rotamer flags,
    and muted log channels.
    """
    show_detail = bool(verbose and detailed)
    if pyrosetta.rosetta.basic.was_init_called():
        if seed is not None:
            pyrosetta.rosetta.numeric.random.rg().set_seed(int(seed))
        if show_detail:
            print()
            print("PyRosetta already initialized; skipping re-initialization")
        return

    raw_input = list(extra_params or [])
    param_codes = [(p, _read_params_io_code(p)) for p in raw_input]
    io_counts: dict[str, int] = {}
    for _, code in param_codes:
        if code is not None:
            io_counts[code] = io_counts.get(code, 0) + 1
    # Defer .params sharing a 3-letter PDB code across batch files to per-pose PoseResidueTypeSet
    raw_params = [p for p, code in param_codes if code is None or io_counts[code] == 1]
    extra_params = _resolve_colliding_params(raw_params)
    extra_res_flag = (
        "-extra_res_fa " + " ".join(f'"{p}"' for p in extra_params) + " " if extra_params else ""
    )

    tail_parts: list[str] = []
    if seed is not None:
        tail_parts.append(f"-run:constant_seed -run:jran {int(seed)}")
    if extra_flags.strip():
        tail_parts.append(extra_flags.strip())
    extra_tail = (" " + " ".join(tail_parts)) if tail_parts else ""

    if show_detail:
        print()
        print("Initializing PyRosetta...")
        if extra_params:
            print()
            print(f"Auto-loading Rosetta params: {', '.join(extra_params)}")
        print()

    mute_flags = " ".join(PYROSETTA_MUTE_CHANNELS)
    init(
        f"-multithreading:total_threads {threads} "
        "-ignore_waters false -ignore_zero_occupancy false "
        f"{extra_res_flag}"
        "-ex1 -extrachi_cutoff 18 "
        "-use_input_sc -detect_disulf -no_optH true "
        f"-mute {mute_flags}{extra_tail}",
        silent=True,
    )
    _LOADED_INIT_PARAMS.update(os.path.abspath(p) for p in raw_params)

    if show_detail:
        print()
        print("PyRosetta initialized")


def init_pymol_mover(
    keep_history: bool = True,
    verbose: bool = True,
    *,
    detailed: bool = False,
) -> PyMOLMover:
    """Create and configure a PyMOLMover."""
    pmm = PyMOLMover()
    pmm.keep_history(keep_history)
    if verbose and detailed:
        print()
        print("PyMOL Mover initialized")
    return pmm


def load_pose(
    input_pdb_path: str,
    extra_params: Iterable[str] | None = None,
    verbose: bool = True,
    *,
    detailed: bool = False,
) -> Pose:
    """Load a pose from PDB, registering any post-init .params on PoseResidueTypeSet if needed."""
    params_list = [p for p in (extra_params or ()) if os.path.isfile(p)]
    params_names = {
        ppath: pname for ppath in params_list if (pname := _read_params_name(ppath)) is not None
    }

    pose = Pose()
    rts = pose.conformation().modifiable_residue_type_set_for_conf(
        pyrosetta.rosetta.core.chemical.FULL_ATOM_t
    )

    builtin_collisions = _find_builtin_fa_standard_names(set(params_names.values()))

    def _is_already_loaded(ppath: str, pname: str) -> bool:
        if os.path.abspath(ppath) in _LOADED_INIT_PARAMS:
            return True
        if _LOADED_INIT_PARAMS:
            return False
        if pname not in builtin_collisions and rts.has_name(pname):
            return True
        if rts.has_name(f"{pname}_EXT"):
            return True
        return any(rts.has_name(f"{pname}_EXT{idx}") for idx in range(2, 16))

    missing_files = [
        ppath for ppath, pname in params_names.items() if not _is_already_loaded(ppath, pname)
    ]

    import_pose = pyrosetta.rosetta.core.import_pose
    file_type = (
        import_pose.FileType.CIF_file
        if is_cif_path(input_pdb_path)
        else import_pose.FileType.PDB_file
    )

    if missing_files:
        existing_rts_names = {
            cand
            for pname in params_names.values()
            for cand in (pname, f"{pname}_EXT", *(f"{pname}_EXT{i}" for i in range(2, 16)))
            if rts.has_name(cand)
        }
        safe_files = _resolve_colliding_params(missing_files, existing_names=existing_rts_names)
        vec = pyrosetta.rosetta.utility.vector1_string()
        for ppath in safe_files:
            vec.append(ppath)
        rts.read_files_for_base_residue_types(vec)
        import_pose.pose_from_file(pose, rts, input_pdb_path, False, file_type)
        pose.conformation().reset_residue_type_set_for_conf(rts)
    else:
        import_pose.pose_from_file(pose, input_pdb_path, False, file_type)

    if pose.total_residue() > 0 and pose.residue(pose.total_residue()).type().is_virtual_residue():
        pose.delete_residue_slow(pose.total_residue())
    if pose.total_residue() == 0:
        raise ValueError(f"Loaded empty pose (0 residues) from {input_pdb_path}.")

    if verbose and detailed:
        print()
        print(f"Input structure: {input_pdb_path}")
    return pose


def strip_non_interacting_waters(
    pose: Pose,
    hbond_cutoff: float = WATER_HBOND_CUTOFF,
    metal_cutoff: float = WATER_METAL_CUTOFF,
    min_polar_residues: int = WATER_MIN_POLAR_RESIDUES,
    polar_only: bool = True,
    polar_elements: tuple[str, ...] = WATER_POLAR_ELEMENTS,
    verbose: bool = True,
    *,
    detailed: bool = False,
    counts_out: list[int] | None = None,
) -> Pose:
    """
    Retain structural waters that directly stabilize the complex:
      1. Waters coordinating any metal ion (<= metal_cutoff).
      2. Bridging/buried waters forming contacts (<= hbond_cutoff) with at least
         `min_polar_residues` distinct non-water residues (protein, DNA/RNA, or ligands).
    Singly-bound surface waters and isolated bulk waters are stripped.
    """
    pose.update_residue_neighbors()
    polar_set = {el.upper() for el in polar_elements}

    metal_xyz = []
    target_res_atoms = []
    water_indices: list[int] = []

    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue

        if is_water(res):
            water_indices.append(i)
        elif is_metal(res):
            metal_xyz.append(res.xyz(1))
        else:
            res_atoms = []
            for a in range(1, res.nheavyatoms() + 1):
                element = res.atom_type(a).element().upper()
                if not polar_only or element in polar_set:
                    res_atoms.append(res.xyz(a))
            if res_atoms:
                target_res_atoms.append(res_atoms)

    if not water_indices:
        if counts_out is not None:
            counts_out[:] = [0, 0]
        return pose

    waters_to_delete: list[int] = []

    for wat_idx in water_indices:
        wat_res = pose.residue(wat_idx)

        wat_o_xyz = None
        for a in ("O", "OW", "V"):
            if wat_res.has(a):
                wat_o_xyz = wat_res.xyz(a)
                break
        if wat_o_xyz is None:
            wat_o_xyz = wat_res.xyz(1)

        is_interacting = False

        # 1. Always keep metal-coordinating waters
        if metal_xyz:
            for m_pos in metal_xyz:
                if (wat_o_xyz - m_pos).norm() <= metal_cutoff:
                    is_interacting = True
                    break

        # 2. Keep waters contacting at least `min_polar_residues` distinct residues
        if not is_interacting and target_res_atoms:
            contacted_residues = 0
            for res_atoms in target_res_atoms:
                for t_pos in res_atoms:
                    if (wat_o_xyz - t_pos).norm() <= hbond_cutoff:
                        contacted_residues += 1
                        break
                if contacted_residues >= min_polar_residues:
                    is_interacting = True
                    break

        if not is_interacting:
            waters_to_delete.append(wat_idx)

    if waters_to_delete:
        delete_residues_fast(pose, waters_to_delete)

    kept = len(water_indices) - len(waters_to_delete)
    if counts_out is not None:
        counts_out[:] = [kept, len(waters_to_delete)]
    if verbose and detailed:
        print()
        print(f"Kept {kept} structural waters, removed {len(waters_to_delete)} surface/bulk waters")
    return pose


def build_fold_tree(pose: Pose, virtual_root: int) -> FoldTree:
    """
    Build and attach a star FoldTree rooted at virtual_root for polymers,
    ligands, metals, and waters.
    """
    orig_ft = pose.fold_tree()
    chem_edges = list(orig_ft.get_chemical_edges())
    chem_targets = {edge.stop() for edge in chem_edges}

    ft = FoldTree()
    jump_id = 0

    def _flush_segment(start: int, end: int) -> None:
        nonlocal jump_id
        if start not in chem_targets:
            jump_id += 1
            ft.add_edge(virtual_root, start, jump_id)
        if end > start:
            ft.add_edge(start, end, -1)

    for c in range(1, pose.num_chains() + 1):
        b = pose.chain_begin(c)
        e = pose.chain_end(c)
        if b >= virtual_root:
            continue

        seg_start = None
        for r in range(b, e + 1):
            if r >= virtual_root:
                continue

            res = pose.residue(r)
            is_poly = (
                res.is_polymer() and not is_water(res) and not is_metal(res) and not is_ligand(res)
            )

            if is_poly:
                if r in chem_targets and seg_start is not None:
                    _flush_segment(seg_start, r - 1)
                    seg_start = None
                if seg_start is None:
                    seg_start = r
                if orig_ft.is_cutpoint(r):
                    _flush_segment(seg_start, r)
                    seg_start = None
            else:
                if seg_start is not None:
                    _flush_segment(seg_start, r - 1)
                    seg_start = None

        if seg_start is not None:
            _flush_segment(seg_start, min(e, virtual_root - 1))

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        if is_ligand(pose.residue(r)) or is_metal(pose.residue(r)):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        if is_water(pose.residue(r)):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for r in range(1, virtual_root):
        if r in chem_targets:
            continue
        res = pose.residue(r)
        if not (res.is_polymer() or is_ligand(res) or is_metal(res) or is_water(res)):
            jump_id += 1
            ft.add_edge(virtual_root, r, jump_id)

    for edge in chem_edges:
        ft.add_edge(edge)

    ft.reorder(virtual_root)

    if not ft.check_fold_tree():
        raise RuntimeError(f"Constructed invalid FoldTree: {ft}")
    pose.fold_tree(ft)

    return ft


def build_interface_fold_tree(
    pose: Pose,
    virtual_root: int,
    group_a_chains: Iterable[str],
    group_b_chains: Iterable[str],
    *,
    metal_cutoff: float = METAL_COORDINATION_CUTOFF,
    verbose: bool = True,
    detailed: bool = False,
) -> tuple[FoldTree, int, int]:
    """
    Build and attach a grouped FoldTree rooted at `virtual_root` for rigid-body
    interface perturbation and separation:
      - Jump 1: virtual_root -> anchor_a (all group_a chains/ligands/proximal waters)
      - Jump 2: virtual_root -> anchor_b (all group_b chains/ligands/proximal waters)
      - Remaining spectator chains attach directly to virtual_root.
    Returns (fold_tree, jump_a_id, jump_b_id).
    """
    group_a_set = set(group_a_chains)
    group_b_set = set(group_b_chains)
    if not group_a_set or not group_b_set:
        raise ValueError("Both group_a_chains and group_b_chains must be non-empty.")
    overlap = group_a_set & group_b_set
    if overlap:
        raise ValueError(f"Chains cannot appear in both groups: {sorted(overlap)}")

    orig_ft = pose.fold_tree()
    chem_edges = list(orig_ft.get_chemical_edges())
    chem_targets = {edge.stop() for edge in chem_edges}
    pdb_info = pose.pdb_info()

    def _chain_of(res_idx: int) -> str:
        return pdb_info.chain(res_idx) if pdb_info is not None else str(pose.chain(res_idx))

    group_a_xyz = []
    group_b_xyz = []
    other_xyz = []
    for r in range(1, virtual_root):
        res = pose.residue(r)
        if res.is_virtual_residue() or is_water(res):
            continue
        cid = _chain_of(r)
        if cid in group_a_set:
            for a in range(1, res.nheavyatoms() + 1):
                group_a_xyz.append(res.xyz(a))
        elif cid in group_b_set:
            for a in range(1, res.nheavyatoms() + 1):
                group_b_xyz.append(res.xyz(a))
        elif not is_metal(res):
            for a in range(1, res.nheavyatoms() + 1):
                other_xyz.append(res.xyz(a))

    def _closest_group(res_idx: int, max_cutoff: float | None = None) -> str | None:
        res = pose.residue(res_idx)
        probe = None
        if is_water(res):
            for aname in ("O", "OW", "V"):
                if res.has(aname):
                    probe = res.xyz(aname)
                    break
        if probe is None:
            probe = res.xyz(1)

        best_group = None
        best_d2 = (max_cutoff * max_cutoff) if max_cutoff is not None else float("inf")
        groups = (
            (("group_a", group_a_xyz), ("group_b", group_b_xyz), ("other", other_xyz))
            if other_xyz
            else (("group_a", group_a_xyz), ("group_b", group_b_xyz))
        )
        for g_label, g_coords in groups:
            for xyz in g_coords:
                d2 = (probe - xyz).norm_squared()
                if d2 < best_d2 or (
                    max_cutoff is not None and best_group is None and d2 <= best_d2
                ):
                    best_d2 = d2
                    best_group = g_label
        return best_group

    segments: list[tuple[int, int, bool, str]] = []
    for c in range(1, pose.num_chains() + 1):
        b = pose.chain_begin(c)
        e = pose.chain_end(c)
        if b >= virtual_root:
            continue

        seg_start = None
        for r in range(b, min(e, virtual_root - 1) + 1):
            res = pose.residue(r)
            is_poly = (
                res.is_polymer() and not is_water(res) and not is_metal(res) and not is_ligand(res)
            )
            if is_poly:
                if r in chem_targets and seg_start is not None:
                    segments.append((seg_start, r - 1, True, "polymer"))
                    seg_start = None
                if seg_start is None:
                    seg_start = r
                if orig_ft.is_cutpoint(r):
                    segments.append((seg_start, r, True, "polymer"))
                    seg_start = None
            else:
                if seg_start is not None:
                    segments.append((seg_start, r - 1, True, "polymer"))
                    seg_start = None

        if seg_start is not None:
            segments.append((seg_start, min(e, virtual_root - 1), True, "polymer"))

    for r in range(1, virtual_root):
        res = pose.residue(r)
        if is_ligand(res):
            segments.append((r, r, False, "ligand"))
        elif is_metal(res):
            segments.append((r, r, False, "metal"))
        elif is_water(res):
            segments.append((r, r, False, "water"))
        elif not res.is_polymer():
            segments.append((r, r, False, "other"))

    buckets: dict[str, list[tuple[int, int, bool, str]]] = {
        "group_a": [],
        "group_b": [],
        "other": [],
    }
    for seg in segments:
        s, _, _, kind = seg
        cid = _chain_of(s)
        if kind != "water" and cid in group_a_set:
            buckets["group_a"].append(seg)
        elif kind != "water" and cid in group_b_set:
            buckets["group_b"].append(seg)
        elif kind == "metal":
            owner = _closest_group(s, max_cutoff=metal_cutoff)
            buckets[owner if owner is not None else "other"].append(seg)
        elif kind == "water":
            owner = _closest_group(s, max_cutoff=None)
            buckets[owner if owner is not None else "other"].append(seg)
        else:
            buckets["other"].append(seg)

    def _pick_anchor(segs: list[tuple[int, int, bool, str]], label: str) -> int:
        cands = [seg for seg in segs if seg[0] not in chem_targets and seg[3] != "water"]
        if not cands:
            raise ValueError(f"No anchor residue found for {label}.")
        poly_cands = [seg for seg in cands if seg[2]]
        return poly_cands[0][0] if poly_cands else cands[0][0]

    anchor_a = _pick_anchor(buckets["group_a"], f"group_a ({sorted(group_a_set)})")
    anchor_b = _pick_anchor(buckets["group_b"], f"group_b ({sorted(group_b_set)})")

    ft = FoldTree()
    ft.add_edge(virtual_root, anchor_a, 1)
    ft.add_edge(virtual_root, anchor_b, 2)
    jump_id = 2

    for bucket_name, parent in (
        ("group_a", anchor_a),
        ("group_b", anchor_b),
        ("other", virtual_root),
    ):
        for s, e, is_poly, _ in buckets[bucket_name]:
            if s not in (anchor_a, anchor_b) and s not in chem_targets:
                jump_id += 1
                ft.add_edge(parent, s, jump_id)
            if is_poly and e > s:
                ft.add_edge(s, e, -1)

    for edge in chem_edges:
        ft.add_edge(edge)

    ft.reorder(virtual_root)
    if not ft.check_fold_tree():
        raise RuntimeError(f"Constructed invalid interface FoldTree: {ft}")
    pose.fold_tree(ft)

    jump_a_id, jump_b_id = 1, 2
    for j in range(1, ft.num_jump() + 1):
        edge = ft.jump_edge(j)
        if edge.start() == virtual_root and edge.stop() == anchor_a:
            jump_a_id = j
        elif edge.start() == virtual_root and edge.stop() == anchor_b:
            jump_b_id = j

    if verbose and detailed:
        water_jumps = 0
        jump_rows: list[tuple[str, str, str]] = []
        for j in range(1, ft.num_jump() + 1):
            edge = ft.jump_edge(j)
            start = edge.start()
            stop = edge.stop()
            if stop < virtual_root and is_water(pose.residue(stop)):
                water_jumps += 1
                continue
            start_chain = _chain_of(start) if start < virtual_root else "virtual"
            stop_chain = _chain_of(stop) if stop < virtual_root else "virtual"
            jump_rows.append((f"Jump {j}", f"{start_chain} ({start})", f"{stop_chain} ({stop})"))
        if jump_rows:
            j_w = max(len(jlbl) for jlbl, _, _ in jump_rows)
            l_w = max(len(left) for _, left, _ in jump_rows)
            for jlbl, left, right in jump_rows:
                print(f"{jlbl:<{j_w}} : {left:<{l_w}} -> {right}")
        if water_jumps:
            print(f"(+ {water_jumps} structural water jumps omitted)")
        print()

    return ft, jump_a_id, jump_b_id


def deprotonate_all_coordinating_residues(
    pose: Pose,
    distance_cutoff: float = METAL_COORDINATION_CUTOFF,
    donor_elements: tuple[str, ...] = METAL_DONOR_ELEMENTS,
    unprotonate_residues: tuple[str, ...] = METAL_UNPROTONATE_RESIDUES,
    deprotonate_residues: tuple[str, ...] = METAL_DEPROTONATE_RESIDUES,
    verbose: bool = True,
    *,
    detailed: bool = False,
    swaps_out: list[tuple[int, str, str]] | None = None,
) -> Pose:
    """
    Safely adjust protonation/tautomer states ONLY for protein residues that
    coordinate a metal via a sidechain donor atom:
      - Removes explicit PROTONATED variants on `unprotonate_residues` (ASP/GLU/HIS).
      - Selects HIS (ND1 unprotonated) vs HIS_D (NE2 unprotonated) for sidechain HIS donors.
      - Applies VariantType.DEPROTONATED only to non-disulfide `deprotonate_residues` (e.g., CYS).
    Backbone carbonyl/amide coordination, waters, ligands, and neutral hydroxyls
    (SER/THR/TYR unless opted in) are left untouched.
    """
    show_detail = bool(verbose and detailed)
    metal_indices = [
        i
        for i in range(1, pose.total_residue() + 1)
        if not pose.residue(i).is_virtual_residue() and is_metal(pose.residue(i))
    ]
    if not metal_indices:
        if show_detail:
            print("No metal ions detected - skipping coordinating residue deprotonation")
            print()
        return pose

    donor_set = {el.upper() for el in donor_elements}
    unprot_set = {r.upper() for r in unprotonate_residues}
    deprot_set = {r.upper() for r in deprotonate_residues}
    eligible_set = unprot_set | deprot_set | {"HIS"}

    metal_xyz_list = [pose.residue(m_idx).xyz(1) for m_idx in metal_indices]
    coordinating_res_ids: set[int] = set()
    for r_idx in range(1, pose.total_residue() + 1):
        res = pose.residue(r_idx)
        if res.is_virtual_residue() or not res.is_protein():
            continue

        name3 = res.name3().strip().upper()
        if name3 not in eligible_set:
            continue

        found_donor = False
        for m_xyz in metal_xyz_list:
            if m_xyz.distance(res.nbr_atom_xyz()) > (
                res.nbr_radius() + distance_cutoff + METAL_COORDINATION_PREFILTER_PAD
            ):
                continue

            for a_idx in range(1, res.nheavyatoms() + 1):
                if res.atom_is_backbone(a_idx):
                    continue
                if res.atom_type(a_idx).element().upper() not in donor_set:
                    continue

                if (res.xyz(a_idx) - m_xyz).norm() <= distance_cutoff:
                    found_donor = True
                    break
            if found_donor:
                break

        if found_donor:
            coordinating_res_ids.add(r_idx)

    if not coordinating_res_ids:
        if show_detail:
            print("No eligible sidechain-coordinating residues detected")
            print()
        return pose

    rts = pose.residue_type_set_for_pose()
    swapped: list[tuple[int, str, str]] = []

    def _patch_cyz_rama_prepro(rtype) -> None:
        if rtype.base_name() == "CYZ" and hasattr(
            rtype, "set_rama_prepro_mainchain_torsion_potential_name"
        ):
            for pre_pro in (False, True):
                if rtype.get_rama_prepro_mainchain_torsion_potential_name(pre_pro) != "CYS":
                    rtype.set_rama_prepro_mainchain_torsion_potential_name("CYS", pre_pro)

    for r_idx in sorted(coordinating_res_ids):
        res = pose.residue(r_idx)
        res_type = res.type()
        name3 = res.name3().strip().upper()
        old_full_name = res_type.name()

        orig_chis = [res.chi(c) for c in range(1, res.nchi() + 1)]
        did_swap = False

        # 1. Remove explicit PROTONATED variant if present (e.g., protonated ASP/GLU/HIS)
        if name3 in unprot_set and res_type.has_variant_type(VariantType.PROTONATED):
            remove_variant_type_from_pose_residue(pose, VariantType.PROTONATED, r_idx)
            res = pose.residue(r_idx)
            res_type = res.type()
            did_swap = True

        # 2. Select metal-facing HIS tautomer (skip bridging HIS coordinating on both ND1 & NE2)
        if name3 == "HIS":
            if res.has("ND1") and res.has("NE2"):
                d_nd1 = min((res.xyz("ND1") - m_xyz).norm() for m_xyz in metal_xyz_list)
                d_ne2 = min((res.xyz("NE2") - m_xyz).norm() for m_xyz in metal_xyz_list)

                if d_nd1 <= distance_cutoff and d_ne2 <= distance_cutoff:
                    if verbose:
                        print_warn(
                            f"Bridging histidine residue {r_idx} ({old_full_name}) "
                            "coordinates metals on both ND1 and NE2; leaving tautomer unchanged"
                        )
                else:
                    want_his_d = d_ne2 < d_nd1
                    target_base = "HIS_D" if want_his_d else "HIS"

                    if res_type.base_name() != target_base:
                        finder = ResidueTypeFinder(rts)
                        finder.residue_base_name(target_base)
                        variant_enums = vector1_core_chemical_VariantType()
                        for v_name in res_type.properties().get_list_of_variants():
                            v_enum = ResidueProperties.get_variant_from_string(v_name)
                            if v_enum != VariantType.NO_VARIANT:
                                variant_enums.append(v_enum)
                        finder.variants(variant_enums)
                        target_type = finder.get_representative_type()

                        if target_type is not None:
                            new_res = ResidueFactory.create_residue(
                                target_type, res, pose.conformation()
                            )
                            pose.replace_residue(r_idx, new_res, True)
                            did_swap = True

        # 3. Selective sidechain deprotonation (handles both CYZ & DEPROTONATED patches)
        elif name3 in deprot_set:
            if (
                res_type.base_name() == "CYZ"
                or res_type.has_variant_type(VariantType.DEPROTONATED)
                or res_type.has_variant_type(VariantType.DISULFIDE)
                or res_type.is_disulfide_bonded()
            ):
                _patch_cyz_rama_prepro(res_type)
                continue

            existing_variants = {v.upper() for v in res_type.properties().get_list_of_variants()}

            finder = ResidueTypeFinder(rts)
            finder.name3(name3)
            possible_types = finder.get_all_possible_residue_types(True)

            target_type = None
            for cand in possible_types:
                if (
                    cand.is_disulfide_bonded()
                    or cand.has_variant_type(VariantType.DISULFIDE)
                    or cand.name3().strip().upper() == "CYD"
                ):
                    continue

                cand_variants = {v.upper() for v in cand.properties().get_list_of_variants()}
                cand_context = cand_variants - {"DEPROTONATED"}
                if cand_context != existing_variants:
                    continue

                if cand.base_name() == "CYZ" or cand.has_variant_type(VariantType.DEPROTONATED):
                    target_type = cand
                    break

            if target_type is not None:
                _patch_cyz_rama_prepro(target_type)
                new_res = ResidueFactory.create_residue(target_type, res, pose.conformation())
                pose.replace_residue(r_idx, new_res, True)
                did_swap = True
            elif verbose:
                print_warn(
                    f"No DEPROTONATED/CYZ ResidueType found for residue {r_idx} "
                    f"({old_full_name}); leaving unchanged"
                )

        if did_swap:
            new_res = pose.residue(r_idx)
            for c_idx in range(1, min(len(orig_chis), new_res.nchi()) + 1):
                pose.set_chi(c_idx, r_idx, orig_chis[c_idx - 1])
            swapped.append((r_idx, old_full_name, new_res.name()))

    if swaps_out is not None:
        swaps_out.extend(swapped)

    pose.update_residue_neighbors()
    if show_detail:
        colon = ":" if swapped else ""
        print(
            f"Swapped {len(swapped)} sidechain-coordinating residues to unprotonated states{colon}"
        )
        if swapped:
            print()
            idx_w = max(len(str(idx)) for idx, _, _ in swapped)
            old_w = max(len(old_n) for _, old_n, _ in swapped)
            for idx, old_n, new_n in swapped:
                print(f"Residue {idx:>{idx_w}}: {old_n:<{old_w}} -> {new_n}")
        print()
    return pose


def _summarize_chain_tags(pose: Pose, chain_starts: list[int], chain_ends: list[int]) -> list[str]:
    """Build compact per-chain summary tags like 'A (185 protein)', 'C (ATP)', or 'E (18 HOH)'."""
    pdb_info = pose.pdb_info()
    tags: list[str] = []
    for i, (start, end) in enumerate(zip(chain_starts, chain_ends, strict=True), start=1):
        res_indices = [r for r in range(start, end + 1) if not pose.residue(r).is_virtual_residue()]
        if not res_indices:
            continue
        cid = pdb_info.chain(res_indices[0]).strip() if pdb_info is not None else str(i)
        n_prot = 0
        n_dna = 0
        n_rna = 0
        n_wat = 0
        het_names: list[str] = []
        for r in res_indices:
            res = pose.residue(r)
            if is_water(res):
                n_wat += 1
            elif res.is_DNA():
                n_dna += 1
            elif res.is_RNA():
                n_rna += 1
            elif res.is_protein() and not is_chromophore(res):
                n_prot += 1
            else:
                het_names.append(res.name3().strip())
        total = len(res_indices)
        if n_wat == total:
            tags.append(f"{cid} ({total} HOH)")
        elif n_prot == total:
            tags.append(f"{cid} ({total} protein)")
        elif n_dna == total:
            tags.append(f"{cid} ({total} DNA)")
        elif n_rna == total:
            tags.append(f"{cid} ({total} RNA)")
        elif len(het_names) == total:
            uniq = list(dict.fromkeys(het_names))
            if total == 1:
                tags.append(f"{cid} ({uniq[0]})")
            elif len(uniq) == 1:
                tags.append(f"{cid} ({total} {uniq[0]})")
            else:
                tags.append(f"{cid} ({','.join(uniq)})")
        else:
            tags.append(f"{cid} ({total} residues)")
    return tags


def prepare_pose(
    input_pdb: str,
    *,
    init_rosetta: bool = True,
    init_scorefunctions: bool = True,
    threads: int = 1,
    seed: int | None = None,
    extra_flags: str = "",
    use_pymol: bool = False,
    waters: str = "structural",
    score_waters: bool = False,
    hbond_cutoff: float = WATER_HBOND_CUTOFF,
    metal_cutoff: float = WATER_METAL_CUTOFF,
    min_polar_residues: int = WATER_MIN_POLAR_RESIDUES,
    polar_only: bool = True,
    deprotonate_coordinating: bool = True,
    pocket_cutoff: float = POCKET_RESIDUE_DISTANCE_CUTOFF,
    scorefxn_name: str | None = SCORE_DEFAULT_SCOREFXN,
    verbose: bool = True,
    detailed: bool = False,
) -> PreparedPose:
    """
    Meta pose-preparation pipeline shared across protocol wrappers:
      1. Resolve path and auto-discover REMARK 3 ROSETTA_PARAMS.
      2. Optionally initialize PyRosetta and PyMOLMover.
      3. Load pose, prune non-interacting waters, attach virtual root, and build star FoldTree.
      4. Adjust metal-coordinating residue protonation/tautomer states.
      5. Snapshot `initial`, detect chains, coordinating residues, and ligand/metal pocket residues.
    """
    eff_waters = str(waters).strip().lower()
    if eff_waters not in ("structural", "all", "none"):
        raise ValueError(f"Invalid waters={waters!r}; expected 'structural', 'all', or 'none'.")
    if eff_waters == "none" and score_waters:
        raise ValueError("Cannot specify waters='none' with score_waters=True.")
    show_detail = bool(verbose and detailed)
    input_pdb_path = windows_to_wsl_path(input_pdb)
    extra_params = discover_rosetta_params(input_pdb_path)

    if init_rosetta:
        init_pyrosetta(
            extra_params,
            threads=threads,
            seed=seed,
            extra_flags=extra_flags,
            verbose=verbose,
            detailed=detailed,
        )
    elif seed is not None:
        pyrosetta.rosetta.numeric.random.rg().set_seed(int(seed))

    pmm = (
        init_pymol_mover(keep_history=True, verbose=verbose, detailed=detailed)
        if use_pymol
        else None
    )
    pose = load_pose(input_pdb_path, extra_params=extra_params, verbose=verbose, detailed=detailed)

    waters_kept = 0
    waters_removed = 0
    if eff_waters == "none":
        waters_mode = "excluded"
        wat_indices = [i for i in range(1, pose.total_residue() + 1) if is_water(pose.residue(i))]
        if wat_indices:
            waters_removed = len(wat_indices)
            delete_residues_fast(pose, wat_indices)
            pose.update_residue_neighbors()
            if show_detail:
                print()
                print(f"Stripped all {len(wat_indices)} waters (--waters none)")
    elif eff_waters == "structural":
        waters_mode = "structural"
        wat_counts: list[int] = [0, 0]
        pose = strip_non_interacting_waters(
            pose,
            hbond_cutoff=hbond_cutoff,
            metal_cutoff=metal_cutoff,
            min_polar_residues=min_polar_residues,
            polar_only=polar_only,
            verbose=verbose,
            detailed=detailed,
            counts_out=wat_counts,
        )
        waters_kept, waters_removed = wat_counts
    else:
        waters_mode = "all"
        waters_kept = sum(
            1 for i in range(1, pose.total_residue() + 1) if is_water(pose.residue(i))
        )
        if show_detail and waters_kept:
            print()
            print(f"Kept all {waters_kept} input waters (--waters all)")

    addVirtualResAsRoot(pose)
    anchor_res = pose.total_residue()
    anchor_atom_id = AtomID(1, anchor_res)

    eff_scorefxn_name = scorefxn_name or SCORE_DEFAULT_SCOREFXN
    base_scorefxn_torsion = None
    base_scorefxn_cartesian = None
    if init_scorefunctions:
        base_scorefxn_torsion, base_scorefxn_cartesian = create_base_scorefunctions(
            eff_scorefxn_name
        )

    n_chains = pose.num_chains()
    chain_starts = [pose.chain_begin(i + 1) for i in range(n_chains)]
    chain_ends = [pose.chain_end(i + 1) for i in range(n_chains)]
    virtual_root = pose.total_residue()

    if show_detail:
        non_virtual_chains = [
            (i, start, end)
            for i, (start, end) in enumerate(zip(chain_starts, chain_ends, strict=True))
            if not pose.residue(start).is_virtual_residue()
        ]
        print()
        print(f"Chains detected: {len(non_virtual_chains)}")
        print()
        print(f"Virtual root residue: {virtual_root}")
        print()
        pdb_info = pose.pdb_info()
        for i, start, end in non_virtual_chains:
            chain_id = pdb_info.chain(start) if pdb_info is not None else str(i + 1)
            print(f"Chain {chain_id}: {start}-{end}")

    build_fold_tree(pose, virtual_root)
    if show_detail:
        print()
        print("=== INPUT POSE ===")
        print()

    metal_swaps_raw: list[tuple[int, str, str]] = []
    if deprotonate_coordinating:
        deprotonate_all_coordinating_residues(
            pose,
            distance_cutoff=metal_cutoff,
            verbose=verbose,
            detailed=detailed,
            swaps_out=metal_swaps_raw,
        )

    initial = pose.clone()

    pdb_info = pose.pdb_info()
    chain_ids = [
        pdb_info.chain(pose.chain_begin(i)) if pdb_info is not None else str(i)
        for i in range(1, n_chains + 1)
    ]
    if show_detail:
        non_virtual_chain_ids = [
            cid
            for i, cid in enumerate(chain_ids, start=1)
            if not pose.residue(pose.chain_begin(i)).is_virtual_residue()
        ]
        print("Detected chain IDs:", non_virtual_chain_ids)
        print()

    metal_swap_labels: list[str] = []
    for idx, old_name, new_name in metal_swaps_raw:
        old_base = old_name.split(":", 1)[0].strip()
        num_lbl = f"{pdb_info.number(idx)}{pdb_info.icode(idx).strip()}" if pdb_info else str(idx)
        metal_swap_labels.append(f"{old_base} {num_lbl} -> {new_name}")

    remark_chroms = discover_fixed_chromophore_remarks(input_pdb_path)
    chromophore_res_indices: set[int] = set()
    for i in range(1, pose.total_residue() + 1):
        res = pose.residue(i)
        if res.is_virtual_residue():
            continue
        if is_chromophore(res):
            chromophore_res_indices.add(i)
            continue
        if remark_chroms and pdb_info is not None:
            cid = pdb_info.chain(i).strip()
            rid = f"{pdb_info.number(i)}{pdb_info.icode(i).strip()}"
            if (cid, rid, res.name3().strip().upper()) in remark_chroms:
                chromophore_res_indices.add(i)

    chromophore_labels: list[str] = []
    for idx in sorted(chromophore_res_indices):
        rname = pose.residue(idx).name3().strip()
        if pdb_info is not None:
            chromophore_labels.append(
                f"{rname} {pdb_info.chain(idx).strip()}:{pdb_info.number(idx)}"
            )
        else:
            chromophore_labels.append(f"{rname} {idx}")
    if show_detail and chromophore_res_indices:
        detail_labels = [
            f"{idx} ({lbl})"
            for idx, lbl in zip(sorted(chromophore_res_indices), chromophore_labels, strict=True)
        ]
        print(f"Fixed chromophore residue(s): {', '.join(detail_labels)}")
        print()

    ptm_res_indices = [i for i in range(1, pose.total_residue() + 1) if is_ptm(pose.residue(i))]
    ptm_labels: list[str] = []
    ptm_detail_labels: list[str] = []
    for idx in ptm_res_indices:
        res_name3 = pose.residue(idx).name3().strip()
        full_name = pose.residue(idx).type().name()
        if pdb_info is not None:
            cid = pdb_info.chain(idx).strip()
            rnum = pdb_info.number(idx)
            ptm_labels.append(f"{res_name3} {cid}:{rnum}")
            ptm_detail_labels.append(f"{idx} ({full_name} {cid}:{rnum})")
        else:
            ptm_labels.append(f"{res_name3} {idx}")
            ptm_detail_labels.append(f"{idx} ({full_name})")
    if show_detail and ptm_res_indices:
        print(f"Relaxable PTM residue(s): {', '.join(ptm_detail_labels)}")
        print()

    if show_detail:
        (
            has_protein,
            _has_nucleic,
            has_dna,
            has_rna,
            has_water,
            has_metal,
            has_ligand,
        ) = detect_residue_types(pose)
        print("Detected residue types:")
        print()
        print(f"Protein = {has_protein}")
        print(f"DNA = {has_dna}")
        print(f"RNA = {has_rna}")
        print(f"Water = {has_water}")
        print(f"Metal = {has_metal}")
        print(f"Ligand = {has_ligand}")
        print(f"Chromophore = {bool(chromophore_res_indices)}")
        print()

    coordinating_res_indices = get_coordinating_residues(initial, distance_cutoff=metal_cutoff)
    pocket_res_indices = get_pocket_residues(
        pose,
        distance_cutoff=pocket_cutoff,
        extra_target_indices=chromophore_res_indices,
    )

    n_residues = sum(
        1 for i in range(1, pose.total_residue() + 1) if not pose.residue(i).is_virtual_residue()
    )
    prep_summary = {
        "input_name": os.path.basename(input_pdb_path),
        "n_residues": n_residues,
        "chains": _summarize_chain_tags(pose, chain_starts, chain_ends),
        "waters_kept": waters_kept,
        "waters_removed": waters_removed,
        "waters_mode": waters_mode,
        "metal_swaps": metal_swap_labels,
        "chromophores": chromophore_labels,
        "ptms": ptm_labels,
        "params": [os.path.basename(p) for p in extra_params],
        "scorefxn_name": eff_scorefxn_name,
        "score_waters": score_waters,
    }

    return PreparedPose(
        pose=pose,
        initial=initial,
        input_pdb_path=input_pdb_path,
        extra_params=extra_params,
        anchor_atom_id=anchor_atom_id,
        virtual_root=virtual_root,
        chain_starts=chain_starts,
        chain_ends=chain_ends,
        chain_ids=chain_ids,
        coordinating_res_indices=coordinating_res_indices,
        pocket_res_indices=pocket_res_indices,
        chromophore_res_indices=chromophore_res_indices,
        base_scorefxn_torsion=base_scorefxn_torsion,
        base_scorefxn_cartesian=base_scorefxn_cartesian,
        pmm=pmm,
        score_waters=score_waters,
        scorefxn_name=eff_scorefxn_name,
        prep_summary=prep_summary,
    )


def init_batch_pyrosetta(
    input_files: list[str],
    prepare_kwargs: dict,
    *,
    verbose: bool = True,
) -> dict:
    """Initialize PyRosetta once across batch inputs (discovering combined ROSETTA_PARAMS)."""
    if len(input_files) > 1 and prepare_kwargs.get("init_rosetta", True):
        extra_params = discover_rosetta_params(input_files)
        init_pyrosetta(
            extra_params,
            threads=prepare_kwargs.get("threads", 1),
            seed=prepare_kwargs.get("seed"),
            extra_flags=prepare_kwargs.get("extra_flags", ""),
            verbose=verbose,
            detailed=bool(prepare_kwargs.get("detailed", False)),
        )
        return {**prepare_kwargs, "init_rosetta": False}
    return prepare_kwargs
