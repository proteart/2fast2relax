from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from typing import Any, Literal

from pyrosetta import rosetta
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pack.task import PackerTask, TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import (
    IncludeCurrent,
    InitializeFromCommandline,
    RestrictToRepacking,
)
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import ScoreFunction, score_type_from_name
from pyrosetta.rosetta.protocols.minimization_packing import MinMover, PackRotamersMover
from pyrosetta.rosetta.protocols.simple_moves import ShearMover, SmallMover

from core.cli import (
    infer_output_ext,
    input_stem,
    resolve_execution_flags,
)
from core.console import StreamTable, print_kv_block, print_section
from core.constants import (
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_MINIMIZER_TOLERANCE,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    DEFAULT_RELAX_SCALE,
    FA_REP,
    INTERFACE_ANALYSIS_CUTOFF,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_CUTOFF,
    INTERFACE_DISTANCE_TOLERANCE,
    LIGAND_CONSTRAINT_SCALE,
    LOCAL_SHELL_CUTOFF,
    POCKET_CONSTRAINT_SCALE,
    SCORE_DEFAULT_SCOREFXN,
    SHEAR_MAX_ANGLE_HELIX,
    SHEAR_MAX_ANGLE_LOOP,
    SHEAR_MAX_ANGLE_SHEET,
    SHEAR_MOVE_FRACTION,
    SMALL_MAX_ANGLE_HELIX,
    SMALL_MAX_ANGLE_LOOP,
    SMALL_MAX_ANGLE_SHEET,
    SMALL_MOVE_FRACTION,
    SMALLSHEAR_KT,
)
from engine.config import ConstraintConfig, RelaxConfig
from engine.constraints import add_constraints, collect_interface_residues
from engine.operations import (
    get_jump_downstream_residues,
    get_jump_map,
    get_residue_sets,
    get_residues_within_cutoff,
    get_secondary_structure,
    resolve_mobility_selection,
    select_jumps,
)
from engine.primitives import (
    resolve_relax_schedule as resolve_relax_schedule,
)
from engine.primitives import (
    resolve_smallshear_scale as resolve_smallshear_scale,
)
from engine.primitives import (
    sinusoidal_ramp as sinusoidal_ramp,
)
from engine.reporting import format_constraints_summary
from engine.scoring import (
    reset_score_weights,
    resolve_base_scorefunctions,
    score_and_report_dry,
)
from engine.structures import dump_prepared_pose


def build_movemap(
    *,
    base_movemap: MoveMap | None = None,
    default_bb: bool = False,
    default_chi: bool = False,
    default_jump: bool = False,
    bb_residues: Iterable[int] | None = None,
    fixed_bb_residues: Iterable[int] | None = None,
    chi_residues: Iterable[int] | None = None,
    fixed_chi_residues: Iterable[int] | None = None,
    mobile_jumps: Iterable[int] | None = None,
    fixed_jumps: Iterable[int] | None = None,
    fixed_all_residues: Iterable[int] | None = None,
) -> MoveMap:
    """
    Policy-free MoveMap builder.
    Starts from global defaults or clones `base_movemap`, then applies explicit
    protocol-defined mobile/fixed residue and jump overrides.
    """
    if base_movemap is not None:
        mm = base_movemap.clone()
    else:
        mm = MoveMap()
        mm.set_bb(default_bb)
        mm.set_chi(default_chi)
        mm.set_jump(default_jump)

    for r in bb_residues or ():
        mm.set_bb(int(r), True)
    for r in fixed_bb_residues or ():
        mm.set_bb(int(r), False)

    for r in chi_residues or ():
        mm.set_chi(int(r), True)
    for r in fixed_chi_residues or ():
        mm.set_chi(int(r), False)

    for j in mobile_jumps or ():
        mm.set_jump(int(j), True)
    for j in fixed_jumps or ():
        mm.set_jump(int(j), False)

    for r in fixed_all_residues or ():
        ri = int(r)
        mm.set_bb(ri, False)
        mm.set_chi(ri, False)
        mm.set_nu(ri, False)
        mm.set_branches(ri, False)

    return mm


def build_packer_task(
    pose: Pose,
    *,
    repack_residues: Iterable[int] | None = None,
    fixed_residues: Iterable[int] | None = None,
    restrict_to_repacking: bool = True,
    include_current: bool = True,
    init_from_commandline: bool = True,
    extra_operations: Iterable | None = None,
) -> PackerTask:
    """
    Policy-free PackerTask builder.
      - If `repack_residues` is provided, only those residues remain eligible to pack.
      - Any index in `fixed_residues` always gets `prevent_repacking()`.
      - Optional `extra_operations` attaches custom TaskOperations (e.g., design).
    """
    tf = TaskFactory()
    if init_from_commandline:
        tf.push_back(InitializeFromCommandline())
    if restrict_to_repacking:
        tf.push_back(RestrictToRepacking())
    if include_current:
        tf.push_back(IncludeCurrent())
    for op in extra_operations or ():
        tf.push_back(op)

    packer_task = tf.create_task_and_apply_taskoperations(pose)

    repack_set = set(repack_residues) if repack_residues is not None else None
    fixed_set = set(fixed_residues) if fixed_residues is not None else set()

    for i in range(1, pose.total_residue() + 1):
        if i in fixed_set or (repack_set is not None and i not in repack_set):
            packer_task.nonconst_residue_task(i).prevent_repacking()

    return packer_task


def run_repacking(
    pose: Pose,
    scorefxn: ScoreFunction,
    packer_task: PackerTask,
) -> None:
    """Apply PackRotamersMover and refresh pose neighbor graph."""
    pack_mover = PackRotamersMover(scorefxn, packer_task)
    pack_mover.apply(pose)
    pose.update_residue_neighbors()


def run_minimization(
    pose: Pose,
    movemap: MoveMap,
    scorefxn: ScoreFunction,
    *,
    cartesian: bool = False,
    min_type: str | None = None,
    tolerance: float = 0.0,
    max_iter: int = 50,
) -> None:
    """Run torsion or Cartesian MinMover and refresh pose neighbor graph."""
    if min_type is None:
        min_type = "lbfgs_armijo_nonmonotone" if cartesian else "dfpmin_armijo_nonmonotone"

    min_mover = MinMover()
    min_mover.movemap(movemap)
    min_mover.score_function(scorefxn)
    min_mover.min_type(min_type)
    min_mover.tolerance(tolerance)
    min_mover.cartesian(cartesian)
    min_mover.max_iter(max_iter)
    min_mover.apply(pose)
    pose.update_residue_neighbors()


def apply_smallshear_moves(
    pose: Pose,
    movemap_smallshear: MoveMap | None,
    smallshear_residues: Iterable[int],
    scale: float,
    *,
    report_mult: float | None = None,
    constant: bool = False,
    leading_blank: bool = True,
    trailing_blank: bool = False,
    verbose: bool = True,
) -> None:
    """Apply DSSP-scaled Shear and Small backbone perturbations and update neighbor graph."""
    res_list = list(smallshear_residues)
    if movemap_smallshear is None or scale <= 0.0 or not res_list:
        return

    n_ss = len(res_list)
    n_shear = max(1, round(n_ss * SHEAR_MOVE_FRACTION))
    n_small = max(1, round(n_ss * SMALL_MOVE_FRACTION))

    shear_mover = ShearMover(movemap_smallshear, SMALLSHEAR_KT, n_shear)
    shear_mover.angle_max("H", SHEAR_MAX_ANGLE_HELIX * scale)
    shear_mover.angle_max("E", SHEAR_MAX_ANGLE_SHEET * scale)
    shear_mover.angle_max("L", SHEAR_MAX_ANGLE_LOOP * scale)
    shear_mover.apply(pose)

    small_mover = SmallMover(movemap_smallshear, SMALLSHEAR_KT, n_small)
    small_mover.angle_max("H", SMALL_MAX_ANGLE_HELIX * scale)
    small_mover.angle_max("E", SMALL_MAX_ANGLE_SHEET * scale)
    small_mover.angle_max("L", SMALL_MAX_ANGLE_LOOP * scale)
    small_mover.apply(pose)

    pose.update_residue_neighbors()
    if verbose:
        if leading_blank:
            print()
        mult_lbl = scale if report_mult is None else report_mult
        mode_tag = ", constant" if constant else ""
        print(
            f"SmallShear ({mult_lbl:g}x{mode_tag}) - applied {n_shear} shear "
            f"(H={SHEAR_MAX_ANGLE_HELIX * scale:.2f}°, "
            f"E={SHEAR_MAX_ANGLE_SHEET * scale:.2f}°, "
            f"L={SHEAR_MAX_ANGLE_LOOP * scale:.2f}°) and "
            f"{n_small} small "
            f"(H={SMALL_MAX_ANGLE_HELIX * scale:.2f}°, "
            f"E={SMALL_MAX_ANGLE_SHEET * scale:.2f}°, "
            f"L={SMALL_MAX_ANGLE_LOOP * scale:.2f}°) moves"
        )
        if trailing_blank:
            print()


def build_interface_sampling_setup(
    pose: Pose,
    virtual_root: int,
    jump_a_id: int,
    jump_b_id: int,
    interface_residues: Iterable[int],
    *,
    interface_cutoff: float,
    chromophore_res_indices: Iterable[int],
    coordinating_res_indices: Iterable[int],
    smallshear: float = 0.0,
    mobile_residues: Iterable[int] | None = None,
    expand_mobile_scope: bool = False,
    sidechain_only: bool = False,
    backbone_only: bool = False,
) -> dict:
    """
    Build shared MoveMaps, packer fixed-residue set, and SmallShear setup
    for interface protocols.
    """
    if sidechain_only and backbone_only:
        raise ValueError("Cannot specify both sidechain_only and backbone_only (--dof).")
    res_sets = get_residue_sets(pose)
    jump_map = get_jump_map(pose, virtual_root)
    chrom_residues = res_sets["chromophore"] | set(chromophore_res_indices)
    coord_residues = set(coordinating_res_indices)
    het_residues = res_sets["water"] | res_sets["ligand"] | res_sets["metal"]

    allowed_mobile = set(mobile_residues) if mobile_residues is not None else None
    fixed_all_residues = set(chrom_residues)

    fixed_packer_residues = (
        res_sets["virtual"]
        | res_sets["water"]
        | res_sets["metal"]
        | res_sets["ligand"]
        | chrom_residues
        | coord_residues
    )
    if allowed_mobile is not None:
        fixed_packer_residues |= res_sets["all"] - allowed_mobile

    if allowed_mobile is not None and expand_mobile_scope:
        mobile_interface = allowed_mobile - fixed_all_residues
    else:
        mobile_interface = set(interface_residues) - fixed_all_residues
        if allowed_mobile is not None:
            mobile_interface &= allowed_mobile
    iface_waters = (
        get_residues_within_cutoff(
            pose,
            interface_residues,
            interface_cutoff,
            include_targets=False,
            exclude_waters=False,
        )
        & res_sets["water"]
    )
    if allowed_mobile is not None:
        iface_waters &= allowed_mobile
    iface_het = (mobile_interface & het_residues) | iface_waters
    iface_het_jumps = select_jumps(pose, virtual_root, iface_het) - {jump_a_id, jump_b_id}
    iface_het_children = {r for r in jump_map.values() if r in iface_het}

    jump_downstream = get_jump_downstream_residues(pose, virtual_root)
    partner_b_res = jump_downstream.get(jump_b_id, set()) - res_sets["virtual"] - res_sets["water"]
    jump_b_mobile = (
        not sidechain_only
        and (allowed_mobile is None or bool(partner_b_res & allowed_mobile))
        and bool(partner_b_res - fixed_all_residues)
    )

    iface_bb = set() if sidechain_only else (mobile_interface - het_residues)
    iface_chi = (
        set() if backbone_only else (mobile_interface - (res_sets["metal"] | res_sets["water"]))
    )
    cart_bb_het = set() if sidechain_only else iface_het_children
    cart_chi_het = set() if (backbone_only or sidechain_only) else iface_het_children
    eff_complex_jumps = (
        set() if sidechain_only else (({jump_b_id} if jump_b_mobile else set()) | iface_het_jumps)
    )
    eff_sep_jumps = set() if sidechain_only else iface_het_jumps

    movemap_complex_torsion = build_movemap(
        default_bb=False,
        default_chi=False,
        default_jump=False,
        bb_residues=iface_bb,
        chi_residues=iface_chi,
        mobile_jumps=eff_complex_jumps,
        fixed_all_residues=fixed_all_residues,
    )
    movemap_complex_cartesian = build_movemap(
        base_movemap=movemap_complex_torsion,
        bb_residues=cart_bb_het,
        chi_residues=cart_chi_het,
        mobile_jumps=eff_complex_jumps,
        fixed_all_residues=fixed_all_residues,
    )

    movemap_sep_torsion = build_movemap(
        default_bb=False,
        default_chi=False,
        default_jump=False,
        bb_residues=iface_bb,
        chi_residues=iface_chi,
        mobile_jumps=eff_sep_jumps,
        fixed_all_residues=fixed_all_residues,
    )
    movemap_sep_cartesian = build_movemap(
        base_movemap=movemap_sep_torsion,
        bb_residues=cart_bb_het,
        chi_residues=cart_chi_het,
        mobile_jumps=eff_sep_jumps,
        fixed_all_residues=fixed_all_residues,
    )

    extra_fixed_all = (
        (res_sets["all"] - allowed_mobile - res_sets["virtual"])
        if allowed_mobile is not None
        else set()
    )
    full_fixed_all = fixed_all_residues | extra_fixed_all
    full_fixed_jumps = (
        select_jumps(pose, virtual_root, full_fixed_all, include_downstream=True)
        - ({jump_b_id} if jump_b_mobile else set())
    ) | {jump_a_id}
    if not jump_b_mobile:
        full_fixed_jumps.add(jump_b_id)
    full_sep_fixed_jumps = full_fixed_jumps | {jump_b_id}
    cart_het_residues = het_residues - full_fixed_all
    cart_het_jumps = select_jumps(pose, virtual_root, cart_het_residues) - {jump_a_id, jump_b_id}
    cart_het_children = {r for r in jump_map.values() if r in cart_het_residues}

    movemap_full_complex_torsion = build_movemap(
        default_bb=not sidechain_only,
        default_chi=not backbone_only,
        default_jump=not sidechain_only,
        fixed_bb_residues=het_residues,
        fixed_chi_residues=res_sets["metal"] | res_sets["water"],
        fixed_jumps=full_fixed_jumps,
        fixed_all_residues=full_fixed_all,
    )
    movemap_full_complex_cartesian = build_movemap(
        base_movemap=movemap_full_complex_torsion,
        bb_residues=set() if sidechain_only else cart_het_children,
        chi_residues=set() if (backbone_only or sidechain_only) else cart_het_children,
        mobile_jumps=set() if sidechain_only else cart_het_jumps,
        fixed_jumps=full_fixed_jumps,
        fixed_all_residues=full_fixed_all,
    )
    movemap_full_sep_torsion = build_movemap(
        base_movemap=movemap_full_complex_torsion,
        fixed_jumps=full_sep_fixed_jumps,
    )
    movemap_full_sep_cartesian = build_movemap(
        base_movemap=movemap_full_complex_cartesian,
        fixed_jumps=full_sep_fixed_jumps,
    )

    smallshear_mult = float(smallshear)
    if smallshear_mult < 0.0:
        raise ValueError(f"smallshear must be >= 0 (got {smallshear}).")
    if sidechain_only and smallshear_mult > 0.0:
        raise ValueError("Cannot combine --dof sidechain with --smallshear.")

    smallshear_residues = {
        r
        for r in ((mobile_interface & res_sets["protein"]) - chrom_residues - coord_residues)
        if movemap_complex_torsion.get_bb(r)
    }
    movemap_smallshear = (
        build_movemap(
            default_bb=False,
            default_chi=False,
            default_jump=False,
            bb_residues=smallshear_residues,
        )
        if smallshear_mult > 0.0 and smallshear_residues
        else None
    )

    return {
        "chromophore_residues": chrom_residues,
        "fixed_packer_residues": fixed_packer_residues,
        "movemap_complex_torsion": movemap_complex_torsion,
        "movemap_complex_cartesian": movemap_complex_cartesian,
        "movemap_sep_torsion": movemap_sep_torsion,
        "movemap_sep_cartesian": movemap_sep_cartesian,
        "movemap_full_complex_torsion": movemap_full_complex_torsion,
        "movemap_full_complex_cartesian": movemap_full_complex_cartesian,
        "movemap_full_sep_torsion": movemap_full_sep_torsion,
        "movemap_full_sep_cartesian": movemap_full_sep_cartesian,
        "jump_b_mobile": jump_b_mobile,
        "smallshear_mult": smallshear_mult,
        "repack_residues": sorted(mobile_interface),
        "smallshear_residues": smallshear_residues,
        "movemap_smallshear": movemap_smallshear,
    }


def resolve_clone_interface_setup(
    base_setup: dict,
    pose: Pose,
    *,
    base_interface_set: set[int],
    clone_interface_set: set[int],
    virtual_root: int,
    jump_a_id: int,
    jump_b_id: int,
    interface_cutoff: float,
    chromophore_res_indices: Iterable[int],
    coordinating_res_indices: Iterable[int],
    resolved_mobile: set[int] | None,
    mobile_residues: list[str] | None,
    fixed_residues: list[str] | None,
    shell_cutoff: float | None,
    expand_mobile_scope: bool,
    sidechain_only: bool,
    backbone_only: bool,
    verbose: bool = True,
) -> dict:
    """
    Return `base_setup` or rebuild per-clone MoveMaps/repack sets when
    post-jitter contacts expand.
    """
    if clone_interface_set == base_interface_set:
        return base_setup
    clone_interface_residues = sorted(clone_interface_set)
    clone_mobile = (
        resolve_mobility_selection(
            pose,
            fixed_labels=fixed_residues,
            relax_shell=shell_cutoff,
            default_seed_residues=clone_interface_residues,
            verbose=verbose,
        )
        if (shell_cutoff is not None and not mobile_residues)
        else resolved_mobile
    )
    return build_interface_sampling_setup(
        pose,
        virtual_root,
        jump_a_id,
        jump_b_id,
        clone_interface_residues,
        interface_cutoff=interface_cutoff,
        chromophore_res_indices=chromophore_res_indices,
        coordinating_res_indices=coordinating_res_indices,
        smallshear=0.0,
        mobile_residues=clone_mobile,
        expand_mobile_scope=expand_mobile_scope,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
    )


def _resolve_relax_movemaps_and_packer(
    prepared,
    pose: Pose,
    *,
    chromophore_res_indices: Iterable[int] | None,
    mobile_residues: list[str] | None,
    fixed_residues: list[str] | None,
    resolved_mobile_residues: Iterable[int] | None,
    shell_cutoff: float | None,
    sidechain_only: bool,
    backbone_only: bool,
    movemap_torsion: MoveMap | None,
    movemap_cartesian: MoveMap | None,
    fixed_packer_residues: Iterable[int] | None,
    smallshear: float,
    verbose: bool,
) -> tuple[
    dict[str, set[int]],
    set[int],
    MoveMap,
    MoveMap,
    set[int],
    float,
    set[int],
    MoveMap | None,
]:
    """Resolve mobility masks, torsion/Cartesian MoveMaps, packer fixed set, and SmallShear."""
    res_sets = get_residue_sets(pose)
    jump_map = get_jump_map(pose, prepared.virtual_root)

    eff_chrom = (
        set(chromophore_res_indices)
        if chromophore_res_indices is not None
        else set(prepared.chromophore_res_indices)
    )
    chromophore_residues = res_sets["chromophore"] | eff_chrom
    het_residues = res_sets["water"] | res_sets["ligand"] | res_sets["metal"]

    default_shell_seed: set[int] = (
        set(prepared.pocket_res_indices)
        | set(chromophore_residues)
        | set(res_sets["ligand"])
        | set(res_sets["metal"])
        | set(prepared.coordinating_res_indices)
    )
    if shell_cutoff is not None and not mobile_residues and not default_shell_seed:
        for v in collect_interface_residues(
            pose, prepared.chain_ids, cutoff=INTERFACE_ANALYSIS_CUTOFF
        ).values():
            default_shell_seed.update(v.get("residues", []))

    if resolved_mobile_residues is not None:
        resolved_mobile = set(resolved_mobile_residues)
    else:
        resolved_mobile = resolve_mobility_selection(
            pose,
            mobile_labels=mobile_residues,
            fixed_labels=fixed_residues,
            relax_shell=shell_cutoff,
            default_seed_residues=default_shell_seed,
            verbose=verbose,
        )

    fixed_all_residues = set(chromophore_residues)
    if resolved_mobile is not None:
        fixed_all_residues |= res_sets["all"] - resolved_mobile - res_sets["virtual"]

    if movemap_torsion is None:
        fixed_torsion_jumps = select_jumps(
            pose, prepared.virtual_root, fixed_all_residues, include_downstream=True
        )
        movemap_torsion = build_movemap(
            default_bb=not sidechain_only,
            default_chi=not backbone_only,
            default_jump=not sidechain_only,
            fixed_bb_residues=het_residues,
            fixed_chi_residues=res_sets["metal"] | res_sets["water"],
            fixed_jumps=fixed_torsion_jumps,
            fixed_all_residues=fixed_all_residues,
        )

    if movemap_cartesian is None:
        cart_het_residues = het_residues - fixed_all_residues
        cart_het_jumps = {j for j, r in jump_map.items() if r in cart_het_residues}
        cart_het_children = {r for r in jump_map.values() if r in cart_het_residues}
        movemap_cartesian = build_movemap(
            base_movemap=movemap_torsion,
            bb_residues=set() if sidechain_only else cart_het_children,
            chi_residues=set() if (backbone_only or sidechain_only) else cart_het_children,
            mobile_jumps=set() if sidechain_only else cart_het_jumps,
            fixed_all_residues=fixed_all_residues,
        )

    if fixed_packer_residues is None:
        fixed_packer_set: set[int] = (
            res_sets["virtual"]
            | res_sets["water"]
            | res_sets["metal"]
            | res_sets["ligand"]
            | chromophore_residues
            | prepared.coordinating_res_indices
        )
    else:
        fixed_packer_set = set(fixed_packer_residues)
    if resolved_mobile is not None:
        fixed_packer_set |= res_sets["all"] - resolved_mobile

    smallshear_mult = float(smallshear)
    smallshear_residues = {
        r
        for r in (res_sets["protein"] - chromophore_residues - prepared.coordinating_res_indices)
        if movemap_torsion.get_bb(r)
    }
    movemap_smallshear = (
        build_movemap(
            default_bb=False,
            default_chi=False,
            default_jump=False,
            bb_residues=smallshear_residues,
        )
        if smallshear_mult > 0.0 and smallshear_residues
        else None
    )
    return (
        res_sets,
        chromophore_residues,
        movemap_torsion,
        movemap_cartesian,
        fixed_packer_set,
        smallshear_mult,
        smallshear_residues,
        movemap_smallshear,
    )


def _build_relax_stream_table(
    *,
    show_ss_col: bool,
    include_lig: bool,
    include_met: bool,
) -> StreamTable:
    """Create the streaming cycle-metrics table for constrained relaxation."""
    headers: list[str] = ["Cycle", "fa_rep", "Alpha"]
    aligns: list[str] = [">", ">", ">"]
    if show_ss_col:
        headers.append("SmallShear")
        aligns.append(">")
    headers.extend(["Score (REU)", "ΔInitial (REU)", "ΔPrevious (REU)", "Cα (Å)", "Complex (Å)"])
    aligns.extend([">", ">", ">", ">", ">"])
    if include_lig:
        headers.append("Ligand (Å)")
        aligns.append(">")
    if include_met:
        headers.append("Metal Δd (Å)")
        aligns.append(">")
    return StreamTable(headers, [len(h) for h in headers], aligns)


def _format_relax_stream_cells(
    cycle_num: int,
    fa_rep_val: float,
    alpha_val: float,
    ss_val: float,
    total_val: float,
    d_init: float,
    d_prev: float,
    rmsd_map: dict[str, float],
    *,
    show_ss_col: bool,
    include_lig: bool,
    include_met: bool,
) -> list[str]:
    """Format one row of the streaming relaxation metrics table."""
    cells = [str(cycle_num), f"{fa_rep_val:.2f}", f"{alpha_val:.2f}"]
    if show_ss_col:
        cells.append(f"{ss_val:.2f}")
    cells.extend(
        [
            f"{total_val:.2f}",
            f"{d_init:+.2f}",
            f"{d_prev:+.2f}",
            f"{rmsd_map['ca_rmsd']:.3f}" if "ca_rmsd" in rmsd_map else "-",
            f"{rmsd_map.get('overall_heavy_rmsd', 0.0):.3f}",
        ]
    )
    if include_lig:
        cells.append(
            f"{rmsd_map['ligand_heavy_rmsd']:.3f}" if "ligand_heavy_rmsd" in rmsd_map else "-"
        )
    if include_met:
        cells.append(
            f"{rmsd_map['metal_contact_mean_dd']:.3f}"
            if "metal_contact_mean_dd" in rmsd_map
            else "-"
        )
    return cells


def _dump_cycle_pose(
    prepared,
    pose: Pose,
    dump_all_dir: str,
    base_stem: str,
    out_ext: str,
    cycle: int,
    cyc_w: int,
) -> None:
    """Dump an intermediate per-cycle pose when --dump-all is enabled."""
    cyc_pdb = os.path.join(dump_all_dir, f"{base_stem}_cycle{cycle + 1:0{cyc_w}d}_relaxed{out_ext}")
    dump_prepared_pose(prepared, cyc_pdb, pose=pose, verbose=False)


_UNSET: Any = object()


def _resolve_cfg(val: Any, cfg: Any, attr: str, default: Any) -> Any:
    if val is not _UNSET:
        return val
    if cfg is not None:
        return getattr(cfg, attr)
    return default


def run_constrained_relax(
    prepared,
    *,
    constraint_config: ConstraintConfig | None = None,
    relax_config: RelaxConfig | None = None,
    target_pose: Pose | None = None,
    initial_pose: Pose | None = None,
    use_pymol: bool = False,
    relax_scale: int = _UNSET,
    torsion_max_iter: int = _UNSET,
    cartesian_max_iter: int = _UNSET,
    tolerance: float = _UNSET,
    scale_pocket: float | None = _UNSET,
    scale_ligand: float | None = _UNSET,
    add_coordinate: bool = _UNSET,
    coordinate_scale: float | None = _UNSET,
    coord_tolerance: float = _UNSET,
    coord_exclude_residues: Iterable[int] | None = None,
    force_coordinate_weight: bool = False,
    add_interface: bool = _UNSET,
    interface_scale: float | None = _UNSET,
    interface_tolerance: float = _UNSET,
    add_metal: bool = _UNSET,
    add_basepair: bool = _UNSET,
    extra_constraints_fn: Callable[[Pose, int, float, bool], None] | None = None,
    mobile_residues: list[str] | None = None,
    fixed_residues: list[str] | None = None,
    resolved_mobile_residues: Iterable[int] | None = None,
    shell_cutoff: float | None = None,
    sidechain_only: bool = _UNSET,
    backbone_only: bool = _UNSET,
    scorefxn_name: str | None = None,
    base_scorefxn_torsion: ScoreFunction | None = None,
    base_scorefxn_cartesian: ScoreFunction | None = None,
    chromophore_res_indices: Iterable[int] | None = None,
    pack_only: bool = _UNSET,
    min_only: bool = _UNSET,
    torsion_only: bool = _UNSET,
    cartesian_only: bool = _UNSET,
    do_pack: bool | None = _UNSET,
    do_torsion: bool | None = _UNSET,
    do_cartesian: bool | None = _UNSET,
    reference: str | None = _UNSET,
    movemap_torsion: MoveMap | None = None,
    movemap_cartesian: MoveMap | None = None,
    repack_residues: Iterable[int] | None = None,
    repack_residues_fn: Callable[[Pose], Iterable[int]] | None = None,
    fixed_packer_residues: Iterable[int] | None = None,
    interface_residues_dict: dict[str, dict] | None = None,
    smallshear: float = 0.0,
    smallshear_constant: bool = False,
    record_history: bool = True,
    dump_all_dir: str | None = None,
    output_format: str = "auto",
    constraint_log_mode: Literal["none", "once", "every_cycle"] | None = None,
    in_place: bool = False,
    verbose: bool = True,
    detailed: bool = False,
) -> Pose:
    """
    Centralized 4+1 constrained torsion + Cartesian relaxation engine
    (standalone or sub-pose). Accepts frozen ConstraintConfig/RelaxConfig objects
    or equivalent flat keyword arguments (explicit flat kwargs override config objects).
    """
    scale_pocket = _resolve_cfg(
        scale_pocket, constraint_config, "scale_pocket", POCKET_CONSTRAINT_SCALE
    )
    scale_ligand = _resolve_cfg(
        scale_ligand, constraint_config, "scale_ligand", LIGAND_CONSTRAINT_SCALE
    )
    add_coordinate = _resolve_cfg(add_coordinate, constraint_config, "add_coordinate", True)
    coordinate_scale = _resolve_cfg(
        coordinate_scale, constraint_config, "coordinate_scale", COORDINATE_CONSTRAINT_SCALE
    )
    coord_tolerance = _resolve_cfg(
        coord_tolerance, constraint_config, "coord_tolerance", COORDINATE_CONSTRAINT_TOLERANCE
    )
    add_interface = _resolve_cfg(add_interface, constraint_config, "add_interface", True)
    interface_scale = _resolve_cfg(
        interface_scale, constraint_config, "interface_scale", INTERFACE_CONSTRAINT_SCALE
    )
    interface_tolerance = _resolve_cfg(
        interface_tolerance,
        constraint_config,
        "interface_tolerance",
        INTERFACE_DISTANCE_TOLERANCE,
    )
    add_metal = _resolve_cfg(add_metal, constraint_config, "add_metal", True)
    add_basepair = _resolve_cfg(add_basepair, constraint_config, "add_basepair", True)

    relax_scale = _resolve_cfg(relax_scale, relax_config, "relax_scale", DEFAULT_RELAX_SCALE)
    torsion_max_iter = _resolve_cfg(
        torsion_max_iter,
        relax_config,
        "torsion_max_iter",
        CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    )
    cartesian_max_iter = _resolve_cfg(
        cartesian_max_iter,
        relax_config,
        "cartesian_max_iter",
        CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    )
    tolerance = _resolve_cfg(tolerance, relax_config, "tolerance", CONSTRAINED_MINIMIZER_TOLERANCE)
    pack_only = _resolve_cfg(pack_only, relax_config, "pack_only", False)
    min_only = _resolve_cfg(min_only, relax_config, "min_only", False)
    torsion_only = _resolve_cfg(torsion_only, relax_config, "torsion_only", False)
    cartesian_only = _resolve_cfg(cartesian_only, relax_config, "cartesian_only", False)
    do_pack = _resolve_cfg(do_pack, relax_config, "do_pack", None)
    do_torsion = _resolve_cfg(do_torsion, relax_config, "do_torsion", None)
    do_cartesian = _resolve_cfg(do_cartesian, relax_config, "do_cartesian", None)
    sidechain_only = _resolve_cfg(sidechain_only, relax_config, "sidechain_only", False)
    backbone_only = _resolve_cfg(backbone_only, relax_config, "backbone_only", False)
    reference = _resolve_cfg(reference, relax_config, "reference", None)

    if constraint_log_mode not in (None, "none", "once", "every_cycle"):
        raise ValueError(
            f"Invalid constraint_log_mode={constraint_log_mode!r}; "
            "expected None, 'none', 'once', or 'every_cycle'."
        )
    eff_do_pack, eff_do_torsion, eff_do_cartesian = resolve_execution_flags(
        pack_only=pack_only,
        min_only=min_only,
        torsion_only=torsion_only,
        cartesian_only=cartesian_only,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        do_pack=do_pack,
        do_torsion=do_torsion,
        do_cartesian=do_cartesian,
        smallshear=smallshear,
    )
    num_cycles, ramp_len, plateau_len = resolve_relax_schedule(relax_scale)

    is_standalone = target_pose is None
    pose = (prepared.pose if in_place else prepared.pose.clone()) if is_standalone else target_pose
    initial = (
        initial_pose
        if initial_pose is not None
        else (prepared.initial if is_standalone else pose.clone())
    )
    pmm = prepared.pmm if (is_standalone and use_pymol) else None

    eff_scorefxn_name = scorefxn_name or prepared.scorefxn_name or SCORE_DEFAULT_SCOREFXN
    if base_scorefxn_torsion is not None and base_scorefxn_cartesian is not None:
        sfxn_base_torsion, sfxn_base_cartesian = base_scorefxn_torsion, base_scorefxn_cartesian
    else:
        eff_scorefxn_name, sfxn_base_torsion, sfxn_base_cartesian = resolve_base_scorefunctions(
            prepared, scorefxn_name
        )

    if is_standalone and in_place:
        prepared.scorefxn_name = eff_scorefxn_name

    native_fa_rep = float(sfxn_base_torsion.get_weight(score_type_from_name("fa_rep")))
    target_fa_rep = native_fa_rep if native_fa_rep > 0.0 else float(FA_REP)

    show_detail = bool(verbose and detailed)
    show_table = bool(verbose and not detailed)
    eff_cstr_mode = (
        constraint_log_mode
        if constraint_log_mode is not None
        else ("every_cycle" if show_detail else "none")
    )
    eff_record_history = bool(record_history and is_standalone and in_place)
    need_scores = bool(verbose or eff_record_history)
    terms = None
    init_score = 0.0
    prev_score = 0.0
    init_rmsd_map: dict[str, float] = {}
    history: list[dict] = []
    if is_standalone and in_place:
        prepared.relax_history = history

    if need_scores:
        init_score, terms, init_term_map, init_rmsd_map = score_and_report_dry(
            pose,
            initial,
            terms=None,
            leading_blank=True,
            scorefxn_name=eff_scorefxn_name,
            include_waters=prepared.score_waters,
            verbose=show_detail,
            return_breakdown=True,
        )
        prev_score = float(init_score)
        if eff_record_history:
            history.append(
                {
                    "cycle": 0,
                    "fa_rep_weight": target_fa_rep,
                    "coord_weight": 0.0,
                    "alpha": 1.0,
                    "smallshear_scale": 0.0,
                    "total_score": float(init_score),
                    "delta_initial": 0.0,
                    "delta_prev": 0.0,
                    "rmsd": init_rmsd_map,
                    "terms": init_term_map,
                }
            )

    if reference not in (None, "initial", "current"):
        raise ValueError(
            f"Invalid reference={reference!r}; expected None, 'initial', or 'current'."
        )

    alpha_ramp = sinusoidal_ramp(1.0, 0.0, num_cycles)
    fa_rep_ramp = (
        sinusoidal_ramp(0.05 * target_fa_rep, target_fa_rep, ramp_len)
        + [target_fa_rep] * plateau_len
    )

    (
        res_sets,
        chromophore_residues,
        movemap_torsion,
        movemap_cartesian,
        fixed_packer_set,
        smallshear_mult,
        smallshear_residues,
        movemap_smallshear,
    ) = _resolve_relax_movemaps_and_packer(
        prepared,
        pose,
        chromophore_res_indices=chromophore_res_indices,
        mobile_residues=mobile_residues,
        fixed_residues=fixed_residues,
        resolved_mobile_residues=resolved_mobile_residues,
        shell_cutoff=shell_cutoff,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        movemap_torsion=movemap_torsion,
        movemap_cartesian=movemap_cartesian,
        fixed_packer_residues=fixed_packer_residues,
        smallshear=smallshear,
        verbose=verbose,
    )

    show_ss_col = bool(movemap_smallshear is not None and smallshear_mult > 0.0)
    show_lig_col = "ligand_heavy_rmsd" in init_rmsd_map or bool(res_sets["ligand"])
    show_met_col = "metal_contact_mean_dd" in init_rmsd_map

    stream_table: StreamTable | None = None
    cyc_w = max(2, len(str(num_cycles)))
    base_stem = input_stem(prepared.input_pdb_path)
    out_ext = infer_output_ext(prepared.input_pdb_path, output_format)
    if dump_all_dir is not None:
        os.makedirs(dump_all_dir, exist_ok=True)

    for cycle in range(num_cycles):
        if show_detail:
            print_section(f"CONSTRAINED RELAXATION : CYCLE {cycle + 1}/{num_cycles}")

        get_secondary_structure(pose)
        eff_add_interface = bool(add_interface) and (interface_scale is not None)
        cycle_interface_dict = (
            interface_residues_dict
            if interface_residues_dict is not None
            else (
                collect_interface_residues(
                    pose,
                    prepared.chain_ids,
                    cutoff=INTERFACE_DISTANCE_CUTOFF,
                )
                if eff_add_interface
                else {}
            )
        )

        current = pose.clone()
        pose.remove_constraints()
        pose.update_residue_neighbors()

        scorefxn_torsion = reset_score_weights(
            sfxn_base_torsion, is_cartesian=False, coordinate_scale=coordinate_scale
        )
        scorefxn_cartesian = reset_score_weights(
            sfxn_base_cartesian, is_cartesian=True, coordinate_scale=coordinate_scale
        )

        if reference == "initial":
            alpha = 1.0
        elif reference == "current":
            alpha = 0.0
        else:
            alpha = alpha_ramp[cycle]

        eff_add_coordinate = bool(add_coordinate) and (coordinate_scale is not None)
        verb_cstr = (eff_cstr_mode == "every_cycle") or (eff_cstr_mode == "once" and cycle == 0)

        c_counts = add_constraints(
            pose,
            cycle_interface_dict,
            anchor_atom_id=prepared.anchor_atom_id,
            add_coordinate=eff_add_coordinate,
            add_interface=add_interface,
            add_basepair=add_basepair,
            add_metal=add_metal,
            initial=initial,
            current=current,
            alpha=alpha,
            pocket_res_indices=prepared.pocket_res_indices,
            coordinating_res_indices=prepared.coordinating_res_indices,
            chromophore_res_indices=chromophore_residues,
            chain_starts=prepared.chain_starts,
            chain_ends=prepared.chain_ends,
            coord_exclude_residues=coord_exclude_residues,
            coordinate_scale=coordinate_scale,
            coord_tolerance=coord_tolerance,
            scale_pocket=scale_pocket,
            scale_ligand=scale_ligand,
            interface_tolerance=interface_tolerance,
            interface_scale=interface_scale,
            verbose=verb_cstr,
        )

        if show_table and cycle == 0:
            print_section("CONSTRAINED RELAXATION")
            print_kv_block([("Restraints", format_constraints_summary(c_counts))])
            stream_table = _build_relax_stream_table(
                show_ss_col=show_ss_col,
                include_lig=show_lig_col,
                include_met=show_met_col,
            )
            stream_table.print_header(leading_blank=True)
            stream_table.print_row(
                _format_relax_stream_cells(
                    0,
                    target_fa_rep,
                    1.0,
                    0.0,
                    float(init_score),
                    0.0,
                    0.0,
                    init_rmsd_map,
                    show_ss_col=show_ss_col,
                    include_lig=show_lig_col,
                    include_met=show_met_col,
                )
            )

        if extra_constraints_fn is not None:
            extra_constraints_fn(pose, cycle, alpha, verb_cstr)

        current_fa_rep = fa_rep_ramp[cycle]
        scorefxn_torsion.set_weight(score_type_from_name("fa_rep"), current_fa_rep)
        scorefxn_cartesian.set_weight(score_type_from_name("fa_rep"), current_fa_rep)

        eff_coord_weight = COORDINATE if (eff_add_coordinate or force_coordinate_weight) else 0.0
        scorefxn_torsion.set_weight(rosetta.core.scoring.coordinate_constraint, eff_coord_weight)
        scorefxn_cartesian.set_weight(rosetta.core.scoring.coordinate_constraint, eff_coord_weight)

        ss_scale = resolve_smallshear_scale(
            smallshear_mult,
            cycle,
            ramp_cycles=ramp_len,
            total_cycles=num_cycles,
            constant=smallshear_constant,
            fa_ramping=(ramp_len > 0),
        )
        if movemap_smallshear is not None and ss_scale > 0.0:
            apply_smallshear_moves(
                pose,
                movemap_smallshear,
                smallshear_residues,
                ss_scale,
                report_mult=smallshear_mult,
                constant=smallshear_constant,
                verbose=show_detail,
            )

        if eff_do_pack:
            cycle_repack = (
                list(repack_residues_fn(pose))
                if repack_residues_fn is not None
                else repack_residues
            )
            packer_task = build_packer_task(
                pose,
                repack_residues=cycle_repack,
                fixed_residues=fixed_packer_set,
            )
            run_repacking(pose, scorefxn_torsion, packer_task)

        if eff_do_torsion:
            run_minimization(
                pose,
                movemap_torsion,
                scorefxn_torsion,
                cartesian=False,
                min_type="dfpmin_armijo_nonmonotone",
                tolerance=tolerance,
                max_iter=torsion_max_iter,
            )

        if eff_do_cartesian:
            run_minimization(
                pose,
                movemap_cartesian,
                scorefxn_cartesian,
                cartesian=True,
                min_type="lbfgs_armijo_nonmonotone",
                tolerance=tolerance,
                max_iter=cartesian_max_iter,
            )

        if verbose or eff_record_history:
            cyc_score, _, cyc_term_map, cyc_rmsd_map = score_and_report_dry(
                pose,
                initial,
                terms=terms,
                leading_blank=True,
                scorefxn_name=eff_scorefxn_name,
                include_waters=prepared.score_waters,
                verbose=show_detail,
                return_breakdown=True,
            )
            cyc_f = float(cyc_score)
            d_init = cyc_f - float(init_score)
            d_prev = cyc_f - prev_score
            if show_table and stream_table is not None:
                stream_table.print_row(
                    _format_relax_stream_cells(
                        cycle + 1,
                        float(current_fa_rep),
                        float(alpha),
                        float(ss_scale),
                        cyc_f,
                        d_init,
                        d_prev,
                        cyc_rmsd_map,
                        show_ss_col=show_ss_col,
                        include_lig=show_lig_col,
                        include_met=show_met_col,
                    )
                )
            if eff_record_history:
                history.append(
                    {
                        "cycle": cycle + 1,
                        "fa_rep_weight": float(current_fa_rep),
                        "coord_weight": float(eff_coord_weight),
                        "alpha": float(alpha),
                        "smallshear_scale": float(ss_scale),
                        "total_score": cyc_f,
                        "delta_initial": d_init,
                        "delta_prev": d_prev,
                        "rmsd": cyc_rmsd_map,
                        "terms": cyc_term_map,
                    }
                )
            prev_score = cyc_f

        if pmm is not None:
            pmm.apply(pose)

        if dump_all_dir is not None:
            _dump_cycle_pose(prepared, pose, dump_all_dir, base_stem, out_ext, cycle, cyc_w)

    pose.remove_constraints()
    pose.energies().clear()
    return pose


def compute_mutation_shell_residues(
    pose: Pose,
    mut_indices: Iterable[int],
    shell_cutoff: float,
    *,
    resolved_mobile: set[int] | None = None,
) -> set[int]:
    """
    Return residue indices within `shell_cutoff` Å of `mut_indices`,
    filtered by `resolved_mobile`.
    """
    shell = get_residues_within_cutoff(
        pose,
        mut_indices,
        shell_cutoff,
        include_targets=True,
        exclude_virtual=True,
        exclude_waters=False,
    )
    if resolved_mobile is not None:
        shell &= resolved_mobile
    return shell


def run_local_relax(
    prepared,
    target_pose: Pose,
    mut_indices: Iterable[int] | None = None,
    *,
    shell_cutoff: float = LOCAL_SHELL_CUTOFF,
    shell_residues: set[int] | None = None,
    resolved_mobile: set[int] | None = None,
    res_sets: dict[str, set[int]] | None = None,
    jump_map: dict[int, int] | None = None,
    chromophore_res_indices: Iterable[int] | None = None,
    fixed_all_residues: set[int] | None = None,
    fixed_packer_residues: Iterable[int] | None = None,
    relax_scale: int = DEFAULT_RELAX_SCALE,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE,
    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE,
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE,
    add_coordinate: bool = True,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
    coord_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE,
    add_interface: bool = True,
    interface_scale: float | None = INTERFACE_CONSTRAINT_SCALE,
    interface_tolerance: float = INTERFACE_DISTANCE_TOLERANCE,
    add_metal: bool = True,
    add_basepair: bool = True,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    scorefxn_name: str | None = None,
    base_scorefxn_torsion: ScoreFunction | None = None,
    base_scorefxn_cartesian: ScoreFunction | None = None,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    reference: str | None = None,
    movemap_torsion: MoveMap | None = None,
    movemap_cartesian: MoveMap | None = None,
    repack_residues: Iterable[int] | None = None,
    interface_residues_dict: dict[str, dict] | None = None,
    constraint_log_mode: Literal["none", "once", "every_cycle"] | None = None,
    verbose: bool = False,
    detailed: bool = False,
) -> set[int] | None:
    """Run restricted 4+1 relaxation using explicit interface MoveMaps or a mutation shell."""
    eff_chrom = chromophore_res_indices

    if movemap_torsion is not None and movemap_cartesian is not None:
        run_constrained_relax(
            prepared,
            target_pose=target_pose,
            use_pymol=False,
            smallshear=0.0,
            record_history=False,
            relax_scale=relax_scale,
            torsion_max_iter=torsion_max_iter,
            cartesian_max_iter=cartesian_max_iter,
            tolerance=tolerance,
            scale_pocket=scale_pocket,
            scale_ligand=scale_ligand,
            add_coordinate=add_coordinate,
            coordinate_scale=coordinate_scale,
            coord_tolerance=coord_tolerance,
            add_interface=add_interface,
            interface_scale=interface_scale,
            interface_tolerance=interface_tolerance,
            add_metal=add_metal,
            add_basepair=add_basepair,
            sidechain_only=sidechain_only,
            backbone_only=backbone_only,
            scorefxn_name=scorefxn_name,
            base_scorefxn_torsion=base_scorefxn_torsion,
            base_scorefxn_cartesian=base_scorefxn_cartesian,
            chromophore_res_indices=eff_chrom,
            do_pack=do_pack,
            do_torsion=do_torsion,
            do_cartesian=do_cartesian,
            reference=reference,
            movemap_torsion=movemap_torsion,
            movemap_cartesian=movemap_cartesian,
            repack_residues=repack_residues,
            fixed_packer_residues=fixed_packer_residues,
            interface_residues_dict=interface_residues_dict,
            constraint_log_mode=constraint_log_mode,
            verbose=verbose,
            detailed=detailed,
        )
        return None

    if (movemap_torsion is None) != (movemap_cartesian is None) and mut_indices is None:
        raise ValueError(
            "run_local_relax requires both movemap_torsion and movemap_cartesian "
            "when mut_indices is not provided."
        )

    if mut_indices is None:
        raise ValueError("run_local_relax requires either explicit MoveMaps or mut_indices.")

    if res_sets is None:
        res_sets = get_residue_sets(target_pose)
    if jump_map is None:
        jump_map = get_jump_map(target_pose, prepared.virtual_root)
    chrom_set = (
        set(eff_chrom)
        if eff_chrom is not None
        else (res_sets["chromophore"] | prepared.chromophore_res_indices)
    )
    if fixed_all_residues is None:
        fixed_all_residues = set(chrom_set)
    if fixed_packer_residues is None:
        fixed_pack_set = (
            res_sets["virtual"]
            | res_sets["water"]
            | res_sets["metal"]
            | res_sets["ligand"]
            | chrom_set
            | prepared.coordinating_res_indices
        )
    else:
        fixed_pack_set = set(fixed_packer_residues)

    het_residues = res_sets["water"] | res_sets["ligand"] | res_sets["metal"]
    if shell_residues is None:
        shell_residues = compute_mutation_shell_residues(
            target_pose,
            mut_indices,
            shell_cutoff,
            resolved_mobile=resolved_mobile,
        )
    else:
        shell_residues = set(shell_residues)
        if resolved_mobile is not None:
            shell_residues &= resolved_mobile

    mobile_shell = shell_residues - fixed_all_residues
    shell_het = mobile_shell & het_residues
    shell_het_jumps = select_jumps(target_pose, prepared.virtual_root, shell_het)
    shell_het_children = {r for r in jump_map.values() if r in shell_het}

    shell_bb = set() if sidechain_only else (mobile_shell - het_residues)
    shell_chi = set() if backbone_only else (mobile_shell - (res_sets["metal"] | res_sets["water"]))
    cart_bb_het = set() if sidechain_only else shell_het_children
    cart_chi_het = set() if (backbone_only or sidechain_only) else shell_het_children
    eff_shell_jumps = set() if sidechain_only else shell_het_jumps

    mm_torsion = build_movemap(
        default_bb=False,
        default_chi=False,
        default_jump=False,
        bb_residues=shell_bb,
        chi_residues=shell_chi,
        mobile_jumps=eff_shell_jumps,
        fixed_all_residues=fixed_all_residues,
    )
    mm_cartesian = build_movemap(
        base_movemap=mm_torsion,
        bb_residues=cart_bb_het,
        chi_residues=cart_chi_het,
        mobile_jumps=eff_shell_jumps,
        fixed_all_residues=fixed_all_residues,
    )
    local_fixed_packer = (
        set(res_sets["all"])
        if backbone_only
        else (
            (fixed_pack_set - set(mut_indices))
            | ((res_sets["all"] - resolved_mobile) if resolved_mobile is not None else set())
        )
    )
    run_constrained_relax(
        prepared,
        target_pose=target_pose,
        use_pymol=False,
        smallshear=0.0,
        record_history=False,
        relax_scale=relax_scale,
        torsion_max_iter=torsion_max_iter,
        cartesian_max_iter=cartesian_max_iter,
        tolerance=tolerance,
        scale_pocket=scale_pocket,
        scale_ligand=scale_ligand,
        add_coordinate=add_coordinate,
        coordinate_scale=coordinate_scale,
        coord_tolerance=coord_tolerance,
        add_interface=add_interface,
        interface_scale=interface_scale,
        interface_tolerance=interface_tolerance,
        add_metal=add_metal,
        add_basepair=add_basepair,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        scorefxn_name=scorefxn_name,
        base_scorefxn_torsion=base_scorefxn_torsion,
        base_scorefxn_cartesian=base_scorefxn_cartesian,
        chromophore_res_indices=chrom_set,
        do_pack=do_pack,
        do_torsion=do_torsion,
        do_cartesian=do_cartesian,
        reference=reference,
        movemap_torsion=mm_torsion,
        movemap_cartesian=mm_cartesian,
        repack_residues=shell_residues,
        fixed_packer_residues=local_fixed_packer,
        interface_residues_dict=interface_residues_dict,
        constraint_log_mode=constraint_log_mode,
        verbose=verbose,
        detailed=detailed,
    )
    return shell_residues


def run_full_relax(
    prepared,
    target_pose: Pose,
    mut_indices: Iterable[int] | None = None,
    *,
    resolved_mobile: set[int] | None = None,
    res_sets: dict[str, set[int]] | None = None,
    chromophore_res_indices: Iterable[int] | None = None,
    fixed_packer_residues: Iterable[int] | None = None,
    mobile_residues: list[str] | None = None,
    fixed_residues: list[str] | None = None,
    relax_scale: int = DEFAULT_RELAX_SCALE,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE,
    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE,
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE,
    add_coordinate: bool = True,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
    coord_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE,
    add_interface: bool = True,
    interface_scale: float | None = INTERFACE_CONSTRAINT_SCALE,
    interface_tolerance: float = INTERFACE_DISTANCE_TOLERANCE,
    add_metal: bool = True,
    add_basepair: bool = True,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    scorefxn_name: str | None = None,
    base_scorefxn_torsion: ScoreFunction | None = None,
    base_scorefxn_cartesian: ScoreFunction | None = None,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    reference: str | None = None,
    movemap_torsion: MoveMap | None = None,
    movemap_cartesian: MoveMap | None = None,
    repack_residues: Iterable[int] | None = None,
    interface_residues_dict: dict[str, dict] | None = None,
    constraint_log_mode: Literal["none", "once", "every_cycle"] | None = None,
    verbose: bool = False,
    detailed: bool = False,
) -> None:
    """Run full-pose 4+1 relaxation (with explicit full-pose MoveMaps or full-pose default)."""
    eff_chrom = chromophore_res_indices

    if movemap_torsion is not None or movemap_cartesian is not None or mut_indices is None:
        eff_fixed_packer = fixed_packer_residues
    else:
        if res_sets is None:
            res_sets = get_residue_sets(target_pose)
        chrom_set = (
            set(eff_chrom)
            if eff_chrom is not None
            else (res_sets["chromophore"] | prepared.chromophore_res_indices)
        )
        eff_chrom = chrom_set
        if fixed_packer_residues is None:
            fixed_pack_set = (
                res_sets["virtual"]
                | res_sets["water"]
                | res_sets["metal"]
                | res_sets["ligand"]
                | chrom_set
                | prepared.coordinating_res_indices
            )
        else:
            fixed_pack_set = set(fixed_packer_residues)

        eff_fixed_packer = (
            set(res_sets["all"])
            if backbone_only
            else (
                (fixed_pack_set - set(mut_indices))
                | ((res_sets["all"] - resolved_mobile) if resolved_mobile is not None else set())
            )
        )

    run_constrained_relax(
        prepared,
        target_pose=target_pose,
        use_pymol=False,
        smallshear=0.0,
        record_history=False,
        relax_scale=relax_scale,
        torsion_max_iter=torsion_max_iter,
        cartesian_max_iter=cartesian_max_iter,
        tolerance=tolerance,
        scale_pocket=scale_pocket,
        scale_ligand=scale_ligand,
        add_coordinate=add_coordinate,
        coordinate_scale=coordinate_scale,
        coord_tolerance=coord_tolerance,
        add_interface=add_interface,
        interface_scale=interface_scale,
        interface_tolerance=interface_tolerance,
        add_metal=add_metal,
        add_basepair=add_basepair,
        mobile_residues=None if resolved_mobile is not None else mobile_residues,
        fixed_residues=None if resolved_mobile is not None else fixed_residues,
        resolved_mobile_residues=resolved_mobile,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        scorefxn_name=scorefxn_name,
        base_scorefxn_torsion=base_scorefxn_torsion,
        base_scorefxn_cartesian=base_scorefxn_cartesian,
        chromophore_res_indices=eff_chrom,
        do_pack=do_pack,
        do_torsion=do_torsion,
        do_cartesian=do_cartesian,
        reference=reference,
        movemap_torsion=movemap_torsion,
        movemap_cartesian=movemap_cartesian,
        repack_residues=repack_residues,
        fixed_packer_residues=eff_fixed_packer,
        interface_residues_dict=interface_residues_dict,
        constraint_log_mode=constraint_log_mode,
        verbose=verbose,
        detailed=detailed,
    )


def run_interface_relax(
    prepared,
    target_pose: Pose,
    setup: dict,
    *,
    separated: bool = False,
    full_relax: bool = False,
    interface_residues_dict: dict[str, dict] | None = None,
    detailed: bool = False,
    **relax_kwargs,
) -> None:
    """Dispatch bound or separated interface relaxation (local vs full) from a setup dict."""
    state = "sep" if separated else "complex"
    if full_relax:
        run_full_relax(
            prepared,
            target_pose,
            movemap_torsion=setup[f"movemap_full_{state}_torsion"],
            movemap_cartesian=setup[f"movemap_full_{state}_cartesian"],
            repack_residues=setup["repack_residues"],
            fixed_packer_residues=setup["fixed_packer_residues"],
            interface_residues_dict=interface_residues_dict,
            detailed=detailed,
            **relax_kwargs,
        )
    else:
        run_local_relax(
            prepared,
            target_pose,
            movemap_torsion=setup[f"movemap_{state}_torsion"],
            movemap_cartesian=setup[f"movemap_{state}_cartesian"],
            repack_residues=setup["repack_residues"],
            fixed_packer_residues=setup["fixed_packer_residues"],
            interface_residues_dict=interface_residues_dict,
            detailed=detailed,
            **relax_kwargs,
        )
