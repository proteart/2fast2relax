from __future__ import annotations

import argparse
import math
import os
import time
from typing import TYPE_CHECKING

from pyrosetta import rosetta
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

from core.cli import (
    add_constraint_control_flags,
    add_constraint_scale_flags,
    add_dump_all_flag,
    add_execution_mode_flags,
    add_export_flags,
    add_input_pdb_flag,
    add_interface_definition_flags,
    add_interface_jitter_flags,
    add_io_directory_flags,
    add_minimizer_flags,
    add_mobility_flags,
    add_output_flag,
    add_output_format_flag,
    add_pyrosetta_prep_flags,
    add_reference_flag,
    add_relax_scale_flag,
    add_relax_scope_flag,
    add_scorefunction_flag,
    add_smallshear_flag,
    add_tether_flags,
    add_verbosity_flags,
    check_unique_output_paths,
    exclude_structure_suffixes,
    extract_prepare_kwargs,
    infer_output_ext,
    input_stem,
    is_cif_path,
    normalize_prepare_kwargs,
    parse_chain_group,
    parse_residue_labels,
    resolve_execution_flags,
    resolve_input_files,
    resolve_output_file,
    validate_relax_cli_args,
    validate_relax_scale,
)
from core.console import (
    StreamTable,
    pluralize,
    print_kv_block,
    print_protocol_banner,
    print_section,
)
from core.constants import (
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    DEFAULT_RELAX_SCALE,
    DOCK_CLONES,
    DOCK_RANK_WEIGHT_DSASA,
    DOCK_RANK_WEIGHT_IE,
    DOCK_RANK_WEIGHT_SC,
    DOCK_TETHER_STDDEV,
    INTERFACE_ANALYSIS_CUTOFF,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    INTERFACE_JITTER_SCALE,
    INTERFACE_MINIMIZER_TOLERANCE,
    INTERFACE_RANK_WEIGHT_DSASA,
    INTERFACE_RANK_WEIGHT_IE,
    INTERFACE_RANK_WEIGHT_SC,
    INTERFACE_ROTATION_JITTER,
    INTERFACE_TRANSLATION_JITTER,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
)
from engine import (
    BatchExporter,
    ConstraintConfig,
    RelaxConfig,
    apply_smallshear_moves,
    build_dock_export,
    build_interface_sampling_setup,
    build_movemap,
    build_separated_interface_dict,
    collect_group_interface_residues,
    compute_dock_metrics,
    compute_patch_normal_frame,
    dump_prepared_pose,
    emit_export,
    extract_subpose_by_chains,
    format_elapsed,
    format_prep_summary_lines,
    format_rmsd_summary_lines,
    get_jump_map,
    get_residue_sets,
    get_residues_by_chain,
    get_residues_within_cutoff,
    get_secondary_structure,
    partition_interface_waters,
    pdb_labels_to_indices,
    perturb_jump,
    print_dock_summary_report,
    rank_dock_poses,
    resolve_base_scorefunctions,
    resolve_clone_interface_setup,
    resolve_interface_chains,
    resolve_mobility_selection,
    resolve_relax_schedule,
    run_batch_cli,
    run_constrained_relax,
    run_interface_relax,
    score_and_report_dry,
    select_jumps,
)
from engine.constraints import add_tether_constraints
from engine.prepare import (
    PreparedPose,
    build_interface_fold_tree,
    prepare_pose,
    print_interface_fold_tree,
)
from engine.reporting import (
    format_jitter_line,
    format_mobility_summary,
    format_relax_schedule_lines,
    format_restraint_overrides,
    format_scorefunction_label,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.pose import Pose
    from pyrosetta.rosetta.core.scoring import ScoreFunction

__all__ = [
    "define_protocol",
    "run_protocol",
]


def _build_tether_dock_runner(
    prepared: PreparedPose,
    pose: Pose,
    *,
    group_a: list[str],
    group_b: list[str],
    jump_a_id: int,
    jump_b_id: int,
    interface_cutoff: float,
    tether_residues: list[str],
    tether_offset: float | None,
    tether_stddev: float,
    stage2_mobile_jump: bool,
    mobile_residues: list[str] | None,
    fixed_residues: list[str] | None,
    shell_cutoff: float | None,
    smallshear: float,
    constraint_cfg: ConstraintConfig,
    relax_cfg: RelaxConfig,
    eff_scorefxn_name: str,
    base_scorefxn_torsion: ScoreFunction,
    base_scorefxn_cartesian: ScoreFunction,
    verbose: bool,
    detailed: bool = False,
) -> tuple[bool, float, set[int], MoveMap | None, Callable[[Pose, int], None], dict[str, str]]:
    """Prepare MoveMaps, constraints, and two-stage clone runner for --tether docking mode."""
    show_detail = bool(verbose and detailed)
    sidechain_only = relax_cfg.sidechain_only
    backbone_only = relax_cfg.backbone_only
    eff_add_coordinate = bool(constraint_cfg.add_coordinate) and (
        constraint_cfg.coordinate_scale is not None
    )
    eff_tether_stddev = float(tether_stddev)
    separated_interface_dict = build_separated_interface_dict(
        pose, prepared.chain_ids, group_a, group_b
    )

    res_sets = get_residue_sets(pose)
    jump_map = get_jump_map(pose, prepared.virtual_root)
    chromophore_residues = res_sets["chromophore"] | prepared.chromophore_res_indices
    het_residues = res_sets["water"] | res_sets["ligand"] | res_sets["metal"]

    fixed_all_residues = set(chromophore_residues)
    fixed_packer_residues = (
        res_sets["virtual"]
        | res_sets["water"]
        | res_sets["metal"]
        | res_sets["ligand"]
        | chromophore_residues
        | prepared.coordinating_res_indices
    )

    res_a = get_residues_by_chain(pose, group_a)
    res_b = get_residues_by_chain(pose, group_b)
    _, waters_b = partition_interface_waters(pose, group_a, group_b)
    stage1_coord_exclude = res_b | set(waters_b)

    hotspot_indices = pdb_labels_to_indices(pose, tether_residues, verbose=verbose)
    if not hotspot_indices:
        raise ValueError("No valid --tether hotspot residues resolved in pose.")

    resolved_mobile = resolve_mobility_selection(
        pose,
        mobile_labels=mobile_residues,
        fixed_labels=fixed_residues,
        relax_shell=shell_cutoff,
        default_seed_residues=set(hotspot_indices) | res_b,
        verbose=verbose,
    )
    if resolved_mobile is not None:
        fixed_all_residues |= res_sets["all"] - resolved_mobile - res_sets["virtual"]
        fixed_packer_residues |= res_sets["all"] - resolved_mobile

    mobile_a = res_a - fixed_all_residues
    mobile_b = res_b - fixed_all_residues
    if not mobile_b:
        raise ValueError(
            "All Partner B residues are frozen by --mobile-residues / --fixed-residues; "
            "cannot dock Partner B with --tether."
        )

    patch_com, patch_normal = compute_patch_normal_frame(pose, hotspot_indices, group_a, group_b)
    tether_info = {
        "patch": "\n".join(
            [
                pluralize(len(hotspot_indices), "hotspot residue"),
                f"COM = ({patch_com[0]:.2f}, {patch_com[1]:.2f}, {patch_com[2]:.2f})",
                f"normal = ({patch_normal[0]:.3f}, {patch_normal[1]:.3f}, {patch_normal[2]:.3f})",
            ]
        ),
        "tether": "\n".join(
            part
            for part in (
                f"hotspots = {', '.join(tether_residues)}",
                f"offset = {'auto' if tether_offset is None else f'{tether_offset:g} Å'}",
                f"stddev = {eff_tether_stddev:g} Å",
                "stage 2 mobile jump" if stage2_mobile_jump else None,
            )
            if part is not None
        ),
    }

    hotspot_shell_a = (
        get_residues_within_cutoff(
            pose,
            hotspot_indices,
            max(interface_cutoff, 8.0),
            include_targets=True,
            exclude_virtual=True,
            exclude_waters=True,
        )
        & res_a
    )
    stage1_chi = (
        set() if backbone_only else (mobile_a | mobile_b) - (res_sets["metal"] | res_sets["water"])
    )

    mm_stage1_torsion = build_movemap(
        default_bb=False,
        default_chi=False,
        default_jump=False,
        chi_residues=stage1_chi,
        mobile_jumps={jump_b_id},
        fixed_all_residues=fixed_all_residues,
    )
    mm_stage1_cartesian = mm_stage1_torsion.clone()

    stage2_bb = set() if sidechain_only else (mobile_b - het_residues)
    stage2_b_het = mobile_b & het_residues
    stage2_b_het_children = {r for r in jump_map.values() if r in stage2_b_het}
    stage2_b_het_jumps = select_jumps(pose, prepared.virtual_root, stage2_b_het) - {
        jump_a_id,
        jump_b_id,
    }
    stage2_jumps = {jump_b_id} if stage2_mobile_jump else set()

    mm_stage2_torsion = build_movemap(
        default_bb=False,
        default_chi=False,
        default_jump=False,
        bb_residues=stage2_bb,
        chi_residues=stage1_chi,
        mobile_jumps=stage2_jumps,
        fixed_all_residues=fixed_all_residues,
    )
    mm_stage2_cartesian = build_movemap(
        base_movemap=mm_stage2_torsion,
        bb_residues=set() if sidechain_only else stage2_b_het_children,
        chi_residues=set() if (backbone_only or sidechain_only) else stage2_b_het_children,
        mobile_jumps=stage2_jumps | (set() if sidechain_only else stage2_b_het_jumps),
        fixed_all_residues=fixed_all_residues,
    )

    smallshear_mult = float(smallshear)
    smallshear_residues = (
        (mobile_b & res_sets["protein"]) - chromophore_residues - prepared.coordinating_res_indices
    )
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

    def _stage1_tether(p, _cycle, _alpha, verb) -> None:
        add_tether_constraints(
            p,
            prepared.anchor_atom_id,
            res_b,
            patch_com,
            patch_normal,
            offset=tether_offset,
            stddev=eff_tether_stddev,
            verbose=verb,
        )

    def _stage1_repack(p) -> list[int]:
        _, s1_iface_list = collect_group_interface_residues(
            p, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
        )
        return sorted(hotspot_shell_a | set(s1_iface_list) | res_b)

    def _stage2_repack(p) -> list[int]:
        _, s2_iface_list = collect_group_interface_residues(
            p, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
        )
        if s2_iface_list:
            s2_shell = get_residues_within_cutoff(
                p,
                s2_iface_list,
                max(interface_cutoff, 8.0),
                include_targets=True,
                exclude_virtual=True,
                exclude_waters=True,
            ) & (res_a | res_b)
            return sorted(hotspot_shell_a | s2_shell)
        return sorted(hotspot_shell_a | res_b)

    tether_relax_shared = {
        "use_pymol": False,
        **constraint_cfg.as_kwargs(),
        "add_coordinate": eff_add_coordinate,
        **relax_cfg.as_kwargs(include_mode_flags=False),
        "scorefxn_name": eff_scorefxn_name,
        "base_scorefxn_torsion": base_scorefxn_torsion,
        "base_scorefxn_cartesian": base_scorefxn_cartesian,
        "chromophore_res_indices": chromophore_residues,
        "fixed_packer_residues": fixed_packer_residues,
        "interface_residues_dict": separated_interface_dict,
        "smallshear": 0.0,
        "record_history": False,
        "detailed": detailed,
        "verbose": False,
    }

    def _run_clone(pose_dock: Pose, clone: int) -> None:
        # Stage 1: Rigid-body docking guided onto hotspot patch normal (4+1 schedule)
        if show_detail:
            print("Stage 1: Rigid-body docking...")
            print()

        run_constrained_relax(
            prepared,
            target_pose=pose_dock,
            initial_pose=pose_dock.clone(),
            coord_exclude_residues=stage1_coord_exclude,
            # Keep coordinate_constraint weight active in Stage 1 so --tether still scores
            # even when --coordinate-scale off disables Partner A positional restraints.
            force_coordinate_weight=True,
            extra_constraints_fn=_stage1_tether,
            movemap_torsion=mm_stage1_torsion,
            movemap_cartesian=mm_stage1_cartesian,
            repack_residues_fn=_stage1_repack,
            verbose_constraints_once=(show_detail and clone == 0),
            **tether_relax_shared,
        )

        # Stage 2: Partner B backbone & interface polishing
        # (4+1 schedule, anchored to Stage 1 pose)
        if show_detail:
            print()
            print("Stage 2: Backbone refinement...")
            print()

        run_constrained_relax(
            prepared,
            target_pose=pose_dock,
            initial_pose=pose_dock.clone(),
            movemap_torsion=mm_stage2_torsion,
            movemap_cartesian=mm_stage2_cartesian,
            repack_residues_fn=_stage2_repack,
            verbose_constraints_once=(show_detail and clone == 0),
            **tether_relax_shared,
        )

    return True, smallshear_mult, smallshear_residues, movemap_smallshear, _run_clone, tether_info


def _build_interface_dock_runner(
    prepared: PreparedPose,
    pose: Pose,
    *,
    group_a: list[str],
    group_b: list[str],
    jump_a_id: int,
    jump_b_id: int,
    interface_cutoff: float,
    mobile_residues: list[str] | None,
    fixed_residues: list[str] | None,
    shell_cutoff: float | None,
    smallshear: float,
    full_relax: bool,
    constraint_cfg: ConstraintConfig,
    relax_cfg: RelaxConfig,
    eff_scorefxn_name: str,
    base_scorefxn_torsion: ScoreFunction,
    base_scorefxn_cartesian: ScoreFunction,
    verbose: bool,
    detailed: bool = False,
) -> tuple[bool, float, set[int], MoveMap | None, Callable[[Pose, int], None], int]:
    """Prepare MoveMaps and clone runner for default bilateral interface optimization mode."""
    show_detail = bool(verbose and detailed)
    sidechain_only = relax_cfg.sidechain_only
    backbone_only = relax_cfg.backbone_only

    _, interface_residues = collect_group_interface_residues(
        pose, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff, require_nonempty=True
    )

    resolved_mobile = resolve_mobility_selection(
        pose,
        mobile_labels=mobile_residues,
        fixed_labels=fixed_residues,
        relax_shell=shell_cutoff,
        default_seed_residues=interface_residues,
        verbose=verbose,
    )

    expand_mobile_scope = bool(mobile_residues or shell_cutoff is not None)
    setup = build_interface_sampling_setup(
        pose,
        prepared.virtual_root,
        jump_a_id,
        jump_b_id,
        interface_residues,
        interface_cutoff=interface_cutoff,
        chromophore_res_indices=prepared.chromophore_res_indices,
        coordinating_res_indices=prepared.coordinating_res_indices,
        smallshear=smallshear,
        mobile_residues=resolved_mobile,
        expand_mobile_scope=expand_mobile_scope,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
    )
    chromophore_residues = setup["chromophore_residues"]
    base_interface_set = set(interface_residues)

    shared_relax_kwargs = {
        **constraint_cfg.as_kwargs(),
        **relax_cfg.as_kwargs(include_mode_flags=False),
        "scorefxn_name": eff_scorefxn_name,
        "base_scorefxn_torsion": base_scorefxn_torsion,
        "base_scorefxn_cartesian": base_scorefxn_cartesian,
        "chromophore_res_indices": chromophore_residues,
        "verbose_constraints_once": show_detail,
        "detailed": detailed,
        "verbose": False,
    }

    def _run_clone(pose_dock: Pose, _clone: int) -> None:
        _, post_jitter_res = collect_group_interface_residues(
            pose_dock, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
        )
        clone_interface_set = base_interface_set | set(post_jitter_res)
        clone_setup = resolve_clone_interface_setup(
            setup,
            pose_dock,
            base_interface_set=base_interface_set,
            clone_interface_set=clone_interface_set,
            virtual_root=prepared.virtual_root,
            jump_a_id=jump_a_id,
            jump_b_id=jump_b_id,
            interface_cutoff=interface_cutoff,
            chromophore_res_indices=prepared.chromophore_res_indices,
            coordinating_res_indices=prepared.coordinating_res_indices,
            resolved_mobile=resolved_mobile,
            mobile_residues=mobile_residues,
            fixed_residues=fixed_residues,
            shell_cutoff=shell_cutoff,
            expand_mobile_scope=expand_mobile_scope,
            sidechain_only=sidechain_only,
            backbone_only=backbone_only,
            verbose=verbose,
        )
        run_interface_relax(
            prepared,
            pose_dock,
            clone_setup,
            separated=False,
            full_relax=full_relax,
            **shared_relax_kwargs,
        )

    return (
        setup["jump_b_mobile"],
        setup["smallshear_mult"],
        setup["smallshear_residues"],
        setup["movemap_smallshear"],
        _run_clone,
        len(interface_residues),
    )


def define_protocol(
    prepared: PreparedPose,
    *,
    group_a: list[str],
    group_b: list[str],
    num_clones: int = DOCK_CLONES,
    interface_cutoff: float = INTERFACE_ANALYSIS_CUTOFF,
    translation_jitter: float = INTERFACE_TRANSLATION_JITTER,
    rotation_jitter: float = INTERFACE_ROTATION_JITTER,
    jitter_scale: float = INTERFACE_JITTER_SCALE,
    relax_scale: int = DEFAULT_RELAX_SCALE,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = INTERFACE_MINIMIZER_TOLERANCE,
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
    mobile_residues: list[str] | None = None,
    fixed_residues: list[str] | None = None,
    shell_cutoff: float | None = None,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    scorefxn_name: str | None = None,
    pack_only: bool = False,
    min_only: bool = False,
    torsion_only: bool = False,
    cartesian_only: bool = False,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    tether_residues: list[str] | None = None,
    tether_offset: float | None = None,
    tether_stddev: float = DOCK_TETHER_STDDEV,
    stage2_mobile_jump: bool = False,
    smallshear: float = 0.0,
    full_relax: bool = False,
    reference: str | None = None,
    top_n: int = 50,
    seed: int | None = None,
    dump_all: bool = False,
    detailed: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Multi-clone interface optimization and docking sampler using the centralized 4+1 engine:
      - Default (no --tether): bilateral interface relaxation, ranked & dumped.
      - With --tether: two-stage hotspot-tethered docking (Stage 1 rigid-body pull toward
        hotspot patch normal, Stage 2 Partner B backbone refinement), ranked & dumped.
    """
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
    if num_clones < 1:
        raise ValueError(f"num_clones must be >= 1 (got {num_clones}).")
    if not math.isfinite(float(tether_stddev)) or float(tether_stddev) <= 0.0:
        raise ValueError(f"--tether-stddev must be a finite number > 0 (got {tether_stddev}).")
    if tether_offset is not None and (
        not math.isfinite(float(tether_offset)) or float(tether_offset) <= 0.0
    ):
        raise ValueError(f"--tether-offset must be a finite number > 0 (got {tether_offset}).")
    relax_scale = validate_relax_scale(relax_scale)

    pose = prepared.pose
    group_a, group_b = resolve_interface_chains(pose, prepared.chain_ids, group_a, group_b)
    is_tether_mode = bool(tether_residues)
    if not is_tether_mode:
        if tether_offset is not None:
            raise ValueError("--tether-offset requires --tether.")
        if stage2_mobile_jump:
            raise ValueError("--stage2-mobile-jump requires --tether.")
    j_scale = float(jitter_scale)
    if not math.isfinite(j_scale) or j_scale < 0.0:
        raise ValueError(f"jitter_scale must be >= 0 and finite (got {jitter_scale}).")
    if shell_cutoff is not None and (
        not math.isfinite(float(shell_cutoff)) or float(shell_cutoff) <= 0.0
    ):
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {shell_cutoff}).")
    if is_tether_mode and full_relax:
        raise ValueError(
            "--relax full is only supported in default interface mode, not with --tether."
        )
    if is_tether_mode and cartesian_only:
        raise ValueError(
            "--mode cartesian cannot be combined with --tether "
            "(Stage 1 rigid-body jump translation requires torsion space)."
        )
    if is_tether_mode and pack_only:
        raise ValueError(
            "--mode pack cannot be combined with --tether "
            "(Stage 1 rigid-body docking requires torsion-space minimization)."
        )
    if is_tether_mode and not eff_do_torsion:
        raise ValueError(
            "Tether docking (--tether) requires torsion-space minimization "
            "(do_torsion=False is not supported with --tether)."
        )
    if is_tether_mode and sidechain_only:
        raise ValueError(
            "--dof sidechain cannot be combined with --tether "
            "(Stage 1 rigid-body docking requires Partner B jump motion)."
        )

    if not math.isfinite(float(translation_jitter)) or float(translation_jitter) < 0.0:
        raise ValueError(f"translation_jitter must be >= 0 and finite (got {translation_jitter}).")
    if not math.isfinite(float(rotation_jitter)) or float(rotation_jitter) < 0.0:
        raise ValueError(f"rotation_jitter must be >= 0 and finite (got {rotation_jitter}).")
    eff_trans_jitter = float(translation_jitter) * j_scale
    eff_rot_jitter = float(rotation_jitter) * j_scale
    show_detail = bool(verbose and detailed)
    show_stream = bool(verbose and not detailed)

    interface_name = f"{''.join(group_a)}-{''.join(group_b)}"
    _, jump_a_id, jump_b_id = build_interface_fold_tree(
        pose,
        prepared.virtual_root,
        group_a,
        group_b,
        verbose=False,
        detailed=False,
    )
    prepared.initial = pose.clone()

    eff_scorefxn_name, base_scorefxn_torsion, base_scorefxn_cartesian = resolve_base_scorefunctions(
        prepared, scorefxn_name
    )

    scorefxn_clean = ScoreFunctionFactory.create_score_function(eff_scorefxn_name)

    constraint_cfg = ConstraintConfig(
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
    )
    relax_cfg = RelaxConfig(
        relax_scale=relax_scale,
        torsion_max_iter=torsion_max_iter,
        cartesian_max_iter=cartesian_max_iter,
        tolerance=tolerance,
        pack_only=pack_only,
        min_only=min_only,
        torsion_only=torsion_only,
        cartesian_only=cartesian_only,
        do_pack=eff_do_pack,
        do_torsion=eff_do_torsion,
        do_cartesian=eff_do_cartesian,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        reference=reference,
    )

    tether_info: dict[str, str] | None = None
    n_iface: int | None = None
    if tether_residues:
        (
            jump_b_mobile,
            smallshear_mult,
            smallshear_residues,
            movemap_smallshear,
            run_dock_clone,
            tether_info,
        ) = _build_tether_dock_runner(
            prepared,
            pose,
            group_a=group_a,
            group_b=group_b,
            jump_a_id=jump_a_id,
            jump_b_id=jump_b_id,
            interface_cutoff=interface_cutoff,
            tether_residues=tether_residues,
            tether_offset=tether_offset,
            tether_stddev=tether_stddev,
            stage2_mobile_jump=stage2_mobile_jump,
            mobile_residues=mobile_residues,
            fixed_residues=fixed_residues,
            shell_cutoff=shell_cutoff,
            smallshear=smallshear,
            constraint_cfg=constraint_cfg,
            relax_cfg=relax_cfg,
            eff_scorefxn_name=eff_scorefxn_name,
            base_scorefxn_torsion=base_scorefxn_torsion,
            base_scorefxn_cartesian=base_scorefxn_cartesian,
            verbose=verbose,
            detailed=detailed,
        )
    else:
        (
            jump_b_mobile,
            smallshear_mult,
            smallshear_residues,
            movemap_smallshear,
            run_dock_clone,
            n_iface,
        ) = _build_interface_dock_runner(
            prepared,
            pose,
            group_a=group_a,
            group_b=group_b,
            jump_a_id=jump_a_id,
            jump_b_id=jump_b_id,
            interface_cutoff=interface_cutoff,
            mobile_residues=mobile_residues,
            fixed_residues=fixed_residues,
            shell_cutoff=shell_cutoff,
            smallshear=smallshear,
            full_relax=full_relax,
            constraint_cfg=constraint_cfg,
            relax_cfg=relax_cfg,
            eff_scorefxn_name=eff_scorefxn_name,
            base_scorefxn_torsion=base_scorefxn_torsion,
            base_scorefxn_cartesian=base_scorefxn_cartesian,
            verbose=verbose,
            detailed=detailed,
        )

    if verbose:
        ps = prepared.prep_summary or {}
        eff_seed = seed if seed is not None else ps.get("seed")
        relax_label = "full relax" if full_relax else "local relax"
        num_cycles = resolve_relax_schedule(relax_scale)[0]
        iface_desc = (
            f"{''.join(group_a)} vs {''.join(group_b)} "
            f"({pluralize(n_iface, 'residue')}, cutoff = {interface_cutoff:g} Å)"
            if n_iface is not None
            else f"{''.join(group_a)} vs {''.join(group_b)} (cutoff = {interface_cutoff:g} Å)"
        )
        sfxn_label = format_scorefunction_label(
            eff_scorefxn_name, score_waters=bool(prepared.score_waters)
        )
        setup_rows: list[tuple[str, str | list[str] | None]] = [
            ("Input", os.path.basename(prepared.input_pdb_path)),
            *format_prep_summary_lines(ps),
            ("Interface", iface_desc),
            ("Scorefunction", sfxn_label),
            ("Mode", "tethered 2-stage" if is_tether_mode else "bilateral"),
        ]
        if tether_info is not None:
            setup_rows.append(("Patch", tether_info["patch"]))
            setup_rows.append(("Tether", tether_info["tether"]))
        trailing_items: list[str | None] = [
            format_jitter_line(translation_jitter, rotation_jitter, jitter_scale),
            "dump = all clones" if dump_all else None,
        ]
        schedule_lines = format_relax_schedule_lines(
            leading_lines=(pluralize(num_clones, "clone"), relax_label),
            num_cycles=num_cycles,
            relax_scale=relax_scale,
            pack_only=pack_only,
            min_only=min_only,
            torsion_only=torsion_only,
            cartesian_only=cartesian_only,
            sidechain_only=sidechain_only,
            backbone_only=backbone_only,
            reference=reference,
            smallshear=smallshear,
            torsion_max_iter=torsion_max_iter,
            cartesian_max_iter=cartesian_max_iter,
            tolerance=tolerance,
            seed=eff_seed,
            threads=ps.get("threads", 1),
            use_pymol=bool(ps.get("use_pymol", False)),
            extra_flags=ps.get("extra_flags", ""),
            trailing_lines=trailing_items,
        )
        mobility_val = format_mobility_summary(
            mobile_residues,
            fixed_residues,
            shell_cutoff,
            default_scope=(
                "Partner B + hotspot shell"
                if is_tether_mode
                else (
                    "all residues" if full_relax else f"interface (cutoff = {interface_cutoff:g} Å)"
                )
            ),
        )
        restraints_val = format_restraint_overrides(
            {
                "scale_pocket": scale_pocket,
                "scale_ligand": scale_ligand,
                "add_coordinate": add_coordinate,
                "coordinate_scale": coordinate_scale,
                "coord_tolerance": coord_tolerance,
                "add_interface": add_interface,
                "interface_scale": interface_scale,
                "interface_tolerance": interface_tolerance,
                "add_metal": add_metal,
                "add_basepair": add_basepair,
            }
        )
        setup_rows.append(("Schedule", schedule_lines))
        setup_rows.append(("Mobility", mobility_val))
        setup_rows.append(("Restraints", restraints_val))
        print_kv_block(setup_rows)

    if show_detail:
        print_interface_fold_tree(pose, prepared.virtual_root)
        score_and_report_dry(
            pose,
            prepared.initial,
            terms=None,
            leading_blank=True,
            scorefxn_name=eff_scorefxn_name,
            include_waters=prepared.score_waters,
            verbose=True,
        )

    combined_chains = list(group_a) + list(group_b)
    initial_subpose = extract_subpose_by_chains(
        prepared.initial, combined_chains, exclude_waters=True
    )

    if seed is not None:
        rosetta.numeric.random.rg().set_seed(int(seed))

    get_secondary_structure(pose)
    dock_entries: list[dict] = []

    stream_table: StreamTable | None = None
    if show_stream:
        print_section("POSE DOCKING")
        st_headers = (
            "Clone",
            "Energy (REU)",
            "Shape",
            "ΔSASA (Å²)",
            "Residues",
            "H-bonds",
            "fa_rep",
            "RMSD (Å)",
        )
        stream_table = StreamTable(
            st_headers,
            [len(h) for h in st_headers],
            (">", ">", ">", ">", ">", ">", ">", ">"),
        )
        stream_table.print_header(leading_blank=False)

    for clone in range(num_clones):
        if show_detail:
            print_section(f"POSE DOCKING : CLONE {clone + 1}/{num_clones}")

        pose_dock = pose.clone()
        pose_dock.remove_constraints()
        pose_dock.update_residue_neighbors()

        if jump_b_mobile:
            perturb_jump(
                pose_dock,
                jump_b_id,
                translation_amplitude=eff_trans_jitter,
                rotation_amplitude=eff_rot_jitter,
                n_iter=1,
            )

        apply_smallshear_moves(
            pose_dock,
            movemap_smallshear,
            smallshear_residues,
            smallshear_mult,
            leading_blank=False,
            trailing_blank=True,
            verbose=show_detail,
        )

        run_dock_clone(pose_dock, clone)

        if prepared.pmm is not None:
            prepared.pmm.apply(pose_dock)

        metrics = compute_dock_metrics(
            pose_dock,
            initial_subpose,
            group_a,
            group_b,
            scorefxn_clean,
            include_waters=prepared.score_waters,
        )
        dock_entries.append({"clone": clone + 1, "pose": pose_dock, **metrics})

        if stream_table is not None:
            stream_table.print_row(
                [
                    str(clone + 1),
                    f"{metrics['interface_energy']:.2f}",
                    f"{metrics['sc']:.3f}",
                    f"{metrics['dSASA']:.1f}",
                    str(metrics["nres_int"]),
                    f"{metrics['hbond_bb']:.2f}",
                    f"{metrics['fa_rep']:.2f}",
                    f"{metrics['rmsd']:.2f}",
                ]
            )
        elif show_detail:
            print_kv_block(
                [
                    ("Interface energy", f"{metrics['interface_energy']:.2f} REU"),
                    ("Shape complementarity", f"{metrics['sc']:.3f}"),
                    ("Interface ΔSASA", f"{metrics['dSASA']:.1f} Å²"),
                    ("Interface residues", f"{metrics['nres_int']}"),
                    ("Backbone H-bonds", f"{metrics['hbond_bb']:.2f}"),
                    ("fa_rep", f"{metrics['fa_rep']:.2f}"),
                    ("RMSD", f"{metrics['rmsd']:.2f} Å"),
                ],
                leading_blank=True,
            )

    if is_tether_mode:
        ranked = rank_dock_poses(
            dock_entries,
            weight_dsasa=DOCK_RANK_WEIGHT_DSASA,
            weight_ie=DOCK_RANK_WEIGHT_IE,
            weight_sc=DOCK_RANK_WEIGHT_SC,
        )
    else:
        ranked = rank_dock_poses(
            dock_entries,
            weight_dsasa=INTERFACE_RANK_WEIGHT_DSASA,
            weight_ie=INTERFACE_RANK_WEIGHT_IE,
            weight_sc=INTERFACE_RANK_WEIGHT_SC,
        )
    best = ranked[0]
    prepared.pose = best["pose"]

    if verbose:
        winner_score, _, _, rmsd_map = score_and_report_dry(
            prepared.pose,
            prepared.initial,
            terms=None,
            leading_blank=True,
            scorefxn_name=eff_scorefxn_name,
            include_waters=prepared.score_waters,
            verbose=detailed,
            header="SCORE DECOMPOSITION",
            return_breakdown=True,
        )
        winner_rows: list[tuple[str, str]] = [
            ("Best", f"Clone {best['clone']}"),
            ("Score", f"{winner_score:.3f} REU ({eff_scorefxn_name})"),
            *format_rmsd_summary_lines(rmsd_map),
        ]
        print_dock_summary_report(
            interface_name,
            ranked,
            top_n=top_n,
            winner_rows=winner_rows,
        )

    return {
        "best_pose": prepared.pose,
        "best_metrics": best,
        "ranked_poses": ranked,
    }


def run_protocol(
    input_pdb: str,
    output_pdb: str | None = None,
    *,
    output_format: str = "auto",
    dump_all: bool = False,
    output_csv: str | None = None,
    output_json: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
    _exporter: BatchExporter | None = None,
) -> str | None:
    """Execute docking protocol and dump the highest-ranked clone."""
    t_start = time.perf_counter()
    prep_kw = normalize_prepare_kwargs(prepare_kwargs)
    proto_kw = dict(protocol_kwargs or {})
    proto_kw.setdefault("seed", prep_kw.get("seed"))
    proto_kw.setdefault("verbose", prep_kw.get("verbose", True))
    proto_kw.setdefault("detailed", prep_kw.get("detailed", False))
    verbose = bool(proto_kw["verbose"])
    is_batch = _exporter is not None and _exporter.is_batch

    prepared = prepare_pose(input_pdb, **prep_kw)
    if verbose and not is_batch:
        print_protocol_banner("DOCK", leading_blank=True)
    proto_group_a = proto_kw.pop("group_a", None)
    proto_group_b = proto_kw.pop("group_b", None)
    if group_a is None:
        group_a = proto_group_a
    if group_b is None:
        group_b = proto_group_b
    if "dump_all" in proto_kw:
        dump_all = dump_all or bool(proto_kw.pop("dump_all"))

    group_a, group_b = resolve_interface_chains(prepared.pose, prepared.chain_ids, group_a, group_b)

    output_pdb_path = resolve_output_file(
        prepared.input_pdb_path,
        output_pdb,
        None,
        "_docked",
        output_format=output_format,
    )

    dock_result = define_protocol(
        prepared, group_a=group_a, group_b=group_b, dump_all=dump_all, **proto_kw
    )

    dumped_clones_msg: str | None = None
    dumped_path = dump_prepared_pose(
        prepared,
        output_pdb_path,
        verbose=False,
        start_time=None,
    )
    if dump_all:
        dump_dir = os.path.dirname(os.path.abspath(output_pdb_path))
        os.makedirs(dump_dir, exist_ok=True)
        ranked = dock_result["ranked_poses"]
        base_stem = input_stem(prepared.input_pdb_path)
        if output_pdb is not None and output_format == "auto":
            out_ext = ".cif" if is_cif_path(output_pdb_path) else ".pdb"
        else:
            out_ext = infer_output_ext(prepared.input_pdb_path, output_format)
        r_w = max(2, len(str(len(ranked))))
        c_w = max(2, len(str(max((p["clone"] for p in ranked), default=1))))
        for rank, entry in enumerate(ranked, start=1):
            clone_pdb = os.path.join(
                dump_dir,
                f"{base_stem}_rank{rank:0{r_w}d}_clone{entry['clone']:0{c_w}d}_docked{out_ext}",
            )
            dump_prepared_pose(prepared, clone_pdb, pose=entry["pose"], verbose=False)
        dumped_clones_msg = f"{pluralize(len(ranked), 'ranked clone pose')} -> {dump_dir}"

    export_summary: str | None = None
    if (
        output_csv is not None
        or output_json is not None
        or (_exporter is not None and _exporter.enabled)
    ):
        csv_rows, json_obj = build_dock_export(
            dock_result,
            input_pdb=prepared.input_pdb_path,
            output_pdb=dumped_path,
            include_input=is_batch,
        )
        export_summary = emit_export(
            csv_rows,
            json_obj,
            output_csv=output_csv,
            output_json=output_json,
            exporter=_exporter,
            verbose=verbose,
        )

    if verbose:
        rows: list[tuple[str, str | None]] = [
            ("Output", dumped_path),
            ("Dumped", dumped_clones_msg),
            ("Export", export_summary),
            ("Elapsed", format_elapsed(time.perf_counter() - t_start)),
        ]
        print_section("OUTPUT")
        print_kv_block(rows)

    return dumped_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run 2Fast2Relax multi-clone bilateral interface optimization (default) "
            "or two-stage hotspot-tethered docking (--tether), and dump the top-ranked pose."
        )
    )
    add_input_pdb_flag(parser)
    add_output_flag(
        parser,
        help_text=(
            "Output structure path (.pdb or .cif) for top-ranked clone "
            "(default: <input>_docked.<ext>)"
        ),
    )
    add_output_format_flag(parser)
    add_io_directory_flags(parser)
    add_export_flags(parser)
    add_dump_all_flag(
        parser,
        help_text=(
            "Dump all ranked clone poses (<input>_rankXX_cloneYY_docked.<ext>) "
            "in the output/input structure directory"
        ),
    )

    iface = parser.add_argument_group("Interface definition")
    add_interface_definition_flags(iface, cutoff_default=INTERFACE_ANALYSIS_CUTOFF)

    prep = add_pyrosetta_prep_flags(parser)
    add_constraint_scale_flags(prep)
    add_constraint_control_flags(prep)
    add_verbosity_flags(prep, quiet_help="Suppress per-clone and summary logging")

    proto = parser.add_argument_group("Docking / optimization protocol")
    proto.add_argument(
        "--clones",
        type=int,
        default=DOCK_CLONES,
        help=f"Number of perturbed sampling clones (default: {DOCK_CLONES})",
    )
    add_interface_jitter_flags(
        proto,
        trans_default=INTERFACE_TRANSLATION_JITTER,
        rot_default=INTERFACE_ROTATION_JITTER,
    )
    add_relax_scale_flag(proto)
    add_minimizer_flags(
        proto,
        torsion_default=CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
        cart_default=CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
        tolerance_default=INTERFACE_MINIMIZER_TOLERANCE,
    )
    add_tether_flags(proto, stddev_default=DOCK_TETHER_STDDEV)
    proto.add_argument(
        "--stage2-mobile-jump",
        action="store_true",
        help="Keep Partner B rigid-body jump mobile during Stage 2 (--tether mode only)",
    )
    proto.add_argument(
        "--top",
        type=int,
        default=50,
        help="Maximum ranked clones shown in summary table; 0 = show all (default: 50)",
    )
    add_reference_flag(proto)
    add_mobility_flags(proto)
    add_scorefunction_flag(proto)
    add_execution_mode_flags(proto)
    add_smallshear_flag(
        proto,
        help_text=(
            "Apply DSSP-scaled Shear/Small backbone moves on interface / Partner B "
            "before relaxation (default: 0 = off)"
        ),
        include_constant=False,
    )
    add_relax_scope_flag(
        proto,
        choices=("local", "full"),
        default="local",
        help_text=(
            "Relaxation scope: 'local' (interface-focused 4+1 relaxation) or 'full' "
            "(full-pose 4+1 relaxation scaled by --relax-scale with interface repacking "
            f"({CONSTRAINED_TORSION_MINIMIZER_ITERATIONS}/"
            f"{CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS} min iters, "
            "initial->current coord ramp) in default mode; not supported with --tether) "
            "(default: local)"
        ),
    )

    args = parser.parse_args()
    input_files = resolve_input_files(
        args.input_pdb,
        args.input_directory,
        exclude_suffixes=exclude_structure_suffixes("_docked"),
    )
    if len(input_files) > 1 and args.output is not None:
        raise ValueError(
            "Cannot specify --output with multiple input files; use --output-directory instead."
        )
    validate_relax_cli_args(args)
    if args.shell_cutoff is not None and (
        not math.isfinite(float(args.shell_cutoff)) or float(args.shell_cutoff) <= 0.0
    ):
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {args.shell_cutoff}).")

    prepare_kwargs = extract_prepare_kwargs(args)
    constraint_cfg = ConstraintConfig.from_args(args)
    relax_cfg = RelaxConfig.from_args(args)
    group_a = parse_chain_group(args.group_a)
    group_b = parse_chain_group(args.group_b)
    tether_residues = parse_residue_labels(args.tether)
    mobile_residues = parse_residue_labels(args.mobile_residues)
    fixed_residues = parse_residue_labels(args.fixed_residues)

    if tether_residues:
        if args.relax == "full":
            raise ValueError(
                "--relax full is only supported in default interface mode, not with --tether."
            )
        if relax_cfg.cartesian_only:
            raise ValueError(
                "--mode cartesian cannot be combined with --tether "
                "(Stage 1 rigid-body jump translation requires torsion space)."
            )
        if relax_cfg.pack_only:
            raise ValueError(
                "--mode pack cannot be combined with --tether "
                "(Stage 1 rigid-body docking requires torsion-space minimization)."
            )
        if relax_cfg.sidechain_only:
            raise ValueError(
                "--dof sidechain cannot be combined with --tether "
                "(Stage 1 rigid-body docking requires Partner B jump motion)."
            )
    else:
        if args.tether_offset is not None:
            raise ValueError("--tether-offset requires --tether.")
        if args.stage2_mobile_jump:
            raise ValueError("--stage2-mobile-jump requires --tether.")

    protocol_kwargs = {
        **constraint_cfg.as_kwargs(),
        **relax_cfg.as_kwargs(),
        "num_clones": args.clones,
        "interface_cutoff": args.interface_cutoff,
        "translation_jitter": args.translation_jitter,
        "rotation_jitter": args.rotation_jitter,
        "jitter_scale": args.jitter_scale,
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
        "shell_cutoff": args.shell_cutoff,
        "scorefxn_name": args.scorefunction,
        "tether_residues": tether_residues,
        "tether_offset": args.tether_offset,
        "tether_stddev": args.tether_stddev,
        "stage2_mobile_jump": args.stage2_mobile_jump,
        "smallshear": args.smallshear,
        "full_relax": args.relax == "full",
        "top_n": args.top,
        "seed": args.seed,
        "detailed": bool(args.verbose),
        "verbose": not args.quiet,
    }

    output_paths = [
        resolve_output_file(
            in_path, args.output, args.output_directory, "_docked", output_format=args.output_format
        )
        for in_path in input_files
    ]
    if len(output_paths) > 1:
        check_unique_output_paths(output_paths)
    out_map = dict(zip(input_files, output_paths, strict=True))

    def _run_one(in_path: str, prep_kw: dict, exporter: BatchExporter) -> None:
        run_protocol(
            input_pdb=in_path,
            output_pdb=out_map[in_path],
            output_format=args.output_format,
            dump_all=args.dump_all,
            group_a=group_a,
            group_b=group_b,
            prepare_kwargs=prep_kw,
            protocol_kwargs=protocol_kwargs,
            _exporter=exporter,
        )

    run_batch_cli(input_files, prepare_kwargs, args, _run_one, protocol_name="DOCK")


if __name__ == "__main__":
    main()
