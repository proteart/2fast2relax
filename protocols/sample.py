from __future__ import annotations

import argparse
import math
import os
import time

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
    add_output_format_flag,
    add_pull_mode_flag,
    add_pyrosetta_prep_flags,
    add_reference_flag,
    add_relax_scale_flag,
    add_relax_scope_flag,
    add_scorefunction_flag,
    add_smallshear_flag,
    add_verbosity_flags,
    check_unique_output_paths,
    exclude_structure_suffixes,
    extract_prepare_kwargs,
    infer_output_ext,
    input_stem,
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
    DEFAULT_PULL_MODE,
    DEFAULT_RELAX_SCALE,
    INTERFACE_ANALYSIS_CLONES,
    INTERFACE_ANALYSIS_CUTOFF,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    INTERFACE_JITTER_SCALE,
    INTERFACE_MINIMIZER_TOLERANCE,
    INTERFACE_ROTATION_JITTER,
    INTERFACE_SEPARATION_DISTANCE,
    INTERFACE_TRANSLATION_JITTER,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
)
from engine import (
    BatchExporter,
    ConstraintConfig,
    RelaxConfig,
    apply_smallshear_moves,
    build_interface_sampling_setup,
    build_sample_interface_export,
    build_separated_interface_dict,
    collect_group_interface_residues,
    compute_interface_metrics,
    dump_prepared_pose,
    emit_export,
    format_elapsed,
    format_prep_summary_lines,
    get_secondary_structure,
    perturb_jump,
    print_interface_iteration_report,
    print_interface_summary_report,
    resolve_base_scorefunctions,
    resolve_clone_interface_setup,
    resolve_dump_all_dir,
    resolve_interface_chains,
    resolve_mobility_selection,
    resolve_relax_schedule,
    run_batch_cli,
    run_interface_relax,
    score_and_report_dry,
    separate_jump,
)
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

__all__ = [
    "define_protocol",
    "run_protocol",
]


def define_protocol(
    prepared: PreparedPose,
    *,
    group_a: list[str],
    group_b: list[str],
    interface_name: str | None = None,
    interface_cutoff: float = INTERFACE_ANALYSIS_CUTOFF,
    num_clones: int = INTERFACE_ANALYSIS_CLONES,
    translation_jitter: float = INTERFACE_TRANSLATION_JITTER,
    rotation_jitter: float = INTERFACE_ROTATION_JITTER,
    jitter_scale: float = INTERFACE_JITTER_SCALE,
    separation_distance: float = INTERFACE_SEPARATION_DISTANCE,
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
    pull_mode: str = DEFAULT_PULL_MODE,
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
    smallshear: float = 0.0,
    full_relax: bool = False,
    reference: str | None = None,
    seed: int | None = None,
    dump_all_dir: str | None = None,
    output_format: str = "auto",
    show_per_residue: bool = False,
    detailed: bool = False,
    verbose: bool = True,
) -> list[dict[str, dict]]:
    """Multi-clone rigid-body perturbation, interface relaxation, and bound/unbound ΔG analysis."""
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
    relax_scale = validate_relax_scale(relax_scale)

    pose = prepared.pose
    group_a, group_b = resolve_interface_chains(pose, prepared.chain_ids, group_a, group_b)

    if not math.isfinite(float(separation_distance)) or float(separation_distance) <= 0.0:
        raise ValueError(
            f"separation_distance (--separation) must be > 0 and finite "
            f"(got {separation_distance})."
        )

    j_scale = float(jitter_scale)
    if not math.isfinite(j_scale) or j_scale < 0.0:
        raise ValueError(f"jitter_scale must be >= 0 and finite (got {jitter_scale}).")
    if not math.isfinite(float(translation_jitter)) or float(translation_jitter) < 0.0:
        raise ValueError(f"translation_jitter must be >= 0 and finite (got {translation_jitter}).")
    if not math.isfinite(float(rotation_jitter)) or float(rotation_jitter) < 0.0:
        raise ValueError(f"rotation_jitter must be >= 0 and finite (got {rotation_jitter}).")
    if shell_cutoff is not None and (
        not math.isfinite(float(shell_cutoff)) or float(shell_cutoff) <= 0.0
    ):
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {shell_cutoff}).")
    eff_trans_jitter = float(translation_jitter) * j_scale
    eff_rot_jitter = float(rotation_jitter) * j_scale

    if interface_name is None:
        interface_name = f"{''.join(group_a)}-{''.join(group_b)} interface"

    interface_config = {
        interface_name: {"group_a": list(group_a), "group_b": list(group_b)},
    }

    show_detail = bool(verbose and detailed)
    show_stream = bool(verbose and not detailed)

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

    pairwise_interfaces, interface_residues = collect_group_interface_residues(
        pose, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff, require_nonempty=True
    )
    interface_residues_dict = dict(pairwise_interfaces)
    interface_residues_dict[interface_name] = {
        "residues": interface_residues,
        "chains": (group_a[0], group_b[0]),
    }
    separated_interface_dict = build_separated_interface_dict(
        pose, prepared.chain_ids, group_a, group_b
    )

    if verbose:
        ps = prepared.prep_summary or {}
        eff_seed = seed if seed is not None else ps.get("seed")
        relax_label = "full relax" if full_relax else "local relax"
        num_cycles = resolve_relax_schedule(relax_scale)[0]
        trailing_items: list[str | None] = [
            format_jitter_line(translation_jitter, rotation_jitter, jitter_scale),
            f"separation = {separation_distance:g} Å ({pull_mode.upper()})",
            "per-residue = on" if show_per_residue else None,
            "dump = all clones" if dump_all_dir is not None else None,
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
                "all residues" if full_relax else f"interface (cutoff = {interface_cutoff:g} Å)"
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
        sfxn_label = format_scorefunction_label(
            eff_scorefxn_name, score_waters=bool(prepared.score_waters)
        )
        print_kv_block(
            [
                ("Input", os.path.basename(prepared.input_pdb_path)),
                *format_prep_summary_lines(ps),
                (
                    "Interface",
                    f"{''.join(group_a)} vs {''.join(group_b)} "
                    f"({pluralize(len(interface_residues), 'residue')}, "
                    f"cutoff = {interface_cutoff:g} Å)",
                ),
                ("Scorefunction", sfxn_label),
                ("Schedule", schedule_lines),
                ("Mobility", mobility_val),
                ("Restraints", restraints_val),
            ]
        )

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
    jump_b_mobile = setup["jump_b_mobile"]
    smallshear_mult = setup["smallshear_mult"]
    smallshear_residues = setup["smallshear_residues"]
    movemap_smallshear = setup["movemap_smallshear"]

    scorefxn_clean = ScoreFunctionFactory.create_score_function(eff_scorefxn_name)

    shared_relax_kwargs = {
        "relax_scale": relax_scale,
        "torsion_max_iter": torsion_max_iter,
        "cartesian_max_iter": cartesian_max_iter,
        "tolerance": tolerance,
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
        "sidechain_only": sidechain_only,
        "backbone_only": backbone_only,
        "scorefxn_name": eff_scorefxn_name,
        "base_scorefxn_torsion": base_scorefxn_torsion,
        "base_scorefxn_cartesian": base_scorefxn_cartesian,
        "chromophore_res_indices": chromophore_residues,
        "do_pack": eff_do_pack,
        "do_torsion": eff_do_torsion,
        "do_cartesian": eff_do_cartesian,
        "reference": reference,
        "verbose_constraints_once": show_detail,
        "detailed": detailed,
        "verbose": False,
    }

    if seed is not None:
        rosetta.numeric.random.rg().set_seed(int(seed))
    get_secondary_structure(pose)
    base_interface_set = set(interface_residues)
    clone_metrics: list[dict[str, dict]] = []
    c_w = max(2, len(str(num_clones)))
    base_stem = input_stem(prepared.input_pdb_path)
    out_ext = infer_output_ext(prepared.input_pdb_path, output_format)
    if dump_all_dir is not None:
        os.makedirs(dump_all_dir, exist_ok=True)

    stream_table: StreamTable | None = None
    if show_stream:
        print_section("INTERFACE SAMPLING")
        st_headers = (
            "Clone",
            "Complex (REU)",
            "Partner A (REU)",
            "Partner B (REU)",
            "Separated (REU)",
            "ΔG (REU)",
        )
        stream_table = StreamTable(
            st_headers,
            [len(h) for h in st_headers],
            (">", ">", ">", ">", ">", ">"),
        )
        stream_table.print_header(leading_blank=False)

    for clone in range(num_clones):
        if show_detail:
            print_section(f"INTERFACE SAMPLING : ITERATION {clone + 1}/{num_clones}")
            print("Processing complexed partners...")
            print()

        pose_complexed = pose.clone()
        pose_complexed.remove_constraints()
        pose_complexed.update_residue_neighbors()

        # 1. Apply rigid-body perturbation around Partner B Center of Mass
        if jump_b_mobile:
            perturb_jump(
                pose_complexed,
                jump_b_id,
                translation_amplitude=eff_trans_jitter,
                rotation_amplitude=eff_rot_jitter,
                n_iter=1,
            )

        # 2. Apply optional backbone Small/Shear moves
        apply_smallshear_moves(
            pose_complexed,
            movemap_smallshear,
            smallshear_residues,
            smallshear_mult,
            leading_blank=False,
            trailing_blank=True,
            verbose=show_detail,
        )

        # 3. Union post-jitter interface contacts into relaxation/packing shell
        clone_interface_set = set(base_interface_set)
        _, post_jitter_res = collect_group_interface_residues(
            pose_complexed, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
        )
        clone_interface_set.update(post_jitter_res)
        clone_interface_residues = sorted(clone_interface_set)

        clone_setup = resolve_clone_interface_setup(
            setup,
            pose_complexed,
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
            pose_complexed,
            clone_setup,
            separated=False,
            full_relax=full_relax,
            **shared_relax_kwargs,
        )

        if prepared.pmm is not None:
            prepared.pmm.apply(pose_complexed)

        if dump_all_dir is not None:
            clone_pdb = os.path.join(
                dump_all_dir, f"{base_stem}_clone{clone + 1:0{c_w}d}_sampled{out_ext}"
            )
            dump_prepared_pose(prepared, clone_pdb, pose=pose_complexed, verbose=False)

        if show_detail:
            print()
            print("Processing separated partners...")
            print()

        pose_separated = pose_complexed.clone()
        separate_jump(
            pose_separated,
            jump_b_id,
            group_a,
            group_b,
            separation_distance,
            interface_residues=clone_interface_residues,
            pull_mode=pull_mode,
        )

        get_secondary_structure(pose_separated)
        pose_separated.remove_constraints()
        pose_separated.update_residue_neighbors()

        run_interface_relax(
            prepared,
            pose_separated,
            clone_setup,
            separated=True,
            full_relax=full_relax,
            interface_residues_dict=separated_interface_dict,
            **shared_relax_kwargs,
        )

        # Canonical interface_residues_dict preserved for per-residue ΔG reporting
        interface_metrics = compute_interface_metrics(
            pose_complexed,
            pose_separated,
            interface_config,
            interface_residues_dict,
            scorefxn_clean,
            include_waters=prepared.score_waters,
            verbose=verbose,
        )
        clone_metrics.append(interface_metrics)

        if stream_table is not None:
            m = interface_metrics[interface_name]
            stream_table.print_row(
                [
                    str(clone + 1),
                    f"{m['complexed_score']:.2f}",
                    f"{m['group_a_score_sep']:.2f}",
                    f"{m['group_b_score_sep']:.2f}",
                    f"{m['separated_score']:.2f}",
                    f"{m['interface_ΔG']:.2f}",
                ]
            )
        elif show_detail:
            print_interface_iteration_report(
                pose_complexed,
                interface_config,
                interface_metrics,
                show_per_residue=show_per_residue,
            )

    if verbose:
        print_interface_summary_report(
            pose,
            interface_config,
            clone_metrics,
            show_per_residue=show_per_residue,
        )
    return clone_metrics


def run_protocol(
    input_pdb: str,
    *,
    out_dir: str | None = None,
    output_format: str = "auto",
    dump_all: bool = False,
    output_csv: str | None = None,
    output_json: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
    _exporter: BatchExporter | None = None,
) -> list[dict[str, dict]]:
    """Execute defined protocol."""
    t_start = time.perf_counter()
    prep_kw = normalize_prepare_kwargs(prepare_kwargs)
    proto_kw = dict(protocol_kwargs or {})
    proto_kw.setdefault("seed", prep_kw.get("seed"))
    proto_kw.setdefault("verbose", prep_kw.get("verbose", True))
    proto_kw.setdefault("detailed", prep_kw.get("detailed", False))
    proto_kw.setdefault("output_format", output_format)
    verbose = bool(proto_kw["verbose"])
    is_batch = _exporter is not None and _exporter.is_batch

    prepared = prepare_pose(input_pdb, **prep_kw)
    if verbose and not is_batch:
        print_protocol_banner("SAMPLE", leading_blank=True)
    proto_group_a = proto_kw.pop("group_a", None)
    proto_group_b = proto_kw.pop("group_b", None)
    if group_a is None:
        group_a = proto_group_a
    if group_b is None:
        group_b = proto_group_b
    if "dump_all" in proto_kw:
        dump_all = dump_all or bool(proto_kw.pop("dump_all"))

    group_a, group_b = resolve_interface_chains(prepared.pose, prepared.chain_ids, group_a, group_b)

    dump_all_dir = proto_kw.get("dump_all_dir")
    if dump_all:
        dump_all_dir = proto_kw.setdefault(
            "dump_all_dir",
            resolve_dump_all_dir(prepared.input_pdb_path, out_dir),
        )
    metrics = define_protocol(
        prepared,
        group_a=group_a,
        group_b=group_b,
        **proto_kw,
    )

    export_summary: str | None = None
    if (
        output_csv is not None
        or output_json is not None
        or (_exporter is not None and _exporter.enabled)
    ):
        csv_rows, json_obj = build_sample_interface_export(
            prepared.pose,
            metrics,
            input_pdb=prepared.input_pdb_path,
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
        rows: list[tuple[str, str | None]] = []
        if dump_all_dir is not None:
            rows.append(
                ("Dumped", f"{pluralize(len(metrics), 'complexed clone pose')} -> {dump_all_dir}")
            )
        rows.append(("Export", export_summary))
        rows.append(("Elapsed", format_elapsed(time.perf_counter() - t_start)))
        print_section("OUTPUT")
        print_kv_block(rows)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 2Fast2Relax multi-clone interface perturbation & ΔG analysis in PyRosetta."
    )
    add_input_pdb_flag(parser)
    add_io_directory_flags(parser, include_output_dir=True)
    add_output_format_flag(parser)
    add_export_flags(parser)
    add_dump_all_flag(
        parser,
        help_text=(
            "Dump all complexed clone poses (<input>_cloneXX_sampled.<ext>) "
            "to --output-directory or the input structure directory "
            "(excludes separated reference poses)"
        ),
    )

    # Interface definition
    iface = parser.add_argument_group("Interface definition")
    add_interface_definition_flags(iface, cutoff_default=INTERFACE_ANALYSIS_CUTOFF)
    iface.add_argument(
        "--interface-name",
        default=None,
        help="Custom display label for terminal reports (default: '<A>-<B> interface')",
    )
    iface.add_argument(
        "--per-residue",
        action="store_true",
        help="Print per-residue ΔG rankings, interface size, and residue composition",
    )

    prep = add_pyrosetta_prep_flags(parser)
    add_constraint_scale_flags(prep)
    add_constraint_control_flags(prep)
    add_verbosity_flags(prep, quiet_help="Suppress per-iteration and summary logging")

    # Interface sampling protocol
    proto = parser.add_argument_group("Interface sampling protocol")
    proto.add_argument(
        "--clones",
        type=int,
        default=INTERFACE_ANALYSIS_CLONES,
        help=f"Number of perturbation/relaxation replicates (default: {INTERFACE_ANALYSIS_CLONES})",
    )
    add_interface_jitter_flags(
        proto,
        trans_default=INTERFACE_TRANSLATION_JITTER,
        rot_default=INTERFACE_ROTATION_JITTER,
    )
    proto.add_argument(
        "--separation",
        type=float,
        default=INTERFACE_SEPARATION_DISTANCE,
        help=(
            "Partner separation distance in Å for unbound scoring "
            f"(default: {INTERFACE_SEPARATION_DISTANCE})"
        ),
    )
    add_pull_mode_flag(proto)
    add_relax_scale_flag(proto)
    add_minimizer_flags(
        proto,
        torsion_default=CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
        cart_default=CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
        tolerance_default=INTERFACE_MINIMIZER_TOLERANCE,
    )
    add_reference_flag(proto)
    add_mobility_flags(proto)
    add_scorefunction_flag(proto)
    add_execution_mode_flags(proto)
    add_smallshear_flag(
        proto,
        help_text=(
            "Apply DSSP-scaled Shear/Small backbone moves "
            "(bare flag or 1 = 1x; float multiplier e.g. 0.5 or 2; default: 0 = off)"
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
            "initial->current coord ramp) across both partners in bound and separated states) "
            "(default: local)"
        ),
    )

    args = parser.parse_args()
    input_files = resolve_input_files(
        args.input_pdb,
        args.input_directory,
        exclude_suffixes=exclude_structure_suffixes("_sampled"),
    )
    if len(input_files) > 1 and args.dump_all:
        check_unique_output_paths(
            [
                resolve_output_file(
                    p, None, args.output_directory, "_sampled", output_format=args.output_format
                )
                for p in input_files
            ]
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
    mobile_residues = parse_residue_labels(args.mobile_residues)
    fixed_residues = parse_residue_labels(args.fixed_residues)

    protocol_kwargs = {
        **constraint_cfg.as_kwargs(),
        **relax_cfg.as_kwargs(),
        "interface_name": args.interface_name,
        "interface_cutoff": args.interface_cutoff,
        "num_clones": args.clones,
        "translation_jitter": args.translation_jitter,
        "rotation_jitter": args.rotation_jitter,
        "jitter_scale": args.jitter_scale,
        "separation_distance": args.separation,
        "pull_mode": args.pull_mode,
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
        "shell_cutoff": args.shell_cutoff,
        "scorefxn_name": args.scorefunction,
        "smallshear": args.smallshear,
        "full_relax": args.relax == "full",
        "seed": args.seed,
        "show_per_residue": args.per_residue,
        "detailed": bool(args.verbose),
        "verbose": not args.quiet,
    }

    run_batch_cli(
        input_files,
        prepare_kwargs,
        args,
        lambda in_path, prep_kw, exporter: run_protocol(
            input_pdb=in_path,
            out_dir=args.output_directory,
            output_format=args.output_format,
            dump_all=args.dump_all,
            group_a=group_a,
            group_b=group_b,
            prepare_kwargs=prep_kw,
            protocol_kwargs=protocol_kwargs,
            _exporter=exporter,
        ),
        protocol_name="SAMPLE",
    )


if __name__ == "__main__":
    main()
