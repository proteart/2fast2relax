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
    run_batch_cli,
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
    build_dissociate_export,
    build_interface_sampling_setup,
    build_separated_interface_dict,
    collect_group_interface_residues,
    compute_dissociation_metrics,
    compute_interface_metrics,
    dump_prepared_pose,
    emit_export,
    format_elapsed,
    format_prep_summary_lines,
    get_residues_by_chain,
    get_secondary_structure,
    partition_interface_waters,
    perturb_jump,
    print_dissociation_summary_report,
    resolve_base_scorefunctions,
    resolve_clone_interface_setup,
    resolve_dump_all_dir,
    resolve_interface_chains,
    resolve_mobility_selection,
    resolve_relax_schedule,
    run_interface_relax,
    score_and_report_dry,
    score_subpose_chains,
    score_subpose_residues,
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

DEFAULT_DISTANCES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
DEFAULT_DISTANCE_SCALE = 1.0
DEFAULT_CLONES = 5

__all__ = [
    "define_protocol",
    "run_protocol",
]


def define_protocol(
    prepared: PreparedPose,
    *,
    group_a: list[str],
    group_b: list[str],
    distances: list[float] | None = None,
    distance_scale: float = DEFAULT_DISTANCE_SCALE,
    ref_distance: float = INTERFACE_SEPARATION_DISTANCE,
    num_clones: int = DEFAULT_CLONES,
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
    detailed: bool = False,
    verbose: bool = True,
) -> dict:
    """Generate jittered bound clones and sample ΔG across separation distances per clone."""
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

    scale = float(distance_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"distance_scale must be > 0 and finite (got {distance_scale}).")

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

    if not math.isfinite(float(ref_distance)) or float(ref_distance) <= 0.0:
        raise ValueError(
            f"ref_distance (--separation) must be > 0 and finite (got {ref_distance})."
        )

    src_dists = [float(d) for d in (distances if distances is not None else DEFAULT_DISTANCES)]
    if any(not math.isfinite(d) or d < 0.0 for d in src_dists):
        raise ValueError(f"--distances must be >= 0 and finite (got {src_dists}).")
    raw_dists = [round(d * scale, 6) for d in src_dists]
    pull_dists = sorted({d for d in raw_dists if d > 0.0})
    all_dists = [0.0, *pull_dists]
    if not pull_dists:
        raise ValueError("Provide at least one positive separation distance.")
    if float(ref_distance) <= max(pull_dists):
        raise ValueError(
            f"--separation ({ref_distance:g} Å) must be strictly greater than "
            f"max scaled --distances ({max(pull_dists):g} Å)."
        )

    interface_name = f"{''.join(group_a)}-{''.join(group_b)}"
    interface_config = {interface_name: {"group_a": list(group_a), "group_b": list(group_b)}}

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

    pairwise, interface_residues = collect_group_interface_residues(
        pose, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff, require_nonempty=True
    )
    interface_residues_dict = dict(pairwise)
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
        dist_lines = [
            f"{pluralize(len(all_dists), 'point')} (0..{all_dists[-1]:g} Å)",
            f"reference = {ref_distance:g} Å ({pull_mode.upper()})",
        ]
        if abs(scale - 1.0) > 1e-9:
            dist_lines.append(f"scale = {scale:g}")
        trailing_items: list[str | None] = [
            format_jitter_line(translation_jitter, rotation_jitter, jitter_scale),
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
                ("Distances", dist_lines),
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
        "verbose_constraints_once": False,
        "detailed": detailed,
        "verbose": False,
    }

    if seed is not None:
        rosetta.numeric.random.rg().set_seed(int(seed))

    get_secondary_structure(pose)
    base_interface_set = set(interface_residues)
    combined_chains = list(group_a) + list(group_b)
    clone_curves: list[dict[float, float]] = []
    dumped_count = 0
    c_w = max(2, len(str(num_clones)))
    base_stem = input_stem(prepared.input_pdb_path)
    out_ext = infer_output_ext(prepared.input_pdb_path, output_format)
    dist_prec = max(
        2,
        *(len(f"{d:.6f}".rstrip("0").split(".")[1]) for d in all_dists),
    )
    if dump_all_dir is not None:
        os.makedirs(dump_all_dir, exist_ok=True)

    stream_table: StreamTable | None = None
    if show_stream:
        print_section("PER-DISTANCE DISSOCIATION ANALYSIS")
        st_headers = ("Clone", "Distance (Å)", "ΔG (REU)")
        stream_table = StreamTable(
            st_headers,
            [len(h) for h in st_headers],
            (">", ">", ">"),
        )
        stream_table.print_header(leading_blank=False)

    for clone in range(num_clones):
        if show_detail:
            print_section(f"PER-DISTANCE DISSOCIATION ANALYSIS : CLONE {clone + 1}/{num_clones}")
        elif stream_table is not None and clone > 0:
            print(flush=True)

        pose_complexed = pose.clone()
        pose_complexed.remove_constraints()
        pose_complexed.update_residue_neighbors()

        if jump_b_mobile:
            perturb_jump(
                pose_complexed,
                jump_b_id,
                translation_amplitude=eff_trans_jitter,
                rotation_amplitude=eff_rot_jitter,
                n_iter=1,
            )

        apply_smallshear_moves(
            pose_complexed,
            movemap_smallshear,
            smallshear_residues,
            smallshear_mult,
            leading_blank=False,
            trailing_blank=True,
            verbose=show_detail,
        )

        # Union post-jitter bound + pull-trajectory contacts into a uniform per-clone shell
        clone_interface_set = set(base_interface_set)
        _, post_jitter_res = collect_group_interface_residues(
            pose_complexed, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
        )
        clone_interface_set.update(post_jitter_res)

        post_jitter_interface_residues = sorted(clone_interface_set)
        probe = pose_complexed.clone()
        orig_jump_b = rosetta.core.kinematics.Jump(probe.jump(jump_b_id))
        for d in pull_dists:
            probe.set_jump(jump_b_id, orig_jump_b)
            separate_jump(
                probe,
                jump_b_id,
                group_a,
                group_b,
                d,
                interface_residues=post_jitter_interface_residues,
                pull_mode=pull_mode,
            )
            _, probe_res = collect_group_interface_residues(
                probe, prepared.chain_ids, group_a, group_b, cutoff=interface_cutoff
            )
            clone_interface_set.update(probe_res)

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
            **{**shared_relax_kwargs, "verbose_constraints_once": show_detail},
        )

        if prepared.pmm is not None:
            prepared.pmm.apply(pose_complexed)

        if dump_all_dir is not None:
            bound_pdb = os.path.join(
                dump_all_dir,
                f"{base_stem}_clone{clone + 1:0{c_w}d}_d{0.0:.{dist_prec}f}_dissociated{out_ext}",
            )
            dump_prepared_pose(prepared, bound_pdb, pose=pose_complexed, verbose=False)
            dumped_count += 1

        if show_detail:
            print(flush=True)
            print("Per-distance score difference (weighted REU):", flush=True)
            print(flush=True)

        curve: dict[float, float] = {}
        ref_score = 0.0
        dist_w = max((len(f"{d:.{dist_prec}f}") for d in all_dists), default=1)
        dg_w = 1
        for is_ref, dist in [(True, float(ref_distance)), *((False, d) for d in pull_dists)]:
            pose_separated = pose_complexed.clone()
            separate_jump(
                pose_separated,
                jump_b_id,
                group_a,
                group_b,
                dist,
                interface_residues=post_jitter_interface_residues,
                pull_mode=pull_mode,
            )

            get_secondary_structure(pose_separated)
            pose_separated.remove_constraints()
            pose_separated.update_residue_neighbors()

            sep_coord_tol = (
                coord_tolerance if is_ref else min(float(coord_tolerance), 0.2 * float(dist))
            )
            run_interface_relax(
                prepared,
                pose_separated,
                clone_setup,
                separated=True,
                full_relax=full_relax,
                interface_residues_dict=separated_interface_dict,
                **{**shared_relax_kwargs, "coord_tolerance": sep_coord_tol},
            )

            if prepared.pmm is not None and not is_ref:
                prepared.pmm.apply(pose_separated)

            if dump_all_dir is not None and not is_ref:
                dist_name = (
                    f"{base_stem}_clone{clone + 1:0{c_w}d}"
                    f"_d{dist:.{dist_prec}f}_dissociated{out_ext}"
                )
                dist_pdb = os.path.join(dump_all_dir, dist_name)
                dump_prepared_pose(prepared, dist_pdb, pose=pose_separated, verbose=False)
                dumped_count += 1

            if is_ref:
                ref_metrics = compute_interface_metrics(
                    pose_complexed,
                    pose_separated,
                    interface_config,
                    interface_residues_dict,
                    scorefxn_clean,
                    include_waters=prepared.score_waters,
                    verbose=verbose,
                )[interface_name]
                ref_score = float(ref_metrics["separated_score"])
                curve[0.0] = float(ref_metrics["interface_ΔG"])
                dg_w = max(len(f"{curve[0.0]:.2f}"), 7)
                if stream_table is not None:
                    stream_table.print_row(
                        [
                            str(clone + 1),
                            f"{0.0:.{dist_prec}f}",
                            f"{curve[0.0]:.2f}",
                        ]
                    )
                elif show_detail:
                    print(f"d = {0.0:{dist_w}.{dist_prec}f} Å -> ΔG = {curve[0.0]:{dg_w}.2f}")
            else:
                if prepared.score_waters:
                    waters_a_d, waters_b_d = partition_interface_waters(
                        pose_separated, group_a, group_b
                    )
                    res_a_d = sorted(get_residues_by_chain(pose_separated, group_a))
                    res_b_d = sorted(get_residues_by_chain(pose_separated, group_b))
                    dist_score = score_subpose_residues(
                        pose_separated,
                        res_a_d + res_b_d + waters_a_d + waters_b_d,
                        scorefxn_clean,
                    )
                else:
                    dist_score = score_subpose_chains(
                        pose_separated, combined_chains, scorefxn_clean
                    )
                dg = dist_score - ref_score
                curve[dist] = dg
                if stream_table is not None:
                    stream_table.print_row(
                        [
                            str(clone + 1),
                            f"{dist:.{dist_prec}f}",
                            f"{dg:.2f}",
                        ]
                    )
                elif show_detail:
                    print(f"d = {dist:{dist_w}.{dist_prec}f} Å -> ΔG = {dg:{dg_w}.2f}")

        clone_curves.append(curve)

    per_distance, summary = compute_dissociation_metrics(clone_curves, all_dists)

    if verbose:
        print_dissociation_summary_report(
            interface_name,
            num_clones,
            per_distance,
            summary,
            ref_distance=float(ref_distance),
        )

    return {
        "clone_curves": clone_curves,
        "per_distance": per_distance,
        "summary": summary,
        "dumped_count": dumped_count,
    }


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
) -> dict:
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
        print_protocol_banner("DISSOCIATE", leading_blank=True)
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
    result = define_protocol(prepared, group_a=group_a, group_b=group_b, **proto_kw)

    export_summary: str | None = None
    if (
        output_csv is not None
        or output_json is not None
        or (_exporter is not None and _exporter.enabled)
    ):
        csv_rows, json_obj = build_dissociate_export(
            result,
            input_pdb=prepared.input_pdb_path,
            group_a=group_a,
            group_b=group_b,
            ref_distance=float(proto_kw.get("ref_distance", INTERFACE_SEPARATION_DISTANCE)),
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
                (
                    "Dumped",
                    f"{pluralize(result['dumped_count'], 'bound/pull pose')} -> {dump_all_dir}",
                )
            )
        rows.append(("Export", export_summary))
        rows.append(("Elapsed", format_elapsed(time.perf_counter() - t_start)))
        print_section("OUTPUT")
        print_kv_block(rows)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample jittered interface clones across separation distances "
            "to compute REU binding affinity."
        )
    )
    add_input_pdb_flag(parser)
    add_io_directory_flags(parser, include_output_dir=True)
    add_output_format_flag(parser)
    add_export_flags(parser)
    add_dump_all_flag(
        parser,
        help_text=(
            "Dump all bound (d=0) and pull-distance clone poses "
            "(<input>_cloneXX_dY.YY_dissociated.<ext>) to --output-directory or "
            "the input structure directory (excludes separated reference poses)"
        ),
    )

    iface = parser.add_argument_group("Interface definition")
    add_interface_definition_flags(iface, cutoff_default=INTERFACE_ANALYSIS_CUTOFF)

    prep = add_pyrosetta_prep_flags(parser)
    add_constraint_scale_flags(prep)
    add_constraint_control_flags(prep)
    add_verbosity_flags(prep, quiet_help="Suppress per-clone and summary logging")

    proto = parser.add_argument_group("Distance sampling protocol")
    proto.add_argument(
        "--clones",
        type=int,
        default=DEFAULT_CLONES,
        help=f"Number of jittered bound replicate clones (default: {DEFAULT_CLONES})",
    )
    proto.add_argument(
        "--distances",
        nargs="+",
        type=float,
        default=DEFAULT_DISTANCES,
        help=(
            f"Separation distances in Å (default: {' '.join(f'{d:g}' for d in DEFAULT_DISTANCES)})"
        ),
    )
    proto.add_argument(
        "--distance-scale",
        type=float,
        default=DEFAULT_DISTANCE_SCALE,
        help=(
            "Multiplier applied to separation distances, e.g. 0.5 to halve or 2 to double "
            f"(default: {DEFAULT_DISTANCE_SCALE:g})"
        ),
    )
    proto.add_argument(
        "--separation",
        type=float,
        default=INTERFACE_SEPARATION_DISTANCE,
        help=(
            "Per-clone unbound reference separation distance in Å "
            f"(default: {INTERFACE_SEPARATION_DISTANCE})"
        ),
    )
    add_pull_mode_flag(proto)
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
    add_reference_flag(proto)
    add_mobility_flags(proto)
    add_scorefunction_flag(proto)
    add_execution_mode_flags(proto)
    add_smallshear_flag(
        proto,
        help_text="Apply DSSP-scaled Shear/Small backbone moves on bound clones (default: 0 = off)",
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
            "initial->current coord ramp) across both partners in bound, reference, and pull "
            "states) (default: local)"
        ),
    )

    args = parser.parse_args()
    input_files = resolve_input_files(
        args.input_pdb,
        args.input_directory,
        exclude_suffixes=exclude_structure_suffixes("_dissociated"),
    )
    if len(input_files) > 1 and args.dump_all:
        check_unique_output_paths(
            [
                resolve_output_file(
                    p, None, args.output_directory, "_dissociated", output_format=args.output_format
                )
                for p in input_files
            ]
        )
    validate_relax_cli_args(args)
    if args.shell_cutoff is not None and (
        not math.isfinite(float(args.shell_cutoff)) or float(args.shell_cutoff) <= 0.0
    ):
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {args.shell_cutoff}).")
    scaled_pull_dists = [
        d
        for d in (round(float(x) * float(args.distance_scale), 6) for x in args.distances)
        if d > 0.0
    ]
    if not scaled_pull_dists:
        raise ValueError("Provide at least one positive separation distance.")
    if float(args.separation) <= max(scaled_pull_dists):
        raise ValueError(
            f"--separation ({args.separation:g} Å) must be strictly greater than "
            f"max scaled --distances ({max(scaled_pull_dists):g} Å)."
        )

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
        "distances": args.distances,
        "distance_scale": args.distance_scale,
        "ref_distance": args.separation,
        "num_clones": args.clones,
        "interface_cutoff": args.interface_cutoff,
        "translation_jitter": args.translation_jitter,
        "rotation_jitter": args.rotation_jitter,
        "jitter_scale": args.jitter_scale,
        "pull_mode": args.pull_mode,
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
        "shell_cutoff": args.shell_cutoff,
        "scorefxn_name": args.scorefunction,
        "smallshear": args.smallshear,
        "full_relax": args.relax == "full",
        "seed": args.seed,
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
        protocol_name="DISSOCIATE",
    )


if __name__ == "__main__":
    main()
