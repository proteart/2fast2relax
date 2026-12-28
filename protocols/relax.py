from __future__ import annotations

import argparse
import os
import time
from collections.abc import Iterable

from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pose import Pose

from core.cli import (
    add_constraint_control_flags,
    add_constraint_scale_flags,
    add_dump_all_flag,
    add_execution_mode_flags,
    add_export_flags,
    add_input_pdb_flag,
    add_io_directory_flags,
    add_minimizer_flags,
    add_mobility_flags,
    add_output_flag,
    add_output_format_flag,
    add_pyrosetta_prep_flags,
    add_reference_flag,
    add_relax_scale_flag,
    add_scorefunction_flag,
    add_smallshear_flag,
    add_verbosity_flags,
    exclude_structure_suffixes,
    extract_prepare_kwargs,
    is_cif_path,
    normalize_prepare_kwargs,
    parse_residue_labels,
    resolve_input_files,
    resolve_output_file,
    run_batch_cli,
    validate_relax_cli_args,
)
from core.console import (
    print_kv_block,
    print_protocol_banner,
    print_section,
)
from core.constants import (
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_MINIMIZER_TOLERANCE,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
    RELAX_POSE_DEFAULT_SCALE,
)
from engine import (
    BatchExporter,
    ConstraintConfig,
    RelaxConfig,
    build_relax_export,
    dump_prepared_pose,
    emit_export,
    format_elapsed,
    format_prep_summary_lines,
    format_rmsd_summary_lines,
    resolve_relax_schedule,
    run_constrained_relax,
)
from engine.prepare import (
    PreparedPose,
    prepare_pose,
)
from engine.reporting import (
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
    use_pymol: bool | None = None,
    relax_scale: int = RELAX_POSE_DEFAULT_SCALE,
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
    mobile_residues: list[str] | None = None,
    fixed_residues: list[str] | None = None,
    resolved_mobile_residues: Iterable[int] | None = None,
    shell_cutoff: float | None = None,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    scorefxn_name: str | None = None,
    score_only: bool = False,
    pack_only: bool = False,
    min_only: bool = False,
    torsion_only: bool = False,
    cartesian_only: bool = False,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    reference: str | None = None,
    movemap_torsion: MoveMap | None = None,
    movemap_cartesian: MoveMap | None = None,
    repack_residues: Iterable[int] | None = None,
    fixed_packer_residues: Iterable[int] | None = None,
    interface_residues_dict: dict[str, dict] | None = None,
    smallshear: float = 0.0,
    smallshear_constant: bool = False,
    record_history: bool = True,
    dump_all_dir: str | None = None,
    output_format: str = "auto",
    verbose_constraints_once: bool = False,
    detailed: bool = False,
    verbose: bool = True,
) -> Pose:
    eff_use_pymol = (prepared.pmm is not None) if use_pymol is None else bool(use_pymol)
    return run_constrained_relax(
        prepared,
        use_pymol=eff_use_pymol,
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
        mobile_residues=mobile_residues,
        fixed_residues=fixed_residues,
        resolved_mobile_residues=resolved_mobile_residues,
        shell_cutoff=shell_cutoff,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        scorefxn_name=scorefxn_name,
        score_only=score_only,
        pack_only=pack_only,
        min_only=min_only,
        torsion_only=torsion_only,
        cartesian_only=cartesian_only,
        do_pack=do_pack,
        do_torsion=do_torsion,
        do_cartesian=do_cartesian,
        reference=reference,
        movemap_torsion=movemap_torsion,
        movemap_cartesian=movemap_cartesian,
        repack_residues=repack_residues,
        fixed_packer_residues=fixed_packer_residues,
        interface_residues_dict=interface_residues_dict,
        smallshear=smallshear,
        smallshear_constant=smallshear_constant,
        record_history=record_history,
        dump_all_dir=dump_all_dir,
        output_format=output_format,
        verbose_constraints_once=verbose_constraints_once,
        detailed=detailed,
        verbose=verbose,
    )


def run_protocol(
    input_pdb: str,
    output_pdb: str | None = None,
    *,
    output_format: str = "auto",
    dump_all: bool = False,
    output_csv: str | None = None,
    output_json: str | None = None,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
    _exporter: BatchExporter | None = None,
) -> str | None:
    """Execute defined protocol."""
    t_start = time.perf_counter()
    prep_kw = normalize_prepare_kwargs(prepare_kwargs)
    proto_kw = dict(protocol_kwargs or {})
    proto_kw.setdefault("verbose", prep_kw.get("verbose", True))
    proto_kw.setdefault("detailed", prep_kw.get("detailed", False))
    proto_kw.setdefault("output_format", output_format)
    verbose = bool(proto_kw["verbose"])
    is_batch = _exporter is not None and _exporter.is_batch
    want_export = (
        output_csv is not None
        or output_json is not None
        or (_exporter is not None and _exporter.enabled)
    )
    proto_kw.setdefault("record_history", bool(verbose or want_export))

    prepared = prepare_pose(input_pdb, **prep_kw)
    if verbose and not is_batch:
        print_protocol_banner("RELAX", leading_blank=True)
    output_pdb_path = resolve_output_file(
        prepared.input_pdb_path,
        output_pdb,
        None,
        "_relaxed",
        output_format=output_format,
    )

    score_only = bool(proto_kw.get("score_only", False))
    dump_all_dir = None
    if dump_all and not score_only:
        dump_all_dir = proto_kw.setdefault(
            "dump_all_dir", os.path.dirname(os.path.abspath(output_pdb_path))
        )
        if output_pdb is not None and proto_kw.get("output_format", "auto") == "auto":
            proto_kw["output_format"] = "cif" if is_cif_path(output_pdb_path) else "pdb"

    rc: RelaxConfig | None = proto_kw.get("relax_config")
    cc: ConstraintConfig | None = proto_kw.get("constraint_config")
    r_scale = (
        rc.relax_scale if rc is not None else proto_kw.get("relax_scale", RELAX_POSE_DEFAULT_SCALE)
    )
    total_cycles, _, _ = resolve_relax_schedule(r_scale)
    eff_score_only = bool(rc.score_only if rc is not None else score_only)
    num_cycles = 0 if eff_score_only else total_cycles
    is_local = bool(proto_kw.get("shell_cutoff") is not None or proto_kw.get("mobile_residues"))
    relax_label = "local relax" if is_local else "full relax"
    eff_sfxn = proto_kw.get("scorefxn_name") or prepared.scorefxn_name
    if verbose:
        ps = prepared.prep_summary or {}
        sfxn_label = format_scorefunction_label(eff_sfxn, score_waters=bool(prepared.score_waters))
        schedule_lines = format_relax_schedule_lines(
            leading_lines=() if eff_score_only else (relax_label,),
            num_cycles=None if eff_score_only else num_cycles,
            relax_scale=None if eff_score_only else r_scale,
            score_only=eff_score_only,
            pack_only=bool(rc.pack_only if rc is not None else proto_kw.get("pack_only", False)),
            min_only=bool(rc.min_only if rc is not None else proto_kw.get("min_only", False)),
            torsion_only=bool(
                rc.torsion_only if rc is not None else proto_kw.get("torsion_only", False)
            ),
            cartesian_only=bool(
                rc.cartesian_only if rc is not None else proto_kw.get("cartesian_only", False)
            ),
            sidechain_only=bool(
                rc.sidechain_only if rc is not None else proto_kw.get("sidechain_only", False)
            ),
            backbone_only=bool(
                rc.backbone_only if rc is not None else proto_kw.get("backbone_only", False)
            ),
            reference=rc.reference if rc is not None else proto_kw.get("reference"),
            smallshear=float(proto_kw.get("smallshear", 0.0) or 0.0),
            smallshear_constant=bool(proto_kw.get("smallshear_constant", False)),
            torsion_max_iter=(
                rc.torsion_max_iter
                if rc is not None
                else proto_kw.get("torsion_max_iter", CONSTRAINED_TORSION_MINIMIZER_ITERATIONS)
            ),
            cartesian_max_iter=(
                rc.cartesian_max_iter
                if rc is not None
                else proto_kw.get("cartesian_max_iter", CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS)
            ),
            tolerance=(
                rc.tolerance
                if rc is not None
                else proto_kw.get("tolerance", CONSTRAINED_MINIMIZER_TOLERANCE)
            ),
            seed=ps.get("seed", prep_kw.get("seed")),
            threads=ps.get("threads", prep_kw.get("threads", 1)),
            use_pymol=bool(
                proto_kw.get("use_pymol")
                if proto_kw.get("use_pymol") is not None
                else ps.get("use_pymol", prepared.pmm is not None)
            ),
            extra_flags=ps.get("extra_flags", prep_kw.get("extra_flags", "")),
            trailing_lines=("dump = all cycles",) if (dump_all and not eff_score_only) else (),
        )
        mobility_val = format_mobility_summary(
            proto_kw.get("mobile_residues"),
            proto_kw.get("fixed_residues"),
            proto_kw.get("shell_cutoff"),
        )
        restraints_val = (
            None
            if eff_score_only
            else format_restraint_overrides(cc if cc is not None else proto_kw)
        )
        print_kv_block(
            [
                ("Input", os.path.basename(prepared.input_pdb_path)),
                *format_prep_summary_lines(ps),
                ("Scorefunction", sfxn_label),
                ("Schedule", schedule_lines),
                ("Mobility", mobility_val),
                ("Restraints", restraints_val),
            ]
        )

    define_protocol(prepared, **proto_kw)

    if score_only:
        dumped_path = None
    else:
        dumped_path = dump_prepared_pose(
            prepared,
            output_pdb_path,
            verbose=False,
            start_time=None,
        )

    export_summary: str | None = None
    if output_csv is not None or output_json is not None or _exporter is not None:
        csv_rows, json_obj = build_relax_export(
            prepared,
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
        history = prepared.relax_history
        summary_rows: list[tuple[str, str | None]] = []
        if len(history) >= 2:
            init_s = float(history[0]["total_score"])
            final_s = float(history[-1]["total_score"])
            summary_rows.append(
                ("Score", f"{init_s:.3f} -> {final_s:.3f} REU (Δ = {final_s - init_s:+.3f} REU)")
            )
            last_rmsd = history[-1].get("rmsd") or {}
            if last_rmsd:
                summary_rows.extend(format_rmsd_summary_lines(last_rmsd))
        elif len(history) == 1:
            init_s = float(history[0]["total_score"])
            summary_rows.append(("Score", f"{init_s:.3f} REU"))

        if summary_rows:
            print_section("CONSTRAINED RELAXATION SUMMARY")
            print_kv_block(summary_rows)

        num_dumped_cycles = max(0, len(history) - 1) if len(history) >= 2 else total_cycles
        output_rows: list[tuple[str, str | None]] = [("Output", dumped_path)]
        if dump_all_dir is not None and not score_only:
            output_rows.append(("Dumped", f"{num_dumped_cycles} cycle poses -> {dump_all_dir}"))
        output_rows.append(("Export", export_summary))
        output_rows.append(("Elapsed", format_elapsed(time.perf_counter() - t_start)))
        print_section("OUTPUT")
        print_kv_block(output_rows)

    return dumped_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 2Fast2Relax constrained 4+1 torsion + Cartesian relaxation in PyRosetta."
    )
    add_input_pdb_flag(parser)
    add_output_flag(
        parser, help_text="Output structure path (.pdb or .cif; default: <input>_relaxed.<ext>)"
    )
    add_output_format_flag(parser)
    add_io_directory_flags(parser)
    add_export_flags(parser)
    add_dump_all_flag(
        parser,
        help_text=(
            "Dump every relaxation cycle pose (<input>_cycleXX_relaxed.<ext>) "
            "in the output/input structure directory"
        ),
    )

    prep = add_pyrosetta_prep_flags(parser)
    add_constraint_scale_flags(prep)
    add_constraint_control_flags(prep)
    add_verbosity_flags(prep, quiet_help="Suppress per-cycle score/RMSD logging")

    proto = parser.add_argument_group("Relaxation protocol")
    add_relax_scale_flag(proto, default_scale=RELAX_POSE_DEFAULT_SCALE)
    add_minimizer_flags(
        proto,
        torsion_default=CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
        cart_default=CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
        tolerance_default=CONSTRAINED_MINIMIZER_TOLERANCE,
    )
    add_reference_flag(proto)
    add_mobility_flags(proto)
    add_scorefunction_flag(proto)
    add_execution_mode_flags(proto)
    add_smallshear_flag(
        proto,
        help_text=(
            "Apply DSSP-scaled Shear/Small backbone moves during fa_rep ramping; "
            "pass optional multiplier (bare flag or 1 = 1x, "
            "e.g. --smallshear 0.5 or --smallshear 2; default: 0 = off)"
        ),
    )

    args = parser.parse_args()
    input_files = resolve_input_files(
        args.input_pdb,
        args.input_directory,
        exclude_suffixes=exclude_structure_suffixes("_relaxed"),
    )
    if len(input_files) > 1 and args.output is not None:
        raise ValueError(
            "Cannot specify --output with multiple input files; use --output-directory instead."
        )
    validate_relax_cli_args(args)
    if args.shell_cutoff is not None and float(args.shell_cutoff) <= 0.0:
        raise ValueError(f"--shell-cutoff must be > 0 (got {args.shell_cutoff}).")

    prepare_kwargs = extract_prepare_kwargs(args)
    constraint_cfg = ConstraintConfig.from_args(args)
    relax_cfg = RelaxConfig.from_args(args)
    mobile_residues = parse_residue_labels(args.mobile_residues)
    fixed_residues = parse_residue_labels(args.fixed_residues)

    protocol_kwargs = {
        **constraint_cfg.as_kwargs(),
        **relax_cfg.as_kwargs(),
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
        "shell_cutoff": args.shell_cutoff,
        "scorefxn_name": args.scorefunction,
        "smallshear": args.smallshear,
        "smallshear_constant": args.smallshear_constant,
        "detailed": bool(args.verbose),
        "verbose": not args.quiet,
    }

    def _run_one(in_path: str, prep_kw: dict, exporter: BatchExporter) -> None:
        out_path = resolve_output_file(
            in_path,
            args.output,
            args.output_directory,
            "_relaxed",
            output_format=args.output_format,
        )
        run_protocol(
            input_pdb=in_path,
            output_pdb=out_path,
            output_format=args.output_format,
            dump_all=args.dump_all,
            prepare_kwargs=prep_kw,
            protocol_kwargs=protocol_kwargs,
            _exporter=exporter,
        )

    run_batch_cli(input_files, prepare_kwargs, args, _run_one, protocol_name="RELAX")


if __name__ == "__main__":
    main()
