from __future__ import annotations

import argparse
import math
import os
import time

from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

from core.cli import (
    add_export_flags,
    add_input_pdb_flag,
    add_interface_definition_flags,
    add_io_directory_flags,
    add_pyrosetta_prep_flags,
    add_scorefunction_flag,
    add_verbosity_flags,
    extract_prepare_kwargs,
    normalize_prepare_kwargs,
    parse_chain_group,
    resolve_input_files,
    run_batch_cli,
    validate_relax_cli_args,
    windows_to_wsl_path,
)
from core.console import (
    print_kv_block,
    print_protocol_banner,
    print_section,
)
from core.constants import (
    DDG_LOCAL_SHELL_CUTOFF,
    DDG_MIN_ABS_THRESHOLD,
    SCORE_DEFAULT_SCOREFXN,
)
from engine import (
    BatchExporter,
    build_score_export,
    compare_interface_metrics,
    compute_dock_metrics,
    compute_per_residue_energies,
    compute_pose_ddg,
    emit_export,
    extract_subpose_by_chains,
    format_elapsed,
    format_prep_summary_lines,
    print_interface_comparison,
    print_per_residue_energy_report,
    print_pose_ddg_report,
    resolve_interface_chains,
    score_and_report_dry,
    score_pose_dry,
)
from engine.prepare import (
    PreparedPose,
    discover_rosetta_params,
    init_pyrosetta,
    prepare_pose,
)
from engine.reporting import format_scorefunction_label

__all__ = [
    "define_protocol",
    "run_protocol",
]


def define_protocol(
    prepared_wt: PreparedPose,
    *,
    prepared_mut: PreparedPose | None = None,
    scorefxn_name: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    compute_interface: bool = False,
    show_per_residue: bool = False,
    top_n: int = 25,
    shell_cutoff: float = DDG_LOCAL_SHELL_CUTOFF,
    min_abs_ddg: float = DDG_MIN_ABS_THRESHOLD,
    detailed: bool = False,
    verbose: bool = True,
) -> dict:
    """Score a single dry/hydrated pose, or compute whole-pose and per-residue ΔΔG (Mut - WT)."""
    del detailed
    if not math.isfinite(float(shell_cutoff)) or float(shell_cutoff) < 0.0:
        raise ValueError(f"--shell-cutoff must be a finite number >= 0 (got {shell_cutoff}).")
    eff_scorefxn_name = scorefxn_name or prepared_wt.scorefxn_name or SCORE_DEFAULT_SCOREFXN
    include_waters = prepared_wt.score_waters
    sfxn_label = format_scorefunction_label(eff_scorefxn_name, score_waters=bool(include_waters))
    do_iface = bool(compute_interface or group_a or group_b)
    resolved_a: list[str] = []
    resolved_b: list[str] = []
    if do_iface:
        resolved_a, resolved_b = resolve_interface_chains(
            prepared_wt.pose, prepared_wt.chain_ids, group_a, group_b
        )

    ps_wt = prepared_wt.prep_summary or {}
    opt_lines: list[str] = []
    if show_per_residue:
        top_lbl = "all" if int(top_n) == 0 else str(int(top_n))
        opt_lines.append(f"per-residue (top = {top_lbl})")
    if prepared_mut is not None:
        if not math.isclose(float(shell_cutoff), DDG_LOCAL_SHELL_CUTOFF, rel_tol=0.0, abs_tol=1e-9):
            opt_lines.append(f"shell <= {float(shell_cutoff):g} Å")
        if not math.isclose(float(min_abs_ddg), DDG_MIN_ABS_THRESHOLD, rel_tol=0.0, abs_tol=1e-9):
            opt_lines.append(f"min |ΔΔG| = {float(min_abs_ddg):g}")
    if ps_wt.get("seed") is not None:
        opt_lines.append(f"seed = {int(ps_wt['seed'])}")
    if ps_wt.get("threads") is not None and int(ps_wt["threads"]) > 1:
        opt_lines.append(f"threads = {int(ps_wt['threads'])}")
    if str(ps_wt.get("extra_flags") or "").strip():
        opt_lines.append(f"extra flags = {str(ps_wt['extra_flags']).strip()}")
    iface_label = f"{''.join(resolved_a)} vs {''.join(resolved_b)}" if do_iface else None

    if prepared_mut is None:
        if verbose:
            print_kv_block(
                [
                    ("Input", os.path.basename(prepared_wt.input_pdb_path)),
                    *format_prep_summary_lines(ps_wt),
                    ("Scorefunction", sfxn_label),
                    ("Interface", iface_label),
                    ("Options", opt_lines or None),
                ]
            )
        total_score, dry_pose, sfxn_clean = score_pose_dry(
            prepared_wt.pose,
            scorefxn_name=eff_scorefxn_name,
            include_waters=include_waters,
        )
        _, _, term_map, _ = score_and_report_dry(
            prepared_wt.pose,
            initial=None,
            terms=None,
            leading_blank=verbose,
            scorefxn_name=eff_scorefxn_name,
            include_waters=include_waters,
            verbose=verbose,
            show_rmsd=False,
            header="SCORE DECOMPOSITION",
            return_breakdown=True,
            pre_scored=(total_score, dry_pose, sfxn_clean),
        )
        per_res = compute_per_residue_energies(dry_pose, sfxn_clean, include_waters=include_waters)
        if verbose and show_per_residue:
            print_per_residue_energy_report(per_res, top_n=top_n)

        iface_metrics = None
        if do_iface:
            combined = resolved_a + resolved_b
            subpose = extract_subpose_by_chains(prepared_wt.pose, combined, exclude_waters=True)
            iface_metrics = compute_dock_metrics(
                prepared_wt.pose,
                subpose,
                resolved_a,
                resolved_b,
                sfxn_clean,
                include_waters=include_waters,
            )
            if verbose:
                print_interface_comparison(
                    f"{''.join(resolved_a)}-{''.join(resolved_b)}", iface_metrics
                )

        return {
            "mode": "single",
            "scorefxn_name": eff_scorefxn_name,
            "total_score": float(total_score),
            "terms": term_map,
            "per_residue": per_res,
            "interface_metrics": iface_metrics,
        }

    # --ddg comparison mode (Mutant - Wildtype)
    if verbose:
        wt_summary = {
            "input_name": os.path.basename(prepared_wt.input_pdb_path),
            **ps_wt,
        }
        mut_summary = {
            "input_name": os.path.basename(prepared_mut.input_pdb_path),
            **(prepared_mut.prep_summary or {}),
        }
        print_kv_block(
            [
                *format_prep_summary_lines(wt_summary, label_prefix="Wildtype"),
                *format_prep_summary_lines(mut_summary, label_prefix="Mutant"),
                ("Scorefunction", sfxn_label),
                ("Interface", iface_label),
                ("Options", opt_lines or None),
            ]
        )
    ddg_result = compute_pose_ddg(
        prepared_wt.pose,
        prepared_mut.pose,
        scorefxn_name=eff_scorefxn_name,
        shell_cutoff=shell_cutoff,
        include_waters=include_waters,
    )
    if verbose:
        print_pose_ddg_report(
            ddg_result,
            show_per_residue=show_per_residue,
            top_n=top_n,
            min_abs_ddg=min_abs_ddg,
        )

    iface_comparison = None
    if do_iface:
        sfxn_clean = ScoreFunctionFactory.create_score_function(eff_scorefxn_name)
        combined = resolved_a + resolved_b
        wt_subpose = extract_subpose_by_chains(prepared_wt.pose, combined, exclude_waters=True)
        wt_iface = compute_dock_metrics(
            prepared_wt.pose,
            wt_subpose,
            resolved_a,
            resolved_b,
            sfxn_clean,
            include_waters=include_waters,
        )
        mut_iface = compute_dock_metrics(
            prepared_mut.pose,
            wt_subpose,
            resolved_a,
            resolved_b,
            sfxn_clean,
            include_waters=include_waters,
        )
        iface_comparison = compare_interface_metrics(wt_iface, mut_iface)
        if verbose:
            print_interface_comparison(
                f"{''.join(resolved_a)}-{''.join(resolved_b)}", wt_iface, mut_iface
            )

    return {
        "mode": "ddg",
        **ddg_result,
        "interface_comparison": iface_comparison,
    }


def run_protocol(
    input_pdb: str,
    *,
    mut_pdb: str | None = None,
    output_csv: str | None = None,
    output_json: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
    _exporter: BatchExporter | None = None,
) -> dict:
    """Prepare one or two PDBs (loading combined ROSETTA_PARAMS) and run dry scoring / ΔΔG."""
    t_start = time.perf_counter()
    prep_kw = normalize_prepare_kwargs(prepare_kwargs)
    proto_kw = dict(protocol_kwargs or {})
    proto_kw.setdefault("verbose", prep_kw.get("verbose", True))
    detailed = bool(proto_kw.setdefault("detailed", prep_kw.get("detailed", False)))
    verbose = bool(proto_kw["verbose"])
    is_batch = _exporter is not None and _exporter.is_batch

    if mut_pdb is not None:
        mut_path = windows_to_wsl_path(mut_pdb)
        if not os.path.isfile(mut_path):
            raise FileNotFoundError(f"Mutant structure not found: {mut_path}")
        mut_pdb = mut_path

    pdb_paths = [input_pdb] + ([mut_pdb] if mut_pdb is not None else [])
    if prep_kw.get("init_rosetta", True):
        extra_params = discover_rosetta_params(pdb_paths)
        init_pyrosetta(
            extra_params,
            threads=prep_kw.get("threads", 1),
            seed=prep_kw.get("seed"),
            extra_flags=prep_kw.get("extra_flags", ""),
            verbose=verbose,
            detailed=detailed,
        )

    load_kw = {
        **prep_kw,
        "init_rosetta": False,
        "init_scorefunctions": False,
        "use_pymol": False,
    }
    prepared_wt = prepare_pose(input_pdb, **load_kw)
    prepared_mut = prepare_pose(mut_pdb, **load_kw) if mut_pdb is not None else None

    if verbose and not is_batch:
        print_protocol_banner("SCORE", leading_blank=True)

    proto_group_a = proto_kw.pop("group_a", None)
    proto_group_b = proto_kw.pop("group_b", None)
    if group_a is None:
        group_a = proto_group_a
    if group_b is None:
        group_b = proto_group_b

    result = define_protocol(
        prepared_wt,
        prepared_mut=prepared_mut,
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
        csv_rows, json_obj = build_score_export(
            result,
            input_pdb=prepared_wt.input_pdb_path,
            mut_pdb=prepared_mut.input_pdb_path if prepared_mut is not None else None,
            show_per_residue=bool(proto_kw.get("show_per_residue", False)),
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
        print_section("OUTPUT")
        print_kv_block(
            [
                ("Export", export_summary),
                ("Elapsed", format_elapsed(time.perf_counter() - t_start)),
            ]
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Score a dry/hydrated pose in PyRosetta, or pass --ddg MUT_PDB to compute "
            "a whole-pose, local-shell, and per-residue ΔΔG (Mut - WT) breakdown."
        )
    )
    add_input_pdb_flag(
        parser,
        help_text=(
            "Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; "
            "WT reference when --ddg is used)"
        ),
    )
    add_io_directory_flags(parser, include_output_dir=False)

    prep = add_pyrosetta_prep_flags(parser, include_pymol=False, include_pocket_cutoff=False)
    add_verbosity_flags(
        prep,
        quiet_help="Suppress terminal score/ΔΔG reports",
        verbose_help=(
            "Accepted for CLI symmetry across protocols; "
            "full score/ΔΔG decompositions are shown by default"
        ),
    )

    proto = parser.add_argument_group("Scoring & ΔΔG options")
    proto.add_argument(
        "--ddg",
        default=None,
        metavar="MUT_STRUCTURE",
        help="Mutated structure (.pdb/.cif) to compare against input_pdb (computes Mut - WT ΔΔG)",
    )
    add_scorefunction_flag(proto, default_scorefxn=SCORE_DEFAULT_SCOREFXN)
    proto.add_argument(
        "--per-residue",
        action="store_true",
        help="Print per-residue energy ranking (single mode) or per-residue ΔΔG table (--ddg mode)",
    )
    proto.add_argument(
        "--top",
        type=int,
        default=25,
        help="Maximum rows shown in --per-residue table; 0 = show all (default: 25)",
    )
    proto.add_argument(
        "--shell-cutoff",
        type=float,
        default=DDG_LOCAL_SHELL_CUTOFF,
        help=(
            "Distance cutoff (Å) around mutated site(s) for local-shell ΔΔG summary "
            f"(default: {DDG_LOCAL_SHELL_CUTOFF:g})"
        ),
    )
    proto.add_argument(
        "--min-ddg",
        type=float,
        default=DDG_MIN_ABS_THRESHOLD,
        help=(
            "Minimum |ΔΔG| (REU) for non-mutated residues in --per-residue --ddg table "
            f"(default: {DDG_MIN_ABS_THRESHOLD:g})"
        ),
    )

    iface = parser.add_argument_group("Optional interface metrics")
    iface.add_argument(
        "--interface",
        action="store_true",
        help=(
            "Also report InterfaceAnalyzerMover metrics "
            "(includes retained waters with --score-waters; "
            "auto-inferred for 2 solute chains or set --group-a/--group-b)"
        ),
    )
    add_interface_definition_flags(iface, include_cutoff=False)

    out = parser.add_argument_group("Output options")
    add_export_flags(out)

    args = parser.parse_args()
    input_files = resolve_input_files(args.input_pdb, args.input_directory)
    if len(input_files) > 1 and args.ddg is not None:
        raise ValueError("Cannot combine --ddg with multiple input files in --input-directory.")
    if args.ddg is not None:
        ddg_path = windows_to_wsl_path(args.ddg)
        if not os.path.isfile(ddg_path):
            raise FileNotFoundError(f"Mutant structure not found: {ddg_path}")
    validate_relax_cli_args(args)
    if args.shell_cutoff is not None and (
        not math.isfinite(float(args.shell_cutoff)) or float(args.shell_cutoff) < 0.0
    ):
        raise ValueError(f"--shell-cutoff must be a finite number >= 0 (got {args.shell_cutoff}).")

    prepare_kwargs = extract_prepare_kwargs(args)
    group_a = parse_chain_group(args.group_a)
    group_b = parse_chain_group(args.group_b)
    protocol_kwargs = {
        "scorefxn_name": args.scorefunction,
        "compute_interface": args.interface,
        "show_per_residue": args.per_residue,
        "top_n": args.top,
        "shell_cutoff": args.shell_cutoff,
        "min_abs_ddg": args.min_ddg,
        "detailed": bool(args.verbose),
        "verbose": not args.quiet,
    }

    run_batch_cli(
        input_files,
        prepare_kwargs,
        args,
        lambda in_path, prep_kw, exporter: run_protocol(
            input_pdb=in_path,
            mut_pdb=args.ddg,
            group_a=group_a,
            group_b=group_b,
            prepare_kwargs=prep_kw,
            protocol_kwargs=protocol_kwargs,
            _exporter=exporter,
        ),
        protocol_name="SCORE",
    )


if __name__ == "__main__":
    main()
