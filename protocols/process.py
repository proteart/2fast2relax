from __future__ import annotations

import argparse
import math
import os
import time

from core.cli import (
    add_input_pdb_flag,
    add_io_directory_flags,
    add_output_flag,
    add_output_format_flag,
    add_ph_flag,
    add_seed_flag,
    add_verbosity_flags,
    check_unique_output_paths,
    exclude_structure_suffixes,
    format_elapsed,
    parse_keep_het,
    parse_ligand_params,
    parse_ligand_smiles,
    resolve_input_files,
    resolve_output_file,
    windows_to_wsl_path,
)
from core.console import (
    print_kv_block,
    print_protocol_banner,
    print_section,
)
from core.constants import CHAIN_ID_POOL
from setup.params import (
    fetch_ccd_template_mol,
    generate_rosetta_params,
    parse_rosetta_params,
    register_unknown_ligands,
)
from setup.reformat import (
    consolidate_and_renumber_waters,
    prepare_cleaned_solute,
    sanitize_raw_pdb,
    standardize_solute_topology,
)
from setup.solvate import (
    get_metal_aware_variants,
    solvate_fixed_pose,
    wrap_waters_minimum_image,
)

__all__ = [
    "consolidate_and_renumber_waters",
    "fetch_ccd_template_mol",
    "generate_rosetta_params",
    "get_metal_aware_variants",
    "parse_rosetta_params",
    "prepare_cleaned_solute",
    "register_unknown_ligands",
    "sanitize_raw_pdb",
    "solvate_fixed_pose",
    "standardize_solute_topology",
    "windows_to_wsl_path",
    "wrap_waters_minimum_image",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean, standardize chains/residues, parameterize ligands, "
            "and solvate a PDB/mmCIF pose for PyRosetta."
        )
    )
    add_input_pdb_flag(
        parser, help_text="Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz)"
    )
    add_output_flag(
        parser, help_text="Output structure path (.pdb or .cif; default: <input>_processed.<ext>)"
    )
    add_output_format_flag(parser)
    add_io_directory_flags(parser)
    parser.add_argument(
        "--model",
        type=int,
        default=1,
        help="MODEL number to extract from multi-model files (default: 1)",
    )
    parser.add_argument(
        "--renumber",
        default="per-chain",
        choices=["per-chain", "continuous", "keep"],
        help="Residue renumbering mode (default: per-chain)",
    )
    parser.add_argument(
        "--water-chain",
        default=None,
        help="Explicit 1-char chain ID for retained waters (default: next sequential letter)",
    )
    parser.add_argument(
        "--buffers",
        choices=("exclude", "keep"),
        default="exclude",
        help=(
            "Crystallization buffers/salts/cryoprotectants (SO4, GOL, EDO, PEG, etc.) "
            "(default: exclude)"
        ),
    )
    parser.add_argument(
        "--glycans",
        choices=("keep", "exclude"),
        default="keep",
        help="Carbohydrate/glycan residues (NAG, MAN, BMA, FUC, etc.) (default: keep)",
    )
    parser.add_argument(
        "--whitelist",
        action="append",
        default=None,
        metavar="RES[,RES...]",
        help="Whitelist specific buffer/heterogen/ion 3-letter code(s) to keep",
    )
    parser.add_argument(
        "--max-loop-length",
        type=int,
        default=0,
        help="Rebuild missing internal loops up to this length with PDBFixer (default: 0)",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=1.0,
        help="Periodic box solvent padding in nm (default: 1.0)",
    )
    parser.add_argument(
        "--solvent-shell",
        type=float,
        default=0.5,
        help="Retained hydration shell cutoff in nm (default: 0.5)",
    )
    parser.add_argument(
        "--solvation",
        choices=("on", "off"),
        default="on",
        help=(
            "Run OpenMM explicit solvation and equilibration "
            "('off' cleans, parameterizes, protonates, and standardizes only) (default: on)"
        ),
    )
    parser.add_argument(
        "--hydration",
        choices=("shell", "structural"),
        default="shell",
        help=(
            "Retained water pruning mode: 'shell' (keep waters within --solvent-shell) or "
            "'structural' (metal-coordinating <=2.8 Å and >=2-residue polar-bridging <=3.4 Å "
            "waters matching 2fast2relax-relax) (default: shell)"
        ),
    )
    parser.add_argument(
        "--ionic-strength",
        type=float,
        default=0.15,
        help="Bulk ionic strength during equilibration in M (default: 0.15)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=15000,
        help="Equilibration steps (default: 15000 = 30 ps at 2 fs)",
    )
    parser.add_argument(
        "--timestep-fs",
        type=float,
        default=2.0,
        help="MD integration timestep in fs (default: 2.0)",
    )
    parser.add_argument(
        "--quench-iter",
        type=int,
        default=1000,
        help="Post-MD minimization iterations (0=full convergence, -1=skip, default: 1000)",
    )
    parser.add_argument(
        "--platform",
        default="auto",
        choices=["auto", "CUDA", "OpenCL", "CPU", "Reference"],
        help="OpenMM platform (default: auto)",
    )
    add_ph_flag(parser)
    add_seed_flag(parser, help_text="Random seed for reproducible Langevin equilibration")
    parser.add_argument(
        "--waters",
        choices=("exclude", "keep"),
        default="exclude",
        help="Pre-existing input water (HOH) handling before solvation (default: exclude)",
    )
    parser.add_argument(
        "--addh",
        choices=("on", "off"),
        default="on",
        help="Add hydrogens at target pH (default: on)",
    )
    parser.add_argument(
        "--heterogens",
        choices=("keep", "exclude"),
        default="keep",
        help="Non-standard ligand handling ('exclude' strips instead of parameterizing) (default: keep)",
    )
    parser.add_argument(
        "--nonstandards",
        choices=("replace", "keep"),
        default="replace",
        help="Non-standard polymer residues (e.g. MSE->MET) (default: replace)",
    )
    parser.add_argument(
        "--ligand-smiles",
        action="append",
        default=None,
        metavar="RES=SMILES",
        help="Explicit SMILES for ligand bond-order assignment (repeatable)",
    )
    parser.add_argument(
        "--ligand-params",
        action="append",
        default=None,
        metavar="[RES=]PATH",
        help="Existing Rosetta .params file for a ligand (repeatable)",
    )
    parser.add_argument(
        "--params",
        choices=("on", "off"),
        default="on",
        help="Write Rosetta .params files alongside the processed structure (default: on)",
    )
    add_verbosity_flags(
        parser,
        verbose_help=(
            "Enable detailed sanitization, ligand parameterization, "
            "and water/protonation diagnostics"
        ),
    )
    args = parser.parse_args()

    input_files = resolve_input_files(
        args.input_pdb,
        args.input_directory,
        exclude_suffixes=exclude_structure_suffixes(
            "_processed", "_relaxed", "_docked", "_sampled", "_dissociated"
        ),
    )
    if len(input_files) > 1 and args.output is not None:
        raise ValueError(
            "Cannot specify --output with multiple input files; use --output-directory instead."
        )
    if args.output is not None and windows_to_wsl_path(args.output).lower().endswith(".gz"):
        raise ValueError(
            f"Compressed .gz output paths are not supported (got {args.output!r}); "
            "use .pdb or .cif."
        )
    if args.model < 1:
        raise ValueError(f"--model must be >= 1 (got {args.model}).")
    if args.max_loop_length < 0:
        raise ValueError(f"--max-loop-length must be >= 0 (got {args.max_loop_length}).")
    if not math.isfinite(float(args.ph)) or not (0.0 <= float(args.ph) <= 14.0):
        raise ValueError(f"--pH must be a finite number between 0 and 14 (got {args.ph}).")
    if args.water_chain is not None:
        wc = str(args.water_chain).strip()
        if len(wc) != 1 or wc not in CHAIN_ID_POOL:
            raise ValueError(
                f"--water-chain must be a single character from CHAIN_ID_POOL "
                f"(got {args.water_chain!r})."
            )
    if not math.isfinite(float(args.ionic_strength)) or float(args.ionic_strength) < 0.0:
        raise ValueError(
            f"--ionic-strength must be a finite number >= 0 (got {args.ionic_strength})."
        )
    if args.steps < 0:
        raise ValueError(f"--steps must be >= 0 (got {args.steps}).")
    if args.quench_iter < -1:
        raise ValueError(f"--quench-iter must be >= -1 (got {args.quench_iter}).")
    if args.solvation == "off" and args.hydration == "structural" and args.waters == "exclude":
        raise ValueError(
            "--hydration structural with --solvation off requires --waters keep "
            "(otherwise all input waters are already stripped)."
        )
    if args.solvation == "on":
        if not math.isfinite(float(args.padding)) or float(args.padding) <= 0.0:
            raise ValueError(f"--padding must be a finite number > 0 (got {args.padding}).")
        if not math.isfinite(float(args.solvent_shell)) or float(args.solvent_shell) < 0.0:
            raise ValueError(
                f"--solvent-shell must be a finite number >= 0 (got {args.solvent_shell})."
            )
        if args.hydration != "structural" and float(args.solvent_shell) >= float(args.padding):
            raise ValueError(
                f"--solvent-shell ({args.solvent_shell} nm) must be smaller than "
                f"--padding ({args.padding} nm) so the retained hydration shell does not "
                "cross periodic box images."
            )
        if not math.isfinite(float(args.timestep_fs)) or float(args.timestep_fs) <= 0.0:
            raise ValueError(f"--timestep-fs must be a finite number > 0 (got {args.timestep_fs}).")

    ligand_smiles = parse_ligand_smiles(args.ligand_smiles)
    ligand_params = parse_ligand_params(args.ligand_params, parse_params_fn=parse_rosetta_params)
    keep_het = parse_keep_het(args.whitelist)
    verbose = not args.quiet
    detailed = bool(args.verbose)
    is_batch = len(input_files) > 1

    output_paths = [
        resolve_output_file(
            in_path,
            args.output,
            args.output_directory,
            "_processed",
            output_format=args.output_format,
        )
        for in_path in input_files
    ]
    if len(output_paths) > 1:
        check_unique_output_paths(output_paths)
    out_map = dict(zip(input_files, output_paths, strict=True))

    solvate_kwargs = {
        "padding_nm": args.padding,
        "shell_nm": args.solvent_shell,
        "ionic_strength_molar": args.ionic_strength,
        "equilibration_steps": args.steps,
        "timestep_fs": args.timestep_fs,
        "quench_iterations": args.quench_iter,
        "platform_name": args.platform,
        "strip_waters": args.waters == "exclude",
        "add_h": args.addh == "on",
        "strip_heterogens": args.heterogens == "exclude",
        "strip_glycans": args.glycans == "exclude",
        "replace_nonstandard": args.nonstandards == "replace",
        "ligand_smiles": ligand_smiles,
        "ligand_params": ligand_params,
        "emit_params": args.params == "on",
        "target_model": args.model,
        "strip_buffers": args.buffers == "exclude",
        "keep_het": keep_het,
        "renumber_mode": args.renumber,
        "water_chain_override": args.water_chain,
        "max_loop_length": args.max_loop_length,
        "seed": args.seed,
        "structural_waters": args.hydration == "structural",
        "solvate": args.solvation == "on",
        "ph": args.ph,
        "output_format": args.output_format,
        "verbose": verbose,
        "detailed": detailed,
    }

    if is_batch:
        t_batch = time.perf_counter()
        if verbose:
            print_protocol_banner("PROCESS", batch_count=len(input_files))
        for idx, in_path in enumerate(input_files, start=1):
            if verbose:
                print_section(
                    f"[{idx}/{len(input_files)}] {os.path.basename(in_path)}",
                    leading_blank=(idx > 1),
                )
            solvate_fixed_pose(
                input_pdb=in_path,
                output_pdb=out_map[in_path],
                _in_batch=True,
                **solvate_kwargs,
            )
        if verbose:
            print_section("BATCH SUMMARY")
            print_kv_block(
                [
                    ("Completed", f"{len(input_files)}/{len(input_files)} structures"),
                    ("Elapsed", format_elapsed(time.perf_counter() - t_batch)),
                ]
            )
    else:
        in_path = input_files[0]
        solvate_fixed_pose(
            input_pdb=in_path,
            output_pdb=out_map[in_path],
            _in_batch=False,
            **solvate_kwargs,
        )
    if verbose and input_files:
        print(flush=True)


if __name__ == "__main__":
    main()
