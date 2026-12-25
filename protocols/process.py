from __future__ import annotations

import argparse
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
from prep.params import (
    fetch_ccd_template_mol,
    generate_rosetta_params,
    parse_rosetta_params,
    register_unknown_ligands,
)
from prep.reformat import (
    consolidate_and_renumber_waters,
    prepare_cleaned_solute,
    sanitize_raw_pdb,
    standardize_solute_topology,
)
from prep.solvate import (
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
        "--keep-buffers",
        action="store_true",
        help=(
            "Do not strip crystallization buffers/salts/cryoprotectants (SO4, GOL, EDO, PEG, etc.)"
        ),
    )
    parser.add_argument(
        "--strip-glycans",
        action="store_true",
        help="Strip common carbohydrate/glycan residues (NAG, MAN, BMA, FUC, etc.)",
    )
    parser.add_argument(
        "--keep-heterogens",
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
        "--no-solvation",
        action="store_true",
        help=(
            "Skip OpenMM solvation and equilibration "
            "(clean, parameterize, protonate, and standardize only)"
        ),
    )
    parser.add_argument(
        "--structural-waters",
        action="store_true",
        help=(
            "Prune to metal-coordinating (<=2.8 Å) and >=2-residue polar-bridging "
            "(<=3.4 Å) waters matching 2fast2relax-relax"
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
        "--keep-waters",
        action="store_true",
        help="Keep pre-existing input waters instead of stripping HOH",
    )
    parser.add_argument("--no-addh", action="store_true", help="Skip adding hydrogens at target pH")
    parser.add_argument(
        "--strip-heterogens",
        action="store_true",
        help="Strip non-standard ligands instead of parameterizing them",
    )
    parser.add_argument(
        "--keep-nonstandard",
        action="store_true",
        help="Do not replace non-standard polymer residues (e.g. MSE->MET)",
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
        "--no-emit-params",
        action="store_true",
        help="Skip writing Rosetta .params files alongside the solvated PDB",
    )
    add_verbosity_flags(parser)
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
    if args.model < 1:
        raise ValueError(f"--model must be >= 1 (got {args.model}).")
    if args.max_loop_length < 0:
        raise ValueError(f"--max-loop-length must be >= 0 (got {args.max_loop_length}).")
    if args.ionic_strength < 0.0:
        raise ValueError(f"--ionic-strength must be >= 0 (got {args.ionic_strength}).")
    if args.steps < 0:
        raise ValueError(f"--steps must be >= 0 (got {args.steps}).")
    if args.quench_iter < -1:
        raise ValueError(f"--quench-iter must be >= -1 (got {args.quench_iter}).")

    ligand_smiles = parse_ligand_smiles(args.ligand_smiles)
    ligand_params = parse_ligand_params(args.ligand_params)
    keep_het = parse_keep_het(args.keep_heterogens)
    verbose = not args.quiet
    detailed = bool(args.verbose)
    is_batch = len(input_files) > 1

    if is_batch:
        t_batch = time.perf_counter()
        if verbose:
            print_protocol_banner("PROCESS", batch_count=len(input_files))
        for idx, in_path in enumerate(input_files, start=1):
            if verbose:
                print_section(f"[{idx}/{len(input_files)}] {os.path.basename(in_path)}")
            out_path = resolve_output_file(
                in_path,
                args.output,
                args.output_directory,
                "_processed",
                output_format=args.output_format,
            )
            solvate_fixed_pose(
                input_pdb=in_path,
                output_pdb=out_path,
                padding_nm=args.padding,
                shell_nm=args.solvent_shell,
                ionic_strength_molar=args.ionic_strength,
                equilibration_steps=args.steps,
                timestep_fs=args.timestep_fs,
                quench_iterations=args.quench_iter,
                platform_name=args.platform,
                strip_waters=not args.keep_waters,
                add_h=not args.no_addh,
                strip_heterogens=args.strip_heterogens,
                strip_glycans=args.strip_glycans,
                replace_nonstandard=not args.keep_nonstandard,
                ligand_smiles=ligand_smiles,
                ligand_params=ligand_params,
                emit_params=not args.no_emit_params,
                target_model=args.model,
                strip_buffers=not args.keep_buffers,
                keep_het=keep_het,
                renumber_mode=args.renumber,
                water_chain_override=args.water_chain,
                max_loop_length=args.max_loop_length,
                seed=args.seed,
                structural_waters=args.structural_waters,
                solvate=not args.no_solvation,
                ph=args.ph,
                output_format=args.output_format,
                verbose=verbose,
                detailed=detailed,
                _in_batch=True,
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
        out_path = resolve_output_file(
            in_path,
            args.output,
            args.output_directory,
            "_processed",
            output_format=args.output_format,
        )
        solvate_fixed_pose(
            input_pdb=in_path,
            output_pdb=out_path,
            padding_nm=args.padding,
            shell_nm=args.solvent_shell,
            ionic_strength_molar=args.ionic_strength,
            equilibration_steps=args.steps,
            timestep_fs=args.timestep_fs,
            quench_iterations=args.quench_iter,
            platform_name=args.platform,
            strip_waters=not args.keep_waters,
            add_h=not args.no_addh,
            strip_heterogens=args.strip_heterogens,
            strip_glycans=args.strip_glycans,
            replace_nonstandard=not args.keep_nonstandard,
            ligand_smiles=ligand_smiles,
            ligand_params=ligand_params,
            emit_params=not args.no_emit_params,
            target_model=args.model,
            strip_buffers=not args.keep_buffers,
            keep_het=keep_het,
            renumber_mode=args.renumber,
            water_chain_override=args.water_chain,
            max_loop_length=args.max_loop_length,
            seed=args.seed,
            structural_waters=args.structural_waters,
            solvate=not args.no_solvation,
            ph=args.ph,
            output_format=args.output_format,
            verbose=verbose,
            detailed=detailed,
            _in_batch=False,
        )


if __name__ == "__main__":
    main()
