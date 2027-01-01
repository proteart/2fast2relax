from __future__ import annotations

import argparse
import glob
import math
import os
from collections.abc import Callable
from typing import Any

from core.constants import (
    COORDINATE_CONSTRAINT_SCALE,
    DEFAULT_PULL_MODE,
    DEFAULT_RELAX_SCALE,
    DEFAULT_SOLVATE_PH,
    DOCK_TETHER_STDDEV,
    INTERFACE_ANALYSIS_CUTOFF,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_JITTER_SCALE,
    INTERFACE_ROTATION_JITTER,
    INTERFACE_TRANSLATION_JITTER,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
    RELAX_SHELL_DEFAULT_CUTOFF,
    SCORE_DEFAULT_SCOREFXN,
)

STRUCTURE_INPUT_EXTENSIONS = (".pdb", ".ent", ".pdb.gz", ".cif", ".mmcif", ".cif.gz")


def windows_to_wsl_path(path: str) -> str:
    """Strip surrounding quotes and convert a Windows drive path to a WSL /mnt path."""
    path = path.strip("\"'")
    if len(path) >= 3 and path[0].isalpha() and path[1] == ":" and path[2] in ("\\", "/"):
        drive = path[0].lower()
        path = f"/mnt/{drive}" + path[2:].replace("\\", "/")
    return path


def is_cif_path(path: str) -> bool:
    """Return True if path refers to an mmCIF file (.cif, .mmcif, or .gz-compressed)."""
    low = path.lower()
    low = low.removesuffix(".gz")
    return low.endswith((".cif", ".mmcif"))


def infer_output_ext(input_path: str, output_format: str = "auto") -> str:
    """Resolve output extension ('.pdb' or '.cif') from output_format and input_path."""
    fmt = (output_format or "auto").strip().lower()
    if fmt == "cif":
        return ".cif"
    if fmt == "pdb":
        return ".pdb"
    if fmt != "auto":
        raise ValueError(
            f"Invalid output_format={output_format!r}; expected 'auto', 'pdb', or 'cif'."
        )
    return ".cif" if is_cif_path(input_path) else ".pdb"


def input_stem(path: str) -> str:
    """Return basename stem with optional .gz and structure extension stripped."""
    p = path[:-3] if path.lower().endswith(".gz") else path
    return os.path.splitext(os.path.basename(p))[0]


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds into a human-readable string."""
    if seconds < 60.0:
        return f"{seconds:.2f}s"
    mins, secs = divmod(seconds, 60.0)
    if mins < 60.0:
        return f"{int(mins)}m {secs:.2f}s"
    hours, mins = divmod(mins, 60.0)
    return f"{int(hours)}h {int(mins)}m {secs:.2f}s"


def exclude_structure_suffixes(*stems: str) -> tuple[str, ...]:
    """Expand suffix stems like '_relaxed' into structure exclusion tuples."""
    out: list[str] = []
    for s in stems:
        base = s[:-4] if s.lower().endswith((".pdb", ".cif")) else s
        out.extend(
            (f"{base}.pdb", f"{base}.pdb.gz", f"{base}.cif", f"{base}.cif.gz", f"{base}.mmcif")
        )
    return tuple(out)


def parse_chain_group(entries: list[str] | None) -> list[str]:
    """
    Parse chain IDs from comma-separated, space-separated, or compact strings
    (e.g. 'A,B' or 'AB').
    """
    if not entries:
        return []
    chains: list[str] = []
    for entry in entries:
        for token in entry.split(","):
            tok = token.strip()
            if not tok:
                continue
            if len(tok) > 1:
                for ch in tok:
                    if not ch.isspace() and ch not in chains:
                        chains.append(ch)
            elif tok not in chains:
                chains.append(tok)
    if not chains:
        raise ValueError(f"No valid chain IDs parsed from {entries!r}.")
    return chains


def parse_residue_labels(entries: list[str] | None) -> list[str]:
    """Parse PDB residue labels from space- or comma-separated strings (e.g. 'E166,F85')."""
    if not entries:
        return []
    labels: list[str] = []
    for entry in entries:
        for tok in entry.split(","):
            t = tok.strip()
            if t and t not in labels:
                labels.append(t)
    if not labels:
        raise ValueError(f"No valid residue labels parsed from {entries!r}.")
    return labels


def parse_ligand_smiles(entries: list[str] | None) -> dict[str, str]:
    result = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"Invalid --ligand-smiles '{entry}'. Expected format: RESNAME=SMILES")
        resname, smi = entry.split("=", 1)
        res_key = resname.strip().upper()
        smi_val = smi.strip()
        if not res_key or not smi_val:
            raise ValueError(f"Invalid --ligand-smiles '{entry}'. Expected format: RESNAME=SMILES")
        result[res_key] = smi_val
    return result


def parse_ligand_params(
    entries: list[str] | None,
    *,
    parse_params_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, str]:
    result = {}
    for entry in entries or []:
        stripped = entry.strip()
        if "=" in stripped and not os.path.isfile(windows_to_wsl_path(stripped)):
            resname, path = stripped.split("=", 1)
            res_key = resname.strip().upper()
            norm_path = windows_to_wsl_path(path.strip())
            if not res_key:
                raise ValueError(f"Invalid --ligand-params '{entry}'. Expected format: [RES=]PATH")
            if not os.path.isfile(norm_path):
                raise FileNotFoundError(
                    f"Rosetta .params file not found for {res_key}: {norm_path}"
                )
            result[res_key] = norm_path
        else:
            norm_path = windows_to_wsl_path(stripped)
            if not os.path.isfile(norm_path):
                raise FileNotFoundError(f"Rosetta .params file not found: {norm_path}")
            if parse_params_fn is None:
                raise ValueError(
                    f"Cannot infer residue name from bare .params path '{entry}' "
                    "without parse_params_fn; use RES=PATH."
                )
            pdata = parse_params_fn(norm_path)
            result[pdata["name3"]] = norm_path
    return result


def parse_keep_het(entries: list[str] | None) -> set[str]:
    result = set()
    for entry in entries or []:
        for code in entry.split(","):
            if code.strip():
                result.add(code.strip().upper())
    return result


def add_input_pdb_flag(
    parser: argparse.ArgumentParser,
    *,
    help_text: str = (
        "Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; "
        "supports Windows or POSIX/WSL paths)"
    ),
    required: bool = False,
) -> None:
    if required:
        parser.add_argument("input_pdb", help=help_text)
    else:
        parser.add_argument("input_pdb", nargs="?", default=None, help=help_text)


def add_output_flag(
    parser: argparse.ArgumentParser,
    *,
    help_text: str = "Output structure path (.pdb or .cif/.mmcif)",
) -> None:
    parser.add_argument("--output", default=None, help=help_text)


def add_output_format_flag(target: argparse._ActionsContainer) -> None:
    target.add_argument(
        "--output-format",
        choices=("auto", "pdb", "cif"),
        default="auto",
        help=(
            "Output structure format when --output is omitted or in batch/--dump-all mode "
            "(default: auto = match input format)"
        ),
    )


def add_seed_flag(
    target: argparse._ActionsContainer,
    *,
    help_text: str = "Constant random seed for reproducible runs (default: None)",
) -> None:
    target.add_argument("--seed", type=int, default=None, help=help_text)


def add_verbosity_flags(
    target: argparse._ActionsContainer,
    *,
    quiet_help: str = "Suppress terminal output",
    verbose_help: str = (
        "Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs"
    ),
) -> None:
    group = target.add_mutually_exclusive_group()
    group.add_argument("--quiet", action="store_true", help=quiet_help)
    group.add_argument("--verbose", action="store_true", help=verbose_help)


def add_pyrosetta_prep_flags(
    parser: argparse.ArgumentParser,
    *,
    include_pymol: bool = True,
    include_pocket_cutoff: bool = True,
) -> argparse._ArgumentGroup:
    prep = parser.add_argument_group("PyRosetta & pose preparation")
    prep.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of PyRosetta threads (default: 1)",
    )
    add_seed_flag(
        prep,
        help_text="Constant random seed for reproducible relaxation (default: None)",
    )
    prep.add_argument(
        "--extra-flags",
        default="",
        help="Additional raw flags passed to pyrosetta.init()",
    )
    if include_pymol:
        prep.add_argument(
            "--pymol",
            action="store_true",
            help="Stream relaxation frames to PyMOL via PyMOLMover (default: off)",
        )
    prep.add_argument(
        "--waters",
        choices=("structural", "all", "none"),
        default="structural",
        help=(
            "Water handling during pose preparation: 'structural' (keep metal-coordinating "
            "and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all "
            "waters) (default: structural)"
        ),
    )
    prep.add_argument(
        "--score-waters",
        action="store_true",
        help="Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation",
    )
    prep.add_argument(
        "--deprotonation",
        choices=("on", "off"),
        default="on",
        help="Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)",
    )
    if include_pocket_cutoff:
        prep.add_argument(
            "--pocket-cutoff",
            type=float,
            default=POCKET_RESIDUE_DISTANCE_CUTOFF,
            help=(
                "Distance cutoff (Å) around ligands/metals/chromophores for pocket detection "
                f"(default: {POCKET_RESIDUE_DISTANCE_CUTOFF})"
            ),
        )
    return prep


def _parse_scale_or_off(value: str) -> float | None:
    s = str(value).strip().lower()
    if s in ("off", "none"):
        return None
    try:
        v = float(s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected non-negative float or 'off' (got {value!r})."
        ) from exc
    if not math.isfinite(v) or v < 0.0:
        raise argparse.ArgumentTypeError(
            f"Scale must be a finite number >= 0 or 'off' (got {value!r})."
        )
    return v


def add_constraint_scale_flags(target: argparse._ActionsContainer) -> None:
    target.add_argument(
        "--pocket-scale",
        type=_parse_scale_or_off,
        default=POCKET_CONSTRAINT_SCALE,
        help=(
            "Multiplier on pocket flat-bottom coordinate tolerance "
            "(0 = harmonic, 0.5 = half, 2 = 2x wider, "
            f"'off' = disabled; default: {POCKET_CONSTRAINT_SCALE:g})"
        ),
    )
    target.add_argument(
        "--ligand-scale",
        type=_parse_scale_or_off,
        default=LIGAND_CONSTRAINT_SCALE,
        help=(
            "Multiplier on ligand flat-bottom coordinate tolerance "
            "(0 = harmonic, 0.5 = half, 2 = 2x wider, "
            f"'off' = disabled; default: {LIGAND_CONSTRAINT_SCALE:g})"
        ),
    )


def add_minimizer_flags(
    target: argparse._ActionsContainer,
    *,
    torsion_default: int,
    cart_default: int,
    tolerance_default: float = 1e-4,
) -> None:
    target.add_argument(
        "--torsion-iterations",
        type=int,
        default=torsion_default,
        help=f"Max iterations per torsion minimization (default: {torsion_default})",
    )
    target.add_argument(
        "--cartesian-iterations",
        type=int,
        default=cart_default,
        help=f"Max iterations per Cartesian minimization (default: {cart_default})",
    )
    target.add_argument(
        "--tolerance",
        type=float,
        default=tolerance_default,
        help=f"Minimizer convergence tolerance (default: {tolerance_default})",
    )


def validate_relax_scale(relax_scale: int) -> int:
    """Validate that relax_scale is an integer >= 1."""
    if isinstance(relax_scale, bool) or not isinstance(relax_scale, int):
        raise TypeError(f"relax_scale must be an integer >= 1 (got {relax_scale!r}).")
    if relax_scale < 1:
        raise ValueError(f"relax_scale must be >= 1 (got {relax_scale}).")
    return relax_scale


def add_relax_scale_flag(
    target: argparse._ActionsContainer,
    *,
    default_scale: int = DEFAULT_RELAX_SCALE,
) -> None:
    target.add_argument(
        "--relax-scale",
        type=int,
        default=default_scale,
        metavar="N",
        help=(
            "Multiplier for the centralized 4+1 relaxation schedule "
            "(ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; "
            f"default: {default_scale})"
        ),
    )


def add_relax_scope_flag(
    target: argparse._ActionsContainer,
    *,
    choices: tuple[str, ...] = ("local", "full"),
    default: str = "local",
    optional_const: str | None = None,
    help_text: str | None = None,
) -> None:
    kwargs: dict[str, Any] = {
        "choices": choices,
        "default": default,
        "help": help_text or f"Relaxation scope: {', '.join(choices)} (default: {default})",
    }
    if optional_const is not None:
        kwargs["nargs"] = "?"
        kwargs["const"] = optional_const
    target.add_argument("--relax", **kwargs)


def add_smallshear_flag(
    target: argparse._ActionsContainer,
    *,
    help_text: str = (
        "Apply DSSP-scaled Shear/Small backbone moves; pass optional multiplier "
        "(bare flag or 1 = 1x, e.g. --smallshear 0.5 or --smallshear 2; default: 0 = off)"
    ),
    include_constant: bool = True,
) -> None:
    target.add_argument(
        "--smallshear",
        nargs="?",
        const=1.0,
        default=0.0,
        type=float,
        metavar="SCALE",
        help=help_text,
    )
    if include_constant:
        target.add_argument(
            "--smallshear-constant",
            action="store_true",
            help=(
                "Keep --smallshear move amplitudes constant across all cycles "
                "(works both with and without fa_rep ramping)"
            ),
        )


def add_interface_definition_flags(
    target: argparse._ActionsContainer,
    *,
    cutoff_default: float = INTERFACE_ANALYSIS_CUTOFF,
    include_cutoff: bool = True,
) -> None:
    target.add_argument(
        "--group-a",
        nargs="+",
        default=None,
        metavar="CHAINS",
        help=(
            "Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; "
            "auto-inferred for 2-chain poses)"
        ),
    )
    target.add_argument(
        "--group-b",
        nargs="+",
        default=None,
        metavar="CHAINS",
        help=(
            "Partner B chain IDs (e.g. --group-b E,F or --group-b EF; "
            "auto-inferred for 2-chain poses)"
        ),
    )
    if include_cutoff:
        target.add_argument(
            "--interface-cutoff",
            type=float,
            default=cutoff_default,
            help=f"Heavy-atom interface detection cutoff in Å (default: {cutoff_default})",
        )


def add_interface_jitter_flags(
    target: argparse._ActionsContainer,
    *,
    trans_default: float = INTERFACE_TRANSLATION_JITTER,
    rot_default: float = INTERFACE_ROTATION_JITTER,
    scale_default: float = INTERFACE_JITTER_SCALE,
) -> None:
    target.add_argument(
        "--translation-jitter",
        type=float,
        default=trans_default,
        help=f"Max rigid-body translation jitter in Å (default: {trans_default})",
    )
    target.add_argument(
        "--rotation-jitter",
        type=float,
        default=rot_default,
        help=f"Max rigid-body rotation jitter in degrees (default: {rot_default})",
    )
    target.add_argument(
        "--jitter-scale",
        type=float,
        default=scale_default,
        help=(
            "Multiplier applied to translation and rotation jitter amplitudes, "
            f"e.g. 0 to disable, 0.5 to halve, or 2 to double (default: {scale_default:g})"
        ),
    )


def add_tether_flags(
    target: argparse._ActionsContainer,
    *,
    stddev_default: float = DOCK_TETHER_STDDEV,
) -> None:
    target.add_argument(
        "--tether",
        nargs="+",
        default=None,
        metavar="RES",
        help=(
            "Hotspot residue labels on Partner A (e.g. --tether E166 E144 F85 or E166,E144,F85) "
            "forming a patch whose outward normal guides Partner B"
        ),
    )
    target.add_argument(
        "--tether-offset",
        type=float,
        default=None,
        help=(
            "Partner B COM hover distance (Å) along the outward hotspot patch normal "
            "(default: auto from Partner B Rg)"
        ),
    )
    target.add_argument(
        "--tether-stddev",
        type=float,
        default=stddev_default,
        help=f"Harmonic tether stddev (Å) for hotspot patch guidance (default: {stddev_default:g})",
    )


def add_io_directory_flags(
    target: argparse._ActionsContainer,
    *,
    include_output_dir: bool = True,
) -> None:
    target.add_argument(
        "--input-directory",
        default=None,
        metavar="DIR",
        help="Batch-process all structure files in this directory instead of a single input_pdb",
    )
    if include_output_dir:
        target.add_argument(
            "--output-directory",
            default=None,
            metavar="DIR",
            help="Directory to write output structure files (created if missing)",
        )


def add_export_flags(
    target: argparse._ActionsContainer,
    *,
    csv_help: str = "Export tabular summary/results to a CSV file",
    json_help: str = "Export full structured results to a JSON file",
) -> None:
    """Register optional --output-csv and --output-json export flags."""
    target.add_argument(
        "--output-csv",
        default=None,
        metavar="PATH",
        help=csv_help,
    )
    target.add_argument(
        "--output-json",
        default=None,
        metavar="PATH",
        help=json_help,
    )


def add_dump_all_flag(
    target: argparse._ActionsContainer,
    *,
    help_text: str = (
        "Dump all generated poses in the input structure directory "
        "(excludes 250 Å separated reference poses)"
    ),
) -> None:
    target.add_argument("--dump-all", action="store_true", help=help_text)


def add_constraint_control_flags(
    target: argparse._ActionsContainer,
    *,
    include_interface: bool = True,
    include_metal: bool = True,
    include_basepair: bool = True,
) -> None:
    target.add_argument(
        "--coordinate-scale",
        type=_parse_scale_or_off,
        default=COORDINATE_CONSTRAINT_SCALE,
        help=(
            "Multiplier on coordinate flat-bottom tolerance "
            "(0 = harmonic, 0.5 = half, 2 = 2x wider, "
            f"'off' = disabled; default: {COORDINATE_CONSTRAINT_SCALE:g})"
        ),
    )
    if include_interface:
        target.add_argument(
            "--interface-scale",
            type=_parse_scale_or_off,
            default=INTERFACE_CONSTRAINT_SCALE,
            help=(
                "Multiplier on interface flat-bottom tolerance "
                "(0 = harmonic, 0.5 = half, 2 = 2x wider, "
                f"'off' = disabled; default: {INTERFACE_CONSTRAINT_SCALE:g})"
            ),
        )
    if include_metal:
        target.add_argument(
            "--metal-constraint",
            choices=("on", "off"),
            default="on",
            help="Enable or disable metal coordination constraints (default: on)",
        )
    if include_basepair:
        target.add_argument(
            "--basepair-constraint",
            choices=("on", "off"),
            default="on",
            help="Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)",
        )


def add_mobility_flags(
    target: argparse._ActionsContainer,
    *,
    include_relax_shell: bool = True,
    include_dof_modes: bool = True,
    include_fixed_residues: bool = True,
) -> None:
    target.add_argument(
        "--mobile-residues",
        nargs="+",
        default=None,
        metavar="RES",
        help=(
            "Restrict mobility to specific PDB residues/ranges, chains, or classes "
            "(protein, ligand, metal, water, nucleic, dna, rna; "
            "e.g. --mobile-residues E166,F85 ligand)"
        ),
    )
    if include_fixed_residues:
        target.add_argument(
            "--fixed-residues",
            nargs="+",
            default=None,
            metavar="RES",
            help=(
                "Freeze specific PDB residues/ranges, chains, or classes "
                "(protein, ligand, metal, water, nucleic, dna, rna; "
                "e.g. --fixed-residues ligand metal A:10-25)"
            ),
        )
    if include_relax_shell:
        target.add_argument(
            "--shell-cutoff",
            nargs="?",
            const=RELAX_SHELL_DEFAULT_CUTOFF,
            default=None,
            type=float,
            metavar="Å",
            help=(
                "Activate local-shell relaxation within cutoff (Å) of "
                "--mobile-residues / target sites "
                f"(bare flag = {RELAX_SHELL_DEFAULT_CUTOFF:g} Å)"
            ),
        )
    if include_dof_modes:
        target.add_argument(
            "--dof",
            choices=("all", "sidechain", "backbone"),
            default="all",
            help="Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)",
        )


def add_scorefunction_flag(
    target: argparse._ActionsContainer,
    *,
    default_scorefxn: str = SCORE_DEFAULT_SCOREFXN,
    help_text: str | None = None,
) -> None:
    target.add_argument(
        "--scorefunction",
        default=default_scorefxn,
        help=help_text or f"Rosetta scorefunction name (default: {default_scorefxn})",
    )


def add_execution_mode_flags(target: argparse._ActionsContainer) -> None:
    choices = ("full", "pack", "minimize", "torsion", "cartesian")
    target.add_argument(
        "--mode",
        choices=choices,
        default="full",
        help=f"Execution mode: {', '.join(choices)} (default: full)",
    )


def add_pull_mode_flag(target: argparse._ActionsContainer) -> None:
    target.add_argument(
        "--pull-mode",
        choices=("svd", "com"),
        default=DEFAULT_PULL_MODE,
        help=(
            "Partner separation axis: 'svd' (interface plane normal with COM fallback) or "
            f"'com' (whole-partner COM-to-COM vector) (default: {DEFAULT_PULL_MODE})"
        ),
    )


def add_reference_flag(target: argparse._ActionsContainer) -> None:
    target.add_argument(
        "--reference",
        default=None,
        choices=["initial", "current"],
        help=(
            "Coordinate constraint reference pose: 'initial' (alpha=1) or "
            "'current' (alpha=0) (default: sinusoidal initial->current morphing)"
        ),
    )


def add_ph_flag(target: argparse._ActionsContainer) -> None:
    target.add_argument(
        "--pH",
        dest="ph",
        type=float,
        default=DEFAULT_SOLVATE_PH,
        help=f"Target pH for OpenMM hydrogen addition (default: {DEFAULT_SOLVATE_PH:g})",
    )


def resolve_input_files(
    input_pdb: str | None,
    input_directory: str | None,
    *,
    extensions: tuple[str, ...] = STRUCTURE_INPUT_EXTENSIONS,
    exclude_suffixes: tuple[str, ...] = (),
) -> list[str]:
    if input_pdb and input_directory:
        raise ValueError("Specify either a positional input_pdb or --input-directory, not both.")
    if not input_pdb and not input_directory:
        raise ValueError("Provide an input_pdb path or --input-directory.")
    if input_pdb:
        norm_path = windows_to_wsl_path(input_pdb)
        if not os.path.isfile(norm_path):
            raise FileNotFoundError(f"Input structure not found: {norm_path}")
        return [norm_path]
    if input_directory is None:
        raise ValueError("Provide an input_pdb path or --input-directory.")
    dir_path = windows_to_wsl_path(input_directory)
    if not os.path.isdir(dir_path):
        raise FileNotFoundError(f"Input directory not found: {dir_path}")

    ext_lower = tuple(e.lower() for e in extensions)
    excl_lower = tuple(s.lower() for s in exclude_suffixes)
    files = []
    for entry in sorted(glob.glob(os.path.join(glob.escape(dir_path), "*"))):
        if not os.path.isfile(entry):
            continue
        low = entry.lower()
        if low.endswith(ext_lower) and not low.endswith(excl_lower):
            files.append(entry)
    if not files:
        raise FileNotFoundError(f"No matching input files ({extensions}) found in {dir_path}")
    return files


def resolve_output_file(
    input_path: str,
    output_arg: str | None,
    output_directory: str | None,
    default_suffix: str,
    *,
    output_format: str = "auto",
) -> str:
    if output_arg is not None:
        out_path = windows_to_wsl_path(output_arg)
        if out_path.lower().endswith(".gz"):
            raise ValueError(
                f"Compressed .gz output paths are not supported (got {out_path!r}); "
                "use .pdb or .cif."
            )
        if output_directory is not None and not os.path.isabs(out_path):
            out_dir = windows_to_wsl_path(output_directory)
            os.makedirs(out_dir, exist_ok=True)
            return os.path.join(out_dir, out_path)
        return out_path

    ext = infer_output_ext(input_path, output_format)
    suffix_stem, suffix_ext = os.path.splitext(default_suffix)
    eff_suffix = (
        suffix_stem + ext
        if suffix_ext.lower() in (".pdb", ".cif", ".mmcif")
        else default_suffix + ext
    )

    stem = input_path[:-3] if input_path.lower().endswith(".gz") else input_path
    base = os.path.splitext(os.path.basename(stem))[0] + eff_suffix
    if output_directory is not None:
        out_dir = windows_to_wsl_path(output_directory)
        os.makedirs(out_dir, exist_ok=True)
        return os.path.join(out_dir, base)
    return os.path.splitext(stem)[0] + eff_suffix


def check_unique_output_paths(paths: list[str]) -> None:
    """Reject duplicate resolved output paths across a batch before starting work."""
    seen: dict[str, str] = {}
    duplicates: list[str] = []
    for p in paths:
        key = os.path.normcase(os.path.abspath(p))
        if key in seen:
            if p not in duplicates:
                duplicates.append(p)
        else:
            seen[key] = p
    if duplicates:
        raise ValueError(
            f"Batch output path collision detected: {', '.join(duplicates)}. "
            "Rename colliding input files (e.g. foo.pdb and foo.pdb.gz) or process them separately."
        )


def extract_prepare_kwargs(args: argparse.Namespace) -> dict:
    waters = str(getattr(args, "waters", "structural")).strip().lower()
    if waters not in ("structural", "all", "none"):
        raise ValueError(f"Invalid --waters {waters!r}; expected 'structural', 'all', or 'none'.")
    score_waters = bool(getattr(args, "score_waters", False))
    if waters == "none" and score_waters:
        raise ValueError("Cannot specify --waters none with --score-waters.")
    quiet = bool(getattr(args, "quiet", False))
    detailed = bool(getattr(args, "verbose", False))
    if quiet and detailed:
        raise ValueError("Cannot specify both --quiet and --verbose.")
    threads = int(args.threads)
    if threads < 1:
        raise ValueError(f"--threads must be >= 1 (got {args.threads}).")
    pocket_cutoff = float(getattr(args, "pocket_cutoff", POCKET_RESIDUE_DISTANCE_CUTOFF))
    if not math.isfinite(pocket_cutoff) or pocket_cutoff < 0.0:
        raise ValueError(f"--pocket-cutoff must be a finite number >= 0 (got {pocket_cutoff}).")
    deprot = str(getattr(args, "deprotonation", "on")).strip().lower()
    if deprot not in ("on", "off"):
        raise ValueError(f"Invalid --deprotonation {deprot!r}; expected 'on' or 'off'.")
    return {
        "threads": threads,
        "seed": args.seed,
        "extra_flags": args.extra_flags,
        "use_pymol": bool(getattr(args, "pymol", False)),
        "waters": waters,
        "score_waters": score_waters,
        "deprotonate_coordinating": deprot == "on",
        "pocket_cutoff": pocket_cutoff,
        "scorefxn_name": getattr(args, "scorefunction", SCORE_DEFAULT_SCOREFXN),
        "verbose": not quiet,
        "detailed": detailed,
    }


def extract_constraint_kwargs(args: argparse.Namespace) -> dict:
    coord_scale = getattr(args, "coordinate_scale", COORDINATE_CONSTRAINT_SCALE)
    iface_scale = getattr(args, "interface_scale", INTERFACE_CONSTRAINT_SCALE)
    pocket_scale = getattr(args, "pocket_scale", POCKET_CONSTRAINT_SCALE)
    ligand_scale = getattr(args, "ligand_scale", LIGAND_CONSTRAINT_SCALE)
    for flag, val in (
        ("--coordinate-scale", coord_scale),
        ("--interface-scale", iface_scale),
        ("--pocket-scale", pocket_scale),
        ("--ligand-scale", ligand_scale),
    ):
        if val is not None and (not math.isfinite(float(val)) or float(val) < 0.0):
            raise ValueError(f"{flag} must be a finite number >= 0 or 'off' (got {val}).")
    return {
        "add_coordinate": coord_scale is not None,
        "coordinate_scale": float(coord_scale) if coord_scale is not None else None,
        "add_interface": iface_scale is not None,
        "interface_scale": float(iface_scale) if iface_scale is not None else None,
        "scale_pocket": float(pocket_scale) if pocket_scale is not None else None,
        "scale_ligand": float(ligand_scale) if ligand_scale is not None else None,
        "add_metal": getattr(args, "metal_constraint", "on") == "on",
        "add_basepair": getattr(args, "basepair_constraint", "on") == "on",
    }


def resolve_execution_flags(
    *,
    pack_only: bool = False,
    min_only: bool = False,
    torsion_only: bool = False,
    cartesian_only: bool = False,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    smallshear: float = 0.0,
) -> tuple[bool, bool, bool]:
    """
    Validate execution-mode / DOF combinations and resolve
    (do_pack, do_torsion, do_cartesian).
    """
    if sidechain_only and backbone_only:
        raise ValueError("Cannot specify both --dof sidechain and --dof backbone.")
    if pack_only and min_only:
        raise ValueError("Cannot combine --mode pack with --mode minimize.")
    if pack_only and (torsion_only or cartesian_only):
        raise ValueError("Cannot combine --mode pack with --mode torsion or --mode cartesian.")
    if pack_only and backbone_only:
        raise ValueError("Cannot combine --mode pack with --dof backbone.")
    smallshear_f = float(smallshear)
    if not math.isfinite(smallshear_f) or smallshear_f < 0.0:
        raise ValueError(f"--smallshear must be a finite number >= 0 (got {smallshear}).")
    if pack_only and smallshear_f > 0.0:
        raise ValueError("Cannot combine --mode pack with --smallshear.")
    if sidechain_only and smallshear_f > 0.0:
        raise ValueError("Cannot combine --dof sidechain with --smallshear.")
    if torsion_only and cartesian_only:
        raise ValueError("Cannot combine --mode torsion with --mode cartesian.")

    eff_do_pack = (not min_only) and (not backbone_only) if do_pack is None else bool(do_pack)
    eff_do_torsion = (
        (not pack_only) and (not cartesian_only) if do_torsion is None else bool(do_torsion)
    )
    eff_do_cartesian = (
        (not pack_only) and (not torsion_only) if do_cartesian is None else bool(do_cartesian)
    )
    return eff_do_pack, eff_do_torsion, eff_do_cartesian


def extract_protocol_mode(args: argparse.Namespace) -> dict:
    mode = getattr(args, "mode", "full")
    dof = getattr(args, "dof", "all")

    pack_only = mode == "pack"
    min_only = mode == "minimize"
    torsion_only = mode == "torsion"
    cartesian_only = mode == "cartesian"
    sidechain_only = dof == "sidechain"
    backbone_only = dof == "backbone"
    smallshear_val = float(getattr(args, "smallshear", 0.0) or 0.0)

    do_pack, do_torsion, do_cartesian = resolve_execution_flags(
        pack_only=pack_only,
        min_only=min_only,
        torsion_only=torsion_only,
        cartesian_only=cartesian_only,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        smallshear=smallshear_val,
    )
    return {
        "pack_only": pack_only,
        "min_only": min_only,
        "torsion_only": torsion_only,
        "cartesian_only": cartesian_only,
        "sidechain_only": sidechain_only,
        "backbone_only": backbone_only,
        "do_pack": do_pack,
        "do_torsion": do_torsion,
        "do_cartesian": do_cartesian,
    }


def normalize_prepare_kwargs(prepare_kwargs: dict | None) -> dict:
    prep_kw = dict(prepare_kwargs or {})
    waters = str(prep_kw.get("waters", "structural")).strip().lower()
    if waters not in ("structural", "all", "none"):
        raise ValueError(f"Invalid waters={waters!r}; expected 'structural', 'all', or 'none'.")
    if waters == "none" and prep_kw.get("score_waters", False):
        raise ValueError("Cannot specify waters='none' with score_waters=True.")
    prep_kw["waters"] = waters
    return prep_kw


def validate_finite_float(
    value: float,
    label: str,
    *,
    allow_zero: bool = False,
) -> float:
    """Validate that a numeric argument is finite and > 0 (or >= 0 when allow_zero=True)."""
    val = float(value)
    if allow_zero:
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{label} must be >= 0 and finite (got {value}).")
    else:
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label} must be > 0 and finite (got {value}).")
    return val


def validate_shell_cutoff(
    value: float | None,
    *,
    allow_zero: bool = False,
) -> float | None:
    """Validate optional --shell-cutoff (finite > 0 by default, or >= 0 for score)."""
    if value is None:
        return None
    return validate_finite_float(value, "--shell-cutoff", allow_zero=allow_zero)


def validate_positive_int(
    value: int,
    label: str,
    *,
    minimum: int = 1,
) -> int:
    """Validate that an integer argument is >= minimum."""
    val = int(value)
    if val < minimum:
        raise ValueError(f"{label} must be >= {minimum} (got {value}).")
    return val


def validate_relax_cli_args(args: argparse.Namespace) -> None:
    """Validate common numeric CLI arguments across PyRosetta protocol scripts."""
    shell_cutoff = getattr(args, "shell_cutoff", None)
    if shell_cutoff is not None and not math.isfinite(float(shell_cutoff)):
        raise ValueError(f"--shell-cutoff must be a finite number (got {shell_cutoff}).")

    interface_cutoff = getattr(args, "interface_cutoff", None)
    if interface_cutoff is not None:
        validate_finite_float(interface_cutoff, "--interface-cutoff", allow_zero=False)

    relax_scale = getattr(args, "relax_scale", None)
    if relax_scale is not None:
        validate_relax_scale(relax_scale)

    torsion_iters = getattr(args, "torsion_iterations", None)
    cart_iters = getattr(args, "cartesian_iterations", None)
    if (torsion_iters is not None and int(torsion_iters) < 0) or (
        cart_iters is not None and int(cart_iters) < 0
    ):
        raise ValueError("--torsion-iterations and --cartesian-iterations must be >= 0.")

    tolerance = getattr(args, "tolerance", None)
    if tolerance is not None:
        validate_finite_float(tolerance, "--tolerance", allow_zero=True)

    top = getattr(args, "top", None)
    if top is not None:
        validate_positive_int(top, "--top", minimum=0)

    min_ddg = getattr(args, "min_ddg", None)
    if min_ddg is not None:
        validate_finite_float(min_ddg, "--min-ddg", allow_zero=True)

    tether_stddev = getattr(args, "tether_stddev", None)
    if tether_stddev is not None:
        validate_finite_float(tether_stddev, "--tether-stddev", allow_zero=False)

    tether_offset = getattr(args, "tether_offset", None)
    if tether_offset is not None:
        validate_finite_float(tether_offset, "--tether-offset", allow_zero=False)

    clones = getattr(args, "clones", None)
    if clones is not None:
        validate_positive_int(clones, "--clones", minimum=1)

    translation_jitter = getattr(args, "translation_jitter", None)
    if translation_jitter is not None:
        validate_finite_float(translation_jitter, "--translation-jitter", allow_zero=True)

    rotation_jitter = getattr(args, "rotation_jitter", None)
    if rotation_jitter is not None:
        validate_finite_float(rotation_jitter, "--rotation-jitter", allow_zero=True)

    jitter_scale = getattr(args, "jitter_scale", None)
    if jitter_scale is not None:
        validate_finite_float(jitter_scale, "--jitter-scale", allow_zero=True)

    separation = getattr(args, "separation", None)
    if separation is not None:
        validate_finite_float(separation, "--separation", allow_zero=False)

    distance_scale = getattr(args, "distance_scale", None)
    if distance_scale is not None:
        validate_finite_float(distance_scale, "--distance-scale", allow_zero=False)

    distances = getattr(args, "distances", None)
    if distances is not None:
        dist_vals = [float(d) for d in distances]
        if any(not math.isfinite(d) or d < 0.0 for d in dist_vals):
            raise ValueError(f"--distances must be finite numbers >= 0 (got {dist_vals}).")
        if not any(d > 0.0 for d in dist_vals):
            raise ValueError("Provide at least one positive separation distance in --distances.")


def validate_interface_jitter_args(
    *,
    num_clones: int,
    jitter_scale: float,
    translation_jitter: float,
    rotation_jitter: float,
    shell_cutoff: float | None = None,
) -> tuple[int, float, float, float | None]:
    """Validate common interface sampling/docking clone, jitter, and shell-cutoff parameters."""
    eff_clones = validate_positive_int(num_clones, "num_clones")
    j_scale = validate_finite_float(jitter_scale, "jitter_scale", allow_zero=True)
    eff_trans = validate_finite_float(translation_jitter, "translation_jitter", allow_zero=True)
    eff_rot = validate_finite_float(rotation_jitter, "rotation_jitter", allow_zero=True)
    eff_shell = validate_shell_cutoff(shell_cutoff) if shell_cutoff is not None else None
    return eff_clones, eff_trans * j_scale, eff_rot * j_scale, eff_shell


def add_interface_protocol_relax_flags(
    group: argparse._ArgumentGroup,
    *,
    torsion_default: int,
    cart_default: int,
    tolerance_default: float,
    smallshear_help: str,
    relax_scope_help: str,
) -> None:
    """Register the shared relaxation/mobility/mode CLI flags for interface protocols."""
    add_relax_scale_flag(group)
    add_minimizer_flags(
        group,
        torsion_default=torsion_default,
        cart_default=cart_default,
        tolerance_default=tolerance_default,
    )
    add_reference_flag(group)
    add_mobility_flags(group)
    add_scorefunction_flag(group)
    add_execution_mode_flags(group)
    add_smallshear_flag(group, help_text=smallshear_help, include_constant=False)
    add_relax_scope_flag(
        group,
        choices=("local", "full"),
        default="local",
        help_text=relax_scope_help,
    )
