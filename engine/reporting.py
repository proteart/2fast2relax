from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from typing import TYPE_CHECKING

from core.console import (
    format_table as format_table,
)
from core.console import (
    pluralize,
    print_kv_block,
    print_section,
)
from core.constants import (
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_MINIMIZER_TOLERANCE,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    DDG_MIN_ABS_THRESHOLD,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
    POCKET_RESIDUE_DISTANCE_CUTOFF,
)
from engine.primitives import _residue_display_label, is_chromophore, is_water

if TYPE_CHECKING:
    from pyrosetta.rosetta.core.pose import Pose


def _format_chain_label(chains: object) -> str:
    """Format a chain ID or sequence of chain IDs without Python list repr brackets."""
    if isinstance(chains, (list, tuple)):
        return ",".join(str(c) for c in chains)
    return str(chains)


def format_scorefunction_label(scorefxn_name: str, *, score_waters: bool = False) -> str:
    """Format scorefunction display label without altering raw export metadata."""
    return f"{scorefxn_name} (with waters)" if score_waters else scorefxn_name


def format_jitter_line(translation: float, rotation: float, scale: float = 1.0) -> str:
    """Format rigid-body jitter amplitude (or `jitter = off` when zeroed)."""
    eff_trans = float(translation) * float(scale)
    eff_rot = float(rotation) * float(scale)
    if eff_trans == 0.0 and eff_rot == 0.0:
        return "jitter = off"
    scale_tag = (
        f" (scale = {float(scale):g})"
        if not math.isclose(float(scale), 1.0, rel_tol=0.0, abs_tol=1e-9)
        else ""
    )
    return f"jitter = {eff_trans:g} Å / {eff_rot:g}°{scale_tag}"


def format_mobility_summary(
    mobile_residues: Iterable[str] | str | None = None,
    fixed_residues: Iterable[str] | str | None = None,
    shell_cutoff: float | None = None,
    *,
    default_scope: str | None = None,
) -> str | None:
    """Format mobility selection (`mobile`, `fixed`, `shell`, or `default_scope`) into stacked lines."""
    mob: list[str] = []
    if mobile_residues:
        mob = (
            [mobile_residues]
            if isinstance(mobile_residues, str)
            else [str(x) for x in mobile_residues]
        )
    fix: list[str] = []
    if fixed_residues:
        fix = (
            [fixed_residues]
            if isinstance(fixed_residues, str)
            else [str(x) for x in fixed_residues]
        )
    parts: list[str] = []
    if mob:
        parts.append(f"mobile = {', '.join(mob)}")
    if not mob and shell_cutoff is None and default_scope:
        parts.append(default_scope)
    if fix:
        parts.append(f"fixed = {', '.join(fix)}")
    if shell_cutoff is not None:
        parts.append(f"shell <= {float(shell_cutoff):g} Å")
    return "\n".join(parts) if parts else None


def _format_scale_override(scale: float | None, default_scale: float) -> str | None:
    """Return `off`, `harmonic`, `<X:g>x`, or `None` when matching default_scale."""
    if scale is None:
        return "off"
    val = float(scale)
    if val == 0.0:
        return "harmonic"
    if not math.isclose(val, default_scale, rel_tol=0.0, abs_tol=1e-9):
        return f"{val:g}x"
    return None


def format_restraint_overrides(constraint_config: object | None) -> str | None:
    """Return newline-stacked restraint overrides, or None when all settings match defaults."""
    if constraint_config is None:
        return None

    def _get(key: str, default: object) -> object:
        if isinstance(constraint_config, dict):
            return constraint_config.get(key, default)
        return getattr(constraint_config, key, default)

    parts: list[str] = []

    add_coord = bool(_get("add_coordinate", True))
    coord_scale = _get("coordinate_scale", COORDINATE_CONSTRAINT_SCALE)
    coord_tol = _get("coord_tolerance", COORDINATE_CONSTRAINT_TOLERANCE)
    if not add_coord or coord_scale is None:
        parts.append("coordinate = off")
    else:
        scale_lbl = _format_scale_override(float(coord_scale), COORDINATE_CONSTRAINT_SCALE)
        tol_diff = coord_tol is not None and not math.isclose(
            float(coord_tol), COORDINATE_CONSTRAINT_TOLERANCE, rel_tol=0.0, abs_tol=1e-9
        )
        if scale_lbl is not None and tol_diff:
            parts.append(f"coordinate = {scale_lbl} (tol = {float(coord_tol):g} Å)")
        elif scale_lbl is not None:
            parts.append(f"coordinate = {scale_lbl}")
        elif tol_diff:
            parts.append(f"coordinate = 1x (tol = {float(coord_tol):g} Å)")

    add_iface = bool(_get("add_interface", True))
    iface_scale = _get("interface_scale", INTERFACE_CONSTRAINT_SCALE)
    iface_tol = _get("interface_tolerance", INTERFACE_DISTANCE_TOLERANCE)
    if not add_iface or iface_scale is None:
        parts.append("interface = off")
    else:
        scale_lbl = _format_scale_override(float(iface_scale), INTERFACE_CONSTRAINT_SCALE)
        tol_diff = iface_tol is not None and not math.isclose(
            float(iface_tol), INTERFACE_DISTANCE_TOLERANCE, rel_tol=0.0, abs_tol=1e-9
        )
        if scale_lbl is not None and tol_diff:
            parts.append(f"interface = {scale_lbl} (tol = {float(iface_tol):g} Å)")
        elif scale_lbl is not None:
            parts.append(f"interface = {scale_lbl}")
        elif tol_diff:
            parts.append(f"interface = 1x (tol = {float(iface_tol):g} Å)")

    pocket_lbl = _format_scale_override(
        _get("scale_pocket", POCKET_CONSTRAINT_SCALE),  # type: ignore[arg-type]
        POCKET_CONSTRAINT_SCALE,
    )
    if pocket_lbl is not None:
        parts.append(f"pocket = {pocket_lbl}")

    ligand_lbl = _format_scale_override(
        _get("scale_ligand", LIGAND_CONSTRAINT_SCALE),  # type: ignore[arg-type]
        LIGAND_CONSTRAINT_SCALE,
    )
    if ligand_lbl is not None:
        parts.append(f"ligand = {ligand_lbl}")

    if not bool(_get("add_metal", True)):
        parts.append("metal = off")
    if not bool(_get("add_basepair", True)):
        parts.append("basepair = off")

    return "\n".join(parts) if parts else None


def format_relax_schedule_lines(
    *,
    leading_lines: Iterable[str] = (),
    num_cycles: int | None = None,
    relax_scale: int | None = None,
    pack_only: bool = False,
    min_only: bool = False,
    torsion_only: bool = False,
    cartesian_only: bool = False,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    reference: str | None = None,
    smallshear: float = 0.0,
    smallshear_constant: bool = False,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE,
    seed: int | None = None,
    threads: int = 1,
    use_pymol: bool = False,
    extra_flags: str = "",
    trailing_lines: Iterable[str | None] = (),
) -> list[str]:
    """Build flush-aligned Schedule KV lines, omitting defaults for zero clutter."""
    lines = [str(ln) for ln in leading_lines if ln]

    if num_cycles is not None:
        if relax_scale is not None:
            lines.append(f"{pluralize(num_cycles, 'cycle')} (scale = {relax_scale})")
        else:
            lines.append(pluralize(num_cycles, "cycle"))

    mode_label: str | None = None
    if pack_only:
        mode_label = "pack"
    elif min_only:
        mode_label = "minimize"
    elif torsion_only:
        mode_label = "torsion"
    elif cartesian_only:
        mode_label = "cartesian"
    if mode_label is not None:
        lines.append(f"mode = {mode_label}")

    dof_label: str | None = None
    if sidechain_only:
        dof_label = "sidechain"
    elif backbone_only:
        dof_label = "backbone"
    if dof_label is not None:
        lines.append(f"dof = {dof_label}")

    if reference in ("initial", "current"):
        lines.append(f"reference = {reference}")

    eff_ss = float(smallshear or 0.0)
    if eff_ss > 0.0:
        ss_suffix = ", constant" if smallshear_constant else ""
        lines.append(f"smallshear (scale = {eff_ss:g}{ss_suffix})")

    t_iter = int(torsion_max_iter)
    c_iter = int(cartesian_max_iter)
    tol = float(tolerance)
    tol_diff = not math.isclose(tol, CONSTRAINED_MINIMIZER_TOLERANCE, rel_tol=0.0, abs_tol=1e-12)
    if (
        t_iter != CONSTRAINED_TORSION_MINIMIZER_ITERATIONS
        or c_iter != CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS
        or tol_diff
    ):
        tol_part = f", tol = {tol:g}" if tol_diff else ""
        lines.append(f"minimizer = {t_iter}/{c_iter} iters{tol_part}")

    for item in trailing_lines:
        if item:
            lines.append(str(item))

    if seed is not None:
        lines.append(f"seed = {int(seed)}")
    if threads is not None and int(threads) > 1:
        lines.append(f"threads = {int(threads)}")
    if use_pymol:
        lines.append("pymol = on")
    eff_flags = str(extra_flags or "").strip()
    if eff_flags:
        lines.append(f"extra flags = {eff_flags}")

    return lines


def build_interface_protocol_banner_rows(
    *,
    input_name: str,
    prep_summary: dict,
    interface_desc: str,
    scorefxn_name: str,
    score_waters: bool,
    num_clones: int,
    full_relax: bool,
    num_cycles: int,
    relax_scale: int,
    pack_only: bool,
    min_only: bool,
    torsion_only: bool,
    cartesian_only: bool,
    sidechain_only: bool,
    backbone_only: bool,
    reference: str | None,
    smallshear: float,
    torsion_max_iter: int,
    cartesian_max_iter: int,
    tolerance: float,
    seed: int | None,
    trailing_schedule_lines: Iterable[str | None],
    mobile_residues: list[str] | None,
    fixed_residues: list[str] | None,
    shell_cutoff: float | None,
    default_mobility_scope: str,
    restraint_overrides: dict,
    extra_pre_schedule_rows: Iterable[tuple[str, str | list[str] | None]] = (),
    extra_post_interface_rows: Iterable[tuple[str, str | list[str] | None]] = (),
) -> list[tuple[str, str | list[str] | None]]:
    """Build the standardized opening KV block rows for sample/dissociate/dock protocols."""
    eff_seed = seed if seed is not None else prep_summary.get("seed")
    relax_label = "full relax" if full_relax else "local relax"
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
        threads=prep_summary.get("threads", 1),
        use_pymol=bool(prep_summary.get("use_pymol", False)),
        extra_flags=prep_summary.get("extra_flags", ""),
        trailing_lines=trailing_schedule_lines,
    )
    mobility_val = format_mobility_summary(
        mobile_residues,
        fixed_residues,
        shell_cutoff,
        default_scope=default_mobility_scope,
    )
    restraints_val = format_restraint_overrides(restraint_overrides)
    sfxn_label = format_scorefunction_label(scorefxn_name, score_waters=score_waters)
    return [
        ("Input", input_name),
        *format_prep_summary_lines(prep_summary),
        ("Interface", interface_desc),
        *extra_post_interface_rows,
        ("Scorefunction", sfxn_label),
        *extra_pre_schedule_rows,
        ("Schedule", schedule_lines),
        ("Mobility", mobility_val),
        ("Restraints", restraints_val),
    ]


def format_constraints_summary(counts: dict) -> str:
    """Format an active/disabled restraint counts dictionary into a compact one-line summary."""
    parts: list[str] = []
    coord = int(counts.get("coord", 0) or 0)
    if coord > 0:
        parts.append(f"coordinate = {coord}")

    iface = int(counts.get("iface", 0) or 0)
    if iface > 0:
        parts.append(f"interface = {iface}")

    metal = counts.get("metal")
    if metal is not None and any(metal):
        d, a, chi = metal
        if d:
            parts.append(f"metal = {d}")
        if a:
            parts.append(f"angles = {a}")
        if chi:
            parts.append(f"dihedrals = {chi}")

    basepair = counts.get("basepair")
    if basepair is not None and any(basepair):
        hb, cop = basepair
        if hb:
            parts.append(f"basepair = {hb}")
        if cop:
            parts.append(f"coplanarity = {cop}")

    chromophore = counts.get("chromophore")
    if chromophore is not None and any(chromophore):
        b, a, d = chromophore
        if b:
            parts.append(f"chromophore = {b}")
        if a:
            parts.append(f"chromophore angles = {a}")
        if d:
            parts.append(f"chromophore omegas = {d}")

    disabled_labels = {"coord": "coordinate", "iface": "interface"}
    for key in counts.get("disabled", ()):
        parts.append(f"{disabled_labels.get(key, key)} = off")

    return "\n".join(parts) or "none"


def format_rmsd_summary_lines(metrics: dict[str, float]) -> list[tuple[str, str]]:
    """Format RMSD and contact delta metrics into stacked key-value summary rows."""
    lines: list[tuple[str, str]] = []
    rmsd_parts: list[str] = []
    for key, label in (
        ("ca_rmsd", "Cα"),
        ("protein_heavy_rmsd", "Protein"),
        ("chromophore_rmsd", "Chromophore"),
        ("nucleic_heavy_rmsd", "Nucleic"),
        ("ligand_heavy_rmsd", "Ligand"),
        ("overall_heavy_rmsd", "Complex"),
    ):
        if key in metrics:
            rmsd_parts.append(f"{label} = {metrics[key]:.3f} Å")
    if rmsd_parts:
        lines.append(("RMSD", "\n".join(rmsd_parts)))

    contact_parts: list[str] = []
    if "ligand_polar_contact_mean_dd" in metrics:
        mean_d = metrics["ligand_polar_contact_mean_dd"]
        max_d = metrics.get("ligand_polar_contact_max_dd", mean_d)
        contact_parts.append(f"Ligand polar Δd = {mean_d:.3f} / {max_d:.3f} Å")
    if "metal_contact_mean_dd" in metrics:
        mean_d = metrics["metal_contact_mean_dd"]
        max_d = metrics.get("metal_contact_max_dd", mean_d)
        contact_parts.append(f"Metal Δd = {mean_d:.3f} / {max_d:.3f} Å")
    if contact_parts:
        lines.append(("Contacts", "\n".join(contact_parts)))

    return lines


def format_prep_summary_lines(
    prep_summary: dict,
    *,
    label_prefix: str = "",
) -> list[tuple[str, str]]:
    """Format PreparedPose.prep_summary into stacked Pose/Preparation (or prefixed) KV rows."""
    n_res = prep_summary.get("n_residues")
    chains = prep_summary.get("chains") or ()
    pose_lines: list[str] = []
    if n_res is not None:
        pose_lines.append(pluralize(n_res, "residue"))
    pose_lines.extend(str(c) for c in chains)
    pose_val = "\n".join(pose_lines)

    prep_parts: list[str] = []
    waters_mode = prep_summary.get("waters_mode")
    waters_kept = int(prep_summary.get("waters_kept", 0) or 0)
    waters_removed = int(prep_summary.get("waters_removed", 0) or 0)
    if waters_mode == "excluded":
        if waters_removed:
            prep_parts.append(f"kept 0 waters ({waters_removed} stripped)")
        else:
            prep_parts.append("waters = none")
    elif waters_mode == "all":
        if waters_kept:
            prep_parts.append(f"kept {pluralize(waters_kept, 'water')} (all)")
        else:
            prep_parts.append("waters = all")
    elif waters_kept or waters_removed:
        prep_parts.append(f"kept {pluralize(waters_kept, 'water')} ({waters_removed} pruned)")

    metal_swaps = prep_summary.get("metal_swaps") or ()
    if metal_swaps:
        prep_parts.append(f"metal swaps {', '.join(str(s) for s in metal_swaps)}")

    chromophores = prep_summary.get("chromophores") or ()
    if chromophores:
        prep_parts.append(f"chromophore {', '.join(str(c) for c in chromophores)}")

    ptms = prep_summary.get("ptms") or ()
    if ptms:
        prep_parts.append(f"PTMs {', '.join(str(p) for p in ptms)}")

    params = prep_summary.get("params") or ()
    if params:
        prep_parts.append(f"parameters {', '.join(str(p) for p in params)}")

    if prep_summary.get("deprotonate_coordinating") is False:
        prep_parts.append("deprotonation = off")

    pocket_cutoff = prep_summary.get("pocket_cutoff")
    if pocket_cutoff is not None and not math.isclose(
        float(pocket_cutoff), POCKET_RESIDUE_DISTANCE_CUTOFF, rel_tol=0.0, abs_tol=1e-9
    ):
        prep_parts.append(f"pocket cutoff = {float(pocket_cutoff):g} Å")

    prep_val = "\n".join(prep_parts)

    if label_prefix:
        input_name = str(prep_summary.get("input_name") or "").strip()
        combined = "\n".join(p for p in (input_name, pose_val, prep_val) if p)
        return [(label_prefix, combined)] if combined else []

    out: list[tuple[str, str]] = []
    if pose_val:
        out.append(("Pose", pose_val))
    if prep_val:
        out.append(("Preparation", prep_val))
    return out


def print_rmsd_report(
    metrics: dict[str, float],
    *,
    skip_if_zero: bool = True,
    threshold: float = 1e-4,
    leading_blank: bool = False,
) -> bool:
    """Display an RMSD breakdown across molecular classes from precomputed metrics.

    Returns True if the report was displayed, or False if skipped (e.g. zero drift).
    """
    if not metrics:
        return False

    total_rms = metrics.get("overall_heavy_rmsd", 0.0)

    if skip_if_zero and total_rms < threshold:
        return False

    rmsd_rows: list[tuple[str, float]] = []
    if "ca_rmsd" in metrics:
        rmsd_rows.append(("Protein Cα (aligned)", metrics["ca_rmsd"]))
    if "protein_heavy_rmsd" in metrics:
        rmsd_rows.append(("Protein heavy (drift)", metrics["protein_heavy_rmsd"]))
    if "chromophore_rmsd" in metrics:
        rmsd_rows.append(("Chromophore (drift)", metrics["chromophore_rmsd"]))
    if "nucleic_heavy_rmsd" in metrics:
        rmsd_rows.append(("Nucleic heavy (drift)", metrics["nucleic_heavy_rmsd"]))
    if "ligand_heavy_rmsd" in metrics:
        rmsd_rows.append(("Ligand heavy (drift)", metrics["ligand_heavy_rmsd"]))
    if "ligand_polar_contact_mean_dd" in metrics:
        rmsd_rows.append(("Small-mol polar Δd (mean)", metrics["ligand_polar_contact_mean_dd"]))
    if "ligand_polar_contact_max_dd" in metrics:
        rmsd_rows.append(("Small-mol polar Δd (max)", metrics["ligand_polar_contact_max_dd"]))
    if "metal_contact_mean_dd" in metrics:
        rmsd_rows.append(("Metal contact Δd (mean)", metrics["metal_contact_mean_dd"]))
    if "metal_contact_max_dd" in metrics:
        rmsd_rows.append(("Metal contact Δd (max)", metrics["metal_contact_max_dd"]))
    if total_rms > 0.0 or len(metrics) > 1:
        rmsd_rows.append(("Overall complex heavy", total_rms))

    if leading_blank:
        print(flush=True)
    print("r.m.s.d. to input (Å):", flush=True)
    if rmsd_rows:
        print_kv_block([(lbl, f"{val:.3f}") for lbl, val in rmsd_rows], leading_blank=True)

    return True


def print_interface_iteration_report(
    pose_complexed: Pose,
    interface_config: dict[str, dict],
    interface_metrics: dict[str, dict],
    show_per_residue: bool = False,
) -> None:
    """Print terminal interface report (plus optional per-residue breakdown)."""
    pdb_info = pose_complexed.pdb_info()
    for interface_name in interface_config:
        metrics = interface_metrics[interface_name]
        chain_a = _format_chain_label(metrics["chains"][0])
        chain_b = _format_chain_label(metrics["chains"][1])
        print_section(f"{interface_name} - SCORE DECOMPOSITION")
        print_kv_block(
            [
                (f"{chain_a} + {chain_b} (complexed)", f"{metrics['complexed_score']:.2f} REU"),
                (f"{chain_a} (separated)", f"{metrics['group_a_score_sep']:.2f} REU"),
                (f"{chain_b} (separated)", f"{metrics['group_b_score_sep']:.2f} REU"),
                (
                    f"{interface_name} ΔG",
                    (
                        f"{metrics['interface_ΔG']:.2f} REU "
                        f"(complexed = {metrics['complexed_score']:.2f}, "
                        f"separated = {metrics['separated_score']:.2f})"
                    ),
                ),
            ]
        )

        if show_per_residue:
            print_section(f"{interface_name} - PER-RESIDUE ΔG")
            pair_map = metrics.get("per_residue_pair_ΔG", {})
            reorg_map = metrics.get("per_residue_reorg_ΔG", {})
            ranked = sorted(metrics["per_residue_ΔG"].items(), key=lambda x: x[1])
            rows: list[tuple[str, str, str, str, str, str]] = []
            for rank, (res_idx, dg_val) in enumerate(ranked, start=1):
                res = pose_complexed.residue(res_idx)
                chain_id = (
                    pdb_info.chain(res_idx)
                    if pdb_info is not None
                    else str(pose_complexed.chain(res_idx))
                )
                res_num = pdb_info.number(res_idx) if pdb_info is not None else res_idx
                ic = pdb_info.icode(res_idx).strip() if pdb_info is not None else ""
                res_lbl = _residue_display_label(res, int(res_num), ic)
                rows.append(
                    (
                        str(rank),
                        chain_id,
                        res_lbl,
                        f"{dg_val:.2f}",
                        f"{pair_map.get(res_idx, 0.0):.2f}",
                        f"{reorg_map.get(res_idx, 0.0):.2f}",
                    )
                )
            print(
                format_table(
                    ("Rank", "Chain", "Residue", "ΔG (REU)", "Pair", "Reorganization"),
                    rows,
                    sep="  ",
                    alignments=(">", "<", "<", ">", ">", ">"),
                )
            )
            comp = metrics["composition"]
            comp_str = (
                f"hydrophobic = {comp['hydrophobic']}, "
                f"polar = {comp['polar']}, "
                f"charged = {comp['charged']}"
            )
            sum_check = (
                f"interface ({metrics.get('interface_res_sum', 0.0):.2f}) "
                f"+ non-interface reorganization ({metrics.get('non_interface_reorg', 0.0):.2f})"
                + (
                    f" + whole-body ({metrics.get('whole_body_residual', 0.0):.2f})"
                    if abs(metrics.get("whole_body_residual", 0.0)) >= 0.01
                    else ""
                )
                + f" = {metrics['interface_ΔG']:.2f} REU"
            )
            print_kv_block(
                [
                    ("Sum check", sum_check),
                    ("Size", pluralize(metrics["size"], "residue")),
                    ("Composition", comp_str),
                ],
                leading_blank=True,
            )


def print_interface_summary_report(
    pose_template: Pose,
    interface_config: dict[str, dict],
    clone_metrics: list[dict[str, dict]],
    show_per_residue: bool = False,
) -> None:
    """Print aggregate mean/SD/median/min/max statistics across all sampling iterations."""
    n = len(clone_metrics)
    if n == 0:
        return

    def _stats(vals: list[float]) -> tuple[float, float, float, float, float]:
        mean_v = statistics.mean(vals)
        sd_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
        med_v = statistics.median(vals)
        return mean_v, sd_v, med_v, min(vals), max(vals)

    pdb_info = pose_template.pdb_info()
    multi_iface = len(interface_config) > 1
    print_section("INTERFACE SAMPLING SUMMARY")

    for interface_name in interface_config:
        entries = [m[interface_name] for m in clone_metrics]
        chains_a = _format_chain_label(entries[0]["chains"][0])
        chains_b = _format_chain_label(entries[0]["chains"][1])

        if multi_iface:
            print_section(
                f"{interface_name} ({chains_a} vs {chains_b}) - ENSEMBLE SUMMARY",
                leading_blank=False,
            )
        rows = [
            (f"{chains_a} + {chains_b} (complexed)", [e["complexed_score"] for e in entries]),
            (f"{chains_a} (separated)", [e["group_a_score_sep"] for e in entries]),
            (f"{chains_b} (separated)", [e["group_b_score_sep"] for e in entries]),
            ("Total separated", [e["separated_score"] for e in entries]),
            ("Interface ΔG", [e["interface_ΔG"] for e in entries]),
        ]
        stat_rows = [(lbl, *_stats(vals)) for lbl, vals in rows]
        mean_w = max(len(f"{r[1]:.2f}") for r in stat_rows)
        sd_w = max(len(f"{r[2]:.2f}") for r in stat_rows)
        med_w = max(len(f"{r[3]:.2f}") for r in stat_rows)
        min_w = max(len(f"{r[4]:.2f}") for r in stat_rows)
        max_w = max(len(f"{r[5]:.2f}") for r in stat_rows)
        kv_rows = [
            (
                lbl,
                (
                    f"{mean_v:{mean_w}.2f} ± {sd_v:{sd_w}.2f} REU  "
                    f"(median = {med_v:{med_w}.2f}, "
                    f"minimum = {min_v:{min_w}.2f}, "
                    f"maximum = {max_v:{max_w}.2f})"
                ),
            )
            for lbl, mean_v, sd_v, med_v, min_v, max_v in stat_rows
        ]
        print_kv_block(kv_rows)

        if show_per_residue and any(e["per_residue_ΔG"] for e in entries):
            print_section(f"{interface_name} - MEAN PER-RESIDUE ΔG")
            res_keys = list(dict.fromkeys(r for e in entries for r in e["per_residue_ΔG"]))
            agg_res = [
                (
                    r_idx,
                    statistics.mean([e["per_residue_ΔG"].get(r_idx, 0.0) for e in entries]),
                    statistics.stdev([e["per_residue_ΔG"].get(r_idx, 0.0) for e in entries])
                    if n > 1
                    else 0.0,
                    statistics.mean(
                        [e.get("per_residue_pair_ΔG", {}).get(r_idx, 0.0) for e in entries]
                    ),
                    statistics.mean(
                        [e.get("per_residue_reorg_ΔG", {}).get(r_idx, 0.0) for e in entries]
                    ),
                )
                for r_idx in res_keys
            ]
            agg_res.sort(key=lambda x: x[1])
            pr_rows: list[tuple[str, str, str, str, str, str, str]] = []
            for rank, (r_idx, r_mean, r_sd, p_mean, rg_mean) in enumerate(agg_res, start=1):
                res = pose_template.residue(r_idx)
                chain_id = (
                    pdb_info.chain(r_idx)
                    if pdb_info is not None
                    else str(pose_template.chain(r_idx))
                )
                res_num = pdb_info.number(r_idx) if pdb_info is not None else r_idx
                ic = pdb_info.icode(r_idx).strip() if pdb_info is not None else ""
                res_lbl = _residue_display_label(res, int(res_num), ic)
                pr_rows.append(
                    (
                        str(rank),
                        chain_id,
                        res_lbl,
                        f"{r_mean:.2f}",
                        f"{r_sd:.2f}",
                        f"{p_mean:.2f}",
                        f"{rg_mean:.2f}",
                    )
                )
            print(
                format_table(
                    (
                        "Rank",
                        "Chain",
                        "Residue",
                        "Mean (REU)",
                        "SD (REU)",
                        "Pair",
                        "Reorganization",
                    ),
                    pr_rows,
                    sep="  ",
                    alignments=(">", "<", "<", ">", ">", ">", ">"),
                )
            )
            mean_iface_sum = statistics.mean([e.get("interface_res_sum", 0.0) for e in entries])
            mean_non_iface = statistics.mean([e.get("non_interface_reorg", 0.0) for e in entries])
            mean_whole_body = statistics.mean([e.get("whole_body_residual", 0.0) for e in entries])
            mean_total_dg = statistics.mean([e["interface_ΔG"] for e in entries])
            mean_check = (
                f"interface ({mean_iface_sum:.2f}) "
                f"+ non-interface reorganization ({mean_non_iface:.2f})"
                + (f" + whole-body ({mean_whole_body:.2f})" if abs(mean_whole_body) >= 0.01 else "")
                + f" = {mean_total_dg:.2f} REU"
            )
            print_kv_block([("Mean check", mean_check)], leading_blank=True)


def print_dissociation_summary_report(
    per_distance: list[dict],
    summary: dict[str, float],
) -> None:
    """Print aggregate per-distance ΔG and pure-REU gradient summary across replicate clones."""
    if not per_distance:
        return
    print_section("PER-DISTANCE DISSOCIATION ANALYSIS SUMMARY")
    dist_prec = max(
        2,
        *(len(f"{row['distance']:.6f}".rstrip("0").split(".")[1]) for row in per_distance),
    )
    dist_rows = [
        (
            f"{row['distance']:.{dist_prec}f}",
            f"{row['mean_dg']:.2f}",
            f"{row['sd_dg']:.2f}",
        )
        for row in per_distance
    ]
    print(
        format_table(
            ("Distance (Å)", "Mean ΔG (REU)", "SD (REU)"),
            dist_rows,
            sep="  ",
            alignments=(">", ">", ">"),
        )
    )
    summary_rows = [
        ("Bound ΔG", summary["mean_bound_dg_reu"], summary["sd_bound_dg_reu"], "REU"),
        (
            "Gradient mean ΔG",
            summary["mean_gradient_dg_reu"],
            summary["sd_gradient_dg_reu"],
            "REU",
        ),
        (
            "Integrated ΔG (AUC)",
            summary["mean_auc_reu_ang"],
            summary["sd_auc_reu_ang"],
            "REU·Å",
        ),
    ]
    s_mean_w = max(len(f"{mean_v:.2f}") for _, mean_v, _, _ in summary_rows)
    s_sd_w = max(len(f"{sd_v:.2f}") for _, _, sd_v, _ in summary_rows)
    print_kv_block(
        [
            (lbl, f"{mean_v:{s_mean_w}.2f} ± {sd_v:{s_sd_w}.2f} {unit}")
            for lbl, mean_v, sd_v, unit in summary_rows
        ],
        leading_blank=True,
    )


def print_dock_summary_report(
    ranked_entries: list[dict],
    *,
    top_n: int = 50,
    winner_rows: list[tuple[str, str]] | None = None,
) -> None:
    """Print ranked docking clone summary table and optional winner KV summary."""
    if not ranked_entries:
        return
    shown = ranked_entries[:top_n] if top_n > 0 else ranked_entries
    headers = (
        "Rank",
        "Clone",
        "Energy (REU)",
        "Shape",
        "ΔSASA (Å²)",
        "H-bonds",
        "fa_rep",
        "RMSD (Å)",
        "Rank score",
    )
    rows = [
        (
            str(rank),
            str(p["clone"]),
            f"{p['interface_energy']:.2f}",
            f"{p['sc']:.3f}",
            f"{p['dSASA']:.1f}",
            f"{p['hbond_bb']:.2f}",
            f"{p['fa_rep']:.2f}",
            f"{p['rmsd']:.2f}",
            f"{p['rank_score']:.3f}",
        )
        for rank, p in enumerate(shown, start=1)
    ]
    print_section("POSE DOCKING SUMMARY")
    print(
        format_table(
            headers,
            rows,
            sep="  ",
            alignments=(">", ">", ">", ">", ">", ">", ">", ">", ">"),
        )
    )
    if winner_rows:
        print_kv_block(winner_rows, leading_blank=True)


def print_per_residue_energy_report(
    res_energies: list[dict],
    *,
    top_n: int = 25,
) -> None:
    """Print per-residue weighted energy table ranked from highest (most strained) to lowest."""
    if not res_energies:
        return
    ranked = sorted(res_energies, key=lambda r: r["total"], reverse=True)
    shown = ranked[:top_n] if top_n > 0 else ranked

    headers = (
        "Rank",
        "Chain",
        "Residue",
        "Score (REU)",
        "fa_atr",
        "fa_rep",
        "fa_sol",
        "hbond",
        "fa_dun",
    )
    rows = [
        (
            str(rank),
            r["chain"],
            r["label"],
            f"{r['total']:.3f}",
            f"{r['fa_atr']:.3f}",
            f"{r['fa_rep']:.3f}",
            f"{r['fa_sol']:.3f}",
            f"{r['hbond']:.3f}",
            f"{r['fa_dun']:.3f}",
        )
        for rank, r in enumerate(shown, start=1)
    ]
    print_section("PER-RESIDUE ENERGY BREAKDOWN")
    print(
        format_table(
            headers,
            rows,
            sep="  ",
            alignments=(">", "<", "<", ">", ">", ">", ">", ">", ">"),
        )
    )


def print_pose_ddg_report(
    ddg_result: dict,
    *,
    show_per_residue: bool = False,
    top_n: int = 25,
    min_abs_ddg: float = DDG_MIN_ABS_THRESHOLD,
) -> None:
    """
    Print whole-pose term-by-term ΔΔG, local-vs-remote shell summary,
    and optional per-residue table.
    """
    print_section("WHOLE-POSE ΔΔG DECOMPOSITION")

    headers = ("Term", "Wildtype", "Mutant", "ΔΔG (REU)")
    rows = [
        (t["term"], f"{t['wt']:.3f}", f"{t['mut']:.3f}", f"{t['ddg']:+.3f}")
        for t in ddg_result["term_breakdown"]
    ]
    total_row = (
        "Total score",
        f"{ddg_result['wt_score']:.3f}",
        f"{ddg_result['mut_score']:.3f}",
        f"{ddg_result['total_ddg']:+.3f}",
    )
    print(
        format_table(headers, rows, sep="  ", alignments=("<", ">", ">", ">"), footer_row=total_row)
    )

    mut_rows = ddg_result["mutated_residues"]
    summary_rows: list[tuple[str, str | None]]
    if mut_rows:
        mut_tags = ", ".join(f"{r['chain']}:{r['residue']}" for r in mut_rows)
        n_mut = len(mut_rows)
        n_shell = ddg_result["shell_nres"]
        n_remote = ddg_result["remote_nres"]
        summary_rows = [
            (f"Mutated ({n_mut})", mut_tags),
            (
                f"Mutated site ({pluralize(n_mut, 'residue')})",
                (
                    f"{ddg_result['mut_site_ddg']:+.3f} REU "
                    f"(Δref = {ddg_result['mut_site_d_ref']:+.3f})"
                ),
            ),
            (
                f"Local shell <= {ddg_result['shell_cutoff']:.1f} Å "
                f"({pluralize(n_shell, 'residue')})",
                f"{ddg_result['shell_ddg']:+.3f} REU",
            ),
            (
                f"Remote drift ({pluralize(n_remote, 'residue')})",
                f"{ddg_result['remote_ddg']:+.3f} REU",
            ),
            ("Aligned Cα RMSD", f"{ddg_result['ca_rmsd']:.3f} Å"),
        ]
    else:
        summary_rows = [
            ("Mutated", "none (no sequence differences detected)"),
            ("Aligned Cα RMSD", f"{ddg_result['ca_rmsd']:.3f} Å"),
        ]

    if ddg_result["wt_only_rows"] or ddg_result["mut_only_rows"]:
        unmatched_ddg = sum(r["total"] for r in ddg_result["mut_only_rows"]) - sum(
            r["total"] for r in ddg_result["wt_only_rows"]
        )
        n_wt_only = len(ddg_result["wt_only_rows"])
        n_mut_only = len(ddg_result["mut_only_rows"])
        summary_rows.append(
            (
                f"Unmatched residues (Wildtype-only = {n_wt_only}, Mutant-only = {n_mut_only})",
                f"{unmatched_ddg:+.3f} REU",
            )
        )

    print_kv_block(summary_rows, leading_blank=True)

    if not show_per_residue:
        return

    filtered = [
        r for r in ddg_result["per_residue"] if r["is_mutated"] or abs(r["ddg"]) >= min_abs_ddg
    ]
    filtered.sort(key=lambda r: (not r["is_mutated"], -abs(r["ddg"])))
    shown = filtered[:top_n] if top_n > 0 else filtered

    print_section("PER-RESIDUE ΔΔG BREAKDOWN")
    if not shown:
        print_kv_block([("Entries", f"none with |ΔΔG| >= {min_abs_ddg:.2f} REU")])
        return

    pr_headers = (
        "Rank",
        "Chain",
        "Residue",
        "Wildtype",
        "Mutant",
        "ΔΔG (REU)",
        "Δref",
        "Δfa_atr",
        "Δfa_rep",
        "Δfa_sol",
        "Δhbond",
        "Region",
    )
    pr_rows = [
        (
            str(rank),
            r["chain"],
            r["residue"],
            f"{r['wt']:.3f}",
            f"{r['mut']:.3f}",
            f"{r['ddg']:+.3f}",
            f"{r['d_ref']:+.3f}",
            f"{r['d_fa_atr']:+.3f}",
            f"{r['d_fa_rep']:+.3f}",
            f"{r['d_fa_sol']:+.3f}",
            f"{r['d_hbond']:+.3f}",
            "Mutated" if r["is_mutated"] else ("Shell" if r["in_shell"] else "Remote"),
        )
        for rank, r in enumerate(shown, start=1)
    ]
    print(
        format_table(
            pr_headers,
            pr_rows,
            sep="  ",
            alignments=(">", "<", "<", ">", ">", ">", ">", ">", ">", ">", ">", "<"),
        )
    )


def _format_mutation_table(
    title: str,
    ranked_entries: list[dict],
    *,
    has_interface: bool = False,
) -> None:
    """Render a formatted mutagenesis ranking table."""
    if has_interface:
        headers = (
            "Rank",
            "Variant",
            "Score (REU)",
            "ΔΔG (REU)",
            "ΔShell",
            "Δfa_rep",
            "ΔEnergy",
            "ΔShape",
            "ΔSASA",
            "Sidechain",
        )
        alignments = (">", "<", ">", ">", ">", ">", ">", ">", ">", "<")
    else:
        headers = (
            "Rank",
            "Variant",
            "Score (REU)",
            "ΔΔG (REU)",
            "ΔShell",
            "Δfa_rep",
            "Sidechain",
        )
        alignments = (">", "<", ">", ">", ">", ">", "<")

    rows: list[tuple[str, ...]] = []
    for rank, e in enumerate(ranked_entries, start=1):
        sc_parts = []
        for s in e["sidechains"]:
            chi_s = "/".join(f"{c:.0f}" for c in s["chis"]) if s["chis"] else "-"
            sc_parts.append(
                f"{s['mut_aa1']} (chi = {chi_s}, {pluralize(s['contacts_4A'], 'contact')})"
            )
        sc_summary = ", ".join(sc_parts)

        base = (
            str(rank),
            e["tag"],
            f"{e['mut_score']:.2f}",
            f"{e['ddg']:+.2f}",
            f"{e['shell_ddg']:+.2f}",
            f"{e['d_fa_rep']:+.2f}",
        )
        if has_interface and e.get("interface_comparison") is not None:
            ic = e["interface_comparison"]
            rows.append(
                (
                    *base,
                    f"{ic['ddg_ie']:+.2f}",
                    f"{ic['d_sc']:+.3f}",
                    f"{ic['d_dsasa']:+.1f}",
                    sc_summary,
                )
            )
        elif has_interface:
            rows.append((*base, "-", "-", "-", sc_summary))
        else:
            rows.append((*base, sc_summary))

    clean_title = title.strip()
    if clean_title.startswith("=== ") and clean_title.endswith(" ==="):
        clean_title = clean_title[4:-4]
    print_section(clean_title)
    print(format_table(headers, rows, sep="  ", alignments=alignments))


def print_mutation_ensemble_report(
    entries: list[dict],
    *,
    has_interface: bool = False,
) -> None:
    """
    Print per-site mutagenesis rankings (when multiple sites are present)
    and global job ranking.
    """
    if not entries:
        return

    # Group by mutated site tuple (e.g. ('A:53', 'B:53')) preserving discovery order
    site_groups: dict[tuple[str, ...], list[dict]] = {}
    for e in entries:
        site_key = tuple(f"{s['chain']}:{s['pdb_num']}" for s in e["sidechains"])
        site_groups.setdefault(site_key, []).append(e)

    if len(site_groups) > 1:
        for site_key, group_entries in site_groups.items():
            if len(group_entries) < 2:
                continue
            site_lbl = "+".join(site_key)
            group_ranked = sorted(group_entries, key=lambda e: e["ddg"])
            _format_mutation_table(
                f"PER-SITE MUTAGENESIS SUMMARY : {site_lbl}",
                group_ranked,
                has_interface=has_interface,
            )

    ranked = sorted(entries, key=lambda e: e["ddg"])
    _format_mutation_table(
        "POSE MUTAGENESIS SUMMARY",
        ranked,
        has_interface=has_interface,
    )
    best = ranked[0]
    print_kv_block(
        [("Best", f"{best['tag']} (ΔΔG = {best['ddg']:+.2f} REU)")],
        leading_blank=True,
    )


def print_interface_comparison(
    wt_metrics: dict[str, float],
    mut_metrics: dict[str, float] | None = None,
) -> None:
    """Print single-pose InterfaceAnalyzerMover metrics or a Wildtype vs Mutant delta table."""
    if mut_metrics is None:
        print_section("INTERFACE METRICS")
        print_kv_block(
            [
                ("Interface energy", f"{wt_metrics['interface_energy']:.2f} REU"),
                ("Shape complementarity", f"{wt_metrics['sc']:.3f}"),
                ("Interface ΔSASA", f"{wt_metrics['dSASA']:.1f} Å²"),
                ("Interface residues", f"{wt_metrics['nres_int']}"),
                ("Backbone H-bonds", f"{wt_metrics['hbond_bb']:.2f}"),
                ("fa_rep", f"{wt_metrics['fa_rep']:.2f}"),
            ]
        )
        return

    print_section("INTERFACE ΔΔG COMPARISON")
    headers = ("Metric", "Wildtype", "Mutant", "Δ")
    rows = [
        (
            "Interface energy (REU)",
            f"{wt_metrics['interface_energy']:.2f}",
            f"{mut_metrics['interface_energy']:.2f}",
            f"{mut_metrics['interface_energy'] - wt_metrics['interface_energy']:+.2f}",
        ),
        (
            "Shape complementarity",
            f"{wt_metrics['sc']:.3f}",
            f"{mut_metrics['sc']:.3f}",
            f"{mut_metrics['sc'] - wt_metrics['sc']:+.3f}",
        ),
        (
            "Interface ΔSASA (Å²)",
            f"{wt_metrics['dSASA']:.1f}",
            f"{mut_metrics['dSASA']:.1f}",
            f"{mut_metrics['dSASA'] - wt_metrics['dSASA']:+.1f}",
        ),
        (
            "Interface residues",
            f"{int(round(wt_metrics['nres_int']))}",
            f"{int(round(mut_metrics['nres_int']))}",
            f"{int(round(mut_metrics['nres_int'])) - int(round(wt_metrics['nres_int'])):+d}",
        ),
        (
            "Backbone H-bonds",
            f"{wt_metrics['hbond_bb']:.2f}",
            f"{mut_metrics['hbond_bb']:.2f}",
            f"{mut_metrics['hbond_bb'] - wt_metrics['hbond_bb']:+.2f}",
        ),
        (
            "fa_rep",
            f"{wt_metrics['fa_rep']:.2f}",
            f"{mut_metrics['fa_rep']:.2f}",
            f"{mut_metrics['fa_rep'] - wt_metrics['fa_rep']:+.2f}",
        ),
    ]
    print(format_table(headers, rows, sep="  ", alignments=("<", ">", ">", ">")))


def print_interface_fold_tree(pose: Pose, virtual_root: int) -> None:
    """Print non-water FoldTree jumps under an INTERFACE FOLD TREE section."""
    ft = pose.fold_tree()
    pdb_info = pose.pdb_info()

    def _chain_of(res_idx: int) -> str:
        return pdb_info.chain(res_idx) if pdb_info is not None else str(pose.chain(res_idx))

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
    if not jump_rows and not water_jumps:
        return
    print_section("INTERFACE FOLD TREE")
    if jump_rows:
        j_w = max(len(jlbl) for jlbl, _, _ in jump_rows)
        l_w = max(len(left) for _, left, _ in jump_rows)
        for jlbl, left, right in jump_rows:
            print(f"{jlbl:<{j_w}} : {left:<{l_w}} -> {right}", flush=True)
    if water_jumps:
        print(f"(+ {pluralize(water_jumps, 'structural water jump')} omitted)", flush=True)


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
            tags.append(f"{cid} ({pluralize(total, 'residue')})")
    return tags
