from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import TYPE_CHECKING

from core.constants import DDG_MIN_ABS_THRESHOLD
from engine.primitives import _residue_display_label

if TYPE_CHECKING:
    from pyrosetta.rosetta.core.pose import Pose


def format_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    rule: bool = True,
    sep: str = "  ",
    alignments: Sequence[str] | None = None,
    min_widths: Sequence[int] | None = None,
    footer_row: Sequence[str] | None = None,
) -> str:
    """Format a column-aligned ASCII table from headers and string rows."""
    n_cols = len(headers)
    if n_cols == 0:
        return ""
    all_rows = [*rows, footer_row] if footer_row is not None else rows
    widths = [
        max(
            [
                len(headers[i]),
                *(len(row[i]) for row in all_rows),
                min_widths[i] if min_widths is not None else 0,
            ]
        )
        for i in range(n_cols)
    ]

    def _fmt_row(cells: Sequence[str]) -> str:
        if alignments is not None:
            return sep.join(
                f"{val:{align}{w}}" for val, align, w in zip(cells, alignments, widths, strict=True)
            )
        if n_cols == 1:
            return str(cells[0])
        prefix = sep.join(f"{val:<{w}}" for val, w in zip(cells[:-1], widths[:-1], strict=True))
        return f"{prefix}{sep}{cells[-1]}"

    header_line = _fmt_row(headers)
    lines = [header_line, ("-" * len(header_line)) if rule else ""]
    lines.extend(_fmt_row(row) for row in rows)
    if footer_row is not None:
        if rule:
            lines.append("-" * len(header_line))
        lines.append(_fmt_row(footer_row))
    return "\n".join(lines)


def print_rmsd_report(
    metrics: dict[str, float],
    *,
    skip_if_zero: bool = True,
    threshold: float = 1e-4,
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

    print("r.m.s.d. to input (Å):")
    print()
    if rmsd_rows:
        lbl_w = max(len(lbl) for lbl, _ in rmsd_rows)
        val_w = max(len(f"{val:.3f}") for _, val in rmsd_rows)
        for lbl, val in rmsd_rows:
            print(f"> {lbl:<{lbl_w}} = {val:{val_w}.3f}")

    return True


def print_interface_iteration_report(
    pose_complexed: Pose,
    interface_config: dict[str, dict],
    interface_metrics: dict[str, dict],
    show_per_residue: bool = False,
) -> None:
    """Print legacy terminal interface report verbatim (plus optional per-residue breakdown)."""
    pdb_info = pose_complexed.pdb_info()
    print()
    for interface_name in interface_config:
        metrics = interface_metrics[interface_name]
        print(f"{interface_name} - SCORE DECOMPOSITION (REU):")
        print()
        print(
            f"{metrics['chains'][0]} + {metrics['chains'][1]} score (complexed): "
            f"{metrics['complexed_score']:.2f}"
        )
        print(f"{metrics['chains'][0]} score (separated): {metrics['group_a_score_sep']:.2f}")
        print(f"{metrics['chains'][1]} score (separated): {metrics['group_b_score_sep']:.2f}")
        print(
            f"{interface_name} ΔG: {metrics['interface_ΔG']:.2f} "
            f"(complexed: {metrics['complexed_score']:.2f}, "
            f"separated: {metrics['separated_score']:.2f})"
        )

        if show_per_residue:
            print()
            print(f"{interface_name} - PER-RESIDUE ΔG (REU, ΔG = Pair + Reorg):")
            print()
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
                    ("Rank", "Chain", "Residue", "ΔG", "Pair", "Reorg"),
                    rows,
                    rule=False,
                    sep=" ",
                    alignments=("<", "<", "<", ">", ">", ">"),
                    min_widths=(4, 5, 7, 6, 6, 6),
                )
            )
            print()
            print(
                f"Sum check: interface residues ({metrics.get('interface_res_sum', 0.0):.2f}) "
                f"+ non-interface reorg ({metrics.get('non_interface_reorg', 0.0):.2f})"
                + (
                    f" + whole-body ({metrics.get('whole_body_residual', 0.0):.2f})"
                    if abs(metrics.get("whole_body_residual", 0.0)) >= 0.01
                    else ""
                )
                + f" = {metrics['interface_ΔG']:.2f} REU"
            )
            print()
            comp = metrics["composition"]
            comp_str = (
                f"hydrophobic: {comp['hydrophobic']}, "
                f"polar: {comp['polar']}, "
                f"charged: {comp['charged']}"
            )
            print(f"{interface_name}:")
            print(f"Size: {metrics['size']} residues")
            print(f"Composition: {comp_str}")
    print()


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
    print(f"=== INTERFACE SAMPLING SUMMARY ({n} iterations) ===")
    print()

    for interface_name in interface_config:
        entries = [m[interface_name] for m in clone_metrics]
        chains_a, chains_b = entries[0]["chains"]

        print(f"{interface_name} ({chains_a} vs {chains_b}) - ENSEMBLE SUMMARY (REU):")
        print()
        rows = [
            (f"{chains_a} + {chains_b} (complexed)", [e["complexed_score"] for e in entries]),
            (f"{chains_a} (separated)", [e["group_a_score_sep"] for e in entries]),
            (f"{chains_b} (separated)", [e["group_b_score_sep"] for e in entries]),
            ("Total separated", [e["separated_score"] for e in entries]),
            ("Interface ΔG", [e["interface_ΔG"] for e in entries]),
        ]
        stat_rows = [(lbl, *_stats(vals)) for lbl, vals in rows]
        lbl_w = max(len(lbl) for lbl, *_ in stat_rows)
        mean_w = max(len(f"{r[1]:.2f}") for r in stat_rows)
        sd_w = max(len(f"{r[2]:.2f}") for r in stat_rows)
        med_w = max(len(f"{r[3]:.2f}") for r in stat_rows)
        min_w = max(len(f"{r[4]:.2f}") for r in stat_rows)
        max_w = max(len(f"{r[5]:.2f}") for r in stat_rows)
        for lbl, mean_v, sd_v, med_v, min_v, max_v in stat_rows:
            print(
                f"> {lbl:<{lbl_w}} : {mean_v:{mean_w}.2f} ± {sd_v:{sd_w}.2f}  "
                f"(median: {med_v:{med_w}.2f}, min: {min_v:{min_w}.2f}, max: {max_v:{max_w}.2f})"
            )

        if show_per_residue and any(e["per_residue_ΔG"] for e in entries):
            print()
            print(f"{interface_name} - MEAN PER-RESIDUE ΔG (REU, ΔG = Pair + Reorg):")
            print()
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
                    ("Rank", "Chain", "Residue", "Mean", "SD", "Pair", "Reorg"),
                    pr_rows,
                    rule=False,
                    sep=" ",
                    alignments=("<", "<", "<", ">", ">", ">", ">"),
                    min_widths=(4, 5, 7, 6, 6, 6, 6),
                )
            )
            mean_iface_sum = statistics.mean([e.get("interface_res_sum", 0.0) for e in entries])
            mean_non_iface = statistics.mean([e.get("non_interface_reorg", 0.0) for e in entries])
            mean_whole_body = statistics.mean([e.get("whole_body_residual", 0.0) for e in entries])
            mean_total_dg = statistics.mean([e["interface_ΔG"] for e in entries])
            print()
            print(
                f"Mean sum check: interface ({mean_iface_sum:.2f}) "
                f"+ non-interface reorg ({mean_non_iface:.2f})"
                + (f" + whole-body ({mean_whole_body:.2f})" if abs(mean_whole_body) >= 0.01 else "")
                + f" = {mean_total_dg:.2f} REU"
            )
        print()


def print_dissociation_summary_report(
    interface_name: str,
    num_clones: int,
    per_distance: list[dict],
    summary: dict[str, float],
    ref_distance: float,
) -> None:
    """Print aggregate per-distance ΔG and pure-REU gradient summary across replicate clones."""
    print(
        "=== PER-DISTANCE DISSOCIATION ANALYSIS SUMMARY "
        f"({interface_name}, {num_clones} clones, ref={ref_distance:.1f} Å) ==="
    )
    print()
    dist_prec = max(
        2,
        *(len(f"{row['distance']:.6f}".rstrip("0").split(".")[1]) for row in per_distance),
    )
    dist_w = max((len(f"{row['distance']:.{dist_prec}f}") for row in per_distance), default=1)
    mean_w = max((len(f"{row['mean_dg']:.2f}") for row in per_distance), default=1)
    sd_w = max((len(f"{row['sd_dg']:.2f}") for row in per_distance), default=1)
    for row in per_distance:
        print(
            f"d = {row['distance']:{dist_w}.{dist_prec}f} Å : "
            f"{row['mean_dg']:{mean_w}.2f} ± {row['sd_dg']:{sd_w}.2f}"
        )
    print()
    summary_rows = [
        ("Bound ΔG", summary["mean_bound_dg_reu"], summary["sd_bound_dg_reu"]),
        ("Gradient mean ΔG", summary["mean_gradient_dg_reu"], summary["sd_gradient_dg_reu"]),
        ("Integrated ΔG (AUC)", summary["mean_auc_reu_ang"], summary["sd_auc_reu_ang"]),
    ]
    lbl_w = max(len(lbl) for lbl, _, _ in summary_rows)
    s_mean_w = max(len(f"{mean_v:.2f}") for _, mean_v, _ in summary_rows)
    s_sd_w = max(len(f"{sd_v:.2f}") for _, _, sd_v in summary_rows)
    for lbl, mean_v, sd_v in summary_rows:
        print(f"{lbl:<{lbl_w}} : {mean_v:{s_mean_w}.2f} ± {sd_v:{s_sd_w}.2f}")
    print()


def print_dock_summary_report(
    interface_name: str,
    ranked_entries: list[dict],
    *,
    top_n: int = 50,
) -> None:
    """Print ranked docking clone summary table."""
    if not ranked_entries:
        return
    n = len(ranked_entries)
    shown = ranked_entries[:top_n] if top_n > 0 else ranked_entries
    headers = ("Rank", "Clone", "i_e", "s_c", "dSASA", "hb_bb", "fa_rep", "rmsd", "Score")
    rows = [
        (
            str(rank),
            f"#{p['clone']}",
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
    print(f"=== POSE DOCKING SUMMARY ({interface_name}, {n} clones) ===")
    print()
    print(format_table(headers, rows))
    print()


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

    headers = ("Rank", "Chain", "Residue", "Total", "fa_atr", "fa_rep", "fa_sol", "hbond", "fa_dun")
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
    label_suffix = (
        f"top {len(shown)} highest-energy"
        if (top_n > 0 and len(shown) < len(ranked))
        else f"all {len(shown)}"
    )
    print(f"=== PER-RESIDUE ENERGY BREAKDOWN ({label_suffix}, weighted REU) ===")
    print()
    print(format_table(headers, rows))
    print()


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
    print(
        "=== WHOLE-POSE ΔΔG DECOMPOSITION "
        f"(Mut - WT, {ddg_result['scorefxn_name']}, weighted REU) ==="
    )
    print()

    headers = ("Term", "WT", "Mut", "ΔΔG")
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
    print(format_table(headers, rows, footer_row=total_row))
    print()

    mut_rows = ddg_result["mutated_residues"]
    if mut_rows:
        mut_tags = ", ".join(f"{r['chain']}:{r['residue']}" for r in mut_rows)
        print(f"Mutated residue(s) ({len(mut_rows)}): {mut_tags}")
        print()
        summary_rows = [
            (
                f"Mutated site(s) ({len(mut_rows)} res)",
                (
                    f"{ddg_result['mut_site_ddg']:+.3f} REU "
                    f"(Δref = {ddg_result['mut_site_d_ref']:+.3f})"
                ),
            ),
            (
                (
                    f"Local shell <= {ddg_result['shell_cutoff']:.1f} Å "
                    f"({ddg_result['shell_nres']} res)"
                ),
                f"{ddg_result['shell_ddg']:+.3f} REU",
            ),
            (
                f"Remote drift ({ddg_result['remote_nres']} res)",
                f"{ddg_result['remote_ddg']:+.3f} REU",
            ),
            ("Aligned Cα RMSD", f"{ddg_result['ca_rmsd']:.3f} Å"),
        ]
    else:
        print("No sequence differences detected between WT and Mutant poses.")
        print()
        summary_rows = [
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
                f"Unmatched residues (WT-only={n_wt_only}, Mut-only={n_mut_only})",
                f"{unmatched_ddg:+.3f} REU",
            )
        )

    lbl_w = max(len(lbl) for lbl, _ in summary_rows)
    for lbl, val in summary_rows:
        print(f"> {lbl:<{lbl_w}} = {val}")
    print()

    if not show_per_residue:
        return

    filtered = [
        r for r in ddg_result["per_residue"] if r["is_mutated"] or abs(r["ddg"]) >= min_abs_ddg
    ]
    filtered.sort(key=lambda r: (not r["is_mutated"], -abs(r["ddg"])))
    shown = filtered[:top_n] if top_n > 0 else filtered

    if not shown:
        print(f"No per-residue ΔΔG entries with |ΔΔG| >= {min_abs_ddg:.2f} REU")
        print()
        return

    pr_headers = (
        "Rank",
        "Chain",
        "Residue",
        "WT",
        "Mut",
        "ΔΔG",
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
            "MUT" if r["is_mutated"] else ("SHELL" if r["in_shell"] else "REMOTE"),
        )
        for rank, r in enumerate(shown, start=1)
    ]
    print(
        f"=== PER-RESIDUE ΔΔG BREAKDOWN ({len(shown)}/{len(filtered)} residues, "
        f"|ΔΔG| >= {min_abs_ddg:g} REU) ==="
    )
    print()
    print(format_table(pr_headers, pr_rows))
    print()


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
            "Score",
            "ΔΔG",
            "Δshell",
            "Δfa_rep",
            "Δi_e",
            "Δs_c",
            "ΔdSASA",
            "Sidechain",
        )
    else:
        headers = ("Rank", "Variant", "Score", "ΔΔG", "Δshell", "Δfa_rep", "Sidechain")

    rows: list[tuple[str, ...]] = []
    for rank, e in enumerate(ranked_entries, start=1):
        sc_parts = []
        for s in e["sidechains"]:
            chi_s = "/".join(f"{c:.0f}" for c in s["chis"]) if s["chis"] else "-"
            sc_parts.append(f"{s['mut_aa1']}(chi={chi_s};c4={s['contacts_4A']})")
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

    print(title)
    print()
    print(format_table(headers, rows))
    print()


def print_mutation_ensemble_report(
    entries: list[dict],
    *,
    has_interface: bool = False,
    local_relax: bool = False,
    full_relax: bool = False,
) -> None:
    """
    Print per-site mutagenesis rankings (when multiple sites are present)
    and global job ranking.
    """
    if not entries:
        return
    if full_relax:
        mode_lbl = "FULL RELAXATION"
    elif local_relax:
        mode_lbl = "LOCAL RELAXATION"
    else:
        mode_lbl = "FIXED-NEIGHBOR"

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
                f"=== PER-SITE MUTAGENESIS SUMMARY : {site_lbl} "
                f"({len(group_ranked)} variants, {mode_lbl}) ===",
                group_ranked,
                has_interface=has_interface,
            )

    ranked = sorted(entries, key=lambda e: e["ddg"])
    _format_mutation_table(
        f"=== GLOBAL MUTAGENESIS SUMMARY ({len(ranked)} variants, {mode_lbl}) ===",
        ranked,
        has_interface=has_interface,
    )


def print_interface_comparison(
    interface_name: str,
    wt_metrics: dict[str, float],
    mut_metrics: dict[str, float] | None = None,
) -> None:
    """Print single-pose InterfaceAnalyzerMover metrics or a WT vs Mutant delta table."""
    if mut_metrics is None:
        print(f"=== INTERFACE METRICS ({interface_name}) ===")
        print()
        print(f"> i_e    = {wt_metrics['interface_energy']:.2f} REU")
        print(f"> s_c    = {wt_metrics['sc']:.3f}")
        print(f"> dSASA  = {wt_metrics['dSASA']:.1f} Å²")
        print(f"> nres   = {wt_metrics['nres_int']}")
        print(f"> hb_bb  = {wt_metrics['hbond_bb']:.2f}")
        print(f"> fa_rep = {wt_metrics['fa_rep']:.2f}")
        print()
        return

    print(f"=== INTERFACE ΔΔG COMPARISON ({interface_name}, Mut - WT) ===")
    print()
    headers = ("Metric", "WT", "Mut", "Δ")
    rows = [
        (
            "i_e (REU)",
            f"{wt_metrics['interface_energy']:.2f}",
            f"{mut_metrics['interface_energy']:.2f}",
            f"{mut_metrics['interface_energy'] - wt_metrics['interface_energy']:+.2f}",
        ),
        (
            "s_c",
            f"{wt_metrics['sc']:.3f}",
            f"{mut_metrics['sc']:.3f}",
            f"{mut_metrics['sc'] - wt_metrics['sc']:+.3f}",
        ),
        (
            "dSASA (Å²)",
            f"{wt_metrics['dSASA']:.1f}",
            f"{mut_metrics['dSASA']:.1f}",
            f"{mut_metrics['dSASA'] - wt_metrics['dSASA']:+.1f}",
        ),
        (
            "nres",
            f"{wt_metrics['nres_int']}",
            f"{mut_metrics['nres_int']}",
            f"{mut_metrics['nres_int'] - wt_metrics['nres_int']:+d}",
        ),
        (
            "hb_bb",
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
    print(format_table(headers, rows))
    print()


def format_sidechain_summary(sidechains: list[dict]) -> list[str]:
    """Format per-mutation sidechain chi angles and 4 Å contact counts for terminal output."""
    lines: list[str] = []
    for sc in sidechains:
        chi_str = (
            ", ".join(f"chi{i + 1}={val:.1f}°" for i, val in enumerate(sc["chis"]))
            if sc["chis"]
            else "no sidechain chi"
        )
        lines.append(f"> {sc['label']} : {chi_str} | contacts (<=4 Å) = {sc['contacts_4A']}")
    return lines
