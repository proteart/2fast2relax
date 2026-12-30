from __future__ import annotations

import csv
import json
import math
import os
import statistics
import sys
from typing import TYPE_CHECKING

import numpy as np

from core.cli import windows_to_wsl_path
from core.console import pluralize
from engine.primitives import _residue_display_label

if TYPE_CHECKING:
    from pyrosetta.rosetta.core.pose import Pose


def _is_rosetta_pose(obj: object) -> bool:
    if "pyrosetta" not in sys.modules:
        return False
    from pyrosetta.rosetta.core.pose import Pose

    return isinstance(obj, Pose)


def format_export_summary(
    csv_path: str | None,
    n_rows: int,
    json_path: str | None,
) -> str | None:
    """Format written CSV/JSON export paths (one path per line), or None."""
    parts: list[str] = []
    if csv_path is not None:
        parts.append(f"{csv_path} ({pluralize(n_rows, 'row')})")
    if json_path is not None:
        parts.append(json_path)
    return "\n".join(parts) if parts else None


class BatchExporter:
    """Unified single-input / batch-input CSV & JSON exporter."""

    def __init__(
        self,
        output_csv: str | None,
        output_json: str | None,
        *,
        is_batch: bool,
        verbose: bool = True,
    ) -> None:
        self.output_csv = output_csv
        self.output_json = output_json
        self.is_batch = is_batch
        self.verbose = verbose
        self.enabled = (output_csv is not None) or (output_json is not None)
        self.csv_rows: list[dict] = []
        self.json_records: list[dict] = []

    def add(self, csv_rows: list[dict], json_obj: dict) -> str | None:
        if not self.enabled:
            return None
        if self.is_batch:
            self.csv_rows.extend(csv_rows)
            self.json_records.append(json_obj)
            return None
        return self._write(csv_rows, json_obj)

    def finalize(self) -> str | None:
        if self.is_batch and self.enabled:
            return self._write(self.csv_rows, self.json_records)
        return None

    def _write(self, csv_rows: list[dict], json_payload) -> str | None:
        csv_written = None
        json_written = None
        if self.output_csv is not None:
            csv_written = write_csv_export(self.output_csv, csv_rows, verbose=False)
        if self.output_json is not None:
            json_written = write_json_export(self.output_json, json_payload, verbose=False)
        return format_export_summary(csv_written, len(csv_rows), json_written)


def emit_export(
    csv_rows: list[dict],
    json_obj: dict,
    *,
    output_csv: str | None = None,
    output_json: str | None = None,
    exporter: BatchExporter | None = None,
    verbose: bool = True,
) -> str | None:
    """Route export rows/JSON into a shared BatchExporter or write immediately."""
    if exporter is not None:
        return exporter.add(csv_rows, json_obj)
    if output_csv is not None or output_json is not None:
        return BatchExporter(output_csv, output_json, is_batch=False, verbose=verbose).add(
            csv_rows, json_obj
        )
    return None


def _sanitize_for_json(obj):
    """
    Recursively convert result structures into JSON-serializable primitives
    (stripping Pose objects).
    """
    if _is_rosetta_pose(obj):
        return None
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if _is_rosetta_pose(v):
                continue
            out[str(k)] = _sanitize_for_json(v)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(v) for v in obj if not _is_rosetta_pose(v)]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, np.generic):
        return _sanitize_for_json(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    return str(obj)


def write_json_export(
    output_json_path: str,
    payload,
    *,
    verbose: bool = True,
) -> str:
    """Serialize `payload` to a formatted UTF-8 JSON file."""
    out_path = windows_to_wsl_path(output_json_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    clean_payload = _sanitize_for_json(payload)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(clean_payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    if verbose:
        print(f"Exported JSON results to {out_path}")
    return out_path


def write_csv_export(
    output_csv_path: str,
    rows: list[dict],
    *,
    fieldnames: list[str] | None = None,
    verbose: bool = True,
) -> str:
    """Write a flat list of row dictionaries to a UTF-8 CSV file."""
    out_path = windows_to_wsl_path(output_csv_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if fieldnames is None:
        seen: list[str] = []
        seen_set: set[str] = set()
        for r in rows:
            for k in r:
                if k not in seen_set:
                    seen_set.add(k)
                    seen.append(k)
        fieldnames = seen
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    if verbose:
        print(f"Exported CSV results ({len(rows)} row(s)) to {out_path}")
    return out_path


def build_score_export(
    result: dict,
    *,
    input_pdb: str,
    mut_pdb: str | None = None,
    show_per_residue: bool = False,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """Build CSV rows and JSON payload for protocols.score."""
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    rows: list[dict] = []

    if result.get("mode") == "ddg" and not show_per_residue:
        row = {
            **prefix,
            "scorefxn": result.get("scorefxn_name"),
            "wt_score": result.get("wt_score"),
            "mut_score": result.get("mut_score"),
            "total_ddg": result.get("total_ddg"),
            "mut_site_ddg": result.get("mut_site_ddg"),
            "mut_site_d_ref": result.get("mut_site_d_ref"),
            "shell_cutoff": result.get("shell_cutoff"),
            "shell_ddg": result.get("shell_ddg"),
            "remote_ddg": result.get("remote_ddg"),
            "ca_rmsd": result.get("ca_rmsd"),
        }
        ic = result.get("interface_comparison")
        if ic is not None:
            row.update(
                {
                    "wt_ie": ic["wt"]["interface_energy"],
                    "mut_ie": ic["mut"]["interface_energy"],
                    "ddg_ie": ic["ddg_ie"],
                    "d_sc": ic["d_sc"],
                    "d_dsasa": ic["d_dsasa"],
                }
            )
        rows.append(row)
    elif result.get("mode") == "ddg":
        ordered = sorted(
            result.get("per_residue", []),
            key=lambda r: (not r["is_mutated"], -abs(r["ddg"])),
        )
        for r in ordered:
            rows.append(
                {
                    **prefix,
                    "chain": r["chain"],
                    "residue": r["residue"],
                    "wt_label": r["wt_label"],
                    "mut_label": r["mut_label"],
                    "wt": r["wt"],
                    "mut": r["mut"],
                    "ddg": r["ddg"],
                    "d_ref": r["d_ref"],
                    "ddg_no_ref": r["ddg_no_ref"],
                    "d_fa_atr": r["d_fa_atr"],
                    "d_fa_rep": r["d_fa_rep"],
                    "d_fa_sol": r["d_fa_sol"],
                    "d_fa_elec": r["d_fa_elec"],
                    "d_hbond": r["d_hbond"],
                    "d_fa_dun": r["d_fa_dun"],
                    "region": "MUT"
                    if r["is_mutated"]
                    else ("SHELL" if r["in_shell"] else "REMOTE"),
                }
            )
    elif show_per_residue and result.get("per_residue"):
        ranked = sorted(result["per_residue"], key=lambda r: r["total"], reverse=True)
        for rank, r in enumerate(ranked, start=1):
            rows.append(
                {
                    **prefix,
                    "rank": rank,
                    "chain": r["chain"],
                    "resnum": r["resnum"],
                    "icode": r["icode"],
                    "residue": r["label"],
                    "name3": r["name3"],
                    "total": r["total"],
                    "ref": r["ref"],
                    "fa_atr": r["fa_atr"],
                    "fa_rep": r["fa_rep"],
                    "fa_sol": r["fa_sol"],
                    "fa_elec": r["fa_elec"],
                    "hbond": r["hbond"],
                    "fa_dun": r["fa_dun"],
                    "cart_bonded": r["cart_bonded"],
                }
            )
    else:
        row = {
            **prefix,
            "scorefxn": result.get("scorefxn_name"),
            "total_score": result.get("total_score"),
        }
        iface = result.get("interface_metrics")
        if iface is not None:
            row.update(
                {
                    "interface_energy": iface["interface_energy"],
                    "sc": iface["sc"],
                    "dSASA": iface["dSASA"],
                    "nres_int": iface["nres_int"],
                    "hbond_bb": iface["hbond_bb"],
                    "fa_rep": iface["fa_rep"],
                }
            )
        rows.append(row)

    json_result = (
        {k: v for k, v in result.items() if k != "per_residue"} if not show_per_residue else result
    )
    json_obj = {
        "input_pdb": input_pdb,
        **({"mut_pdb": mut_pdb} if mut_pdb is not None else {}),
        **json_result,
    }
    return rows, json_obj


def build_mutate_export(
    result: dict,
    *,
    input_pdb: str,
    show_per_residue: bool = False,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """Build ranked variant CSV rows and JSON payload for protocols.mutate."""
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    ranked = sorted(result.get("variants", []), key=lambda e: e["ddg"])
    has_iface = any(e.get("interface_comparison") is not None for e in ranked)

    def _build_summary_row(rank: int, e: dict) -> dict:
        sc_list = e.get("sidechains", [])
        muts_str = ",".join(s["label"] for s in sc_list)
        chis_str = ";".join(
            "/".join(f"{c:.1f}" for c in s["chis"]) if s["chis"] else "-" for s in sc_list
        )
        contacts_str = ";".join(str(s["contacts_4A"]) for s in sc_list)
        row = {
            **prefix,
            "rank": rank,
            "variant": e["tag"],
            "mutations": muts_str,
            "wt_score": e["wt_score"],
            "mut_score": e["mut_score"],
            "ddg": e["ddg"],
            "mut_site_ddg": e["mut_site_ddg"],
            "shell_ddg": e["shell_ddg"],
            "d_ref": e["d_ref"],
            "d_fa_rep": e["d_fa_rep"],
            "ca_rmsd": e["ca_rmsd"],
            "chis": chis_str,
            "contacts_4A": contacts_str,
        }
        if has_iface:
            ic = e.get("interface_comparison")
            if ic is not None:
                row.update(
                    {
                        "wt_ie": ic["wt"]["interface_energy"],
                        "mut_ie": ic["mut"]["interface_energy"],
                        "ddg_ie": ic["ddg_ie"],
                        "d_sc": ic["d_sc"],
                        "d_dsasa": ic["d_dsasa"],
                    }
                )
            else:
                row.update(
                    {
                        "wt_ie": None,
                        "mut_ie": None,
                        "ddg_ie": None,
                        "d_sc": None,
                        "d_dsasa": None,
                    }
                )
        return row

    rows: list[dict] = [_build_summary_row(rank, e) for rank, e in enumerate(ranked, start=1)]

    def _clean_variant(e: dict) -> dict:
        e_clean = {k: v for k, v in e.items() if k != "pose"}
        if not show_per_residue and isinstance(e_clean.get("ddg_detail"), dict):
            e_clean["ddg_detail"] = {
                dk: dv for dk, dv in e_clean["ddg_detail"].items() if dk != "per_residue"
            }
        return e_clean

    site_groups: dict[tuple[str, ...], list[dict]] = {}
    for e in result.get("variants", []):
        site_key = tuple(f"{s['chain']}:{s['pdb_num']}" for s in e.get("sidechains", []))
        site_groups.setdefault(site_key, []).append(e)

    sites_json: list[dict] = []
    per_site_summaries: list[dict] = []
    for site_key, group_entries in site_groups.items():
        site_lbl = "+".join(site_key) if site_key else "unassigned"
        alpha_sorted = sorted(group_entries, key=lambda e: e["tag"])
        sites_json.append(
            {
                "site": site_lbl,
                "num_variants": len(alpha_sorted),
                "variants": [_clean_variant(e) for e in alpha_sorted],
            }
        )
        if len(site_groups) > 1 and len(group_entries) >= 2:
            group_ranked = sorted(group_entries, key=lambda e: e["ddg"])
            per_site_summaries.append(
                {
                    "site": site_lbl,
                    "num_variants": len(group_ranked),
                    "rankings": [
                        _build_summary_row(rank, e) for rank, e in enumerate(group_ranked, start=1)
                    ],
                }
            )

    best = result.get("best_variant")
    json_obj = {
        "input_pdb": input_pdb,
        "best_variant": best["tag"] if best else None,
        "sites": sites_json,
        **({"per_site_summaries": per_site_summaries} if per_site_summaries else {}),
        "global_summary": rows,
        **({"dumped_paths": result["dumped_paths"]} if "dumped_paths" in result else {}),
    }
    return rows, json_obj


def build_sample_interface_export(
    pose: Pose,
    clone_metrics: list[dict[str, dict]],
    *,
    input_pdb: str,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """Build per-clone + summary CSV rows and JSON payload for protocols.sample."""
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    if not clone_metrics:
        return [], {"input_pdb": input_pdb, "interfaces": {}}

    pdb_info = pose.pdb_info()

    def _res_label(r_idx: int) -> str:
        res = pose.residue(r_idx)
        cid = pdb_info.chain(r_idx) if pdb_info is not None else str(pose.chain(r_idx))
        rnum = pdb_info.number(r_idx) if pdb_info is not None else r_idx
        ic = pdb_info.icode(r_idx).strip() if pdb_info is not None else ""
        return f"{cid}:{_residue_display_label(res, int(rnum), ic)}"

    def _metric_stats(vals: list[float]) -> dict[str, float]:
        return {
            "mean": statistics.mean(vals),
            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            "median": statistics.median(vals),
            "min": min(vals),
            "max": max(vals),
        }

    rows: list[dict] = []
    interfaces_json: dict[str, dict] = {}

    for iface_name in clone_metrics[0]:
        entries = [m[iface_name] for m in clone_metrics]
        chains_a, chains_b = entries[0]["chains"]
        ga_str = ",".join(chains_a)
        gb_str = ",".join(chains_b)

        clone_records: list[dict] = []
        for c_idx, e in enumerate(entries, start=1):
            comp = e["composition"]
            rows.append(
                {
                    **prefix,
                    "interface": iface_name,
                    "group_a": ga_str,
                    "group_b": gb_str,
                    "clone": c_idx,
                    "complexed_score": e["complexed_score"],
                    "group_a_sep": e["group_a_score_sep"],
                    "group_b_sep": e["group_b_score_sep"],
                    "separated_score": e["separated_score"],
                    "interface_dG": e["interface_ΔG"],
                    "size": e["size"],
                    "hydrophobic": comp["hydrophobic"],
                    "polar": comp["polar"],
                    "charged": comp["charged"],
                }
            )
            pair_map = e.get("per_residue_pair_ΔG", {})
            reorg_map = e.get("per_residue_reorg_ΔG", {})
            per_res_named = {
                _res_label(r_idx): {
                    "total_dG": val,
                    "pair_dG": pair_map.get(r_idx, 0.0),
                    "reorg_dG": reorg_map.get(r_idx, 0.0),
                }
                for r_idx, val in sorted(e["per_residue_ΔG"].items(), key=lambda x: x[1])
            }
            clone_records.append(
                {
                    "clone": c_idx,
                    "complexed_score": e["complexed_score"],
                    "group_a_sep": e["group_a_score_sep"],
                    "group_b_sep": e["group_b_score_sep"],
                    "separated_score": e["separated_score"],
                    "interface_dG": e["interface_ΔG"],
                    "interface_res_sum": e.get("interface_res_sum"),
                    "non_interface_reorg": e.get("non_interface_reorg"),
                    "whole_body_residual": e.get("whole_body_residual"),
                    "size": e["size"],
                    "composition": comp,
                    "per_residue_dG": per_res_named,
                }
            )

        summary_stats = {
            "complexed_score": _metric_stats([e["complexed_score"] for e in entries]),
            "group_a_sep": _metric_stats([e["group_a_score_sep"] for e in entries]),
            "group_b_sep": _metric_stats([e["group_b_score_sep"] for e in entries]),
            "separated_score": _metric_stats([e["separated_score"] for e in entries]),
            "interface_dG": _metric_stats([e["interface_ΔG"] for e in entries]),
        }
        for stat_key in ("mean", "sd"):
            rows.append(
                {
                    **prefix,
                    "interface": iface_name,
                    "group_a": ga_str,
                    "group_b": gb_str,
                    "clone": stat_key,
                    "complexed_score": summary_stats["complexed_score"][stat_key],
                    "group_a_sep": summary_stats["group_a_sep"][stat_key],
                    "group_b_sep": summary_stats["group_b_sep"][stat_key],
                    "separated_score": summary_stats["separated_score"][stat_key],
                    "interface_dG": summary_stats["interface_dG"][stat_key],
                    "size": entries[0]["size"] if stat_key == "mean" else None,
                    "hydrophobic": entries[0]["composition"]["hydrophobic"]
                    if stat_key == "mean"
                    else None,
                    "polar": entries[0]["composition"]["polar"] if stat_key == "mean" else None,
                    "charged": entries[0]["composition"]["charged"] if stat_key == "mean" else None,
                }
            )

        res_keys = list(dict.fromkeys(r for e in entries for r in e["per_residue_ΔG"]))
        per_res_summary = [
            {
                "residue": _res_label(r_idx),
                "mean_dG": statistics.mean([e["per_residue_ΔG"].get(r_idx, 0.0) for e in entries]),
                "sd_dG": statistics.stdev([e["per_residue_ΔG"].get(r_idx, 0.0) for e in entries])
                if len(entries) > 1
                else 0.0,
                "mean_pair_dG": statistics.mean(
                    [e.get("per_residue_pair_ΔG", {}).get(r_idx, 0.0) for e in entries]
                ),
                "mean_reorg_dG": statistics.mean(
                    [e.get("per_residue_reorg_ΔG", {}).get(r_idx, 0.0) for e in entries]
                ),
            }
            for r_idx in res_keys
        ]
        per_res_summary.sort(key=lambda x: x["mean_dG"])

        interfaces_json[iface_name] = {
            "group_a": list(chains_a),
            "group_b": list(chains_b),
            "num_clones": len(entries),
            "summary": summary_stats,
            "clones": clone_records,
            "per_residue_summary": per_res_summary,
        }

    return rows, {"input_pdb": input_pdb, "interfaces": interfaces_json}


def build_dissociate_export(
    result: dict,
    *,
    input_pdb: str,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    ref_distance: float | None = None,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """Build per-distance CSV rows and JSON payload for protocols.dissociate."""
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    per_dist = result.get("per_distance", [])
    rows: list[dict] = []
    for row in per_dist:
        rep_cols = {f"clone_{i + 1}_dG": val for i, val in enumerate(row.get("replicate_dgs", []))}
        rows.append(
            {
                **prefix,
                "distance_A": row["distance"],
                "mean_dG": row["mean_dg"],
                "sd_dG": row["sd_dg"],
                **rep_cols,
            }
        )

    clone_curves_str = [
        {f"{d:g}": dg for d, dg in curve.items()} for curve in result.get("clone_curves", [])
    ]
    json_obj = {
        "input_pdb": input_pdb,
        "group_a": list(group_a) if isinstance(group_a, (list, tuple)) else group_a,
        "group_b": list(group_b) if isinstance(group_b, (list, tuple)) else group_b,
        "ref_distance": ref_distance,
        "num_clones": len(clone_curves_str),
        "per_distance": per_dist,
        "clone_curves": clone_curves_str,
        "summary": result.get("summary", {}),
    }
    return rows, json_obj


def build_dock_export(
    result: dict,
    *,
    input_pdb: str,
    output_pdb: str | None = None,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """Build ranked clone CSV rows and JSON payload for protocols.dock."""
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    ranked = result.get("ranked_poses", [])
    rows: list[dict] = []
    for rank, p in enumerate(ranked, start=1):
        rows.append(
            {
                **prefix,
                "rank": rank,
                "clone": p["clone"],
                "interface_energy": p["interface_energy"],
                "sc": p["sc"],
                "dSASA": p["dSASA"],
                "nres_int": p["nres_int"],
                "hbond_bb": p["hbond_bb"],
                "fa_rep": p["fa_rep"],
                "rmsd": p["rmsd"],
                "total_score": p["total_score"],
                "rank_score": p["rank_score"],
            }
        )

    best = result.get("best_metrics")
    best_clean = {k: v for k, v in best.items() if k != "pose"} if isinstance(best, dict) else best
    ranked_clean = [{k: v for k, v in p.items() if k != "pose"} for p in ranked]
    json_obj = {
        "input_pdb": input_pdb,
        **({"output_pdb": output_pdb} if output_pdb is not None else {}),
        "best_clone": best_clean["clone"] if isinstance(best_clean, dict) else None,
        "best_metrics": best_clean,
        "ranked_poses": ranked_clean,
    }
    return rows, json_obj


def build_relax_export(
    prepared,
    *,
    output_pdb: str | None = None,
    include_input: bool = False,
) -> tuple[list[dict], dict]:
    """
    Build per-cycle CSV rows and summary+trajectory JSON payload for
    protocols.relax.
    """
    input_pdb = prepared.input_pdb_path
    prefix = {"input_pdb": os.path.basename(input_pdb)} if include_input else {}
    cycles = list(getattr(prepared, "relax_history", None) or [])

    rows: list[dict] = []
    for entry in cycles:
        rmsd_dict = entry.get("rmsd") or {}
        terms_dict = entry.get("terms") or {}
        rows.append(
            {
                **prefix,
                "cycle": entry["cycle"],
                "fa_rep_weight": entry["fa_rep_weight"],
                "coord_weight": entry["coord_weight"],
                "alpha": entry["alpha"],
                "smallshear_scale": entry["smallshear_scale"],
                "total_score": entry["total_score"],
                "delta_initial": entry["delta_initial"],
                "delta_prev": entry["delta_prev"],
                **rmsd_dict,
                **terms_dict,
            }
        )

    first = cycles[0] if cycles else {}
    last = cycles[-1] if cycles else {}
    last_rmsd = last.get("rmsd") or {}
    summary = {
        "initial_score": first.get("total_score"),
        "final_score": last.get("total_score"),
        "total_delta": last.get("delta_initial"),
        **{f"final_{k}": v for k, v in last_rmsd.items()},
    }
    json_obj = {
        "input_pdb": input_pdb,
        **({"output_pdb": output_pdb} if output_pdb is not None else {}),
        "scorefxn": prepared.scorefxn_name,
        "score_waters": bool(prepared.score_waters),
        "num_cycles": max((c["cycle"] for c in cycles), default=0),
        "summary": summary,
        "cycles": cycles,
    }
    return rows, json_obj
