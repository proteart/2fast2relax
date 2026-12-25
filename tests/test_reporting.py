from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from engine import (
    BatchExporter,
    emit_export,
    format_constraints_summary,
    format_prep_summary_lines,
    format_rmsd_summary_lines,
    print_dissociation_summary_report,
    print_dock_summary_report,
    print_interface_comparison,
    print_interface_iteration_report,
    print_interface_summary_report,
    print_mutation_ensemble_report,
    print_per_residue_energy_report,
    print_pose_ddg_report,
)
from engine.export import format_export_summary


def _make_fake_pose() -> SimpleNamespace:
    pdb_info = SimpleNamespace(
        chain=lambda idx: "A" if idx == 1 else "B",
        number=lambda idx: idx * 10,
        icode=lambda _idx: " ",
    )

    def _res(_idx: int) -> SimpleNamespace:
        return SimpleNamespace(
            name=lambda: "ALA",
            name3=lambda: "ALA",
            name1=lambda: "A",
            is_virtual_residue=lambda: False,
            is_water=lambda: False,
            is_metal=lambda: False,
            is_ligand=lambda: False,
            is_protein=lambda: True,
            is_polymer=lambda: True,
            is_carbohydrate=lambda: False,
            is_DNA=lambda: False,
            is_RNA=lambda: False,
            has=lambda atom: atom == "CA",
            nheavyatoms=lambda: 5,
        )

    return SimpleNamespace(
        pdb_info=lambda: pdb_info,
        residue=_res,
        chain=lambda idx: 1 if idx == 1 else 2,
    )


def test_format_constraints_summary() -> None:
    assert format_constraints_summary({}) == "none"
    summary = format_constraints_summary(
        {
            "coord": 301,
            "iface": 24,
            "metal": (4, 6, 4),
            "basepair": (12, 6),
            "chromophore": (2, 4, 2),
            "disabled": ["coord"],
        }
    )
    assert summary == (
        "coord=301 | iface=24 | metal=4d/6a/4χ | basepair=12hb/6cop | chrom=2b/4a/2ω | coord=off"
    )
    assert format_constraints_summary({"metal": (0, 0, 0), "disabled": ["metal"]}) == "metal=off"
    assert (
        format_constraints_summary({"coord": 12, "metal": (2, 0, 0)}) == "coord=12 | metal=2d/0a/0χ"
    )


def test_format_rmsd_summary_lines() -> None:
    assert format_rmsd_summary_lines({}) == []
    assert format_rmsd_summary_lines({"ca_rmsd": 0.25, "overall_heavy_rmsd": 0.4}) == [
        ("RMSD", "Cα 0.250 Å | Heavy 0.400 Å")
    ]
    lines = format_rmsd_summary_lines(
        {
            "ca_rmsd": 0.1234,
            "protein_heavy_rmsd": 0.2345,
            "chromophore_rmsd": 0.01,
            "nucleic_heavy_rmsd": 0.3,
            "ligand_heavy_rmsd": 0.4,
            "overall_heavy_rmsd": 0.5,
            "ligand_polar_contact_mean_dd": 0.05,
            "ligand_polar_contact_max_dd": 0.12,
            "metal_contact_mean_dd": 0.02,
            "metal_contact_max_dd": 0.04,
        }
    )
    assert lines == [
        (
            "RMSD",
            "Cα 0.123 Å | Prot 0.234 Å | Chrom 0.010 Å | Nuc 0.300 Å | Lig 0.400 Å | Heavy 0.500 Å",
        ),
        ("Contacts", "Lig polar Δd 0.050/0.120 Å | Metal Δd 0.020/0.040 Å"),
    ]


def test_format_prep_summary_lines() -> None:
    assert format_prep_summary_lines({}) == []
    ps = {
        "n_residues": 200,
        "chains": ["A(185 prot)", "B(ATP)", "C(14 HOH)"],
        "waters_mode": "structural",
        "waters_kept": 14,
        "waters_removed": 86,
        "metal_swaps": ["HIS 63 -> HIS_D"],
        "chromophores": ["CRO A:66"],
        "ptms": ["SEP A:42"],
        "params": ["ATP.params"],
    }
    rows = format_prep_summary_lines(ps)
    assert rows == [
        ("Pose", "200 res | A(185 prot), B(ATP), C(14 HOH)"),
        (
            "Prep",
            "waters 14 kept (86 pruned) | metal swaps HIS 63 -> HIS_D | "
            "chrom CRO A:66 | PTMs SEP A:42 | params ATP.params",
        ),
    ]
    prefixed = format_prep_summary_lines(ps, label_prefix="WT")
    assert len(prefixed) == 1
    assert prefixed[0][0] == "WT"
    assert "200 res" in prefixed[0][1]
    assert "waters 14 kept (86 pruned)" in prefixed[0][1]

    excl = format_prep_summary_lines(
        {"waters_mode": "excluded", "waters_kept": 0, "waters_removed": 5}
    )
    assert excl == [("Prep", "waters 0 kept (5 stripped)")]

    kept_all = format_prep_summary_lines(
        {"waters_mode": "all", "waters_kept": 12, "waters_removed": 0}
    )
    assert kept_all == [("Prep", "waters 12 kept (all)")]


def test_export_summary_and_batch_exporter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert format_export_summary(None, 0, None) is None
    assert format_export_summary(None, 0, "b.json") == "b.json"
    assert format_export_summary("a.csv", 1, None) == "a.csv (1 row)"
    assert format_export_summary("a.csv", 2, None) == "a.csv (2 rows)"
    assert format_export_summary("a.csv", 3, "b.json") == "a.csv (3 rows) | b.json"

    csv_single = tmp_path / "single.csv"
    json_single = tmp_path / "single.json"
    summary = emit_export(
        [{"x": 1}],
        {"x": 1},
        output_csv=str(csv_single),
        output_json=str(json_single),
    )
    assert summary == f"{csv_single} (1 row) | {json_single}"
    assert capsys.readouterr().out == ""
    assert csv_single.is_file() and json_single.is_file()

    csv_direct = tmp_path / "direct.csv"
    json_direct = tmp_path / "direct.json"
    single_exp = BatchExporter(str(csv_direct), str(json_direct), is_batch=False, verbose=True)
    direct_summary = single_exp.add([{"x": 1}], {"x": 1})
    assert direct_summary == f"{csv_direct} (1 row) | {json_direct}"
    assert single_exp.finalize() is None
    assert csv_direct.is_file() and json_direct.is_file()
    assert capsys.readouterr().out == ""

    csv_batch = tmp_path / "batch.csv"
    exp = BatchExporter(str(csv_batch), None, is_batch=True, verbose=True)
    assert exp.add([{"x": 1}], {"x": 1}) is None
    assert exp.add([{"x": 2}], {"x": 2}) is None
    assert not csv_batch.exists()
    fin = exp.finalize()
    assert fin == f"{csv_batch} (2 rows)"
    assert csv_batch.is_file()
    assert capsys.readouterr().out == ""

    assert emit_export([{"x": 1}], {"x": 1}) is None


def test_standardized_report_printers(capsys: pytest.CaptureFixture[str]) -> None:
    pose = _make_fake_pose()
    iface_cfg = {"AB": {}}
    iface_metrics = {
        "AB": {
            "chains": (["A"], ["B"]),
            "complexed_score": -100.0,
            "group_a_score_sep": -55.0,
            "group_b_score_sep": -35.0,
            "separated_score": -90.0,
            "interface_ΔG": -10.0,
            "size": 2,
            "composition": {"hydrophobic": 1, "polar": 1, "charged": 0},
            "per_residue_ΔG": {1: -6.0, 2: -4.0},
            "per_residue_pair_ΔG": {1: -5.0, 2: -3.0},
            "per_residue_reorg_ΔG": {1: -1.0, 2: -1.0},
            "interface_res_sum": -10.0,
            "non_interface_reorg": 0.0,
            "whole_body_residual": 0.0,
        }
    }
    print_interface_iteration_report(pose, iface_cfg, iface_metrics, show_per_residue=True)  # type: ignore[arg-type]
    out_iter = capsys.readouterr().out
    assert "=== AB - SCORE DECOMPOSITION (REU) ===" in out_iter
    assert "A + B (complexed)" in out_iter
    assert "['A']" not in out_iter

    print_interface_summary_report(pose, iface_cfg, [iface_metrics], show_per_residue=True)  # type: ignore[arg-type]
    out_sum = capsys.readouterr().out
    assert "=== INTERFACE SAMPLING SUMMARY (1 iterations) ===" in out_sum
    assert "AB (A vs B) - ENSEMBLE SUMMARY (REU)" in out_sum
    assert "['A']" not in out_sum

    print_dissociation_summary_report(
        "AB",
        2,
        [{"distance": 0.0, "mean_dg": -10.0, "sd_dg": 0.5}],
        {
            "mean_bound_dg_reu": -10.0,
            "sd_bound_dg_reu": 0.5,
            "mean_gradient_dg_reu": -4.0,
            "sd_gradient_dg_reu": 0.2,
            "mean_auc_reu_ang": -20.0,
            "sd_auc_reu_ang": 1.0,
        },
        250.0,
    )
    out_diss = capsys.readouterr().out
    assert "=== PER-DISTANCE DISSOCIATION ANALYSIS SUMMARY" in out_diss
    assert "Distance (Å)" in out_diss
    assert "> Bound ΔG" in out_diss

    print_dock_summary_report(
        "AB",
        [
            {
                "clone": 1,
                "interface_energy": -12.3,
                "sc": 0.71,
                "dSASA": 1100.0,
                "hbond_bb": -1.5,
                "fa_rep": 9.2,
                "rmsd": 0.35,
                "rank_score": 0.85,
            }
        ],
    )
    out_dock = capsys.readouterr().out
    assert "=== POSE DOCKING SUMMARY (AB, 1 clones) ===" in out_dock

    print_per_residue_energy_report(
        [
            {
                "chain": "A",
                "label": "ALA10",
                "total": 1.5,
                "fa_atr": -2.0,
                "fa_rep": 3.0,
                "fa_sol": 0.5,
                "hbond": 0.0,
                "fa_dun": 0.0,
            }
        ]
    )
    out_pr = capsys.readouterr().out
    assert "=== PER-RESIDUE ENERGY BREAKDOWN (all 1, weighted REU) ===" in out_pr

    ddg_res = {
        "scorefxn_name": "ref2015_cart",
        "term_breakdown": [{"term": "fa_atr", "wt": -10.0, "mut": -11.0, "ddg": -1.0}],
        "wt_score": -10.0,
        "mut_score": -11.0,
        "total_ddg": -1.0,
        "mutated_residues": [{"chain": "A", "residue": "ALA10"}],
        "mut_site_ddg": -1.0,
        "mut_site_d_ref": 0.0,
        "shell_cutoff": 8.0,
        "shell_nres": 5,
        "shell_ddg": -0.5,
        "remote_nres": 10,
        "remote_ddg": 0.0,
        "ca_rmsd": 0.05,
        "wt_only_rows": [],
        "mut_only_rows": [],
        "per_residue": [
            {
                "chain": "A",
                "residue": "ALA10",
                "wt": -1.0,
                "mut": -2.0,
                "ddg": -1.0,
                "d_ref": 0.0,
                "d_fa_atr": -1.0,
                "d_fa_rep": 0.0,
                "d_fa_sol": 0.0,
                "d_hbond": 0.0,
                "is_mutated": True,
                "in_shell": True,
            }
        ],
    }
    print_pose_ddg_report(ddg_res, show_per_residue=True)
    out_ddg = capsys.readouterr().out
    assert "=== WHOLE-POSE ΔΔG DECOMPOSITION" in out_ddg
    assert "> Mutated (1)" in out_ddg
    assert "=== PER-RESIDUE ΔΔG BREAKDOWN" in out_ddg

    print_mutation_ensemble_report(
        [
            {
                "tag": "A10G",
                "mut_score": -100.0,
                "ddg": -1.2,
                "shell_ddg": -0.4,
                "d_fa_rep": -0.1,
                "sidechains": [
                    {"chain": "A", "pdb_num": "10", "mut_aa1": "G", "chis": [], "contacts_4A": 3}
                ],
            }
        ]
    )
    out_mut = capsys.readouterr().out
    assert "=== GLOBAL MUTAGENESIS SUMMARY (1 variants, FIXED-NEIGHBOR) ===" in out_mut

    wt_m = {
        "interface_energy": -10.0,
        "sc": 0.65,
        "dSASA": 1000.0,
        "nres_int": 20,
        "hbond_bb": -1.0,
        "fa_rep": 8.0,
    }
    print_interface_comparison("AB", wt_m)
    out_ic1 = capsys.readouterr().out
    assert "=== INTERFACE METRICS (AB) ===" in out_ic1
    assert "> i_e" in out_ic1

    mut_m = {**wt_m, "interface_energy": -12.0}
    print_interface_comparison("AB", wt_m, mut_m)
    out_ic2 = capsys.readouterr().out
    assert "=== INTERFACE ΔΔG COMPARISON (AB, Mut - WT) ===" in out_ic2
