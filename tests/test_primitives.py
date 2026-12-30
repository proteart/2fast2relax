from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine import (
    build_dissociate_export,
    build_dock_export,
    build_mutate_export,
    build_relax_export,
    build_sample_interface_export,
    build_score_export,
    compute_dissociation_metrics,
    parse_aa_list,
    parse_mutate_variants,
    parse_saturate_groups,
    rank_dock_poses,
    resolve_relax_schedule,
    resolve_smallshear_scale,
    sinusoidal_ramp,
)


def test_sinusoidal_ramp() -> None:
    assert sinusoidal_ramp(0.0, 1.0, 0) == []
    assert sinusoidal_ramp(0.0, 1.0, 1) == [1.0]
    vals = sinusoidal_ramp(0.1, 0.55, 5)
    assert len(vals) == 5
    assert vals[0] == pytest.approx(0.1)
    assert vals[-1] == pytest.approx(0.55)
    assert vals[2] == pytest.approx(0.325)
    assert all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))


def test_resolve_smallshear_scale() -> None:
    assert resolve_smallshear_scale(0.0, 0, ramp_cycles=4) == 0.0
    assert resolve_smallshear_scale(1.5, 3, ramp_cycles=4, constant=True) == 1.5
    assert resolve_smallshear_scale(2.0, 0, ramp_cycles=4, fa_ramping=True) == pytest.approx(2.0)
    assert resolve_smallshear_scale(2.0, 2, ramp_cycles=4, fa_ramping=True) == pytest.approx(1.0)
    assert resolve_smallshear_scale(2.0, 4, ramp_cycles=4, fa_ramping=True) == 0.0
    assert resolve_smallshear_scale(
        2.0, 4, ramp_cycles=4, total_cycles=8, fa_ramping=False
    ) == pytest.approx(1.0)


def test_resolve_relax_schedule() -> None:
    assert resolve_relax_schedule(1) == (5, 4, 1)
    assert resolve_relax_schedule(2) == (10, 8, 2)
    with pytest.raises(ValueError):
        resolve_relax_schedule(0)


def test_rank_dock_poses() -> None:
    assert rank_dock_poses([]) == []
    entries = [
        {"clone": 1, "dSASA": 1000.0, "interface_energy": -10.0, "sc": 0.60},
        {"clone": 2, "dSASA": 1500.0, "interface_energy": -25.0, "sc": 0.75},
        {"clone": 3, "dSASA": 800.0, "interface_energy": -5.0, "sc": 0.50},
    ]
    ranked = rank_dock_poses(entries)
    assert [r["clone"] for r in ranked] == [2, 1, 3]
    assert ranked[0]["rank_score"] > ranked[1]["rank_score"] > ranked[2]["rank_score"]


def test_compute_dissociation_metrics() -> None:
    curves = [
        {0.0: -20.0, 2.0: -10.0, 4.0: 0.0},
        {0.0: -18.0, 2.0: -8.0, 4.0: 0.0},
    ]
    per_dist, summary = compute_dissociation_metrics(curves, [4.0, 0.0, 2.0])
    assert [row["distance"] for row in per_dist] == [0.0, 2.0, 4.0]
    assert per_dist[0]["mean_dg"] == pytest.approx(-19.0)
    assert summary["mean_bound_dg_reu"] == pytest.approx(-19.0)
    # Trapezoid AUC: clone1 = 0.5*(-20-10)*2 + 0.5*(-10+0)*2 = -40; clone2 = -34; mean = -37
    assert summary["mean_auc_reu_ang"] == pytest.approx(-37.0)


def test_parse_mutate_and_saturate_and_aa_list() -> None:
    assert parse_mutate_variants(["E166A F85W,", "A:53A+B:53A"]) == [
        ["E166A", "F85W"],
        ["A:53A", "B:53A"],
    ]
    assert parse_saturate_groups("A53 B53, A54+B54") == [["A53", "B53"], ["A54", "B54"]]
    with pytest.raises(ValueError):
        parse_mutate_variants(" , ")
    with pytest.raises(ValueError):
        parse_saturate_groups("")

    aas = parse_aa_list("A,C,D,A", "C")
    assert aas == ["A", "D"]
    with pytest.raises(ValueError, match="Invalid amino acid"):
        parse_aa_list("AX", None)
    with pytest.raises(ValueError, match="No target amino acids"):
        parse_aa_list("A", "A")


def test_build_exports() -> None:
    # 1. build_score_export (single-pose summary)
    score_res = {
        "mode": "single",
        "scorefxn_name": "ref2015_cart",
        "total_score": -123.4,
        "terms": {"fa_atr": -200.0, "fa_rep": 30.0},
    }
    s_rows, s_json = build_score_export(score_res, input_pdb="wt.pdb", include_input=True)
    assert len(s_rows) == 1
    assert s_rows[0]["input_pdb"] == "wt.pdb"
    assert s_json["total_score"] == -123.4

    # 2. build_mutate_export
    mut_res = {
        "variants": [
            {
                "tag": "A10G",
                "wt_score": -100.0,
                "mut_score": -102.0,
                "ddg": -2.0,
                "mut_site_ddg": -1.5,
                "shell_ddg": -0.5,
                "d_ref": 0.1,
                "d_fa_rep": -0.2,
                "ca_rmsd": 0.05,
                "sidechains": [
                    {
                        "label": "A:ALA10GLY",
                        "chain": "A",
                        "pdb_num": "10",
                        "chis": [60.0],
                        "contacts_4A": 5,
                    }
                ],
            }
        ]
    }
    m_rows, m_json = build_mutate_export(mut_res, input_pdb="wt.pdb")
    assert len(m_rows) == 1
    assert m_rows[0]["variant"] == "A10G"
    assert m_rows[0]["ddg"] == -2.0
    assert m_json["input_pdb"] == "wt.pdb"

    # 3. build_sample_interface_export (empty and populated with lightweight fake pose)
    empty_rows, empty_json = build_sample_interface_export(
        None,
        [],
        input_pdb="complex.pdb",  # type: ignore[arg-type]
    )
    assert empty_rows == []
    assert empty_json["interfaces"] == {}

    fake_pdb_info = SimpleNamespace(
        chain=lambda idx: "A" if idx == 1 else "B",
        number=lambda idx: idx * 10,
        icode=lambda idx: " ",
    )

    def _fake_res(_idx: int) -> SimpleNamespace:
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

    fake_pose = SimpleNamespace(
        pdb_info=lambda: fake_pdb_info,
        residue=_fake_res,
        chain=lambda idx: 1 if idx == 1 else 2,
    )
    clone_metrics = [
        {
            "A-B interface": {
                "chains": (["A"], ["B"]),
                "complexed_score": -120.0,
                "group_a_score_sep": -60.0,
                "group_b_score_sep": -50.0,
                "separated_score": -110.0,
                "interface_ΔG": -10.0,
                "size": 2,
                "composition": {"hydrophobic": 1, "polar": 1, "charged": 0},
                "per_residue_ΔG": {1: -5.0, 2: -5.0},
                "per_residue_pair_ΔG": {1: -4.0, 2: -4.0},
                "per_residue_reorg_ΔG": {1: -1.0, 2: -1.0},
            }
        }
    ]
    si_rows, si_json = build_sample_interface_export(
        fake_pose,
        clone_metrics,
        input_pdb="complex.pdb",  # type: ignore[arg-type]
    )
    assert [r["clone"] for r in si_rows] == [1, "mean", "sd"]
    assert si_rows[0]["interface_dG"] == -10.0
    assert "A-B interface" in si_json["interfaces"]

    # 4. build_dissociate_export
    dissoc_res = {
        "per_distance": [
            {"distance": 0.0, "replicate_dgs": [-10.0], "mean_dg": -10.0, "sd_dg": 0.0}
        ],
        "clone_curves": [{0.0: -10.0}],
        "summary": {"mean_bound_dg_reu": -10.0},
    }
    d_rows, d_json = build_dissociate_export(
        dissoc_res, input_pdb="complex.pdb", group_a=["A"], group_b=["B"], ref_distance=250.0
    )
    assert len(d_rows) == 1
    assert d_rows[0]["clone_1_dG"] == -10.0
    assert d_json["num_clones"] == 1

    # 5. build_dock_export
    dock_entry = {
        "clone": 1,
        "interface_energy": -15.0,
        "sc": 0.72,
        "dSASA": 1200.0,
        "nres_int": 24,
        "hbond_bb": -2.0,
        "fa_rep": 12.0,
        "rmsd": 0.4,
        "total_score": -300.0,
        "rank_score": 0.9,
    }
    dk_rows, dk_json = build_dock_export(
        {"ranked_poses": [dock_entry], "best_metrics": dock_entry},
        input_pdb="complex.pdb",
        output_pdb="complex_docked.pdb",
    )
    assert len(dk_rows) == 1
    assert dk_rows[0]["rank"] == 1
    assert dk_rows[0]["interface_energy"] == -15.0
    assert dk_rows[0]["sc"] == 0.72
    assert dk_rows[0]["hbond_bb"] == -2.0
    assert "i_e" not in dk_rows[0]
    assert "s_c" not in dk_rows[0]
    assert "hb_bb" not in dk_rows[0]
    assert dk_json["best_clone"] == 1

    # 6. build_relax_export
    fake_prepared = SimpleNamespace(
        input_pdb_path="wt.pdb",
        scorefxn_name="ref2015_cart",
        score_waters=False,
        relax_history=[
            {
                "cycle": 0,
                "fa_rep_weight": 0.55,
                "coord_weight": 1.0,
                "alpha": 1.0,
                "smallshear_scale": 0.0,
                "total_score": -100.0,
                "delta_initial": 0.0,
                "delta_prev": 0.0,
                "rmsd": {"ca_rmsd": 0.0},
                "terms": {"fa_rep": 20.0},
            },
            {
                "cycle": 1,
                "fa_rep_weight": 0.55,
                "coord_weight": 1.0,
                "alpha": 0.5,
                "smallshear_scale": 0.0,
                "total_score": -110.0,
                "delta_initial": -10.0,
                "delta_prev": -10.0,
                "rmsd": {"ca_rmsd": 0.12},
                "terms": {"fa_rep": 15.0},
            },
        ],
    )
    r_rows, r_json = build_relax_export(fake_prepared, output_pdb="wt_relaxed.pdb")
    assert len(r_rows) == 2
    assert r_json["summary"]["total_delta"] == -10.0
    assert r_json["num_cycles"] == 1


def test_build_score_export_ddg() -> None:
    per_residue = [
        {
            "chain": "A",
            "residue": "A:50",
            "wt_label": "VAL50",
            "mut_label": "VAL50",
            "wt": -2.0,
            "mut": -0.8,
            "ddg": 1.2,
            "d_ref": 0.0,
            "ddg_no_ref": 1.2,
            "d_fa_atr": 0.5,
            "d_fa_rep": 0.4,
            "d_fa_sol": 0.1,
            "d_fa_elec": 0.1,
            "d_hbond": 0.0,
            "d_fa_dun": 0.1,
            "is_mutated": False,
            "in_shell": False,
        },
        {
            "chain": "A",
            "residue": "A:10",
            "wt_label": "ALA10",
            "mut_label": "GLY10",
            "wt": -3.0,
            "mut": -3.5,
            "ddg": -0.5,
            "d_ref": 0.2,
            "ddg_no_ref": -0.7,
            "d_fa_atr": -0.2,
            "d_fa_rep": -0.3,
            "d_fa_sol": -0.1,
            "d_fa_elec": 0.0,
            "d_hbond": 0.0,
            "d_fa_dun": -0.1,
            "is_mutated": True,
            "in_shell": True,
        },
        {
            "chain": "A",
            "residue": "A:12",
            "wt_label": "LEU12",
            "mut_label": "LEU12",
            "wt": -4.0,
            "mut": -6.0,
            "ddg": -2.0,
            "d_ref": 0.0,
            "ddg_no_ref": -2.0,
            "d_fa_atr": -1.0,
            "d_fa_rep": -0.5,
            "d_fa_sol": -0.2,
            "d_fa_elec": -0.1,
            "d_hbond": -0.1,
            "d_fa_dun": -0.1,
            "is_mutated": False,
            "in_shell": True,
        },
    ]
    base_res = {
        "mode": "ddg",
        "scorefxn_name": "ref2015_cart",
        "wt_score": -100.0,
        "mut_score": -101.3,
        "total_ddg": -1.3,
        "mut_site_ddg": -0.5,
        "mut_site_d_ref": 0.2,
        "shell_cutoff": 8.0,
        "shell_ddg": -2.0,
        "remote_ddg": 1.2,
        "ca_rmsd": 0.15,
        "per_residue": per_residue,
    }

    # Case A: summary mode without interface_comparison
    rows_a, json_a = build_score_export(
        base_res, input_pdb="wt.pdb", mut_pdb="mut.pdb", show_per_residue=False
    )
    assert len(rows_a) == 1
    assert rows_a[0]["total_ddg"] == -1.3
    assert rows_a[0]["shell_ddg"] == -2.0
    assert rows_a[0]["mut_site_ddg"] == -0.5
    assert rows_a[0]["remote_ddg"] == 1.2
    assert rows_a[0]["ca_rmsd"] == 0.15
    assert "wt_ie" not in rows_a[0]
    assert "per_residue" not in json_a
    assert json_a["mut_pdb"] == "mut.pdb"

    # Case B: summary mode with interface_comparison
    ic_res = {
        **base_res,
        "interface_comparison": {
            "wt": {"interface_energy": -15.0},
            "mut": {"interface_energy": -18.5},
            "ddg_ie": -3.5,
            "d_sc": 0.04,
            "d_dsasa": 120.0,
        },
    }
    rows_b, _json_b = build_score_export(
        ic_res, input_pdb="wt.pdb", mut_pdb="mut.pdb", show_per_residue=False
    )
    assert len(rows_b) == 1
    assert rows_b[0]["wt_ie"] == -15.0
    assert rows_b[0]["mut_ie"] == -18.5
    assert rows_b[0]["ddg_ie"] == -3.5
    assert rows_b[0]["d_sc"] == 0.04
    assert rows_b[0]["d_dsasa"] == 120.0

    # Case C: per-residue mode sorted MUT first, then descending abs(ddg)
    rows_c, json_c = build_score_export(
        base_res, input_pdb="wt.pdb", mut_pdb="mut.pdb", show_per_residue=True
    )
    assert len(rows_c) == 3
    assert [r["region"] for r in rows_c] == ["MUT", "SHELL", "REMOTE"]
    assert [r["residue"] for r in rows_c] == ["A:10", "A:12", "A:50"]
    assert [r["ddg"] for r in rows_c] == [-0.5, -2.0, 1.2]
    assert "per_residue" in json_c


def test_sinusoidal_ramp_returns_native_floats() -> None:
    vals = sinusoidal_ramp(0, 1, 5)
    assert all(type(v) is float for v in vals)
    single = sinusoidal_ramp(0, 1, 1)
    assert single == [1.0]
    assert type(single[0]) is float


def test_rank_dock_poses_nonfinite_and_all_nan() -> None:
    import math

    entries = [
        {"clone": 1, "dSASA": float("nan"), "interface_energy": -50.0, "sc": 0.9},
        {"clone": 2, "dSASA": 1000.0, "interface_energy": -20.0, "sc": 0.7},
        {"clone": 3, "dSASA": 1200.0, "interface_energy": -30.0, "sc": 0.8},
        {"clone": 4, "dSASA": 900.0, "interface_energy": float("inf"), "sc": 0.6},
    ]
    ranked = rank_dock_poses(entries)
    # Finite entries sort before any non-finite entry, and all rank_scores are finite.
    assert [r["clone"] for r in ranked[:2]] == [3, 2]
    assert set(r["clone"] for r in ranked[2:]) == {1, 4}
    assert all(math.isfinite(r["rank_score"]) for r in ranked)

    all_nan = [
        {"clone": 1, "dSASA": float("nan"), "interface_energy": float("nan"), "sc": float("nan")},
        {"clone": 2, "dSASA": float("inf"), "interface_energy": float("-inf"), "sc": float("nan")},
    ]
    ranked_nan = rank_dock_poses(all_nan)
    assert len(ranked_nan) == 2
    assert all(r["rank_score"] == 0.0 for r in ranked_nan)


def test_compute_dissociation_metrics_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError, match="clone_curves"):
        compute_dissociation_metrics([], [0.0, 5.0])
    with pytest.raises(ValueError, match="distances"):
        compute_dissociation_metrics([{0.0: -10.0}], [])


def test_build_dock_export_strips_pose_and_sample_export_includes_whole_body_residual() -> None:
    fake_pose_obj = object()
    entry1 = {
        "clone": 1,
        "interface_energy": -15.0,
        "sc": 0.72,
        "dSASA": 1100.0,
        "nres_int": 22,
        "hbond_bb": -2.0,
        "fa_rep": 10.0,
        "rmsd": 0.4,
        "total_score": -200.0,
        "rank_score": 0.9,
        "pose": fake_pose_obj,
    }
    _d_rows, d_json = build_dock_export(
        {"best_metrics": entry1, "ranked_poses": [entry1]},
        input_pdb="complex.pdb",
    )
    assert "pose" not in d_json["best_metrics"]
    assert all("pose" not in p for p in d_json["ranked_poses"])
    assert "pose" in entry1  # original dict not mutated

    fake_res = SimpleNamespace(
        is_ligand=lambda: False,
        is_metal=lambda: False,
        is_chromophore=lambda: False,
        is_virtual_residue=lambda: False,
        is_water=lambda: False,
        is_polymer=lambda: True,
        is_DNA=lambda: False,
        is_RNA=lambda: False,
        is_carbohydrate=lambda: False,
        has=lambda _a: True,
        nheavyatoms=lambda: 5,
        name1=lambda: "A",
        name3=lambda: "ALA",
    )
    fake_pdb_info = SimpleNamespace(chain=lambda _i: "A", number=lambda i: i, icode=lambda _i: " ")
    fake_pose = SimpleNamespace(pdb_info=lambda: fake_pdb_info, residue=lambda _i: fake_res)
    clone_metrics = [
        {
            "iface_A_B": {
                "chains": (["A"], ["B"]),
                "complexed_score": -100.0,
                "group_a_score_sep": -45.0,
                "group_b_score_sep": -40.0,
                "separated_score": -85.0,
                "interface_ΔG": -15.0,
                "interface_res_sum": -14.0,
                "non_interface_reorg": -0.75,
                "whole_body_residual": -0.25,
                "size": 1,
                "composition": {"hydrophobic": 1, "polar": 0, "charged": 0},
                "per_residue_ΔG": {1: -14.0},
                "per_residue_pair_ΔG": {1: -13.0},
                "per_residue_reorg_ΔG": {1: -1.0},
            }
        }
    ]
    _s_rows, s_json = build_sample_interface_export(
        fake_pose, clone_metrics, input_pdb="complex.pdb"
    )
    clone_rec = s_json["interfaces"]["iface_A_B"]["clones"][0]
    assert clone_rec["whole_body_residual"] == pytest.approx(-0.25)
