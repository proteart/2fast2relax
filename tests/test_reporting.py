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
    assert summary == "\n".join(
        [
            "coordinate = 301",
            "interface = 24",
            "metal = 4",
            "angles = 6",
            "dihedrals = 4",
            "basepair = 12",
            "coplanarity = 6",
            "chromophore = 2",
            "chromophore angles = 4",
            "chromophore omegas = 2",
            "coordinate = off",
        ]
    )
    assert format_constraints_summary({"metal": (0, 0, 0), "disabled": ["metal"]}) == "metal = off"
    assert (
        format_constraints_summary({"coord": 12, "metal": (2, 0, 0)})
        == "coordinate = 12\nmetal = 2"
    )
    assert format_constraints_summary(
        {"coord": 495, "iface": 9, "metal": (8, 12, 11), "basepair": (0, 0)}
    ) == "\n".join(
        [
            "coordinate = 495",
            "interface = 9",
            "metal = 8",
            "angles = 12",
            "dihedrals = 11",
        ]
    )


def test_format_rmsd_summary_lines() -> None:
    assert format_rmsd_summary_lines({}) == []
    assert format_rmsd_summary_lines({"ca_rmsd": 0.25, "overall_heavy_rmsd": 0.4}) == [
        ("RMSD", "Cα = 0.250 Å\nComplex = 0.400 Å")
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
            "\n".join(
                [
                    "Cα = 0.123 Å",
                    "Protein = 0.234 Å",
                    "Chromophore = 0.010 Å",
                    "Nucleic = 0.300 Å",
                    "Ligand = 0.400 Å",
                    "Complex = 0.500 Å",
                ]
            ),
        ),
        (
            "Contacts",
            "Ligand polar Δd = 0.050 / 0.120 Å\nMetal Δd = 0.020 / 0.040 Å",
        ),
    ]


def test_format_prep_summary_lines() -> None:
    assert format_prep_summary_lines({}) == []
    ps = {
        "n_residues": 200,
        "chains": ["A (185 protein)", "B (ATP)", "C (14 HOH)"],
        "waters_mode": "structural",
        "waters_kept": 14,
        "waters_removed": 86,
        "metal_swaps": ["HIS A:63 -> HIS_D"],
        "chromophores": ["CRO A:66"],
        "ptms": ["SEP A:42"],
        "params": ["ATP.params"],
    }
    rows = format_prep_summary_lines(ps)
    assert rows == [
        (
            "Pose",
            "\n".join(
                [
                    "200 residues",
                    "A (185 protein)",
                    "B (ATP)",
                    "C (14 HOH)",
                ]
            ),
        ),
        (
            "Preparation",
            "\n".join(
                [
                    "kept 14 waters (86 pruned)",
                    "metal swaps HIS A:63 -> HIS_D",
                    "chromophore CRO A:66",
                    "PTMs SEP A:42",
                    "parameters ATP.params",
                ]
            ),
        ),
    ]
    prefixed = format_prep_summary_lines(ps, label_prefix="Wildtype")
    assert len(prefixed) == 1
    assert prefixed[0][0] == "Wildtype"
    assert "200 residues\nA (185 protein)" in prefixed[0][1]
    assert "kept 14 waters (86 pruned)" in prefixed[0][1]

    ps_with_name = {"input_name": "wt_pose.cif", **ps}
    assert format_prep_summary_lines(ps_with_name) == rows
    prefixed_named = format_prep_summary_lines(ps_with_name, label_prefix="Wildtype")
    assert len(prefixed_named) == 1
    assert prefixed_named[0][0] == "Wildtype"
    assert prefixed_named[0][1].startswith("wt_pose.cif\n200 residues\nA (185 protein)")

    excl = format_prep_summary_lines(
        {"waters_mode": "excluded", "waters_kept": 0, "waters_removed": 5}
    )
    assert excl == [("Preparation", "kept 0 waters (5 stripped)")]

    kept_all = format_prep_summary_lines(
        {"waters_mode": "all", "waters_kept": 12, "waters_removed": 0}
    )
    assert kept_all == [("Preparation", "kept 12 waters (all)")]

    singular = format_prep_summary_lines(
        {"n_residues": 1, "waters_mode": "structural", "waters_kept": 1, "waters_removed": 5}
    )
    assert singular == [("Pose", "1 residue"), ("Preparation", "kept 1 water (5 pruned)")]

    singular_all = format_prep_summary_lines(
        {"waters_mode": "all", "waters_kept": 1, "waters_removed": 0}
    )
    assert singular_all == [("Preparation", "kept 1 water (all)")]


def test_prepare_pose_metal_swaps_chain_prefix(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
    tmp_path: Path,
) -> None:
    prep_mod = import_with_pyrosetta_stub("engine.prepare")

    class _FakeRes:
        def __init__(self, name3: str = "CYS", *, is_virt: bool = False) -> None:
            self._name3 = name3
            self._is_virt = is_virt

        def is_virtual_residue(self) -> bool:
            return self._is_virt

        def name3(self) -> str:
            return self._name3

    class _FakePDBInfo:
        def __init__(self, mapping: dict[int, tuple[str, int, str]]) -> None:
            self._mapping = mapping

        def chain(self, idx: int) -> str:
            return self._mapping[idx][0]

        def number(self, idx: int) -> int:
            return self._mapping[idx][1]

        def icode(self, idx: int) -> str:
            return self._mapping[idx][2]

    class _FakePose:
        def __init__(self, pdb_info: _FakePDBInfo | None) -> None:
            self._pdb_info = pdb_info
            self._residues = [
                _FakeRes("CYS"),
                _FakeRes("CYS"),
                _FakeRes("HIS"),
                _FakeRes("HIS"),
                _FakeRes("VRT", is_virt=True),
            ]

        def total_residue(self) -> int:
            return len(self._residues)

        def residue(self, idx: int) -> _FakeRes:
            return self._residues[idx - 1]

        def num_chains(self) -> int:
            return 2

        def chain_begin(self, c: int) -> int:
            return 1 if c == 1 else 2

        def chain_end(self, c: int) -> int:
            return 1 if c == 1 else 4

        def clone(self) -> _FakePose:
            return self

        def pdb_info(self) -> _FakePDBInfo | None:
            return self._pdb_info

    dummy_pdb = tmp_path / "homodimer.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    monkeypatch.setattr(prep_mod, "discover_rosetta_params", lambda _p, **_kw: [])
    monkeypatch.setattr(prep_mod, "discover_fixed_chromophore_remarks", lambda _p: set())
    monkeypatch.setattr(prep_mod, "init_pyrosetta", lambda *_a, **_kw: None)
    monkeypatch.setattr(prep_mod, "addVirtualResAsRoot", lambda _p: None)
    monkeypatch.setattr(prep_mod, "AtomID", lambda a, r: (a, r))
    monkeypatch.setattr(prep_mod, "build_fold_tree", lambda _p, _v: None)
    monkeypatch.setattr(prep_mod, "is_water", lambda _r: False)
    monkeypatch.setattr(prep_mod, "is_chromophore", lambda _r: False)
    monkeypatch.setattr(prep_mod, "is_ptm", lambda _r: False)
    monkeypatch.setattr(prep_mod, "get_coordinating_residues", lambda *_a, **_kw: set())
    monkeypatch.setattr(prep_mod, "get_pocket_residues", lambda *_a, **_kw: set())
    monkeypatch.setattr(prep_mod, "_summarize_chain_tags", lambda *_a, **_kw: ["A (2 protein)"])

    def _fake_deprot(_pose, *, swaps_out=None, **_kw) -> None:
        if swaps_out is not None:
            swaps_out.extend(
                [
                    (1, "CYS:disulfide", "CYZ"),
                    (2, "CYS", "CYZ"),
                    (3, "HIS", "HIS_D"),
                    (4, "HIS", "HIS_D"),
                ]
            )

    monkeypatch.setattr(prep_mod, "deprotonate_all_coordinating_residues", _fake_deprot)

    pdb_info = _FakePDBInfo(
        {
            1: ("A", 86, " "),
            2: ("B", 86, " "),
            3: ("A", 63, "A"),
            4: (" ", 63, " "),
        }
    )
    monkeypatch.setattr(prep_mod, "load_pose", lambda *_a, **_kw: _FakePose(pdb_info))

    prepared = prep_mod.prepare_pose(
        str(dummy_pdb),
        waters="all",
        init_scorefunctions=False,
        verbose=False,
    )
    assert prepared.prep_summary["metal_swaps"] == [
        "CYS A:86 -> CYZ",
        "CYS B:86 -> CYZ",
        "HIS A:63A -> HIS_D",
        "HIS 63 -> HIS_D",
    ]
    rows = format_prep_summary_lines({"metal_swaps": prepared.prep_summary["metal_swaps"][:2]})
    assert rows == [("Preparation", "metal swaps CYS A:86 -> CYZ, CYS B:86 -> CYZ")]

    monkeypatch.setattr(prep_mod, "load_pose", lambda *_a, **_kw: _FakePose(None))
    prepared_no_info = prep_mod.prepare_pose(
        str(dummy_pdb),
        waters="all",
        init_scorefunctions=False,
        verbose=False,
    )
    assert prepared_no_info.prep_summary["metal_swaps"] == [
        "CYS 1 -> CYZ",
        "CYS 2 -> CYZ",
        "HIS 3 -> HIS_D",
        "HIS 4 -> HIS_D",
    ]


def test_export_summary_and_batch_exporter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert format_export_summary(None, 0, None) is None
    assert format_export_summary(None, 0, "b.json") == "b.json"
    assert format_export_summary("a.csv", 1, None) == "a.csv (1 row)"
    assert format_export_summary("a.csv", 2, None) == "a.csv (2 rows)"
    assert format_export_summary("a.csv", 3, "b.json") == "a.csv (3 rows)\nb.json"

    csv_single = tmp_path / "single.csv"
    json_single = tmp_path / "single.json"
    summary = emit_export(
        [{"x": 1}],
        {"x": 1},
        output_csv=str(csv_single),
        output_json=str(json_single),
    )
    assert summary == f"{csv_single} (1 row)\n{json_single}"
    assert capsys.readouterr().out == ""
    assert csv_single.is_file() and json_single.is_file()

    csv_direct = tmp_path / "direct.csv"
    json_direct = tmp_path / "direct.json"
    single_exp = BatchExporter(str(csv_direct), str(json_direct), is_batch=False, verbose=True)
    direct_summary = single_exp.add([{"x": 1}], {"x": 1})
    assert direct_summary == f"{csv_direct} (1 row)\n{json_direct}"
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
    assert "=== AB - SCORE DECOMPOSITION ===\n\n" in out_iter
    assert "A + B (complexed)" in out_iter
    assert "-100.00 REU" in out_iter
    assert "-55.00 REU" in out_iter
    assert "-35.00 REU" in out_iter
    assert "non-interface reorganization" in out_iter
    assert "Reorganization" in out_iter
    assert "['A']" not in out_iter

    print_interface_summary_report(pose, iface_cfg, [iface_metrics], show_per_residue=True)  # type: ignore[arg-type]
    out_sum = capsys.readouterr().out
    assert "=== INTERFACE SAMPLING SUMMARY ===\n\n" in out_sum
    assert "ENSEMBLE SUMMARY" not in out_sum
    assert "median = " in out_sum
    assert "minimum = " in out_sum
    assert "maximum = " in out_sum
    assert "SD (REU)" in out_sum
    assert "['A']" not in out_sum

    print_dissociation_summary_report(
        [{"distance": 0.0, "mean_dg": -10.0, "sd_dg": 0.5}],
        {
            "mean_bound_dg_reu": -10.0,
            "sd_bound_dg_reu": 0.5,
            "mean_gradient_dg_reu": -4.0,
            "sd_gradient_dg_reu": 0.2,
            "mean_auc_reu_ang": -20.0,
            "sd_auc_reu_ang": 1.0,
        },
    )
    out_diss = capsys.readouterr().out
    assert "=== PER-DISTANCE DISSOCIATION ANALYSIS SUMMARY ===\n\n" in out_diss
    assert "Distance (Å)  Mean ΔG (REU)  SD (REU)" in out_diss
    assert "REU·Å" in out_diss
    assert "> Bound ΔG" in out_diss

    print_dock_summary_report(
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
        winner_rows=[
            ("Best", "Clone 1"),
            ("Score", "-120.000 REU (ref2015_cart)"),
        ],
    )
    out_dock = capsys.readouterr().out
    assert "=== POSE DOCKING SUMMARY ===\n\n" in out_dock
    assert "Energy (REU)" in out_dock
    assert "Rank score" in out_dock
    assert "#1" not in out_dock
    assert "Clone #1" not in out_dock
    assert "   1      1" in out_dock
    assert "> Best  : Clone 1" in out_dock
    assert "> Score : -120.000 REU (ref2015_cart)" in out_dock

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
    assert "=== PER-RESIDUE ENERGY BREAKDOWN ===\n\n" in out_pr
    assert "Score (REU)" in out_pr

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
    assert "=== WHOLE-POSE ΔΔG DECOMPOSITION ===\n\n" in out_ddg
    assert "ΔΔG (REU)" in out_ddg
    assert "1 residue" in out_ddg
    assert "5 residues" in out_ddg
    assert "> Mutated (1)" in out_ddg
    assert "=== PER-RESIDUE ΔΔG BREAKDOWN ===\n\n" in out_ddg
    assert "Mutated" in out_ddg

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
    assert "=== POSE MUTAGENESIS SUMMARY ===\n\n" in out_mut
    assert "Score (REU)" in out_mut
    assert "ΔΔG (REU)" in out_mut
    assert "G (chi = -, 3 contacts)" in out_mut
    assert "> Best : A10G (ΔΔG = -1.20 REU)" in out_mut

    wt_m = {
        "interface_energy": -10.0,
        "sc": 0.65,
        "dSASA": 1000.0,
        "nres_int": 20,
        "hbond_bb": -1.0,
        "fa_rep": 8.0,
    }
    print_interface_comparison(wt_m)
    out_ic1 = capsys.readouterr().out
    assert "=== INTERFACE METRICS ===\n\n" in out_ic1
    assert "> Interface energy" in out_ic1

    mut_m = {**wt_m, "interface_energy": -12.0}
    print_interface_comparison(wt_m, mut_m)
    out_ic2 = capsys.readouterr().out
    assert "=== INTERFACE ΔΔG COMPARISON ===\n\n" in out_ic2
    assert "Wildtype" in out_ic2
    assert "Shape complementarity" in out_ic2


def test_init_pyrosetta_is_silent_and_mutes_init_tracers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import sys
    import types

    calls: list[tuple[tuple, dict]] = []

    def _fake_init(*args, **kwargs) -> None:
        calls.append((args, kwargs))

    already_had_pyrosetta = "pyrosetta" in sys.modules
    saved_engine_mods = {
        name: mod for name, mod in sys.modules.items() if name.startswith("engine.")
    }

    if not already_had_pyrosetta:
        try:
            importlib.import_module("pyrosetta")
            already_had_pyrosetta = True
        except ImportError:
            pass

    if already_had_pyrosetta:
        import pyrosetta

        prepare_mod = importlib.import_module("engine.prepare")
        monkeypatch.setattr(prepare_mod, "init", _fake_init)
        monkeypatch.setattr(pyrosetta.rosetta.basic, "was_init_called", lambda: False)
        prepare_mod.init_pyrosetta()
    else:
        placeholder = type("_Placeholder", (), {})

        class _StubModule(types.ModuleType):
            def __getattr__(self, name: str):
                if name.startswith("__") and name.endswith("__"):
                    raise AttributeError(name)
                return placeholder

        fake_pyrosetta = _StubModule("pyrosetta")
        fake_pyrosetta.init = _fake_init  # type: ignore[attr-defined]
        fake_rosetta = _StubModule("pyrosetta.rosetta")
        fake_rosetta.basic = types.SimpleNamespace(was_init_called=lambda: False)  # type: ignore[attr-defined]
        fake_pyrosetta.rosetta = fake_rosetta  # type: ignore[attr-defined]

        submodules = (
            "pyrosetta.rosetta.core",
            "pyrosetta.rosetta.core.chemical",
            "pyrosetta.rosetta.core.conformation",
            "pyrosetta.rosetta.core.id",
            "pyrosetta.rosetta.core.kinematics",
            "pyrosetta.rosetta.core.pose",
            "pyrosetta.rosetta.core.pose.metrics",
            "pyrosetta.rosetta.core.scoring",
            "pyrosetta.rosetta.core.scoring.constraints",
            "pyrosetta.rosetta.core.scoring.func",
            "pyrosetta.rosetta.core.scoring.dssp",
            "pyrosetta.rosetta.core.scoring.sasa",
            "pyrosetta.rosetta.core.scoring.hbonds",
            "pyrosetta.rosetta.core.select",
            "pyrosetta.rosetta.core.select.residue_selector",
            "pyrosetta.rosetta.protocols",
            "pyrosetta.rosetta.protocols.analysis",
            "pyrosetta.rosetta.protocols.moves",
            "pyrosetta.rosetta.protocols.rigid",
            "pyrosetta.rosetta.utility",
            "pyrosetta.rosetta.numeric",
            "pyrosetta.rosetta.numeric.geometry",
        )
        try:
            monkeypatch.setitem(sys.modules, "pyrosetta", fake_pyrosetta)
            monkeypatch.setitem(sys.modules, "pyrosetta.rosetta", fake_rosetta)
            for mod_name in submodules:
                monkeypatch.setitem(sys.modules, mod_name, _StubModule(mod_name))
            prepare_mod = importlib.import_module("engine.prepare")
            prepare_mod.init_pyrosetta()
        finally:
            for name in list(sys.modules):
                if name.startswith("engine.") and name not in saved_engine_mods:
                    sys.modules.pop(name, None)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs.get("silent") is True
    flags = args[0]
    assert "-mute " in flags
    assert "core.conformation.Conformation" in flags
    assert "core.io.mmcif.cif_reader" in flags
    assert "core.pose.util" in flags
    assert "core.init" in flags
    assert "basic.random.init_random_generator" in flags
    assert "core.conformation.Conformation" in prepare_mod.PYROSETTA_MUTE_CHANNELS
    assert "core.io.mmcif.cif_reader" in prepare_mod.PYROSETTA_MUTE_CHANNELS
    assert "core.pose.util" in prepare_mod.PYROSETTA_MUTE_CHANNELS
    assert "core.init" in prepare_mod.PYROSETTA_MUTE_CHANNELS
    assert "basic.random.init_random_generator" in prepare_mod.PYROSETTA_MUTE_CHANNELS


def test_protocol_output_section_and_stream_table_contracts() -> None:
    root = Path(__file__).resolve().parent.parent

    dock_src = (root / "protocols" / "dock.py").read_text(encoding="utf-8")
    assert "WINNER & OUTPUT" not in dock_src
    assert "Clone #" not in dock_src
    assert "f\"Clone {best['clone']}\"" in dock_src
    assert 'print_section("OUTPUT")' in dock_src

    relax_src = (root / "protocols" / "relax.py").read_text(encoding="utf-8")
    assert 'print_section("CONSTRAINED RELAXATION SUMMARY")' in relax_src
    assert 'print_section("OUTPUT")' in relax_src

    mutate_src = (root / "protocols" / "mutate.py").read_text(encoding="utf-8")
    assert 'headers = ["Variant", "Score (REU)", "ΔΔG (REU)", "ΔShell", "Δfa_rep"]' in mutate_src
    assert 'headers.append("Sidechain")' not in mutate_src
    assert 'rows.append(("Best"' not in mutate_src
    assert 'print_section("OUTPUT")' in mutate_src

    from core.console import StreamTable

    hdrs = [
        "Variant",
        "Score (REU)",
        "ΔΔG (REU)",
        "ΔShell",
        "Δfa_rep",
        "ΔEnergy",
        "ΔShape",
        "ΔSASA",
    ]
    table = StreamTable(hdrs, [len(h) for h in hdrs], ["<", ">", ">", ">", ">", ">", ">", ">"])
    header_line, rule_line = table.header_lines()
    assert header_line == "Variant  Score (REU)  ΔΔG (REU)  ΔShell  Δfa_rep  ΔEnergy  ΔShape  ΔSASA"
    assert rule_line == "-" * len(header_line)
    assert len(rule_line) == 72

    reporting_src = (root / "engine" / "reporting.py").read_text(encoding="utf-8")
    assert '"Rank"' in reporting_src and '"Sidechain"' in reporting_src


def test_relax_use_pymol_forwarding_and_quiet_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    relax_proto = import_with_pyrosetta_stub("protocols.relax")

    # 1. define_protocol forwards use_pymol, defaulting to prepared.pmm is not None
    captured: list[bool] = []

    def _capture_relax(prepared, **kwargs):
        captured.append(kwargs["use_pymol"])
        return prepared.pose

    with monkeypatch.context() as mp:
        mp.setattr(relax_proto, "run_constrained_relax", _capture_relax)
        relax_proto.define_protocol(SimpleNamespace(pose="p", pmm=object()))
        relax_proto.define_protocol(SimpleNamespace(pose="p", pmm=None))
        relax_proto.define_protocol(SimpleNamespace(pose="p", pmm=object()), use_pymol=False)
        relax_proto.define_protocol(SimpleNamespace(pose="p", pmm=None), use_pymol=True)
    assert captured == [True, False, False, True]
    capsys.readouterr()

    # 2. Quiet mode emits 0 stdout bytes
    def _make_prepared():
        return SimpleNamespace(
            pose=SimpleNamespace(),
            initial=SimpleNamespace(),
            input_pdb_path="input.pdb",
            scorefxn_name="ref2015_cart",
            score_waters=False,
            pmm=None,
            prep_summary={"n_residues": 10, "chains": ["A (10 protein)"]},
            relax_history=[],
        )

    monkeypatch.setattr(relax_proto, "prepare_pose", lambda *_a, **_kw: _make_prepared())
    monkeypatch.setattr(relax_proto, "run_constrained_relax", lambda p, **_kw: p.pose)
    monkeypatch.setattr(relax_proto, "dump_prepared_pose", lambda _p, out_p, **_kw: out_p)

    relax_proto.run_protocol(
        "input.pdb",
        protocol_kwargs={"verbose": False},
    )
    assert capsys.readouterr().out == ""


def test_pdb_labels_and_interface_metrics_warning_gating(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    ops_mod = import_with_pyrosetta_stub("engine.operations")
    scoring_mod = import_with_pyrosetta_stub("engine.scoring")

    # 1. pdb_labels_to_indices: silent under verbose=False, > [WARN] : under verbose=True
    pose = _make_fake_pose()
    pose.total_residue = lambda: 2
    pose.pdb_info().pdb2pose = lambda _c, _n, _ic=" ": 0

    assert ops_mod.pdb_labels_to_indices(pose, ["A999", "metals", "???"], verbose=False) == []
    assert capsys.readouterr().out == ""

    assert ops_mod.pdb_labels_to_indices(pose, ["A999", "metals", "???"], verbose=True) == []
    warn_lines = capsys.readouterr().out.splitlines()
    assert len(warn_lines) == 3
    assert all(line.startswith("> [WARN] : ") for line in warn_lines)
    assert all("Warning:" not in line for line in warn_lines)

    # 2. compute_interface_metrics: silent under verbose=False, > [WARN] : under verbose=True
    fake_energies = SimpleNamespace(
        residue_total_energy=lambda _i: -1.0,
        energy_graph=lambda: SimpleNamespace(find_energy_edge=lambda _a, _b: None),
    )
    fake_subpose = SimpleNamespace(energies=lambda: fake_energies)
    fake_sfxn = SimpleNamespace(
        get_nonzero_weighted_scoretypes=lambda: [],
        weights=lambda: {},
    )
    monkeypatch.setattr(
        scoring_mod,
        "get_residues_by_chain",
        lambda _p, grp: {1} if grp == ["A"] else {2},
    )
    monkeypatch.setattr(
        scoring_mod,
        "_score_subpose_with_map",
        lambda _p, idxs, _s: (-2.0, fake_subpose, sorted(set(idxs))),
    )
    monkeypatch.setattr(
        scoring_mod,
        "residue_composition",
        lambda _idxs, _sub: {"hydrophobic": 0, "polar": 0, "charged": 0},
    )

    iface_cfg = {"interface_A_B": {"group_a": ["A"], "group_b": ["B"]}}
    iface_res = {"interface_A_B": {"residues": [1, 2, 99]}}

    scoring_mod.compute_interface_metrics(
        pose, pose, iface_cfg, iface_res, fake_sfxn, verbose=False
    )
    assert capsys.readouterr().out == ""

    scoring_mod.compute_interface_metrics(pose, pose, iface_cfg, iface_res, fake_sfxn, verbose=True)
    out = capsys.readouterr().out
    assert out.startswith("> [WARN] : 1 residues could not be mapped into subpose")
    assert "Warning:" not in out


def test_relax_schedule_banner_smallshear(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    relax_proto = import_with_pyrosetta_stub("protocols.relax")

    def _make_prepared():
        return SimpleNamespace(
            pose=SimpleNamespace(),
            initial=SimpleNamespace(),
            input_pdb_path="input.pdb",
            scorefxn_name="ref2015_cart",
            score_waters=False,
            pmm=None,
            prep_summary={"n_residues": 10, "chains": ["A (10 protein)"]},
            relax_history=[],
        )

    monkeypatch.setattr(relax_proto, "prepare_pose", lambda *_a, **_kw: _make_prepared())
    monkeypatch.setattr(relax_proto, "run_constrained_relax", lambda p, **_kw: p.pose)
    monkeypatch.setattr(relax_proto, "dump_prepared_pose", lambda _p, out_p, **_kw: out_p)

    # 1. smallshear = 0 omits smallshear from > Schedule :
    relax_proto.run_protocol(
        "input.pdb",
        protocol_kwargs={"verbose": True, "smallshear": 0.0},
    )
    out_off = capsys.readouterr().out
    assert "> Schedule      : full relax\n" in out_off
    assert "                  10 cycles (scale = 2)\n" in out_off
    assert "smallshear" not in out_off

    # 2. smallshear = 1.0 emits smallshear (scale = 1) flush-aligned under > Schedule :
    relax_proto.run_protocol(
        "input.pdb",
        protocol_kwargs={"verbose": True, "smallshear": 1.0},
    )
    out_on = capsys.readouterr().out
    assert (
        "> Schedule      : full relax\n"
        "                  10 cycles (scale = 2)\n"
        "                  smallshear (scale = 1)\n"
    ) in out_on

    # 3. smallshear = 0.5, smallshear_constant = True emits smallshear (scale = 0.5, constant)
    relax_proto.run_protocol(
        "input.pdb",
        protocol_kwargs={"verbose": True, "smallshear": 0.5, "smallshear_constant": True},
    )
    out_const = capsys.readouterr().out
    assert (
        "> Schedule      : full relax\n"
        "                  10 cycles (scale = 2)\n"
        "                  smallshear (scale = 0.5, constant)\n"
    ) in out_const


def test_shared_banner_formatters() -> None:
    from engine.config import ConstraintConfig
    from engine.export import build_score_export
    from engine.reporting import (
        format_jitter_line,
        format_mobility_summary,
        format_relax_schedule_lines,
        format_restraint_overrides,
        format_scorefunction_label,
    )

    # 1. Scorefunction label vs raw export schema
    assert format_scorefunction_label("ref2015_cart") == "ref2015_cart"
    assert (
        format_scorefunction_label("ref2015_cart", score_waters=True)
        == "ref2015_cart (with waters)"
    )
    rows, payload = build_score_export(
        {
            "mode": "ddg",
            "scorefxn_name": "ref2015_cart",
            "wt_score": -100.0,
            "mut_score": -98.0,
            "total_ddg": 2.0,
        },
        input_pdb="in.pdb",
        mut_pdb="mut.pdb",
    )
    assert rows[0]["scorefxn"] == "ref2015_cart"
    assert payload["scorefxn_name"] == "ref2015_cart"

    # 2. format_prep_summary_lines defaults vs non-default prep overrides
    default_ps = {
        "n_residues": 100,
        "chains": ["A (100 protein)"],
        "deprotonate_coordinating": True,
        "pocket_cutoff": 4.0,
    }
    assert format_prep_summary_lines(default_ps) == [("Pose", "100 residues\nA (100 protein)")]

    overridden_ps = {
        "n_residues": 100,
        "chains": ["A (100 protein)"],
        "waters_mode": "excluded",
        "waters_removed": 0,
        "deprotonate_coordinating": False,
        "pocket_cutoff": 6.0,
    }
    prep_dict = dict(format_prep_summary_lines(overridden_ps))
    assert prep_dict["Preparation"] == "waters = none\ndeprotonation = off\npocket cutoff = 6 Å"

    all_zero_ps = {"waters_mode": "all", "waters_kept": 0}
    assert dict(format_prep_summary_lines(all_zero_ps))["Preparation"] == "waters = all"

    # 3. format_relax_schedule_lines defaults vs overrides
    assert format_relax_schedule_lines(
        leading_lines=("full relax",), num_cycles=10, relax_scale=2
    ) == ["full relax", "10 cycles (scale = 2)"]

    full_overrides = format_relax_schedule_lines(
        leading_lines=("full relax",),
        num_cycles=5,
        relax_scale=1,
        torsion_only=True,
        backbone_only=True,
        reference="current",
        smallshear=0.5,
        smallshear_constant=True,
        torsion_max_iter=100,
        cartesian_max_iter=40,
        tolerance=1e-5,
        seed=7,
        threads=4,
        use_pymol=True,
        extra_flags="-ex2",
        trailing_lines=("dump = all cycles",),
    )
    assert full_overrides == [
        "full relax",
        "5 cycles (scale = 1)",
        "mode = torsion",
        "dof = backbone",
        "reference = current",
        "smallshear (scale = 0.5, constant)",
        "minimizer = 100/40 iters, tol = 1e-05",
        "dump = all cycles",
        "seed = 7",
        "threads = 4",
        "pymol = on",
        "extra flags = -ex2",
    ]

    # 4. format_mobility_summary
    assert format_mobility_summary(None, None, None) is None
    assert format_mobility_summary([], [], None) is None
    assert format_mobility_summary(None, None, None, default_scope="all residues") == "all residues"
    assert (
        format_mobility_summary(None, ["B:1"], None, default_scope="all residues")
        == "all residues\nfixed = B:1"
    )
    assert (
        format_mobility_summary(["A:10", "A:12"], ["B:1"], 8.0)
        == "mobile = A:10, A:12\nfixed = B:1\nshell <= 8 Å"
    )
    assert (
        format_mobility_summary(["A:10"], ["B:1"], 8.0, default_scope="all residues")
        == "mobile = A:10\nfixed = B:1\nshell <= 8 Å"
    )

    # 5. format_restraint_overrides
    assert format_restraint_overrides(None) is None
    assert format_restraint_overrides(ConstraintConfig()) is None
    cc_over = ConstraintConfig(
        coordinate_scale=None,
        add_coordinate=False,
        interface_scale=0.0,
        scale_pocket=2.0,
        scale_ligand=None,
        add_metal=False,
        add_basepair=False,
    )
    assert format_restraint_overrides(cc_over) == (
        "coordinate = off\ninterface = harmonic\npocket = 2x\nligand = off\nmetal = off\nbasepair = off"
    )

    # 6. format_jitter_line
    assert format_jitter_line(1.0, 5.0, 1.0) == "jitter = 1 Å / 5°"
    assert format_jitter_line(1.0, 5.0, 2.0) == "jitter = 2 Å / 10° (scale = 2)"
    assert format_jitter_line(1.0, 5.0, 0.0) == "jitter = off"


def test_protocol_banner_permutations(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    import importlib
    import sys
    import types

    from engine.config import ConstraintConfig, RelaxConfig

    # 1. relax: overridden full relax with score_waters, mobility, restraints, and runtime flags
    relax_proto = import_with_pyrosetta_stub("protocols.relax")
    prep_relax = SimpleNamespace(
        pose=SimpleNamespace(),
        initial=SimpleNamespace(),
        input_pdb_path="8AF0.cif",
        scorefxn_name="ref2015_cart",
        score_waters=True,
        pmm=object(),
        prep_summary={
            "n_residues": 50,
            "chains": ["A (50 protein)"],
            "deprotonate_coordinating": False,
            "pocket_cutoff": 6.0,
            "seed": 42,
            "threads": 4,
            "use_pymol": True,
        },
        relax_history=[],
    )
    captured_define_kw: dict[str, object] = {}
    orig_define = relax_proto.define_protocol

    def _capture_define(prepared, **kw):
        captured_define_kw.clear()
        captured_define_kw.update(kw)
        return orig_define(prepared, **kw)

    monkeypatch.setattr(relax_proto, "prepare_pose", lambda *_a, **_kw: prep_relax)
    monkeypatch.setattr(relax_proto, "define_protocol", _capture_define)
    monkeypatch.setattr(relax_proto, "run_constrained_relax", lambda p, **_kw: p.pose)
    monkeypatch.setattr(relax_proto, "dump_prepared_pose", lambda _p, out_p, **_kw: out_p)

    relax_proto.run_protocol(
        "8AF0.cif",
        dump_all=True,
        protocol_kwargs={
            "verbose": True,
            "relax_config": RelaxConfig(relax_scale=1, torsion_only=True, reference="initial"),
            "constraint_config": ConstraintConfig(add_coordinate=False, coordinate_scale=None),
            "mobile_residues": ["A:10"],
            "shell_cutoff": 8.0,
        },
    )
    out_r_full = capsys.readouterr().out
    assert "relax_config" not in captured_define_kw
    assert "constraint_config" not in captured_define_kw
    assert captured_define_kw["relax_scale"] == 1
    assert captured_define_kw["torsion_only"] is True
    assert captured_define_kw["reference"] == "initial"
    assert captured_define_kw["add_coordinate"] is False
    assert captured_define_kw["coordinate_scale"] is None
    assert "> Scorefunction : ref2015_cart (with waters)\n" in out_r_full
    assert "deprotonation = off" in out_r_full
    assert "pocket cutoff = 6 Å" in out_r_full
    assert "mode = torsion" in out_r_full
    assert "reference = initial" in out_r_full
    assert "dump = all cycles" in out_r_full
    assert "seed = 42" in out_r_full
    assert "threads = 4" in out_r_full
    assert "pymol = on" in out_r_full
    assert "> Mobility      : mobile = A:10\n" in out_r_full
    assert "> Restraints    : coordinate = off\n" in out_r_full

    # Default mobility displays explicitly as 'all residues'
    relax_proto.run_protocol(
        "8AF0.cif",
        protocol_kwargs={"verbose": True},
    )
    out_r_default = capsys.readouterr().out
    assert "> Mobility      : all residues\n" in out_r_default

    # Explicit flat kwargs are not clobbered by relax_config / constraint_config
    relax_proto.run_protocol(
        "8AF0.cif",
        protocol_kwargs={
            "verbose": False,
            "relax_config": RelaxConfig(relax_scale=1, torsion_only=True),
            "constraint_config": ConstraintConfig(add_coordinate=False, coordinate_scale=None),
            "relax_scale": 3,
            "add_coordinate": True,
        },
    )
    assert "relax_config" not in captured_define_kw
    assert "constraint_config" not in captured_define_kw
    assert captured_define_kw["relax_scale"] == 3
    assert captured_define_kw["torsion_only"] is True
    assert captured_define_kw["add_coordinate"] is True
    assert captured_define_kw["coordinate_scale"] is None

    # 2. score: single + --ddg banner permutations
    score_proto = import_with_pyrosetta_stub("protocols.score")
    monkeypatch.setattr(
        score_proto, "score_pose_dry", lambda *_a, **_kw: (-50.0, SimpleNamespace(), None)
    )
    monkeypatch.setattr(
        score_proto,
        "score_and_report_dry",
        lambda *_a, **_kw: (-50.0, [], {"fa_atr": -60.0, "fa_rep": 10.0}, {}),
    )
    monkeypatch.setattr(score_proto, "compute_per_residue_energies", lambda *_a, **_kw: [])
    monkeypatch.setattr(score_proto, "print_per_residue_energy_report", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        score_proto,
        "compute_pose_ddg",
        lambda *_a, **_kw: {
            "scorefxn_name": "ref2015_cart",
            "wt_score": -50.0,
            "mut_score": -48.0,
            "ddg": 2.0,
            "mutated_residues": [],
            "shell_cutoff": 10.0,
            "shell_ddg": 1.5,
            "per_residue_ddg": [],
        },
    )
    monkeypatch.setattr(score_proto, "print_pose_ddg_report", lambda *_a, **_kw: None)

    score_proto.define_protocol(
        prep_relax,
        show_per_residue=True,
        top_n=0,
        verbose=True,
    )
    out_sc = capsys.readouterr().out
    assert "> Scorefunction : ref2015_cart (with waters)\n" in out_sc
    assert "per-residue (top = all)" in out_sc
    assert "seed = 42" in out_sc
    assert "threads = 4" in out_sc

    prep_mut = SimpleNamespace(**{**vars(prep_relax), "input_pdb_path": "8AF0_mut.cif"})
    score_proto.define_protocol(
        prep_relax,
        prepared_mut=prep_mut,
        shell_cutoff=10.0,
        min_abs_ddg=0.5,
        verbose=True,
    )
    out_ddg = capsys.readouterr().out
    assert "> Wildtype      : 8AF0.cif\n" in out_ddg
    assert "> Mutant        : 8AF0_mut.cif\n" in out_ddg
    assert "> Scorefunction : ref2015_cart (with waters)\n" in out_ddg
    assert "shell <= 10 Å" in out_ddg
    assert "min |ΔΔG| = 0.5" in out_ddg

    # 3. process: _format_process_options and _format_quench_label via lightweight stubs
    saved_mods = {
        k: sys.modules.get(k)
        for k in (
            "openmm",
            "openmm.app",
            "openmm.unit",
            "scipy",
            "scipy.spatial",
            "setup",
            "setup.params",
            "setup.reformat",
            "setup.solvate",
        )
    }
    try:
        fake_mm = types.ModuleType("openmm")
        fake_mm.app = types.ModuleType("openmm.app")  # type: ignore[attr-defined]
        fake_mm.unit = types.ModuleType("openmm.unit")  # type: ignore[attr-defined]
        fake_scipy = types.ModuleType("scipy")
        fake_spatial = types.ModuleType("scipy.spatial")
        fake_spatial.cKDTree = object  # type: ignore[attr-defined]
        fake_setup = types.ModuleType("setup")
        fake_setup.__path__ = [str(Path(__file__).resolve().parent.parent / "setup")]  # type: ignore[attr-defined]
        fake_params = types.ModuleType("setup.params")
        fake_params.register_unknown_ligands = lambda *_a, **_kw: None  # type: ignore[attr-defined]

        class _AnyMod(types.ModuleType):
            def __getattr__(self, _name: str):
                return set()

        fake_reformat = _AnyMod("setup.reformat")
        for k, v in (
            ("openmm", fake_mm),
            ("openmm.app", fake_mm.app),
            ("openmm.unit", fake_mm.unit),
            ("scipy", fake_scipy),
            ("scipy.spatial", fake_spatial),
            ("setup", fake_setup),
            ("setup.params", fake_params),
            ("setup.reformat", fake_reformat),
        ):
            sys.modules[k] = v
        sys.modules.pop("setup.solvate", None)
        solvate_mod = importlib.import_module("setup.solvate")

        assert solvate_mod._format_process_options() == [
            "pH = 7.4",
            "renumber = per-chain",
            "padding = 1 nm",
            "shell = 0.5 nm",
        ]
        solv_off = solvate_mod._format_process_options(solvate=False, structural_waters=False)
        assert "solvation = off" in solv_off
        assert not any(x.startswith(("padding", "shell")) for x in solv_off)

        struct_opts = solvate_mod._format_process_options(
            solvate=True,
            structural_waters=True,
            target_model=2,
            water_chain_override="W",
            strip_buffers=False,
            strip_glycans=True,
            strip_heterogens=True,
            replace_nonstandard=False,
            strip_waters=False,
            add_h=False,
            emit_params=False,
            max_loop_length=5,
            keep_het={"ATP", "MG"},
            ionic_strength_molar=0.3,
            seed=7,
        )
        assert "hydration = structural" in struct_opts
        assert not any(x.startswith("shell =") for x in struct_opts)
        for expected in (
            "ionic strength = 0.3 M",
            "model = 2",
            "water chain = W",
            "buffers = keep",
            "glycans = exclude",
            "heterogens = exclude",
            "nonstandards = keep",
            "input waters = keep",
            "addh = off",
            "params = off",
            "max loop = 5",
            "whitelist = ATP, MG",
            "seed = 7",
        ):
            assert expected in struct_opts

        assert solvate_mod._format_quench_label(-1) == "quench = off"
        assert solvate_mod._format_quench_label(0) == "quench = converged"
        assert solvate_mod._format_quench_label(1000) == "quench = 1000"
    finally:
        for k, orig in saved_mods.items():
            if orig is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig


def test_singular_count_formatting(
    import_with_pyrosetta_stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify singular counts (1 clone, 1 variant, 1 contact, 1 residue, 1 cycle) avoid plural -s."""
    from engine.reporting import format_relax_schedule_lines

    assert format_relax_schedule_lines(num_cycles=1) == ["1 cycle"]
    assert format_relax_schedule_lines(num_cycles=1, relax_scale=1) == ["1 cycle (scale = 1)"]

    # Interface size = 1 residue
    pose = _make_fake_pose()
    iface_cfg = {"A_B": {"group_a": ["A"], "group_b": ["B"]}}
    iface_metrics = {
        "A_B": {
            "chains": (["A"], ["B"]),
            "complexed_score": -100.0,
            "group_a_score_sep": -45.0,
            "group_b_score_sep": -45.0,
            "separated_score": -90.0,
            "interface_ΔG": -10.0,
            "per_residue_ΔG": {1: -10.0},
            "per_residue_pair_ΔG": {1: -8.0},
            "per_residue_reorg_ΔG": {1: -2.0},
            "interface_res_sum": -10.0,
            "non_interface_reorg": 0.0,
            "whole_body_residual": 0.0,
            "size": 1,
            "composition": {"hydrophobic": 1, "polar": 0, "charged": 0},
        }
    }
    print_interface_iteration_report(pose, iface_cfg, iface_metrics, show_per_residue=True)
    out_iface = capsys.readouterr().out
    assert "> Size        : 1 residue\n" in out_iface
    assert "1 residues" not in out_iface

    # Mutation table with 1 contact
    print_mutation_ensemble_report(
        [
            {
                "tag": "A10G",
                "mut_score": -100.0,
                "ddg": -1.0,
                "shell_ddg": -0.5,
                "d_fa_rep": 0.0,
                "sidechains": [
                    {"chain": "A", "pdb_num": "10", "mut_aa1": "G", "chis": [], "contacts_4A": 1}
                ],
            }
        ]
    )
    out_mut_tbl = capsys.readouterr().out
    assert "G (chi = -, 1 contact)" in out_mut_tbl
    assert "1 contacts" not in out_mut_tbl

    # Protocol banners with singular counts (1 clone, 1 residue, 1 variant)
    class _StopAfterBanner(RuntimeError):
        pass

    def _stop(*_a, **_kw):
        raise _StopAfterBanner

    fake_pose = SimpleNamespace(
        clone=lambda: fake_pose,
        fold_tree=lambda *_a: None,
        total_residue=lambda: 2,
    )
    prepared = SimpleNamespace(
        pose=fake_pose,
        initial=fake_pose,
        virtual_root=3,
        input_pdb_path="1abc.cif",
        chain_ids=["A", "B"],
        scorefxn_name="ref2015_cart",
        score_waters=False,
        base_scorefxn_cartesian=SimpleNamespace(),
        base_scorefxn_torsion=SimpleNamespace(),
        coordinating_res_indices=[],
        pocket_res_indices=[],
        chromophore_res_indices=[],
        pmm=None,
        prep_summary={"n_residues": 1, "chains": ["A (1 protein)"]},
    )

    sample_proto = import_with_pyrosetta_stub("protocols.sample")
    monkeypatch.setattr(sample_proto, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    monkeypatch.setattr(sample_proto, "build_interface_fold_tree", lambda *_a, **_kw: (None, 1, 2))
    monkeypatch.setattr(sample_proto, "score_and_report_dry", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sample_proto, "collect_group_interface_residues", lambda *_a, **_kw: ({}, [1])
    )
    monkeypatch.setattr(sample_proto, "build_separated_interface_dict", lambda *_a, **_kw: {})
    monkeypatch.setattr(sample_proto, "resolve_mobility_selection", _stop)
    with pytest.raises(_StopAfterBanner):
        sample_proto.define_protocol(prepared, group_a="A", group_b="B", num_clones=1, verbose=True)
    out_sample = capsys.readouterr().out
    assert "1 clone\n" in out_sample
    assert "1 clones" not in out_sample
    assert "(1 residue, cutoff =" in out_sample
    assert "1 residues" not in out_sample

    dissoc_proto = import_with_pyrosetta_stub("protocols.dissociate")
    monkeypatch.setattr(dissoc_proto, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    monkeypatch.setattr(dissoc_proto, "build_interface_fold_tree", lambda *_a, **_kw: (None, 1, 2))
    monkeypatch.setattr(dissoc_proto, "score_and_report_dry", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        dissoc_proto, "collect_group_interface_residues", lambda *_a, **_kw: ({}, [1])
    )
    monkeypatch.setattr(dissoc_proto, "build_separated_interface_dict", lambda *_a, **_kw: {})
    monkeypatch.setattr(dissoc_proto, "resolve_mobility_selection", _stop)
    with pytest.raises(_StopAfterBanner):
        dissoc_proto.define_protocol(
            prepared,
            group_a="A",
            group_b="B",
            num_clones=1,
            distances=[2.0],
            verbose=True,
        )
    out_dissoc = capsys.readouterr().out
    assert "1 clone\n" in out_dissoc
    assert "1 clones" not in out_dissoc
    assert "(1 residue, cutoff =" in out_dissoc
    assert "2 points (0..2 Å)" in out_dissoc

    dock_proto = import_with_pyrosetta_stub("protocols.dock")
    monkeypatch.setattr(dock_proto, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    monkeypatch.setattr(dock_proto, "build_interface_fold_tree", lambda *_a, **_kw: (None, 1, 2))
    monkeypatch.setattr(dock_proto, "score_and_report_dry", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        dock_proto,
        "ScoreFunctionFactory",
        SimpleNamespace(create_score_function=lambda *_a: SimpleNamespace()),
    )
    monkeypatch.setattr(
        dock_proto,
        "_build_interface_dock_runner",
        lambda *_a, **_kw: (1, 0.0, [], None, _stop, 1),
    )
    monkeypatch.setattr(dock_proto, "extract_subpose_by_chains", _stop)
    with pytest.raises(_StopAfterBanner):
        dock_proto.define_protocol(
            prepared, group_a="A", group_b="B", num_clones=1, jitter_scale=0.0, verbose=True
        )
    out_dock = capsys.readouterr().out
    assert "1 clone\n" in out_dock
    assert "1 clones" not in out_dock
    assert "(1 residue, cutoff =" in out_dock

    mutate_proto = import_with_pyrosetta_stub("protocols.mutate")
    prepared.chromophore_res_indices = set()
    prepared.coordinating_res_indices = set()
    monkeypatch.setattr(mutate_proto, "reset_score_weights", lambda *_a, **_kw: SimpleNamespace())
    monkeypatch.setattr(
        mutate_proto,
        "ScoreFunctionFactory",
        SimpleNamespace(create_score_function=lambda *_a: SimpleNamespace()),
    )
    monkeypatch.setattr(mutate_proto, "resolve_mobility_selection", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        mutate_proto,
        "get_residue_sets",
        lambda *_a, **_kw: {
            "chromophore": set(),
            "virtual": set(),
            "water": set(),
            "metal": set(),
            "ligand": set(),
        },
    )
    fake_pose.residue = lambda _i: SimpleNamespace(name1=lambda: "A")
    monkeypatch.setattr(mutate_proto, "parse_mutate_variants", lambda _s: [["A:10G"]])
    monkeypatch.setattr(
        mutate_proto,
        "resolve_mutation_token",
        lambda _p, _tok, **_kw: (1, "A", "10", "G"),
    )
    fake_pose.remove_constraints = _stop
    monkeypatch.setattr(mutate_proto, "validate_mutation_target", lambda *_a, **_kw: None)
    with pytest.raises(_StopAfterBanner):
        mutate_proto.define_protocol(prepared, mutate=["A:10G"], verbose=True)
    out_mutate = capsys.readouterr().out
    assert "1 variant\n" in out_mutate
    assert "1 variants" not in out_mutate


def test_interface_protocols_verbose_banner_order(
    import_with_pyrosetta_stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from core.console import print_section

    class _StopAfterInit(RuntimeError):
        pass

    def _stop(*_a, **_kw):
        raise _StopAfterInit

    def _fake_print_ft(_pose, _vroot) -> None:
        print_section("INTERFACE FOLD TREE")
        print("Jump 1 : virtual (3) -> A (1)")

    def _fake_score(*_a, leading_blank: bool = False, verbose: bool = True, **_kw) -> None:
        if verbose:
            print_section("SCORE DECOMPOSITION", leading_blank=leading_blank)
            print("Total score  -10.000")

    fake_pose = SimpleNamespace(
        clone=lambda: fake_pose,
        fold_tree=lambda *_a: None,
        total_residue=lambda: 2,
    )
    prepared = SimpleNamespace(
        pose=fake_pose,
        initial=fake_pose,
        virtual_root=3,
        input_pdb_path="1abc.cif",
        chain_ids=["A", "B"],
        scorefxn_name="ref2015_cart",
        score_waters=False,
        base_scorefxn_cartesian=SimpleNamespace(),
        base_scorefxn_torsion=SimpleNamespace(),
        coordinating_res_indices=[],
        pocket_res_indices=[],
        chromophore_res_indices=[],
        pmm=None,
        prep_summary={"n_residues": 2, "chains": ["A (1 protein)", "B (1 protein)"]},
    )

    for mod_name, extra_kw, stop_attr in (
        ("protocols.sample", {"num_clones": 1}, "resolve_mobility_selection"),
        (
            "protocols.dissociate",
            {"num_clones": 1, "distances": [2.0]},
            "resolve_mobility_selection",
        ),
        ("protocols.dock", {"num_clones": 1}, "extract_subpose_by_chains"),
    ):
        mod = import_with_pyrosetta_stub(mod_name)
        monkeypatch.setattr(mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
        monkeypatch.setattr(mod, "build_interface_fold_tree", lambda *_a, **_kw: (None, 1, 2))
        monkeypatch.setattr(mod, "print_interface_fold_tree", _fake_print_ft)
        monkeypatch.setattr(mod, "score_and_report_dry", _fake_score)
        if mod_name == "protocols.dock":
            monkeypatch.setattr(
                mod,
                "ScoreFunctionFactory",
                SimpleNamespace(create_score_function=lambda *_a: SimpleNamespace()),
            )
            monkeypatch.setattr(
                mod,
                "_build_interface_dock_runner",
                lambda *_a, **_kw: (1, 0.0, [], None, _stop, 1),
            )
        else:
            monkeypatch.setattr(
                mod, "collect_group_interface_residues", lambda *_a, **_kw: ({}, [1])
            )
            monkeypatch.setattr(mod, "build_separated_interface_dict", lambda *_a, **_kw: {})
        monkeypatch.setattr(mod, stop_attr, _stop)

        with pytest.raises(_StopAfterInit):
            mod.define_protocol(
                prepared,
                group_a="A",
                group_b="B",
                verbose=True,
                detailed=True,
                **extra_kw,
            )

        out = capsys.readouterr().out
        assert out.startswith("> Input"), f"{mod_name} must emit opening KV block first"
        assert "\n\n\n" not in out, f"{mod_name} emitted consecutive blank lines"
        idx_input = out.index("> Input")
        idx_ft = out.index("=== INTERFACE FOLD TREE ===")
        idx_sd = out.index("=== SCORE DECOMPOSITION ===")
        assert idx_input < idx_ft < idx_sd, f"{mod_name} wrong --verbose section order"


def test_apply_smallshear_moves_spacing_after_section_header(
    import_with_pyrosetta_stub,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from core.console import print_section

    relax_mod = import_with_pyrosetta_stub("engine.relaxation")

    class _FakeMover:
        def __init__(self, *_a, **_kw) -> None:
            pass

        def angle_max(self, *_a, **_kw) -> None:
            pass

        def apply(self, *_a, **_kw) -> None:
            pass

    monkeypatch.setattr(relax_mod, "ShearMover", _FakeMover)
    monkeypatch.setattr(relax_mod, "SmallMover", _FakeMover)

    fake_pose = SimpleNamespace(update_residue_neighbors=lambda: None)
    print_section("POSE DOCKING : CLONE 1/1")
    relax_mod.apply_smallshear_moves(
        fake_pose,
        SimpleNamespace(),
        [1, 2, 3, 4],
        1.0,
        leading_blank=False,
        trailing_blank=True,
        verbose=True,
    )
    print("Coordinates - 10 constraints added")

    out = capsys.readouterr().out
    assert "=== POSE DOCKING : CLONE 1/1 ===\n\nSmallShear (1x) - " in out
    assert "\n\nCoordinates - 10 constraints added\n" in out
    assert "\n\n\n" not in out


def test_print_dissociation_summary_report_empty_is_noop(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from engine.reporting import print_dissociation_summary_report

    print_dissociation_summary_report([], {})
    assert capsys.readouterr().out == ""


def test_print_interface_comparison_handles_float_nres_int(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from engine.reporting import print_interface_comparison

    wt_m = {
        "interface_energy": -10.0,
        "sc": 0.65,
        "dSASA": 1000.0,
        "nres_int": 20.0,
        "hbond_bb": -1.0,
        "fa_rep": 8.0,
    }
    mut_m = {**wt_m, "nres_int": 23.0}
    print_interface_comparison(wt_m, mut_m)
    out = capsys.readouterr().out
    assert "Interface residues" in out
    assert "+3" in out


def test_score_single_pose_emits_terms_and_json_export(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from engine.export import build_score_export

    score_proto = import_with_pyrosetta_stub("protocols.score")
    expected_terms = {"fa_atr": -60.0, "fa_rep": 10.0}
    seen_return_breakdown: list[bool] = []

    def _fake_score_and_report(*_a, **kw):
        seen_return_breakdown.append(bool(kw.get("return_breakdown")))
        return (-50.0, [], expected_terms, {})

    monkeypatch.setattr(
        score_proto, "score_pose_dry", lambda *_a, **_kw: (-50.0, SimpleNamespace(), None)
    )
    monkeypatch.setattr(score_proto, "score_and_report_dry", _fake_score_and_report)
    monkeypatch.setattr(score_proto, "compute_per_residue_energies", lambda *_a, **_kw: [])

    fake_prepared = SimpleNamespace(
        input_pdb_path="sample.cif",
        pose=SimpleNamespace(),
        scorefxn_name="ref2015_cart",
        score_waters=False,
        prep_summary={"scorefxn_name": "ref2015_cart"},
    )
    result = score_proto.define_protocol(fake_prepared, verbose=False)
    assert seen_return_breakdown == [True]
    assert result["mode"] == "single"
    assert result["terms"] == expected_terms

    _rows, json_payload = build_score_export(result, input_pdb="sample.cif")
    assert json_payload["terms"] == expected_terms
