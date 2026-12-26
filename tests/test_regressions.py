from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.constants import WATER_RESIDUES as ROSETTA_WATER_RESIDUES
from engine import format_table, print_rmsd_report


def _load_script_module(mod_name: str):
    return importlib.import_module(f"protocols.{mod_name}")


def _make_digit_chain_pose() -> SimpleNamespace:
    """Build a minimal fake multi-chain pose containing chains 'A' and '1'."""
    records = {
        1: ("A", 10, " ", "A", "ALA"),
        2: ("1", 23, " ", "G", "GLY"),
        3: ("1", 123, " ", "V", "VAL"),
    }
    pdb_map = {(c, n, ic): idx for idx, (c, n, ic, _, _) in records.items()}

    pdb_info = SimpleNamespace(
        chain=lambda idx: records[idx][0],
        number=lambda idx: records[idx][1],
        icode=lambda idx: records[idx][2],
        pdb2pose=lambda c, n, ic=" ": pdb_map.get((c, n, ic), 0),
    )

    def _res(idx: int) -> SimpleNamespace:
        _, _, _, aa1, aa3 = records[idx]
        return SimpleNamespace(
            name=lambda: aa3,
            name3=lambda: aa3,
            name1=lambda: aa1,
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
        total_residue=lambda: len(records),
        residue=_res,
    )


@pytest.mark.openmm
def test_water_residues_derived_from_rosetta_constants() -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from prep.reformat import WATER_RESIDUES as REFORMAT_WATER_RESIDUES

    assert ROSETTA_WATER_RESIDUES <= REFORMAT_WATER_RESIDUES
    assert {"TIP3", "T3P", "SOL", "SPC", "DOD", "H2O"} <= REFORMAT_WATER_RESIDUES


@pytest.mark.pyrosetta
def test_digit_chain_123_ambiguity_fixed() -> None:
    pytest.importorskip("pyrosetta")
    from engine import (
        _parse_site_fields,
        pdb_labels_to_indices,
        resolve_site_token,
    )

    assert _parse_site_fields("123") == ("num", ("123", None))
    assert _parse_site_fields("1:23") == ("colon", ("1", None, "23", None))
    assert _parse_site_fields("1G23") == ("two", ("1", "G", "23", None))

    pose = _make_digit_chain_pose()
    with pytest.raises(ValueError, match="lacks chain ID"):
        pdb_labels_to_indices(pose, ["123"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no chain ID"):
        resolve_site_token(pose, "123")  # type: ignore[arg-type]

    assert pdb_labels_to_indices(pose, ["1:23"]) == [2]  # type: ignore[arg-type]
    assert resolve_site_token(pose, "1:23") == (2, "1", "23")  # type: ignore[arg-type]
    assert resolve_site_token(pose, "1G23") == (2, "1", "23")  # type: ignore[arg-type]


def test_format_table_rule_and_alignments() -> None:
    rendered = format_table(("ColA", "Val"), [("x", "1.23"), ("longer", "45.67")])
    lines = rendered.splitlines()
    assert len(lines) == 4
    assert lines[0] == "ColA    Val"
    assert lines[1] == "-" * len(lines[0])
    assert lines[2] == "x       1.23"
    assert lines[3] == "longer  45.67"

    no_rule = format_table(
        ("Rank", "ΔG"),
        [("1", "-5.20")],
        rule=False,
        sep=" ",
        alignments=("<", ">"),
        min_widths=(4, 6),
    )
    nr_lines = no_rule.splitlines()
    assert nr_lines == ["Rank     ΔG", "", "1     -5.20"]

    with_footer = format_table(
        ("ColA", "Val"),
        [("x", "1.23"), ("longer", "45.67")],
        footer_row=("Total score", "46.90"),
    )
    wf_lines = with_footer.splitlines()
    assert wf_lines == [
        "ColA         Val",
        "----------------",
        "x            1.23",
        "longer       45.67",
        "----------------",
        "Total score  46.90",
    ]

    footer_no_rule = format_table(
        ("ColA", "Val"),
        [("x", "1.23")],
        rule=False,
        footer_row=("Total", "1.23"),
    )
    assert footer_no_rule.splitlines() == [
        "ColA   Val",
        "",
        "x      1.23",
        "Total  1.23",
    ]


def test_print_rmsd_report_precomputed(capsys: pytest.CaptureFixture[str]) -> None:
    assert print_rmsd_report({"overall_heavy_rmsd": 0.0}) is False
    assert capsys.readouterr().out == ""

    shown = print_rmsd_report({"ca_rmsd": 0.25, "overall_heavy_rmsd": 0.42})
    assert shown is True
    out = capsys.readouterr().out
    assert "r.m.s.d. to input (Å):" in out
    assert "> Protein Cα (aligned)" in out
    assert ": 0.250" in out
    assert "> Overall complex heavy : 0.420" in out


@pytest.mark.openmm
def test_fail_fast_quench_iter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from prep.solvate import solvate_fixed_pose

    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    with pytest.raises(ValueError, match="--quench-iter must be >= -1"):
        solvate_fixed_pose(str(dummy_pdb), quench_iterations=-2)

    mod = _load_script_module("process")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-process", str(dummy_pdb), "--quench-iter", "-2"])
    with pytest.raises(ValueError, match="--quench-iter must be >= -1"):
        mod.main()


@pytest.mark.pyrosetta
def test_fail_fast_min_ddg_score_and_mutate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("pyrosetta")
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    score_mod = _load_script_module("score")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-score", str(dummy_pdb), "--min-ddg", "-0.1"])
    with pytest.raises(ValueError, match="--min-ddg must be >= 0"):
        score_mod.main()

    mutate_mod = _load_script_module("mutate")
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--min-ddg", "-0.5"],
    )
    with pytest.raises(ValueError, match="--min-ddg must be >= 0"):
        mutate_mod.main()


@pytest.mark.pyrosetta
def test_fail_fast_tether_stddev_dock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("pyrosetta")
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    dock_mod = _load_script_module("dock")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-dock", str(dummy_pdb), "--tether-stddev", "0"])
    with pytest.raises(ValueError, match="--tether-stddev must be > 0"):
        dock_mod.main()

    with pytest.raises(ValueError, match="--tether-stddev must be > 0"):
        dock_mod.define_protocol(
            SimpleNamespace(), group_a=["A"], group_b=["B"], tether_stddev=-1.0
        )
