from __future__ import annotations

import io
from pathlib import Path

import pytest

from core.console import (
    StreamTable,
    format_table,
    join_parts,
    kv_block,
    pluralize,
    print_kv_block,
    print_protocol_banner,
    print_section,
    print_warn,
    protocol_banner,
    section,
    warn,
)


def test_section_and_print_section() -> None:
    assert section("SUMMARY") == "=== SUMMARY ==="
    assert section("RELAX (10 cycles)") == "=== RELAX (10 cycles) ==="

    buf = io.StringIO()
    print_section("RESULTS", stream=buf)
    assert buf.getvalue() == "\n=== RESULTS ===\n\n"

    buf_no_blank = io.StringIO()
    print_section("START", leading_blank=False, trailing_blank=False, stream=buf_no_blank)
    assert buf_no_blank.getvalue() == "=== START ===\n"


def test_protocol_banner_and_print() -> None:
    assert protocol_banner("RELAX") == "=== 2FAST2RELAX : RELAX ==="
    assert (
        protocol_banner("RELAX", batch_count=3)
        == "=== 2FAST2RELAX : RELAX (BATCH, 3 STRUCTURES) ==="
    )

    buf = io.StringIO()
    print_protocol_banner("SCORE", stream=buf)
    assert buf.getvalue() == "\n=== 2FAST2RELAX : SCORE ===\n\n"

    buf_no_lead = io.StringIO()
    print_protocol_banner("SCORE", leading_blank=False, stream=buf_no_lead)
    assert buf_no_lead.getvalue() == "=== 2FAST2RELAX : SCORE ===\n\n"

    buf_batch = io.StringIO()
    print_protocol_banner(
        "DOCK", batch_count=2, leading_blank=True, trailing_blank=False, stream=buf_batch
    )
    assert buf_batch.getvalue() == "\n=== 2FAST2RELAX : DOCK (BATCH, 2 STRUCTURES) ===\n"


def test_kv_block_alignment_and_filtering() -> None:
    rows = [
        ("Input", "1abc.pdb"),
        ("SkipNone", None),
        ("SkipEmpty", ""),
        ("Output", "1abc_relaxed.pdb"),
    ]
    expected = "\n".join(
        [
            "> Input  : 1abc.pdb",
            "> Output : 1abc_relaxed.pdb",
        ]
    )
    assert kv_block(rows) == expected

    padded = kv_block(rows, min_label_width=10)
    assert padded == "\n".join(
        [
            "> Input      : 1abc.pdb",
            "> Output     : 1abc_relaxed.pdb",
        ]
    )

    wide = kv_block([("VeryLongLabelName", "val"), ("X", "y")])
    assert wide == "\n".join(
        [
            "> VeryLongLabelName : val",
            "> X                 : y",
        ]
    )

    assert kv_block([("A", None), ("B", "")]) == ""
    assert kv_block([]) == ""

    buf = io.StringIO()
    print_kv_block([("A", None)], stream=buf)
    assert buf.getvalue() == ""

    buf2 = io.StringIO()
    print_kv_block([("Key", "Value")], leading_blank=True, stream=buf2)
    assert buf2.getvalue() == "\n> Key : Value\n"


def test_kv_block_multiline_continuation_alignment() -> None:
    newline_block = kv_block(
        [
            ("Output", "/path/to/structure_relaxed.cif"),
            ("Export", "/path/to/export.csv (11 rows)\n/path/to/export.json"),
            ("Elapsed", "3m 7.21s"),
        ]
    )
    assert newline_block == "\n".join(
        [
            "> Output  : /path/to/structure_relaxed.cif",
            "> Export  : /path/to/export.csv (11 rows)",
            "            /path/to/export.json",
            "> Elapsed : 3m 7.21s",
        ]
    )
    cont_line = newline_block.splitlines()[2]
    assert cont_line.startswith(" " * (2 + len("Elapsed") + 3))
    assert ">" not in cont_line
    assert ":" not in cont_line

    seq_block = kv_block(
        [
            ("Structure", "/work/1ATP_processed.cif"),
            (
                "Parameters",
                ["/work/1ATP_processed_ATP.params", "   ", "", "/work/1ATP_processed_MG.params"],
            ),
            ("EmptySeq", ["", "   "]),
            ("Elapsed", "4.20 s"),
        ]
    )
    assert seq_block == "\n".join(
        [
            "> Structure  : /work/1ATP_processed.cif",
            "> Parameters : /work/1ATP_processed_ATP.params",
            "               /work/1ATP_processed_MG.params",
            "> Elapsed    : 4.20 s",
        ]
    )
    assert "EmptySeq" not in seq_block

    flat_block = kv_block(
        [
            ("Pose", "501 residues\nA (336 protein)\n   \nC (ATP)"),
            ("Schedule", ["full relax", "10 cycles (scale = 2)"]),
        ]
    )
    assert flat_block == "\n".join(
        [
            "> Pose     : 501 residues",
            "             A (336 protein)",
            "             C (ATP)",
            "> Schedule : full relax",
            "             10 cycles (scale = 2)",
        ]
    )
    assert "\t" not in flat_block


def test_warn_and_print_warn() -> None:
    assert warn("something happened") == "> [WARN] : something happened"
    assert warn("padded", label_width=8) == "> [WARN]   : padded"

    buf = io.StringIO()
    print_warn("check input", stream=buf)
    assert buf.getvalue() == "> [WARN] : check input\n"


def test_join_parts() -> None:
    assert join_parts("a", None, "", "b", "c") == "a \u00b7\u00b7\u00b7 b \u00b7\u00b7\u00b7 c"
    assert join_parts("x", "y", sep=", ") == "x, y"
    assert join_parts(None, "") == ""


def test_pluralize() -> None:
    assert pluralize(0, "clone") == "0 clones"
    assert pluralize(1, "clone") == "1 clone"
    assert pluralize(2, "clone") == "2 clones"
    assert pluralize(1, "point") == "1 point"
    assert pluralize(3, "point") == "3 points"
    assert pluralize(1, "variant") == "1 variant"
    assert pluralize(0, "water") == "0 waters"
    assert pluralize(1, "water") == "1 water"
    assert pluralize(0, "entry", "entries") == "0 entries"
    assert pluralize(1, "entry", "entries") == "1 entry"
    assert pluralize(4, "entry", "entries") == "4 entries"


def test_format_table_behavior() -> None:
    assert format_table([], []) == ""

    default_tbl = format_table(
        ["Name", "Value"],
        [["alpha", "1.2"], ["b", "34.56"]],
    )
    assert default_tbl == "\n".join(
        [
            "Name   Value",
            "------------",
            "alpha  1.2",
            "b      34.56",
        ]
    )

    single_col = format_table(["Item"], [["x"], ["yy"]], rule=False)
    assert single_col == "\n".join(["Item", "", "x", "yy"])

    aligned_tbl = format_table(
        ["Site", "ddG"],
        [["A1", "-1.2"], ["B20", "0.5"]],
        alignments=("<", ">"),
        min_widths=(6, 5),
        footer_row=("Total", "-0.7"),
    )
    assert aligned_tbl == "\n".join(
        [
            "Site      ddG",
            "-------------",
            "A1       -1.2",
            "B20       0.5",
            "-------------",
            "Total    -0.7",
        ]
    )

    left_last = format_table(
        ["ID", "Note"],
        [["1", "ok"], ["2", "a much longer note"]],
        alignments=("<", "<"),
    )
    ll_lines = left_last.splitlines()
    assert ll_lines == [
        "ID  Note",
        "----------------------",
        "1   ok",
        "2   a much longer note",
    ]
    assert all(line == line.rstrip() for line in ll_lines)


def test_stream_table() -> None:
    buf = io.StringIO()
    tbl = StreamTable(["ID", "Score"], widths=[1, 7], alignments=("<", ">"), stream=buf)
    assert tbl.widths == [2, 7]
    assert tbl.header_lines() == ["ID    Score", "-----------"]
    assert tbl.format_row(["1", "-12.34"]) == "1    -12.34"

    tbl.print_header()
    tbl.print_row(["1", "-12.34"])
    tbl.print_row(["22", "0.50"])
    assert buf.getvalue() == "\n".join(
        [
            "",
            "ID    Score",
            "-----------",
            "1    -12.34",
            "22     0.50",
            "",
        ]
    )

    buf_no_blank = io.StringIO()
    tbl2 = StreamTable(["A"], widths=[3], alignments=("<",), stream=buf_no_blank)
    assert tbl2.format_row(["x"]) == "x"
    tbl2.print_header(leading_blank=False)
    assert buf_no_blank.getvalue() == "A\n---\n"

    with pytest.raises(ValueError, match="alignments"):
        StreamTable(["A", "B"], widths=[2, 2], alignments=("<",))


def test_pytest_conftest_terminal_formatting(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    mini_test = tmp_path / "test_mini.py"
    mini_test.write_text("def test_ok() -> None:\n    assert True\n", encoding="utf-8")

    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    base_cmd = [sys.executable, "-m", "pytest", "-p", "tests.conftest", str(mini_test)]

    # 1. Verbose run (-v): leading blank, blank after header, aligned wrapped executable, single trailing blank
    proc_v = subprocess.run(
        [*base_cmd, "-v"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_v.returncode == 0, proc_v.stderr
    out_v = proc_v.stdout
    assert out_v.startswith("\n=")
    lines = out_v.splitlines()
    assert lines[0] == ""
    assert "test session starts" in lines[1]
    assert lines[2] == ""
    plat_idx = next(i for i, ln in enumerate(lines) if ln.startswith("platform "))
    plat_line = lines[plat_idx]
    exe_line = lines[plat_idx + 1]
    assert f" -- {sys.executable}" not in plat_line
    assert exe_line.endswith(f" -- {sys.executable}")
    assert "\t" not in exe_line
    assert exe_line.find(" -- ") == plat_line.find(" -- ")
    assert out_v.endswith("\n\n")
    assert not out_v.endswith("\n\n\n")

    # 2. Quiet run (-q): no extra leading or trailing blank lines
    proc_q = subprocess.run(
        [*base_cmd, "-q"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_q.returncode == 0, proc_q.stderr
    assert not proc_q.stdout.startswith("\n")
    assert not proc_q.stdout.endswith("\n\n")

    # 3. Collect-only quiet run (--collect-only -q): untouched
    proc_c = subprocess.run(
        [*base_cmd, "--collect-only", "-q"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_c.returncode == 0, proc_c.stderr
    assert not proc_c.stdout.startswith("\n")
    assert not proc_c.stdout.endswith("\n\n")
