from __future__ import annotations

import io

import pytest

from core.console import (
    StreamTable,
    format_table,
    join_parts,
    kv_block,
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

    two_level = kv_block(
        [
            ("Pose", "501 residues\n  A (336 protein)\n   \n  C (ATP)"),
            ("Schedule", ["full relax", "  10 cycles (scale = 2)"]),
        ]
    )
    assert two_level == "\n".join(
        [
            "> Pose     : 501 residues",
            "               A (336 protein)",
            "               C (ATP)",
            "> Schedule : full relax",
            "               10 cycles (scale = 2)",
        ]
    )
    assert "\t" not in two_level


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
