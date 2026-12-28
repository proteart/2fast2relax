"""Shared stdlib-only console formatting utilities for 2Fast2Relax."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TextIO


def _out(stream: TextIO | None) -> TextIO:
    return sys.stdout if stream is None else stream


def section(title: str) -> str:
    """Format a section header line."""
    return f"=== {title} ==="


def print_section(
    title: str,
    *,
    leading_blank: bool = True,
    trailing_blank: bool = True,
    stream: TextIO | None = None,
) -> None:
    """Print a section header line, optionally preceded and followed by a blank line."""
    target = _out(stream)
    if leading_blank:
        print(file=target, flush=True)
    print(section(title), file=target, flush=True)
    if trailing_blank:
        print(file=target, flush=True)


def protocol_banner(name: str, *, batch_count: int | None = None) -> str:
    """Format a single-run or batch protocol banner line."""
    if batch_count is not None:
        return f"=== 2FAST2RELAX : {name} (BATCH, {batch_count} STRUCTURES) ==="
    return f"=== 2FAST2RELAX : {name} ==="


def print_protocol_banner(
    name: str,
    *,
    batch_count: int | None = None,
    leading_blank: bool = True,
    trailing_blank: bool = True,
    stream: TextIO | None = None,
) -> None:
    """Print a protocol banner line."""
    target = _out(stream)
    if leading_blank:
        print(file=target, flush=True)
    print(protocol_banner(name, batch_count=batch_count), file=target, flush=True)
    if trailing_blank:
        print(file=target, flush=True)


def kv_block(
    rows: Sequence[tuple[str, str | Sequence[str | None] | None]],
    *,
    min_label_width: int = 0,
) -> str:
    """Format an aligned key-value block, omitting rows with None or empty values.

    Multi-line strings (containing ``"\\n"``) and sequences of strings render each
    subsequent item on its own continuation line indented to align flush under
    the first character of the value (no ``>`` or ``:`` on continuation lines).
    Empty or whitespace-only entries are omitted.
    """
    kept: list[tuple[str, list[str]]] = []
    for label, value in rows:
        if value is None:
            continue
        if isinstance(value, str):
            lines = [part for part in value.split("\n") if part.strip()]
        else:
            lines = [
                part
                for item in value
                if item is not None
                for part in item.split("\n")
                if part.strip()
            ]
        if lines:
            kept.append((label, lines))
    if not kept:
        return ""
    prefix = "> "
    width = max(min_label_width, *(len(label) for label, _ in kept))
    indent = " " * (len(prefix) + width + 3)
    out_lines: list[str] = []
    for label, lines in kept:
        out_lines.append(f"{prefix}{label:<{width}} : {lines[0]}")
        for cont in lines[1:]:
            out_lines.append(f"{indent}{cont}")
    return "\n".join(out_lines)


def print_kv_block(
    rows: Sequence[tuple[str, str | Sequence[str | None] | None]],
    *,
    min_label_width: int = 0,
    leading_blank: bool = False,
    stream: TextIO | None = None,
) -> None:
    """Print an aligned key-value block if it contains at least one non-empty row."""
    block = kv_block(rows, min_label_width=min_label_width)
    if not block:
        return
    target = _out(stream)
    if leading_blank:
        print(file=target, flush=True)
    print(block, file=target, flush=True)


def warn(message: str, *, label_width: int = 0) -> str:
    """Format a warning line."""
    return f"> {'[WARN]':<{label_width}} : {message}"


def print_warn(
    message: str,
    *,
    label_width: int = 0,
    stream: TextIO | None = None,
) -> None:
    """Print a warning line."""
    print(warn(message, label_width=label_width), file=_out(stream), flush=True)


def join_parts(*parts: str | None, sep: str = " \u00b7\u00b7\u00b7 ") -> str:
    """Join non-None, non-empty string parts with a separator."""
    return sep.join(part for part in parts if part is not None and part != "")


def pluralize(count: int, singular: str, plural: str | None = None) -> str:
    """Format an integer count with its singular or plural noun."""
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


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

    raw_header = _fmt_row(headers)
    rule_len = len(raw_header)
    lines = [raw_header.rstrip(), ("-" * rule_len) if rule else ""]
    lines.extend(_fmt_row(row).rstrip() for row in rows)
    if footer_row is not None:
        if rule:
            lines.append("-" * rule_len)
        lines.append(_fmt_row(footer_row).rstrip())
    return "\n".join(lines)


class StreamTable:
    """Streaming fixed-width table that flushes headers and rows as they are produced."""

    def __init__(
        self,
        headers: Sequence[str],
        widths: Sequence[int],
        alignments: Sequence[str],
        *,
        sep: str = "  ",
        stream: TextIO | None = None,
    ) -> None:
        self.headers = tuple(headers)
        self.widths = [max(len(h), w) for h, w in zip(headers, widths, strict=True)]
        self.alignments = tuple(alignments)
        if len(self.alignments) != len(self.headers):
            raise ValueError(
                f"Expected {len(self.headers)} alignments, got {len(self.alignments)}."
            )
        self.sep = sep
        self.stream = stream

    def format_row(self, cells: Sequence[str]) -> str:
        """Format a single table row according to configured widths and alignments."""
        return self.sep.join(
            f"{val:{align}{w}}"
            for val, align, w in zip(cells, self.alignments, self.widths, strict=True)
        ).rstrip()

    def header_lines(self) -> list[str]:
        """Return the formatted header line and its matching dashed rule."""
        raw_header = self.sep.join(
            f"{val:{align}{w}}"
            for val, align, w in zip(self.headers, self.alignments, self.widths, strict=True)
        )
        return [raw_header.rstrip(), "-" * len(raw_header)]

    def print_header(self, *, leading_blank: bool = True) -> None:
        """Print the table header and rule immediately with flushing."""
        target = _out(self.stream)
        if leading_blank:
            print(file=target, flush=True)
        for line in self.header_lines():
            print(line, file=target, flush=True)

    def print_row(self, cells: Sequence[str]) -> None:
        """Print a single formatted row immediately with flushing."""
        print(self.format_row(cells), file=_out(self.stream), flush=True)
