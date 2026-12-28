"""Pytest CLI hooks for the opt-in live RCSB 1ATP stress test and console formatting."""

from __future__ import annotations

import sys

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("stresstest", "Live RCSB 1ATP end-to-end stress test options")
    group.addoption(
        "--stresstest",
        action="store_true",
        default=False,
        help="Run the opt-in live RCSB 1ATP 9-step end-to-end stress test.",
    )
    group.addoption(
        "--stresstest-out",
        default=None,
        help="Output directory for stress-test artifacts (implies keeping files).",
    )
    group.addoption(
        "--stresstest-input",
        default=None,
        help="Local 1ATP.cif or 1ATP.cif.gz path to skip the RCSB download.",
    )
    group.addoption(
        "--stresstest-platform",
        default="auto",
        choices=("auto", "CUDA", "OpenCL", "CPU", "Reference"),
        help="OpenMM platform passed to protocols.process (default: auto).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--stresstest"):
        return
    skip_marker = pytest.mark.skip(reason="need --stresstest option to run")
    for item in items:
        if "stresstest" in item.keywords:
            item.add_marker(skip_marker)


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    tr = config.pluginmanager.get_plugin("terminalreporter")
    if (
        tr is None
        or getattr(config.option, "collectonly", False)
        or getattr(tr, "no_header", False)
        or tr.verbosity < 0
        or getattr(tr, "_twofast_formatted", False)
    ):
        return
    tr._twofast_formatted = True

    orig_write_sep = tr.write_sep
    orig_write_line = tr.write_line
    exe_suffix = f" -- {sys.executable}"

    def _write_sep(sep: str, title: str | None = None, *args: object, **kwargs: object) -> None:
        if title == "test session starts":
            orig_write_line("")
            orig_write_sep(sep, title, *args, **kwargs)
            orig_write_line("")
            return
        orig_write_sep(sep, title, *args, **kwargs)

    def _write_line(line: str | bytes, **markup: object) -> None:
        if isinstance(line, str) and line.startswith("platform ") and line.endswith(exe_suffix):
            head, exe = line.rsplit(" -- ", 1)
            align_col = head.find(" -- ")
            if align_col >= 0:
                orig_write_line(head, **markup)
                orig_write_line(f"{' ' * align_col} -- {exe}", **markup)
                return
        orig_write_line(line, **markup)

    tr.write_sep = _write_sep
    tr.write_line = _write_line

    if not getattr(tr, "no_summary", False):
        orig_summary_stats = tr.summary_stats

        def _summary_stats() -> None:
            orig_summary_stats()
            orig_write_line("")

        tr.summary_stats = _summary_stats
