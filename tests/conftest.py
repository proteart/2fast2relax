"""Pytest CLI hooks for the opt-in live RCSB 1ATP stress test."""

from __future__ import annotations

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
