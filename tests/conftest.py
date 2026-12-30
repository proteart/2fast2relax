"""Pytest CLI hooks for opt-in offline/online stress tests and console formatting."""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from collections.abc import Callable, Generator

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("stresstest", "End-to-end 9-step stress test options")
    group.addoption(
        "--stresstest-offline",
        action="store_true",
        default=False,
        help="Run the 9-step stress test offline with randomized core.grid_nodes inputs.",
    )
    group.addoption(
        "--stresstest-online",
        action="store_true",
        default=False,
        help="Run the 9-step live-RCSB 1ATP stress test (or local file via --stresstest-input).",
    )
    group.addoption(
        "--stresstest-seed",
        type=int,
        default=None,
        help="Random seed for --stresstest-offline or --stresstest-online.",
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
        "--stresstest-verbosity",
        default="default",
        choices=("quiet", "default", "verbose", "all"),
        help="Verbosity mode passed to run_stresstest (default: default).",
    )
    group.addoption(
        "--stresstest-platform",
        default="auto",
        choices=("auto", "CUDA", "OpenCL", "CPU", "Reference"),
        help="OpenMM platform passed to protocols.process (default: auto).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_offline = bool(config.getoption("--stresstest-offline"))
    run_online = bool(config.getoption("--stresstest-online"))
    if run_offline and run_online:
        raise pytest.UsageError(
            "Specify either --stresstest-offline or --stresstest-online, not both."
        )
    if run_offline or run_online:
        return
    skip_marker = pytest.mark.skip(
        reason="need --stresstest-offline or --stresstest-online option to run"
    )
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


@pytest.fixture
def import_with_pyrosetta_stub(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[Callable[[str], types.ModuleType], None, None]:
    """Import engine/protocol modules, installing minimal pyrosetta stubs when absent."""
    if "pyrosetta" in sys.modules or importlib.util.find_spec("pyrosetta") is not None:
        yield importlib.import_module
        return

    saved_mods = {name for name in sys.modules if name.startswith(("engine.", "protocols."))}
    engine_pkg = sys.modules.get("engine")
    saved_engine_attrs = set(engine_pkg.__dict__) if engine_pkg is not None else set()
    placeholder = type("_Placeholder", (), {})

    class _StubModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return placeholder

    fake_pyrosetta = _StubModule("pyrosetta")
    fake_rosetta = _StubModule("pyrosetta.rosetta")
    fake_pyrosetta.rosetta = fake_rosetta  # type: ignore[attr-defined]
    submodules = (
        "pyrosetta.rosetta.core",
        "pyrosetta.rosetta.core.chemical",
        "pyrosetta.rosetta.core.conformation",
        "pyrosetta.rosetta.core.id",
        "pyrosetta.rosetta.core.kinematics",
        "pyrosetta.rosetta.core.pack",
        "pyrosetta.rosetta.core.pack.task",
        "pyrosetta.rosetta.core.pack.task.operation",
        "pyrosetta.rosetta.core.pose",
        "pyrosetta.rosetta.core.scoring",
        "pyrosetta.rosetta.core.scoring.constraints",
        "pyrosetta.rosetta.core.scoring.func",
        "pyrosetta.rosetta.protocols",
        "pyrosetta.rosetta.protocols.analysis",
        "pyrosetta.rosetta.protocols.minimization_packing",
        "pyrosetta.rosetta.protocols.moves",
        "pyrosetta.rosetta.protocols.rigid",
        "pyrosetta.rosetta.protocols.simple_moves",
        "pyrosetta.rosetta.utility",
        "pyrosetta.rosetta.numeric",
    )
    stub_names = ("pyrosetta", "pyrosetta.rosetta", *submodules)
    monkeypatch.setitem(sys.modules, "pyrosetta", fake_pyrosetta)
    monkeypatch.setitem(sys.modules, "pyrosetta.rosetta", fake_rosetta)
    for sub in submodules:
        monkeypatch.setitem(sys.modules, sub, _StubModule(sub))

    try:
        yield importlib.import_module
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)
        for name in list(sys.modules):
            if name.startswith(("engine.", "protocols.")) and name not in saved_mods:
                sys.modules.pop(name, None)
        if engine_pkg is not None:
            for attr in list(engine_pkg.__dict__):
                if attr not in saved_engine_attrs:
                    engine_pkg.__dict__.pop(attr, None)
        else:
            sys.modules.pop("engine", None)
