"""Pure-Python unit tests and opt-in end-to-end integration test for protocols.audit."""

from __future__ import annotations

import gzip
import json
import shutil
import sys
import urllib.error
from pathlib import Path

import pytest

from protocols import audit as st


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc) -> None:
        return None


def _good_log(step: str) -> str:
    if step == "process":
        return (
            "=== 2FAST2RELAX : PROCESS ===\n\n"
            "=== OUTPUT ===\n\n"
            "> Structure : out.cif\n"
            "> Elapsed   : 1.00s\n"
        )
    if step == "mutate":
        return (
            "=== 2FAST2RELAX : MUTATE ===\n\n"
            "> Preparation : kept 10 waters (5 pruned)\n\n"
            "=== POSE MUTAGENESIS ===\n\n"
            "Variant  Score (REU)\n"
            "--------------------\n\n"
            "=== POSE MUTAGENESIS SUMMARY ===\n\n"
            "Rank  Variant  Score (REU)\n"
            "--------------------------\n\n"
            "=== OUTPUT ===\n\n> Elapsed : 1.0 s\n"
        )
    if step == "dock":
        return (
            "=== 2FAST2RELAX : DOCK ===\n\n"
            "> Preparation : kept 10 waters (5 pruned)\n\n"
            "=== POSE DOCKING SUMMARY ===\n\n"
            "> Best : Clone 1\n\n"
            "=== OUTPUT ===\n\n> Elapsed : 1.0 s\n"
        )
    return (
        f"=== 2FAST2RELAX : {step.upper()} ===\n\n"
        "> Preparation : kept 10 waters (5 pruned)\n\n"
        "=== OUTPUT ===\n\n> Elapsed : 1.0 s\n"
    )


def _good_payloads() -> dict[str, dict]:
    return {
        "relax": {
            "summary": {
                "final_score": -1200.0,
                "final_ca_rmsd": 0.45,
                "final_ligand_heavy_rmsd": 0.30,
                "final_metal_contact_max_dd": 0.12,
            }
        },
        "score": {
            "total_score": -1200.0,
            "interface_metrics": {
                "interface_energy": -130.0,
                "sc": 0.68,
                "dSASA": 2900.0,
            },
        },
        "mutate": {
            "global_summary": [
                {"variant": "A_S100A", "ddg": 1.5, "shell_ddg": 1.48},
                {"variant": "A_R120G", "ddg": 4.2, "shell_ddg": 4.15},
            ]
        },
        "sample": {
            "interfaces": {
                "ACD-B": {
                    "summary": {
                        "interface_dG": {"mean": -28.5},
                    }
                }
            }
        },
        "dock": {
            "best_metrics": {
                "interface_energy": -135.0,
                "sc": 0.72,
                "rmsd": 0.25,
            }
        },
        "dissociate": {
            "summary": {
                "mean_bound_dg_reu": -25.0,
                "mean_auc_reu_ang": -60.0,
            },
            "per_distance": [
                {"distance": 0.0, "mean_dg": -25.0},
                {"distance": 1.0, "mean_dg": -18.0},
                {"distance": 2.0, "mean_dg": -10.0},
                {"distance": 4.0, "mean_dg": -3.0},
            ],
        },
    }


def test_fetch_1atp_cif_success_and_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_cif = b"data_1ATP\n# mock mmCIF\n"
    gz_bytes = gzip.compress(raw_cif)

    monkeypatch.setattr(st.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResponse(gz_bytes))
    dest = tmp_path / "1ATP.cif.gz"
    out = st.fetch_1atp_cif(dest)
    assert out == dest
    assert gzip.decompress(dest.read_bytes()) == raw_cif

    # Invalid gzip should fail cleanly and remove bad file
    bad_dest = tmp_path / "bad.cif.gz"
    monkeypatch.setattr(
        st.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResponse(b"not gzip data")
    )
    with pytest.raises(RuntimeError, match="--input"):
        st.fetch_1atp_cif(bad_dest)
    assert not bad_dest.exists()

    # Empty response should fail cleanly
    empty_dest = tmp_path / "empty.cif.gz"
    monkeypatch.setattr(st.urllib.request, "urlopen", lambda *_a, **_kw: _FakeResponse(b""))
    with pytest.raises(RuntimeError, match="--input"):
        st.fetch_1atp_cif(empty_dest)

    # Network error should mention offline fallback
    def _raise_url(*_a, **_kw):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(st.urllib.request, "urlopen", _raise_url)
    with pytest.raises(RuntimeError, match="--input"):
        st.fetch_1atp_cif(tmp_path / "net_fail.cif.gz")


def test_validate_log_contracts() -> None:
    for step in ("process", "relax", "score", "mutate", "sample", "dock", "dissociate"):
        assert st.validate_log_contracts(step, _good_log(step)) == []

    # Wrong trailing section header
    bad_header = (
        "=== 2FAST2RELAX : RELAX ===\n> Preparation : kept 5 waters (1 pruned)\n=== SUMMARY ===\n"
    )
    errs = st.validate_log_contracts("relax", bad_header)
    assert any("OUTPUT" in e for e in errs)

    # Forbidden PyRosetta init banner/tracers
    for marker in ("PyRosetta-4", "core.init:", "basic.random.init_random_generator:"):
        errs = st.validate_log_contracts("score", _good_log("score") + f"\n{marker} noise\n")
        assert any(marker in e for e in errs)

    # Singular 'kept 1 water (...)' is also valid
    one_wat = _good_log("score").replace("kept 10 waters (5 pruned)", "kept 1 water (2 pruned)")
    assert st.validate_log_contracts("score", one_wat) == []

    # Missing kept waters line
    no_wat = "=== 2FAST2RELAX : SCORE ===\n=== OUTPUT ===\n"
    assert any("kept <N> waters" in e for e in st.validate_log_contracts("score", no_wat))

    # Missing streaming Variant  Score (REU) table or summary Rank  Variant table in mutate
    bad_mut_stream = _good_log("mutate").replace("Variant  Score (REU)", "Other  Score (REU)", 1)
    assert any(
        "Variant  Score (REU)" in e for e in st.validate_log_contracts("mutate", bad_mut_stream)
    )
    bad_mut_summary = _good_log("mutate").replace("Rank  Variant", "Rank  Other", 1)
    assert any("Rank  Variant" in e for e in st.validate_log_contracts("mutate", bad_mut_summary))

    # Clone #N regression in dock
    bad_dock = _good_log("dock").replace("Clone 1", "Clone #1")
    assert any("Clone #" in e for e in st.validate_log_contracts("dock", bad_dock))

    # Triple newline, missing Elapsed, Clone # on non-dock, and broken singulars are rejected
    assert any(
        "\\n\\n\\n" in e for e in st.validate_log_contracts("score", _good_log("score") + "\n\n\n")
    )
    assert any("Elapsed" in e for e in st.validate_log_contracts("process", "=== OUTPUT ===\n"))
    assert any(
        "Clone #" in e
        for e in st.validate_log_contracts("sample", _good_log("sample") + "Clone #1\n")
    )
    assert any(
        "singular pluralization" in e
        for e in st.validate_log_contracts("relax", _good_log("relax") + "> Size : 1 residues\n")
    )


def test_validate_physics_bounds() -> None:
    payloads = _good_payloads()
    for step, payload in payloads.items():
        assert st.validate_physics_bounds(step, payload) == [], f"{step} failed valid payload"

    assert st.validate_physics_bounds(
        "relax",
        {
            "summary": {
                "final_score": -100.0,
                "final_ca_rmsd": 2.5,
                "final_ligand_heavy_rmsd": 1.2,
                "final_metal_contact_max_dd": 0.5,
            }
        },
    )
    assert st.validate_physics_bounds(
        "score",
        {
            "total_score": -500.0,
            "interface_metrics": {"interface_energy": -20.0, "sc": 0.4, "dSASA": 1000.0},
        },
    )
    # Mildly stabilizing A_S100A passes and formats signed values cleanly
    stabilizing_mut = {
        "global_summary": [
            {"variant": "A_S100A", "ddg": -1.95, "shell_ddg": -2.06},
            {"variant": "A_R120G", "ddg": 3.96, "shell_ddg": 3.88},
        ]
    }
    assert st.validate_physics_bounds("mutate", stabilizing_mut) == []
    assert (
        st._step_summary_detail("mutate", stabilizing_mut, [])
        == "A_S100A = -1.95 ··· A_R120G = +3.96"
    )
    # Out-of-range A_S100A (<-6 or >+6 REU) fails
    for bad_s100a in (-8.0, 8.0):
        assert st.validate_physics_bounds(
            "mutate",
            {
                "global_summary": [
                    {"variant": "A_S100A", "ddg": bad_s100a, "shell_ddg": bad_s100a},
                    {"variant": "A_R120G", "ddg": 3.96, "shell_ddg": 3.96},
                ]
            },
        )
    # A_R120G <= 0.0 fails
    assert st.validate_physics_bounds(
        "mutate",
        {
            "global_summary": [
                {"variant": "A_S100A", "ddg": 1.5, "shell_ddg": 1.48},
                {"variant": "A_R120G", "ddg": 0.0, "shell_ddg": 0.0},
            ]
        },
    )
    # |ΔΔG - ΔShell| >= 0.25 REU fails for both variants
    assert st.validate_physics_bounds(
        "mutate",
        {
            "global_summary": [
                {"variant": "A_S100A", "ddg": 1.5, "shell_ddg": 1.2},
                {"variant": "A_R120G", "ddg": 3.96, "shell_ddg": 3.90},
            ]
        },
    )
    assert st.validate_physics_bounds(
        "mutate",
        {
            "global_summary": [
                {"variant": "A_S100A", "ddg": 1.5, "shell_ddg": 1.48},
                {"variant": "A_R120G", "ddg": 4.2, "shell_ddg": 3.9},
            ]
        },
    )
    assert (
        st.validate_physics_bounds(
            "sample",
            {"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -60.0}}}}},
        )
        == []
    )
    assert st.validate_physics_bounds(
        "sample",
        {"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -80.0}}}}},
    )
    assert st.validate_physics_bounds(
        "sample",
        {"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -5.0}}}}},
    )
    assert st.validate_physics_bounds(
        "dock",
        {"best_metrics": {"interface_energy": -50.0, "sc": 0.5, "rmsd": 1.5}},
    )
    assert st.validate_physics_bounds(
        "dissociate",
        {
            "summary": {"mean_bound_dg_reu": -5.0, "mean_auc_reu_ang": -10.0},
            "per_distance": [
                {"distance": 0.0, "mean_dg": -5.0},
                {"distance": 4.0, "mean_dg": -8.0},
            ],
        },
    )


def test_cyzpatch_locates_params_without_pyrosetta_init(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib.util
    from types import SimpleNamespace

    from protocols import cyzpatch

    fake_pkg = tmp_path / "pyrosetta"
    cyz_file = (
        fake_pkg
        / "database"
        / "chemical"
        / "residue_type_sets"
        / "fa_standard"
        / "residue_types"
        / "l-caa"
        / "CYZ.params"
    )
    cyz_file.parent.mkdir(parents=True)
    cyz_file.write_text(f"NAME CYZ\n{cyzpatch.NEW_LINE}\n", encoding="utf-8")

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(submodule_search_locations=[str(fake_pkg)])
            if name == "pyrosetta"
            else None
        ),
    )
    had_pyrosetta = "pyrosetta" in sys.modules
    assert cyzpatch.get_cyz_params_path() == cyz_file
    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction", "--check"])
    cyzpatch.main()
    captured = capsys.readouterr()
    assert captured.out.startswith("\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n")
    assert captured.out.endswith("\n\n")
    assert not captured.out.endswith("\n\n\n")
    assert "[OK] CYZ.params is patched" in captured.out
    for marker in ("PyRosetta-4", "core.init:", "basic.random.init_random_generator:"):
        assert marker not in captured.out
        assert marker not in captured.err
    if not had_pyrosetta:
        assert "pyrosetta" not in sys.modules

    # --revert -> unpatched --check (exit 1) -> default patch all emit 1 leading & 1 trailing blank line
    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction", "--revert"])
    cyzpatch.main()
    rev_out = capsys.readouterr().out
    assert rev_out.startswith("\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n")
    assert rev_out.endswith("\n\n")
    assert not rev_out.endswith("\n\n\n")

    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction", "--check"])
    with pytest.raises(SystemExit) as exc_unpatched:
        cyzpatch.main()
    assert exc_unpatched.value.code == 1
    unpatched_out = capsys.readouterr().out
    assert unpatched_out.startswith("\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n")
    assert unpatched_out.endswith("\n\n")
    assert not unpatched_out.endswith("\n\n\n")

    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction"])
    cyzpatch.main()
    patched_out = capsys.readouterr().out
    assert patched_out.startswith("\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n")
    assert patched_out.endswith("\n\n")
    assert not patched_out.endswith("\n\n\n")


def test_streaming_step_merges_banner_and_preserves_raw_log(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    log_ok = tmp_path / "02_process.log"
    script_ok = (
        "print('\\n\\n=== 2FAST2RELAX : PROCESS ===\\n\\n> Input : 1ATP.cif.gz\\n\\n', flush=True)"
    )
    rc_ok, raw_ok = st._run_streaming_step(
        [sys.executable, "-c", script_ok],
        log_ok,
        quiet=False,
        step_index=2,
        banner_name="PROCESS",
    )
    assert rc_ok == 0
    assert log_ok.read_text(encoding="utf-8") == raw_ok
    assert raw_ok.endswith("\n\n\n")
    assert capsys.readouterr().out == (
        "\n=== [2/8] 2FAST2RELAX : PROCESS ===\n\n> Input : 1ATP.cif.gz\n"
    )

    log_fail = tmp_path / "03_relax.log"
    script_fail = "import sys; print('boom', flush=True); sys.exit(2)"
    rc_fail, raw_fail = st._run_streaming_step(
        [sys.executable, "-c", script_fail],
        log_fail,
        quiet=False,
        step_index=3,
        banner_name="RELAX",
    )
    assert rc_fail == 2
    assert raw_fail == "boom\n"
    assert log_fail.read_text(encoding="utf-8") == "boom\n"
    assert capsys.readouterr().out == ("\n=== [3/8] 2FAST2RELAX : RELAX ===\n\nboom\n")

    log_sup = tmp_path / "04_score.log"
    script_sup = (
        "print('\\n=== 2FAST2RELAX : SCORE ===\\n\\n> Total : -10.0\\n\\n"
        "=== OUTPUT ===\\n\\n> Export  : 04_score.csv\\n> Elapsed : 0.2s\\n\\n', flush=True)"
    )
    rc_sup, raw_sup = st._run_streaming_step(
        [sys.executable, "-c", script_sup],
        log_sup,
        quiet=False,
        step_index=4,
        banner_name="SCORE",
        suppress_output_section=True,
    )
    assert rc_sup == 0
    assert log_sup.read_text(encoding="utf-8") == raw_sup
    assert "=== OUTPUT ===" in raw_sup
    assert "> Elapsed : 0.2s" in raw_sup
    sup_out = capsys.readouterr().out
    assert sup_out == "\n=== [4/8] 2FAST2RELAX : SCORE ===\n\n> Total : -10.0\n"
    assert "=== OUTPUT ===" not in sup_out
    assert "> Elapsed : 0.2s" not in sup_out


def test_collect_run_exports(tmp_path: Path) -> None:
    workdir = tmp_path / "st_run"
    workdir.mkdir()
    (workdir / "logs").mkdir()
    (workdir / "logs" / "02_process.log").write_text("log\n", encoding="utf-8")
    (workdir / "mock_grid.pdb").write_text("END\n", encoding="utf-8")
    (workdir / "1ATP.cif").write_text("data_1ATP\n", encoding="utf-8")
    (workdir / "1ATP.cif.gz").write_bytes(b"gz")
    (workdir / "mock_scenario.json").write_text("{}\n", encoding="utf-8")

    (workdir / "mock_grid_processed.cif").write_text("data_\n", encoding="utf-8")
    (workdir / "mock_grid_processed_relaxed.cif").write_text("data_\n", encoding="utf-8")
    (workdir / "mock_grid_processed_relaxed_docked.cif").write_text("data_\n", encoding="utf-8")
    (workdir / "mock_grid_processed_CRO.params").write_text("NAME CRO\n", encoding="utf-8")
    (workdir / "mock_grid_processed_LIG.params").write_text("NAME LIG\n", encoding="utf-8")
    mut_dir = workdir / "mock_grid_processed_relaxed_mutants"
    mut_dir.mkdir()
    (mut_dir / "mut.cif").write_text("data_\n", encoding="utf-8")
    (workdir / "03_relax.csv").write_text("a\n1\n", encoding="utf-8")
    (workdir / "03_relax.json").write_text("{}\n", encoding="utf-8")
    (workdir / "08_dissociate.csv").write_text("a\n1\n", encoding="utf-8")
    (workdir / "08_dissociate.json").write_text("{}\n", encoding="utf-8")

    exports = st._collect_run_exports(workdir)
    assert exports == [
        str(workdir / "mock_grid_processed.cif"),
        str(workdir / "mock_grid_processed_relaxed.cif"),
        str(workdir / "mock_grid_processed_relaxed_docked.cif"),
        str(workdir / "mock_grid_processed_CRO.params"),
        str(workdir / "mock_grid_processed_LIG.params"),
        str(mut_dir),
        str(workdir / "03_relax.csv"),
        str(workdir / "03_relax.json"),
        str(workdir / "08_dissociate.csv"),
        str(workdir / "08_dissociate.json"),
    ]


def _write_fake_exports(outdir: Path, stem: str, payload: dict) -> None:
    (outdir / f"{stem}.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
    (outdir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_audit_dependency_skipping_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_in = tmp_path / "1ATP.cif.gz"
    local_in.write_bytes(gzip.compress(b"data_1ATP\n"))
    payloads = _good_payloads()

    # 1. Process failure (step 2) skips steps 3-9 after cyz_check (step 1) ran
    seen_steps: list[tuple[int, str]] = []

    def _fail_process(
        cmd: list[str],
        log_path: Path,
        *,
        quiet: bool,
        step_index: int = 1,
        banner_name: str = "",
        total_steps: int = 8,
        suppress_output_section: bool = False,
    ) -> tuple[int, str]:
        del log_path, quiet, banner_name, total_steps, suppress_output_section
        mod = cmd[cmd.index("-m") + 1]
        seen_steps.append((step_index, mod))
        if mod == "protocols.process":
            return 1, "boom"
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _fail_process)
    out1 = tmp_path / "run_fail_process"
    passed, results, _kept = st.run_audit(
        mode="online", verbosity="quiet", output_dir=str(out1), input_path=str(local_in)
    )
    assert not passed
    assert seen_steps == [(1, "protocols.cyzpatch"), (2, "protocols.process")]
    by_name = {r.name: r.status for r in results}
    assert by_name["cyz_check"] == "PASS"
    assert by_name["process"] == "FAIL"
    for skipped in ("relax", "score", "mutate", "sample", "dock", "dissociate"):
        assert by_name[skipped] == "SKIP"
    assert "FAILED" in capsys.readouterr().err

    # 2. Relax failure (step 3) skips steps 4-8 after cyz_check and process ran
    seen_steps.clear()
    out2 = tmp_path / "run_fail_relax"

    def _fail_relax(
        cmd: list[str],
        log_path: Path,
        *,
        quiet: bool,
        step_index: int = 1,
        banner_name: str = "",
        total_steps: int = 8,
        suppress_output_section: bool = False,
    ) -> tuple[int, str]:
        del log_path, banner_name, total_steps, suppress_output_section
        mod = cmd[cmd.index("-m") + 1]
        seen_steps.append((step_index, mod))
        if mod == "protocols.process":
            (out2 / "1ATP_processed.cif").write_text("data_1ATP\n", encoding="utf-8")
            (out2 / "1ATP_processed_ATP.params").write_text("NAME ATP\n", encoding="utf-8")
            return 0, ("" if quiet else _good_log("process"))
        if mod == "protocols.relax":
            return 2, "relax failed"
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _fail_relax)
    passed2, results2, _kept2 = st.run_audit(
        mode="online", verbosity="quiet", output_dir=str(out2), input_path=str(local_in)
    )
    assert not passed2
    assert seen_steps == [
        (1, "protocols.cyzpatch"),
        (2, "protocols.process"),
        (3, "protocols.relax"),
    ]
    by_name2 = {r.name: r.status for r in results2}
    assert by_name2["cyz_check"] == "PASS"
    assert by_name2["process"] == "PASS"
    assert by_name2["relax"] == "FAIL"
    for skipped in ("score", "mutate", "sample", "dock", "dissociate"):
        assert by_name2[skipped] == "SKIP"
    capsys.readouterr()

    # 3. Full pass across all 8 steps + merged live banners & main() exit codes
    out3 = tmp_path / "run_all_pass"

    def _pass_all(
        cmd: list[str],
        log_path: Path,
        *,
        quiet: bool,
        step_index: int = 1,
        banner_name: str = "",
        total_steps: int = 8,
        suppress_output_section: bool = False,
    ) -> tuple[int, str]:
        del log_path, suppress_output_section
        mod = cmd[cmd.index("-m") + 1]
        step = mod.split(".", 1)[1]
        if not quiet:
            label = banner_name or step.upper()
            sys.stdout.write(f"\n=== [{step_index}/{total_steps}] 2FAST2RELAX : {label} ===\n")
        if step == "process":
            (out3 / "1ATP_processed.cif").write_text("data_1ATP\n", encoding="utf-8")
            (out3 / "1ATP_processed_ATP.params").write_text("NAME ATP\n", encoding="utf-8")
            return 0, ("" if quiet else _good_log("process"))
        if step == "relax":
            (out3 / "1ATP_processed_relaxed.cif").write_text("data_1ATP\n", encoding="utf-8")
            _write_fake_exports(out3, "03_relax", payloads["relax"])
            return 0, ("" if quiet else _good_log("relax"))
        if step == "score":
            _write_fake_exports(out3, "04_score", payloads["score"])
            return 0, ("" if quiet else _good_log("score"))
        if step == "mutate":
            mut_dir = out3 / "1ATP_processed_relaxed_mutants"
            mut_dir.mkdir(exist_ok=True)
            (mut_dir / "1ATP_processed_relaxed_A_S100A.cif").write_text("data_\n", encoding="utf-8")
            _write_fake_exports(out3, "05_mutate", payloads["mutate"])
            return 0, ("" if quiet else _good_log("mutate"))
        if step == "sample":
            _write_fake_exports(out3, "06_sample", payloads["sample"])
            return 0, ("" if quiet else _good_log("sample"))
        if step == "dock":
            (out3 / "1ATP_processed_relaxed_docked.cif").write_text("data_1ATP\n", encoding="utf-8")
            _write_fake_exports(out3, "07_dock", payloads["dock"])
            return 0, ("" if quiet else _good_log("dock"))
        if step == "dissociate":
            _write_fake_exports(out3, "08_dissociate", payloads["dissociate"])
            return 0, ("" if quiet else _good_log("dissociate"))
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _pass_all)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-audit",
            "--online",
            "--default",
            "--input",
            str(local_in),
            "--output-directory",
            str(out3),
        ],
    )
    with pytest.raises(SystemExit) as exc_ok:
        st.main()
    assert exc_ok.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("\n=== 2FAST2RELAX : AUDIT ===\n\n")
    assert "> Verbosity  : default\n" in captured.out
    assert "\n\n=== [1/8] 2FAST2RELAX : CYZ-CORRECTION ===\n" in captured.out
    assert "\n\n=== [2/8] 2FAST2RELAX : PROCESS ===\n" in captured.out
    assert "\n\n=== AUDIT SUMMARY ===\n" in captured.out
    assert "\n\n\n" not in captured.out
    assert "8/8 steps" in captured.out
    assert captured.out.endswith("\n\n")
    assert not captured.out.endswith("\n\n\n")
    last_line = captured.out.rstrip().splitlines()[-1]
    assert last_line.startswith("> Elapsed   : ")

    # Quiet pass emits nothing on stdout or stderr
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-audit",
            "--online",
            "--input",
            str(local_in),
            "--output-directory",
            str(out3),
            "--quiet",
        ],
    )
    with pytest.raises(SystemExit) as exc_q:
        st.main()
    assert exc_q.value.code == 0
    q_cap = capsys.readouterr()
    assert q_cap.out == ""
    assert q_cap.err == ""

    # Quiet failure exits 1 and writes to stderr
    monkeypatch.setattr(st, "_run_streaming_step", _fail_process)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-audit",
            "--online",
            "--input",
            str(local_in),
            "--output-directory",
            str(tmp_path / "run_q_fail"),
            "--quiet",
        ],
    )
    with pytest.raises(SystemExit) as exc_fail:
        st.main()
    assert exc_fail.value.code == 1
    assert "FAILED" in capsys.readouterr().err


def test_audit_opening_banner_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_in = tmp_path / "1ATP.cif"
    local_in.write_text("data_1ATP\n", encoding="utf-8")
    monkeypatch.setattr(st, "_run_streaming_step", lambda *_a, **_kw: (1, ""))

    kept: str | None = None
    try:
        _passed, _res, kept = st.run_audit(
            mode="online",
            verbosity="default",
            input_path=str(local_in),
            platform="CPU",
            keep_files=True,
        )
        out_keep = capsys.readouterr().out
        assert "(local)" in out_keep
        assert "> Verbosity  : default\n" in out_keep
        assert "> Platform   : CPU\n" in out_keep
        assert "> Keep files : on\n" in out_keep
    finally:
        if kept is not None:
            shutil.rmtree(kept, ignore_errors=True)
    if kept is not None:
        assert not Path(kept).exists()

    st.run_audit(
        mode="online",
        verbosity="default",
        output_dir=str(tmp_path / "out_default"),
        input_path=str(local_in),
        platform="auto",
        keep_files=False,
    )
    out_default = capsys.readouterr().out
    assert "Keep files" not in out_default


@pytest.mark.audit
@pytest.mark.openmm
@pytest.mark.pyrosetta
def test_audit(request: pytest.FixtureRequest) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pyrosetta")
    out_dir = request.config.getoption("--audit-out")
    in_path = request.config.getoption("--audit-input")
    platform = request.config.getoption("--audit-platform")
    mode = "offline" if request.config.getoption("--audit-offline") else "online"
    verbosity = request.config.getoption("--audit-verbosity")
    seed = request.config.getoption("--audit-seed")
    print(flush=True)
    passed, results, _kept = st.run_audit(
        mode=mode,
        verbosity=verbosity,
        output_dir=out_dir,
        input_path=in_path,
        platform=platform,
        seed=seed,
        keep_files=bool(out_dir),
    )
    failed = [
        f"[{r.index}] {r.name}: {r.status} - {r.detail}" for r in results if r.status != "PASS"
    ]
    assert passed, "Audit failed:\n" + "\n".join(failed)


def _write_standardized_mock_grid_pdb(path: Path) -> Path:
    """Write a processed-like PDB of the full mock grid (protein A/B/C/D, CRO E, DNA F/G, LIG H, ZN I, HOH J)."""
    from core.grid_nodes import NODES, _fmt_atom_name

    # Remap raw grid_nodes chains to the standardized post-process chain IDs:
    # A->A, B->B, C->C, D->D, G(CRO)->E, E(DNA)->F, F(DNA)->G, K(LIG)->H, M(ZN)->I, W(HOH)->J
    chain_remap = {
        "A": "A",
        "B": "B",
        "C": "C",
        "D": "D",
        "G": "E",
        "E": "F",
        "F": "G",
        "K": "H",
        "M": "I",
        "W": "J",
    }
    lines: list[str] = [
        "REMARK   3 ROSETTA_PARAMS mock_grid_processed_LIG.params\n",
        "REMARK   3 ROSETTA_PARAMS mock_grid_processed_CRO.params\n",
        "REMARK   3 FIXED_CHROMOPHORE E:2\n",
    ]
    serial = 0
    for node in (
        "protein_iface",
        "metal_cys_his",
        "chromophore",
        "dna_wc",
        "ligand_ethanol",
        "bridge_water",
        "metal_water",
    ):
        for rec, an, rn, ch, rs, x, y, z, el in NODES[node]:
            serial += 1
            new_ch = chain_remap[ch]
            af = _fmt_atom_name(an, el)
            lines.append(
                f"{rec:<6s}{serial:5d} {af} {rn:>3s} {new_ch:1s}{rs:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {el.upper():>2s}\n"
            )
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _write_standardized_mock_grid_cif(path: Path) -> Path:
    """Write a processed-like OpenMM mmCIF of the full mock grid."""
    from core.grid_nodes import NODES

    chain_remap = {
        "A": "A",
        "B": "B",
        "C": "C",
        "D": "D",
        "G": "E",
        "E": "F",
        "F": "G",
        "K": "H",
        "M": "I",
        "W": "J",
    }
    lines: list[str] = [
        "data_mock_grid\n",
        "# REMARK   3 ROSETTA_PARAMS mock_grid_processed_LIG.params\n",
        "# REMARK   3 ROSETTA_PARAMS mock_grid_processed_CRO.params\n",
        "# REMARK   3 FIXED_CHROMOPHORE E:2\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.type_symbol\n",
        "_atom_site.label_atom_id\n",
        "_atom_site.label_comp_id\n",
        "_atom_site.label_asym_id\n",
        "_atom_site.label_seq_id\n",
        "_atom_site.Cartn_x\n",
        "_atom_site.Cartn_y\n",
        "_atom_site.Cartn_z\n",
        "_atom_site.auth_seq_id\n",
        "_atom_site.auth_comp_id\n",
        "_atom_site.auth_asym_id\n",
    ]
    serial = 0
    for node in (
        "protein_iface",
        "metal_cys_his",
        "chromophore",
        "dna_wc",
        "ligand_ethanol",
        "bridge_water",
        "metal_water",
    ):
        for rec, an, rn, ch, rs, x, y, z, el in NODES[node]:
            serial += 1
            new_ch = chain_remap[ch]
            lines.append(
                f"{rec} {serial} {el.upper()} {an} {rn} {new_ch} {rs} "
                f"{x:.3f} {y:.3f} {z:.3f} {rs} {rn} {new_ch}\n"
            )
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_core_grid_nodes_mock_audit_pdb_valid() -> None:
    from core.grid_nodes import MOCK_AUDIT_NODES, build_mock_pdb

    pdb_text = build_mock_pdb(list(MOCK_AUDIT_NODES))
    assert pdb_text.endswith("END\n")
    for token in ("CYS", "CRO", "DG", "DC", "LIG", "ZN", "GOL", "GAL", "HOH", "nan"):
        assert token in pdb_text


def test_parse_processed_atoms_pdb_and_cif(tmp_path: Path) -> None:
    pdb_p = _write_standardized_mock_grid_pdb(tmp_path / "grid.pdb")
    cif_p = _write_standardized_mock_grid_cif(tmp_path / "grid.cif")

    pdb_atoms = st._parse_processed_atoms(pdb_p)
    cif_atoms = st._parse_processed_atoms(cif_p)
    assert len(pdb_atoms) == len(cif_atoms)
    assert len(pdb_atoms) > 200
    assert {a[0] for a in pdb_atoms} == {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}
    assert {a[0] for a in cif_atoms} == {"A", "B", "C", "D", "E", "F", "G", "H", "I", "J"}
    # DNA O5' atoms (unquoted apostrophe in mmCIF) are parsed cleanly
    assert sum(1 for a in cif_atoms if a[2] in {"DG", "DC"}) == sum(
        1 for a in pdb_atoms if a[2] in {"DG", "DC"}
    )


def test_build_mock_scenario_determinism_variety_and_safety(tmp_path: Path) -> None:
    cif_p = _write_standardized_mock_grid_cif(tmp_path / "grid.cif")

    # Determinism
    s42_a = st.build_mock_scenario(cif_p, 42)
    s42_b = st.build_mock_scenario(cif_p, 42)
    assert s42_a == s42_b

    # Variety & safety across a sweep of seeds
    seen_pairs: set[tuple[str, str]] = set()
    seen_exts: set[str] = set()
    seen_pulls: set[str] = set()
    seen_sfxns: set[str] = set()
    seen_waters: set[bool] = set()
    seen_refs: set[str | None] = set()

    for seed in range(1, 80):
        sc = st.build_mock_scenario(cif_p, seed)
        seen_pairs.add((sc.group_a, sc.group_b))
        seen_exts.add(sc.out_ext)
        seen_pulls.add(sc.pull_mode)
        seen_sfxns.add(sc.scorefxn)
        seen_waters.add(sc.score_waters)
        seen_refs.add(sc.reference)

        # Safety: never pick metal-bridged C/D or non-contacting pairs
        assert {sc.group_a, sc.group_b} in ({"A", "B"}, {"F", "G"})
        assert sc.clones in (1, 2)
        assert len(sc.distances) in (2, 3)
        assert list(sc.distances) == sorted(sc.distances, key=float)

        # Safety: 2 distinct non-coordinating canonical protein mutations, non-WT, not C/P
        tokens = sc.mutations.split(",")
        assert len(tokens) == 2
        assert len(sc.expected_mutant_tags) == 2
        sites: set[tuple[str, int]] = set()
        for tok, tag in zip(tokens, sc.expected_mutant_tags, strict=True):
            ch, rest = tok.split(":")
            target_aa = rest[-1]
            resnum = int(rest[:-1])
            sites.add((ch, resnum))
            assert (ch, resnum) not in {("C", 2), ("D", 2)}  # metal-coordinating excluded
            assert ch in {"A", "B", "C", "D", "E"}  # protein chains only
            assert (ch, resnum) != ("E", 2)  # CRO excluded
            assert target_aa not in {"C", "P"}
            # Tag format: <chain>_<wt><resnum><target>
            tag_ch, tag_body = tag.split("_")
            assert tag_ch == ch
            wt_aa = tag_body[0]
            assert wt_aa != target_aa
            assert tag_body[1:] == f"{resnum}{target_aa}"
        assert len(sites) == 2

    assert seen_pairs == {("A", "B"), ("B", "A"), ("F", "G"), ("G", "F")}
    assert seen_exts == {".cif", ".pdb"}
    assert seen_pulls == {"svd", "com"}
    assert seen_sfxns == {"ref2015_cart", "ref2015"}
    assert seen_waters == {False, True}
    assert seen_refs == {None, "initial", "current"}


def test_validate_physics_bounds_mock_scenario() -> None:
    sc = st.MockScenario(
        seed=123,
        out_ext=".cif",
        group_a="F",
        group_b="G",
        mutations="A:3S,D:1A",
        expected_mutant_tags=("A_T3S", "D_R1A"),
        clones=2,
        distances=("0.5", "2", "4"),
        pull_mode="com",
        scorefxn="ref2015",
        score_waters=True,
        jitter_scale=1.0,
        smallshear=0.5,
        reference="initial",
    )

    # Passing payloads (including sc=-1.0 on tiny DNA duplex F/G)
    assert (
        st.validate_physics_bounds(
            "relax",
            {
                "summary": {
                    "final_score": -45.0,
                    "final_ca_rmsd": 0.4,
                    "final_ligand_heavy_rmsd": 0.2,
                    "final_metal_contact_max_dd": 0.08,
                    "final_chromophore_rmsd": 0.12,
                    "final_nucleic_heavy_rmsd": 0.35,
                }
            },
            scenario=sc,
        )
        == []
    )
    assert (
        st.validate_physics_bounds(
            "score",
            {
                "total_score": -40.0,
                "interface_metrics": {"interface_energy": -12.0, "sc": -1.0, "dSASA": 450.0},
            },
            scenario=sc,
        )
        == []
    )
    assert (
        st.validate_physics_bounds(
            "mutate",
            {
                "global_summary": [
                    {"variant": "A_T3S", "ddg": 0.8, "shell_ddg": 0.9},
                    {"variant": "D_R1A", "ddg": -0.3, "shell_ddg": -0.2},
                ]
            },
            scenario=sc,
        )
        == []
    )
    assert (
        st.validate_physics_bounds(
            "sample",
            {"interfaces": {"FG": {"summary": {"interface_dG": {"mean": -14.2}}}}},
            scenario=sc,
        )
        == []
    )
    assert (
        st.validate_physics_bounds(
            "dock",
            {"best_metrics": {"interface_energy": -15.0, "sc": -1.0, "rmsd": 0.6}},
            scenario=sc,
        )
        == []
    )
    assert (
        st.validate_physics_bounds(
            "dissociate",
            {
                "summary": {"mean_bound_dg_reu": -12.0, "mean_auc_reu_ang": -18.0},
                "per_distance": [
                    {"distance": 0.0, "mean_dg": -12.0},
                    {"distance": 0.5, "mean_dg": -9.0},
                    {"distance": 2.0, "mean_dg": -4.0},
                    {"distance": 4.0, "mean_dg": -1.0},
                ],
            },
            scenario=sc,
        )
        == []
    )

    # Failure cases: NaN/inf, wrong mutant tags, missing dynamic distance, RMSD breach
    assert st.validate_physics_bounds(
        "relax",
        {
            "summary": {
                "final_score": float("nan"),
                "final_ca_rmsd": 2.0,
                "final_ligand_heavy_rmsd": 0.2,
                "final_metal_contact_max_dd": 0.1,
                "final_chromophore_rmsd": 0.1,
                "final_nucleic_heavy_rmsd": 0.2,
            }
        },
        scenario=sc,
    )
    assert st.validate_physics_bounds(
        "score",
        {
            "total_score": -40.0,
            "interface_metrics": {"interface_energy": float("inf"), "sc": 0.5, "dSASA": 50.0},
        },
        scenario=sc,
    )
    assert st.validate_physics_bounds(
        "mutate",
        {"global_summary": [{"variant": "A_S100A", "ddg": 0.1, "shell_ddg": 0.1}]},
        scenario=sc,
    )
    assert st.validate_physics_bounds(
        "dissociate",
        {
            "summary": {"mean_bound_dg_reu": -12.0, "mean_auc_reu_ang": -18.0},
            "per_distance": [
                {"distance": 0.0, "mean_dg": -12.0},
                {"distance": 4.0, "mean_dg": -1.0},
            ],
        },
        scenario=sc,
    )


def test_run_audit_mock_conflicts_and_process_failure_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_in = tmp_path / "1ATP.cif"
    local_in.write_text("data_1ATP\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Cannot combine --offline with --input"):
        st.run_audit(mode="offline", verbosity="quiet", input_path=str(local_in))

    # Process failure skips build_mock_scenario and marks steps 3..8 SKIP
    def _boom_scenario(*_a, **_kw):
        raise AssertionError("build_mock_scenario must not be called when process fails")

    monkeypatch.setattr(st, "build_mock_scenario", _boom_scenario)
    monkeypatch.setattr(
        st,
        "fetch_1atp_cif",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no network fetch in --offline")),
    )

    def _fail_step2(
        cmd,
        log_path,
        *,
        quiet,
        step_index=1,
        banner_name="",
        total_steps=8,
        suppress_output_section=False,
    ):
        del cmd, quiet, banner_name, total_steps, suppress_output_section
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("log\n", encoding="utf-8")
        if step_index == 1:
            return 0, "patched\n"
        return 1, "boom\n"

    monkeypatch.setattr(st, "_run_streaming_step", _fail_step2)
    passed, results, _kept = st.run_audit(
        mode="offline",
        verbosity="quiet",
        output_dir=str(tmp_path / "mock_fail"),
        seed=42,
    )
    assert not passed
    assert [r.status for r in results] == [
        "PASS",
        "FAIL",
        "SKIP",
        "SKIP",
        "SKIP",
        "SKIP",
        "SKIP",
        "SKIP",
    ]


def test_run_audit_mock_end_to_end_flag_matrix_and_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "mock_run"
    seed = 123
    seen_cmds: dict[str, list[str]] = {}

    monkeypatch.setattr(
        st,
        "fetch_1atp_cif",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no RCSB fetch in --offline")),
    )

    def _fake_streaming(
        cmd,
        log_path,
        *,
        quiet,
        step_index=1,
        banner_name="",
        total_steps=8,
        suppress_output_section=False,
    ):
        del quiet, step_index, banner_name, total_steps, suppress_output_section
        mod = cmd[2]
        seen_cmds[mod] = list(cmd)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if mod == "protocols.cyzpatch":
            text = "\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n> Status : [OK] patched\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.process":
            out_path = Path(cmd[cmd.index("--output") + 1])
            if out_path.suffix == ".cif":
                _write_standardized_mock_grid_cif(out_path)
            else:
                _write_standardized_mock_grid_pdb(out_path)
            (out_path.parent / f"{out_path.stem}_LIG.params").write_text(
                "NAME LIG\n", encoding="utf-8"
            )
            (out_path.parent / f"{out_path.stem}_CRO.params").write_text(
                "NAME CRO\n", encoding="utf-8"
            )
            text = "=== OUTPUT ===\n> Elapsed : 0.1s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.relax":
            in_path = Path(cmd[3])
            rel_path = out_dir / f"{in_path.stem}_relaxed{in_path.suffix}"
            rel_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            (out_dir / "03_relax.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "03_relax.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "final_score": -50.0,
                            "final_ca_rmsd": 0.3,
                            "final_ligand_heavy_rmsd": 0.2,
                            "final_metal_contact_max_dd": 0.05,
                            "final_chromophore_rmsd": 0.1,
                            "final_nucleic_heavy_rmsd": 0.25,
                        }
                    }
                ),
                encoding="utf-8",
            )
            text = (
                "> Waters  : kept 2 waters (structural)\n"
                "> Metals  : metal swaps CYS C:2 -> CYZ\n"
                "> Chrom   : chromophore CRO\n"
                "Ligand (Å)  Metal Δd (Å)\n"
                "=== OUTPUT ===\n> Elapsed : 0.2s\n"
            )
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        scenario_data = json.loads((out_dir / "mock_scenario.json").read_text(encoding="utf-8"))
        if mod == "protocols.score":
            (out_dir / "04_score.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "04_score.json").write_text(
                json.dumps(
                    {
                        "total_score": -50.0,
                        "interface_metrics": {"interface_energy": -10.0, "sc": 0.5, "dSASA": 350.0},
                    }
                ),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.1s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.mutate":
            in_path = Path(cmd[3])
            mut_dir = out_dir / f"{in_path.stem}_mutants"
            mut_dir.mkdir(exist_ok=True)
            (mut_dir / "mut.cif").write_text("data_m\n", encoding="utf-8")
            (out_dir / "05_mutate.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "05_mutate.json").write_text(
                json.dumps(
                    {
                        "global_summary": [
                            {"variant": tag, "ddg": 0.5, "shell_ddg": 0.55}
                            for tag in scenario_data["expected_mutant_tags"]
                        ]
                    }
                ),
                encoding="utf-8",
            )
            text = (
                "> Waters : kept 2 waters (structural)\n"
                "Variant  Score (REU)\n"
                "Rank  Variant\n"
                "=== OUTPUT ===\n> Elapsed : 0.2s\n"
            )
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.sample":
            (out_dir / "06_sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "06_sample.json").write_text(
                json.dumps({"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -12.0}}}}}),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.dock":
            in_path = Path(cmd[3])
            dock_path = out_dir / f"{in_path.stem}_docked{in_path.suffix}"
            dock_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            (out_dir / "07_dock.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "07_dock.json").write_text(
                json.dumps({"best_metrics": {"interface_energy": -14.0, "sc": 0.6, "rmsd": 0.4}}),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        if mod == "protocols.dissociate":
            (out_dir / "08_dissociate.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            per_dist = [{"distance": 0.0, "mean_dg": -12.0}] + [
                {"distance": float(d), "mean_dg": -12.0 + float(d)}
                for d in scenario_data["distances"]
            ]
            (out_dir / "08_dissociate.json").write_text(
                json.dumps(
                    {
                        "summary": {"mean_bound_dg_reu": -12.0, "mean_auc_reu_ang": -20.0},
                        "per_distance": per_dist,
                    }
                ),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        raise AssertionError(f"Unexpected module {mod}")

    monkeypatch.setattr(st, "_run_streaming_step", _fake_streaming)

    passed, results, kept = st.run_audit(
        mode="offline",
        verbosity="default",
        output_dir=str(out_dir),
        seed=seed,
    )
    assert passed, [r for r in results if r.status != "PASS"]
    assert len(results) == 8
    assert kept == str(out_dir.resolve())
    assert (out_dir / "mock_grid.pdb").is_file()
    assert (out_dir / "mock_scenario.json").is_file()

    out_text = capsys.readouterr().out
    assert "> Mode      : offline (grid_nodes)\n" in out_text
    assert "> Verbosity : default\n" in out_text
    assert f"> Seed      : {seed}\n" in out_text
    assert "=== MOCK SCENARIO ===" not in out_text
    assert "\n\n\n" not in out_text

    # Verify strict per-step flag matrix
    assert "--smallshear" in seen_cmds["protocols.relax"]
    assert "--smallshear" not in seen_cmds["protocols.score"]
    assert "--smallshear" not in seen_cmds["protocols.mutate"]
    assert "--smallshear" in seen_cmds["protocols.sample"]
    assert "--smallshear" in seen_cmds["protocols.dock"]
    assert "--smallshear" in seen_cmds["protocols.dissociate"]

    assert "--reference" not in seen_cmds["protocols.score"]
    assert "--pull-mode" not in seen_cmds["protocols.dock"]
    assert "--pull-mode" in seen_cmds["protocols.sample"]
    assert "--pull-mode" in seen_cmds["protocols.dissociate"]
    assert "--distances" in seen_cmds["protocols.dissociate"]
    assert "--distances" not in seen_cmds["protocols.sample"]
    assert "--torsion-iterations" not in seen_cmds["protocols.score"]
    assert "--seed" not in seen_cmds["protocols.score"]
    for mod_cmds in seen_cmds.values():
        assert "--verbose" not in mod_cmds


def test_audit_mode_cli_and_api_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing mode or missing verbosity or conflicting flags -> argparse exit 2
    for bad_argv in (
        ["2fast2relax-audit"],
        ["2fast2relax-audit", "--offline"],
        ["2fast2relax-audit", "--default"],
        ["2fast2relax-audit", "--offline", "--online", "--default"],
        ["2fast2relax-audit", "--offline", "--default", "--verbose"],
    ):
        monkeypatch.setattr(sys, "argv", bad_argv)
        with pytest.raises(SystemExit) as exc:
            st.main()
        assert exc.value.code == 2
        capsys.readouterr()

    # --offline with --input -> exit 1 with clear message on stderr
    local_in = tmp_path / "1ATP.cif"
    local_in.write_text("data_1ATP\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["2fast2relax-audit", "--offline", "--default", "--input", str(local_in)]
    )
    with pytest.raises(SystemExit) as exc_conflict:
        st.main()
    assert exc_conflict.value.code == 1
    err_text = capsys.readouterr().err
    assert "--offline" in err_text
    assert "--input" in err_text

    # Invalid mode / verbosity in Python API -> ValueError
    with pytest.raises(ValueError, match="Invalid mode"):
        st.run_audit(mode="bogus", verbosity="default")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid verbosity"):
        st.run_audit(mode="offline", verbosity="bogus")  # type: ignore[arg-type]


def test_validate_log_contracts_mutate_verbose() -> None:
    ok_verbose = (
        "> Waters : kept 2 waters (structural)\n"
        "=== LOCAL RELAXATION : A_T3S ===\n"
        "=== WHOLE-POSE ΔΔG DECOMPOSITION ===\n"
        "Rank  Variant\n"
        "=== OUTPUT ===\n> Elapsed : 0.2s\n"
    )
    assert st.validate_log_contracts("mutate", ok_verbose, verbose_mode=True) == []

    missing_local = ok_verbose.replace("=== LOCAL RELAXATION : A_T3S ===\n", "")
    assert any(
        "LOCAL RELAXATION" in e
        for e in st.validate_log_contracts("mutate", missing_local, verbose_mode=True)
    )
    missing_ddg = ok_verbose.replace("=== WHOLE-POSE ΔΔG DECOMPOSITION ===\n", "")
    assert any(
        "WHOLE-POSE ΔΔG DECOMPOSITION" in e
        for e in st.validate_log_contracts("mutate", missing_ddg, verbose_mode=True)
    )


def test_run_audit_offline_verbose_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "mock_verbose"
    seed = 123
    seen_cmds: dict[str, list[str]] = {}

    monkeypatch.setattr(
        st,
        "fetch_1atp_cif",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("no RCSB fetch in --offline")),
    )

    def _fake_streaming(
        cmd,
        log_path,
        *,
        quiet,
        step_index=1,
        banner_name="",
        total_steps=8,
        suppress_output_section=False,
    ):
        del quiet, step_index, banner_name, total_steps, suppress_output_section
        mod = cmd[2]
        seen_cmds[mod] = list(cmd)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if mod == "protocols.cyzpatch":
            text = "\n=== 2FAST2RELAX : CYZ-CORRECTION ===\n\n> Status : [OK] patched\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.process":
            out_path = Path(cmd[cmd.index("--output") + 1])
            if out_path.suffix == ".cif":
                _write_standardized_mock_grid_cif(out_path)
            else:
                _write_standardized_mock_grid_pdb(out_path)
            (out_path.parent / f"{out_path.stem}_LIG.params").write_text(
                "NAME LIG\n", encoding="utf-8"
            )
            (out_path.parent / f"{out_path.stem}_CRO.params").write_text(
                "NAME CRO\n", encoding="utf-8"
            )
            text = "=== OUTPUT ===\n> Elapsed : 0.1s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.relax":
            in_path = Path(cmd[3])
            rel_path = out_dir / f"{in_path.stem}_relaxed{in_path.suffix}"
            rel_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            (out_dir / "03_relax.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "03_relax.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "final_score": -50.0,
                            "final_ca_rmsd": 0.3,
                            "final_ligand_heavy_rmsd": 0.2,
                            "final_metal_contact_max_dd": 0.05,
                            "final_chromophore_rmsd": 0.1,
                            "final_nucleic_heavy_rmsd": 0.25,
                        }
                    }
                ),
                encoding="utf-8",
            )
            text = (
                "> Waters  : kept 2 waters (structural)\n"
                "> Metals  : metal swaps CYS C:2 -> CYZ\n"
                "> Chrom   : chromophore CRO\n"
                "=== SCORE DECOMPOSITION ===\n"
                "Coordinates - 10\n"
                "Metal coordination - 4\n"
                "Base-pairing - 6\n"
                "Chromophore links - 2\n"
                "=== OUTPUT ===\n> Elapsed : 0.2s\n"
            )
            log_path.write_text(text, encoding="utf-8")
            return 0, text

        scenario_data = json.loads((out_dir / "mock_scenario.json").read_text(encoding="utf-8"))
        if mod == "protocols.score":
            (out_dir / "04_score.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "04_score.json").write_text(
                json.dumps(
                    {
                        "total_score": -50.0,
                        "interface_metrics": {"interface_energy": -10.0, "sc": 0.5, "dSASA": 350.0},
                    }
                ),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.1s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.mutate":
            in_path = Path(cmd[3])
            mut_dir = out_dir / f"{in_path.stem}_mutants"
            mut_dir.mkdir(exist_ok=True)
            (mut_dir / "mut.cif").write_text("data_m\n", encoding="utf-8")
            (out_dir / "05_mutate.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "05_mutate.json").write_text(
                json.dumps(
                    {
                        "global_summary": [
                            {"variant": tag, "ddg": 0.5, "shell_ddg": 0.55}
                            for tag in scenario_data["expected_mutant_tags"]
                        ]
                    }
                ),
                encoding="utf-8",
            )
            text = (
                "> Waters : kept 2 waters (structural)\n"
                "=== LOCAL RELAXATION : MUT ===\n"
                "=== WHOLE-POSE ΔΔG DECOMPOSITION ===\n"
                "Rank  Variant\n"
                "=== OUTPUT ===\n> Elapsed : 0.2s\n"
            )
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.sample":
            (out_dir / "06_sample.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "06_sample.json").write_text(
                json.dumps({"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -12.0}}}}}),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.dock":
            in_path = Path(cmd[3])
            dock_path = out_dir / f"{in_path.stem}_docked{in_path.suffix}"
            dock_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            (out_dir / "07_dock.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (out_dir / "07_dock.json").write_text(
                json.dumps({"best_metrics": {"interface_energy": -14.0, "sc": 0.6, "rmsd": 0.4}}),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.dissociate":
            (out_dir / "08_dissociate.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            per_dist = [{"distance": 0.0, "mean_dg": -12.0}] + [
                {"distance": float(d), "mean_dg": -12.0 + float(d)}
                for d in scenario_data["distances"]
            ]
            (out_dir / "08_dissociate.json").write_text(
                json.dumps(
                    {
                        "summary": {"mean_bound_dg_reu": -12.0, "mean_auc_reu_ang": -20.0},
                        "per_distance": per_dist,
                    }
                ),
                encoding="utf-8",
            )
            text = "> Waters : kept 2 waters (structural)\n=== OUTPUT ===\n> Elapsed : 0.2s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        raise AssertionError(f"Unexpected module {mod}")

    monkeypatch.setattr(st, "_run_streaming_step", _fake_streaming)

    passed, results, _kept = st.run_audit(
        mode="offline",
        verbosity="verbose",
        output_dir=str(out_dir),
        seed=seed,
    )
    assert passed, [r for r in results if r.status != "PASS"]
    out_text = capsys.readouterr().out
    assert "> Verbosity : verbose\n" in out_text

    # --verbose forwarded strictly to Steps 2-8, never Step 1
    assert "--verbose" not in seen_cmds["protocols.cyzpatch"]
    for mod in (
        "protocols.process",
        "protocols.relax",
        "protocols.score",
        "protocols.mutate",
        "protocols.sample",
        "protocols.dock",
        "protocols.dissociate",
    ):
        assert "--verbose" in seen_cmds[mod], f"Expected --verbose on {mod}"


def test_grid_nodes_geometry_and_clearance() -> None:
    import math

    from core.grid_nodes import NODES, AtomTuple, build_mock_pdb

    def _min_group_distance(atoms_a: list[AtomTuple], atoms_b: list[AtomTuple]) -> float:
        best = float("inf")
        for a in atoms_a:
            if not (math.isfinite(a[5]) and math.isfinite(a[6]) and math.isfinite(a[7])):
                continue
            for b in atoms_b:
                if not (math.isfinite(b[5]) and math.isfinite(b[6]) and math.isfinite(b[7])):
                    continue
                d = math.dist((a[5], a[6], a[7]), (b[5], b[6], b[7]))
                if d < best:
                    best = d
        return best

    required_nodes = (
        "protein_iface",
        "bridge_water",
        "metal_cys_his",
        "metal_water",
        "ligand_ethanol",
        "ligand",
        "buffer",
        "glycan",
        "dna_wc",
        "chromophore",
        "bulk_water",
    )
    for name in required_nodes:
        assert name in NODES, f"Missing expected node {name!r} in NODES"

    spatial_groups: dict[str, list[AtomTuple]] = {
        "iface": NODES["protein_iface"] + NODES["bridge_water"],
        "metal": NODES["metal_cys_his"] + NODES["metal_water"],
        "ligand_ethanol": NODES["ligand_ethanol"],
        "ligand": NODES["ligand"],
        "buffer": NODES["buffer"],
        "glycan": NODES["glycan"],
        "dna_wc": NODES["dna_wc"],
        "chromophore": NODES["chromophore"],
        "bulk_water": NODES["bulk_water"],
    }

    group_names = list(spatial_groups)
    for i, name_a in enumerate(group_names):
        for name_b in group_names[i + 1 :]:
            min_dist = _min_group_distance(spatial_groups[name_a], spatial_groups[name_b])
            assert min_dist >= 14.0, (
                f"Spatial groups {name_a!r} and {name_b!r} are too close: "
                f"{min_dist:.2f} Å (expected >= 14.0 Å)"
            )

    pdb_text = build_mock_pdb(["altloc_and_bad_atoms", "buffer"])
    assert "0.30" in pdb_text
    assert "0.70" in pdb_text
    assert "0.00" in pdb_text
    assert "nan" in pdb_text
    assert pdb_text.endswith("END\n")


def test_run_audit_all_modes_and_quiet_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. validate_log_contracts in quiet_mode enforces 0 stdout bytes
    assert st.validate_log_contracts("process", "", quiet_mode=True) == []
    assert st.validate_log_contracts("process", "unexpected\n", quiet_mode=True)

    # 2. verbosity="all" runs quiet, default, verbose with a single 1ATP fetch in online mode
    seen_calls: list[tuple[str, str, str | None, int | None]] = []
    fetch_count = 0
    orig_run = st.run_audit

    def _fake_fetch(dest: Path) -> Path:
        nonlocal fetch_count
        fetch_count += 1
        dest.write_bytes(gzip.compress(b"data_1ATP\n"))
        return dest

    def _spy_run(**kwargs):
        if kwargs["verbosity"] == "all":
            return orig_run(**kwargs)
        seen_calls.append(
            (kwargs["mode"], kwargs["verbosity"], kwargs["input_path"], kwargs["seed"])
        )
        exports_out = kwargs.get("_exports_out")
        if exports_out is not None and kwargs.get("output_dir"):
            sub_dir = Path(kwargs["output_dir"])
            exports_out.extend(
                [
                    str(sub_dir / "1ATP_processed.cif"),
                    str(sub_dir / "03_relax.csv"),
                ]
            )
        return (
            True,
            [
                st.StepResult(
                    index=1,
                    name="cyz_check",
                    status="PASS",
                    elapsed_s=0.01,
                    detail="patched",
                )
            ],
            kwargs["output_dir"],
        )

    monkeypatch.setattr(st, "fetch_1atp_cif", _fake_fetch)
    monkeypatch.setattr(st, "run_audit", _spy_run)

    out_dir = tmp_path / "all_online"
    ok, results, kept = orig_run(
        mode="online",
        verbosity="all",
        output_dir=str(out_dir),
        seed=42,
    )
    assert ok
    assert fetch_count == 1
    assert kept == str(out_dir.resolve())
    assert [c[1] for c in seen_calls] == ["quiet", "default", "verbose"]
    assert all(c[3] == 42 for c in seen_calls)
    assert [r.name for r in results] == [
        "quiet:cyz_check",
        "default:cyz_check",
        "verbose:cyz_check",
    ]
    out_text = capsys.readouterr().out
    q_idx = out_text.index("=== QUIET AUDIT SUMMARY ===")
    d_idx = out_text.index("=== DEFAULT AUDIT SUMMARY ===")
    v_idx = out_text.index("=== VERBOSE AUDIT SUMMARY ===")
    assert q_idx < d_idx < v_idx
    assert "AUDIT ALL-MODES SUMMARY" not in out_text
    assert "=== OUTPUT ===" not in out_text
    assert out_text.count("> Exports   : ") == 3
    for sub_v, section in (
        ("quiet", out_text[q_idx:d_idx]),
        ("default", out_text[d_idx:v_idx]),
        ("verbose", out_text[v_idx:]),
    ):
        assert f"> Directory : {out_dir.resolve() / sub_v}" in section
        assert f"> Logs      : {out_dir.resolve() / sub_v / 'logs'}" in section
        assert (
            section.index("> Passed    : ")
            < section.index("> Directory : ")
            < section.index("> Logs      : ")
            < section.index("> Exports   : ")
            < section.index("> Elapsed   : ")
        )
    assert "\n\n\n" not in out_text
    assert out_text.endswith("\n\n")

    # 2b. verbosity="all" with auto-cleanup omits Directory and Logs rows
    ok_clean, _res_clean, kept_clean = orig_run(
        mode="offline",
        verbosity="all",
        output_dir=None,
        keep_files=False,
        seed=42,
    )
    assert ok_clean
    assert kept_clean is None
    clean_out = capsys.readouterr().out
    assert "> Directory" not in clean_out
    assert "> Logs" not in clean_out

    # 3. CLI --all flag dispatches verbosity="all"
    seen_cli: list[dict] = []
    monkeypatch.setattr(
        st,
        "run_audit",
        lambda **kw: seen_cli.append(kw) or (True, [], None),
    )
    monkeypatch.setattr(sys, "argv", ["2fast2relax-audit", "--offline", "--all"])
    with pytest.raises(SystemExit) as exc_info:
        st.main()
    assert exc_info.value.code == 0
    assert seen_cli[-1]["mode"] == "offline"
    assert seen_cli[-1]["verbosity"] == "all"


def test_run_audit_offline_quiet_passes_empty_relax_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "offline_quiet"
    seed = 42

    def _fake_quiet_streaming(
        cmd,
        log_path,
        *,
        quiet,
        step_index=1,
        banner_name="",
        total_steps=8,
        suppress_output_section=False,
    ):
        del step_index, banner_name, total_steps, suppress_output_section
        assert quiet is True
        mod = cmd[2]
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

        if mod == "protocols.cyzpatch":
            return 0, ""

        if mod == "protocols.process":
            out_path = Path(cmd[cmd.index("--output") + 1])
            if out_path.suffix == ".cif":
                _write_standardized_mock_grid_cif(out_path)
            else:
                _write_standardized_mock_grid_pdb(out_path)
            (out_path.parent / f"{out_path.stem}_LIG.params").write_text(
                "NAME LIG\n", encoding="utf-8"
            )
            (out_path.parent / f"{out_path.stem}_CRO.params").write_text(
                "NAME CRO\n", encoding="utf-8"
            )
            return 0, ""

        if mod == "protocols.relax":
            in_path = Path(cmd[3])
            rel_path = out_dir / f"{in_path.stem}_relaxed{in_path.suffix}"
            rel_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            _write_fake_exports(
                out_dir,
                "03_relax",
                {
                    "summary": {
                        "final_score": -50.0,
                        "final_ca_rmsd": 0.3,
                        "final_ligand_heavy_rmsd": 0.2,
                        "final_metal_contact_max_dd": 0.05,
                        "final_chromophore_rmsd": 0.1,
                        "final_nucleic_heavy_rmsd": 0.25,
                    }
                },
            )
            return 0, ""

        sc = json.loads((out_dir / "mock_scenario.json").read_text(encoding="utf-8"))
        if mod == "protocols.score":
            _write_fake_exports(
                out_dir,
                "04_score",
                {
                    "total_score": -50.0,
                    "interface_metrics": {"interface_energy": -10.0, "sc": 0.5, "dSASA": 200.0},
                },
            )
        elif mod == "protocols.mutate":
            in_path = Path(cmd[3])
            mut_dir = out_dir / f"{in_path.stem}_mutants"
            mut_dir.mkdir(exist_ok=True)
            (mut_dir / "mut.pdb").write_text("END\n", encoding="utf-8")
            _write_fake_exports(
                out_dir,
                "05_mutate",
                {
                    "global_summary": [
                        {"variant": tag, "ddg": 0.5, "shell_ddg": 0.5}
                        for tag in sc["expected_mutant_tags"]
                    ]
                },
            )
        elif mod == "protocols.sample":
            _write_fake_exports(
                out_dir,
                "06_sample",
                {"interfaces": {"AB": {"summary": {"interface_dG": {"mean": -12.0}}}}},
            )
        elif mod == "protocols.dock":
            in_path = Path(cmd[3])
            dock_path = out_dir / f"{in_path.stem}_docked{in_path.suffix}"
            dock_path.write_text(in_path.read_text(encoding="utf-8"), encoding="utf-8")
            _write_fake_exports(
                out_dir,
                "07_dock",
                {"best_metrics": {"interface_energy": -14.0, "sc": 0.6, "rmsd": 0.4}},
            )
        elif mod == "protocols.dissociate":
            per_dist = [{"distance": 0.0, "mean_dg": -12.0}] + [
                {"distance": float(d), "mean_dg": -12.0 + float(d)} for d in sc["distances"]
            ]
            _write_fake_exports(
                out_dir,
                "08_dissociate",
                {
                    "summary": {"mean_bound_dg_reu": -12.0, "mean_auc_reu_ang": -20.0},
                    "per_distance": per_dist,
                },
            )
        return 0, ""

    monkeypatch.setattr(st, "_run_streaming_step", _fake_quiet_streaming)
    ok, results, _kept = st.run_audit(
        mode="offline",
        verbosity="quiet",
        output_dir=str(out_dir),
        seed=seed,
    )
    assert ok, [r for r in results if r.status != "PASS"]
    assert all(r.status == "PASS" for r in results)


def test_audit_rejects_chainless_metal_swap_in_step3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_streaming(
        cmd,
        log_path: Path,
        *,
        cwd: Path | None = None,
        quiet: bool,
        step_index: int = 1,
        total_steps: int = 8,
        banner_name: str | None = None,
        suppress_output_section: bool = False,
    ):
        del cwd, quiet, step_index, total_steps, banner_name, suppress_output_section
        mod = cmd[2]
        if mod == "protocols.cyzpatch":
            text = "=== 2FAST2RELAX : CYZ-CORRECTION ===\n> Status : Already patched\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.process":
            out_path = Path(cmd[cmd.index("--output") + 1])
            if out_path.suffix == ".cif":
                _write_standardized_mock_grid_cif(out_path)
            else:
                _write_standardized_mock_grid_pdb(out_path)
            (out_path.parent / f"{out_path.stem}_LIG.params").write_text(
                "NAME LIG\nIO_STRING LIG Z\n", encoding="utf-8"
            )
            (out_path.parent / f"{out_path.stem}_CRO.params").write_text(
                "NAME CRO\nIO_STRING CRO X\n", encoding="utf-8"
            )
            text = "=== 2FAST2RELAX : PROCESS ===\n=== OUTPUT ===\n> Elapsed : 0.1s\n"
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        if mod == "protocols.relax":
            in_path = Path(cmd[3])
            out_dir = Path(cmd[cmd.index("--output-directory") + 1])
            out_path = out_dir / f"{in_path.stem}_relaxed{in_path.suffix}"
            csv_path = out_dir / "03_relax.csv"
            json_path = out_dir / "03_relax.json"
            out_path.write_text(
                "REMARK   3 ROSETTA_PARAMS mock.params\n"
                "REMARK   3 FIXED_CHROMOPHORE E:2 CRO\nEND\n",
                encoding="utf-8",
            )
            csv_path.write_text("final_score,final_rmsd\n-50.0,0.2\n", encoding="utf-8")
            json_path.write_text(
                json.dumps({"final_score": -50.0, "final_rmsd": 0.2}),
                encoding="utf-8",
            )
            # Chainless metal swap must fail the chain-prefixed Step 3 regex check
            text = (
                "> Waters  : kept 2 waters (structural)\n"
                "> Metals  : metal swaps CYS 2 -> CYZ\n"
                "> Chrom   : chromophore CRO\n"
                "Ligand (Å)  Metal Δd (Å)\n"
                "=== OUTPUT ===\n> Elapsed : 0.2s\n"
            )
            log_path.write_text(text, encoding="utf-8")
            return 0, text
        log_path.write_text("=== OUTPUT ===\n", encoding="utf-8")
        return 0, "=== OUTPUT ===\n"

    monkeypatch.setattr(st, "_run_streaming_step", _fake_streaming)

    ok, results, _kept = st.run_audit(
        mode="offline",
        verbosity="default",
        output_dir=str(tmp_path / "chainless_fail"),
        seed=42,
    )
    assert not ok
    step3 = next(r for r in results if r.index == 3 and r.name == "relax")
    assert step3.status == "FAIL"
    assert any("chain-prefixed mock metal swap" in err for err in step3.errors)


def test_audit_reports_cpu_offline_solvation_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def _fail_step2(
        cmd,
        log_path,
        *,
        quiet,
        step_index=1,
        banner_name="",
        total_steps=8,
        suppress_output_section=False,
    ):
        del cmd, quiet, banner_name, total_steps, suppress_output_section
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("log\n", encoding="utf-8")
        return (0, "patched\n") if step_index == 1 else (1, "boom\n")

    monkeypatch.setattr(st, "_run_streaming_step", _fail_step2)

    st.run_audit(
        mode="offline",
        verbosity="default",
        output_dir=str(tmp_path / "cpu_off"),
        platform="CPU",
        seed=42,
    )
    out_cpu = capsys.readouterr().out
    assert out_cpu.count("off (CPU offline mode)") == 2

    st.run_audit(
        mode="offline",
        verbosity="default",
        output_dir=str(tmp_path / "cuda_on"),
        platform="CUDA",
        seed=42,
    )
    out_cuda = capsys.readouterr().out
    assert "off (CPU offline mode)" not in out_cuda
