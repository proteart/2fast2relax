"""Pure-Python unit tests and opt-in live 1ATP integration test for protocols.stresstest."""

from __future__ import annotations

import gzip
import json
import shutil
import sys
import urllib.error
from pathlib import Path

import pytest

from protocols import stresstest as st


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
        "\n=== [2/9] 2FAST2RELAX : PROCESS ===\n\n> Input : 1ATP.cif.gz\n"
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
    assert capsys.readouterr().out == ("\n=== [3/9] 2FAST2RELAX : RELAX ===\n\nboom\n")


def _write_fake_exports(outdir: Path, stem: str, payload: dict) -> None:
    (outdir / f"{stem}.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")
    (outdir / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_stresstest_dependency_skipping_and_exit_codes(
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
        total_steps: int = 9,
    ) -> tuple[int, str]:
        del log_path, quiet, banner_name, total_steps
        mod = cmd[cmd.index("-m") + 1]
        seen_steps.append((step_index, mod))
        if mod == "protocols.process":
            return 1, "boom"
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _fail_process)
    out1 = tmp_path / "run_fail_process"
    passed, results, _kept = st.run_stresstest(
        output_dir=str(out1), input_path=str(local_in), quiet=True
    )
    assert not passed
    assert seen_steps == [(1, "protocols.cyzpatch"), (2, "protocols.process")]
    by_name = {r.name: r.status for r in results}
    assert by_name["cyz_check"] == "PASS"
    assert by_name["process"] == "FAIL"
    for skipped in ("relax", "score", "mutate", "sample", "dock", "dissociate", "score_quiet"):
        assert by_name[skipped] == "SKIP"
    assert "FAILED" in capsys.readouterr().err

    # 2. Relax failure (step 3) skips steps 4-9 after cyz_check and process ran
    seen_steps.clear()
    out2 = tmp_path / "run_fail_relax"

    def _fail_relax(
        cmd: list[str],
        log_path: Path,
        *,
        quiet: bool,
        step_index: int = 1,
        banner_name: str = "",
        total_steps: int = 9,
    ) -> tuple[int, str]:
        del log_path, quiet, banner_name, total_steps
        mod = cmd[cmd.index("-m") + 1]
        seen_steps.append((step_index, mod))
        if mod == "protocols.process":
            (out2 / "1ATP_processed.cif").write_text("data_1ATP\n", encoding="utf-8")
            (out2 / "1ATP_processed_ATP.params").write_text("NAME ATP\n", encoding="utf-8")
            return 0, _good_log("process")
        if mod == "protocols.relax":
            return 2, "relax failed"
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _fail_relax)
    passed2, results2, _kept2 = st.run_stresstest(
        output_dir=str(out2), input_path=str(local_in), quiet=True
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
    for skipped in ("score", "mutate", "sample", "dock", "dissociate", "score_quiet"):
        assert by_name2[skipped] == "SKIP"
    capsys.readouterr()

    # 3. Full pass across all 9 steps + merged live banners & main() exit codes
    out3 = tmp_path / "run_all_pass"

    def _pass_all(
        cmd: list[str],
        log_path: Path,
        *,
        quiet: bool,
        step_index: int = 1,
        banner_name: str = "",
        total_steps: int = 9,
    ) -> tuple[int, str]:
        del log_path
        mod = cmd[cmd.index("-m") + 1]
        step = mod.split(".", 1)[1]
        if not quiet:
            label = banner_name or step.upper()
            sys.stdout.write(f"\n=== [{step_index}/{total_steps}] 2FAST2RELAX : {label} ===\n")
        if step == "process":
            (out3 / "1ATP_processed.cif").write_text("data_1ATP\n", encoding="utf-8")
            (out3 / "1ATP_processed_ATP.params").write_text("NAME ATP\n", encoding="utf-8")
            return 0, _good_log("process")
        if step == "relax":
            (out3 / "1ATP_processed_relaxed.cif").write_text("data_1ATP\n", encoding="utf-8")
            _write_fake_exports(out3, "03_relax", payloads["relax"])
            return 0, _good_log("relax")
        if step == "score":
            _write_fake_exports(out3, "04_score", payloads["score"])
            return 0, _good_log("score")
        if step == "mutate":
            mut_dir = out3 / "1ATP_processed_relaxed_mutants"
            mut_dir.mkdir(exist_ok=True)
            (mut_dir / "1ATP_processed_relaxed_A_S100A.cif").write_text("data_\n", encoding="utf-8")
            _write_fake_exports(out3, "05_mutate", payloads["mutate"])
            return 0, _good_log("mutate")
        if step == "sample":
            _write_fake_exports(out3, "06_sample", payloads["sample"])
            return 0, _good_log("sample")
        if step == "dock":
            (out3 / "1ATP_processed_relaxed_docked.cif").write_text("data_1ATP\n", encoding="utf-8")
            _write_fake_exports(out3, "07_dock", payloads["dock"])
            return 0, _good_log("dock")
        if step == "dissociate":
            _write_fake_exports(out3, "08_dissociate", payloads["dissociate"])
            return 0, _good_log("dissociate")
        return 0, "patched"

    monkeypatch.setattr(st, "_run_streaming_step", _pass_all)
    monkeypatch.setattr(st, "_run_quiet_capture_step", lambda _cmd, _log: (0, "", ""))

    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-stresstest", "--input", str(local_in), "--output-directory", str(out3)],
    )
    with pytest.raises(SystemExit) as exc_ok:
        st.main()
    assert exc_ok.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("\n=== 2FAST2RELAX : STRESSTEST ===\n\n")
    assert "\n\n=== [1/9] 2FAST2RELAX : CYZ-CORRECTION ===\n" in captured.out
    assert "\n\n=== [2/9] 2FAST2RELAX : PROCESS ===\n" in captured.out
    assert "\n\n=== [9/9] SCORE (QUIET) ===\n\n> Stdout : 0 bytes\n" in captured.out
    assert "\n\n=== STRESS TEST SUMMARY ===\n" in captured.out
    assert "\n\n\n" not in captured.out
    assert "9/9 steps" in captured.out
    assert captured.out.endswith("\n\n")
    assert not captured.out.endswith("\n\n\n")
    last_line = captured.out.rstrip().splitlines()[-1]
    assert last_line.startswith("> Elapsed   : ")

    # Quiet pass emits nothing on stdout or stderr
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-stresstest",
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
            "2fast2relax-stresstest",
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


def test_stresstest_opening_banner_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    local_in = tmp_path / "1ATP.cif"
    local_in.write_text("data_1ATP\n", encoding="utf-8")
    monkeypatch.setattr(st, "_run_streaming_step", lambda *_a, **_kw: (1, ""))

    kept: str | None = None
    try:
        _passed, _res, kept = st.run_stresstest(
            input_path=str(local_in),
            platform="CPU",
            keep_files=True,
            quiet=False,
        )
        out_keep = capsys.readouterr().out
        assert "(local)" in out_keep
        assert "> Platform   : CPU\n" in out_keep
        assert "> Keep files : on\n" in out_keep
    finally:
        if kept is not None:
            shutil.rmtree(kept, ignore_errors=True)
    if kept is not None:
        assert not Path(kept).exists()

    st.run_stresstest(
        output_dir=str(tmp_path / "out_default"),
        input_path=str(local_in),
        platform="auto",
        keep_files=False,
        quiet=False,
    )
    out_default = capsys.readouterr().out
    assert "Keep files" not in out_default


@pytest.mark.stresstest
@pytest.mark.openmm
@pytest.mark.pyrosetta
def test_stresstest_live_1atp(request: pytest.FixtureRequest) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pyrosetta")
    out_dir = request.config.getoption("--stresstest-out")
    in_path = request.config.getoption("--stresstest-input")
    platform = request.config.getoption("--stresstest-platform")
    print(flush=True)
    passed, results, _kept = st.run_stresstest(
        output_dir=out_dir,
        input_path=in_path,
        platform=platform,
        keep_files=bool(out_dir),
        quiet=False,
    )
    failed = [
        f"[{r.index}] {r.name}: {r.status} - {r.detail}" for r in results if r.status != "PASS"
    ]
    assert passed, "Stress test failed:\n" + "\n".join(failed)
