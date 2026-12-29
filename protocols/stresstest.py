"""Built-in live-RCSB 1ATP end-to-end stress test runner for 2Fast2Relax."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from core.cli import format_elapsed, windows_to_wsl_path
from core.console import (
    format_table,
    join_parts,
    print_kv_block,
    print_protocol_banner,
    print_section,
    print_warn,
)

RCSB_1ATP_URL = "https://files.rcsb.org/download/1ATP.cif.gz"
DEFAULT_GROUP_A = "A,C,D"
DEFAULT_GROUP_B = "B"
DEFAULT_MUTATIONS = "A:100A,A:120G"
DEFAULT_RELAX_SCALE = 1
DEFAULT_CLONES = 2
DEFAULT_DISTANCES = ("1", "2", "4")
DEFAULT_SEED = 42

_SECTION_HEADER_RE = re.compile(r"^=== .+ ===$")
_PROTOCOL_BANNER_RE = re.compile(r"^=== 2FAST2RELAX : (.+) ===$")
_WATERS_KEPT_RE = re.compile(r"\bkept \d+ waters? \(")
_CLONE_HASH_RE = re.compile(r"Clone #\d+")
_BAD_SINGULAR_RE = re.compile(
    r"(?<![\d.])1 (?:residues|clones|variants|rows|contacts|waters|cycles|points)\b"
)
_FORBIDDEN_LOG_MARKERS = (
    "PyRosetta-4",
    "core.init:",
    "basic.random.init_random_generator:",
)


@dataclass
class StepResult:
    """Recorded outcome of a single stress-test step."""

    index: int
    name: str
    status: str  # "PASS", "FAIL", or "SKIP"
    elapsed_s: float
    detail: str
    log_path: str | None = None
    errors: list[str] = field(default_factory=list)


def fetch_1atp_cif(
    dest_path: Path,
    *,
    url: str = RCSB_1ATP_URL,
    timeout: float = 60.0,
) -> Path:
    """Download 1ATP.cif.gz from RCSB and verify it is non-empty valid gzip data."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download {url} ({exc}). Pass --input PATH to use a local "
            "1ATP.cif or 1ATP.cif.gz file offline."
        ) from exc

    if not data:
        raise RuntimeError(
            f"Downloaded empty response from {url}. Pass --input PATH to use a local "
            "1ATP.cif or 1ATP.cif.gz file offline."
        )

    dest_path.write_bytes(data)
    try:
        with gzip.open(dest_path, "rb") as gz:
            sample = gz.read(64)
        if not sample:
            raise gzip.BadGzipFile("Decompressed gzip stream is empty.")
    except (gzip.BadGzipFile, OSError, EOFError) as exc:
        dest_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file from {url} is not valid gzip data ({exc}). "
            "Pass --input PATH to use a local 1ATP.cif or 1ATP.cif.gz file offline."
        ) from exc

    return dest_path


def validate_log_contracts(step_name: str, log_text: str) -> list[str]:
    """Validate terminal logging contracts for a protocol step log."""
    errors: list[str] = []

    headers = [
        line.strip() for line in log_text.splitlines() if _SECTION_HEADER_RE.match(line.strip())
    ]
    if not headers or headers[-1] != "=== OUTPUT ===":
        last_seen = headers[-1] if headers else "<none>"
        errors.append(f"Last section header must be '=== OUTPUT ===' (got {last_seen!r})")

    if "\n\n\n" in log_text:
        errors.append("Consecutive blank lines ('\\n\\n\\n') found in log")

    for marker in _FORBIDDEN_LOG_MARKERS:
        if marker in log_text:
            errors.append(f"Forbidden banner/init tracer found in log: {marker!r}")

    if _CLONE_HASH_RE.search(log_text):
        errors.append(f"Unexpected 'Clone #<N>' prefix found in {step_name} log")

    bad_singular = _BAD_SINGULAR_RE.search(log_text)
    if bad_singular:
        errors.append(f"Improper singular pluralization found: {bad_singular.group(0)!r}")

    if not re.search(r"^> Elapsed\s+:", log_text, re.MULTILINE):
        errors.append("Missing '> Elapsed :' row in OUTPUT section")

    if step_name in {"relax", "score", "mutate", "sample", "dock", "dissociate"} and not (
        _WATERS_KEPT_RE.search(log_text)
    ):
        errors.append("Missing standardized 'kept <N> waters (...)' wording")

    if step_name == "mutate":
        if not re.search(r"^Variant\s+Score \(REU\)", log_text, re.MULTILINE):
            errors.append("Expected streaming 'Variant  Score (REU)' header in mutate table")
        if "Rank  Variant" not in log_text:
            errors.append("Expected 'Rank  Variant' header in mutate summary table")

    return errors


def validate_csv_and_json(csv_path: Path, json_path: Path) -> tuple[dict | None, list[str]]:
    """Validate exported CSV (>= 2 non-empty lines) and JSON (valid object)."""
    errors: list[str] = []
    if not csv_path.is_file():
        errors.append(f"Missing CSV export: {csv_path}")
    else:
        lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < 2:
            errors.append(f"CSV export has fewer than 2 non-empty lines ({len(lines)}): {csv_path}")

    payload: dict | None = None
    if not json_path.is_file():
        errors.append(f"Missing JSON export: {json_path}")
    else:
        try:
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            errors.append(f"Invalid JSON export {json_path}: {exc}")
        else:
            if isinstance(loaded, dict):
                payload = loaded
            else:
                errors.append(f"Expected JSON object in {json_path}, got {type(loaded).__name__}")

    return payload, errors


def _require_float(mapping: dict, key: str, label: str, errors: list[str]) -> float | None:
    val = mapping.get(key)
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        errors.append(f"Missing numeric field {label} ({key})")
        return None
    return float(val)


def validate_physics_bounds(step_name: str, payload: dict) -> list[str]:
    """Check scientific sanity bounds against a protocol's exported JSON payload."""
    errors: list[str] = []

    if step_name == "relax":
        summary = payload.get("summary")
        if not isinstance(summary, dict):
            return ["Missing 'summary' object in relax JSON"]
        final_score = _require_float(summary, "final_score", "summary.final_score", errors)
        ca_rmsd = _require_float(summary, "final_ca_rmsd", "summary.final_ca_rmsd", errors)
        lig_rmsd = _require_float(
            summary, "final_ligand_heavy_rmsd", "summary.final_ligand_heavy_rmsd", errors
        )
        met_dd = _require_float(
            summary, "final_metal_contact_max_dd", "summary.final_metal_contact_max_dd", errors
        )
        if final_score is not None and not (final_score < -1000.0):
            errors.append(f"relax final_score = {final_score:.2f} REU (expected < -1000)")
        if ca_rmsd is not None and not (ca_rmsd < 1.0):
            errors.append(f"relax Cα RMSD = {ca_rmsd:.3f} Å (expected < 1.0)")
        if lig_rmsd is not None and not (lig_rmsd < 0.8):
            errors.append(f"relax ligand RMSD = {lig_rmsd:.3f} Å (expected < 0.8)")
        if met_dd is not None and not (met_dd < 0.30):
            errors.append(f"relax max metal Δd = {met_dd:.3f} Å (expected < 0.30)")

    elif step_name == "score":
        total = _require_float(payload, "total_score", "total_score", errors)
        iface = payload.get("interface_metrics")
        if total is not None and not (total < -1000.0):
            errors.append(f"score total_score = {total:.2f} REU (expected < -1000)")
        if not isinstance(iface, dict):
            errors.append("Missing 'interface_metrics' object in score JSON")
            return errors
        ie = _require_float(iface, "interface_energy", "interface_metrics.interface_energy", errors)
        sc = _require_float(iface, "sc", "interface_metrics.sc", errors)
        dsasa = _require_float(iface, "dSASA", "interface_metrics.dSASA", errors)
        if ie is not None and not (ie < -100.0):
            errors.append(f"score interface_energy = {ie:.2f} REU (expected < -100)")
        if sc is not None and not (sc > 0.60):
            errors.append(f"score sc = {sc:.3f} (expected > 0.60)")
        if dsasa is not None and not (dsasa > 2500.0):
            errors.append(f"score dSASA = {dsasa:.1f} Å² (expected > 2500)")

    elif step_name == "mutate":
        rows = payload.get("global_summary")
        if not isinstance(rows, list):
            return ["Missing 'global_summary' list in mutate JSON"]
        by_var = {r.get("variant"): r for r in rows if isinstance(r, dict)}
        for tag in ("A_S100A", "A_R120G"):
            entry = by_var.get(tag)
            if not isinstance(entry, dict):
                errors.append(f"Missing expected variant {tag!r} in mutate global_summary")
                continue
            ddg = _require_float(entry, "ddg", f"{tag}.ddg", errors)
            shell_ddg = _require_float(entry, "shell_ddg", f"{tag}.shell_ddg", errors)
            if ddg is not None:
                if tag == "A_S100A":
                    if not (-6.0 <= ddg <= 6.0):
                        errors.append(
                            f"mutate {tag} ΔΔG = {ddg:+.3f} REU (expected in [-6.0, 6.0])"
                        )
                elif not (ddg > 0.0):
                    errors.append(f"mutate {tag} ΔΔG = {ddg:+.3f} REU (expected > 0.0)")
            if ddg is not None and shell_ddg is not None and not (abs(ddg - shell_ddg) < 0.25):
                errors.append(
                    f"mutate {tag} |ΔΔG - ΔShell| = {abs(ddg - shell_ddg):.3f} REU "
                    "(expected < 0.25)"
                )

    elif step_name == "sample":
        interfaces = payload.get("interfaces")
        if not isinstance(interfaces, dict) or not interfaces:
            return ["Missing non-empty 'interfaces' object in sample JSON"]
        first_iface = next(iter(interfaces.values()))
        dg_stats = (
            first_iface.get("summary", {}).get("interface_dG", {})
            if isinstance(first_iface, dict)
            else {}
        )
        mean_dg = _require_float(dg_stats, "mean", "interfaces.*.summary.interface_dG.mean", errors)
        if mean_dg is not None and not (-75.0 <= mean_dg <= -10.0):
            errors.append(f"sample mean interface ΔG = {mean_dg:.2f} REU (expected in [-75, -10])")

    elif step_name == "dock":
        best = payload.get("best_metrics")
        if not isinstance(best, dict):
            return ["Missing 'best_metrics' object in dock JSON"]
        ie = _require_float(best, "interface_energy", "best_metrics.interface_energy", errors)
        sc = _require_float(best, "sc", "best_metrics.sc", errors)
        rmsd = _require_float(best, "rmsd", "best_metrics.rmsd", errors)
        if ie is not None and not (ie < -100.0):
            errors.append(f"dock best interface_energy = {ie:.2f} REU (expected < -100)")
        if sc is not None and not (sc > 0.65):
            errors.append(f"dock best sc = {sc:.3f} (expected > 0.65)")
        if rmsd is not None and not (rmsd < 0.5):
            errors.append(f"dock best RMSD = {rmsd:.3f} Å (expected < 0.5)")

    elif step_name == "dissociate":
        summary = payload.get("summary")
        if not isinstance(summary, dict):
            errors.append("Missing 'summary' object in dissociate JSON")
        else:
            bound_dg = _require_float(
                summary, "mean_bound_dg_reu", "summary.mean_bound_dg_reu", errors
            )
            auc = _require_float(summary, "mean_auc_reu_ang", "summary.mean_auc_reu_ang", errors)
            if bound_dg is not None and not (bound_dg < -15.0):
                errors.append(f"dissociate bound ΔG = {bound_dg:.2f} REU (expected < -15)")
            if auc is not None and not (auc < -40.0):
                errors.append(f"dissociate integrated AUC = {auc:.2f} REU·Å (expected < -40)")

        per_dist = payload.get("per_distance")
        if not isinstance(per_dist, list):
            errors.append("Missing 'per_distance' list in dissociate JSON")
        else:
            dg_by_dist: dict[float, float] = {}
            for row in per_dist:
                if isinstance(row, dict) and isinstance(row.get("distance"), (int, float)):
                    val = row.get("mean_dg")
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        dg_by_dist[round(float(row["distance"]), 4)] = float(val)
            d0 = dg_by_dist.get(0.0)
            d4 = dg_by_dist.get(4.0)
            if d0 is None or d4 is None:
                errors.append("Missing 0.0 Å or 4.0 Å entry in dissociate per_distance")
            elif not (d4 > d0):
                errors.append(
                    f"dissociate mean ΔG at 4.0 Å ({d4:.2f}) must be less negative than at "
                    f"0.0 Å ({d0:.2f})"
                )

    return errors


def _run_streaming_step(
    cmd: list[str],
    log_path: Path,
    *,
    quiet: bool,
    step_index: int = 1,
    banner_name: str = "",
    total_steps: int = 9,
) -> tuple[int, str]:
    """Execute a subprocess, saving raw output to log_path and streaming merged banner live."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[str] = []
    emitted_header = False
    pending_blanks: list[str] = []
    last_ended_newline = True
    with (
        open(log_path, "w", encoding="utf-8") as log_f,
        subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc,
    ):
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                chunks.append(line)
                log_f.write(line)
                log_f.flush()
                if quiet:
                    continue
                if not emitted_header:
                    if not line.strip():
                        continue
                    sys.stdout.write("\n")
                    match = _PROTOCOL_BANNER_RE.match(line.strip())
                    if match is not None:
                        sys.stdout.write(
                            f"=== [{step_index}/{total_steps}] 2FAST2RELAX : {match.group(1)} ===\n"
                        )
                        last_ended_newline = True
                    else:
                        label = banner_name or "STEP"
                        sys.stdout.write(
                            f"=== [{step_index}/{total_steps}] 2FAST2RELAX : {label} ===\n\n"
                        )
                        sys.stdout.write(line)
                        last_ended_newline = line.endswith("\n")
                    sys.stdout.flush()
                    emitted_header = True
                elif not line.strip():
                    pending_blanks.append(line)
                else:
                    if pending_blanks:
                        sys.stdout.write("".join(pending_blanks))
                        pending_blanks.clear()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    last_ended_newline = line.endswith("\n")
            rc = proc.wait()
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
    if not quiet:
        if not emitted_header:
            label = banner_name or "STEP"
            sys.stdout.write(f"\n=== [{step_index}/{total_steps}] 2FAST2RELAX : {label} ===\n")
            sys.stdout.flush()
        elif not last_ended_newline:
            sys.stdout.write("\n")
            sys.stdout.flush()
    return rc, "".join(chunks)


def _run_quiet_capture_step(cmd: list[str], log_path: Path) -> tuple[int, str, str]:
    """Execute a subprocess capturing stdout and stderr separately."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    with open(log_path, "w", encoding="utf-8") as log_f:
        log_f.write(f"returncode = {proc.returncode}\n")
        log_f.write(f"stdout_bytes = {len(proc.stdout)}\n")
        if proc.stdout:
            log_f.write("--- STDOUT ---\n")
            log_f.write(proc.stdout)
            if not proc.stdout.endswith("\n"):
                log_f.write("\n")
        if proc.stderr:
            log_f.write("--- STDERR ---\n")
            log_f.write(proc.stderr)
            if not proc.stderr.endswith("\n"):
                log_f.write("\n")
    return proc.returncode, proc.stdout, proc.stderr


def _module_cmd(module_name: str, *args: str) -> list[str]:
    return [sys.executable, "-m", f"protocols.{module_name}", *args]


def _step_summary_detail(step_name: str, payload: dict | None, errors: list[str]) -> str:
    if errors:
        return errors[0]
    if payload is None:
        return "ok"
    if step_name == "relax":
        s = payload.get("summary", {})
        return f"score = {s.get('final_score', 0.0):.1f} REU"
    if step_name == "score":
        iface = payload.get("interface_metrics", {})
        return (
            f"score = {payload.get('total_score', 0.0):.1f} ··· "
            f"ie = {iface.get('interface_energy', 0.0):.1f}"
        )
    if step_name == "mutate":
        by_var = {r.get("variant"): r for r in payload.get("global_summary", [])}
        parts = [
            f"{tag} = {by_var[tag]['ddg']:+.2f}" for tag in ("A_S100A", "A_R120G") if tag in by_var
        ]
        return join_parts(*parts) or "ok"
    if step_name == "sample":
        first = next(iter(payload.get("interfaces", {}).values()), {})
        mean_dg = first.get("summary", {}).get("interface_dG", {}).get("mean", 0.0)
        return f"mean ΔG = {mean_dg:.2f} REU"
    if step_name == "dock":
        b = payload.get("best_metrics", {})
        return f"ie = {b.get('interface_energy', 0.0):.1f} ··· sc = {b.get('sc', 0.0):.3f}"
    if step_name == "dissociate":
        s = payload.get("summary", {})
        return f"bound = {s.get('mean_bound_dg_reu', 0.0):.1f} ··· AUC = {s.get('mean_auc_reu_ang', 0.0):.1f}"
    return "ok"


def run_stresstest(
    *,
    output_dir: str | None = None,
    input_path: str | None = None,
    platform: str = "auto",
    keep_files: bool = False,
    quiet: bool = False,
) -> tuple[bool, list[StepResult], str | None]:
    """Run the 9-step live-RCSB 1ATP stress test and return (passed, results, kept_dir)."""
    t_all = time.perf_counter()
    explicit_dir = output_dir is not None
    if explicit_dir:
        workdir = Path(windows_to_wsl_path(output_dir)).resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        cleanup_dir = False
    else:
        workdir = Path(tempfile.mkdtemp(prefix="2fast2relax_stresstest_"))
        cleanup_dir = not keep_files

    logs_dir = workdir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results: list[StepResult] = []
    kept_dir: str | None = None

    try:
        if input_path is not None:
            resolved_input = Path(windows_to_wsl_path(input_path)).resolve()
            if not resolved_input.is_file():
                raise RuntimeError(f"Input file not found: {resolved_input}")
            input_source = f"{resolved_input} (local)"
        else:
            resolved_input = workdir / "1ATP.cif.gz"
            fetch_1atp_cif(resolved_input)
            input_source = f"{RCSB_1ATP_URL} -> {resolved_input.name}"

        if not quiet:
            print_protocol_banner("STRESSTEST", leading_blank=True)
            print_kv_block(
                [
                    ("Input", input_source),
                    ("Directory", str(workdir)),
                    ("Platform", platform),
                    ("Keep files", "on" if keep_files else None),
                    (
                        "Parameters",
                        [
                            f"group_a = {DEFAULT_GROUP_A}",
                            f"group_b = {DEFAULT_GROUP_B}",
                            f"mutations = {DEFAULT_MUTATIONS}",
                            f"scale = {DEFAULT_RELAX_SCALE}",
                            f"clones = {DEFAULT_CLONES}",
                            f"distances = {' '.join(DEFAULT_DISTANCES)}",
                            f"seed = {DEFAULT_SEED}",
                        ],
                    ),
                ]
            )

        processed_cif = workdir / "1ATP_processed.cif"
        relaxed_cif = workdir / "1ATP_processed_relaxed.cif"
        mutants_dir = workdir / "1ATP_processed_relaxed_mutants"
        docked_cif = workdir / "1ATP_processed_relaxed_docked.cif"

        def _skip(index: int, name: str, reason: str) -> None:
            results.append(
                StepResult(index=index, name=name, status="SKIP", elapsed_s=0.0, detail=reason)
            )

        # Step 1: cyzpatch --check (fast environment preflight, always runs first)
        log1 = logs_dir / "01_cyz_check.log"
        t0 = time.perf_counter()
        rc1, text1 = _run_streaming_step(
            _module_cmd("cyzpatch", "--check"),
            log1,
            quiet=quiet,
            step_index=1,
            banner_name="CYZ-CORRECTION",
        )
        errs1: list[str] = []
        if rc1 != 0:
            errs1.append(f"exit code {rc1}")
        for marker in _FORBIDDEN_LOG_MARKERS:
            if marker in text1:
                errs1.append(f"Forbidden banner/init tracer found in log: {marker!r}")
        results.append(
            StepResult(
                index=1,
                name="cyz_check",
                status="PASS" if not errs1 else "FAIL",
                elapsed_s=time.perf_counter() - t0,
                detail=errs1[0] if errs1 else "patched",
                log_path=str(log1),
                errors=errs1,
            )
        )

        # Step 2: process
        log2 = logs_dir / "02_process.log"
        t0 = time.perf_counter()
        rc2, text2 = _run_streaming_step(
            _module_cmd(
                "process",
                str(resolved_input),
                "--output",
                str(processed_cif),
                "--platform",
                platform,
            ),
            log2,
            quiet=quiet,
            step_index=2,
            banner_name="PROCESS",
        )
        errs2: list[str] = []
        if rc2 != 0:
            errs2.append(f"exit code {rc2}")
        errs2.extend(validate_log_contracts("process", text2))
        if not processed_cif.is_file():
            errs2.append(f"Missing processed structure: {processed_cif.name}")
        atp_params = sorted(workdir.glob("*_ATP.params"))
        if not atp_params:
            errs2.append("Missing generated *_ATP.params file")
        results.append(
            StepResult(
                index=2,
                name="process",
                status="PASS" if not errs2 else "FAIL",
                elapsed_s=time.perf_counter() - t0,
                detail=errs2[0] if errs2 else f"{processed_cif.name} ··· {atp_params[0].name}",
                log_path=str(log2),
                errors=errs2,
            )
        )
        process_ok = not errs2

        # Step 3: relax
        relax_ok = False
        if not process_ok:
            for idx, nm in (
                (3, "relax"),
                (4, "score"),
                (5, "mutate"),
                (6, "sample"),
                (7, "dock"),
                (8, "dissociate"),
                (9, "score_quiet"),
            ):
                _skip(idx, nm, "skipped (process failed)")
        else:
            log3 = logs_dir / "03_relax.log"
            csv3 = workdir / "03_relax.csv"
            json3 = workdir / "03_relax.json"
            t0 = time.perf_counter()
            rc3, text3 = _run_streaming_step(
                _module_cmd(
                    "relax",
                    str(processed_cif),
                    "--output-directory",
                    str(workdir),
                    "--relax-scale",
                    str(DEFAULT_RELAX_SCALE),
                    "--seed",
                    str(DEFAULT_SEED),
                    "--output-csv",
                    str(csv3),
                    "--output-json",
                    str(json3),
                ),
                log3,
                quiet=quiet,
                step_index=3,
                banner_name="RELAX",
            )
            errs3: list[str] = []
            if rc3 != 0:
                errs3.append(f"exit code {rc3}")
            errs3.extend(validate_log_contracts("relax", text3))
            if not relaxed_cif.is_file():
                errs3.append(f"Missing relaxed structure: {relaxed_cif.name}")
            payload3, ej3 = validate_csv_and_json(csv3, json3)
            errs3.extend(ej3)
            if payload3 is not None:
                errs3.extend(validate_physics_bounds("relax", payload3))
            results.append(
                StepResult(
                    index=3,
                    name="relax",
                    status="PASS" if not errs3 else "FAIL",
                    elapsed_s=time.perf_counter() - t0,
                    detail=_step_summary_detail("relax", payload3, errs3),
                    log_path=str(log3),
                    errors=errs3,
                )
            )
            relax_ok = not errs3

            if not relax_ok:
                for idx, nm in (
                    (4, "score"),
                    (5, "mutate"),
                    (6, "sample"),
                    (7, "dock"),
                    (8, "dissociate"),
                    (9, "score_quiet"),
                ):
                    _skip(idx, nm, "skipped (relax failed)")
            else:
                downstream_specs: list[tuple[int, str, str, list[str], Path | None, str | None]] = [
                    (
                        4,
                        "score",
                        "04_score",
                        _module_cmd(
                            "score",
                            str(relaxed_cif),
                            "--interface",
                            "--group-a",
                            DEFAULT_GROUP_A,
                            "--group-b",
                            DEFAULT_GROUP_B,
                            "--output-csv",
                            str(workdir / "04_score.csv"),
                            "--output-json",
                            str(workdir / "04_score.json"),
                        ),
                        None,
                        None,
                    ),
                    (
                        5,
                        "mutate",
                        "05_mutate",
                        _module_cmd(
                            "mutate",
                            str(relaxed_cif),
                            "--mutate",
                            DEFAULT_MUTATIONS,
                            "--relax",
                            "local",
                            "--relax-scale",
                            str(DEFAULT_RELAX_SCALE),
                            "--interface",
                            "--group-a",
                            DEFAULT_GROUP_A,
                            "--group-b",
                            DEFAULT_GROUP_B,
                            "--seed",
                            str(DEFAULT_SEED),
                            "--output-directory",
                            str(workdir),
                            "--output-csv",
                            str(workdir / "05_mutate.csv"),
                            "--output-json",
                            str(workdir / "05_mutate.json"),
                        ),
                        mutants_dir,
                        "dir",
                    ),
                    (
                        6,
                        "sample",
                        "06_sample",
                        _module_cmd(
                            "sample",
                            str(relaxed_cif),
                            "--group-a",
                            DEFAULT_GROUP_A,
                            "--group-b",
                            DEFAULT_GROUP_B,
                            "--clones",
                            str(DEFAULT_CLONES),
                            "--relax",
                            "local",
                            "--relax-scale",
                            str(DEFAULT_RELAX_SCALE),
                            "--seed",
                            str(DEFAULT_SEED),
                            "--output-directory",
                            str(workdir),
                            "--output-csv",
                            str(workdir / "06_sample.csv"),
                            "--output-json",
                            str(workdir / "06_sample.json"),
                        ),
                        None,
                        None,
                    ),
                    (
                        7,
                        "dock",
                        "07_dock",
                        _module_cmd(
                            "dock",
                            str(relaxed_cif),
                            "--group-a",
                            DEFAULT_GROUP_A,
                            "--group-b",
                            DEFAULT_GROUP_B,
                            "--clones",
                            str(DEFAULT_CLONES),
                            "--relax",
                            "local",
                            "--relax-scale",
                            str(DEFAULT_RELAX_SCALE),
                            "--seed",
                            str(DEFAULT_SEED),
                            "--output-directory",
                            str(workdir),
                            "--output-csv",
                            str(workdir / "07_dock.csv"),
                            "--output-json",
                            str(workdir / "07_dock.json"),
                        ),
                        docked_cif,
                        "file",
                    ),
                    (
                        8,
                        "dissociate",
                        "08_dissociate",
                        _module_cmd(
                            "dissociate",
                            str(relaxed_cif),
                            "--group-a",
                            DEFAULT_GROUP_A,
                            "--group-b",
                            DEFAULT_GROUP_B,
                            "--clones",
                            str(DEFAULT_CLONES),
                            "--distances",
                            *DEFAULT_DISTANCES,
                            "--relax",
                            "local",
                            "--relax-scale",
                            str(DEFAULT_RELAX_SCALE),
                            "--seed",
                            str(DEFAULT_SEED),
                            "--output-directory",
                            str(workdir),
                            "--output-csv",
                            str(workdir / "08_dissociate.csv"),
                            "--output-json",
                            str(workdir / "08_dissociate.json"),
                        ),
                        None,
                        None,
                    ),
                ]

                for idx, step_name, stem, cmd, artifact_path, artifact_kind in downstream_specs:
                    log_p = logs_dir / f"{stem}.log"
                    csv_p = workdir / f"{stem}.csv"
                    json_p = workdir / f"{stem}.json"
                    t0 = time.perf_counter()
                    rc, text = _run_streaming_step(
                        cmd,
                        log_p,
                        quiet=quiet,
                        step_index=idx,
                        banner_name=step_name.upper(),
                    )
                    errs: list[str] = []
                    if rc != 0:
                        errs.append(f"exit code {rc}")
                    errs.extend(validate_log_contracts(step_name, text))
                    if artifact_path is not None:
                        if artifact_kind == "file" and not artifact_path.is_file():
                            errs.append(f"Missing output file: {artifact_path.name}")
                        elif artifact_kind == "dir" and (
                            not artifact_path.is_dir() or not any(artifact_path.iterdir())
                        ):
                            errs.append(f"Missing or empty output directory: {artifact_path.name}")
                    payload, ej = validate_csv_and_json(csv_p, json_p)
                    errs.extend(ej)
                    if payload is not None:
                        errs.extend(validate_physics_bounds(step_name, payload))
                    results.append(
                        StepResult(
                            index=idx,
                            name=step_name,
                            status="PASS" if not errs else "FAIL",
                            elapsed_s=time.perf_counter() - t0,
                            detail=_step_summary_detail(step_name, payload, errs),
                            log_path=str(log_p),
                            errors=errs,
                        )
                    )

                # Step 9: score --quiet (runs last)
                log9 = logs_dir / "09_score_quiet.log"
                if not quiet:
                    print_section("[9/9] SCORE (QUIET)")
                t0 = time.perf_counter()
                rc9, stdout9, stderr9 = _run_quiet_capture_step(
                    _module_cmd("score", str(relaxed_cif), "--quiet"),
                    log9,
                )
                errs9: list[str] = []
                if rc9 != 0:
                    errs9.append(f"exit code {rc9}")
                if len(stdout9) != 0:
                    errs9.append(f"expected empty stdout, got {len(stdout9)} bytes")
                if not quiet:
                    print_kv_block([("Stdout", f"{len(stdout9)} bytes")])
                    if errs9 and stderr9:
                        print_warn(stderr9.strip())
                results.append(
                    StepResult(
                        index=9,
                        name="score_quiet",
                        status="PASS" if not errs9 else "FAIL",
                        elapsed_s=time.perf_counter() - t0,
                        detail=errs9[0] if errs9 else "0 stdout bytes",
                        log_path=str(log9),
                        errors=errs9,
                    )
                )

        passed_count = sum(1 for r in results if r.status == "PASS")
        all_passed = passed_count == len(results) and len(results) == 9
        total_elapsed = format_elapsed(time.perf_counter() - t_all)

        if not cleanup_dir:
            kept_dir = str(workdir)

        if not quiet:
            print_section("STRESS TEST SUMMARY")
            table_rows = [
                (str(r.index), r.name, r.status, format_elapsed(r.elapsed_s), r.detail)
                for r in results
            ]
            print(
                format_table(
                    ("Step", "Check", "Status", "Elapsed", "Detail"),
                    table_rows,
                    sep="  ",
                    alignments=(">", "<", "<", ">", "<"),
                ),
                flush=True,
            )
            print_kv_block(
                [("Passed", f"{passed_count}/{len(results)} steps")],
                leading_blank=True,
            )
            print_section("OUTPUT")
            print_kv_block(
                [
                    ("Directory", kept_dir),
                    ("Logs", str(logs_dir) if kept_dir is not None else None),
                    ("Elapsed", total_elapsed),
                ]
            )
            print(flush=True)
        elif not all_passed:
            failed = [r for r in results if r.status != "PASS"]
            sys.stderr.write(
                f"2fast2relax-stresstest FAILED ({passed_count}/{len(results)} passed)\n"
            )
            for r in failed:
                sys.stderr.write(f"  [{r.index}] {r.name}: {r.status} - {r.detail}\n")
            sys.stderr.flush()

        return all_passed, results, kept_dir
    finally:
        if cleanup_dir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the live-RCSB 1ATP 9-step end-to-end stress test for 2Fast2Relax."
    )
    parser.add_argument(
        "--output-directory",
        default=None,
        help="Directory to store 1ATP.cif.gz, logs, structures, and CSV/JSON exports (default: temp dir)",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional local 1ATP.cif or 1ATP.cif.gz path to skip the RCSB download (offline fallback)",
    )
    parser.add_argument(
        "--platform",
        choices=("auto", "CUDA", "OpenCL", "CPU", "Reference"),
        default="auto",
        help="OpenMM platform passed to protocols.process (default: auto)",
    )
    parser.add_argument(
        "--keep-files",
        action="store_true",
        help="Keep the temporary working directory on exit and print its path under OUTPUT",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output on pass (writes failure summary to stderr on failure)",
    )
    args = parser.parse_args()

    try:
        passed, _results, _kept = run_stresstest(
            output_dir=args.output_directory,
            input_path=args.input,
            platform=args.platform,
            keep_files=args.keep_files,
            quiet=args.quiet,
        )
    except RuntimeError as exc:
        print_warn(str(exc), stream=sys.stderr)
        sys.exit(1)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
