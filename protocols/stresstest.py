"""Built-in end-to-end stress test runner for 2Fast2Relax."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from core.cli import format_elapsed, windows_to_wsl_path
from core.console import (
    format_table,
    join_parts,
    print_kv_block,
    print_protocol_banner,
    print_section,
    print_warn,
)
from core.constants import CANONICAL_AA_1TO3, CANONICAL_AA_ORDER, WATER_RESIDUES
from core.grid_nodes import MOCK_STRESSTEST_NODES, build_mock_pdb

RCSB_1ATP_URL = "https://files.rcsb.org/download/1ATP.cif.gz"
DEFAULT_GROUP_A = "A,C,D"
DEFAULT_GROUP_B = "B"
DEFAULT_MUTATIONS = "A:100A,A:120G"
DEFAULT_RELAX_SCALE = 1
DEFAULT_CLONES = 2
DEFAULT_DISTANCES = ("1", "2", "4")
DEFAULT_SEED = 42

MOCK_MIN_ITERS = 10
MOCK_PROCESS_STEPS = 500
_MOCK_DISTANCE_POOL = ("0.5", "1", "1.5", "2", "3", "4", "5")
_METAL_RESNAMES = frozenset({"ZN", "MG", "CA", "FE", "MN", "CO", "NI", "CU"})
_CANONICAL_AA_3TO1 = {v: k for k, v in CANONICAL_AA_1TO3.items()}

_SECTION_HEADER_RE = re.compile(r"^=== .+ ===$")
_PROTOCOL_BANNER_RE = re.compile(r"^=== 2FAST2RELAX : (.+) ===$")
_WATERS_KEPT_RE = re.compile(r"\bkept \d+ waters? \(")
_CLONE_HASH_RE = re.compile(r"Clone #\d+")
_BAD_SINGULAR_RE = re.compile(
    r"(?<![\d.])1 (?:residues|clones|variants|rows|contacts|waters|cycles|points)\b"
)
_REMARK3_CHROMOPHORE_RE = re.compile(r"REMARK\s+3\s+FIXED_CHROMOPHORE\b")
_REMARK3_PARAMS_RE = re.compile(r"REMARK\s+3\s+ROSETTA_PARAMS\b")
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


@dataclass(frozen=True)
class MockScenario:
    """Randomized, physically valid single-pass scenario for --offline stress tests."""

    seed: int
    out_ext: str
    group_a: str
    group_b: str
    mutations: str
    expected_mutant_tags: tuple[str, ...]
    clones: int
    distances: tuple[str, ...]
    pull_mode: str
    scorefxn: str
    score_waters: bool
    jitter_scale: float
    smallshear: float
    reference: str | None


def _tokenize_cif_line(line: str) -> list[str]:
    """Tokenize a single mmCIF data row, preserving unquoted apostrophes (e.g. O5')."""
    tokens: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        ch = line[i]
        if ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n:
                if line[i] == quote and (i + 1 == n or line[i + 1].isspace()):
                    break
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _parse_processed_atoms(
    path: Path,
) -> list[tuple[str, int, str, str, tuple[float, float, float]]]:
    """Parse (chain_id, resnum, resname, element, (x, y, z)) from a .cif or .pdb file."""
    text = path.read_text(encoding="utf-8", errors="replace")
    atoms: list[tuple[str, int, str, str, tuple[float, float, float]]] = []

    if path.suffix.lower() in {".cif", ".mmcif"}:
        lines = text.splitlines()
        in_loop = False
        cols: list[str] = []
        reading_atom_site = False
        for raw in lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                if reading_atom_site:
                    in_loop = False
                    reading_atom_site = False
                    cols = []
                continue
            if stripped == "loop_":
                in_loop = True
                reading_atom_site = False
                cols = []
                continue
            if in_loop and stripped.startswith("_"):
                if reading_atom_site:
                    in_loop = False
                    reading_atom_site = False
                    cols = []
                else:
                    cols.append(stripped.split()[0])
                    continue
            if in_loop and cols:
                if not reading_atom_site:
                    if any(c.startswith("_atom_site.") for c in cols):
                        reading_atom_site = True
                    else:
                        in_loop = False
                        cols = []
                        continue
                if stripped.startswith(("data_", "save_", "stop_", "global_", "_")):
                    in_loop = False
                    reading_atom_site = False
                    cols = []
                    continue
                toks = _tokenize_cif_line(stripped)
                if len(toks) < len(cols):
                    continue
                col_idx = {c: idx for idx, c in enumerate(cols)}
                group_idx = col_idx.get("_atom_site.group_PDB")
                if group_idx is not None and toks[group_idx] not in ("ATOM", "HETATM"):
                    continue

                def _pick(
                    primary: str,
                    fallback: str,
                    _toks: list[str] = toks,
                    _col_idx: dict[str, int] = col_idx,
                ) -> str:
                    for key in (primary, fallback):
                        idx = _col_idx.get(key)
                        if idx is not None and _toks[idx] not in (".", "?"):
                            return _toks[idx]
                    return ""

                chain = _pick("_atom_site.auth_asym_id", "_atom_site.label_asym_id").strip()
                resnum_s = _pick("_atom_site.auth_seq_id", "_atom_site.label_seq_id").strip()
                resname = (
                    _pick("_atom_site.auth_comp_id", "_atom_site.label_comp_id").strip().upper()
                )
                elem_idx = col_idx.get("_atom_site.type_symbol")
                elem = toks[elem_idx].strip().upper() if elem_idx is not None else ""
                x_idx = col_idx.get("_atom_site.Cartn_x")
                y_idx = col_idx.get("_atom_site.Cartn_y")
                z_idx = col_idx.get("_atom_site.Cartn_z")
                if x_idx is None or y_idx is None or z_idx is None or not chain or not resnum_s:
                    continue
                try:
                    resnum = int(resnum_s)
                    x = float(toks[x_idx])
                    y = float(toks[y_idx])
                    z = float(toks[z_idx])
                except ValueError:
                    continue
                if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                    continue
                atoms.append((chain, resnum, resname, elem, (x, y, z)))
        return atoms

    for raw in text.splitlines():
        if not raw.startswith(("ATOM  ", "HETATM")) or len(raw) < 54:
            continue
        resname = raw[17:20].strip().upper()
        chain = raw[21].strip()
        try:
            resnum = int(raw[22:26].strip())
            x = float(raw[30:38])
            y = float(raw[38:46])
            z = float(raw[46:54])
        except ValueError:
            continue
        if not chain or not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        elem = raw[76:78].strip().upper() if len(raw) >= 78 else ""
        if not elem:
            atom_field = "".join(ch for ch in raw[12:16].strip() if ch.isalpha())
            elem = atom_field[:1].upper()
        atoms.append((chain, resnum, resname, elem, (x, y, z)))
    return atoms


def build_mock_scenario(processed_path: Path, seed: int) -> MockScenario:
    """Inspect a processed mock-grid structure and derive a seeded, physically valid scenario."""
    rng = random.Random(seed)
    out_ext = rng.choice((".cif", ".pdb"))

    atoms = _parse_processed_atoms(processed_path)
    heavy_atoms = [a for a in atoms if a[3].upper() != "H"]

    chain_resnames: dict[str, set[str]] = {}
    chain_heavy: dict[str, list[tuple[float, float, float]]] = {}
    metal_coords: list[tuple[float, float, float]] = []
    residue_heavy: dict[tuple[str, int, str], list[tuple[float, float, float]]] = {}

    for chain, resnum, resname, _elem, xyz in heavy_atoms:
        chain_resnames.setdefault(chain, set()).add(resname)
        chain_heavy.setdefault(chain, []).append(xyz)
        if resname in _METAL_RESNAMES:
            metal_coords.append(xyz)
        residue_heavy.setdefault((chain, resnum, resname), []).append(xyz)

    excluded_chains = {
        ch for ch, rns in chain_resnames.items() if rns <= WATER_RESIDUES or rns <= _METAL_RESNAMES
    }
    eligible_chains = sorted(ch for ch in chain_heavy if ch not in excluded_chains)

    # Identify chain pairs bridged by the same metal ion (<= 2.8 Å)
    metal_cutoff_sq = 2.8 * 2.8
    metal_bridged: set[tuple[str, str]] = set()
    for mx, my, mz in metal_coords:
        coord_chains: list[str] = []
        for ch in eligible_chains:
            for ax, ay, az in chain_heavy[ch]:
                dx, dy, dz = ax - mx, ay - my, az - mz
                if dx * dx + dy * dy + dz * dz <= metal_cutoff_sq:
                    coord_chains.append(ch)
                    break
        for i in range(len(coord_chains)):
            for j in range(i + 1, len(coord_chains)):
                metal_bridged.add((coord_chains[i], coord_chains[j]))

    # Find contacting non-metal-bridged chain pairs (<= 5.0 Å)
    contact_cutoff_sq = 5.0 * 5.0
    eligible_pairs: list[tuple[str, str]] = []
    for i in range(len(eligible_chains)):
        c1 = eligible_chains[i]
        coords1 = chain_heavy[c1]
        for j in range(i + 1, len(eligible_chains)):
            c2 = eligible_chains[j]
            if (c1, c2) in metal_bridged:
                continue
            coords2 = chain_heavy[c2]
            in_contact = False
            for x1, y1, z1 in coords1:
                for x2, y2, z2 in coords2:
                    dx, dy, dz = x1 - x2, y1 - y2, z1 - z2
                    if dx * dx + dy * dy + dz * dz <= contact_cutoff_sq:
                        in_contact = True
                        break
                if in_contact:
                    break
            if in_contact:
                eligible_pairs.append((c1, c2))

    if not eligible_pairs:
        raise RuntimeError(
            f"No eligible contacting non-metal-bridged interface pairs found in {processed_path}."
        )

    group_a, group_b = rng.choice(eligible_pairs)
    if rng.random() < 0.5:
        group_a, group_b = group_b, group_a

    # Collect canonical 20-AA protein residues not coordinating any metal (<= 2.8 Å)
    eligible_residues: list[tuple[str, int, str]] = []
    for (chain, resnum, resname), coords in sorted(residue_heavy.items()):
        if resname not in _CANONICAL_AA_3TO1:
            continue
        coords_metal = False
        for ax, ay, az in coords:
            for mx, my, mz in metal_coords:
                dx, dy, dz = ax - mx, ay - my, az - mz
                if dx * dx + dy * dy + dz * dz <= metal_cutoff_sq:
                    coords_metal = True
                    break
            if coords_metal:
                break
        if not coords_metal:
            eligible_residues.append((chain, resnum, resname))

    if len(eligible_residues) < 2:
        raise RuntimeError(
            f"Fewer than 2 eligible non-coordinating protein residues found in {processed_path}."
        )

    picked = rng.sample(eligible_residues, k=2)
    mut_tokens: list[str] = []
    mut_tags: list[str] = []
    for chain, resnum, wt_aa3 in picked:
        wt_aa1 = _CANONICAL_AA_3TO1[wt_aa3]
        target_pool = [aa for aa in CANONICAL_AA_ORDER if aa not in {wt_aa1, "C", "P"}]
        target_aa1 = rng.choice(target_pool)
        mut_tokens.append(f"{chain}:{resnum}{target_aa1}")
        mut_tags.append(f"{chain}_{wt_aa1}{resnum}{target_aa1}")

    clones = rng.choice((1, 2))
    distances = tuple(sorted(rng.sample(_MOCK_DISTANCE_POOL, k=rng.choice((2, 3))), key=float))
    pull_mode = rng.choice(("svd", "com"))
    scorefxn = rng.choice(("ref2015_cart", "ref2015"))
    score_waters = rng.choice((False, True))
    jitter_scale = rng.choice((0.5, 1.0, 1.5))
    smallshear = rng.choice((0.0, 0.5, 1.0))
    reference = rng.choice((None, "initial", "current"))

    return MockScenario(
        seed=seed,
        out_ext=out_ext,
        group_a=group_a,
        group_b=group_b,
        mutations=",".join(mut_tokens),
        expected_mutant_tags=tuple(mut_tags),
        clones=clones,
        distances=distances,
        pull_mode=pull_mode,
        scorefxn=scorefxn,
        score_waters=score_waters,
        jitter_scale=jitter_scale,
        smallshear=smallshear,
        reference=reference,
    )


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


def validate_log_contracts(
    step_name: str,
    log_text: str,
    *,
    verbose_mode: bool = False,
    quiet_mode: bool = False,
) -> list[str]:
    """Validate terminal logging contracts for a protocol step log."""
    if quiet_mode:
        if log_text:
            return [f"expected empty stdout in --quiet mode, got {len(log_text)} bytes"]
        return []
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
        if "Rank  Variant" not in log_text:
            errors.append("Expected 'Rank  Variant' header in mutate summary table")
        if verbose_mode:
            if "=== LOCAL RELAXATION :" not in log_text:
                errors.append("Expected '=== LOCAL RELAXATION :' section in verbose mutate log")
            if "=== WHOLE-POSE ΔΔG DECOMPOSITION ===" not in log_text:
                errors.append(
                    "Expected '=== WHOLE-POSE ΔΔG DECOMPOSITION ===' section in verbose mutate log"
                )
        elif not re.search(r"^Variant\s+Score \(REU\)", log_text, re.MULTILINE):
            errors.append("Expected streaming 'Variant  Score (REU)' header in mutate table")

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
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        errors.append(f"Missing or non-finite numeric field {label} ({key})")
        return None
    return float(val)


def validate_physics_bounds(
    step_name: str,
    payload: dict,
    *,
    scenario: MockScenario | None = None,
) -> list[str]:
    """Check scientific sanity bounds against a protocol's exported JSON payload."""
    errors: list[str] = []

    if scenario is not None:
        if step_name == "relax":
            summary = payload.get("summary")
            if not isinstance(summary, dict):
                return ["Missing 'summary' object in relax JSON"]
            _require_float(summary, "final_score", "summary.final_score", errors)
            ca_rmsd = _require_float(summary, "final_ca_rmsd", "summary.final_ca_rmsd", errors)
            lig_rmsd = _require_float(
                summary, "final_ligand_heavy_rmsd", "summary.final_ligand_heavy_rmsd", errors
            )
            met_dd = _require_float(
                summary, "final_metal_contact_max_dd", "summary.final_metal_contact_max_dd", errors
            )
            chrom_rmsd = _require_float(
                summary, "final_chromophore_rmsd", "summary.final_chromophore_rmsd", errors
            )
            nuc_rmsd = _require_float(
                summary, "final_nucleic_heavy_rmsd", "summary.final_nucleic_heavy_rmsd", errors
            )
            if ca_rmsd is not None and not (ca_rmsd < 1.5):
                errors.append(f"relax Cα RMSD = {ca_rmsd:.3f} Å (expected < 1.5)")
            if lig_rmsd is not None and not (lig_rmsd < 1.5):
                errors.append(f"relax ligand RMSD = {lig_rmsd:.3f} Å (expected < 1.5)")
            if met_dd is not None and not (met_dd < 0.50):
                errors.append(f"relax max metal Δd = {met_dd:.3f} Å (expected < 0.50)")
            if chrom_rmsd is not None and not (chrom_rmsd < 0.50):
                errors.append(f"relax chromophore RMSD = {chrom_rmsd:.3f} Å (expected < 0.50)")
            if nuc_rmsd is not None and not (nuc_rmsd < 1.5):
                errors.append(f"relax nucleic RMSD = {nuc_rmsd:.3f} Å (expected < 1.5)")

        elif step_name == "score":
            _require_float(payload, "total_score", "total_score", errors)
            iface = payload.get("interface_metrics")
            if not isinstance(iface, dict):
                errors.append("Missing 'interface_metrics' object in score JSON")
                return errors
            _require_float(iface, "interface_energy", "interface_metrics.interface_energy", errors)
            _require_float(iface, "sc", "interface_metrics.sc", errors)
            dsasa = _require_float(iface, "dSASA", "interface_metrics.dSASA", errors)
            if dsasa is not None and not (dsasa >= 0.0):
                errors.append(f"score dSASA = {dsasa:.1f} Å² (expected >= 0)")

        elif step_name == "mutate":
            rows = payload.get("global_summary")
            if not isinstance(rows, list):
                return ["Missing 'global_summary' list in mutate JSON"]
            by_var = {r.get("variant"): r for r in rows if isinstance(r, dict)}
            for tag in scenario.expected_mutant_tags:
                entry = by_var.get(tag)
                if not isinstance(entry, dict):
                    errors.append(f"Missing expected variant {tag!r} in mutate global_summary")
                    continue
                ddg = _require_float(entry, "ddg", f"{tag}.ddg", errors)
                shell_ddg = _require_float(entry, "shell_ddg", f"{tag}.shell_ddg", errors)
                if ddg is not None and shell_ddg is not None and not (abs(ddg - shell_ddg) < 0.5):
                    errors.append(
                        f"mutate {tag} |ΔΔG - ΔShell| = {abs(ddg - shell_ddg):.3f} REU "
                        "(expected < 0.5)"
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
            _require_float(dg_stats, "mean", "interfaces.*.summary.interface_dG.mean", errors)

        elif step_name == "dock":
            best = payload.get("best_metrics")
            if not isinstance(best, dict):
                return ["Missing 'best_metrics' object in dock JSON"]
            _require_float(best, "interface_energy", "best_metrics.interface_energy", errors)
            _require_float(best, "sc", "best_metrics.sc", errors)
            rmsd = _require_float(best, "rmsd", "best_metrics.rmsd", errors)
            if rmsd is not None and not (rmsd < 3.0):
                errors.append(f"dock best RMSD = {rmsd:.3f} Å (expected < 3.0)")

        elif step_name == "dissociate":
            summary = payload.get("summary")
            if not isinstance(summary, dict):
                errors.append("Missing 'summary' object in dissociate JSON")
            else:
                _require_float(summary, "mean_bound_dg_reu", "summary.mean_bound_dg_reu", errors)
                _require_float(summary, "mean_auc_reu_ang", "summary.mean_auc_reu_ang", errors)

            per_dist = payload.get("per_distance")
            if not isinstance(per_dist, list):
                errors.append("Missing 'per_distance' list in dissociate JSON")
            else:
                dg_by_dist: dict[float, float] = {}
                for row in per_dist:
                    if isinstance(row, dict) and isinstance(row.get("distance"), (int, float)):
                        val = row.get("mean_dg")
                        if (
                            isinstance(val, (int, float))
                            and not isinstance(val, bool)
                            and math.isfinite(float(val))
                        ):
                            dg_by_dist[round(float(row["distance"]), 4)] = float(val)
                expected_dists = [0.0, *(round(float(d), 4) for d in scenario.distances)]
                for dist_val in expected_dists:
                    if dist_val not in dg_by_dist:
                        errors.append(
                            f"Missing or non-finite {dist_val:g} Å entry in dissociate per_distance"
                        )

        return errors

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
                    if (
                        isinstance(val, (int, float))
                        and not isinstance(val, bool)
                        and math.isfinite(float(val))
                    ):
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
    if quiet:
        proc_res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        with open(log_path, "w", encoding="utf-8") as log_f:
            if proc_res.stdout:
                log_f.write(proc_res.stdout)
            if proc_res.stderr:
                if proc_res.stdout and not proc_res.stdout.endswith("\n"):
                    log_f.write("\n")
                log_f.write(proc_res.stderr)
        return proc_res.returncode, proc_res.stdout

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


def _step_summary_detail(
    step_name: str,
    payload: dict | None,
    errors: list[str],
    *,
    scenario: MockScenario | None = None,
) -> str:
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
        tags = scenario.expected_mutant_tags if scenario is not None else ("A_S100A", "A_R120G")
        parts = [f"{tag} = {by_var[tag]['ddg']:+.2f}" for tag in tags if tag in by_var]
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


def _is_cpu_platform(platform: str) -> bool:
    """Return True if the requested (or auto-resolved) OpenMM platform is CPU/Reference."""
    low = str(platform).strip().lower()
    if low in ("cpu", "reference"):
        return True
    if low in ("cuda", "opencl"):
        return False
    if low == "auto":
        try:
            import openmm as mm

            avail = {
                mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())
            }
            return not bool(avail & {"CUDA", "OpenCL"})
        except Exception:
            return False
    return False


def run_stresstest(
    *,
    mode: Literal["offline", "online"],
    verbosity: Literal["quiet", "default", "verbose", "all"],
    output_dir: str | None = None,
    input_path: str | None = None,
    platform: str = "auto",
    seed: int | None = None,
    keep_files: bool = False,
) -> tuple[bool, list[StepResult], str | None]:
    """Run the 9-step stress test in explicit 'offline' (grid_nodes) or 'online' (1ATP) mode."""
    if mode not in ("offline", "online"):
        raise ValueError(f"Invalid mode {mode!r}; expected 'offline' or 'online'.")
    if verbosity not in ("quiet", "default", "verbose", "all"):
        raise ValueError(
            f"Invalid verbosity {verbosity!r}; expected 'quiet', 'default', 'verbose', or 'all'."
        )
    is_offline = mode == "offline"
    if is_offline and input_path is not None:
        raise RuntimeError("Cannot combine --offline with --input.")

    validated_input: Path | None = None
    if input_path is not None:
        validated_input = Path(windows_to_wsl_path(input_path)).resolve()
        if not validated_input.is_file():
            raise RuntimeError(f"Input file not found: {validated_input}")

    eff_seed = (
        int(seed)
        if seed is not None
        else (random.SystemRandom().randrange(1, 2**31 - 1) if is_offline else DEFAULT_SEED)
    )

    if verbosity == "all":
        t_all_modes = time.perf_counter()
        explicit_dir = output_dir is not None
        if explicit_dir:
            root_dir = Path(windows_to_wsl_path(output_dir)).resolve()
            root_dir.mkdir(parents=True, exist_ok=True)
            cleanup_root = False
        else:
            root_dir = Path(tempfile.mkdtemp(prefix="2fast2relax_stresstest_all_"))
            cleanup_root = not keep_files

        combined_results: list[StepResult] = []
        pass_rows: list[tuple[str, str, str, str]] = []
        all_ok = True
        kept_root: str | None = None
        try:
            shared_input: str | None = str(validated_input) if validated_input is not None else None
            if not is_offline and shared_input is None:
                fetched = root_dir / "1ATP.cif.gz"
                fetch_1atp_cif(fetched)
                shared_input = str(fetched)

            sub_modes: tuple[Literal["quiet", "default", "verbose"], ...] = (
                "quiet",
                "default",
                "verbose",
            )
            for sub_v in sub_modes:
                t_sub = time.perf_counter()
                sub_ok, sub_res, _ = run_stresstest(
                    mode=mode,
                    verbosity=sub_v,
                    output_dir=str(root_dir / sub_v),
                    input_path=shared_input,
                    platform=platform,
                    seed=eff_seed,
                    keep_files=True,
                )
                all_ok = all_ok and sub_ok
                sub_passed = sum(1 for r in sub_res if r.status == "PASS")
                pass_rows.append(
                    (
                        sub_v,
                        "PASS" if sub_ok else "FAIL",
                        f"{sub_passed}/{len(sub_res)}",
                        format_elapsed(time.perf_counter() - t_sub),
                    )
                )
                for r in sub_res:
                    combined_results.append(
                        StepResult(
                            index=r.index,
                            name=f"{sub_v}:{r.name}",
                            status=r.status,
                            elapsed_s=r.elapsed_s,
                            detail=r.detail,
                            log_path=r.log_path,
                            errors=list(r.errors),
                        )
                    )

            if not cleanup_root:
                kept_root = str(root_dir)

            print_section("STRESS TEST ALL-MODES SUMMARY")
            print(
                format_table(
                    ("Verbosity", "Status", "Passed", "Elapsed"),
                    pass_rows,
                    sep="  ",
                    alignments=("<", "<", ">", ">"),
                ),
                flush=True,
            )
            print_section("OUTPUT")
            print_kv_block(
                [
                    ("Directory", kept_root),
                    ("Elapsed", format_elapsed(time.perf_counter() - t_all_modes)),
                ]
            )
            print(flush=True)
            return all_ok, combined_results, kept_root
        finally:
            if (cleanup_root or (not explicit_dir and len(combined_results) == 0)) and (
                root_dir.exists()
            ):
                shutil.rmtree(root_dir, ignore_errors=True)

    quiet = verbosity == "quiet"
    verbose_steps = verbosity == "verbose"
    step_verb_flags = ["--quiet"] if quiet else (["--verbose"] if verbose_steps else [])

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
        if is_offline:
            out_ext = random.Random(eff_seed).choice((".cif", ".pdb"))
            resolved_input = workdir / "mock_grid.pdb"
            resolved_input.write_text(build_mock_pdb(list(MOCK_STRESSTEST_NODES)), encoding="utf-8")
            input_source = f"{resolved_input.name} (offline grid)"
        elif validated_input is not None:
            out_ext = ".cif"
            resolved_input = validated_input
            input_source = f"{resolved_input} (local)"
        else:
            out_ext = ".cif"
            resolved_input = workdir / "1ATP.cif.gz"
            fetch_1atp_cif(resolved_input)
            input_source = f"{RCSB_1ATP_URL} -> {resolved_input.name}"

        if not quiet:
            print_protocol_banner("STRESSTEST", leading_blank=True)
            if is_offline:
                print_kv_block(
                    [
                        ("Mode", "offline (grid_nodes)"),
                        ("Verbosity", verbosity),
                        ("Input", input_source),
                        ("Directory", str(workdir)),
                        ("Platform", platform),
                        ("Seed", str(eff_seed)),
                        ("Keep files", "on" if keep_files else None),
                    ]
                )
            else:
                print_kv_block(
                    [
                        ("Verbosity", verbosity),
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
                                f"seed = {eff_seed}",
                            ],
                        ),
                    ]
                )

        if is_offline:
            processed_path = workdir / f"mock_grid_processed{out_ext}"
            relaxed_path = workdir / f"mock_grid_processed_relaxed{out_ext}"
            mutants_dir = workdir / "mock_grid_processed_relaxed_mutants"
            docked_path = workdir / f"mock_grid_processed_relaxed_docked{out_ext}"
        else:
            processed_path = workdir / "1ATP_processed.cif"
            relaxed_path = workdir / "1ATP_processed_relaxed.cif"
            mutants_dir = workdir / "1ATP_processed_relaxed_mutants"
            docked_path = workdir / "1ATP_processed_relaxed_docked.cif"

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
        skip_solvation = _is_cpu_platform(platform)
        solvation_flags = ["--solvation", "off"] if skip_solvation else []
        if is_offline:
            process_cmd = _module_cmd(
                "process",
                str(resolved_input),
                "--output",
                str(processed_path),
                "--ligand-smiles",
                "LIG=CCO",
                "--waters",
                "keep",
                "--hydration",
                "structural",
                "--glycans",
                "exclude",
                "--steps",
                str(MOCK_PROCESS_STEPS),
                "--seed",
                str(eff_seed),
                "--platform",
                platform,
                *solvation_flags,
                *step_verb_flags,
            )
        else:
            process_cmd = _module_cmd(
                "process",
                str(resolved_input),
                "--output",
                str(processed_path),
                "--platform",
                platform,
                *solvation_flags,
                *step_verb_flags,
            )
        rc2, text2 = _run_streaming_step(
            process_cmd,
            log2,
            quiet=quiet,
            step_index=2,
            banner_name="PROCESS",
        )
        errs2: list[str] = []
        if rc2 != 0:
            errs2.append(f"exit code {rc2}")
        errs2.extend(
            validate_log_contracts("process", text2, verbose_mode=verbose_steps, quiet_mode=quiet)
        )
        if not processed_path.is_file():
            errs2.append(f"Missing processed structure: {processed_path.name}")
        if is_offline:
            if processed_path.is_file():
                proc_text = processed_path.read_text(encoding="utf-8", errors="replace")
                if not _REMARK3_CHROMOPHORE_RE.search(proc_text):
                    errs2.append("Missing REMARK 3 FIXED_CHROMOPHORE in processed structure")
                if not _REMARK3_PARAMS_RE.search(proc_text):
                    errs2.append("Missing REMARK 3 ROSETTA_PARAMS in processed structure")
            lig_params = sorted(workdir.glob("*_LIG.params"))
            cro_params = sorted(workdir.glob("*_CRO.params"))
            if not lig_params:
                errs2.append("Missing generated *_LIG.params file")
            if not cro_params:
                errs2.append("Missing generated *_CRO.params file")
            detail2 = (
                errs2[0]
                if errs2
                else f"{processed_path.name} ··· {lig_params[0].name} ··· {cro_params[0].name}"
            )
        else:
            atp_params = sorted(workdir.glob("*_ATP.params"))
            if not atp_params:
                errs2.append("Missing generated *_ATP.params file")
            detail2 = errs2[0] if errs2 else f"{processed_path.name} ··· {atp_params[0].name}"
        results.append(
            StepResult(
                index=2,
                name="process",
                status="PASS" if not errs2 else "FAIL",
                elapsed_s=time.perf_counter() - t0,
                detail=detail2,
                log_path=str(log2),
                errors=errs2,
            )
        )
        process_ok = not errs2

        # Step 3: relax
        relax_ok = False
        scenario: MockScenario | None = None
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
            if is_offline:
                scenario = build_mock_scenario(processed_path, eff_seed)
                (workdir / "mock_scenario.json").write_text(
                    json.dumps(asdict(scenario), indent=2) + "\n", encoding="utf-8"
                )
                if not quiet:
                    print_section("MOCK SCENARIO")
                    print_kv_block(
                        [
                            ("Seed", str(scenario.seed)),
                            ("Format", scenario.out_ext),
                            ("Interface", f"{scenario.group_a} vs {scenario.group_b}"),
                            ("Mutations", scenario.mutations),
                            (
                                "Scorefunction",
                                f"{scenario.scorefxn}"
                                f"{' (with waters)' if scenario.score_waters else ''}",
                            ),
                            ("Clones", str(scenario.clones)),
                            ("Distances", " ".join(scenario.distances)),
                            ("Pull mode", scenario.pull_mode.upper()),
                            ("Jitter scale", f"{scenario.jitter_scale:g}"),
                            ("SmallShear", f"{scenario.smallshear:g}"),
                            ("Reference", scenario.reference or "ramp"),
                        ]
                    )

            log3 = logs_dir / "03_relax.log"
            csv3 = workdir / "03_relax.csv"
            json3 = workdir / "03_relax.json"
            t0 = time.perf_counter()
            relax_args: list[str] = [
                str(processed_path),
                "--output-directory",
                str(workdir),
                "--relax-scale",
                str(DEFAULT_RELAX_SCALE),
                "--seed",
                str(eff_seed),
                "--output-csv",
                str(csv3),
                "--output-json",
                str(json3),
                *step_verb_flags,
            ]
            if scenario is not None:
                relax_args.extend(
                    [
                        "--scorefunction",
                        scenario.scorefxn,
                        "--smallshear",
                        f"{scenario.smallshear:g}",
                        "--torsion-iterations",
                        str(MOCK_MIN_ITERS),
                        "--cartesian-iterations",
                        str(MOCK_MIN_ITERS),
                    ]
                )
                if scenario.score_waters:
                    relax_args.append("--score-waters")
                if scenario.reference is not None:
                    relax_args.extend(["--reference", scenario.reference])

            rc3, text3 = _run_streaming_step(
                _module_cmd("relax", *relax_args),
                log3,
                quiet=quiet,
                step_index=3,
                banner_name="RELAX",
            )
            errs3: list[str] = []
            if rc3 != 0:
                errs3.append(f"exit code {rc3}")
            errs3.extend(
                validate_log_contracts("relax", text3, verbose_mode=verbose_steps, quiet_mode=quiet)
            )
            if not relaxed_path.is_file():
                errs3.append(f"Missing relaxed structure: {relaxed_path.name}")
            elif scenario is not None:
                rel_text = relaxed_path.read_text(encoding="utf-8", errors="replace")
                if not _REMARK3_CHROMOPHORE_RE.search(rel_text):
                    errs3.append("Missing REMARK 3 FIXED_CHROMOPHORE in relaxed structure")
                if not _REMARK3_PARAMS_RE.search(rel_text):
                    errs3.append("Missing REMARK 3 ROSETTA_PARAMS in relaxed structure")
            if scenario is not None:
                relax_tokens = (
                    (
                        "metal swaps CYS 2 -> CYZ",
                        "chromophore CRO",
                        "=== SCORE DECOMPOSITION ===",
                        "Coordinates - ",
                        "Metal coordination - ",
                        "Base-pairing - ",
                        "Chromophore links - ",
                    )
                    if verbose_steps
                    else (
                        "metal swaps CYS 2 -> CYZ",
                        "chromophore CRO",
                        "Ligand (Å)",
                        "Metal Δd (Å)",
                    )
                )
                for token in relax_tokens:
                    if token not in text3:
                        errs3.append(f"Missing expected mock relax marker {token!r} in log")
            payload3, ej3 = validate_csv_and_json(csv3, json3)
            errs3.extend(ej3)
            if payload3 is not None:
                errs3.extend(validate_physics_bounds("relax", payload3, scenario=scenario))
            results.append(
                StepResult(
                    index=3,
                    name="relax",
                    status="PASS" if not errs3 else "FAIL",
                    elapsed_s=time.perf_counter() - t0,
                    detail=_step_summary_detail("relax", payload3, errs3, scenario=scenario),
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
                eff_group_a = scenario.group_a if scenario is not None else DEFAULT_GROUP_A
                eff_group_b = scenario.group_b if scenario is not None else DEFAULT_GROUP_B
                eff_mutations = scenario.mutations if scenario is not None else DEFAULT_MUTATIONS
                eff_clones = scenario.clones if scenario is not None else DEFAULT_CLONES
                eff_distances = scenario.distances if scenario is not None else DEFAULT_DISTANCES

                score_args = [
                    str(relaxed_path),
                    "--interface",
                    "--group-a",
                    eff_group_a,
                    "--group-b",
                    eff_group_b,
                    "--output-csv",
                    str(workdir / "04_score.csv"),
                    "--output-json",
                    str(workdir / "04_score.json"),
                ]
                mutate_args = [
                    str(relaxed_path),
                    "--mutate",
                    eff_mutations,
                    "--relax",
                    "local",
                    "--relax-scale",
                    str(DEFAULT_RELAX_SCALE),
                    "--interface",
                    "--group-a",
                    eff_group_a,
                    "--group-b",
                    eff_group_b,
                    "--seed",
                    str(eff_seed),
                    "--output-directory",
                    str(workdir),
                    "--output-csv",
                    str(workdir / "05_mutate.csv"),
                    "--output-json",
                    str(workdir / "05_mutate.json"),
                ]
                sample_args = [
                    str(relaxed_path),
                    "--group-a",
                    eff_group_a,
                    "--group-b",
                    eff_group_b,
                    "--clones",
                    str(eff_clones),
                    "--relax",
                    "local",
                    "--relax-scale",
                    str(DEFAULT_RELAX_SCALE),
                    "--seed",
                    str(eff_seed),
                    "--output-directory",
                    str(workdir),
                    "--output-csv",
                    str(workdir / "06_sample.csv"),
                    "--output-json",
                    str(workdir / "06_sample.json"),
                ]
                dock_args = [
                    str(relaxed_path),
                    "--group-a",
                    eff_group_a,
                    "--group-b",
                    eff_group_b,
                    "--clones",
                    str(eff_clones),
                    "--relax",
                    "local",
                    "--relax-scale",
                    str(DEFAULT_RELAX_SCALE),
                    "--seed",
                    str(eff_seed),
                    "--output-directory",
                    str(workdir),
                    "--output-csv",
                    str(workdir / "07_dock.csv"),
                    "--output-json",
                    str(workdir / "07_dock.json"),
                ]
                dissociate_args = [
                    str(relaxed_path),
                    "--group-a",
                    eff_group_a,
                    "--group-b",
                    eff_group_b,
                    "--clones",
                    str(eff_clones),
                    "--distances",
                    *eff_distances,
                    "--relax",
                    "local",
                    "--relax-scale",
                    str(DEFAULT_RELAX_SCALE),
                    "--seed",
                    str(eff_seed),
                    "--output-directory",
                    str(workdir),
                    "--output-csv",
                    str(workdir / "08_dissociate.csv"),
                    "--output-json",
                    str(workdir / "08_dissociate.json"),
                ]

                if scenario is not None:
                    common_score = ["--scorefunction", scenario.scorefxn]
                    if scenario.score_waters:
                        common_score.append("--score-waters")
                    ref_flags = (
                        ["--reference", scenario.reference]
                        if scenario.reference is not None
                        else []
                    )
                    iter_flags = [
                        "--torsion-iterations",
                        str(MOCK_MIN_ITERS),
                        "--cartesian-iterations",
                        str(MOCK_MIN_ITERS),
                    ]
                    iface_sample_flags = [
                        "--smallshear",
                        f"{scenario.smallshear:g}",
                        "--jitter-scale",
                        f"{scenario.jitter_scale:g}",
                    ]

                    score_args.extend(common_score)
                    mutate_args.extend([*common_score, *ref_flags, *iter_flags])
                    sample_args.extend(
                        [
                            *common_score,
                            *ref_flags,
                            *iface_sample_flags,
                            "--pull-mode",
                            scenario.pull_mode,
                            *iter_flags,
                        ]
                    )
                    dock_args.extend([*common_score, *ref_flags, *iface_sample_flags, *iter_flags])
                    dissociate_args.extend(
                        [
                            *common_score,
                            *ref_flags,
                            *iface_sample_flags,
                            "--pull-mode",
                            scenario.pull_mode,
                            *iter_flags,
                        ]
                    )

                downstream_specs: list[tuple[int, str, str, list[str], Path | None, str | None]] = [
                    (
                        4,
                        "score",
                        "04_score",
                        _module_cmd("score", *score_args, *step_verb_flags),
                        None,
                        None,
                    ),
                    (
                        5,
                        "mutate",
                        "05_mutate",
                        _module_cmd("mutate", *mutate_args, *step_verb_flags),
                        mutants_dir,
                        "dir",
                    ),
                    (
                        6,
                        "sample",
                        "06_sample",
                        _module_cmd("sample", *sample_args, *step_verb_flags),
                        None,
                        None,
                    ),
                    (
                        7,
                        "dock",
                        "07_dock",
                        _module_cmd("dock", *dock_args, *step_verb_flags),
                        docked_path,
                        "file",
                    ),
                    (
                        8,
                        "dissociate",
                        "08_dissociate",
                        _module_cmd("dissociate", *dissociate_args, *step_verb_flags),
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
                    errs.extend(
                        validate_log_contracts(
                            step_name, text, verbose_mode=verbose_steps, quiet_mode=quiet
                        )
                    )
                    if artifact_path is not None:
                        if artifact_kind == "file" and not artifact_path.is_file():
                            errs.append(f"Missing output file: {artifact_path.name}")
                        elif artifact_kind == "dir" and (
                            not artifact_path.is_dir() or not any(artifact_path.iterdir())
                        ):
                            errs.append(f"Missing or empty output directory: {artifact_path.name}")
                    if (
                        scenario is not None
                        and step_name == "dock"
                        and docked_path.is_file()
                        and not _REMARK3_CHROMOPHORE_RE.search(
                            docked_path.read_text(encoding="utf-8", errors="replace")
                        )
                    ):
                        errs.append("Missing REMARK 3 FIXED_CHROMOPHORE in docked structure")
                    payload, ej = validate_csv_and_json(csv_p, json_p)
                    errs.extend(ej)
                    if payload is not None:
                        errs.extend(validate_physics_bounds(step_name, payload, scenario=scenario))
                    results.append(
                        StepResult(
                            index=idx,
                            name=step_name,
                            status="PASS" if not errs else "FAIL",
                            elapsed_s=time.perf_counter() - t0,
                            detail=_step_summary_detail(
                                step_name, payload, errs, scenario=scenario
                            ),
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
                    _module_cmd("score", str(relaxed_path), "--quiet"),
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
        if (cleanup_dir or (not explicit_dir and len(results) == 0)) and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 9-step end-to-end stress test in required --offline or --online mode."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="Run offline randomized single-pass plumbing check using core.grid_nodes",
    )
    mode_group.add_argument(
        "--online",
        action="store_true",
        help=(
            "Run live-RCSB 1ATP 9-step physics & contract stress test "
            "(or pass --input for local 1ATP)"
        ),
    )
    verb_group = parser.add_mutually_exclusive_group(required=True)
    verb_group.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Forward --quiet to protocol steps (verifying 0 stdout bytes) and suppress "
            "terminal output on pass (writes failure summary to stderr on failure)"
        ),
    )
    verb_group.add_argument(
        "--default",
        action="store_true",
        help="Stream standard concise protocol output and final stress-test summary",
    )
    verb_group.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Forward --verbose to protocol steps and stream detailed decompositions, "
            "fold trees, and restraint logs"
        ),
    )
    verb_group.add_argument(
        "--all",
        action="store_true",
        help="Run all three verbosity modes (--quiet, --default, and --verbose) sequentially",
    )
    parser.add_argument(
        "--output-directory",
        default=None,
        help="Directory to store inputs, logs, structures, and CSV/JSON exports (default: temp dir)",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional local 1ATP.cif or 1ATP.cif.gz path for --online mode (offline replay)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed for stress test steps "
            f"(default: random for --offline, {DEFAULT_SEED} for --online)"
        ),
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
    args = parser.parse_args()
    verbosity: Literal["quiet", "default", "verbose", "all"] = (
        "all"
        if args.all
        else ("quiet" if args.quiet else ("verbose" if args.verbose else "default"))
    )

    try:
        passed, _results, _kept = run_stresstest(
            mode="offline" if args.offline else "online",
            verbosity=verbosity,
            output_dir=args.output_directory,
            input_path=args.input,
            platform=args.platform,
            seed=args.seed,
            keep_files=args.keep_files,
        )
    except RuntimeError as exc:
        print_warn(str(exc), stream=sys.stderr)
        sys.exit(1)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
