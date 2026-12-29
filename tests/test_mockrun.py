"""Fast, offline, deterministic end-to-end mock-grid test suite."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

from protocols.stresstest import validate_csv_and_json, validate_log_contracts
from tests.fixtures.grid_nodes import NODES, AtomTuple, build_mock_pdb

OPENMM_STEP_NODES = [
    "protein_iface",
    "bridge_water",
    "metal_cys_his",
    "metal_water",
    "bulk_water",
    "buffer",
    "ligand_ethanol",
]

_WATERS_KEPT_RE = re.compile(r"\bkept \d+ waters? \(")
_SECTION_HEADER_RE = re.compile(r"^=== .+ ===$")
_FORBIDDEN_TRACERS = (
    "PyRosetta-4",
    "core.init:",
    "basic.random.init_random_generator:",
)


def _run_protocol(module: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", f"protocols.{module}", *args],
        capture_output=True,
        text=True,
    )


def _mode_flags(mode: str) -> list[str]:
    if mode == "quiet":
        return ["--quiet"]
    if mode == "verbose":
        return ["--verbose"]
    return []


def _assert_banner_and_padding(protocol: str, stdout: str) -> None:
    expected_banner = f"\n=== 2FAST2RELAX : {protocol.upper()} ===\n\n"
    assert stdout.startswith(expected_banner), (
        f"Expected banner {expected_banner!r}, got {stdout[:80]!r}"
    )
    assert stdout.endswith("\n\n"), "Expected single trailing blank line"
    assert not stdout.endswith("\n\n\n"), "Unexpected double trailing blank line"
    assert "\n\n\n" not in stdout, "Unexpected consecutive blank lines in stdout"

    headers = [
        line.strip() for line in stdout.splitlines() if _SECTION_HEADER_RE.match(line.strip())
    ]
    assert headers and headers[-1] == "=== OUTPUT ===", (
        f"Expected last section header '=== OUTPUT ===', got {headers[-1] if headers else None!r}"
    )

    for marker in _FORBIDDEN_TRACERS:
        assert marker not in stdout, f"Forbidden tracer found in stdout: {marker!r}"


_BAD_SINGULAR_RE = re.compile(
    r"(?<![\d.])1 (?:residues|clones|variants|rows|contacts|waters|cycles|points)\b"
)
_EXPECTED_JSON_KEYS: dict[str, set[str]] = {
    "relax": {"input_pdb", "output_pdb", "scorefxn", "num_cycles", "summary", "cycles"},
    "score": {"input_pdb", "mode", "scorefxn_name", "total_score", "interface_metrics"},
    "mutate": {"input_pdb", "best_variant", "sites", "global_summary", "dumped_paths"},
    "sample": {"input_pdb", "interfaces"},
    "dock": {"input_pdb", "output_pdb", "best_clone", "best_metrics", "ranked_poses"},
    "dissociate": {
        "input_pdb",
        "group_a",
        "group_b",
        "ref_distance",
        "num_clones",
        "per_distance",
        "clone_curves",
        "summary",
    },
}


def _extract_opening_kv_block(protocol: str, stdout: str) -> str:
    """Return text immediately between the protocol banner and the first section header."""
    banner = f"=== 2FAST2RELAX : {protocol.upper()} ===\n\n"
    after_banner = stdout.split(banner, 1)[1]
    return after_banner.split("\n\n=== ", 1)[0]


def _assert_output_section_symmetry(
    protocol: str,
    stdout: str,
    csv_path: Path,
    json_path: Path,
) -> None:
    """Assert identical OUTPUT section structure & flush Export continuation across protocols."""
    assert "=== OUTPUT ===\n\n" in stdout
    output_lines = stdout.rsplit("=== OUTPUT ===\n\n", 1)[1].rstrip("\n").splitlines()
    assert output_lines, f"Empty OUTPUT section for {protocol}"

    has_output_row = any(re.match(r"^> Output\s+:\s+", ln) for ln in output_lines)
    if protocol in {"relax", "mutate", "dock"}:
        assert has_output_row, f"{protocol} missing '> Output :' row"
    else:
        assert not has_output_row, f"{protocol} unexpectedly emitted '> Output :' row"

    export_idx = next(
        (i for i, ln in enumerate(output_lines) if re.match(r"^> Export\s+:\s+", ln)),
        None,
    )
    assert export_idx is not None, f"{protocol} missing '> Export :' row"
    export_line = output_lines[export_idx]
    assert re.search(rf"{re.escape(str(csv_path))} \(\d+ rows?\)$", export_line), (
        f"{protocol} Export CSV line mismatch: {export_line!r}"
    )
    col = export_line.index(str(csv_path))
    assert export_idx + 1 < len(output_lines), f"{protocol} missing JSON continuation line"
    assert output_lines[export_idx + 1] == f"{' ' * col}{json_path}", (
        f"{protocol} JSON line not flush-aligned under CSV path: {output_lines[export_idx + 1]!r}"
    )

    assert re.match(r"^> Elapsed\s+:\s+\d", output_lines[-1]), (
        f"{protocol} OUTPUT must end with '> Elapsed :', got {output_lines[-1]!r}"
    )


def _assert_pyrosetta_protocol_symmetry(
    protocol: str,
    mode: str,
    stdout: str,
    processed_cif: Path,
    csv_path: Path,
    json_path: Path,
) -> None:
    """Assert cross-protocol opening order, metadata, verbosity separation, and OUTPUT symmetry."""
    _assert_banner_and_padding(protocol, stdout)
    assert "Clone #" not in stdout, f"Unexpected 'Clone #' in {protocol} ({mode})"
    bad_singular = _BAD_SINGULAR_RE.search(stdout)
    assert bad_singular is None, (
        f"Improper singular pluralization in {protocol} ({mode}): {bad_singular.group(0)!r}"
    )

    # 1. Opening KV block MUST immediately follow protocol banner in BOTH default and verbose
    opening = _extract_opening_kv_block(protocol, stdout)
    assert opening.startswith("> Input"), (
        f"{protocol} ({mode}) must open with '> Input' immediately after banner, "
        f"got {opening[:60]!r}"
    )
    assert re.search(rf"^> Input\s+:\s+{re.escape(processed_cif.name)}$", opening, re.MULTILINE)
    assert re.search(r"^> Pose\s+:\s+20 residues$", opening, re.MULTILINE)
    for chain_tag in (
        "A (5 protein)",
        "B (5 protein)",
        "C (3 protein)",
        "D (3 protein)",
        "E (LIG)",
        "F (ZN)",
        "G (2 HOH)",
    ):
        assert chain_tag in opening, f"{protocol} ({mode}) missing chain tag {chain_tag!r}"
    assert re.search(r"^> Preparation\s+:\s+kept 2 waters \(0 pruned\)$", opening, re.MULTILINE)
    assert "metal swaps CYS 2 -> CYZ" in opening
    assert f"parameters {processed_cif.stem}_LIG.params" in opening
    assert re.search(r"^> Scorefunction\s+:\s+ref2015_cart$", opening, re.MULTILINE)

    # 2. Shared schedule metadata (all 5 relaxation protocols)
    if protocol != "score":
        assert re.search(r"^> Schedule\s+:", opening, re.MULTILINE)
        assert "5 cycles (scale = 1)" in opening
        assert "minimizer = 1/1 iters" in opening
        assert "seed = 42" in opening
        assert "local relax (" not in opening, (
            f"{protocol} ({mode}) should not append '(<= ...)' to 'local relax'"
        )
        if protocol == "relax":
            assert re.search(r"^> Mobility\s+:\s+all residues$", opening, re.MULTILINE)
        elif protocol == "mutate":
            assert re.search(r"^> Mobility\s+:\s+shell <= 8 Å$", opening, re.MULTILINE)
        else:
            assert re.search(
                r"^> Mobility\s+:\s+interface \(cutoff = 5 Å\)$", opening, re.MULTILINE
            )

    # 3. Shared interface metadata (all 4 interface-evaluated protocols)
    if protocol in {"score", "sample", "dock", "dissociate"}:
        assert re.search(r"^> Interface\s+:\s+A vs B\b", opening, re.MULTILINE)

    # 4. Shared OUTPUT section symmetry
    _assert_output_section_symmetry(protocol, stdout, csv_path, json_path)

    # 5. Strict default vs verbose separation
    if mode == "default" and protocol != "score":
        for verbose_only in (
            "=== INTERFACE FOLD TREE ===",
            "=== SCORE DECOMPOSITION ===",
            "=== CONSTRAINED RELAXATION : CYCLE",
            "Coordinates - ",
            "Metal coordination - ",
            "Jump 1 :",
        ):
            assert verbose_only not in stdout, (
                f"{protocol} (default) leaked verbose-only text: {verbose_only!r}"
            )
    elif mode == "verbose":
        assert "=== SCORE DECOMPOSITION ===" in stdout
        if protocol in {"sample", "dock", "dissociate"}:
            assert "=== INTERFACE FOLD TREE ===" in stdout
            assert "Jump 1 :" in stdout
            assert stdout.index("=== INTERFACE FOLD TREE ===") < stdout.index(
                "=== SCORE DECOMPOSITION ==="
            )
        if protocol != "score":
            assert "Coordinates - " in stdout
            assert "Metal coordination - " in stdout


def _min_group_distance(atoms_a: list[AtomTuple], atoms_b: list[AtomTuple]) -> float:
    best = math.inf
    for _, _, _, _, _, ax, ay, az, _ in atoms_a:
        for _, _, _, _, _, bx, by, bz, _ in atoms_b:
            dist = math.dist((ax, ay, az), (bx, by, bz))
            if dist < best:
                best = dist
    return best


# ---------------------------------------------------------------------------
# 1. Pure-Python fixture geometry & formatting test
# ---------------------------------------------------------------------------


def test_grid_nodes_geometry_and_clearance() -> None:
    required_nodes = [*OPENMM_STEP_NODES, "dna_wc", "chromophore", "glycan", "ligand"]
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


# ---------------------------------------------------------------------------
# 2. Single-node sanitization checks (@pytest.mark.openmm)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sanitize_raw_pdb_fn():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from prep.reformat import sanitize_raw_pdb

    return sanitize_raw_pdb


@pytest.mark.openmm
def test_sanitize_altloc_and_bad_atoms(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    pdb_path = tmp_path / "altloc_bad.pdb"
    pdb_path.write_text(build_mock_pdb(["altloc_and_bad_atoms"]), encoding="utf-8")

    _, stats = sanitize_raw_pdb_fn(str(pdb_path))
    assert stats["altloc_residues_resolved"] >= 1
    assert stats["zero_occ_atoms_stripped"] >= 1
    assert stats["nan_atoms_stripped"] >= 1


@pytest.mark.openmm
def test_sanitize_buffer_stripping(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    pdb_path = tmp_path / "buffer.pdb"
    pdb_path.write_text(build_mock_pdb(["protein_iface", "buffer"]), encoding="utf-8")

    _, stats = sanitize_raw_pdb_fn(str(pdb_path), strip_buffers=True)
    assert stats["buffer_residues_stripped"]


@pytest.mark.openmm
def test_sanitize_glycan_stripping(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    pdb_path = tmp_path / "glycan.pdb"
    pdb_path.write_text(build_mock_pdb(["protein_iface", "glycan"]), encoding="utf-8")

    _, stats = sanitize_raw_pdb_fn(str(pdb_path), strip_glycans=True)
    assert stats["glycans_stripped"]


@pytest.mark.openmm
def test_sanitize_inline_chromophore(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    pdb_path = tmp_path / "chromophore.pdb"
    pdb_path.write_text(build_mock_pdb(["chromophore"]), encoding="utf-8")

    _, stats = sanitize_raw_pdb_fn(str(pdb_path))
    assert stats["polymer_chromophores"]


@pytest.mark.openmm
def test_sanitize_dna_wc(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    pdb_path = tmp_path / "dna_wc.pdb"
    pdb_path.write_text(build_mock_pdb(["dna_wc"]), encoding="utf-8")

    cleaned_pdb, stats = sanitize_raw_pdb_fn(str(pdb_path))
    assert stats["five_prime_phosphates_stripped"] == 2
    assert stats["chain_breaks_split"] == 0
    resnames = {
        line[17:20].strip()
        for line in cleaned_pdb.splitlines()
        if line.startswith(("ATOM  ", "HETATM"))
    }
    assert "DG" in resnames
    assert "DC" in resnames


# ---------------------------------------------------------------------------
# 3. OpenMM protocols.process verbosity matrix (@pytest.mark.openmm)
# ---------------------------------------------------------------------------


@pytest.mark.openmm
@pytest.mark.parametrize("mode", ["quiet", "default", "verbose"])
def test_process_verbosity_matrix(mode: str, tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")

    in_pdb = tmp_path / "mock_grid.pdb"
    in_pdb.write_text(build_mock_pdb(OPENMM_STEP_NODES), encoding="utf-8")
    out_cif = tmp_path / f"grid_{mode}.cif"

    args = [
        str(in_pdb),
        "--output",
        str(out_cif),
        "--ligand-smiles",
        "LIG=CCO",
        "--waters",
        "keep",
        "--hydration",
        "structural",
        "--steps",
        "0",
        "--seed",
        "42",
        "--platform",
        "CPU",
        *_mode_flags(mode),
    ]
    res = _run_protocol("process", args)
    assert res.returncode == 0, (
        f"process ({mode}) failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert out_cif.is_file()
    assert list(tmp_path.glob("*_LIG.params")), "Expected *_LIG.params output file"

    if mode == "quiet":
        assert res.stdout == ""
        return

    _assert_banner_and_padding("process", res.stdout)
    assert validate_log_contracts("process", res.stdout) == []
    assert _WATERS_KEPT_RE.search(res.stdout), "Missing 'kept <N> water(s) (' wording"
    opening = _extract_opening_kv_block("process", res.stdout)
    assert opening.startswith("> Input")
    assert re.search(rf"^> Input\s+:\s+{re.escape(in_pdb.name)}$", opening, re.MULTILINE)
    assert re.search(r"^> Platform\s+:\s+CPU$", opening, re.MULTILINE)
    assert re.search(r"^> Options\s+:", opening, re.MULTILINE)
    assert "=== SANITIZE & PARAMETERIZE ===" in res.stdout
    assert "GAFF2 = LIG" in res.stdout
    assert "=== SOLVATION & STANDARDIZATION ===" in res.stdout
    assert re.search(r"Chain\s+Class\s+Residues\s+Original\s+Standardized", res.stdout)
    assert re.search(r"^> Structure\s+:", res.stdout, re.MULTILINE)
    assert re.search(r"^> Parameters\s+:", res.stdout, re.MULTILINE)
    assert re.search(r"^> Elapsed\s+:\s+\d", res.stdout, re.MULTILINE)

    if mode == "default":
        assert "> Buffers" not in res.stdout
        assert "> Details" not in res.stdout
    elif mode == "verbose":
        assert "> Buffers" in res.stdout
        assert "> Details" in res.stdout


# ---------------------------------------------------------------------------
# 4. PyRosetta protocols verbosity matrix (@pytest.mark.openmm + pyrosetta)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def processed_grid_cif(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("pyrosetta")

    work_dir = tmp_path_factory.mktemp("mock_grid_processed")
    in_pdb = work_dir / "mock_grid.pdb"
    in_pdb.write_text(build_mock_pdb(OPENMM_STEP_NODES), encoding="utf-8")
    out_cif = work_dir / "mock_grid_processed.cif"

    res = _run_protocol(
        "process",
        [
            str(in_pdb),
            "--output",
            str(out_cif),
            "--ligand-smiles",
            "LIG=CCO",
            "--waters",
            "keep",
            "--hydration",
            "structural",
            "--steps",
            "0",
            "--seed",
            "42",
            "--platform",
            "CPU",
            "--quiet",
        ],
    )
    assert res.returncode == 0, (
        f"Fixture process failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert out_cif.is_file()
    return out_cif


@pytest.mark.openmm
@pytest.mark.pyrosetta
@pytest.mark.parametrize("protocol", ["relax", "score", "mutate", "sample", "dock", "dissociate"])
@pytest.mark.parametrize("mode", ["quiet", "default", "verbose"])
def test_pyrosetta_protocols_verbosity_matrix(
    protocol: str,
    mode: str,
    processed_grid_cif: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("pyrosetta")

    csv_path = tmp_path / f"{protocol}_{mode}.csv"
    json_path = tmp_path / f"{protocol}_{mode}.json"

    args: list[str] = [str(processed_grid_cif)]
    if protocol != "score":
        args.extend(
            [
                "--relax-scale",
                "1",
                "--torsion-iterations",
                "1",
                "--cartesian-iterations",
                "1",
                "--seed",
                "42",
            ]
        )
    args.extend(["--output-csv", str(csv_path), "--output-json", str(json_path)])

    expected_file: Path | None = None
    expected_dir: Path | None = None

    if protocol == "relax":
        expected_file = tmp_path / f"relaxed_{mode}.cif"
        args.extend(["--output", str(expected_file)])
    elif protocol == "score":
        args.extend(["--interface", "--group-a", "A", "--group-b", "B"])
    elif protocol == "mutate":
        expected_dir = tmp_path / f"{processed_grid_cif.stem}_mutants"
        args.extend(
            ["--mutate", "A:3A,A:5A", "--relax", "local", "--output-directory", str(tmp_path)]
        )
    elif protocol == "sample":
        args.extend(["--group-a", "A", "--group-b", "B", "--clones", "1"])
    elif protocol == "dock":
        expected_file = tmp_path / f"docked_{mode}.cif"
        args.extend(
            ["--group-a", "A", "--group-b", "B", "--clones", "1", "--output", str(expected_file)]
        )
    elif protocol == "dissociate":
        args.extend(["--group-a", "A", "--group-b", "B", "--clones", "1", "--distances", "1"])

    args.extend(_mode_flags(mode))

    res = _run_protocol(protocol, args)
    assert res.returncode == 0, (
        f"{protocol} ({mode}) failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )

    if expected_file is not None:
        assert expected_file.is_file(), f"Missing expected output file: {expected_file}"
    if expected_dir is not None:
        assert expected_dir.is_dir(), f"Missing expected output directory: {expected_dir}"
        assert len(list(expected_dir.glob("*.cif"))) >= 2, (
            f"Expected >= 2 mutant structures in {expected_dir}"
        )

    payload, export_errors = validate_csv_and_json(csv_path, json_path)
    assert export_errors == [], f"CSV/JSON validation errors: {export_errors}"
    assert isinstance(payload, dict)

    missing_keys = _EXPECTED_JSON_KEYS[protocol] - set(payload)
    assert not missing_keys, f"{protocol} ({mode}) JSON missing keys: {sorted(missing_keys)}"

    if mode == "quiet":
        assert res.stdout == ""
        return

    _assert_pyrosetta_protocol_symmetry(
        protocol, mode, res.stdout, processed_grid_cif, csv_path, json_path
    )

    if mode == "default":
        assert validate_log_contracts(protocol, res.stdout) == []
        if protocol == "relax":
            assert "Ligand (Å)" in res.stdout
            assert "Metal Δd (Å)" in res.stdout
    elif mode == "verbose":
        if protocol == "mutate":
            assert "=== LOCAL RELAXATION :" in res.stdout
            assert "Processing wildtype control..." in res.stdout
            assert "Processing mutant..." in res.stdout
            assert "=== WILDTYPE CONTROL :" not in res.stdout
            assert "=== MUTANT :" not in res.stdout
            assert "=== CONSTRAINED RELAXATION : CYCLE" not in res.stdout
            assert re.search(r"Rank\s+Variant", res.stdout)
        else:
            assert validate_log_contracts(protocol, res.stdout) == []
            if protocol == "sample":
                assert re.search(
                    r"^> A \+ B \(complexed\)\s+:\s+-?\d+\.\d+ REU$",
                    res.stdout,
                    re.MULTILINE,
                )
                assert re.search(
                    r"^> A \(separated\)\s+:\s+-?\d+\.\d+ REU$",
                    res.stdout,
                    re.MULTILINE,
                )
                assert re.search(
                    r"^> B \(separated\)\s+:\s+-?\d+\.\d+ REU$",
                    res.stdout,
                    re.MULTILINE,
                )


# ---------------------------------------------------------------------------
# 5. DNA base-pair + inline chromophore end-to-end restraint plumbing
# ---------------------------------------------------------------------------


@pytest.mark.openmm
@pytest.mark.pyrosetta
def test_dna_basepair_and_chromophore_restraint_plumbing(tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("pyrosetta")

    in_pdb = tmp_path / "dna_cro.pdb"
    in_pdb.write_text(build_mock_pdb(["dna_wc", "chromophore"]), encoding="utf-8")
    proc_cif = tmp_path / "dna_cro_processed.cif"

    proc_res = _run_protocol(
        "process",
        [str(in_pdb), "--output", str(proc_cif), "--solvation", "off", "--quiet"],
    )
    assert proc_res.returncode == 0, (
        f"process failed:\nSTDOUT:\n{proc_res.stdout}\nSTDERR:\n{proc_res.stderr}"
    )
    assert proc_cif.is_file()
    proc_text = proc_cif.read_text(encoding="utf-8")
    assert "REMARK   3 FIXED_CHROMOPHORE" in proc_text
    assert list(tmp_path.glob("*_CRO.params")), "Expected *_CRO.params output file"

    relaxed_cif = tmp_path / "dna_cro_relaxed.cif"
    relax_res = _run_protocol(
        "relax",
        [
            str(proc_cif),
            "--output",
            str(relaxed_cif),
            "--relax-scale",
            "1",
            "--torsion-iterations",
            "1",
            "--cartesian-iterations",
            "1",
            "--seed",
            "42",
            "--verbose",
        ],
    )
    assert relax_res.returncode == 0, (
        f"relax failed:\nSTDOUT:\n{relax_res.stdout}\nSTDERR:\n{relax_res.stderr}"
    )
    assert "Base-pairing -" in relax_res.stdout
    assert "Chromophore links -" in relax_res.stdout
    assert relaxed_cif.is_file()
    assert "REMARK   3 FIXED_CHROMOPHORE" in relaxed_cif.read_text(encoding="utf-8")

    score_res = _run_protocol("score", [str(proc_cif)])
    assert score_res.returncode == 0, (
        f"score failed:\nSTDOUT:\n{score_res.stdout}\nSTDERR:\n{score_res.stderr}"
    )
    _assert_banner_and_padding("score", score_res.stdout)
    assert "chromophore CRO A:2" in score_res.stdout
    assert "parameters dna_cro_processed_CRO.params" in score_res.stdout

    mut_cif = tmp_path / "dna_cro_A_L1A.cif"
    mut_res = _run_protocol(
        "mutate",
        [
            str(proc_cif),
            "--mutate",
            "A:1A",
            "--relax",
            "local",
            "--relax-scale",
            "1",
            "--torsion-iterations",
            "1",
            "--cartesian-iterations",
            "1",
            "--seed",
            "42",
            "--output",
            str(mut_cif),
            "--verbose",
        ],
    )
    assert mut_res.returncode == 0, (
        f"mutate failed:\nSTDOUT:\n{mut_res.stdout}\nSTDERR:\n{mut_res.stderr}"
    )
    _assert_banner_and_padding("mutate", mut_res.stdout)
    assert "chromophore CRO A:2" in mut_res.stdout
    assert "Base-pairing -" in mut_res.stdout
    assert "Chromophore links -" in mut_res.stdout
    assert mut_cif.is_file()
    assert "REMARK   3 FIXED_CHROMOPHORE" in mut_cif.read_text(encoding="utf-8")
