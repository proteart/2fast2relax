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

    if mode == "verbose":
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

    if mode == "quiet":
        assert res.stdout == ""
        return

    _assert_banner_and_padding(protocol, res.stdout)
    assert _WATERS_KEPT_RE.search(res.stdout), "Missing 'kept <N> water(s) (' wording"

    if mode == "default":
        assert validate_log_contracts(protocol, res.stdout) == []
        if protocol == "relax":
            assert "Ligand (Å)" in res.stdout
            assert "Metal Δd (Å)" in res.stdout
    elif mode == "verbose":
        assert "=== SCORE DECOMPOSITION ===" in res.stdout
        if protocol == "mutate":
            assert "=== LOCAL RELAXATION :" in res.stdout
            assert re.search(r"Rank\s+Variant", res.stdout)
        else:
            assert validate_log_contracts(protocol, res.stdout) == []
        if protocol == "dock":
            assert "Clone #" not in res.stdout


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
