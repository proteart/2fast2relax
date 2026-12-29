from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.openmm


@pytest.fixture(scope="module")
def sanitize_raw_pdb_fn():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from prep.reformat import sanitize_raw_pdb

    return sanitize_raw_pdb


def _atom_line(
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    *,
    record: str = "ATOM",
    altloc: str = " ",
    occ: float = 1.00,
    bfac: float = 20.00,
    elem: str = "C",
) -> str:
    aname = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
    rfield = f"{resname:>3s} " if len(resname) <= 3 else f"{resname[:4]:<4s}"
    return (
        f"{record:<6s}{serial:5d} {aname}{altloc:1s}{rfield}{chain:1s}"
        f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}"
        f"          {elem:>2s}  \n"
    )


def _write_pdb(tmp_path: Path, name: str, lines: list[str]) -> str:
    path = tmp_path / name
    path.write_text("".join(lines) + "END\n", encoding="utf-8")
    return str(path)


def test_altloc_selection_picks_higher_occupancy(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    lines = [
        _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 1, 1.45, 0.0, 0.0, altloc="A", occ=0.30, elem="C"),
        _atom_line(3, "CA", "ALA", "A", 1, 1.50, 0.2, 0.0, altloc="B", occ=0.70, elem="C"),
        _atom_line(4, "C", "ALA", "A", 1, 2.50, 0.0, 0.0, elem="C"),
        _atom_line(5, "N", "GLY", "A", 2, 3.80, 0.0, 0.0, elem="N"),
        _atom_line(6, "CA", "GLY", "A", 2, 5.20, 0.0, 0.0, elem="C"),
        _atom_line(7, "C", "GLY", "A", 2, 6.20, 0.0, 0.0, elem="C"),
    ]
    pdb_path = _write_pdb(tmp_path, "altloc.pdb", lines)
    text, stats = sanitize_raw_pdb_fn(pdb_path)
    assert stats["altloc_residues_resolved"] == 1
    ca_lines = [
        ln for ln in text.splitlines() if ln.startswith("ATOM") and ln[12:16].strip() == "CA"
    ]
    assert len(ca_lines) == 2
    assert float(ca_lines[0][30:38]) == 1.50


def test_water_normalization_tip3_tp5(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    lines = [
        _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 1, 1.45, 0.0, 0.0, elem="C"),
        _atom_line(3, "C", "ALA", "A", 1, 2.50, 0.0, 0.0, elem="C"),
        _atom_line(4, "N", "GLY", "A", 2, 3.80, 0.0, 0.0, elem="N"),
        _atom_line(5, "CA", "GLY", "A", 2, 5.20, 0.0, 0.0, elem="C"),
        _atom_line(6, "C", "GLY", "A", 2, 6.20, 0.0, 0.0, elem="C"),
        _atom_line(7, "OH2", "TIP3", "W", 10, 10.0, 0.0, 0.0, record="HETATM", elem="O"),
        _atom_line(8, "O", "TP5", "W", 11, 13.0, 0.0, 0.0, record="HETATM", elem="O"),
    ]
    pdb_path = _write_pdb(tmp_path, "waters.pdb", lines)

    # Kept waters should normalize to HOH
    text_keep, stats_keep = sanitize_raw_pdb_fn(pdb_path, strip_waters=False)
    assert stats_keep["waters_stripped_early"] == 0
    hoh_lines = [
        ln
        for ln in text_keep.splitlines()
        if ln.startswith("HETATM") and ln[17:20].strip() == "HOH"
    ]
    assert len(hoh_lines) == 2

    # Stripped waters should be counted and removed
    text_strip, stats_strip = sanitize_raw_pdb_fn(pdb_path, strip_waters=True)
    assert stats_strip["waters_stripped_early"] == 2
    assert "HOH" not in text_strip


def test_five_prime_phosphate_strip(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    lines = [
        _atom_line(1, "P", "DA", "A", 1, 0.0, 0.0, 0.0, elem="P"),
        _atom_line(2, "OP1", "DA", "A", 1, 1.0, 0.0, 0.0, elem="O"),
        _atom_line(3, "OP2", "DA", "A", 1, 0.0, 1.0, 0.0, elem="O"),
        _atom_line(4, "O5'", "DA", "A", 1, 0.0, 0.0, 1.5, elem="O"),
        _atom_line(5, "O3'", "DA", "A", 1, 0.0, 0.0, 4.0, elem="O"),
        _atom_line(6, "P", "DT", "A", 2, 0.0, 0.0, 5.6, elem="P"),
        _atom_line(7, "O5'", "DT", "A", 2, 0.0, 0.0, 7.0, elem="O"),
    ]
    pdb_path = _write_pdb(tmp_path, "dna.pdb", lines)
    text, stats = sanitize_raw_pdb_fn(pdb_path)
    assert stats["five_prime_phosphates_stripped"] == 1
    res1_atoms = {
        ln[12:16].strip()
        for ln in text.splitlines()
        if ln.startswith("ATOM") and int(ln[22:26]) == 1
    }
    assert "P" not in res1_atoms
    assert "OP1" not in res1_atoms
    assert "O5'" in res1_atoms


def test_chain_break_splitting(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    lines = [
        # Segment 1 (2 residues)
        _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 1, 1.45, 0.0, 0.0, elem="C"),
        _atom_line(3, "C", "ALA", "A", 1, 2.50, 0.0, 0.0, elem="C"),
        _atom_line(4, "N", "GLY", "A", 2, 3.83, 0.0, 0.0, elem="N"),
        _atom_line(5, "CA", "GLY", "A", 2, 5.20, 0.0, 0.0, elem="C"),
        _atom_line(6, "C", "GLY", "A", 2, 6.20, 0.0, 0.0, elem="C"),
        # Large gap (>2.5 Å) before residue 10
        _atom_line(7, "N", "ALA", "A", 10, 20.0, 0.0, 0.0, elem="N"),
        _atom_line(8, "CA", "ALA", "A", 10, 21.45, 0.0, 0.0, elem="C"),
        _atom_line(9, "C", "ALA", "A", 10, 22.50, 0.0, 0.0, elem="C"),
        _atom_line(10, "N", "GLY", "A", 11, 23.83, 0.0, 0.0, elem="N"),
        _atom_line(11, "CA", "GLY", "A", 11, 25.20, 0.0, 0.0, elem="C"),
        _atom_line(12, "C", "GLY", "A", 11, 26.20, 0.0, 0.0, elem="C"),
    ]
    pdb_path = _write_pdb(tmp_path, "gap.pdb", lines)
    text, stats = sanitize_raw_pdb_fn(pdb_path, split_unmodeled_gaps=True)
    assert stats["chain_breaks_split"] == 1
    assert text.count("\nTER\n") >= 2


def test_inline_chromophore_conect(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    lines = [
        _atom_line(1, "N", "ALA", "A", 64, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 64, 1.45, 0.0, 0.0, elem="C"),
        _atom_line(3, "C", "ALA", "A", 64, 2.50, 0.0, 0.0, elem="C"),
        _atom_line(4, "N1", "CRO", "A", 66, 3.83, 0.0, 0.0, record="HETATM", elem="N"),
        _atom_line(5, "CA1", "CRO", "A", 66, 5.20, 0.0, 0.0, record="HETATM", elem="C"),
        _atom_line(6, "C3", "CRO", "A", 66, 6.50, 0.0, 0.0, record="HETATM", elem="C"),
        _atom_line(7, "N", "GLY", "A", 68, 7.83, 0.0, 0.0, elem="N"),
        _atom_line(8, "CA", "GLY", "A", 68, 9.20, 0.0, 0.0, elem="C"),
        _atom_line(9, "C", "GLY", "A", 68, 10.20, 0.0, 0.0, elem="C"),
    ]
    pdb_path = _write_pdb(tmp_path, "chrom.pdb", lines)
    text, stats = sanitize_raw_pdb_fn(pdb_path)
    assert "CRO" in stats["polymer_chromophore_names"]
    assert len(stats["polymer_chromophores"]) == 1
    conect_lines = [ln for ln in text.splitlines() if ln.startswith("CONECT")]
    assert len(conect_lines) >= 2


def test_nan_and_zero_occ_atoms_stripped(sanitize_raw_pdb_fn, tmp_path: Path) -> None:
    nan_line = "ATOM      4  CB  ALA A   1         nan   0.000   0.000  1.00 20.00           C  \n"
    lines = [
        _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 1, 1.45, 0.0, 0.0, elem="C"),
        _atom_line(3, "C", "ALA", "A", 1, 2.50, 0.0, 0.0, elem="C"),
        nan_line,
        _atom_line(5, "O", "ALA", "A", 1, 2.50, 1.20, 0.0, occ=0.00, elem="O"),
        _atom_line(6, "N", "GLY", "A", 2, 3.80, 0.0, 0.0, elem="N"),
        _atom_line(7, "CA", "GLY", "A", 2, 5.20, 0.0, 0.0, elem="C"),
        _atom_line(8, "C", "GLY", "A", 2, 6.20, 0.0, 0.0, elem="C"),
    ]
    pdb_path = _write_pdb(tmp_path, "bad_atoms.pdb", lines)
    text, stats = sanitize_raw_pdb_fn(pdb_path)
    assert stats["nan_atoms_stripped"] == 1
    assert stats["zero_occ_atoms_stripped"] == 1
    assert " CB " not in text
    assert "  O  " not in text


def test_whitelist_overrides_strip_heterogens(tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from openmm import app

    from prep.params import register_unknown_ligands
    from prep.reformat import prepare_cleaned_solute
    from tests.fixtures.grid_nodes import build_mock_pdb

    pdb_path = tmp_path / "whitelist_het.pdb"
    pdb_path.write_text(
        build_mock_pdb(["protein_iface", "ligand_ethanol", "buffer"]),
        encoding="utf-8",
    )

    modeller, _, _, _ = prepare_cleaned_solute(
        input_pdb=str(pdb_path),
        strip_heterogens=True,
        strip_buffers=False,
        keep_het={"LIG"},
        verbose=False,
    )
    resnames_after_clean = {r.name.strip().upper() for r in modeller.topology.residues()}
    assert "LIG" in resnames_after_clean
    assert "GOL" not in resnames_after_clean

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    param_log: dict = {}
    modeller, _ = register_unknown_ligands(
        modeller=modeller,
        forcefield=forcefield,
        strip_heterogens=True,
        keep_het={"LIG"},
        ligand_smiles={"LIG": "CCO"},
        emit_params=False,
        verbose=False,
        log_out=param_log,
    )
    resnames_after_reg = {r.name.strip().upper() for r in modeller.topology.residues()}
    assert "LIG" in resnames_after_reg
    assert "GOL" not in resnames_after_reg
    assert "LIG" in (param_log.get("gaff_registered", []) + param_log.get("tier3_registered", []))


def test_batch_solvate_fixed_pose_opening_kv_and_spacing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")

    from core.console import print_section
    from prep.solvate import solvate_fixed_pose

    lines = [
        _atom_line(1, "N", "ALA", "A", 1, 0.0, 0.0, 0.0, elem="N"),
        _atom_line(2, "CA", "ALA", "A", 1, 1.45, 0.0, 0.0, elem="C"),
        _atom_line(3, "C", "ALA", "A", 1, 2.50, 0.0, 0.0, elem="C"),
        _atom_line(4, "O", "ALA", "A", 1, 2.50, 1.20, 0.0, elem="O"),
        _atom_line(5, "CB", "ALA", "A", 1, 1.95, -0.75, 1.25, elem="C"),
        _atom_line(6, "N", "GLY", "A", 2, 3.65, -0.65, 0.0, elem="N"),
        _atom_line(7, "CA", "GLY", "A", 2, 4.90, 0.10, 0.0, elem="C"),
        _atom_line(8, "C", "GLY", "A", 2, 6.05, -0.85, 0.0, elem="C"),
        _atom_line(9, "O", "GLY", "A", 2, 5.90, -2.07, 0.0, elem="O"),
    ]
    in_pdb = _write_pdb(tmp_path, "in.pdb", lines)
    out_cif = str(tmp_path / "out.cif")

    print_section("[1/2] in.pdb", leading_blank=False)
    solvate_fixed_pose(
        input_pdb=in_pdb,
        output_pdb=out_cif,
        solvate=False,
        _in_batch=True,
        verbose=True,
    )

    out = capsys.readouterr().out
    assert "=== 2FAST2RELAX : PROCESS ===" not in out
    assert out.startswith("=== [1/2] in.pdb ===\n\n> Input")
    assert "> Platform" in out
    assert "> Options" in out
    assert "\n\n\n" not in out
