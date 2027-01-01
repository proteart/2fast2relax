from __future__ import annotations

import pytest

pytestmark = pytest.mark.openmm


@pytest.fixture(scope="module")
def sanitize_openmm_cif_lines():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from setup.solvate import _sanitize_openmm_cif_lines

    return _sanitize_openmm_cif_lines


def test_sanitize_cif_fixes_zero_and_question_occupancy(sanitize_openmm_cif_lines) -> None:
    lines = [
        "data_test\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.occupancy\n",
        "ATOM 1 0.0\n",
        "ATOM 2 0.00\n",
        "HETATM 3 ?\n",
        "ATOM 4 .\n",
        "ATOM 5 0.50\n",
        "#\n",
    ]
    out = sanitize_openmm_cif_lines(lines)
    atom_rows = [ln.strip() for ln in out if ln.startswith(("ATOM", "HETATM"))]
    assert atom_rows == [
        "ATOM 1 1.00",
        "ATOM 2 1.00",
        "HETATM 3 1.00",
        "ATOM 4 1.00",
        "ATOM 5 0.50",
    ]


def test_sanitize_cif_drops_intra_residue_and_inline_peptide_struct_conn(
    sanitize_openmm_cif_lines,
) -> None:
    lines = [
        "data_test\n",
        "loop_\n",
        "_struct_conn.id\n",
        "_struct_conn.ptnr1_label_asym_id\n",
        "_struct_conn.ptnr1_label_seq_id\n",
        "_struct_conn.ptnr1_label_atom_id\n",
        "_struct_conn.ptnr2_label_asym_id\n",
        "_struct_conn.ptnr2_label_seq_id\n",
        "_struct_conn.ptnr2_label_atom_id\n",
        # Intra-residue -> drop
        "covale1 A 66 CA1 A 66 C1\n",
        # Adjacent inline peptide (C -> N1) -> drop
        "covale2 A 65 C A 66 N1\n",
        # Adjacent inline peptide (C3 -> N) -> drop
        "covale3 A 66 C3 A 67 N\n",
        # Genuine disulfide bond across distant residues -> keep
        "disulf1 A 10 SG A 45 SG\n",
        "#\n",
    ]
    out = sanitize_openmm_cif_lines(lines)
    joined = "".join(out)
    assert "covale1" not in joined
    assert "covale2" not in joined
    assert "covale3" not in joined
    assert "disulf1 A 10 SG A 45 SG" in joined


def test_sanitize_cif_omits_empty_struct_conn_loop(sanitize_openmm_cif_lines) -> None:
    lines = [
        "data_test\n",
        "loop_\n",
        "_struct_conn.id\n",
        "_struct_conn.ptnr1_label_asym_id\n",
        "_struct_conn.ptnr1_label_seq_id\n",
        "_struct_conn.ptnr1_label_atom_id\n",
        "_struct_conn.ptnr2_label_asym_id\n",
        "_struct_conn.ptnr2_label_seq_id\n",
        "_struct_conn.ptnr2_label_atom_id\n",
        "covale1 A 66 CA1 A 66 C1\n",
        "#\n",
    ]
    out = sanitize_openmm_cif_lines(lines)
    joined = "".join(out)
    assert "_struct_conn." not in joined


def test_sanitize_cif_numeric_zero_occupancy_and_signed_struct_conn(
    sanitize_openmm_cif_lines,
) -> None:
    lines = [
        "data_test\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.id\n",
        "_atom_site.occupancy\n",
        "ATOM 1 0\n",
        "ATOM 2 0.000\n",
        "ATOM 3 -0.0\n",
        "ATOM 4 0.750\n",
        "#\n",
        "loop_\n",
        "_struct_conn.id\n",
        "_struct_conn.ptnr1_label_asym_id\n",
        "_struct_conn.ptnr1_label_seq_id\n",
        "_struct_conn.ptnr1_label_atom_id\n",
        "_struct_conn.ptnr2_label_asym_id\n",
        "_struct_conn.ptnr2_label_seq_id\n",
        "_struct_conn.ptnr2_label_atom_id\n",
        # Negative adjacent inline peptide (--renumber keep) -> drop
        "covale_neg1 A -2 C A -1 N\n",
        # Non-canonical inline peptide connector (C -> N2 on adjacent res) -> drop
        "covale_nc1 A -1 C A 0 N2\n",
        # Genuine disulfide across negative residues -> keep
        "disulf_neg A -5 SG A 10 SG\n",
        "#\n",
    ]
    out = sanitize_openmm_cif_lines(lines)
    atom_rows = [ln.strip() for ln in out if ln.startswith(("ATOM", "HETATM"))]
    assert atom_rows == [
        "ATOM 1 1.00",
        "ATOM 2 1.00",
        "ATOM 3 1.00",
        "ATOM 4 0.750",
    ]
    joined = "".join(out)
    assert "covale_neg1" not in joined
    assert "covale_nc1" not in joined
    assert "disulf_neg A -5 SG A 10 SG" in joined


def test_solvate_relaxes_repaired_oxt_and_preserves_crystal_heavy_atoms(tmp_path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("rdkit")
    pytest.importorskip("scipy")
    import math

    import numpy as np

    from setup.solvate import solvate_fixed_pose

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
        elem: str = "C",
    ) -> str:
        aname = f" {name:<3s}" if len(name) < 4 else f"{name:<4s}"
        return (
            f"{record:<6s}{serial:5d} {aname} {resname:>3s} {chain:1s}"
            f"{resseq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}  \n"
        )

    orig_protein_heavy: dict[tuple[str, int, str], tuple[float, float, float]] = {
        ("A", 1, "N"): (0.000, 0.000, 0.000),
        ("A", 1, "CA"): (1.458, 0.000, 0.000),
        ("A", 1, "C"): (2.009, 1.420, 0.000),
        ("A", 1, "O"): (1.251, 2.390, 0.000),
        ("A", 1, "CB"): (1.988, -0.773, -1.210),
        ("A", 2, "N"): (3.332, 1.518, 0.000),
        ("A", 2, "CA"): (4.000, 2.815, 0.000),
        ("A", 2, "C"): (5.510, 2.660, 0.000),
        ("A", 2, "O"): (6.080, 1.570, 0.000),
        ("A", 2, "CB"): (3.550, 3.630, 1.210),
    }
    orig_lig_atoms: dict[tuple[str, int, str], tuple[float, float, float]] = {
        ("B", 1, "C1"): (12.000, 0.000, 0.000),
        ("B", 1, "C2"): (13.520, 0.000, 0.000),
        ("B", 1, "O1"): (14.000, 1.330, 0.000),
        ("B", 1, "H11"): (11.630, -0.890, -0.510),
        ("B", 1, "H12"): (11.630, 0.000, 1.020),
        ("B", 1, "H13"): (11.630, 0.890, -0.510),
        ("B", 1, "H21"): (13.890, -0.510, -0.890),
        ("B", 1, "H22"): (13.890, -0.510, 0.890),
        ("B", 1, "HO1"): (14.960, 1.330, 0.000),
    }

    lines: list[str] = []
    serial = 1
    for (chain, resseq, name), (x, y, z) in orig_protein_heavy.items():
        elem = name[0]
        lines.append(_atom_line(serial, name, "ALA", chain, resseq, x, y, z, elem=elem))
        serial += 1
    lines.append("TER\n")
    for (chain, resseq, name), (x, y, z) in orig_lig_atoms.items():
        elem = name[0]
        lines.append(
            _atom_line(serial, name, "LIG", chain, resseq, x, y, z, record="HETATM", elem=elem)
        )
        serial += 1
    lines.append("END\n")

    input_pdb = tmp_path / "dipeptide_lig.pdb"
    input_pdb.write_text("".join(lines), encoding="utf-8")

    def _parse_pdb_coords(path) -> dict[tuple[str, int, str], np.ndarray]:
        coords: dict[tuple[str, int, str], np.ndarray] = {}
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.startswith(("ATOM  ", "HETATM")):
                continue
            name = ln[12:16].strip()
            chain = ln[21].strip()
            resseq = int(ln[22:26])
            xyz = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
            coords[(chain, resseq, name)] = xyz
        return coords

    for eq_steps, q_iter in ((0, 200), (10, 100)):
        out_pdb = tmp_path / f"out_eq{eq_steps}.pdb"
        solvate_fixed_pose(
            input_pdb=str(input_pdb),
            output_pdb=str(out_pdb),
            equilibration_steps=eq_steps,
            quench_iterations=q_iter,
            padding_nm=0.6,
            platform_name="CPU",
            ligand_smiles={"LIG": "CCO"},
            emit_params=False,
            seed=42,
            verbose=False,
        )
        coords = _parse_pdb_coords(out_pdb)

        c_pos = coords[("A", 2, "C")]
        o_pos = coords[("A", 2, "O")]
        oxt_pos = coords[("A", 2, "OXT")]
        c_oxt = float(np.linalg.norm(oxt_pos - c_pos))
        v1 = o_pos - c_pos
        v2 = oxt_pos - c_pos
        cos_ang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))

        assert 1.18 <= c_oxt <= 1.32, f"eq={eq_steps}: C-OXT={c_oxt:.3f} A out of bounds"
        assert 115.0 <= angle_deg <= 132.0, f"eq={eq_steps}: O-C-OXT={angle_deg:.2f} deg"

        for key, orig_xyz in orig_protein_heavy.items():
            disp = float(np.linalg.norm(coords[key] - np.array(orig_xyz, dtype=float)))
            assert disp < 1e-3, f"eq={eq_steps}: crystal heavy atom {key} moved by {disp:.5f} A"

        for key, orig_xyz in orig_lig_atoms.items():
            if key in coords:
                disp = float(np.linalg.norm(coords[key] - np.array(orig_xyz, dtype=float)))
                assert disp < 1e-3, f"eq={eq_steps}: non-polymer atom {key} moved by {disp:.5f} A"


def test_solvate_off_add_h_off_preserves_bare_waters(tmp_path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from setup.solvate import solvate_fixed_pose

    in_pdb = tmp_path / "bare_wat.pdb"
    in_pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C  \n"
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C  \n"
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O  \n"
        "ATOM      5  CB  ALA A   1       1.988  -0.773  -1.210  1.00 20.00           C  \n"
        "ATOM      6  N   ALA A   2       3.332   1.518   0.000  1.00 20.00           N  \n"
        "ATOM      7  CA  ALA A   2       4.000   2.815   0.000  1.00 20.00           C  \n"
        "ATOM      8  C   ALA A   2       5.510   2.660   0.000  1.00 20.00           C  \n"
        "ATOM      9  O   ALA A   2       6.080   1.570   0.000  1.00 20.00           O  \n"
        "ATOM     10  CB  ALA A   2       3.550   3.630   1.210  1.00 20.00           C  \n"
        "HETATM   11  O   HOH W   1       1.251   5.200   0.000  1.00 20.00           O  \n"
        "END\n",
        encoding="utf-8",
    )
    out_pdb = tmp_path / "bare_wat_out.pdb"
    solvate_fixed_pose(
        input_pdb=str(in_pdb),
        output_pdb=str(out_pdb),
        add_h=False,
        solvate=False,
        strip_waters=False,
        emit_params=False,
        verbose=False,
    )
    hoh_atoms = [
        ln[12:16].strip()
        for ln in out_pdb.read_text(encoding="utf-8").splitlines()
        if ln.startswith(("ATOM  ", "HETATM")) and ln[17:20].strip() == "HOH"
    ]
    assert hoh_atoms == ["O"]
