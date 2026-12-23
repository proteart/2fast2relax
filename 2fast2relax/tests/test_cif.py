from __future__ import annotations

import pytest

pytestmark = pytest.mark.openmm


@pytest.fixture(scope="module")
def sanitize_openmm_cif_lines():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from prep.solvate import _sanitize_openmm_cif_lines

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
