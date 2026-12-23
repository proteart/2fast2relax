from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.openmm


@pytest.fixture(scope="module")
def params_mod():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from prep import params

    return params


def test_calc_dihedral_deg_known_angles(params_mod) -> None:
    p1 = np.array([1.0, 0.0, 0.0])
    p2 = np.array([0.0, 0.0, 0.0])
    p3 = np.array([0.0, 1.0, 0.0])

    # Cis (0 deg)
    p4_cis = np.array([1.0, 1.0, 0.0])
    assert params_mod._calc_dihedral_deg(p1, p2, p3, p4_cis) == pytest.approx(0.0, abs=1e-6)

    # Trans (180 deg)
    p4_trans = np.array([-1.0, 1.0, 0.0])
    assert abs(params_mod._calc_dihedral_deg(p1, p2, p3, p4_trans)) == pytest.approx(
        180.0, abs=1e-6
    )

    # +90 / -90 deg
    p4_pos = np.array([0.0, 1.0, 1.0])
    p4_neg = np.array([0.0, 1.0, -1.0])
    assert abs(params_mod._calc_dihedral_deg(p1, p2, p3, p4_pos)) == pytest.approx(90.0, abs=1e-6)
    assert params_mod._calc_dihedral_deg(p1, p2, p3, p4_pos) == pytest.approx(
        -params_mod._calc_dihedral_deg(p1, p2, p3, p4_neg), abs=1e-6
    )


def test_icoor_build_roundtrip(params_mod) -> None:
    s3 = np.array([0.0, 0.0, 0.0])
    s2 = np.array([1.54, 0.0, 0.0])
    s1 = np.array([2.05, 1.45, 0.0])
    child = np.array([3.30, 1.85, 0.92])

    phi, theta, d = params_mod._calc_icoor(child, s1, s2, s3)
    rebuilt = params_mod._build_xyz_from_icoor(phi, theta, d, s1, s2, s3)
    assert np.allclose(rebuilt, child, atol=1e-6)


def test_verify_icoor_roundtrip_four_atom_chain(params_mod) -> None:
    coords = {
        "C1": np.array([0.0, 0.0, 0.0]),
        "C2": np.array([1.54, 0.0, 0.0]),
        "C3": np.array([2.05, 1.45, 0.0]),
        "O4": np.array([3.20, 1.75, 0.85]),
    }
    phi3, theta3, d3 = params_mod._calc_icoor(
        coords["C3"], coords["C2"], coords["C1"], coords["C3"], is_stub_def=True
    )
    phi4, theta4, d4 = params_mod._calc_icoor(
        coords["O4"], coords["C3"], coords["C2"], coords["C1"]
    )

    icoor_rows = [
        {
            "child": "C1",
            "phi": 0.0,
            "theta": 0.0,
            "d": 0.0,
            "stub1": "C1",
            "stub2": "C2",
            "stub3": "C3",
        },
        {
            "child": "C2",
            "phi": 0.0,
            "theta": 180.0,
            "d": 1.54,
            "stub1": "C1",
            "stub2": "C2",
            "stub3": "C3",
        },
        {
            "child": "C3",
            "phi": phi3,
            "theta": theta3,
            "d": d3,
            "stub1": "C2",
            "stub2": "C1",
            "stub3": "C3",
        },
        {
            "child": "O4",
            "phi": phi4,
            "theta": theta4,
            "d": d4,
            "stub1": "C3",
            "stub2": "C2",
            "stub3": "C1",
        },
    ]
    max_err = params_mod._verify_icoor_roundtrip(icoor_rows, coords)
    assert max_err < 1e-5


def test_parse_rosetta_params(params_mod, tmp_path: Path) -> None:
    params_text = """
NAME LIG
IO_STRING LIG Z
TYPE LIGAND
ATOM C1   CH3  CT3  -0.18
ATOM O1   OH   OH1  -0.65
ATOM H1   Hpol H     0.43
ATOM V1   VIRT VIRT  0.00
BOND C1 O1
BOND_TYPE O1 H1 1
BOND C1 V1
BOND C1 LOWER
ICOOR_INTERNAL C1   0.000000   0.000000 0.000000 C1 O1 H1
ICOOR_INTERNAL O1   0.000000 180.000000 1.430000 C1 O1 H1
ICOOR_INTERNAL H1   0.000000  70.500000 0.960000 O1 C1 H1
"""
    pfile = tmp_path / "lig.params"
    pfile.write_text(params_text, encoding="utf-8")

    parsed = params_mod.parse_rosetta_params(str(pfile))
    assert parsed["name3"] == "LIG"
    assert [a["name"] for a in parsed["atoms"]] == ["C1", "O1", "H1"]
    assert len(parsed["bonds"]) == 2
    assert len(parsed["icoor"]) == 3

    with pytest.raises(FileNotFoundError):
        params_mod.parse_rosetta_params(str(tmp_path / "missing.params"))
