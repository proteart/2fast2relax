from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.openmm


@pytest.fixture(scope="module")
def params_mod():
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from setup import params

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


def test_register_unknown_ligands_rejects_mismatched_res_code(params_mod, tmp_path: Path) -> None:
    import openmm as mm
    from openmm import app, unit

    params_text = """
NAME LIG
IO_STRING LIG Z
TYPE LIGAND
ATOM C1   CH3  CT3  -0.18
ATOM O1   OH   OH1  -0.65
ATOM H1   Hpol H     0.43
BOND C1 O1
BOND O1 H1
"""
    pfile = tmp_path / "lig.params"
    pfile.write_text(params_text, encoding="utf-8")

    top = app.Topology()
    c = top.addChain("A")
    r = top.addResidue("FOO", c, "1")
    a_c = top.addAtom("C1", app.element.carbon, r)
    a_o = top.addAtom("O1", app.element.oxygen, r)
    top.addBond(a_c, a_o)
    modeller = app.Modeller(
        top, [mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.143, 0.0, 0.0)] * unit.nanometers
    )
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")

    with pytest.raises(ValueError, match="does not match"):
        params_mod.register_unknown_ligands(
            modeller=modeller,
            forcefield=ff,
            ligand_params={"FOO": str(pfile)},
            emit_params=False,
            verbose=False,
        )


def test_register_unknown_ligands_add_h_false_preserves_input_hs(
    params_mod, tmp_path: Path
) -> None:
    pytest.importorskip("rdkit")
    import openmm as mm
    from openmm import app, unit

    # Methanol (CH3OH) with explicit H atoms at exact coordinates
    top = app.Topology()
    c = top.addChain("A")
    r = top.addResidue("MOH", c, "1")
    a_c = top.addAtom("C1", app.element.carbon, r)
    a_o = top.addAtom("O1", app.element.oxygen, r)
    a_h1 = top.addAtom("H1", app.element.hydrogen, r)
    a_h2 = top.addAtom("H2", app.element.hydrogen, r)
    a_h3 = top.addAtom("H3", app.element.hydrogen, r)
    a_ho = top.addAtom("HO", app.element.hydrogen, r)
    for b1, b2 in ((a_c, a_o), (a_c, a_h1), (a_c, a_h2), (a_c, a_h3), (a_o, a_ho)):
        top.addBond(b1, b2)

    orig_pos_nm = [
        (0.000, 0.000, 0.000),
        (0.143, 0.000, 0.000),
        (-0.036, 0.103, 0.000),
        (-0.036, -0.051, 0.089),
        (-0.036, -0.051, -0.089),
        (0.175, 0.091, 0.000),
    ]
    modeller = app.Modeller(top, [mm.Vec3(*p) for p in orig_pos_nm] * unit.nanometers)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    log_out: dict = {}

    out_mod, _ = params_mod.register_unknown_ligands(
        modeller=modeller,
        forcefield=ff,
        ligand_smiles={"MOH": "CO"},
        emit_params=False,
        add_h=False,
        verbose=False,
        log_out=log_out,
    )
    assert log_out["added_atoms"] == 0
    atoms_after = list(out_mod.topology.atoms())
    assert [a.name for a in atoms_after] == ["C1", "O1", "H1", "H2", "H3", "HO"]
    pos_after = [(p.x, p.y, p.z) for p in out_mod.positions.value_in_unit(unit.nanometers)]
    assert np.allclose(pos_after, orig_pos_nm, atol=1e-5)

    # Also test unprotonated ligand with add_h=False: no H atoms added
    top2 = app.Topology()
    c2 = top2.addChain("A")
    r2 = top2.addResidue("ETH", c2, "1")
    c2_1 = top2.addAtom("C1", app.element.carbon, r2)
    c2_2 = top2.addAtom("C2", app.element.carbon, r2)
    top2.addBond(c2_1, c2_2)
    mod2 = app.Modeller(top2, [mm.Vec3(0.0, 0.0, 0.0), mm.Vec3(0.154, 0.0, 0.0)] * unit.nanometers)
    ff2 = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    out_mod2, _ = params_mod.register_unknown_ligands(
        modeller=mod2,
        forcefield=ff2,
        ligand_smiles={"ETH": "CC"},
        emit_params=False,
        add_h=False,
        verbose=False,
    )
    assert [a.name for a in out_mod2.topology.atoms()] == ["C1", "C2"]


def test_solvate_fixed_pose_rolls_back_created_params_but_preserves_user_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")

    from setup import solvate as solvate_mod

    in_pdb = tmp_path / "in.pdb"
    in_pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N  \n"
        "ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 10.00           C  \n"
        "ATOM      3  C   ALA A   1       2.500   0.000   0.000  1.00 10.00           C  \n"
        "ATOM      4  O   ALA A   1       2.500   1.200   0.000  1.00 10.00           O  \n"
        "ATOM      5  CB  ALA A   1       1.950  -0.750   1.250  1.00 10.00           C  \n"
        "ATOM      6  N   GLY A   2       3.650  -0.650   0.000  1.00 10.00           N  \n"
        "ATOM      7  CA  GLY A   2       4.900   0.100   0.000  1.00 10.00           C  \n"
        "ATOM      8  C   GLY A   2       6.050  -0.850   0.000  1.00 10.00           C  \n"
        "ATOM      9  O   GLY A   2       5.900  -2.070   0.000  1.00 10.00           O  \n"
        "END\n",
        encoding="utf-8",
    )
    user_src = tmp_path / "user_lig.params"
    user_src.write_text("NAME LIG\n", encoding="utf-8")
    created_copy = tmp_path / "out_LIG.params"

    def _fake_register(modeller, **_kw):
        created_copy.write_text("NAME LIG\n", encoding="utf-8")
        return modeller, [str(created_copy), str(user_src)]

    def _boom(*_a, **_kw):
        raise RuntimeError("simulated step 6+ failure")

    monkeypatch.setattr(solvate_mod, "register_unknown_ligands", _fake_register)
    monkeypatch.setattr(solvate_mod, "get_metal_aware_variants", _boom)

    with pytest.raises(RuntimeError, match="simulated step 6\\+ failure"):
        solvate_mod.solvate_fixed_pose(
            input_pdb=str(in_pdb),
            output_pdb=str(tmp_path / "out.pdb"),
            ligand_params={"LIG": str(user_src)},
            solvate=False,
            verbose=False,
        )

    assert not created_copy.exists()
    assert user_src.exists()
