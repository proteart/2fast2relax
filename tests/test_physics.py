"""Physics-invariant guardrails across pure-Python, OpenMM, and PyRosetta tiers."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import constants as C

# ---------------------------------------------------------------------------
# Tier 1: Pure-Python CI Tests (unmarked; run in every CI job)
# ---------------------------------------------------------------------------


def test_physics_constants_frozen() -> None:
    """Pin core physical cutoffs, tolerances, stddevs, score weights, and 4+1 ratios."""
    expected: dict[str, object] = {
        # Hydration & water filtering
        "WATER_HBOND_CUTOFF": 3.4,
        "WATER_METAL_CUTOFF": 2.8,
        "WATER_MIN_POLAR_RESIDUES": 2,
        "WATER_POLAR_ELEMENTS": ("N", "O", "S", "P", "F", "CL"),
        # Metal coordination & protonation
        "METAL_DONOR_ELEMENTS": ("N", "O", "S", "SE", "P"),
        "METAL_UNPROTONATE_RESIDUES": ("ASP", "GLU", "HIS"),
        "METAL_DEPROTONATE_RESIDUES": ("CYS",),
        "METAL_COORDINATION_CUTOFF": 2.8,
        "METAL_COORDINATION_TOLERANCE": 0.1,
        "METAL_COORDINATION_STDDEV": 0.05,
        "METAL_ANGLE_TOLERANCE": 3.0,
        "METAL_ANGLE_STDDEV": 5.0,
        "METAL_DIHEDRAL_STDDEV": 5.0,
        # Chromophore link & coordinate restraints
        "CHROMOPHORE_LINK_DISTANCE_STDDEV": 0.02,
        "CHROMOPHORE_LINK_DISTANCE_TOLERANCE": 0.02,
        "CHROMOPHORE_LINK_ANGLE_STDDEV": 2.0,
        "CHROMOPHORE_LINK_ANGLE_TOLERANCE": 2.0,
        "CHROMOPHORE_LINK_OMEGA_STDDEV": 10.0,
        "CHROMOPHORE_COORDINATE_TOLERANCE": 0.1,
        # Pocket, ligand contact, & coordinate restraint scales/tolerances
        "POCKET_RESIDUE_DISTANCE_CUTOFF": 4.0,
        "LIGAND_POLAR_CONTACT_CUTOFF": 3.5,
        "LIGAND_POLAR_ELEMENTS": ("N", "O", "S", "P", "F"),
        "COORDINATE_CONSTRAINT_TOLERANCE": 1.0,
        "COORDINATE_CONSTRAINT_TOLERANCE_TERMINUS": 2.0,
        "COORDINATE_CONSTRAINT_STDDEV": 0.25,
        "COORDINATE_CONSTRAINT_SCALE_HELIX": 1.0,
        "COORDINATE_CONSTRAINT_SCALE_SHEET": 1.25,
        "COORDINATE_CONSTRAINT_SCALE_LOOP": 1.5,
        "COORDINATE_CONSTRAINT_SCALE_NUCLEIC": 1.0,
        "COORDINATE_CONSTRAINT_SCALE_POCKET": 0.75,
        "COORDINATE_CONSTRAINT_SCALE_LIGAND": 0.75,
        "COORDINATE_CONSTRAINT_SCALE_WATER": 1.0,
        "COORDINATE_CONSTRAINT_SCALE_CHROMOPHORE": 0.25,
        # Interface & Watson-Crick restraints
        "INTERFACE_DISTANCE_CUTOFF": 12.0,
        "INTERFACE_DISTANCE_TOLERANCE": 1.0,
        "INTERFACE_DISTANCE_STDDEV": 0.25,
        "WATSON_CRICK_DISTANCE_CUTOFF": 3.5,
        "WATSON_CRICK_DISTANCE_TOLERANCE": 0.2,
        "WATSON_CRICK_DISTANCE_STDDEV": 0.25,
        "WATSON_CRICK_COPLANARITY_STDDEV": 15.0,
        "WATSON_CRICK_HBOND_IDEAL_DISTANCE": 2.9,
        "WATSON_CRICK_HBOND_MIN_VALID": 2.6,
        "WATSON_CRICK_HBOND_MAX_VALID": 3.3,
        # Score weights
        "FA_REP": 0.55,
        "DNA_BB_TORSION": 1.0,
        "DNA_SUGAR_CLOSE": 1.0,
        "RNA_TORSION": 1.0,
        "RNA_SUGAR_CLOSE": 1.0,
        "FA_STACK": 0.125,
        "DIHEDRAL": 1.0,
        "ATOM_PAIR": 1.0,
        "COORDINATE": 1.0,
        "ANGLE": 1.0,
        # SmallShear move parameters
        "SMALLSHEAR_KT": 1.0,
        "SHEAR_MAX_ANGLE_HELIX": 1.2,
        "SHEAR_MAX_ANGLE_SHEET": 2.0,
        "SHEAR_MAX_ANGLE_LOOP": 4.0,
        "SHEAR_MOVE_FRACTION": 0.40,
        "SMALL_MAX_ANGLE_HELIX": 0.0,
        "SMALL_MAX_ANGLE_SHEET": 0.4,
        "SMALL_MAX_ANGLE_LOOP": 1.2,
        "SMALL_MOVE_FRACTION": 0.05,
        # 4+1 base schedule & ranking weights
        "CONSTRAINED_MINIMIZER_TOLERANCE": 1e-4,
        "CONSTRAINED_TORSION_MINIMIZER_ITERATIONS": 75,
        "CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS": 50,
        "RELAX_BASE_RAMP_CYCLES": 4,
        "RELAX_BASE_PLATEAU_CYCLES": 1,
        "DOCK_TETHER_STDDEV": 10.0,
        "DOCK_RANK_WEIGHT_DSASA": 0.50,
        "DOCK_RANK_WEIGHT_IE": 0.25,
        "DOCK_RANK_WEIGHT_SC": 0.25,
        "INTERFACE_RANK_WEIGHT_IE": 0.50,
        "INTERFACE_RANK_WEIGHT_SC": 0.30,
        "INTERFACE_RANK_WEIGHT_DSASA": 0.20,
    }

    for name, expected_val in expected.items():
        actual_val = getattr(C, name)
        if isinstance(expected_val, float):
            assert actual_val == pytest.approx(expected_val, rel=0.0, abs=1e-12), name
        else:
            assert actual_val == expected_val, name


def test_reset_score_weights_torsion_vs_cartesian_contract(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    """Verify torsion-vs-Cartesian score weight toggles in reset_score_weights."""
    scoring = import_with_pyrosetta_stub("engine.scoring")

    class _ScoreTypeNamespace:
        def __getattr__(self, name: str) -> str:
            return name

    class _FakeScoreFunction:
        def __init__(self) -> None:
            self.weights_map: dict[str, float] = {}

        def clone(self) -> _FakeScoreFunction:
            cloned = _FakeScoreFunction()
            cloned.weights_map = dict(self.weights_map)
            return cloned

        def set_weight(self, score_type: str, weight: float) -> None:
            self.weights_map[score_type] = float(weight)

    monkeypatch.setattr(scoring, "score_type_from_name", lambda name: name)
    monkeypatch.setattr(
        scoring,
        "rosetta",
        SimpleNamespace(core=SimpleNamespace(scoring=_ScoreTypeNamespace())),
    )

    base = _FakeScoreFunction()

    torsion = scoring.reset_score_weights(base, is_cartesian=False, coordinate_scale=1.0)
    tw = torsion.weights_map
    assert tw["cart_bonded"] == 0.0
    assert tw["pro_close"] == 1.25
    assert tw["dna_sugar_close"] == 1.0
    assert tw["rna_sugar_close"] == 1.0
    assert tw["dna_bb_torsion"] == 1.0
    assert tw["rna_torsion"] == 1.0
    assert tw["fa_stack"] == 0.125
    assert tw["dihedral_constraint"] == 1.0
    assert tw["atom_pair_constraint"] == 1.0
    assert tw["angle_constraint"] == 1.0
    assert tw["coordinate_constraint"] == 1.0

    cartesian = scoring.reset_score_weights(base, is_cartesian=True, coordinate_scale=None)
    cw = cartesian.weights_map
    assert cw["cart_bonded"] == 1.0
    for term in (
        "cart_bonded_length",
        "cart_bonded_angle",
        "cart_bonded_ring",
        "cart_bonded_torsion",
        "cart_bonded_improper",
        "cart_bonded_proper",
    ):
        assert cw[term] == 0.0, term
    assert cw["pro_close"] == 0.0
    assert cw["dna_sugar_close"] == 0.0
    assert cw["rna_sugar_close"] == 0.0
    assert cw["dna_bb_torsion"] == 1.0
    assert cw["rna_torsion"] == 1.0
    assert cw["coordinate_constraint"] == 0.0


def test_coordinate_constraint_policy(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    """Verify DSSP/terminus/pocket/coordinating/chromophore/metal coordinate constraint rules."""
    constraints = import_with_pyrosetta_stub("engine.constraints")

    class _Vec3:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

    class _FakeResidue:
        def __init__(
            self,
            name3: str,
            atoms: dict[str, tuple[float, float, float]],
            *,
            is_protein: bool = True,
            is_polymer: bool = True,
            is_terminus: bool = False,
            is_metal: bool = False,
            is_ligand: bool = False,
        ) -> None:
            self._name3 = name3
            self._atoms = atoms
            self._atom_names = list(atoms.keys())
            self._is_protein = is_protein
            self._is_polymer = is_polymer
            self._is_terminus = is_terminus
            self._is_metal = is_metal
            self._is_ligand = is_ligand

        def name3(self) -> str:
            return self._name3

        def is_virtual_residue(self) -> bool:
            return False

        def is_water(self) -> bool:
            return False

        def is_metal(self) -> bool:
            return self._is_metal

        def is_ligand(self) -> bool:
            return self._is_ligand

        def is_protein(self) -> bool:
            return self._is_protein

        def is_polymer(self) -> bool:
            return self._is_polymer

        def is_DNA(self) -> bool:
            return False

        def is_RNA(self) -> bool:
            return False

        def is_carbohydrate(self) -> bool:
            return False

        def is_terminus(self) -> bool:
            return self._is_terminus

        def nheavyatoms(self) -> int:
            return len(self._atom_names)

        def atom_name(self, idx: int) -> str:
            return self._atom_names[idx - 1]

        def atom_index(self, name: str) -> int:
            return self._atom_names.index(name) + 1

        def has(self, name: str) -> bool:
            return name in self._atoms

        def xyz(self, name: str) -> _Vec3:
            return _Vec3(*self._atoms[name])

    class _FakePose:
        def __init__(self, residues: list[_FakeResidue], secstruct: str) -> None:
            self._residues = residues
            self._secstruct = secstruct
            self.constraints: list[SimpleNamespace] = []

        def total_residue(self) -> int:
            return len(self._residues)

        def residue(self, idx: int) -> _FakeResidue:
            return self._residues[idx - 1]

        def secstruct(self) -> str:
            return self._secstruct

        def num_chains(self) -> int:
            return 1

        def chain_begin(self, _chain: int) -> int:
            return 1

        def chain_end(self, _chain: int) -> int:
            return len(self._residues)

        def add_constraint(self, cst: SimpleNamespace) -> None:
            self.constraints.append(cst)

    def _build_pose(shift: float) -> _FakePose:
        residues = [
            # 1: N-terminal helix
            _FakeResidue("ALA", {"CA": (1.0 + shift, 0.0, 0.0)}, is_terminus=True),
            # 2: Internal sheet
            _FakeResidue("VAL", {"CA": (2.0 + shift, 0.0, 0.0)}),
            # 3: Internal loop
            _FakeResidue("GLY", {"CA": (3.0 + shift, 0.0, 0.0)}),
            # 4: Pocket non-coordinating helix
            _FakeResidue("LEU", {"CA": (4.0 + shift, 0.0, 0.0)}),
            # 5: Pocket metal-coordinating helix
            _FakeResidue("CYS", {"CA": (5.0 + shift, 0.0, 0.0)}),
            # 6: Chromophore (2 heavy atoms)
            _FakeResidue(
                "CRO",
                {"C1": (6.0 + shift, 1.0, 0.0), "N2": (6.5 + shift, 2.0, 0.0)},
                is_protein=False,
                is_polymer=True,
            ),
            # 7: Metal ion
            _FakeResidue(
                "ZN",
                {"ZN": (7.0 + shift, 0.0, 0.0)},
                is_protein=False,
                is_polymer=False,
                is_metal=True,
            ),
        ]
        return _FakePose(residues, "HELHHLL")

    monkeypatch.setattr(
        constraints,
        "AtomID",
        lambda atom_idx, res_idx: SimpleNamespace(atom_idx=atom_idx, res_idx=res_idx),
    )
    monkeypatch.setattr(constraints, "xyzVector_double_t", _Vec3)
    monkeypatch.setattr(
        constraints,
        "FlatHarmonicFunc",
        lambda x0, sd, tol: SimpleNamespace(x0=x0, sd=sd, tol=tol),
    )
    monkeypatch.setattr(
        constraints,
        "CoordinateConstraint",
        lambda atom_id, anchor, xyz, func: SimpleNamespace(
            atom_id=atom_id, anchor=anchor, xyz=xyz, func=func
        ),
    )

    initial_pose = _build_pose(shift=0.0)
    current_pose = _build_pose(shift=4.0)
    anchor = SimpleNamespace(atom_idx=1, res_idx=99)

    # Run 1: scale_pocket=1.0, alpha=0.25
    work1 = _build_pose(shift=4.0)
    n1 = constraints.add_coordinate_constraints(
        work1,
        anchor,
        initial=initial_pose,
        current=current_pose,
        alpha=0.25,
        pocket_res_indices={4, 5},
        coordinating_res_indices={5},
        chromophore_res_indices={6},
        chain_starts=[1],
        chain_ends=[7],
        coordinate_scale=1.0,
        scale_pocket=1.0,
        verbose=False,
    )
    assert n1 == 7  # 5 protein CA + 2 chromophore heavy atoms; 0 metal

    by_res1: dict[int, list[SimpleNamespace]] = {}
    for cst in work1.constraints:
        by_res1.setdefault(cst.atom_id.res_idx, []).append(cst)

    assert 7 not in by_res1  # Metal ion receives 0 coordinate constraints

    # Terminus helix (res 1)
    c1 = by_res1[1][0]
    assert c1.func.tol == pytest.approx(2.0 * 1.0)
    assert c1.func.sd == pytest.approx(0.25 * 1.0)
    assert c1.xyz.x == pytest.approx(0.25 * 1.0 + 0.75 * 5.0)

    # Internal sheet (res 2)
    c2 = by_res1[2][0]
    assert c2.func.tol == pytest.approx(1.0 * 1.25)
    assert c2.func.sd == pytest.approx(0.25 * 1.25)
    assert c2.xyz.x == pytest.approx(0.25 * 2.0 + 0.75 * 6.0)

    # Internal loop (res 3)
    c3 = by_res1[3][0]
    assert c3.func.tol == pytest.approx(1.0 * 1.50)
    assert c3.func.sd == pytest.approx(0.25 * 1.50)
    assert c3.xyz.x == pytest.approx(0.25 * 3.0 + 0.75 * 7.0)

    # Chromophore (res 6): both heavy atoms strictly anchored to initial_pose
    assert len(by_res1[6]) == 2
    for cst, expected_xyz in zip(by_res1[6], [(6.0, 1.0, 0.0), (6.5, 2.0, 0.0)], strict=True):
        assert cst.func.tol == pytest.approx(0.1)
        assert cst.func.sd == pytest.approx(0.25 * 0.25)
        assert (cst.xyz.x, cst.xyz.y, cst.xyz.z) == pytest.approx(expected_xyz)

    # Run 2: scale_pocket=None skips non-coordinating pocket (res 4), keeps coordinating (res 5)
    work2 = _build_pose(shift=4.0)
    constraints.add_coordinate_constraints(
        work2,
        anchor,
        initial=initial_pose,
        current=current_pose,
        alpha=0.25,
        pocket_res_indices={4, 5},
        coordinating_res_indices={5},
        chromophore_res_indices={6},
        chain_starts=[1],
        chain_ends=[7],
        coordinate_scale=1.0,
        scale_pocket=None,
        verbose=False,
    )
    by_res2: dict[int, list[SimpleNamespace]] = {}
    for cst in work2.constraints:
        by_res2.setdefault(cst.atom_id.res_idx, []).append(cst)

    assert 4 not in by_res2
    assert 5 in by_res2
    c5 = by_res2[5][0]
    assert c5.func.tol == pytest.approx(1.0 * 0.75)
    assert c5.func.sd == pytest.approx(0.25 * 0.75)


def test_tether_zero_torque_scaling_and_rg_offset_clamping(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    """Verify auto Rg offset clamping [5, 12] Å and sqrt(N) zero-torque stddev scaling."""
    constraints = import_with_pyrosetta_stub("engine.constraints")

    class _Vec3:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = float(x)
            self.y = float(y)
            self.z = float(z)

    class _FakeBinderResidue:
        def __init__(self, xyz: tuple[float, float, float]) -> None:
            self._xyz = xyz

        def is_virtual_residue(self) -> bool:
            return False

        def is_water(self) -> bool:
            return False

        def name3(self) -> str:
            return "ALA"

        def is_protein(self) -> bool:
            return True

        def has(self, name: str) -> bool:
            return name == "CA"

        def atom_index(self, _name: str) -> int:
            return 2

        def xyz(self, _name: str) -> _Vec3:
            return _Vec3(*self._xyz)

    class _FakePose:
        def __init__(self, coords: list[tuple[float, float, float]]) -> None:
            self._residues = [_FakeBinderResidue(c) for c in coords]
            self.constraints: list[SimpleNamespace] = []

        def residue(self, idx: int) -> _FakeBinderResidue:
            return self._residues[idx - 1]

        def add_constraint(self, cst: SimpleNamespace) -> None:
            self.constraints.append(cst)

    monkeypatch.setattr(
        constraints,
        "AtomID",
        lambda atom_idx, res_idx: SimpleNamespace(atom_idx=atom_idx, res_idx=res_idx),
    )
    monkeypatch.setattr(constraints, "xyzVector_double_t", _Vec3)
    monkeypatch.setattr(
        constraints,
        "HarmonicFunc",
        lambda x0, sd: SimpleNamespace(x0=x0, sd=sd),
    )
    monkeypatch.setattr(
        constraints,
        "CoordinateConstraint",
        lambda atom_id, anchor, xyz, func: SimpleNamespace(
            atom_id=atom_id, anchor=anchor, xyz=xyz, func=func
        ),
    )

    patch_com = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    patch_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    anchor = SimpleNamespace(atom_idx=1, res_idx=99)

    # Compact binder: Rg = 1.0 Å, N = 4 -> offset clamps to 5.0 Å, eff_stddev = 10 * sqrt(4)
    compact_pose = _FakePose([(1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)])
    n_compact = constraints.add_tether_constraints(
        compact_pose,
        anchor,
        [1, 2, 3, 4],
        patch_com,
        patch_normal,
        offset=None,
        stddev=C.DOCK_TETHER_STDDEV,
        verbose=False,
    )
    assert n_compact == 4
    for cst in compact_pose.constraints:
        assert (cst.xyz.x, cst.xyz.y, cst.xyz.z) == pytest.approx((1.0, 2.0, 8.0))
        assert cst.func.sd == pytest.approx(10.0 * math.sqrt(4))

    # Large binder: Rg = 25.0 Å, N = 2 -> offset clamps to 12.0 Å, eff_stddev = 10 * sqrt(2)
    large_pose = _FakePose([(-25.0, 0.0, 0.0), (25.0, 0.0, 0.0)])
    n_large = constraints.add_tether_constraints(
        large_pose,
        anchor,
        [1, 2],
        patch_com,
        patch_normal,
        offset=None,
        stddev=C.DOCK_TETHER_STDDEV,
        verbose=False,
    )
    assert n_large == 2
    for cst in large_pose.constraints:
        assert (cst.xyz.x, cst.xyz.y, cst.xyz.z) == pytest.approx((1.0, 2.0, 15.0))
        assert cst.func.sd == pytest.approx(10.0 * math.sqrt(2))


# ---------------------------------------------------------------------------
# Tier 2: OpenMM Physics Invariants (@pytest.mark.openmm)
# ---------------------------------------------------------------------------


@pytest.mark.openmm
def test_wrap_waters_minimum_image_preserves_geometry() -> None:
    """Verify minimum-image water wrapping preserves solute coords and rigid TIP3P geometry."""
    mm = pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from openmm import app, unit

    from setup.solvate import wrap_waters_minimum_image

    top = app.Topology()
    chain_a = top.addChain("A")
    res_ala = top.addResidue("ALA", chain_a, id="1")
    top.addAtom("CA", app.element.carbon, res_ala)

    chain_w = top.addChain("W")
    res_wat = top.addResidue("HOH", chain_w, id="1")
    top.addAtom("O", app.element.oxygen, res_wat)
    top.addAtom("H1", app.element.hydrogen, res_wat)
    top.addAtom("H2", app.element.hydrogen, res_wat)

    oh_len = 0.09572
    hoh_rad = math.radians(104.52)
    o_raw = np.array([6.25, -3.10, 0.05], dtype=np.float64)
    h1_raw = o_raw + np.array([oh_len, 0.0, 0.0])
    h2_raw = o_raw + np.array([oh_len * math.cos(hoh_rad), oh_len * math.sin(hoh_rad), 0.0])
    expected_hh = float(np.linalg.norm(h1_raw - h2_raw))

    positions = [
        mm.Vec3(0.0, 0.0, 0.0),
        mm.Vec3(*o_raw),
        mm.Vec3(*h1_raw),
        mm.Vec3(*h2_raw),
    ] * unit.nanometers
    box_vectors = [
        mm.Vec3(3.0, 0.0, 0.0),
        mm.Vec3(0.0, 3.0, 0.0),
        mm.Vec3(0.0, 0.0, 3.0),
    ] * unit.nanometers

    wrapped = wrap_waters_minimum_image(top, positions, box_vectors, num_fixed_atoms=1)
    coords = np.array([[p.x, p.y, p.z] for p in wrapped.value_in_unit(unit.nanometers)])

    assert np.allclose(coords[0], [0.0, 0.0, 0.0], atol=1e-9)
    assert np.allclose(coords[1], [0.25, -0.10, 0.05], atol=1e-6)
    assert float(np.linalg.norm(coords[2] - coords[1])) == pytest.approx(oh_len, abs=1e-6)
    assert float(np.linalg.norm(coords[3] - coords[1])) == pytest.approx(oh_len, abs=1e-6)
    assert float(np.linalg.norm(coords[3] - coords[2])) == pytest.approx(expected_hh, abs=1e-6)


@pytest.mark.openmm
def test_get_metal_aware_variants_chemistry() -> None:
    """Verify CYX/HIE/HID/ASP/GLU assignment and terminal/disulfide/bridging-HIS guards."""
    mm = pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from openmm import app, unit

    from setup.solvate import get_metal_aware_variants

    top = app.Topology()
    coords_nm: list[tuple[float, float, float]] = []

    def _add_atom(res, name: str, elem, xyz: tuple[float, float, float]):
        atom = top.addAtom(name, elem, res)
        coords_nm.append(xyz)
        return atom

    chain_a = top.addChain("A")
    # 0: N-terminal CYS near Zn1 -> None (Amber14 lacks NCYM)
    r0 = top.addResidue("CYS", chain_a, id="1")
    _add_atom(r0, "SG", app.element.sulfur, (0.22, 0.0, 0.0))

    # 1: Internal CYS near Zn1 -> "CYX"
    r1 = top.addResidue("CYS", chain_a, id="2")
    _add_atom(r1, "SG", app.element.sulfur, (0.0, 0.22, 0.0))

    # 2: Disulfide CYS (bonded to res 7) near Zn1 -> None
    r2 = top.addResidue("CYS", chain_a, id="3")
    sg2 = _add_atom(r2, "SG", app.element.sulfur, (0.0, -0.22, 0.0))

    # 3: HIS with ND1 near Zn1 -> "HIE"
    r3 = top.addResidue("HIS", chain_a, id="4")
    _add_atom(r3, "ND1", app.element.nitrogen, (0.0, 0.0, 0.21))
    _add_atom(r3, "NE2", app.element.nitrogen, (0.0, 0.0, 0.42))

    # 4: HIS with NE2 near Zn1 -> "HID"
    r4 = top.addResidue("HIS", chain_a, id="5")
    _add_atom(r4, "ND1", app.element.nitrogen, (0.0, 0.0, -0.42))
    _add_atom(r4, "NE2", app.element.nitrogen, (0.0, 0.0, -0.21))

    # 5: Bridging HIS near Zn1 (ND1) & Zn2 (NE2) -> None
    r5 = top.addResidue("HIS", chain_a, id="6")
    _add_atom(r5, "ND1", app.element.nitrogen, (0.20, 0.0, 0.0))
    _add_atom(r5, "NE2", app.element.nitrogen, (0.38, 0.0, 0.0))

    # 6: ASP with OD1 near Zn1 -> "ASP"
    r6 = top.addResidue("ASP", chain_a, id="7")
    _add_atom(r6, "OD1", app.element.oxygen, (-0.21, 0.0, 0.0))

    # 7: Disulfide partner CYS (far) -> None
    r7 = top.addResidue("CYS", chain_a, id="8")
    sg7 = _add_atom(r7, "SG", app.element.sulfur, (5.0, 5.0, 5.0))
    top.addBond(sg2, sg7)

    # 8: C-terminal GLU with OE1 near Zn1 -> "GLU"
    r8 = top.addResidue("GLU", chain_a, id="9")
    _add_atom(r8, "OE1", app.element.oxygen, (0.0, 0.21, 0.0))

    # 2 ZN ions
    chain_m = top.addChain("M")
    rz1 = top.addResidue("ZN", chain_m, id="1")
    _add_atom(rz1, "ZN", app.element.zinc, (0.0, 0.0, 0.0))
    rz2 = top.addResidue("ZN", chain_m, id="2")
    _add_atom(rz2, "ZN", app.element.zinc, (0.58, 0.0, 0.0))

    positions = [mm.Vec3(*xyz) for xyz in coords_nm] * unit.nanometers
    variants = get_metal_aware_variants(top, positions, cutoff_nm=0.28, verbose=False)

    assert variants[:9] == [None, "CYX", None, "HIE", "HID", None, "ASP", None, "GLU"]


@pytest.mark.openmm
def test_select_quench_mobile_solute_indices_contract() -> None:
    """Verify quench unfreezes only polymer H and repaired polymer heavy atoms."""
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from openmm import app

    from setup.solvate import _select_quench_mobile_solute_indices

    top = app.Topology()

    chain_a = top.addChain("A")
    res_ala = top.addResidue("ALA", chain_a, id="1")
    top.addAtom("N", app.element.nitrogen, res_ala)
    top.addAtom("CA", app.element.carbon, res_ala)
    top.addAtom("O", app.element.oxygen, res_ala)
    a_oxt = top.addAtom("OXT", app.element.oxygen, res_ala)
    a_h = top.addAtom("H", app.element.hydrogen, res_ala)

    chain_b = top.addChain("B")
    res_sep = top.addResidue("SEP", chain_b, id="1")
    top.addAtom("CA", app.element.carbon, res_sep)
    top.addAtom("H", app.element.hydrogen, res_sep)

    chain_c = top.addChain("C")
    res_lig = top.addResidue("LIG", chain_c, id="1")
    top.addAtom("C1", app.element.carbon, res_lig)
    top.addAtom("H1", app.element.hydrogen, res_lig)

    chain_d = top.addChain("D")
    res_zn = top.addResidue("ZN", chain_d, id="1")
    top.addAtom("ZN", app.element.zinc, res_zn)

    num_fixed_atoms = top.getNumAtoms()

    chain_w = top.addChain("W")
    res_hoh = top.addResidue("HOH", chain_w, id="1")
    top.addAtom("O", app.element.oxygen, res_hoh)

    repaired_heavy_keys = {("A", "1", "", "OXT")}
    mobile_indices, n_mobile_h, n_mobile_repaired = _select_quench_mobile_solute_indices(
        top,
        num_fixed_atoms,
        repaired_heavy_keys,
    )

    assert mobile_indices == [a_oxt.index, a_h.index]
    assert n_mobile_h == 1
    assert n_mobile_repaired == 1


@pytest.mark.openmm
def test_adjust_ptm_protonation_ph74() -> None:
    """Verify physiological pH 7.4 formal charges for SEP, MLZ, and non-PTM residues."""
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    rdkit = pytest.importorskip("rdkit")
    from rdkit import Chem

    from setup.params import _adjust_ptm_protonation_ph74

    assert rdkit is not None

    # SEP: phosphoserine sidechain P(=O)(O)(O) -> both single-bonded degree-1 P-O get -1
    sep_mol = Chem.MolFromSmiles("CCOP(=O)(O)O")
    assert sep_mol is not None
    sep_out = _adjust_ptm_protonation_ph74(sep_mol, "SEP", None)
    neg_p_oxygens = [
        atom
        for atom in sep_out.GetAtoms()
        if atom.GetSymbol() == "O"
        and atom.GetDegree() == 1
        and atom.GetBonds()[0].GetBondType() == Chem.BondType.SINGLE
        and atom.GetBonds()[0].GetOtherAtom(atom).GetSymbol() == "P"
    ]
    assert len(neg_p_oxygens) == 2
    assert all(atom.GetFormalCharge() == -1 for atom in neg_p_oxygens)
    assert sum(atom.GetFormalCharge() for atom in sep_out.GetAtoms()) == -2

    # MLZ: methyllysine with _pdb_name == "NZ" -> +1
    mlz_mol = Chem.MolFromSmiles("CCCCCN")
    assert mlz_mol is not None
    for atom in mlz_mol.GetAtoms():
        if atom.GetSymbol() == "N":
            atom.SetProp("_pdb_name", "NZ")
    mlz_out = _adjust_ptm_protonation_ph74(mlz_mol, "MLZ", None)
    nz_atoms = [
        atom
        for atom in mlz_out.GetAtoms()
        if atom.HasProp("_pdb_name") and atom.GetProp("_pdb_name") == "NZ"
    ]
    assert len(nz_atoms) == 1
    assert nz_atoms[0].GetFormalCharge() == 1

    # Non-PTM residue name returns molecule unchanged
    unk_mol = Chem.MolFromSmiles("CCO")
    assert unk_mol is not None
    unk_out = _adjust_ptm_protonation_ph74(unk_mol, "LIG", None)
    assert unk_out is unk_mol
    assert all(atom.GetFormalCharge() == 0 for atom in unk_out.GetAtoms())


# ---------------------------------------------------------------------------
# Tier 3: Fast PyRosetta Physics Invariants (@pytest.mark.pyrosetta)
# ---------------------------------------------------------------------------


@pytest.mark.pyrosetta
def test_pyrosetta_water_pruning_metal_cyz_and_his_tautomer(tmp_path: Path) -> None:
    """Verify structural water retention, CYZ RamaPrePro patching, and HIS_D tautomer swap."""
    pytest.importorskip("pyrosetta")

    from core.grid_nodes import build_mock_pdb
    from engine.constraints import is_water
    from engine.prepare import prepare_pose

    pdb_path = tmp_path / "metal_water_mock.pdb"
    pdb_path.write_text(
        build_mock_pdb(
            ["protein_iface", "bridge_water", "metal_cys_his", "metal_water", "bulk_water"]
        ),
        encoding="utf-8",
    )

    prepared = prepare_pose(
        str(pdb_path),
        waters="structural",
        deprotonate_coordinating=True,
        verbose=False,
    )
    pose = prepared.pose

    retained_waters = [i for i in range(1, pose.total_residue() + 1) if is_water(pose.residue(i))]
    assert len(retained_waters) == 2

    pdb_info = pose.pdb_info()
    cys_idx = pdb_info.pdb2pose("C", 2)
    his_idx = pdb_info.pdb2pose("D", 2)
    assert cys_idx > 0
    assert his_idx > 0

    cys_type = pose.residue(cys_idx).type()
    assert cys_type.base_name() == "CYZ"
    assert cys_type.get_rama_prepro_mainchain_torsion_potential_name(False) == "CYS"
    assert cys_type.get_rama_prepro_mainchain_torsion_potential_name(True) == "CYS"

    his_type = pose.residue(his_idx).type()
    assert his_type.base_name() == "HIS_D"


@pytest.mark.pyrosetta
def test_pyrosetta_interface_additive_dg_and_dry_scoring(tmp_path: Path) -> None:
    """Verify exact additive interface ΔG decomposition and per-residue pair + reorg sum."""
    pytest.importorskip("pyrosetta")

    from core.grid_nodes import build_mock_pdb
    from engine.constraints import collect_interface_residues
    from engine.operations import separate_jump
    from engine.prepare import build_interface_fold_tree, prepare_pose
    from engine.scoring import compute_interface_metrics

    pdb_path = tmp_path / "iface_mock.pdb"
    pdb_path.write_text(build_mock_pdb(["protein_iface"]), encoding="utf-8")

    prepared = prepare_pose(str(pdb_path), waters="none", verbose=False)
    pose_complexed = prepared.pose.clone()
    pose_separated = prepared.pose.clone()

    _, _, jump_b_id = build_interface_fold_tree(
        pose_separated,
        prepared.virtual_root,
        ["A"],
        ["B"],
        verbose=False,
    )
    separate_jump(pose_separated, jump_b_id, ["A"], ["B"], 250.0, pull_mode="com")

    iface_dict = collect_interface_residues(pose_complexed, prepared.chain_ids)
    iface_name = "interface_A_B"
    assert iface_name in iface_dict

    metrics = compute_interface_metrics(
        pose_complexed,
        pose_separated,
        {iface_name: {"group_a": ["A"], "group_b": ["B"]}},
        iface_dict,
        prepared.base_scorefxn_cartesian,
        include_waters=False,
        verbose=False,
    )[iface_name]

    assert (
        metrics["interface_res_sum"]
        + metrics["non_interface_reorg"]
        + metrics["whole_body_residual"]
    ) == pytest.approx(metrics["interface_ΔG"], abs=1e-6)

    assert metrics["residues"]
    for res_idx in metrics["residues"]:
        assert (
            metrics["per_residue_pair_ΔG"][res_idx] + metrics["per_residue_reorg_ΔG"][res_idx]
        ) == pytest.approx(metrics["per_residue_ΔG"][res_idx], abs=1e-6)


@pytest.mark.pyrosetta
def test_pyrosetta_tether_pulls_partner_b_even_with_coord_scale_off(tmp_path: Path) -> None:
    """Verify Stage 1 hotspot tether pulls Partner B even when coordinate restraints are off."""
    pytest.importorskip("pyrosetta")

    from core.grid_nodes import build_mock_pdb
    from engine.operations import (
        compute_patch_normal_frame,
        get_group_centroid,
        pdb_labels_to_indices,
        separate_jump,
    )
    from engine.prepare import build_interface_fold_tree, prepare_pose
    from protocols import dock

    pdb_path = tmp_path / "dock_tether_mock.pdb"
    pdb_path.write_text(build_mock_pdb(["protein_iface"]), encoding="utf-8")

    prepared = prepare_pose(str(pdb_path), waters="none", seed=42, verbose=False)
    _, _, jump_b_id = build_interface_fold_tree(
        prepared.pose,
        prepared.virtual_root,
        ["A"],
        ["B"],
        verbose=False,
    )
    separate_jump(prepared.pose, jump_b_id, ["A"], ["B"], 12.0, pull_mode="com")
    prepared.initial = prepared.pose.clone()

    hotspots = ["A:2", "A:3", "A:4"]
    hotspot_indices = pdb_labels_to_indices(prepared.pose, hotspots, verbose=False)
    patch_com, patch_normal = compute_patch_normal_frame(
        prepared.pose,
        hotspot_indices,
        ["A"],
        ["B"],
    )
    target_xyz = patch_com + 6.0 * patch_normal
    com_b_before = get_group_centroid(prepared.pose, ["B"])
    assert com_b_before is not None
    dist_before = float(np.linalg.norm(com_b_before - target_xyz))

    result = dock.define_protocol(
        prepared,
        group_a=["A"],
        group_b=["B"],
        tether_residues=hotspots,
        tether_offset=6.0,
        tether_stddev=5.0,
        add_coordinate=False,
        coordinate_scale=None,
        num_clones=1,
        jitter_scale=0.0,
        relax_scale=1,
        torsion_max_iter=25,
        cartesian_max_iter=15,
        seed=42,
        verbose=False,
    )

    com_b_after = get_group_centroid(result["best_pose"], ["B"])
    assert com_b_after is not None
    dist_after = float(np.linalg.norm(com_b_after - target_xyz))
    assert dist_after < dist_before
