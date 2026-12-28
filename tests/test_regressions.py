from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.constants import WATER_RESIDUES as ROSETTA_WATER_RESIDUES
from engine import format_table, print_rmsd_report


def _load_script_module(mod_name: str):
    return importlib.import_module(f"protocols.{mod_name}")


def _make_digit_chain_pose() -> SimpleNamespace:
    """Build a minimal fake multi-chain pose containing chains 'A' and '1'."""
    records = {
        1: ("A", 10, " ", "A", "ALA"),
        2: ("1", 23, " ", "G", "GLY"),
        3: ("1", 123, " ", "V", "VAL"),
    }
    pdb_map = {(c, n, ic): idx for idx, (c, n, ic, _, _) in records.items()}

    pdb_info = SimpleNamespace(
        chain=lambda idx: records[idx][0],
        number=lambda idx: records[idx][1],
        icode=lambda idx: records[idx][2],
        pdb2pose=lambda c, n, ic=" ": pdb_map.get((c, n, ic), 0),
    )

    def _res(idx: int) -> SimpleNamespace:
        _, _, _, aa1, aa3 = records[idx]
        return SimpleNamespace(
            name=lambda: aa3,
            name3=lambda: aa3,
            name1=lambda: aa1,
            is_virtual_residue=lambda: False,
            is_water=lambda: False,
            is_metal=lambda: False,
            is_ligand=lambda: False,
            is_protein=lambda: True,
            is_polymer=lambda: True,
            is_carbohydrate=lambda: False,
            is_DNA=lambda: False,
            is_RNA=lambda: False,
            has=lambda atom: atom == "CA",
            nheavyatoms=lambda: 5,
        )

    return SimpleNamespace(
        pdb_info=lambda: pdb_info,
        total_residue=lambda: len(records),
        residue=_res,
    )


@pytest.mark.openmm
def test_water_residues_derived_from_rosetta_constants() -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    from prep.reformat import WATER_RESIDUES as REFORMAT_WATER_RESIDUES

    assert ROSETTA_WATER_RESIDUES <= REFORMAT_WATER_RESIDUES
    assert {"TIP3", "T3P", "SOL", "SPC", "DOD", "H2O"} <= REFORMAT_WATER_RESIDUES


@pytest.mark.pyrosetta
def test_digit_chain_123_ambiguity_fixed() -> None:
    pytest.importorskip("pyrosetta")
    from engine import (
        _parse_site_fields,
        pdb_labels_to_indices,
        resolve_site_token,
    )

    assert _parse_site_fields("123") == ("num", ("123", None))
    assert _parse_site_fields("1:23") == ("colon", ("1", None, "23", None))
    assert _parse_site_fields("1G23") == ("two", ("1", "G", "23", None))

    pose = _make_digit_chain_pose()
    with pytest.raises(ValueError, match="lacks chain ID"):
        pdb_labels_to_indices(pose, ["123"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no chain ID"):
        resolve_site_token(pose, "123")  # type: ignore[arg-type]

    assert pdb_labels_to_indices(pose, ["1:23"]) == [2]  # type: ignore[arg-type]
    assert resolve_site_token(pose, "1:23") == (2, "1", "23")  # type: ignore[arg-type]
    assert resolve_site_token(pose, "1G23") == (2, "1", "23")  # type: ignore[arg-type]


def test_format_table_rule_and_alignments() -> None:
    rendered = format_table(("ColA", "Val"), [("x", "1.23"), ("longer", "45.67")])
    lines = rendered.splitlines()
    assert len(lines) == 4
    assert lines[0] == "ColA    Val"
    assert lines[1] == "-" * len(lines[0])
    assert lines[2] == "x       1.23"
    assert lines[3] == "longer  45.67"

    no_rule = format_table(
        ("Rank", "ΔG"),
        [("1", "-5.20")],
        rule=False,
        sep=" ",
        alignments=("<", ">"),
        min_widths=(4, 6),
    )
    nr_lines = no_rule.splitlines()
    assert nr_lines == ["Rank     ΔG", "", "1     -5.20"]

    with_footer = format_table(
        ("ColA", "Val"),
        [("x", "1.23"), ("longer", "45.67")],
        footer_row=("Total score", "46.90"),
    )
    wf_lines = with_footer.splitlines()
    assert wf_lines == [
        "ColA         Val",
        "----------------",
        "x            1.23",
        "longer       45.67",
        "----------------",
        "Total score  46.90",
    ]

    footer_no_rule = format_table(
        ("ColA", "Val"),
        [("x", "1.23")],
        rule=False,
        footer_row=("Total", "1.23"),
    )
    assert footer_no_rule.splitlines() == [
        "ColA   Val",
        "",
        "x      1.23",
        "Total  1.23",
    ]


def test_print_rmsd_report_precomputed(capsys: pytest.CaptureFixture[str]) -> None:
    assert print_rmsd_report({"overall_heavy_rmsd": 0.0}) is False
    assert capsys.readouterr().out == ""

    shown = print_rmsd_report({"ca_rmsd": 0.25, "overall_heavy_rmsd": 0.42})
    assert shown is True
    out = capsys.readouterr().out
    assert "r.m.s.d. to input (Å):" in out
    assert "> Protein Cα (aligned)" in out
    assert ": 0.250" in out
    assert "> Overall complex heavy : 0.420" in out


@pytest.mark.openmm
def test_fail_fast_quench_iter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from prep.solvate import solvate_fixed_pose

    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    with pytest.raises(ValueError, match="--quench-iter must be >= -1"):
        solvate_fixed_pose(str(dummy_pdb), quench_iterations=-2)

    mod = _load_script_module("process")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-process", str(dummy_pdb), "--quench-iter", "-2"])
    with pytest.raises(ValueError, match="--quench-iter must be >= -1"):
        mod.main()


@pytest.mark.pyrosetta
def test_fail_fast_min_ddg_score_and_mutate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("pyrosetta")
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    score_mod = _load_script_module("score")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-score", str(dummy_pdb), "--min-ddg", "-0.1"])
    with pytest.raises(ValueError, match="--min-ddg must be >= 0"):
        score_mod.main()

    mutate_mod = _load_script_module("mutate")
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--min-ddg", "-0.5"],
    )
    with pytest.raises(ValueError, match="--min-ddg must be >= 0"):
        mutate_mod.main()


@pytest.mark.pyrosetta
def test_fail_fast_tether_stddev_dock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("pyrosetta")
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    dock_mod = _load_script_module("dock")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-dock", str(dummy_pdb), "--tether-stddev", "0"])
    with pytest.raises(ValueError, match="--tether-stddev must be > 0"):
        dock_mod.main()

    with pytest.raises(ValueError, match="--tether-stddev must be > 0"):
        dock_mod.define_protocol(
            SimpleNamespace(), group_a=["A"], group_b=["B"], tether_stddev=-1.0
        )


@pytest.mark.pyrosetta
def test_disulfide_subpose_and_quiet_score(tmp_path: Path) -> None:
    import math
    import subprocess

    pyrosetta = pytest.importorskip("pyrosetta")
    from pyrosetta.rosetta.core.scoring import dslf_fa13
    from pyrosetta.rosetta.utility import vector1_std_pair_unsigned_long_unsigned_long_t

    from engine.operations import extract_subpose_by_chains, extract_subpose_by_residues
    from engine.prepare import init_pyrosetta, prepare_pose
    from engine.scoring import compute_dock_metrics, score_pose_dry

    init_pyrosetta(verbose=False)

    # Build a 2-chain complex (chains E and I) with a disulfide bond involving residue 1
    pose = pyrosetta.pose_from_sequence("CAAAAC/AAAAAA")
    pdb_info = pose.pdb_info()
    for r in range(1, 7):
        pdb_info.set_resinfo(r, "E", r, " ")
    for r in range(7, 13):
        pdb_info.set_resinfo(r, "I", r - 6, " ")
    pdb_info.obsolete(False)

    # Bring CYS E:1 and CYS E:6 SG atoms to ~2.03 A by translating CYS E:6's residue coordinates
    # onto a disulfide-compatible geometry via fix_disulfides + a short torsion minimization.
    pairs = vector1_std_pair_unsigned_long_unsigned_long_t()
    pairs.append((1, 6))
    pose.conformation().fix_disulfides(pairs)
    sfxn = pyrosetta.rosetta.core.scoring.ScoreFunctionFactory.create_score_function("ref2015_cart")
    mm = pyrosetta.MoveMap()
    mm.set_bb(True)
    mm.set_chi(True)
    min_mover = pyrosetta.rosetta.protocols.minimization_packing.MinMover(
        mm, sfxn, "lbfgs_armijo_nonmonotone", 1e-2, True
    )
    min_mover.max_iter(40)
    min_mover.apply(pose)

    # Dump to PDB and append HOH waters (including one sharing chain E and one on chain W)
    pdb_path = tmp_path / "disulf_complex.pdb"
    pose.dump_pdb(str(pdb_path))
    sg_xyz = pose.residue(1).xyz("SG")
    wat_lines = [
        f"HETATM 9001  O   HOH E 901    {sg_xyz.x + 3.0:8.3f}{sg_xyz.y:8.3f}{sg_xyz.z:8.3f}  1.00 20.00           O  \n",
        f"HETATM 9002  O   HOH W 902    {sg_xyz.x - 3.0:8.3f}{sg_xyz.y:8.3f}{sg_xyz.z:8.3f}  1.00 20.00           O  \n",
    ]
    raw_lines = pdb_path.read_text(encoding="utf-8").splitlines(keepends=True)
    body = [ln for ln in raw_lines if not ln.startswith("END")]
    pdb_path.write_text("".join(body + wat_lines + ["END\n"]), encoding="utf-8")

    # 1. prepare_pose + dry scoring + compute_dock_metrics (both dry and hydrated) must not crash
    prepared = prepare_pose(str(pdb_path), waters="all", verbose=False)
    assert prepared.pose.residue(1).has_variant_type(
        pyrosetta.rosetta.core.chemical.VariantType.DISULFIDE
    )

    total_dry, dry_pose, sfxn_clean = score_pose_dry(prepared.pose, include_waters=False)
    assert math.isfinite(total_dry)
    assert math.isfinite(float(dry_pose.energies().total_energies()[dslf_fa13]))

    init_sub = extract_subpose_by_chains(prepared.initial, ["E", "I"], exclude_waters=True)
    metrics_dry = compute_dock_metrics(
        prepared.pose,
        init_sub,
        ["E"],
        ["I"],
        sfxn_clean,
        include_waters=False,
    )
    assert math.isfinite(metrics_dry["total_score"])
    assert math.isfinite(metrics_dry["interface_energy"])

    metrics_wet = compute_dock_metrics(
        prepared.pose,
        init_sub,
        ["E"],
        ["I"],
        sfxn_clean,
        include_waters=True,
    )
    assert math.isfinite(metrics_wet["total_score"])

    # 2. Orphaned single-partner slice (residue 1 without partner 6) also scores cleanly
    orphaned = extract_subpose_by_residues(prepared.pose, [1, 2, 3])
    assert math.isfinite(float(sfxn(orphaned)))

    # 3. 2fast2relax-score --interface --quiet emits 0 stdout bytes on a disulfide complex
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "protocols.score",
            str(pdb_path),
            "--interface",
            "--group-a",
            "E",
            "--group-b",
            "I",
            "--quiet",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "", f"Expected empty stdout under --quiet, got:\n{proc.stdout!r}"


def _import_engine_module(monkeypatch: pytest.MonkeyPatch, mod_name: str):
    """Import an engine/protocol module, installing minimal pyrosetta stubs when absent."""
    import types

    try:
        importlib.import_module("pyrosetta")
        return importlib.import_module(mod_name), None
    except ImportError:
        pass

    saved_mods = {name for name in sys.modules if name.startswith(("engine.", "protocols."))}
    engine_pkg = sys.modules.get("engine")
    saved_engine_attrs = set(engine_pkg.__dict__) if engine_pkg is not None else set()
    placeholder = type("_Placeholder", (), {})

    class _StubModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return placeholder

    fake_pyrosetta = _StubModule("pyrosetta")
    fake_rosetta = _StubModule("pyrosetta.rosetta")
    fake_pyrosetta.rosetta = fake_rosetta  # type: ignore[attr-defined]
    submodules = (
        "pyrosetta.rosetta.core",
        "pyrosetta.rosetta.core.chemical",
        "pyrosetta.rosetta.core.conformation",
        "pyrosetta.rosetta.core.id",
        "pyrosetta.rosetta.core.kinematics",
        "pyrosetta.rosetta.core.pack",
        "pyrosetta.rosetta.core.pack.task",
        "pyrosetta.rosetta.core.pack.task.operation",
        "pyrosetta.rosetta.core.pose",
        "pyrosetta.rosetta.core.scoring",
        "pyrosetta.rosetta.core.scoring.constraints",
        "pyrosetta.rosetta.core.scoring.func",
        "pyrosetta.rosetta.protocols",
        "pyrosetta.rosetta.protocols.analysis",
        "pyrosetta.rosetta.protocols.minimization_packing",
        "pyrosetta.rosetta.protocols.moves",
        "pyrosetta.rosetta.protocols.rigid",
        "pyrosetta.rosetta.protocols.simple_moves",
        "pyrosetta.rosetta.utility",
        "pyrosetta.rosetta.numeric",
    )
    stub_names = ("pyrosetta", "pyrosetta.rosetta", *submodules)
    ctx = monkeypatch.context()
    mp = ctx.__enter__()
    mp.setitem(sys.modules, "pyrosetta", fake_pyrosetta)
    mp.setitem(sys.modules, "pyrosetta.rosetta", fake_rosetta)
    for sub in submodules:
        mp.setitem(sys.modules, sub, _StubModule(sub))

    def _cleanup() -> None:
        ctx.__exit__(None, None, None)
        for name in stub_names:
            sys.modules.pop(name, None)
        for name in list(sys.modules):
            if name.startswith(("engine.", "protocols.")) and name not in saved_mods:
                sys.modules.pop(name, None)
        if engine_pkg is not None:
            for attr in list(engine_pkg.__dict__):
                if attr not in saved_engine_attrs:
                    engine_pkg.__dict__.pop(attr, None)

    return importlib.import_module(mod_name), _cleanup


def test_resolve_interface_chains_rejects_overlap_and_deduplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops_mod, cleanup = _import_engine_module(monkeypatch, "engine.operations")
    try:
        chains = ["A", "B", "C"]
        pose = SimpleNamespace(
            chain_begin=lambda idx: idx,
            residue=lambda _idx: SimpleNamespace(
                is_virtual_residue=lambda: False,
                is_water=lambda: False,
                name3=lambda: "ALA",
            ),
        )

        # Deduplicates while preserving order
        assert ops_mod.resolve_interface_chains(pose, chains, ["B", "A", "B"], ["C", "C"]) == (
            ["B", "A"],
            ["C"],
        )

        # Rejects identical or partially overlapping partner chains
        with pytest.raises(ValueError, match="both --group-a and --group-b"):
            ops_mod.resolve_interface_chains(pose, chains, ["A"], ["A"])
        with pytest.raises(ValueError, match="both --group-a and --group-b"):
            ops_mod.resolve_interface_chains(pose, chains, ["A", "B"], ["B", "C"])
        with pytest.raises(ValueError, match="both --group-a and --group-b"):
            ops_mod.resolve_interface_chains(pose, chains, "A", "A")
    finally:
        if cleanup is not None:
            cleanup()


def test_add_basepair_constraints_respects_ref_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import math

    cstr_mod, cleanup = _import_engine_module(monkeypatch, "engine.constraints")
    try:

        class _Vec3:
            def __init__(self, x: float, y: float, z: float) -> None:
                self.x = x
                self.y = y
                self.z = z

            def __sub__(self, other: _Vec3) -> _Vec3:
                return _Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

            def norm(self) -> float:
                return math.sqrt(self.x**2 + self.y**2 + self.z**2)

        def _make_nuc_res(name3: str, is_purine: bool, coords: dict[str, _Vec3]) -> SimpleNamespace:
            atom_names = list(coords)
            return SimpleNamespace(
                name3=lambda: name3,
                is_DNA=lambda: True,
                is_RNA=lambda: False,
                is_purine=lambda: is_purine,
                has=lambda a: a in coords,
                atom_index=lambda a: atom_names.index(a) + 1,
                xyz=lambda a: coords[a],
            )

        def _make_dna_pose(hbond_d1: float, hbond_d2: float, dihed_tag: float) -> SimpleNamespace:
            res1 = _make_nuc_res(
                "DA",
                True,
                {
                    "N6": _Vec3(0.0, 0.0, 0.0),
                    "N1": _Vec3(0.0, 2.0, 0.0),
                    "N9": _Vec3(0.0, 0.0, dihed_tag),
                    "C8": _Vec3(1.0, 0.0, 0.0),
                },
            )
            res2 = _make_nuc_res(
                "DT",
                False,
                {
                    "O4": _Vec3(hbond_d1, 0.0, 0.0),
                    "N3": _Vec3(hbond_d2, 2.0, 0.0),
                    "N1": _Vec3(2.0, 0.0, 0.0),
                    "C6": _Vec3(3.0, 0.0, 0.0),
                },
            )
            residues = {1: res1, 2: res2}
            pdb_info = SimpleNamespace(chain=lambda idx: "A" if idx == 1 else "B")
            added: list[tuple] = []
            return SimpleNamespace(
                total_residue=lambda: 2,
                residue=lambda idx: residues[idx],
                pdb_info=lambda: pdb_info,
                update_residue_neighbors=lambda: None,
                add_constraint=added.append,
                _added=added,
            )

        ref_pose = _make_dna_pose(2.90, 2.85, dihed_tag=10.0)
        drifted_pose = _make_dna_pose(4.50, 4.60, dihed_tag=170.0)

        monkeypatch.setattr(cstr_mod, "AtomID", lambda a, r: ("AtomID", a, r))
        monkeypatch.setattr(
            cstr_mod, "FlatHarmonicFunc", lambda center, sd, tol: ("FlatHarmonic", center, sd, tol)
        )
        monkeypatch.setattr(
            cstr_mod, "AtomPairConstraint", lambda a1, a2, fn: ("AtomPair", a1, a2, fn)
        )
        monkeypatch.setattr(
            cstr_mod, "CircularHarmonicFunc", lambda target, sd: ("CircularHarmonic", target, sd)
        )
        monkeypatch.setattr(
            cstr_mod,
            "DihedralConstraint",
            lambda a1, a2, a3, a4, fn: ("Dihedral", a1, a2, a3, a4, fn),
        )
        monkeypatch.setattr(
            cstr_mod,
            "rosetta",
            SimpleNamespace(
                numeric=SimpleNamespace(dihedral_degrees=lambda p1, _p2, _p3, _p4: p1.z)
            ),
        )

        hb_n, cop_n = cstr_mod.add_basepair_constraints(
            drifted_pose, ref_pose=ref_pose, verbose=False
        )
        assert (hb_n, cop_n) == (2, 1)
        assert len(ref_pose._added) == 0
        assert len(drifted_pose._added) == 3

        hbond_centers = [c[3][1] for c in drifted_pose._added if c[0] == "AtomPair"]
        assert hbond_centers == pytest.approx([2.90, 2.85])

        dihed_targets = [c[5][1] for c in drifted_pose._added if c[0] == "Dihedral"]
        assert dihed_targets == pytest.approx([0.0])
    finally:
        if cleanup is not None:
            cleanup()


def test_fail_fast_cli_mutate_dock_dissociate_before_pyrosetta_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    def _boom(*_a, **_kw):
        raise AssertionError("run_batch_cli should not be reached on invalid CLI flags")

    # 1. protocols.mutate fail-fast checks
    mutate_mod, cleanup = _import_engine_module(monkeypatch, "protocols.mutate")
    try:
        monkeypatch.setattr(mutate_mod, "run_batch_cli", _boom)
        cases_mutate = [
            (["2fast2relax-mutate", str(dummy_pdb)], "at least one of --mutate or --saturate"),
            (
                ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--shell-cutoff", "0"],
                "--shell-cutoff must be > 0",
            ),
            (
                [
                    "2fast2relax-mutate",
                    str(dummy_pdb),
                    "--mutate",
                    "A10G",
                    "--mobile-residues",
                    "A10",
                ],
                "--mobile-residues and --fixed-residues require --relax",
            ),
            (
                [
                    "2fast2relax-mutate",
                    str(dummy_pdb),
                    "--mutate",
                    "A10G",
                    "--fixed-residues",
                    "A10",
                ],
                "--mobile-residues and --fixed-residues require --relax",
            ),
            (
                [
                    "2fast2relax-mutate",
                    str(dummy_pdb),
                    "--mutate",
                    "A10G",
                    "--reference",
                    "initial",
                ],
                "--reference requires --relax",
            ),
            (
                ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--mode", "minimize"],
                "require --relax local or --relax full",
            ),
            (
                ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--mode", "torsion"],
                "require --relax local or --relax full",
            ),
            (
                ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--mode", "cartesian"],
                "require --relax local or --relax full",
            ),
            (
                ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--dof", "backbone"],
                "require --relax local or --relax full",
            ),
        ]
        for argv, pattern in cases_mutate:
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(ValueError, match=pattern):
                mutate_mod.main()
    finally:
        if cleanup is not None:
            cleanup()

    # 2. protocols.dock fail-fast checks
    dock_mod, cleanup = _import_engine_module(monkeypatch, "protocols.dock")
    try:
        monkeypatch.setattr(dock_mod, "run_batch_cli", _boom)
        cases_dock = [
            (
                ["2fast2relax-dock", str(dummy_pdb), "--shell-cutoff", "0"],
                "--shell-cutoff must be > 0",
            ),
            (
                ["2fast2relax-dock", str(dummy_pdb), "--tether", "A10", "--relax", "full"],
                "--relax full is only supported",
            ),
            (
                ["2fast2relax-dock", str(dummy_pdb), "--tether", "A10", "--mode", "cartesian"],
                "--mode cartesian cannot be combined with --tether",
            ),
            (
                ["2fast2relax-dock", str(dummy_pdb), "--tether", "A10", "--mode", "pack"],
                "--mode pack cannot be combined with --tether",
            ),
            (
                ["2fast2relax-dock", str(dummy_pdb), "--tether", "A10", "--dof", "sidechain"],
                "--dof sidechain cannot be combined with --tether",
            ),
        ]
        for argv, pattern in cases_dock:
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(ValueError, match=pattern):
                dock_mod.main()
    finally:
        if cleanup is not None:
            cleanup()

    # 3. protocols.dissociate fail-fast checks (--separation vs scaled --distances, --shell-cutoff)
    diss_mod, cleanup = _import_engine_module(monkeypatch, "protocols.dissociate")
    try:
        monkeypatch.setattr(diss_mod, "run_batch_cli", _boom)
        cases_diss = [
            (
                ["2fast2relax-dissociate", str(dummy_pdb), "--shell-cutoff", "0"],
                "--shell-cutoff must be > 0",
            ),
            (
                [
                    "2fast2relax-dissociate",
                    str(dummy_pdb),
                    "--distances",
                    "5",
                    "10",
                    "--distance-scale",
                    "2",
                    "--separation",
                    "20",
                ],
                "--separation .* must be strictly greater than max scaled --distances",
            ),
            (
                [
                    "2fast2relax-dissociate",
                    str(dummy_pdb),
                    "--distances",
                    "5",
                    "15",
                    "--separation",
                    "10",
                ],
                "--separation .* must be strictly greater than max scaled --distances",
            ),
        ]
        for argv, pattern in cases_diss:
            monkeypatch.setattr(sys, "argv", argv)
            with pytest.raises(ValueError, match=pattern):
                diss_mod.main()
    finally:
        if cleanup is not None:
            cleanup()


def test_negative_jitter_rejected_in_python_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_prepared = SimpleNamespace(pose=SimpleNamespace(), chain_ids=["A", "B"])
    for mod_name in ("protocols.sample", "protocols.dissociate", "protocols.dock"):
        mod, cleanup = _import_engine_module(monkeypatch, mod_name)
        try:
            monkeypatch.setattr(mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
            with pytest.raises(ValueError, match="translation_jitter must be >= 0"):
                mod.define_protocol(
                    fake_prepared, group_a=["A"], group_b=["B"], translation_jitter=-0.5
                )
            with pytest.raises(ValueError, match="rotation_jitter must be >= 0"):
                mod.define_protocol(
                    fake_prepared, group_a=["A"], group_b=["B"], rotation_jitter=-1.0
                )
        finally:
            if cleanup is not None:
                cleanup()
