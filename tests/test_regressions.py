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
    from setup.reformat import WATER_RESIDUES as REFORMAT_WATER_RESIDUES

    assert ROSETTA_WATER_RESIDUES <= REFORMAT_WATER_RESIDUES
    assert {"TIP3", "T3P", "SOL", "SPC", "DOD", "H2O"} <= REFORMAT_WATER_RESIDUES


@pytest.mark.pyrosetta
def test_digit_chain_123_ambiguity_fixed() -> None:
    pytest.importorskip("pyrosetta")
    from engine import (
        pdb_labels_to_indices,
        resolve_site_token,
    )
    from engine.primitives import _parse_site_fields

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
    assert out.startswith("r.m.s.d. to input (Å):\n\n> Protein Cα (aligned)")
    assert ": 0.250" in out
    assert "> Overall complex heavy : 0.420" in out


@pytest.mark.openmm
def test_fail_fast_quench_iter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    from setup.solvate import solvate_fixed_pose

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
    with pytest.raises(ValueError, match=r"--min-ddg must be (?:a finite number )?>= 0"):
        score_mod.main()

    mutate_mod = _load_script_module("mutate")
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-mutate", str(dummy_pdb), "--mutate", "A10G", "--min-ddg", "-0.5"],
    )
    with pytest.raises(ValueError, match=r"--min-ddg must be (?:a finite number )?>= 0"):
        mutate_mod.main()


@pytest.mark.pyrosetta
def test_fail_fast_tether_stddev_dock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("pyrosetta")
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    dock_mod = _load_script_module("dock")
    monkeypatch.setattr(sys, "argv", ["2fast2relax-dock", str(dummy_pdb), "--tether-stddev", "0"])
    with pytest.raises(ValueError, match=r"--tether-stddev must be (?:a finite number )?> 0"):
        dock_mod.main()

    with pytest.raises(ValueError, match=r"--tether-stddev must be (?:a finite number )?> 0"):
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

    init_pyrosetta()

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


def test_resolve_interface_chains_rejects_overlap_and_deduplicates(
    import_with_pyrosetta_stub,
) -> None:
    ops_mod = import_with_pyrosetta_stub("engine.operations")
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


def test_add_basepair_constraints_respects_ref_pose(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import math

    cstr_mod = import_with_pyrosetta_stub("engine.constraints")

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
    monkeypatch.setattr(cstr_mod, "AtomPairConstraint", lambda a1, a2, fn: ("AtomPair", a1, a2, fn))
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
        SimpleNamespace(numeric=SimpleNamespace(dihedral_degrees=lambda p1, _p2, _p3, _p4: p1.z)),
    )

    hb_n, cop_n = cstr_mod.add_basepair_constraints(drifted_pose, ref_pose=ref_pose, verbose=False)
    assert (hb_n, cop_n) == (2, 1)
    assert len(ref_pose._added) == 0
    assert len(drifted_pose._added) == 3

    hbond_centers = [c[3][1] for c in drifted_pose._added if c[0] == "AtomPair"]
    assert hbond_centers == pytest.approx([2.90, 2.85])

    dihed_targets = [c[5][1] for c in drifted_pose._added if c[0] == "Dihedral"]
    assert dihed_targets == pytest.approx([0.0])


def test_fail_fast_cli_mutate_dock_dissociate_before_pyrosetta_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    import_with_pyrosetta_stub,
) -> None:
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    def _boom(*_a, **_kw):
        raise AssertionError("run_batch_cli should not be reached on invalid CLI flags")

    # 1. protocols.mutate fail-fast checks
    mutate_mod = import_with_pyrosetta_stub("protocols.mutate")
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

    # 2. protocols.dock fail-fast checks
    dock_mod = import_with_pyrosetta_stub("protocols.dock")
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

    # 3. protocols.dissociate fail-fast checks (--separation vs scaled --distances, --shell-cutoff)
    diss_mod = import_with_pyrosetta_stub("protocols.dissociate")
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


def test_negative_jitter_rejected_in_python_apis(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    fake_prepared = SimpleNamespace(pose=SimpleNamespace(), chain_ids=["A", "B"])
    for mod_name in ("protocols.sample", "protocols.dissociate", "protocols.dock"):
        mod = import_with_pyrosetta_stub(mod_name)
        monkeypatch.setattr(mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
        with pytest.raises(ValueError, match="translation_jitter must be >= 0"):
            mod.define_protocol(
                fake_prepared, group_a=["A"], group_b=["B"], translation_jitter=-0.5
            )
        with pytest.raises(ValueError, match="rotation_jitter must be >= 0"):
            mod.define_protocol(fake_prepared, group_a=["A"], group_b=["B"], rotation_jitter=-1.0)


def test_sanitize_rosetta_cif_lines(tmp_path: Path, import_with_pyrosetta_stub) -> None:
    struct_mod = import_with_pyrosetta_stub("engine.structures")
    sanitize = struct_mod._sanitize_rosetta_cif_lines

    # 1. Key-value zeroed _cell.* + _symmetry.* + _space_group.* -> stripped, preserving comments & _atom_site
    kv_zero_cif = [
        "data_8AF0\n",
        "# Keep this comment\n",
        "_cell.entry_id 8AF0\n",
        "_cell.length_a 0.000\n",
        "_cell.length_b 0.000\n",
        "_cell.length_c 0.000\n",
        "_cell.angle_alpha 0.000\n",
        "_cell.angle_beta 0.000\n",
        "_cell.angle_gamma 0.000\n",
        "#\n",
        "_symmetry.entry_id 8AF0\n",
        "_symmetry.space_group_name_H-M 'P 1'\n",
        "_space_group.name_H-M_alt 'P 1'\n",
        "#\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "_atom_site.label_atom_id\n",
        "ATOM O5'\n",
    ]
    cleaned_kv = sanitize(kv_zero_cif)
    joined_kv = "".join(cleaned_kv)
    assert "_cell." not in joined_kv
    assert "_symmetry." not in joined_kv
    assert "_space_group." not in joined_kv
    assert "# Keep this comment\n" in cleaned_kv
    assert "ATOM O5'\n" in cleaned_kv

    # 2. Tabular loop_ negative/missing _cell.* + _symmetry.* -> stripped, preserving _atom_site
    loop_bad_cif = [
        "data_8AF0\n",
        "loop_\n",
        "_cell.entry_id\n",
        "_cell.length_a\n",
        "_cell.length_b\n",
        "_cell.length_c\n",
        "_cell.angle_alpha\n",
        "_cell.angle_beta\n",
        "_cell.angle_gamma\n",
        "8AF0 50.0 -1.0 60.0 90.0 90.0 90.0\n",
        "#\n",
        "loop_\n",
        "_symmetry.entry_id\n",
        "_symmetry.space_group_name_H-M\n",
        "8AF0 'P 1'\n",
        "#\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "ATOM\n",
    ]
    cleaned_loop = sanitize(loop_bad_cif)
    joined_loop = "".join(cleaned_loop)
    assert "_cell." not in joined_loop
    assert "_symmetry." not in joined_loop
    assert "_atom_site.group_PDB\n" in cleaned_loop
    assert "ATOM\n" in cleaned_loop

    # 3. Valid positive _cell.* + _symmetry.* -> preserved unchanged (both key-value and loop_)
    valid_kv_cif = [
        "data_1ATP\n",
        "_cell.length_a 55.100\n",
        "_cell.length_b 65.200\n",
        "_cell.length_c 75.300\n",
        "_cell.angle_alpha 90.000\n",
        "_cell.angle_beta 90.000\n",
        "_cell.angle_gamma 90.000\n",
        "_symmetry.space_group_name_H-M 'P 21 21 21'\n",
        "loop_\n",
        "_atom_site.group_PDB\n",
        "ATOM\n",
    ]
    assert sanitize(valid_kv_cif) == valid_kv_cif

    valid_loop_cif = [
        "data_1ATP\n",
        "loop_\n",
        "_cell.length_a\n",
        "_cell.length_b\n",
        "_cell.length_c\n",
        "_cell.angle_alpha\n",
        "_cell.angle_beta\n",
        "_cell.angle_gamma\n",
        "55.1 65.2 75.3 90.0 90.0 90.0\n",
        "loop_\n",
        "_symmetry.space_group_name_H-M\n",
        "'P 21 21 21'\n",
    ]
    assert sanitize(valid_loop_cif) == valid_loop_cif

    # 4. dump_final_pose always sanitizes Rosetta-written .cif even without REMARK 3 lines
    out_cif = tmp_path / "out.cif"

    class _FakePose:
        def clone(self):
            return self

        def total_residue(self) -> int:
            return 0

        def dump_cif(self, path: str) -> None:
            Path(path).write_text("".join(kv_zero_cif), encoding="utf-8")

    struct_mod.dump_final_pose(_FakePose(), str(out_cif), verbose=False)
    dumped_text = out_cif.read_text(encoding="utf-8")
    assert "_cell." not in dumped_text
    assert "_symmetry." not in dumped_text
    assert "ATOM O5'\n" in dumped_text


@pytest.mark.pyrosetta
def test_apply_point_mutations_preserves_terminus_variants() -> None:
    pyrosetta = pytest.importorskip("pyrosetta")
    from pyrosetta.rosetta.core.chemical import VariantType

    from engine.mutagenesis import apply_point_mutations
    from engine.prepare import init_pyrosetta
    from engine.scoring import create_base_scorefunctions

    init_pyrosetta()
    pose = pyrosetta.pose_from_sequence("CGTPQ")
    sfxn_t, _ = create_base_scorefunctions("ref2015_cart")

    assert pose.residue(1).type().has_variant_type(VariantType.LOWER_TERMINUS_VARIANT)
    assert pose.residue(5).type().has_variant_type(VariantType.UPPER_TERMINUS_VARIANT)

    apply_point_mutations(pose, [(1, "A"), (5, "A")], sfxn_t, pack_mutated=False)

    assert pose.residue(1).name3().strip() == "ALA"
    assert pose.residue(1).type().has_variant_type(VariantType.LOWER_TERMINUS_VARIANT)
    assert pose.residue(5).name3().strip() == "ALA"
    assert pose.residue(5).type().has_variant_type(VariantType.UPPER_TERMINUS_VARIANT)
    assert pose.residue(5).has("OXT")


def test_dock_and_score_fail_fast_audit_hardening(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    import_with_pyrosetta_stub,
) -> None:
    dummy_pdb = tmp_path / "in.pdb"
    dummy_pdb.write_text("END\n", encoding="utf-8")

    def _boom(*_a, **_kw):
        raise AssertionError("run_batch_cli should not be reached on invalid CLI flags")

    dock_mod = import_with_pyrosetta_stub("protocols.dock")
    monkeypatch.setattr(dock_mod, "run_batch_cli", _boom)
    for argv, pattern in (
        (
            ["2fast2relax-dock", str(dummy_pdb), "--tether", "A10", "--tether-offset", "0"],
            "--tether-offset",
        ),
        (
            ["2fast2relax-dock", str(dummy_pdb), "--tether-offset", "5"],
            "--tether-offset requires --tether",
        ),
        (
            ["2fast2relax-dock", str(dummy_pdb), "--stage2-mobile-jump"],
            "--stage2-mobile-jump requires --tether",
        ),
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match=pattern):
            dock_mod.main()

    score_mod = import_with_pyrosetta_stub("protocols.score")
    monkeypatch.setattr(score_mod, "run_batch_cli", _boom)
    missing_mut = tmp_path / "missing_mut.pdb"
    monkeypatch.setattr(
        sys, "argv", ["2fast2relax-score", str(dummy_pdb), "--ddg", str(missing_mut)]
    )
    with pytest.raises(FileNotFoundError, match="Mutant structure not found"):
        score_mod.main()


def test_dump_final_pose_rejects_gz_output(
    tmp_path: Path,
    import_with_pyrosetta_stub,
) -> None:
    struct_mod = import_with_pyrosetta_stub("engine.structures")
    for name in ("out.pdb.gz", "out.cif.gz"):
        with pytest.raises(ValueError, match=r"\.gz"):
            struct_mod.dump_final_pose(SimpleNamespace(), str(tmp_path / name), verbose=False)


def test_add_constraints_calls_coordinate_fallback_when_initial_current_none(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    cstr_mod = import_with_pyrosetta_stub("engine.constraints")
    called: list[dict] = []

    def _fake_coord(*_args, **kwargs) -> int:
        called.append(kwargs)
        return 7

    monkeypatch.setattr(cstr_mod, "add_coordinate_constraints", _fake_coord)
    fake_pose = SimpleNamespace(remove_constraints=lambda: None, total_residue=lambda: 0)
    counts = cstr_mod.add_constraints(
        fake_pose,
        {},
        ("AtomID", 1, 1),
        initial=None,
        current=None,
        add_coordinate=True,
        coordinate_scale=1.0,
        add_interface=False,
        add_metal=False,
        add_basepair=False,
        add_chromophore=False,
        verbose=False,
    )
    assert len(called) == 1
    assert called[0]["initial"] is None
    assert called[0]["current"] is None
    assert counts["coord"] == 7


def test_resolve_colliding_params_uses_managed_temp_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import os
    import tempfile

    prep_mod = import_with_pyrosetta_stub("engine.prepare")
    src = tmp_path / "lig.params"
    src.write_text("NAME LIG\nIO_STRING LIG Z\n", encoding="utf-8")
    monkeypatch.setattr(prep_mod, "_find_builtin_fa_standard_names", lambda _names: {"LIG"})

    resolved = prep_mod._resolve_colliding_params([str(src)])
    assert len(resolved) == 1
    out_path = Path(resolved[0])
    assert out_path.is_file()
    assert out_path.parent != Path(tempfile.gettempdir())
    assert out_path.parent.name.startswith("2fast2relax_params_")
    assert os.path.samefile(out_path.parent, prep_mod._get_tmp_params_dir())
    assert "NAME LIG_EXT\n" in out_path.read_text(encoding="utf-8")


def test_cyzpatch_missing_pyrosetta_clean_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import builtins
    import importlib.util

    from protocols import patch as cyzpatch

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    monkeypatch.delenv("PYROSETTA_DATABASE", raising=False)
    monkeypatch.delitem(sys.modules, "pyrosetta", raising=False)

    real_import = builtins.__import__

    def _block_pyrosetta(name, *args, **kwargs):
        if name == "pyrosetta":
            raise ModuleNotFoundError("No module named 'pyrosetta'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pyrosetta)

    with pytest.raises(RuntimeError, match="PyRosetta is not installed"):
        cyzpatch.get_cyz_params_path()

    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction", "--check"])
    with pytest.raises(SystemExit) as exc:
        cyzpatch.main()
    assert exc.value.code == 1
    assert "PyRosetta is not installed" in capsys.readouterr().err


@pytest.mark.openmm
def test_solvate_fixed_pose_fail_fast_validation(tmp_path: Path) -> None:
    pytest.importorskip("openmm")
    from setup.solvate import solvate_fixed_pose

    dummy_in = tmp_path / "in.pdb"
    dummy_in.write_text("END\n", encoding="utf-8")
    dummy_out = str(tmp_path / "out.pdb")

    with pytest.raises(ValueError, match=r"\.gz"):
        solvate_fixed_pose(str(dummy_in), str(tmp_path / "out.pdb.gz"), verbose=False)
    for bad_chain in ("WW", "!", ""):
        with pytest.raises(ValueError, match="--water-chain"):
            solvate_fixed_pose(
                str(dummy_in), dummy_out, water_chain_override=bad_chain, verbose=False
            )
    with pytest.raises(ValueError, match="--ionic-strength"):
        solvate_fixed_pose(str(dummy_in), dummy_out, ionic_strength_molar=-0.1, verbose=False)
    with pytest.raises(ValueError, match="--steps"):
        solvate_fixed_pose(str(dummy_in), dummy_out, equilibration_steps=-1, verbose=False)
    for kw, flag in (
        ({"padding_nm": float("nan")}, "--padding"),
        ({"shell_nm": float("nan")}, "--solvent-shell"),
        ({"timestep_fs": float("nan")}, "--timestep-fs"),
    ):
        with pytest.raises(ValueError, match=rf"{flag}.*finite"):
            solvate_fixed_pose(str(dummy_in), dummy_out, verbose=False, **kw)


def test_aligned_interface_rmsd_by_pdb_key_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import math

    scoring_mod = import_with_pyrosetta_stub("engine.scoring")
    monkeypatch.setattr(scoring_mod, "is_chromophore", lambda _r: False)
    monkeypatch.setattr(scoring_mod, "is_water", lambda r: getattr(r, "_is_water", False))
    monkeypatch.setattr(scoring_mod, "residue_pdb_key", lambda _p, idx: ("A", idx, ""))

    class _Vec:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _Res:
        def __init__(
            self,
            atoms: dict[str, tuple[float, float, float]],
            *,
            protein: bool = False,
            dna: bool = False,
            rna: bool = False,
            virtual: bool = False,
            water: bool = False,
        ) -> None:
            self._atoms = atoms
            self._names = list(atoms.keys())
            self._protein = protein
            self._dna = dna
            self._rna = rna
            self._virtual = virtual
            self._is_water = water

        def is_protein(self) -> bool:
            return self._protein

        def is_DNA(self) -> bool:
            return self._dna

        def is_RNA(self) -> bool:
            return self._rna

        def is_virtual_residue(self) -> bool:
            return self._virtual

        def has(self, name: str) -> bool:
            return name in self._atoms

        def nheavyatoms(self) -> int:
            return len(self._names)

        def atom_name(self, idx: int) -> str:
            return self._names[idx - 1]

        def xyz(self, key: str | int) -> _Vec:
            name = self._names[key - 1] if isinstance(key, int) else key
            return _Vec(*self._atoms[name])

    class _Pose:
        def __init__(self, residues: list[_Res]) -> None:
            self._residues = residues

        def total_residue(self) -> int:
            return len(self._residues)

        def residue(self, idx: int) -> _Res:
            return self._residues[idx - 1]

    fn = scoring_mod._aligned_interface_rmsd_by_pdb_key

    # 1. Protein CA takes priority (rigid translation -> aligned RMSD == 0.0)
    ref_mix = _Pose(
        [
            _Res({"CA": (0.0, 0.0, 0.0)}, protein=True),
            _Res({"CA": (3.8, 0.0, 0.0)}, protein=True),
            _Res({"C4'": (0.0, 5.0, 0.0)}, dna=True),
            _Res({"C1": (0.0, 10.0, 0.0)}),
        ]
    )
    cur_mix = _Pose(
        [
            _Res({"CA": (10.0, 0.0, 0.0)}, protein=True),
            _Res({"CA": (13.8, 0.0, 0.0)}, protein=True),
            _Res({"C4'": (99.0, 99.0, 99.0)}, dna=True),
            _Res({"C1": (-50.0, 50.0, 0.0)}),
        ]
    )
    assert fn(ref_mix, cur_mix) == pytest.approx(0.0, abs=1e-6)

    # 2. Pure nucleic: uses C4' when present, P fallback when C4' absent
    ref_dna_c4 = _Pose(
        [
            _Res({"C4'": (0.0, 0.0, 0.0), "P": (0.0, 2.0, 0.0)}, dna=True),
            _Res({"C4'": (6.0, 0.0, 0.0), "P": (6.0, 2.0, 0.0)}, dna=True),
        ]
    )
    cur_dna_c4 = _Pose(
        [
            _Res({"C4'": (5.0, 1.0, 0.0), "P": (5.0, 3.0, 0.0)}, dna=True),
            _Res({"C4'": (11.0, 1.0, 0.0), "P": (11.0, 3.0, 0.0)}, dna=True),
        ]
    )
    val_c4 = fn(ref_dna_c4, cur_dna_c4)
    assert math.isfinite(val_c4)
    assert val_c4 == pytest.approx(0.0, abs=1e-6)

    ref_rna_p = _Pose(
        [
            _Res({"P": (0.0, 0.0, 0.0)}, rna=True),
            _Res({"P": (4.0, 0.0, 0.0)}, rna=True),
        ]
    )
    cur_rna_p = _Pose(
        [
            _Res({"P": (0.0, 0.0, 0.0)}, rna=True),
            _Res({"P": (6.0, 0.0, 0.0)}, rna=True),
        ]
    )
    val_p = fn(ref_rna_p, cur_rna_p)
    assert math.isfinite(val_p)
    assert val_p == pytest.approx(1.0, abs=1e-6)

    # 3. Pure ligand heavy atoms (ignores water/virtual)
    ref_lig = _Pose(
        [
            _Res({"C1": (0.0, 0.0, 0.0), "C2": (2.0, 0.0, 0.0)}),
            _Res({"O": (100.0, 0.0, 0.0)}, water=True),
            _Res({"V1": (200.0, 0.0, 0.0)}, virtual=True),
        ]
    )
    cur_lig = _Pose(
        [
            _Res({"C1": (0.0, 5.0, 0.0), "C2": (4.0, 5.0, 0.0)}),
            _Res({"O": (-100.0, 0.0, 0.0)}, water=True),
            _Res({"V1": (-200.0, 0.0, 0.0)}, virtual=True),
        ]
    )
    val_lig = fn(ref_lig, cur_lig)
    assert math.isfinite(val_lig)
    assert val_lig == pytest.approx(1.0, abs=1e-6)

    # 4. Empty/unmatched pose -> 0.0 (never nan)
    assert fn(_Pose([]), _Pose([])) == 0.0


@pytest.mark.pyrosetta
def test_compute_dock_metrics_non_protein_finite_rmsd(tmp_path: Path) -> None:
    import math

    pyrosetta = pytest.importorskip("pyrosetta")

    from core.nodes import build_mock_pdb
    from engine.prepare import init_pyrosetta
    from engine.scoring import compute_dock_metrics, create_base_scorefunctions

    init_pyrosetta()
    dna_pdb = tmp_path / "dna_wc.pdb"
    dna_pdb.write_text(build_mock_pdb(["dna_wc"]), encoding="utf-8")
    pose = pyrosetta.pose_from_pdb(str(dna_pdb))
    chains = sorted({pose.pdb_info().chain(i) for i in range(1, pose.total_residue() + 1)})
    assert len(chains) == 2
    sfxn, _ = create_base_scorefunctions("ref2015_cart")

    metrics = compute_dock_metrics(
        pose,
        pose.clone(),
        [chains[0]],
        [chains[1]],
        sfxn,
    )
    assert math.isfinite(metrics["rmsd"])
    assert metrics["rmsd"] >= 0.0


def test_get_mutation_wt_baseline_local_relax_cache_key_never_collides_with_default(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    mut_mod = import_with_pyrosetta_stub("engine.mutagenesis")

    calls: list[tuple] = []

    def _fake_local_relax(_prepared, _wt_pose, mut_indices, *, shell_residues=None, **_kw):
        calls.append((list(mut_indices), shell_residues))

    monkeypatch.setattr(mut_mod, "run_local_relax", _fake_local_relax)

    fake_prepared = SimpleNamespace(
        pose=SimpleNamespace(clone=lambda: SimpleNamespace(tag="wt_clone")),
        score_waters=False,
    )
    cache: dict[tuple, tuple] = {}

    mut_mod.get_mutation_wt_baseline(fake_prepared, cache, [10], shell_residues=None)
    assert ("default",) in cache
    assert len(calls) == 0

    mut_mod.get_mutation_wt_baseline(
        fake_prepared, cache, [10], shell_residues=None, local_relax=True
    )
    assert ("local_relax", frozenset({10}), None) in cache
    assert len(calls) == 1

    # Cache hit on second call with identical key
    mut_mod.get_mutation_wt_baseline(
        fake_prepared, cache, [10], shell_residues=None, local_relax=True
    )
    assert len(calls) == 1

    # Distinct shell_residues gets distinct key
    mut_mod.get_mutation_wt_baseline(
        fake_prepared, cache, [10], shell_residues={10, 11}, local_relax=True
    )
    assert ("local_relax", frozenset({10}), frozenset({10, 11})) in cache
    assert len(calls) == 2


def test_run_local_relax_forwards_interface_residues_dict_and_rejects_single_movemap(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    relax_mod = import_with_pyrosetta_stub("engine.relaxation")

    captured: dict = {}

    def _fake_run_constrained_relax(_prepared, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(relax_mod, "run_constrained_relax", _fake_run_constrained_relax)
    monkeypatch.setattr(relax_mod, "build_movemap", lambda **_kw: SimpleNamespace())
    monkeypatch.setattr(relax_mod, "select_jumps", lambda *_a, **_kw: set())

    fake_prepared = SimpleNamespace(
        virtual_root=5,
        chromophore_res_indices=set(),
        coordinating_res_indices=set(),
    )
    fake_pose = SimpleNamespace()
    iface_dict = {"interface_A_B": {"residues": [1, 2], "chains": ("A", "B")}}

    # Only one MoveMap without mut_indices -> ValueError
    with pytest.raises(ValueError, match="both movemap_torsion and movemap_cartesian"):
        relax_mod.run_local_relax(
            fake_prepared,
            fake_pose,
            mut_indices=None,
            movemap_torsion=SimpleNamespace(),
            movemap_cartesian=None,
        )

    # Mutation-shell branch forwards interface_residues_dict
    res_sets = {
        "all": {1, 2, 3},
        "virtual": set(),
        "water": set(),
        "metal": set(),
        "ligand": set(),
        "chromophore": set(),
    }
    shell = relax_mod.run_local_relax(
        fake_prepared,
        fake_pose,
        mut_indices=[1],
        shell_residues={1, 2},
        res_sets=res_sets,
        jump_map={},
        interface_residues_dict=iface_dict,
    )
    assert shell == {1, 2}
    assert captured["interface_residues_dict"] is iface_dict


def test_resolve_mobility_selection_rejects_nan_and_inf_shell_cutoff(
    import_with_pyrosetta_stub,
) -> None:
    ops_mod = import_with_pyrosetta_stub("engine.operations")
    fake_pose = SimpleNamespace()

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and > 0"):
            ops_mod.resolve_mobility_selection(fake_pose, relax_shell=bad)


def test_pdb_labels_to_indices_prefers_wt_hint_over_water_chain_and_warns_empty_range(
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    ops_mod = import_with_pyrosetta_stub("engine.operations")

    class _FakeRes:
        def __init__(self, name1: str, name3: str, *, water: bool = False) -> None:
            self._name1 = name1
            self._name3 = name3
            self._water = water

        def is_virtual_residue(self) -> bool:
            return False

        def is_water(self) -> bool:
            return self._water

        def is_metal(self) -> bool:
            return False

        def is_ligand(self) -> bool:
            return False

        def is_polymer(self) -> bool:
            return not self._water

        def is_protein(self) -> bool:
            return not self._water

        def is_DNA(self) -> bool:
            return False

        def is_RNA(self) -> bool:
            return False

        def is_carbohydrate(self) -> bool:
            return False

        def has(self, _atom: str) -> bool:
            return not self._water

        def nheavyatoms(self) -> int:
            return 1 if self._water else 5

        def name1(self) -> str:
            return self._name1

        def name3(self) -> str:
            return self._name3

    # Single solute chain 'A' (W42 at idx 1, A43 at idx 2) + water chain 'W' (HOH 42 at idx 3, HOH 43 at idx 4)
    residues = {
        1: _FakeRes("W", "TRP"),
        2: _FakeRes("A", "ALA"),
        3: _FakeRes("w", "HOH", water=True),
        4: _FakeRes("w", "HOH", water=True),
    }
    meta = {
        1: ("A", 42),
        2: ("A", 43),
        3: ("W", 42),
        4: ("W", 43),
    }
    lookup = {(c, n): idx for idx, (c, n) in meta.items()}

    pdb_info = SimpleNamespace(
        chain=lambda i: meta[i][0],
        number=lambda i: meta[i][1],
        pdb2pose=lambda c, n, _ic=" ": lookup.get((c, n), 0),
    )
    fake_pose = SimpleNamespace(
        total_residue=lambda: len(residues),
        residue=lambda i: residues[i],
        pdb_info=lambda: pdb_info,
    )

    # W42 matches TRP at A:42 -> prefer solute residue (idx 1) over water W:42
    assert ops_mod.pdb_labels_to_indices(fake_pose, ["W42"], verbose=False) == [1]
    # W43 does NOT match ALA at A:43 -> fall back to water chain W:43 (idx 4)
    assert ops_mod.pdb_labels_to_indices(fake_pose, ["W43"], verbose=False) == [4]

    # Empty range emits warning when verbose=True
    assert ops_mod.pdb_labels_to_indices(fake_pose, ["A:900-910"], verbose=True) == []
    out = capsys.readouterr().out
    assert "A:900-910" in out


def test_get_interface_residues_excludes_virtual_root_on_same_chain(
    import_with_pyrosetta_stub,
) -> None:
    cstr_mod = import_with_pyrosetta_stub("engine.constraints")

    class _Vec3:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

    class _FakeRes:
        def __init__(self, coord: tuple[float, float, float], *, virtual: bool = False) -> None:
            self._v = _Vec3(*coord)
            self._virtual = virtual

        def is_virtual_residue(self) -> bool:
            return self._virtual

        def is_water(self) -> bool:
            return False

        def is_metal(self) -> bool:
            return False

        def is_ligand(self) -> bool:
            return False

        def is_polymer(self) -> bool:
            return not self._virtual

        def is_protein(self) -> bool:
            return not self._virtual

        def is_DNA(self) -> bool:
            return False

        def is_RNA(self) -> bool:
            return False

        def is_carbohydrate(self) -> bool:
            return False

        def name3(self) -> str:
            return "VRT" if self._virtual else "ALA"

        def has(self, atom: str) -> bool:
            return atom in ("CA", "ORIG")

        def nheavyatoms(self) -> int:
            return 1

        def atom_name(self, _k: int) -> str:
            return "ORIG" if self._virtual else "CA"

        def nbr_atom(self) -> int:
            return 1

        def xyz(self, _atom) -> _Vec3:
            return self._v

    # Residue 1 (chain A) at (0,0,0); Residue 2 (chain B) at (3,0,0);
    # Virtual root (idx 3) on chain B at (0,0,0) right next to chain A.
    residues = {
        1: _FakeRes((0.0, 0.0, 0.0)),
        2: _FakeRes((3.0, 0.0, 0.0)),
        3: _FakeRes((0.0, 0.0, 0.0), virtual=True),
    }
    chains = {1: "A", 2: "B", 3: "B"}
    fake_pose = SimpleNamespace(
        total_residue=lambda: 3,
        residue=lambda i: residues[i],
        pdb_info=lambda: SimpleNamespace(chain=lambda i: chains[i]),
    )
    iface = cstr_mod.get_interface_residues(fake_pose, [1, 2], cutoff=5.0)
    assert iface == {1, 2}
    assert 3 not in iface


@pytest.mark.parametrize(
    ("proto_name", "builder_name"),
    [
        ("relax", "build_relax_export"),
        ("score", "build_score_export"),
        ("mutate", "build_mutate_export"),
        ("sample", "build_sample_interface_export"),
        ("dissociate", "build_dissociate_export"),
        ("dock", "build_dock_export"),
    ],
)
def test_protocols_skip_export_builder_when_exporter_disabled(
    proto_name: str,
    builder_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from engine.export import BatchExporter

    mod = import_with_pyrosetta_stub(f"protocols.{proto_name}")
    in_pdb = tmp_path / "in.pdb"
    in_pdb.write_text("END\n", encoding="utf-8")

    fake_prepared = SimpleNamespace(
        pose=SimpleNamespace(),
        input_pdb_path=str(in_pdb),
        chain_ids=["A", "B"],
        scorefxn_name="ref2015_cart",
        score_waters=False,
        pmm=None,
        prep_summary={},
        relax_history=[],
    )
    monkeypatch.setattr(mod, "prepare_pose", lambda *_a, **_kw: fake_prepared)
    if hasattr(mod, "resolve_interface_chains"):
        monkeypatch.setattr(mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    if hasattr(mod, "dump_prepared_pose"):
        monkeypatch.setattr(mod, "dump_prepared_pose", lambda _p, out, **_kw: out)
    if hasattr(mod, "init_pyrosetta"):
        monkeypatch.setattr(mod, "init_pyrosetta", lambda *_a, **_kw: None)
    if hasattr(mod, "discover_rosetta_params"):
        monkeypatch.setattr(mod, "discover_rosetta_params", lambda *_a, **_kw: [])

    fake_results = {
        "relax": fake_prepared.pose,
        "score": {"mode": "single"},
        "mutate": {"variants": []},
        "sample": [],
        "dissociate": {"dumped_count": 0},
        "dock": {"ranked_poses": []},
    }
    monkeypatch.setattr(mod, "define_protocol", lambda *_a, **_kw: fake_results[proto_name])

    def _boom(*_a, **_kw):
        raise AssertionError(f"{builder_name} must not be called when _exporter.enabled is False")

    monkeypatch.setattr(mod, builder_name, _boom)

    disabled_exporter = BatchExporter(output_csv=None, output_json=None, is_batch=False)
    assert disabled_exporter.enabled is False

    extra_kw: dict = {
        "prepare_kwargs": {"verbose": False, "init_rosetta": False},
        "protocol_kwargs": {"verbose": False},
        "_exporter": disabled_exporter,
    }
    if proto_name == "mutate":
        extra_kw["dump"] = False
    mod.run_protocol(str(in_pdb), **extra_kw)


def test_mutate_main_fail_fast_output_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import sys

    mod = import_with_pyrosetta_stub("protocols.mutate")
    in_pdb = tmp_path / "in.pdb"
    in_pdb.write_text("END\n", encoding="utf-8")

    # .gz rejected for single variant
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-mutate", str(in_pdb), "--mutate", "A1G", "--output", "out.pdb.gz"],
    )
    with pytest.raises(ValueError, match=r"\.gz"):
        mod.main()

    # Structure file extension rejected for multi-variant --mutate
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-mutate", str(in_pdb), "--mutate", "A1G,", "A2G", "--output", "out.pdb"],
    )
    with pytest.raises(ValueError, match="directory path"):
        mod.main()

    # Structure file extension rejected for --saturate
    monkeypatch.setattr(
        sys, "argv", ["2fast2relax-mutate", str(in_pdb), "--saturate", "A1", "--output", "out.cif"]
    )
    with pytest.raises(ValueError, match="directory path"):
        mod.main()


def test_dock_define_protocol_rejects_do_torsion_false_in_tether_mode(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    mod = import_with_pyrosetta_stub("protocols.dock")
    monkeypatch.setattr(mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    fake_prepared = SimpleNamespace(pose=SimpleNamespace(), chain_ids=["A", "B"])

    with pytest.raises(ValueError, match="do_torsion=False"):
        mod.define_protocol(
            fake_prepared,
            group_a=["A"],
            group_b=["B"],
            tether_residues=["A10"],
            do_torsion=False,
        )


def test_interface_protocols_reject_non_finite_numeric_args(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    fake_prepared = SimpleNamespace(pose=SimpleNamespace(), chain_ids=["A", "B"])
    nan = float("nan")
    inf = float("inf")

    sample_mod = import_with_pyrosetta_stub("protocols.sample")
    monkeypatch.setattr(sample_mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    for kw in (
        {"separation_distance": nan},
        {"jitter_scale": inf},
        {"translation_jitter": nan},
        {"rotation_jitter": inf},
        {"shell_cutoff": nan},
    ):
        with pytest.raises(ValueError, match="finite"):
            sample_mod.define_protocol(fake_prepared, group_a=["A"], group_b=["B"], **kw)

    diss_mod = import_with_pyrosetta_stub("protocols.dissociate")
    monkeypatch.setattr(diss_mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    for kw in (
        {"distance_scale": nan},
        {"jitter_scale": inf},
        {"translation_jitter": nan},
        {"rotation_jitter": inf},
        {"ref_distance": inf},
        {"distances": [1.0, nan]},
        {"shell_cutoff": inf},
    ):
        with pytest.raises(ValueError, match="finite"):
            diss_mod.define_protocol(fake_prepared, group_a=["A"], group_b=["B"], **kw)

    dock_mod = import_with_pyrosetta_stub("protocols.dock")
    monkeypatch.setattr(dock_mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    for kw in (
        {"jitter_scale": nan},
        {"translation_jitter": inf},
        {"rotation_jitter": nan},
        {"shell_cutoff": inf},
    ):
        with pytest.raises(ValueError, match="finite"):
            dock_mod.define_protocol(fake_prepared, group_a=["A"], group_b=["B"], **kw)


def test_audit_validates_input_before_mkdtemp_and_cleans_early_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    from protocols import audit

    mkdtemp_called = False
    orig_mkdtemp = tempfile.mkdtemp

    def _spy_mkdtemp(*args, **kwargs):
        nonlocal mkdtemp_called
        mkdtemp_called = True
        return orig_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", _spy_mkdtemp)
    with pytest.raises(RuntimeError, match="Input file not found"):
        audit.run_audit(
            mode="online",
            verbosity="quiet",
            input_path=str(tmp_path / "missing.cif"),
            keep_files=True,
        )
    assert not mkdtemp_called

    # Early 0-step failure (fetch_1atp_cif fails) must still clean auto-created temp dir
    # even when keep_files=True
    created_dirs: list[Path] = []

    def _track_mkdtemp(*args, **kwargs):
        d = orig_mkdtemp(*args, **kwargs)
        created_dirs.append(Path(d))
        return d

    monkeypatch.setattr(tempfile, "mkdtemp", _track_mkdtemp)
    monkeypatch.setattr(
        audit, "fetch_1atp_cif", lambda _dest: (_ for _ in ()).throw(RuntimeError("net err"))
    )
    with pytest.raises(RuntimeError, match="net err"):
        audit.run_audit(mode="online", verbosity="quiet", keep_files=True)
    assert len(created_dirs) == 1
    assert not created_dirs[0].exists()


def test_cyzpatch_main_catches_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import sys

    from protocols import patch as cyzpatch

    monkeypatch.setattr(sys, "argv", ["2fast2relax-cyz-correction"])
    monkeypatch.setattr(
        cyzpatch,
        "apply_cyz_patch",
        lambda **_kw: (_ for _ in ()).throw(PermissionError("Read-only database")),
    )
    with pytest.raises(SystemExit) as exc_info:
        cyzpatch.main()
    assert exc_info.value.code == 1
    assert "Read-only database" in capsys.readouterr().err


@pytest.mark.openmm
@pytest.mark.pyrosetta
def test_dna_basepair_and_chromophore_restraint_plumbing(tmp_path: Path) -> None:
    import subprocess
    import sys

    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("pyrosetta")

    from core.nodes import build_mock_pdb

    def _run_proto(proto: str, args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", f"protocols.{proto}", *args],
            capture_output=True,
            text=True,
            check=False,
        )

    in_pdb = tmp_path / "dna_cro.pdb"
    in_pdb.write_text(build_mock_pdb(["dna_wc", "chromophore"]), encoding="utf-8")
    proc_cif = tmp_path / "dna_cro_processed.cif"

    proc_res = _run_proto(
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
    relax_res = _run_proto(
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

    score_res = _run_proto("score", [str(proc_cif)])
    assert score_res.returncode == 0, (
        f"score failed:\nSTDOUT:\n{score_res.stdout}\nSTDERR:\n{score_res.stderr}"
    )
    assert "=== 2FAST2RELAX : SCORE ===" in score_res.stdout
    assert "chromophore CRO A:2" in score_res.stdout
    assert "parameters dna_cro_processed_CRO.params" in score_res.stdout

    mut_cif = tmp_path / "dna_cro_A_L1A.cif"
    mut_res = _run_proto(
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
    assert "=== 2FAST2RELAX : MUTATE ===" in mut_res.stdout
    assert "chromophore CRO A:2" in mut_res.stdout
    assert "Base-pairing -" in mut_res.stdout
    assert "Chromophore links -" in mut_res.stdout
    assert mut_cif.is_file()
    assert "REMARK   3 FIXED_CHROMOPHORE" in mut_cif.read_text(encoding="utf-8")


def test_batch_output_collision_checks_mutate_sample_dissociate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import sys

    (tmp_path / "foo.pdb").write_text("END\n", encoding="utf-8")
    (tmp_path / "foo.pdb.gz").write_bytes(b"fake")

    mutate_mod = import_with_pyrosetta_stub("protocols.mutate")
    sample_mod = import_with_pyrosetta_stub("protocols.sample")
    dissoc_mod = import_with_pyrosetta_stub("protocols.dissociate")

    called: list[str] = []
    for label, mod in (("mutate", mutate_mod), ("sample", sample_mod), ("dissociate", dissoc_mod)):
        monkeypatch.setattr(
            mod, "run_batch_cli", lambda *_a, _lbl=label, **_kw: called.append(_lbl)
        )

    # mutate: single-variant and multi-variant collide when --dump on, pass when --dump off
    for extra in (["--mutate", "A:1G"], ["--mutate", "A:1G,A:1L"], ["--saturate", "A:1"]):
        monkeypatch.setattr(
            sys,
            "argv",
            ["2fast2relax-mutate", "--input-directory", str(tmp_path), *extra],
        )
        with pytest.raises(ValueError, match="collision"):
            mutate_mod.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-mutate",
            "--input-directory",
            str(tmp_path),
            "--mutate",
            "A:1G",
            "--dump",
            "off",
        ],
    )
    mutate_mod.main()
    assert called[-1] == "mutate"

    # sample: collides with --dump-all, passes without --dump-all
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-sample", "--input-directory", str(tmp_path), "--dump-all"],
    )
    with pytest.raises(ValueError, match="collision"):
        sample_mod.main()

    monkeypatch.setattr(sys, "argv", ["2fast2relax-sample", "--input-directory", str(tmp_path)])
    sample_mod.main()
    assert called[-1] == "sample"

    # dissociate: collides with --dump-all, passes without --dump-all
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-dissociate", "--input-directory", str(tmp_path), "--dump-all"],
    )
    with pytest.raises(ValueError, match="collision"):
        dissoc_mod.main()

    monkeypatch.setattr(sys, "argv", ["2fast2relax-dissociate", "--input-directory", str(tmp_path)])
    dissoc_mod.main()
    assert called[-1] == "dissociate"


def test_protocol_kwargs_dump_all_dir_override_without_dump_all_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    custom_dir = str(tmp_path / "custom_dumps")
    fake_prepared = SimpleNamespace(
        input_pdb_path=str(tmp_path / "in.pdb"),
        pose=SimpleNamespace(),
        chain_ids=["A", "B"],
        scorefxn_name="ref2015_cart",
        score_waters=False,
        pmm=None,
        prep_summary={"n_residues": 10, "chains": ["A (5 protein)", "B (5 protein)"]},
        relax_history=[{"total_score": -10.0}, {"total_score": -15.0}],
    )

    relax_mod = import_with_pyrosetta_stub("protocols.relax")
    monkeypatch.setattr(relax_mod, "prepare_pose", lambda *_a, **_kw: fake_prepared)
    monkeypatch.setattr(relax_mod, "run_constrained_relax", lambda p, **_kw: p.pose)
    monkeypatch.setattr(
        relax_mod, "dump_prepared_pose", lambda *_a, **_kw: str(tmp_path / "in_relaxed.pdb")
    )
    relax_mod.run_protocol(
        str(tmp_path / "in.pdb"),
        protocol_kwargs={"dump_all_dir": custom_dir},
    )
    out_relax = capsys.readouterr().out
    assert "dump = all cycles" in out_relax
    assert "> Dumped" in out_relax and custom_dir in out_relax

    sample_mod = import_with_pyrosetta_stub("protocols.sample")
    monkeypatch.setattr(sample_mod, "prepare_pose", lambda *_a, **_kw: fake_prepared)
    monkeypatch.setattr(sample_mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    monkeypatch.setattr(sample_mod, "define_protocol", lambda *_a, **_kw: [{"dg": -5.0}])
    sample_mod.run_protocol(
        str(tmp_path / "in.pdb"),
        protocol_kwargs={"dump_all_dir": custom_dir},
    )
    out_sample = capsys.readouterr().out
    assert "> Dumped" in out_sample and custom_dir in out_sample

    dissoc_mod = import_with_pyrosetta_stub("protocols.dissociate")
    monkeypatch.setattr(dissoc_mod, "prepare_pose", lambda *_a, **_kw: fake_prepared)
    monkeypatch.setattr(dissoc_mod, "resolve_interface_chains", lambda *_a, **_kw: (["A"], ["B"]))
    monkeypatch.setattr(
        dissoc_mod, "define_protocol", lambda *_a, **_kw: {"dumped_count": 3, "curves": []}
    )
    dissoc_mod.run_protocol(
        str(tmp_path / "in.pdb"),
        protocol_kwargs={"dump_all_dir": custom_dir},
    )
    out_dissoc = capsys.readouterr().out
    assert "> Dumped" in out_dissoc and custom_dir in out_dissoc


def test_add_chromophore_link_constraints_resolves_atoms_by_name(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    import math

    constraints_mod = import_with_pyrosetta_stub("engine.constraints")

    class _Vec:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

        def __sub__(self, other: _Vec) -> _Vec:
            return _Vec(self.x - other.x, self.y - other.y, self.z - other.z)

        def dot(self, other: _Vec) -> float:
            return self.x * other.x + self.y * other.y + self.z * other.z

        def norm(self) -> float:
            return math.sqrt(self.dot(self))

    class _FakeType:
        def __init__(self, low: int = 0, up: int = 0) -> None:
            self._low = low
            self._up = up

        def lower_connect_id(self) -> int:
            return self._low

        def upper_connect_id(self) -> int:
            return self._up

    class _FakeRes:
        def __init__(
            self,
            atoms: dict[int, tuple[str, _Vec]],
            bonds: dict[int, list[int]],
            *,
            low_conn_atom: int = 0,
            up_conn_atom: int = 0,
            low_res: int = 0,
            up_res: int = 0,
            is_low_term: bool = False,
            is_up_term: bool = False,
        ) -> None:
            self._atoms = atoms
            self._name_to_idx = {name: idx for idx, (name, _) in atoms.items()}
            self._bonds = bonds
            self._low_conn_atom = low_conn_atom
            self._up_conn_atom = up_conn_atom
            self._low_res = low_res
            self._up_res = up_res
            self._is_low_term = is_low_term
            self._is_up_term = is_up_term
            self._type = _FakeType(low=1 if low_conn_atom else 0, up=1 if up_conn_atom else 0)

        def is_polymer(self) -> bool:
            return True

        def type(self) -> _FakeType:
            return self._type

        def is_lower_terminus(self) -> bool:
            return self._is_low_term

        def is_upper_terminus(self) -> bool:
            return self._is_up_term

        def connected_residue_at_lower(self) -> int:
            return self._low_res

        def connected_residue_at_upper(self) -> int:
            return self._up_res

        def lower_connect_atom(self) -> int:
            return self._low_conn_atom

        def upper_connect_atom(self) -> int:
            return self._up_conn_atom

        def nheavyatoms(self) -> int:
            return len(self._atoms)

        def atom_name(self, idx: int) -> str:
            return self._atoms[idx][0]

        def has(self, name: str) -> bool:
            return name in self._name_to_idx

        def atom_index(self, name: str) -> int:
            return self._name_to_idx[name]

        def xyz(self, idx: int) -> _Vec:
            return self._atoms[idx][1]

        def bonded_neighbor(self, idx: int) -> list[int]:
            return self._bonds.get(idx, [])

    class _FakePose:
        def __init__(self, residues: list[_FakeRes]) -> None:
            self._residues = residues
            self.constraints: list[tuple] = []

        def total_residue(self) -> int:
            return len(self._residues)

        def residue(self, idx: int) -> _FakeRes:
            return self._residues[idx - 1]

        def add_constraint(self, cst) -> None:
            self.constraints.append(cst)

    # Permuted atom indices between pose and ref_pose
    pose_res1 = _FakeRes(
        atoms={1: ("CA", _Vec(0.0, 0.0, 0.0)), 2: ("C", _Vec(1.5, 0.0, 0.0))},
        bonds={2: [1]},
        up_conn_atom=2,
        is_low_term=True,
    )
    pose_res2 = _FakeRes(
        atoms={1: ("CA1", _Vec(2.8, 1.4, 0.0)), 2: ("N1", _Vec(2.8, 0.0, 0.0))},
        bonds={2: [1]},
        low_conn_atom=2,
        low_res=1,
        is_up_term=True,
    )
    # ref_pose has swapped atom indices (1 <-> 2) and exact reference coordinates
    ref_res1 = _FakeRes(
        atoms={1: ("C", _Vec(1.5, 0.0, 0.0)), 2: ("CA", _Vec(0.0, 0.0, 0.0))},
        bonds={1: [2]},
        up_conn_atom=1,
        is_low_term=True,
    )
    ref_res2 = _FakeRes(
        atoms={1: ("N1", _Vec(2.83, 0.0, 0.0)), 2: ("CA1", _Vec(2.83, 1.45, 0.0))},
        bonds={1: [2]},
        low_conn_atom=1,
        low_res=1,
        is_up_term=True,
    )

    pose = _FakePose([pose_res1, pose_res2])
    ref_pose = _FakePose([ref_res1, ref_res2])

    monkeypatch.setattr(constraints_mod, "AtomID", lambda a, r: (a, r))
    monkeypatch.setattr(
        constraints_mod, "FlatHarmonicFunc", lambda target, sd, tol: ("FH", target, sd, tol)
    )
    monkeypatch.setattr(
        constraints_mod, "CircularHarmonicFunc", lambda target, sd: ("CH", target, sd)
    )
    monkeypatch.setattr(constraints_mod, "AtomPairConstraint", lambda a, b, fn: ("PAIR", a, b, fn))
    monkeypatch.setattr(
        constraints_mod, "AngleConstraint", lambda a, b, c, fn: ("ANGLE", a, b, c, fn)
    )
    monkeypatch.setattr(
        constraints_mod, "DihedralConstraint", lambda a, b, c, d, fn: ("DIH", a, b, c, d, fn)
    )
    monkeypatch.setattr(
        constraints_mod.rosetta.numeric,
        "dihedral_degrees",
        lambda *_a: 180.0,
        raising=False,
    )

    n_b, n_a, n_d = constraints_mod.add_chromophore_link_constraints(
        pose, [2], ref_pose=ref_pose, verbose=False
    )
    assert (n_b, n_a, n_d) == (1, 2, 1)

    pair_cst = next(c for c in pose.constraints if c[0] == "PAIR")
    # AtomIDs must use pose indices (res1 C=2, res2 N1=2), target distance from ref_pose (1.33 A)
    assert pair_cst[1] == (2, 1)
    assert pair_cst[2] == (2, 2)
    assert math.isclose(pair_cst[3][1], 1.33, abs_tol=1e-6)

    dih_cst = next(c for c in pose.constraints if c[0] == "DIH")
    # Dihedral AtomIDs must use pose neighbor indices (res1 CA=1, res2 CA1=1)
    assert dih_cst[1:5] == ((1, 1), (2, 1), (2, 2), (1, 2))


def test_relax_define_protocol_suppresses_banner_on_validation_error(
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    relax_mod = import_with_pyrosetta_stub("protocols.relax")
    prep = SimpleNamespace(
        pose="p",
        initial="p0",
        input_pdb_path="in.pdb",
        scorefxn_name="ref2015_cart",
        score_waters=False,
        pmm=None,
        prep_summary={"n_residues": 10},
        relax_history=[],
    )

    with pytest.raises(ValueError, match="--shell-cutoff"):
        relax_mod.define_protocol(prep, shell_cutoff=0.0, verbose=True)
    assert capsys.readouterr().out == ""

    for bad_ref in ("bogus", "blend"):
        with pytest.raises(ValueError, match="Invalid reference"):
            relax_mod.define_protocol(prep, reference=bad_ref, verbose=True)
        assert capsys.readouterr().out == ""

    with pytest.raises(ValueError, match="Cannot combine"):
        relax_mod.define_protocol(prep, pack_only=True, torsion_only=True, verbose=True)
    assert capsys.readouterr().out == ""


def test_init_pyrosetta_warns_on_mismatched_reinit_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    import_with_pyrosetta_stub,
) -> None:
    prepare_mod = import_with_pyrosetta_stub("engine.prepare")
    init_calls: list[dict] = []
    initialized = False

    def _fake_was_init() -> bool:
        return initialized

    def _fake_init(*_a, **kw) -> None:
        nonlocal initialized
        initialized = True
        init_calls.append(kw)

    monkeypatch.setattr(prepare_mod, "init", _fake_init)
    monkeypatch.setattr(
        prepare_mod.pyrosetta.rosetta.basic, "was_init_called", _fake_was_init, raising=False
    )
    monkeypatch.setattr(prepare_mod, "_INIT_STATE", {})

    # First call initializes and records state silently
    prepare_mod.init_pyrosetta(threads=2, extra_flags="-ex1")
    assert len(init_calls) == 1
    assert capsys.readouterr().out == ""

    # Matching re-init stays silent
    prepare_mod.init_pyrosetta(threads=2, extra_flags="-ex1")
    assert len(init_calls) == 1
    assert capsys.readouterr().out == ""

    # Mismatched threads and extra_flags stay silent when verbose=False
    prepare_mod.init_pyrosetta(threads=4, extra_flags="-ex2", verbose=False)
    assert capsys.readouterr().out == ""

    # Mismatched threads and extra_flags emit a warning when verbose=True
    prepare_mod.init_pyrosetta(threads=4, extra_flags="-ex2", verbose=True)
    out = capsys.readouterr().out
    assert "[WARN]" in out
    assert "threads=4" in out
    assert "extra_flags='-ex2'" in out


def test_run_constrained_relax_non_mutating_default_and_invalid_constraint_log_mode(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    relax_mod = import_with_pyrosetta_stub("engine.relaxation")

    class _FakePose:
        def __init__(self, tag: str = "orig") -> None:
            self.tag = tag
            self.cloned = False

        def clone(self) -> _FakePose:
            return _FakePose(f"{self.tag}_clone")

        def remove_constraints(self) -> None:
            pass

        def update_residue_neighbors(self) -> None:
            pass

        def energies(self) -> SimpleNamespace:
            return SimpleNamespace(clear=lambda: None)

    class _FakeSfxn:
        def get_weight(self, *_a) -> float:
            return 0.55

        def set_weight(self, *_a) -> None:
            pass

    orig_pose = _FakePose("orig")
    orig_history: list[dict] = []
    prep = SimpleNamespace(
        input_pdb_path="in.pdb",
        pose=orig_pose,
        initial=_FakePose("init"),
        virtual_root=1,
        anchor_atom_id=(1, 1),
        chain_ids=["A"],
        chain_starts=set(),
        chain_ends=set(),
        pocket_res_indices=set(),
        chromophore_res_indices=set(),
        coordinating_res_indices=set(),
        scorefxn_name="ref2015_cart",
        score_waters=False,
        pmm=None,
        relax_history=orig_history,
    )

    with pytest.raises(ValueError, match="Invalid constraint_log_mode"):
        relax_mod.run_constrained_relax(prep, constraint_log_mode="bogus")

    monkeypatch.setattr(
        relax_mod,
        "resolve_base_scorefunctions",
        lambda _p, name=None: (name or "beta_nov16_cart", _FakeSfxn(), _FakeSfxn()),
    )
    monkeypatch.setattr(relax_mod, "score_type_from_name", lambda n: n)
    monkeypatch.setattr(
        relax_mod,
        "get_residue_sets",
        lambda _p: {
            "all": {1},
            "protein": set(),
            "water": set(),
            "ligand": set(),
            "metal": set(),
            "chromophore": set(),
            "virtual": {1},
        },
    )
    monkeypatch.setattr(relax_mod, "get_jump_map", lambda *_a, **_kw: {})
    monkeypatch.setattr(relax_mod, "resolve_mobility_selection", lambda *_a, **_kw: None)
    monkeypatch.setattr(relax_mod, "select_jumps", lambda *_a, **_kw: set())
    monkeypatch.setattr(
        relax_mod, "build_movemap", lambda *_a, **_kw: SimpleNamespace(get_bb=lambda _r: False)
    )
    monkeypatch.setattr(relax_mod, "get_secondary_structure", lambda _p: None)
    monkeypatch.setattr(relax_mod, "collect_interface_residues", lambda *_a, **_kw: {})
    monkeypatch.setattr(relax_mod, "add_constraints", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        relax_mod,
        "rosetta",
        SimpleNamespace(core=SimpleNamespace(scoring=SimpleNamespace(coordinate_constraint="c"))),
    )
    monkeypatch.setattr(relax_mod, "reset_score_weights", lambda *_a, **_kw: _FakeSfxn())
    monkeypatch.setattr(relax_mod, "run_minimization", lambda *_a, **_kw: None)
    score_calls = 0

    def _spy_score(*_a, **_kw):
        nonlocal score_calls
        score_calls += 1
        return (-10.0, [], {}, {})

    monkeypatch.setattr(relax_mod, "score_and_report_dry", _spy_score)

    # Default in_place=False returns a cloned pose, skips dry scoring when verbose=False,
    # and does not mutate prepared fields
    out_pose = relax_mod.run_constrained_relax(
        prep,
        relax_scale=1,
        scorefxn_name="beta_nov16_cart",
        do_pack=False,
        do_torsion=False,
        do_cartesian=False,
        verbose=False,
    )
    assert out_pose is not orig_pose
    assert out_pose.tag == "orig_clone"
    assert prep.pose is orig_pose
    assert prep.scorefxn_name == "ref2015_cart"
    assert prep.relax_history is orig_history
    assert prep.relax_history == []
    assert score_calls == 0

    # Opt-in in_place=True mutates prepared in place and records full cycle history
    out_in_place = relax_mod.run_constrained_relax(
        prep,
        relax_scale=1,
        scorefxn_name="beta_nov16_cart",
        do_pack=False,
        do_torsion=False,
        do_cartesian=False,
        in_place=True,
        record_history=True,
        verbose=False,
    )
    assert out_in_place is orig_pose
    assert prep.scorefxn_name == "beta_nov16_cart"
    assert len(prep.relax_history) == 6
    assert score_calls == 6


def test_score_pose_dry_caches_and_clones_scorefxn(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    scoring_mod = import_with_pyrosetta_stub("engine.scoring")
    factory_calls: list[str] = []

    class _FakeSfxn:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.clone_count = 0

        def clone(self) -> _FakeSfxn:
            self.clone_count += 1
            return _FakeSfxn(f"{self.tag}_clone{self.clone_count}")

        def __call__(self, _pose) -> float:
            return -42.0

    def _fake_factory(name: str) -> _FakeSfxn:
        factory_calls.append(name)
        return _FakeSfxn(name)

    fake_pose = SimpleNamespace(
        clone=lambda: SimpleNamespace(
            remove_constraints=lambda: None,
            energies=lambda: SimpleNamespace(clear=lambda: None),
            total_residue=lambda: 0,
        )
    )

    monkeypatch.setattr(
        scoring_mod.ScoreFunctionFactory, "create_score_function", _fake_factory, raising=False
    )
    monkeypatch.setattr(scoring_mod, "_CLEAN_SCOREFXN_CACHE", {})

    s1, _, fxn1 = scoring_mod.score_pose_dry(fake_pose, "ref2015_cart", include_waters=True)
    s2, _, fxn2 = scoring_mod.score_pose_dry(fake_pose, "ref2015_cart", include_waters=True)
    assert s1 == -42.0 and s2 == -42.0
    assert factory_calls == ["ref2015_cart"]
    assert fxn1 is not fxn2
    assert fxn1.tag != fxn2.tag

    # Explicit base_scorefxn bypasses factory and clones directly
    explicit = _FakeSfxn("explicit")
    s3, _, fxn3 = scoring_mod.score_pose_dry(
        fake_pose, "other_sfxn", include_waters=True, base_scorefxn=explicit
    )
    assert s3 == -42.0
    assert factory_calls == ["ref2015_cart"]
    assert fxn3.tag == "explicit_clone1"


def test_dump_final_pose_single_write_via_ostringstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    structures_mod = import_with_pyrosetta_stub("engine.structures")

    class _FakeOStringStream:
        def __init__(self) -> None:
            self._buf: list[str] = []

        def write(self, text: str) -> None:
            self._buf.append(text)

        def str(self) -> str:
            return "".join(self._buf)

    class _FakePose:
        def clone(self) -> _FakePose:
            return self

        def total_residue(self) -> int:
            return 0

        def dump_pdb(self, target) -> None:
            if isinstance(target, str):
                raise AssertionError("Disk dump_pdb fallback should not be called")
            target.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n")

        def dump_cif(self, target) -> None:
            if isinstance(target, str):
                raise AssertionError("Disk dump_cif fallback should not be called")
            target.write("data_test\n_cell.length_a 0.0\n_atom_site.id 1\n")

    def _fake_dump_cif(pose, oss) -> None:
        pose.dump_cif(oss)

    fake_rosetta = SimpleNamespace(
        std=SimpleNamespace(ostringstream=_FakeOStringStream),
        core=SimpleNamespace(io=SimpleNamespace(mmcif=SimpleNamespace(dump_cif=_fake_dump_cif))),
    )
    monkeypatch.setattr(structures_mod, "rosetta", fake_rosetta)

    param_file = tmp_path / "lig.params"
    param_file.write_text("NAME LIG\n", encoding="utf-8")

    out_pdb = tmp_path / "out.pdb"
    structures_mod.dump_final_pose(
        _FakePose(), str(out_pdb), verbose=False, extra_params=[str(param_file)]
    )
    pdb_text = out_pdb.read_text(encoding="utf-8")
    assert "REMARK   3 ROSETTA_PARAMS lig.params" in pdb_text
    assert "ATOM      1  CA  ALA" in pdb_text

    out_cif = tmp_path / "out.cif"
    structures_mod.dump_final_pose(
        _FakePose(), str(out_cif), verbose=False, extra_params=[str(param_file)]
    )
    cif_text = out_cif.read_text(encoding="utf-8")
    assert cif_text.startswith("data_test\n# REMARK   3 ROSETTA_PARAMS lig.params\n")
    assert "_cell.length_a" not in cif_text
    assert "_atom_site.id 1" in cif_text


def test_vectorized_cutoff_pocket_and_water_pruning_parity(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from types import SimpleNamespace

    ops_mod = import_with_pyrosetta_stub("engine.operations")
    prep_mod = import_with_pyrosetta_stub("engine.prepare")

    class _Vec:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = float(x), float(y), float(z)

    class _Res:
        def __init__(
            self,
            coords: list[tuple[float, float, float]],
            elems: list[str],
            *,
            water: bool = False,
            metal: bool = False,
            ligand: bool = False,
            virtual: bool = False,
        ) -> None:
            self._coords = [_Vec(*c) for c in coords]
            self._elems = elems
            self._water = water
            self._metal = metal
            self._ligand = ligand
            self._virtual = virtual

        def is_virtual_residue(self) -> bool:
            return self._virtual

        def nheavyatoms(self) -> int:
            return len(self._coords)

        def xyz(self, idx: int | str) -> _Vec:
            return self._coords[0] if isinstance(idx, str) else self._coords[idx - 1]

        def nbr_atom_xyz(self) -> _Vec:
            return self._coords[0]

        def nbr_radius(self) -> float:
            return 2.0

        def atom_type(self, idx: int) -> SimpleNamespace:
            return SimpleNamespace(element=lambda: self._elems[idx - 1])

        def has(self, name: str) -> bool:
            return name == "O" and self._water

    class _Pose:
        def __init__(self, residues: list[_Res]) -> None:
            self._res = residues

        def total_residue(self) -> int:
            return len(self._res)

        def residue(self, idx: int) -> _Res:
            return self._res[idx - 1]

        def update_residue_neighbors(self) -> None:
            pass

    # 1: protein res at (0,0,0) [O]
    # 2: protein res at (4,0,0) [N]
    # 3: ligand at (1.5,0,0) [C] (within 4 A of res 1 and 2)
    # 4: far protein res at (20,0,0) [O]
    # 5: metal at (10,0,0) [ZN]
    # 6: bridging water at (2,0,0) (2 A from res 1 and res 2 -> keep)
    # 7: metal water at (12,0,0) (2 A from metal 5 -> keep)
    # 8: singly-bound water at (22,0,0) (2 A from res 4 only -> strip)
    # 9: bulk water at (50,0,0) -> strip
    pose = _Pose(
        [
            _Res([(0.0, 0.0, 0.0)], ["O"]),
            _Res([(4.0, 0.0, 0.0)], ["N"]),
            _Res([(1.5, 0.0, 0.0)], ["C"], ligand=True),
            _Res([(20.0, 0.0, 0.0)], ["O"]),
            _Res([(10.0, 0.0, 0.0)], ["ZN"], metal=True),
            _Res([(2.0, 0.0, 0.0)], ["O"], water=True),
            _Res([(12.0, 0.0, 0.0)], ["O"], water=True),
            _Res([(22.0, 0.0, 0.0)], ["O"], water=True),
            _Res([(50.0, 0.0, 0.0)], ["O"], water=True),
        ]
    )

    for mod in (ops_mod, prep_mod):
        monkeypatch.setattr(mod, "is_water", lambda r: r._water)
        monkeypatch.setattr(mod, "is_metal", lambda r: r._metal)
        monkeypatch.setattr(mod, "is_ligand", lambda r: r._ligand)
    monkeypatch.setattr(ops_mod, "is_chromophore", lambda _r: False)

    near_lig = ops_mod.get_residues_within_cutoff(pose, [3], 3.0, exclude_waters=True)
    assert near_lig == {1, 2, 3}

    pocket = ops_mod.get_pocket_residues(pose, distance_cutoff=3.0)
    assert pocket == {1, 2}

    deleted: list[int] = []
    monkeypatch.setattr(prep_mod, "delete_residues_fast", lambda _p, idxs: deleted.extend(idxs))
    counts: list[int] = []
    prep_mod.strip_non_interacting_waters(pose, counts_out=counts)
    assert deleted == [8, 9]
    assert counts == [2, 2]


def _make_stub_relax_env(monkeypatch: pytest.MonkeyPatch, relax_mod):
    class _FakePose:
        def __init__(self, tag: str = "orig") -> None:
            self.tag = tag

        def clone(self) -> _FakePose:
            return _FakePose(f"{self.tag}_clone")

        def remove_constraints(self) -> None:
            pass

        def update_residue_neighbors(self) -> None:
            pass

        def energies(self) -> SimpleNamespace:
            return SimpleNamespace(clear=lambda: None)

    class _FakeSfxn:
        def get_weight(self, *_a) -> float:
            return 0.55

        def set_weight(self, *_a) -> None:
            pass

    prep = SimpleNamespace(
        input_pdb_path="in.pdb",
        pose=_FakePose("orig"),
        initial=_FakePose("init"),
        virtual_root=1,
        anchor_atom_id=(1, 1),
        chain_ids=["A"],
        chain_starts=set(),
        chain_ends=set(),
        pocket_res_indices=set(),
        chromophore_res_indices=set(),
        coordinating_res_indices=set(),
        scorefxn_name="ref2015_cart",
        score_waters=False,
        pmm=None,
        relax_history=[],
    )

    monkeypatch.setattr(
        relax_mod,
        "resolve_base_scorefunctions",
        lambda _p, name=None: (name or "ref2015_cart", _FakeSfxn(), _FakeSfxn()),
    )
    monkeypatch.setattr(relax_mod, "score_type_from_name", lambda n: n)
    monkeypatch.setattr(
        relax_mod,
        "get_residue_sets",
        lambda _p: {
            "all": {1},
            "protein": set(),
            "water": set(),
            "ligand": set(),
            "metal": set(),
            "chromophore": set(),
            "virtual": {1},
        },
    )
    monkeypatch.setattr(relax_mod, "get_jump_map", lambda *_a, **_kw: {})
    monkeypatch.setattr(relax_mod, "resolve_mobility_selection", lambda *_a, **_kw: None)
    monkeypatch.setattr(relax_mod, "select_jumps", lambda *_a, **_kw: set())
    monkeypatch.setattr(
        relax_mod, "build_movemap", lambda *_a, **_kw: SimpleNamespace(get_bb=lambda _r: False)
    )
    monkeypatch.setattr(relax_mod, "get_secondary_structure", lambda _p: None)
    monkeypatch.setattr(relax_mod, "collect_interface_residues", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        relax_mod,
        "rosetta",
        SimpleNamespace(core=SimpleNamespace(scoring=SimpleNamespace(coordinate_constraint="c"))),
    )
    monkeypatch.setattr(relax_mod, "reset_score_weights", lambda *_a, **_kw: _FakeSfxn())
    monkeypatch.setattr(relax_mod, "run_minimization", lambda *_a, **_kw: None)
    monkeypatch.setattr(relax_mod, "score_and_report_dry", lambda *_a, **_kw: (-10.0, [], {}, {}))
    return prep


def test_constraint_log_mode_decoupled_from_detailed_and_direct_add_constraints_verbose(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    relax_mod = import_with_pyrosetta_stub("engine.relaxation")
    cstr_mod = import_with_pyrosetta_stub("engine.constraints")
    prep = _make_stub_relax_env(monkeypatch, relax_mod)

    observed_calls: list[dict] = []

    def _spy_add_constraints(*_a, **kw) -> dict:
        observed_calls.append(kw)
        return {}

    monkeypatch.setattr(relax_mod, "add_constraints", _spy_add_constraints)

    # constraint_log_mode="once" with detailed=False -> verbose=True on cycle 0 only
    observed_calls.clear()
    relax_mod.run_constrained_relax(
        prep,
        relax_scale=1,
        do_pack=False,
        do_torsion=False,
        do_cartesian=False,
        constraint_log_mode="once",
        verbose=False,
        detailed=False,
    )
    assert [c["verbose"] for c in observed_calls] == [True, False, False, False, False]
    assert all("detailed" not in c for c in observed_calls)

    # constraint_log_mode="every_cycle" with detailed=False -> verbose=True on every cycle
    observed_calls.clear()
    relax_mod.run_constrained_relax(
        prep,
        relax_scale=1,
        do_pack=False,
        do_torsion=False,
        do_cartesian=False,
        constraint_log_mode="every_cycle",
        verbose=False,
        detailed=False,
    )
    assert [c["verbose"] for c in observed_calls] == [True, True, True, True, True]

    # constraint_log_mode="none" with detailed=True -> verbose=False on every cycle
    observed_calls.clear()
    relax_mod.run_constrained_relax(
        prep,
        relax_scale=1,
        do_pack=False,
        do_torsion=False,
        do_cartesian=False,
        constraint_log_mode="none",
        verbose=False,
        detailed=True,
    )
    assert [c["verbose"] for c in observed_calls] == [False, False, False, False, False]

    # Direct add_constraints(..., verbose=True) without detailed forwards verbose=True to child
    child_verbose_seen: list[bool] = []
    monkeypatch.setattr(
        cstr_mod,
        "detect_residue_types",
        lambda _p: (True, False, False, False, False, False, False),
    )
    monkeypatch.setattr(
        cstr_mod,
        "add_coordinate_constraints",
        lambda *_a, **kw: child_verbose_seen.append(kw["verbose"]) or 0,
    )
    fake_pose = SimpleNamespace(total_residue=lambda: 0)
    cstr_mod.add_constraints(
        fake_pose,
        {},
        anchor_atom_id=(1, 1),
        add_coordinate=True,
        add_interface=False,
        add_basepair=False,
        add_metal=False,
        verbose=True,
    )
    cstr_mod.add_constraints(
        fake_pose,
        {},
        anchor_atom_id=(1, 1),
        add_coordinate=True,
        add_interface=False,
        add_basepair=False,
        add_metal=False,
        verbose=True,
        detailed=False,
    )
    assert child_verbose_seen == [True, False]


def test_run_constrained_relax_flat_kwargs_override_configs(
    monkeypatch: pytest.MonkeyPatch,
    import_with_pyrosetta_stub,
) -> None:
    from engine.config import ConstraintConfig, RelaxConfig

    relax_mod = import_with_pyrosetta_stub("engine.relaxation")
    prep = _make_stub_relax_env(monkeypatch, relax_mod)

    observed_calls: list[dict] = []

    def _spy_add_constraints(*_a, **kw) -> dict:
        observed_calls.append(kw)
        return {}

    monkeypatch.setattr(relax_mod, "add_constraints", _spy_add_constraints)

    # Config objects alone apply their values
    observed_calls.clear()
    relax_mod.run_constrained_relax(
        prep,
        relax_config=RelaxConfig(
            relax_scale=2,
            reference="initial",
            do_pack=False,
            do_torsion=False,
            do_cartesian=False,
        ),
        constraint_config=ConstraintConfig(
            coordinate_scale=0.5,
            coord_tolerance=2.0,
            add_metal=False,
        ),
        verbose=False,
    )
    assert len(observed_calls) == 10
    assert observed_calls[0]["alpha"] == 1.0
    assert observed_calls[0]["coordinate_scale"] == 0.5
    assert observed_calls[0]["coord_tolerance"] == 2.0
    assert observed_calls[0]["add_metal"] is False

    # Explicit flat kwargs override config objects, including standard-default values
    observed_calls.clear()
    relax_mod.run_constrained_relax(
        prep,
        relax_config=RelaxConfig(
            relax_scale=3,
            reference="initial",
            do_pack=False,
            do_torsion=False,
            do_cartesian=False,
        ),
        constraint_config=ConstraintConfig(
            coordinate_scale=0.5,
            coord_tolerance=2.0,
            add_metal=False,
        ),
        relax_scale=1,
        reference=None,
        coordinate_scale=1.0,
        add_metal=True,
        verbose=False,
    )
    assert len(observed_calls) == 5
    assert observed_calls[-1]["alpha"] == 0.0
    assert observed_calls[0]["coordinate_scale"] == 1.0
    assert observed_calls[0]["coord_tolerance"] == 2.0
    assert observed_calls[0]["add_metal"] is True


@pytest.mark.pyrosetta
def test_pyrosetta_dump_pose_to_string_and_dump_final_pose(tmp_path: Path) -> None:
    pyrosetta = pytest.importorskip("pyrosetta")

    from engine.prepare import init_pyrosetta
    from engine.structures import _dump_pose_to_string, dump_final_pose

    init_pyrosetta(verbose=False)
    pose = pyrosetta.pose_from_sequence("AG")

    pdb_str = _dump_pose_to_string(pose, is_cif=False)
    assert isinstance(pdb_str, str) and pdb_str
    assert "ATOM" in pdb_str
    assert "CA" in pdb_str

    cif_str = _dump_pose_to_string(pose, is_cif=True)
    assert isinstance(cif_str, str) and cif_str
    assert "data_" in cif_str
    assert "_atom_site." in cif_str

    out_pdb = tmp_path / "ag.pdb"
    dump_final_pose(pose, str(out_pdb), verbose=False)
    pdb_disk = out_pdb.read_text(encoding="utf-8")
    assert "ATOM" in pdb_disk
    assert "CA" in pdb_disk

    out_cif = tmp_path / "ag.cif"
    dump_final_pose(pose, str(out_cif), verbose=False)
    cif_disk = out_cif.read_text(encoding="utf-8")
    assert "data_" in cif_disk
    assert "_atom_site." in cif_disk
    assert "_cell.length_a 0" not in cif_disk
    assert "_cell.length_a\t0" not in cif_disk
