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
    assert out.startswith("r.m.s.d. to input (Å):\n\n> Protein Cα (aligned)")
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

    init_pyrosetta(verbose=False)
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

    from protocols import cyzpatch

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
    from prep.solvate import solvate_fixed_pose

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

    from core.grid_nodes import build_mock_pdb
    from engine.prepare import init_pyrosetta
    from engine.scoring import compute_dock_metrics, create_base_scorefunctions

    init_pyrosetta(verbose=False)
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
