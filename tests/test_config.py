from __future__ import annotations

import argparse
import contextlib
import io
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from core.cli import (
    add_verbosity_flags,
    extract_prepare_kwargs,
    run_batch_cli,
    validate_relax_cli_args,
)
from engine import ConstraintConfig, RelaxConfig


def _base_prepare_args(**overrides) -> argparse.Namespace:
    defaults = {
        "waters": "structural",
        "score_waters": False,
        "threads": 1,
        "seed": None,
        "extra_flags": "",
        "pymol": False,
        "deprotonation": "on",
        "pocket_cutoff": 5.0,
        "scorefunction": "ref2015_cart",
        "quiet": False,
        "verbose": False,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_extract_prepare_kwargs_verbosity() -> None:
    default_kw = extract_prepare_kwargs(_base_prepare_args())
    assert default_kw["verbose"] is True
    assert default_kw["detailed"] is False
    assert default_kw["waters"] == "structural"
    assert default_kw["use_pymol"] is False
    assert default_kw["deprotonate_coordinating"] is True

    verbose_kw = extract_prepare_kwargs(_base_prepare_args(verbose=True))
    assert verbose_kw["verbose"] is True
    assert verbose_kw["detailed"] is True

    quiet_kw = extract_prepare_kwargs(_base_prepare_args(quiet=True))
    assert quiet_kw["verbose"] is False
    assert quiet_kw["detailed"] is False

    custom_kw = extract_prepare_kwargs(
        _base_prepare_args(waters="all", pymol=True, deprotonation="off")
    )
    assert custom_kw["waters"] == "all"
    assert custom_kw["use_pymol"] is True
    assert custom_kw["deprotonate_coordinating"] is False

    with pytest.raises(ValueError, match="Cannot specify both --quiet and --verbose."):
        extract_prepare_kwargs(_base_prepare_args(quiet=True, verbose=True))
    with pytest.raises(ValueError, match="--waters none with --score-waters"):
        extract_prepare_kwargs(_base_prepare_args(waters="none", score_waters=True))

    parser = argparse.ArgumentParser()
    add_verbosity_flags(parser)
    parsed_v = parser.parse_args(["--verbose"])
    assert parsed_v.verbose is True
    assert parsed_v.quiet is False
    parsed_q = parser.parse_args(["--quiet"])
    assert parsed_q.quiet is True
    assert parsed_q.verbose is False
    with (
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.StringIO()),
        pytest.raises(SystemExit),
    ):
        parser.parse_args(["--quiet", "--verbose"])


def test_constraint_config_frozen_and_from_args() -> None:
    args = argparse.Namespace(
        coordinate_scale=0.5,
        interface_scale=None,
        pocket_scale=2.0,
        ligand_scale=0.0,
        metal_constraint="off",
        basepair_constraint="on",
    )
    cfg = ConstraintConfig.from_args(args)
    assert cfg.add_coordinate is True
    assert cfg.coordinate_scale == 0.5
    assert cfg.add_interface is False
    assert cfg.interface_scale is None
    assert cfg.scale_pocket == 2.0
    assert cfg.scale_ligand == 0.0
    assert cfg.add_metal is False
    assert cfg.add_basepair is True

    kw = cfg.as_kwargs()
    assert kw["coordinate_scale"] == 0.5
    assert "coord_tolerance" in kw
    assert "interface_tolerance" in kw

    with pytest.raises(FrozenInstanceError):
        cfg.add_metal = True  # type: ignore[misc]


def test_relax_config_frozen_and_from_args() -> None:
    args = argparse.Namespace(
        relax_scale=3,
        torsion_iterations=40,
        cartesian_iterations=25,
        tolerance=1e-3,
        mode="torsion",
        dof="sidechain",
        smallshear=0.0,
        reference="initial",
    )
    cfg = RelaxConfig.from_args(args)
    assert cfg.relax_scale == 3
    assert cfg.torsion_max_iter == 40
    assert cfg.cartesian_max_iter == 25
    assert cfg.tolerance == 1e-3
    assert cfg.pack_only is False
    assert cfg.min_only is False
    assert cfg.torsion_only is True
    assert cfg.cartesian_only is False
    assert cfg.do_pack is True
    assert cfg.do_torsion is True
    assert cfg.do_cartesian is False
    assert cfg.sidechain_only is True
    assert cfg.backbone_only is False
    assert cfg.reference == "initial"

    kw = cfg.as_kwargs()
    assert kw["relax_scale"] == 3
    assert kw["do_cartesian"] is False
    assert "score_only" not in kw
    assert kw["torsion_only"] is True

    kw_no_modes = cfg.as_kwargs(include_mode_flags=False)
    for mode_key in ("pack_only", "min_only", "torsion_only", "cartesian_only"):
        assert mode_key not in kw_no_modes
    assert kw_no_modes["do_pack"] is True
    assert kw_no_modes["do_torsion"] is True
    assert kw_no_modes["do_cartesian"] is False
    assert kw_no_modes["sidechain_only"] is True
    assert kw_no_modes["backbone_only"] is False
    assert kw_no_modes["relax_scale"] == 3
    assert kw_no_modes["reference"] == "initial"

    with pytest.raises(FrozenInstanceError):
        cfg.relax_scale = 1  # type: ignore[misc]


def test_validate_relax_cli_args() -> None:
    # Valid namespace passes cleanly (including shell_cutoff=0.0 which score.py allows)
    valid = argparse.Namespace(
        interface_cutoff=5.0,
        relax_scale=2,
        torsion_iterations=50,
        cartesian_iterations=25,
        tolerance=1e-4,
        top=10,
        min_ddg=0.05,
        tether_stddev=5.0,
        clones=5,
        translation_jitter=0.0,
        rotation_jitter=0.0,
        jitter_scale=0.0,
        separation=250.0,
        distance_scale=1.0,
        distances=[0.0, 2.0, 5.0],
        shell_cutoff=0.0,
    )
    validate_relax_cli_args(valid)

    # Empty namespace also passes (checks only present attributes)
    validate_relax_cli_args(argparse.Namespace())

    with pytest.raises(ValueError, match="--interface-cutoff"):
        validate_relax_cli_args(argparse.Namespace(interface_cutoff=0.0))
    with pytest.raises(ValueError, match="relax_scale"):
        validate_relax_cli_args(argparse.Namespace(relax_scale=0))
    with pytest.raises(ValueError, match="--torsion-iterations"):
        validate_relax_cli_args(argparse.Namespace(torsion_iterations=-1))
    with pytest.raises(ValueError, match="--torsion-iterations"):
        validate_relax_cli_args(argparse.Namespace(cartesian_iterations=-1))
    with pytest.raises(ValueError, match="--tolerance"):
        validate_relax_cli_args(argparse.Namespace(tolerance=-0.01))
    with pytest.raises(ValueError, match="--top"):
        validate_relax_cli_args(argparse.Namespace(top=-1))
    with pytest.raises(ValueError, match="--min-ddg"):
        validate_relax_cli_args(argparse.Namespace(min_ddg=-0.1))
    with pytest.raises(ValueError, match="--tether-stddev"):
        validate_relax_cli_args(argparse.Namespace(tether_stddev=0.0))
    with pytest.raises(ValueError, match="--clones"):
        validate_relax_cli_args(argparse.Namespace(clones=0))
    with pytest.raises(ValueError, match="--translation-jitter"):
        validate_relax_cli_args(argparse.Namespace(translation_jitter=-0.1))
    with pytest.raises(ValueError, match="--rotation-jitter"):
        validate_relax_cli_args(argparse.Namespace(rotation_jitter=-1.0))
    with pytest.raises(ValueError, match="--jitter-scale"):
        validate_relax_cli_args(argparse.Namespace(jitter_scale=-0.5))
    with pytest.raises(ValueError, match="--separation"):
        validate_relax_cli_args(argparse.Namespace(separation=0.0))
    with pytest.raises(ValueError, match="--distance-scale"):
        validate_relax_cli_args(argparse.Namespace(distance_scale=0.0))
    with pytest.raises(ValueError, match="--distances"):
        validate_relax_cli_args(argparse.Namespace(distances=[-1.0, 2.0]))
    with pytest.raises(ValueError, match="positive separation distance"):
        validate_relax_cli_args(argparse.Namespace(distances=[0.0, 0.0]))

    # tether_offset bounds and non-finite guards
    for bad_offset in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="--tether-offset"):
            validate_relax_cli_args(argparse.Namespace(tether_offset=bad_offset))

    for bad_float in (float("nan"), float("inf"), float("-inf")):
        for attr in (
            "interface_cutoff",
            "tolerance",
            "min_ddg",
            "tether_stddev",
            "translation_jitter",
            "rotation_jitter",
            "jitter_scale",
            "separation",
            "distance_scale",
        ):
            with pytest.raises(ValueError, match="finite"):
                validate_relax_cli_args(argparse.Namespace(**{attr: bad_float}))
        with pytest.raises(ValueError, match="--distances"):
            validate_relax_cli_args(argparse.Namespace(distances=[1.0, bad_float]))


def test_run_batch_cli_padding_contract(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys
    import types

    import engine.export as export_mod
    from core.console import print_protocol_banner

    fake_prepare = types.ModuleType("engine.prepare")
    fake_prepare.init_batch_pyrosetta = lambda _files, prep_kw, *, verbose=True: dict(prep_kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "engine.prepare", fake_prepare)

    class _FakeExporter:
        def __init__(self, _csv_p, _json_p, *, is_batch: bool, verbose: bool = True) -> None:
            self.is_batch = is_batch
            self.verbose = verbose

        def finalize(self) -> str | None:
            return "out.csv (2 rows)" if self.is_batch else None

    monkeypatch.setattr(export_mod, "BatchExporter", _FakeExporter)

    # 1. Single-file non-quiet run
    def _run_single(in_path: str, _prep_kw: dict, _exp: object) -> None:
        print_protocol_banner("SCORE")
        print(f"> Output : {in_path}")

    run_batch_cli(
        ["a.pdb"],
        {},
        SimpleNamespace(quiet=False, output_csv=None, output_json=None),  # type: ignore[arg-type]
        _run_single,
        protocol_name="SCORE",
    )
    out_single = capsys.readouterr().out
    assert out_single.startswith("\n=== 2FAST2RELAX : SCORE ===\n\n")
    assert out_single.endswith("\n\n")
    assert not out_single.endswith("\n\n\n")
    assert "\n\n\n" not in out_single

    # 2. Batch non-quiet run
    run_batch_cli(
        ["a.pdb", "b.pdb"],
        {},
        SimpleNamespace(quiet=False, output_csv="out.csv", output_json=None),  # type: ignore[arg-type]
        lambda in_path, _pk, _exp: print(f"> Output : {in_path}"),
        protocol_name="RELAX",
    )
    out_batch = capsys.readouterr().out
    assert out_batch.startswith("\n=== 2FAST2RELAX : RELAX (BATCH, 2 STRUCTURES) ===\n\n")
    assert "\n\n=== [2/2] b.pdb ===\n\n" in out_batch
    assert "\n\n=== BATCH SUMMARY ===\n\n" in out_batch
    assert out_batch.endswith("\n\n")
    assert not out_batch.endswith("\n\n\n")
    assert "\n\n\n" not in out_batch

    # 3. Quiet single & batch runs emit zero bytes
    run_batch_cli(
        ["a.pdb"],
        {},
        SimpleNamespace(quiet=True, output_csv=None, output_json=None),  # type: ignore[arg-type]
        lambda _in_path, _pk, _exp: None,
        protocol_name="SCORE",
    )
    assert capsys.readouterr().out == ""

    run_batch_cli(
        ["a.pdb", "b.pdb"],
        {},
        SimpleNamespace(quiet=True, output_csv=None, output_json=None),  # type: ignore[arg-type]
        lambda _in_path, _pk, _exp: None,
        protocol_name="RELAX",
    )
    assert capsys.readouterr().out == ""


def test_process_main_padding_contract(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import importlib
    import sys
    import types

    from core.console import print_protocol_banner

    p1 = tmp_path / "a.pdb"
    p2 = tmp_path / "b.pdb"
    p1.write_text("END\n", encoding="utf-8")
    p2.write_text("END\n", encoding="utf-8")

    captured_calls: list[dict] = []

    def _fake_solvate(**kwargs) -> None:
        captured_calls.append(dict(kwargs))
        if not kwargs.get("verbose", True):
            return
        if not kwargs.get("_in_batch", False):
            print_protocol_banner("PROCESS")
        print(f"> Structure : {kwargs['output_pdb']}")

    if "protocols.process" in sys.modules:
        proc_mod = sys.modules["protocols.process"]
        monkeypatch.setattr(proc_mod, "solvate_fixed_pose", _fake_solvate)
    else:
        fake_setup = types.ModuleType("setup")
        fake_params = types.ModuleType("setup.params")
        fake_reformat = types.ModuleType("setup.reformat")
        fake_solvate_mod = types.ModuleType("setup.solvate")
        for fn in (
            "fetch_ccd_template_mol",
            "generate_rosetta_params",
            "parse_rosetta_params",
            "register_unknown_ligands",
        ):
            setattr(fake_params, fn, lambda *_a, **_kw: None)
        for fn in (
            "consolidate_and_renumber_waters",
            "prepare_cleaned_solute",
            "sanitize_raw_pdb",
            "standardize_solute_topology",
        ):
            setattr(fake_reformat, fn, lambda *_a, **_kw: None)
        fake_solvate_mod.get_metal_aware_variants = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        fake_solvate_mod.wrap_waters_minimum_image = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        fake_solvate_mod.solvate_fixed_pose = _fake_solvate  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "setup", fake_setup)
        monkeypatch.setitem(sys.modules, "setup.params", fake_params)
        monkeypatch.setitem(sys.modules, "setup.reformat", fake_reformat)
        monkeypatch.setitem(sys.modules, "setup.solvate", fake_solvate_mod)
        proc_mod = importlib.import_module("protocols.process")
        monkeypatch.setitem(sys.modules, "protocols.process", proc_mod)
        monkeypatch.delitem(sys.modules, "protocols.process", raising=False)

    # Single-file non-quiet
    monkeypatch.setattr(
        sys,
        "argv",
        ["2fast2relax-process", str(p1), "--heterogens", "exclude", "--whitelist", "LIG"],
    )
    proc_mod.main()
    out_single = capsys.readouterr().out
    assert out_single.startswith("\n=== 2FAST2RELAX : PROCESS ===\n\n")
    assert out_single.endswith("\n\n")
    assert not out_single.endswith("\n\n\n")
    assert "\n\n\n" not in out_single

    # Batch non-quiet
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "2fast2relax-process",
            "--input-directory",
            str(tmp_path),
            "--heterogens",
            "exclude",
            "--whitelist",
            "LIG",
        ],
    )
    proc_mod.main()
    out_batch = capsys.readouterr().out
    assert out_batch.startswith("\n=== 2FAST2RELAX : PROCESS (BATCH, 2 STRUCTURES) ===\n\n")
    assert "\n\n=== [2/2] b.pdb ===\n\n" in out_batch
    assert "\n\n=== BATCH SUMMARY ===\n\n" in out_batch
    assert out_batch.endswith("\n\n")
    assert not out_batch.endswith("\n\n\n")
    assert "\n\n\n" not in out_batch

    # Single and batch modes forward identical shared kwargs (including keep_het & strip_heterogens)
    assert len(captured_calls) == 3
    single_call, batch_call_1, batch_call_2 = captured_calls
    assert single_call["_in_batch"] is False
    assert batch_call_1["_in_batch"] is True
    assert batch_call_2["_in_batch"] is True
    assert single_call["strip_heterogens"] is True
    assert single_call["keep_het"] == {"LIG"}
    for key in ("input_pdb", "output_pdb", "_in_batch"):
        single_call.pop(key)
        batch_call_1.pop(key)
        batch_call_2.pop(key)
    assert single_call == batch_call_1 == batch_call_2

    # Quiet single & batch
    monkeypatch.setattr(sys, "argv", ["2fast2relax-process", str(p1), "--quiet"])
    proc_mod.main()
    assert capsys.readouterr().out == ""

    monkeypatch.setattr(
        sys, "argv", ["2fast2relax-process", "--input-directory", str(tmp_path), "--quiet"]
    )
    proc_mod.main()
    assert capsys.readouterr().out == ""


@pytest.mark.pyrosetta
def test_run_batch_cli_lifecycle(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyrosetta")
    import engine.export as export_mod
    import engine.prepare as rosetta_init

    events: list[tuple] = []

    def _fake_init(files: list[str], prep_kw: dict, *, verbose: bool = True) -> dict:
        events.append(("init", list(files), verbose))
        return {**prep_kw, "initialized": True}

    class _FakeExporter:
        def __init__(self, csv_p, json_p, *, is_batch: bool, verbose: bool = True) -> None:
            events.append(("exporter_init", csv_p, json_p, is_batch, verbose))

        def finalize(self) -> str:
            events.append(("finalize",))
            return "out.csv (2 rows)"

    monkeypatch.setattr(rosetta_init, "init_batch_pyrosetta", _fake_init)
    monkeypatch.setattr(export_mod, "BatchExporter", _FakeExporter)

    args = SimpleNamespace(quiet=False, output_csv="out.csv", output_json=None)
    seen: list[tuple[str, bool]] = []

    def _run_one(in_path: str, prep_kw: dict, _exp: object) -> None:
        seen.append((in_path, prep_kw["initialized"]))
        print(f"> Output : {in_path}")

    run_batch_cli(
        ["a.pdb", "b.pdb"],
        {"threads": 2},
        args,  # type: ignore[arg-type]
        _run_one,
        protocol_name="RELAX",
    )

    assert seen == [("a.pdb", True), ("b.pdb", True)]
    assert events[0] == ("init", ["a.pdb", "b.pdb"], True)
    assert events[1] == ("exporter_init", "out.csv", None, True, True)
    assert events[-1] == ("finalize",)
    out = capsys.readouterr().out
    assert out.startswith("\n=== 2FAST2RELAX : RELAX (BATCH, 2 STRUCTURES) ===\n\n")
    assert "=== [1/2] a.pdb ===\n\n" in out
    assert "=== [2/2] b.pdb ===\n\n" in out
    assert "=== BATCH SUMMARY ===\n\n" in out
    assert "> Completed : 2/2 structures" in out
    assert "> Export    : out.csv (2 rows)" in out
    assert "> Elapsed   : " in out
    assert out.endswith("\n\n")
    assert not out.endswith("\n\n\n")
    assert "\n\n\n" not in out
