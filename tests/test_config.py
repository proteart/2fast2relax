from __future__ import annotations

import argparse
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
    with pytest.raises(SystemExit):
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
    assert cfg.score_only is False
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
    assert kw["score_only"] is False
    assert kw["torsion_only"] is True

    kw_no_score = cfg.as_kwargs(include_score_only=False)
    assert "score_only" not in kw_no_score
    assert kw_no_score["torsion_only"] is True

    kw_no_modes = cfg.as_kwargs(include_mode_flags=False)
    for mode_key in ("score_only", "pack_only", "min_only", "torsion_only", "cartesian_only"):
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
    # Valid namespace passes cleanly
    valid = argparse.Namespace(
        interface_cutoff=5.0,
        relax_scale=2,
        torsion_iterations=50,
        cartesian_iterations=25,
        tolerance=1e-4,
        top=10,
        min_ddg=0.05,
        tether_stddev=5.0,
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
    assert "=== 2FAST2RELAX : RELAX (BATCH, 2 STRUCTURES) ===\n\n" in out
    assert "=== [1/2] a.pdb ===\n\n" in out
    assert "=== [2/2] b.pdb ===\n\n" in out
    assert "=== BATCH SUMMARY ===\n\n" in out
    assert "> Completed : 2/2 structures" in out
    assert "> Export    : out.csv (2 rows)" in out
    assert "> Elapsed   : " in out
    assert "\n\n\n" not in out
