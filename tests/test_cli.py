from __future__ import annotations

import os
from pathlib import Path

import pytest

from core.cli import (
    exclude_structure_suffixes,
    normalize_prepare_kwargs,
    parse_chain_group,
    parse_ligand_params,
    parse_ligand_smiles,
    parse_residue_labels,
    resolve_execution_flags,
    resolve_output_file,
    validate_relax_scale,
)


class TestParseChainGroup:
    def test_empty_and_none(self) -> None:
        assert parse_chain_group(None) == []
        assert parse_chain_group([]) == []

    def test_comma_space_and_compact(self) -> None:
        assert parse_chain_group(["A,B", "CD", "B"]) == ["A", "B", "C", "D"]
        assert parse_chain_group([" A , B ", "C"]) == ["A", "B", "C"]


class TestParseResidueLabels:
    def test_empty_and_dedup(self) -> None:
        assert parse_residue_labels(None) == []
        assert parse_residue_labels(["E166,F85", "A:10", "E166"]) == ["E166", "F85", "A:10"]


class TestParseLigandSmiles:
    def test_valid(self) -> None:
        assert parse_ligand_smiles(["lig=CCO", " ATP = c1ccccc1 "]) == {
            "LIG": "CCO",
            "ATP": "c1ccccc1",
        }

    def test_invalid_missing_equals(self) -> None:
        with pytest.raises(ValueError, match="Expected format"):
            parse_ligand_smiles(["LIG_CCO"])


class TestResolveOutputFile:
    def test_default_suffix_auto_pdb_and_cif(self, tmp_path: Path) -> None:
        pdb_in = str(tmp_path / "prot.pdb.gz")
        cif_in = str(tmp_path / "prot.mmcif")
        assert resolve_output_file(pdb_in, None, None, "_relaxed") == str(
            tmp_path / "prot_relaxed.pdb"
        )
        assert resolve_output_file(cif_in, None, None, "_relaxed") == str(
            tmp_path / "prot_relaxed.cif"
        )
        assert resolve_output_file(pdb_in, None, None, "_relaxed", output_format="cif") == str(
            tmp_path / "prot_relaxed.cif"
        )

    def test_explicit_output_and_output_dir(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "out"
        res = resolve_output_file("in.pdb", "custom.pdb", str(out_dir), "_relaxed")
        assert res == os.path.join(str(out_dir), "custom.pdb")
        assert out_dir.is_dir()

        abs_out = str(tmp_path / "abs.pdb")
        assert resolve_output_file("in.pdb", abs_out, str(out_dir), "_relaxed") == abs_out


class TestResolveExecutionFlags:
    def test_default_full(self) -> None:
        assert resolve_execution_flags() == (True, True, True)

    def test_modes(self) -> None:
        assert resolve_execution_flags(pack_only=True) == (True, False, False)
        assert resolve_execution_flags(min_only=True) == (False, True, True)
        assert resolve_execution_flags(torsion_only=True) == (True, True, False)
        assert resolve_execution_flags(cartesian_only=True) == (True, False, True)
        assert resolve_execution_flags(backbone_only=True) == (False, True, True)

    def test_invalid_combinations(self) -> None:
        with pytest.raises(ValueError, match="sidechain"):
            resolve_execution_flags(sidechain_only=True, backbone_only=True)
        with pytest.raises(ValueError, match="pack"):
            resolve_execution_flags(pack_only=True, min_only=True)
        with pytest.raises(ValueError, match="pack"):
            resolve_execution_flags(pack_only=True, backbone_only=True)
        with pytest.raises(ValueError, match="smallshear"):
            resolve_execution_flags(smallshear=-0.5)
        with pytest.raises(ValueError, match="smallshear"):
            resolve_execution_flags(sidechain_only=True, smallshear=1.0)
        with pytest.raises(ValueError, match="torsion"):
            resolve_execution_flags(torsion_only=True, cartesian_only=True)


class TestValidateRelaxScale:
    def test_valid(self) -> None:
        assert validate_relax_scale(1) == 1
        assert validate_relax_scale(4) == 4

    def test_invalid(self) -> None:
        with pytest.raises(TypeError):
            validate_relax_scale(True)
        with pytest.raises(TypeError):
            validate_relax_scale(1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            validate_relax_scale(0)
        with pytest.raises(ValueError):
            validate_relax_scale(-2)


class TestExcludeStructureSuffixes:
    def test_expansion(self) -> None:
        res = exclude_structure_suffixes("_relaxed", "_docked.pdb")
        assert res == (
            "_relaxed.pdb",
            "_relaxed.pdb.gz",
            "_relaxed.cif",
            "_relaxed.cif.gz",
            "_relaxed.mmcif",
            "_docked.pdb",
            "_docked.pdb.gz",
            "_docked.cif",
            "_docked.cif.gz",
            "_docked.mmcif",
        )


class TestNormalizePrepareKwargs:
    def test_waters_modes(self) -> None:
        assert normalize_prepare_kwargs({"threads": 2}) == {"threads": 2, "waters": "structural"}
        assert normalize_prepare_kwargs({"waters": "all"}) == {"waters": "all"}
        assert normalize_prepare_kwargs({"waters": "none"}) == {"waters": "none"}
        assert normalize_prepare_kwargs({"waters": "STRUCTURAL"}) == {"waters": "structural"}

    def test_conflicts_and_invalid(self) -> None:
        with pytest.raises(ValueError, match="Invalid waters"):
            normalize_prepare_kwargs({"waters": "invalid"})
        with pytest.raises(ValueError, match="waters='none' with score_waters=True"):
            normalize_prepare_kwargs({"waters": "none", "score_waters": True})


class TestStandardizedCliFlags:
    def test_no_add_quiet_flag_shim(self) -> None:
        import core.cli as cli_mod

        assert not hasattr(cli_mod, "add_quiet_flag")

    def test_pyrosetta_prep_flags(self) -> None:
        import argparse
        import contextlib
        import io

        from core.cli import add_pyrosetta_prep_flags, add_verbosity_flags, extract_prepare_kwargs

        parser = argparse.ArgumentParser()
        prep = add_pyrosetta_prep_flags(parser)
        add_verbosity_flags(prep)

        default_kw = extract_prepare_kwargs(parser.parse_args([]))
        assert default_kw["waters"] == "structural"
        assert default_kw["use_pymol"] is False
        assert default_kw["deprotonate_coordinating"] is True

        custom_kw = extract_prepare_kwargs(
            parser.parse_args(["--waters", "all", "--deprotonation", "off", "--pymol"])
        )
        assert custom_kw["waters"] == "all"
        assert custom_kw["use_pymol"] is True
        assert custom_kw["deprotonate_coordinating"] is False

        with pytest.raises(ValueError, match="--waters none with --score-waters"):
            extract_prepare_kwargs(parser.parse_args(["--waters", "none", "--score-waters"]))

        for legacy in (
            "--no-pymol",
            "--exclude-waters",
            "--keep-waters",
            "--no-deprotonate-metals",
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                contextlib.redirect_stdout(io.StringIO()),
                pytest.raises(SystemExit),
            ):
                parser.parse_args([legacy])

    def test_relax_scope_flag(self) -> None:
        import argparse
        import contextlib
        import io

        from core.cli import add_relax_scope_flag

        p1 = argparse.ArgumentParser()
        add_relax_scope_flag(p1, choices=("local", "full"), default="local")
        assert p1.parse_args([]).relax == "local"
        assert p1.parse_args(["--relax", "full"]).relax == "full"
        with (
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(io.StringIO()),
            pytest.raises(SystemExit),
        ):
            p1.parse_args(["--relax", "none"])

        p2 = argparse.ArgumentParser()
        add_relax_scope_flag(
            p2, choices=("none", "local", "full"), default="none", optional_const="local"
        )
        assert p2.parse_args([]).relax == "none"
        assert p2.parse_args(["--relax"]).relax == "local"
        assert p2.parse_args(["--relax", "full"]).relax == "full"

    def test_execution_mode_flag_rejects_score(
        self,
        monkeypatch: pytest.MonkeyPatch,
        import_with_pyrosetta_stub,
    ) -> None:
        import argparse
        import contextlib
        import io
        import sys

        from core.cli import add_execution_mode_flags

        parser = argparse.ArgumentParser()
        add_execution_mode_flags(parser)
        for valid_mode in ("full", "pack", "minimize", "torsion", "cartesian"):
            assert parser.parse_args(["--mode", valid_mode]).mode == valid_mode
        with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parser.parse_args(["--mode", "score"])

        for proto in ("relax", "mutate", "sample", "dissociate", "dock"):
            mod = import_with_pyrosetta_stub(f"protocols.{proto}")
            monkeypatch.setattr(sys, "argv", [f"2fast2relax-{proto}", "in.pdb", "--mode", "score"])
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf), pytest.raises(SystemExit) as exc:
                mod.main()
            assert exc.value.code == 2
            assert "invalid choice: 'score'" in err_buf.getvalue()

    def test_protocol_flag_names_via_ast(self) -> None:
        import ast

        def _string_constants(rel_path: str) -> set[str]:
            tree = ast.parse(Path(rel_path).read_text(encoding="utf-8"))
            return {
                node.value
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
            }

        process_strs = _string_constants("protocols/process.py")
        for flag in (
            "--solvation",
            "--waters",
            "--hydration",
            "--addh",
            "--params",
            "--nonstandards",
            "--buffers",
            "--glycans",
            "--heterogens",
            "--whitelist",
        ):
            assert flag in process_strs, f"Missing {flag} in protocols/process.py"
        for legacy in (
            "--hydratation",
            "--no-solvation",
            "--keep-waters",
            "--structural-waters",
            "--no-addh",
            "--no-emit-params",
            "--keep-nonstandard",
            "--keep-buffers",
            "--strip-glycans",
            "--strip-heterogens",
            "--keep-heterogens",
        ):
            assert legacy not in process_strs, f"Legacy {legacy} still in protocols/process.py"

        # Verify protocols/process.py passes a process-specific verbose_help (not PyRosetta default)
        process_tree = ast.parse(Path("protocols/process.py").read_text(encoding="utf-8"))
        verbosity_calls = [
            node
            for node in ast.walk(process_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "add_verbosity_flags"
        ]
        assert len(verbosity_calls) == 1
        verbose_help_kw = [kw for kw in verbosity_calls[0].keywords if kw.arg == "verbose_help"]
        assert len(verbose_help_kw) == 1
        assert isinstance(verbose_help_kw[0].value, ast.Constant)
        help_text = str(verbose_help_kw[0].value.value)
        assert "sanitization" in help_text.lower()
        assert "score decomposition" not in help_text.lower()
        assert "restraint" not in help_text.lower()

        mutate_strs = _string_constants("protocols/mutate.py")
        for flag in ("--dump", "--wildtype"):
            assert flag in mutate_strs, f"Missing {flag} in protocols/mutate.py"
        for legacy in ("--no-dump", "--exclude-wt"):
            assert legacy not in mutate_strs, f"Legacy {legacy} still in protocols/mutate.py"

        for mod in ("sample", "dissociate", "dock"):
            mod_strs = _string_constants(f"protocols/{mod}.py")
            assert "--full-relax" not in mod_strs, f"Legacy --full-relax still in {mod}.py"


class TestParseLigandParams:
    def test_valid_explicit_prefix(self, tmp_path: Path) -> None:
        p = tmp_path / "lig.params"
        p.write_text("NAME LIG\n", encoding="utf-8")
        assert parse_ligand_params(None) == {}
        assert parse_ligand_params([f"lig={p}"]) == {"LIG": str(p)}

    def test_blank_prefix_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected format"):
            parse_ligand_params(["=foo.params"])

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            parse_ligand_params([f"LIG={tmp_path / 'missing.params'}"])
