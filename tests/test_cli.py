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
        assert resolve_execution_flags(score_only=True) == (False, False, False)
        assert resolve_execution_flags(pack_only=True) == (True, False, False)
        assert resolve_execution_flags(min_only=True) == (False, True, True)
        assert resolve_execution_flags(torsion_only=True) == (True, True, False)
        assert resolve_execution_flags(cartesian_only=True) == (True, False, True)
        assert resolve_execution_flags(backbone_only=True) == (False, True, True)

    def test_invalid_combinations(self) -> None:
        with pytest.raises(ValueError, match="sidechain"):
            resolve_execution_flags(sidechain_only=True, backbone_only=True)
        with pytest.raises(ValueError, match="score"):
            resolve_execution_flags(score_only=True, pack_only=True)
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
    def test_exclude_and_keep(self) -> None:
        out = normalize_prepare_kwargs({"exclude_waters": True, "threads": 2})
        assert out == {"threads": 2, "strip_all_waters": True, "strip_waters": False}

        out_keep = normalize_prepare_kwargs({"keep_waters": True})
        assert out_keep == {"strip_all_waters": False, "strip_waters": False}

    def test_conflicts(self) -> None:
        with pytest.raises(ValueError, match="exclude_waters and keep_waters"):
            normalize_prepare_kwargs({"exclude_waters": True, "keep_waters": True})
        with pytest.raises(ValueError, match="exclude_waters and score_waters"):
            normalize_prepare_kwargs({"exclude_waters": True, "score_waters": True})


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
