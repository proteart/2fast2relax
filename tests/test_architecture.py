from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT_DIR / "engine"

LAYERS = {
    "config": 0,
    "structures": 0,
    "primitives": 0,
    "constraints": 1,
    "operations": 2,
    "reporting": 3,
    "export": 3,
    "scoring": 4,
    "prepare": 5,
    "relaxation": 5,
    "mutagenesis": 6,
    "runner": 6,
}

SETUP_LAYERS = {
    "reformat": 0,
    "params": 1,
    "solvate": 2,
}

EXPECTED_EXPORTS = {
    "BatchExporter",
    "ConstraintConfig",
    "RelaxConfig",
    "_aligned_ca_rmsd",
    "_aligned_ca_rmsd_by_pdb_key",
    "_build_remark3_lines",
    "_format_mutation_table",
    "_parse_site_fields",
    "_pose_solute_chains",
    "_residue_display_label",
    "_sanitize_for_json",
    "_score_subpose_with_map",
    "aggregate_group_interface_residues",
    "apply_point_mutations",
    "apply_smallshear_moves",
    "build_dissociate_export",
    "build_dock_export",
    "build_interface_sampling_setup",
    "build_movemap",
    "build_mutate_export",
    "build_packer_task",
    "build_relax_export",
    "build_sample_interface_export",
    "build_score_export",
    "build_separated_interface_dict",
    "collect_group_interface_residues",
    "compare_interface_metrics",
    "compute_contact_delta_metrics",
    "compute_dissociation_metrics",
    "compute_dock_metrics",
    "compute_interface_metrics",
    "compute_mutation_shell_residues",
    "compute_patch_normal_frame",
    "compute_per_residue_energies",
    "compute_pose_ddg",
    "compute_rmsd_metrics",
    "create_base_scorefunctions",
    "delete_residues_fast",
    "discover_fixed_chromophore_remarks",
    "discover_rosetta_params",
    "dump_final_pose",
    "dump_prepared_pose",
    "emit_export",
    "extract_subpose_by_chains",
    "extract_subpose_by_residues",
    "format_constraints_summary",
    "format_elapsed",
    "format_prep_summary_lines",
    "format_rmsd_summary_lines",
    "format_sidechain_summary",
    "format_table",
    "get_coordinating_residues",
    "get_group_centroid",
    "get_jump_downstream_residues",
    "get_jump_map",
    "get_mutation_wt_baseline",
    "get_pocket_residues",
    "get_residue_sets",
    "get_residues_by_chain",
    "get_residues_within_cutoff",
    "get_secondary_structure",
    "get_solute_chains",
    "is_chromophore",
    "is_ligand",
    "is_metal",
    "is_ptm",
    "is_water",
    "make_dry_pose",
    "open_text_maybe_gz",
    "parse_aa_list",
    "parse_mutate_variants",
    "parse_saturate_groups",
    "partition_interface_waters",
    "pdb_labels_to_indices",
    "perturb_jump",
    "print_dissociation_summary_report",
    "print_dock_summary_report",
    "print_interface_comparison",
    "print_interface_iteration_report",
    "print_interface_summary_report",
    "print_mutation_ensemble_report",
    "print_per_residue_energy_report",
    "print_pose_ddg_report",
    "print_rmsd_report",
    "rank_dock_poses",
    "refresh_sidechain_info",
    "reset_score_weights",
    "residue_composition",
    "residue_pdb_key",
    "resolve_base_scorefunctions",
    "resolve_clone_interface_setup",
    "resolve_dump_all_dir",
    "resolve_interface_chains",
    "resolve_mobility_selection",
    "resolve_mutation_token",
    "resolve_relax_schedule",
    "resolve_scorefunction_names",
    "resolve_site_token",
    "resolve_smallshear_scale",
    "run_batch_cli",
    "run_constrained_relax",
    "run_full_relax",
    "run_interface_relax",
    "run_local_relax",
    "run_minimization",
    "run_repacking",
    "score_and_report_dry",
    "score_pose_dry",
    "score_subpose_chains",
    "score_subpose_residues",
    "select_jumps",
    "separate_jump",
    "sinusoidal_ramp",
    "strip_virtual_root",
    "validate_mutation_target",
    "write_csv_export",
    "write_json_export",
}

PROTOCOL_MODULES = [
    "process",
    "relax",
    "score",
    "mutate",
    "sample",
    "dissociate",
    "dock",
    "cyzpatch",
    "audit",
    "merge",
]


@pytest.mark.pyrosetta
def test_engine_all_parity() -> None:
    pytest.importorskip("pyrosetta")
    import engine

    exported = set(engine.__all__)
    assert exported == EXPECTED_EXPORTS
    for name in EXPECTED_EXPORTS:
        assert hasattr(engine, name), f"Missing export: {name}"


def test_engine_strict_downward_imports() -> None:
    for mod_name, src_layer in LAYERS.items():
        path = PKG_DIR / f"{mod_name}.py"
        assert path.is_file(), f"Missing submodule {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "engine", (
                    f"{mod_name}.py must not import from converger 'engine'"
                )
                if node.module.startswith("engine."):
                    target = node.module.split(".", 1)[1]
                    assert target in LAYERS, f"Unknown sibling {target} in {mod_name}.py"
                    assert LAYERS[target] < src_layer, (
                        f"Non-downward import in {mod_name}.py (L{src_layer}) -> "
                        f"{target}.py (L{LAYERS[target]})"
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("engine"), (
                        f"Avoid direct package import {alias.name} in {mod_name}.py"
                    )


@pytest.mark.pyrosetta
@pytest.mark.openmm
def test_submodules_and_top_level_scripts_import_cleanly() -> None:
    pytest.importorskip("pyrosetta")
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    pytest.importorskip("scipy")
    for mod_name in LAYERS:
        importlib.import_module(f"engine.{mod_name}")
    for mod_name in (
        "core",
        "core.cif",
        "core.constants",
        "core.console",
        "core.cli",
        "core.grid_nodes",
        "setup",
        "setup.reformat",
        "setup.params",
        "setup.solvate",
        "protocols",
    ):
        importlib.import_module(mod_name)

    for mod_name in PROTOCOL_MODULES:
        importlib.import_module(f"protocols.{mod_name}")


def _iter_imported_modules(nodes) -> list[str]:
    modules: list[str] = []
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
    return modules


PROTOCOL_ALLOWED_PACKAGES: dict[str, set[str]] = {
    "process": {"core", "setup"},
    "relax": {"core", "engine"},
    "score": {"core", "engine"},
    "mutate": {"core", "engine"},
    "sample": {"core", "engine"},
    "dissociate": {"core", "engine"},
    "dock": {"core", "engine"},
    "cyzpatch": {"core"},
    "audit": {"core"},
    "merge": {"core"},
}


def test_four_package_layer_boundaries() -> None:
    internal_packages = {"core", "setup", "engine", "protocols"}

    # core/ must never import setup, engine, or protocols anywhere (full AST, incl. lazy imports).
    for path in (ROOT_DIR / "core").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _iter_imported_modules(ast.walk(tree)):
            top_pkg = mod.split(".", 1)[0]
            assert top_pkg not in ("setup", "engine", "protocols"), (
                f"core/{path.name} must not import {mod}"
            )

    # setup/ must never import engine or protocols and must obey downward order
    for mod_name, src_layer in SETUP_LAYERS.items():
        path = ROOT_DIR / "setup" / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _iter_imported_modules(ast.walk(tree)):
            assert not mod.startswith(("engine", "protocols")), (
                f"setup/{mod_name}.py must not import {mod}"
            )
            if mod.startswith("setup."):
                target = mod.split(".", 1)[1]
                assert SETUP_LAYERS[target] < src_layer, (
                    f"Non-downward setup import: {mod_name} -> {target}"
                )

    # engine/ must never import protocols
    for path in PKG_DIR.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for mod in _iter_imported_modules(ast.walk(tree)):
            assert not mod.startswith("protocols"), f"engine/{path.name} must not import {mod}"

    # protocols/: enforce explicit per-module internal-package allowlists (full AST)
    assert set(PROTOCOL_ALLOWED_PACKAGES) == set(PROTOCOL_MODULES)
    for mod_name in PROTOCOL_MODULES:
        path = ROOT_DIR / "protocols" / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed = PROTOCOL_ALLOWED_PACKAGES[mod_name]
        for mod in _iter_imported_modules(ast.walk(tree)):
            top_pkg = mod.split(".", 1)[0]
            if top_pkg in internal_packages:
                assert top_pkg in allowed, (
                    f"protocols/{mod_name}.py must not import {mod} (allowed: {sorted(allowed)})"
                )


@pytest.mark.openmm
def test_setup_decomposed_helpers_present() -> None:
    pytest.importorskip("openmm")
    pytest.importorskip("pdbfixer")
    reformat = importlib.import_module("setup.reformat")
    for fn in (
        "_extract_model_records",
        "_group_and_filter_residues",
        "_detect_polymer_chromophores",
        "_segment_chains",
        "_serialize_pdb_with_conect",
    ):
        assert callable(getattr(reformat, fn)), f"Missing helper reformat.{fn}"

    params = importlib.import_module("setup.params")
    for fn in (
        "_choose_root_triple",
        "_build_icoor_tree",
        "_format_params_text",
        "_scan_unknown_links",
        "_resolve_ligand_mol",
        "_harmonize_ligand_copy",
        "_register_forcefield_template",
        "_emit_params_file",
    ):
        assert callable(getattr(params, fn)), f"Missing helper params.{fn}"


def test_engine_lazy_import_no_pyrosetta() -> None:
    import engine

    assert set(engine._SYMBOL_MAP) == set(engine.__all__)
    assert set(engine.__all__) == EXPECTED_EXPORTS

    code = (
        "import sys; "
        "from engine import ("
        "ConstraintConfig, RelaxConfig, format_table, print_rmsd_report, "
        "format_constraints_summary, format_rmsd_summary_lines, format_prep_summary_lines, "
        "is_water, is_metal, is_ligand, is_chromophore, "
        "sinusoidal_ramp, resolve_smallshear_scale, resolve_relax_schedule, "
        "rank_dock_poses, compute_dissociation_metrics, "
        "parse_mutate_variants, parse_saturate_groups, parse_aa_list, "
        "_parse_site_fields, _residue_display_label, "
        "build_score_export, build_mutate_export, build_sample_interface_export, "
        "run_batch_cli"
        "); "
        "assert 'pyrosetta' not in sys.modules, 'pyrosetta was imported eagerly'"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT_DIR, check=True)


def _load_pyproject_packaging(text: str) -> tuple[list[str], dict[str, str]]:
    if tomllib is not None:
        pyproject = tomllib.loads(text)
        include_pkgs = list(pyproject["tool"]["setuptools"]["packages"]["find"]["include"])
        scripts = dict(pyproject["project"]["scripts"])
        return include_pkgs, scripts

    section = ""
    include_pkgs: list[str] = []
    scripts: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        if section == "tool.setuptools.packages.find" and line.startswith("include"):
            _, rhs = line.split("=", 1)
            include_pkgs = re.findall(r'"([^"]+)"|\'([^\']+)\'', rhs)
            include_pkgs = [a or b for a, b in include_pkgs]
        elif section == "project.scripts" and "=" in line:
            key, val = line.split("=", 1)
            scripts[key.strip().strip("\"'")] = val.strip().strip("\"'")
    return include_pkgs, scripts


def test_packaging_entrypoints_in_sync() -> None:
    assert not (ROOT_DIR / "setup.py").exists(), "Obsolete setup.py should be removed"
    assert not (ROOT_DIR / "core" / "entrypoints.py").exists(), (
        "Obsolete core/entrypoints.py should be removed"
    )

    include_pkgs, scripts = _load_pyproject_packaging(
        (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert "protocols*" in include_pkgs, "protocols* missing from setuptools packages.find.include"
    script_mods: list[str] = []
    for cmd, target in scripts.items():
        assert target.startswith("protocols.") and target.endswith(":main"), (
            f"Script {cmd} target must match 'protocols.<mod>:main', got {target}"
        )
        script_mods.append(target[len("protocols.") : -len(":main")])

    assert len(script_mods) == len(PROTOCOL_MODULES)
    assert set(script_mods) == set(PROTOCOL_MODULES)

    protocols_dir = ROOT_DIR / "protocols"
    assert (protocols_dir / "__init__.py").is_file()
    actual_mods = {
        p.stem
        for p in protocols_dir.glob("*.py")
        if not (p.name.startswith("__") and p.name.endswith("__.py"))
    }
    assert actual_mods == set(PROTOCOL_MODULES)

    for mod_name in PROTOCOL_MODULES:
        tree = ast.parse((protocols_dir / f"{mod_name}.py").read_text(encoding="utf-8"))
        top_funcs = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert "main" in top_funcs, f"protocols/{mod_name}.py missing top-level def main()"


def _extract_markdown_section(text: str, heading: str) -> str:
    match = re.search(
        rf"^{re.escape(heading)}\s*$(.*?)(?=^## |\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"Missing section {heading!r}"
    return match.group(1)


def _assert_manifest_layers_in_sync(
    manifest_path: Path,
    expected_layers: dict[str, int],
) -> None:
    inv_section = _extract_markdown_section(
        manifest_path.read_text(encoding="utf-8"),
        "## 2. Directory Inventory",
    )
    table_lines = [ln.strip() for ln in inv_section.splitlines() if ln.strip().startswith("|")]
    assert len(table_lines) >= 3, f"Missing inventory table in {manifest_path}"

    headers = [cell.strip() for cell in table_lines[0].strip("|").split("|")]
    assert "Layer" in headers, f"Missing 'Layer' column in {manifest_path}"
    layer_col = headers.index("Layer")

    data_rows = [
        [cell.strip() for cell in ln.strip("|").split("|")]
        for ln in table_lines[2:]
        if ln.replace("|", "").replace("-", "").replace(":", "").strip()
        and len(ln.strip("|").split("|")) > layer_col
    ]
    for mod_name, expected_layer in expected_layers.items():
        token = f"`{mod_name}.py`"
        matches = [row for row in data_rows if any(token in cell for cell in row)]
        assert len(matches) == 1, (
            f"Expected exactly 1 inventory row for {token} in {manifest_path}, got {len(matches)}"
        )
        raw_layer = matches[0][layer_col].strip("` ").strip()
        assert raw_layer == f"L{expected_layer}", (
            f"Layer mismatch for {token} in {manifest_path}: "
            f"expected L{expected_layer}, got {raw_layer!r}"
        )


def test_sector_agents_manifests_in_sync() -> None:
    sectors = ("core", "setup", "engine", "protocols", "tests")
    forbidden_terms = ("repobot", "reclaimer", "forerunner", "great journey")
    sync_footer = (
        "*Sync rule: When modifying files, exports, rules, or gotchas in this folder, "
        "update this `AGENTS.md` in the same commit.*"
    )

    root_manifest = ROOT_DIR / "AGENTS.md"
    assert root_manifest.is_file(), "Missing root AGENTS.md"
    root_text = root_manifest.read_text(encoding="utf-8")
    for sector in sectors:
        assert f"{sector}/AGENTS.md" in root_text, (
            f"Root AGENTS.md missing route link to {sector}/AGENTS.md"
        )

    for sector in sectors:
        sector_dir = ROOT_DIR / sector
        manifest = sector_dir / "AGENTS.md"
        assert manifest.is_file(), f"Missing sector manifest: {manifest}"
        text = manifest.read_text(encoding="utf-8")
        assert text.strip(), f"Empty sector manifest: {manifest}"
        assert sync_footer in text, f"Missing sync-rule footer in {manifest}"
        low = text.lower()
        for term in forbidden_terms:
            assert term not in low, f"Unexpected persona term {term!r} in {manifest}"

        inv_section = _extract_markdown_section(text, "## 2. Directory Inventory")
        mentioned_py = set(re.findall(r"`([A-Za-z0-9_./-]+\.py)`", inv_section))
        direct_disk_py = {
            p.name
            for p in sector_dir.glob("*.py")
            if not (p.name.startswith("__") and p.name.endswith("__.py"))
        }
        missing_in_manifest = sorted(direct_disk_py - mentioned_py)
        assert not missing_in_manifest, (
            f"{manifest} missing direct .py entries in Directory Inventory: {missing_in_manifest}"
        )
        stale_entries = sorted(
            rel_py for rel_py in mentioned_py if not (sector_dir / rel_py).is_file()
        )
        assert not stale_entries, (
            f"{manifest} lists non-existent .py entries in Directory Inventory: {stale_entries}"
        )

    _include_pkgs, scripts = _load_pyproject_packaging(
        (ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    )
    protocols_text = (ROOT_DIR / "protocols" / "AGENTS.md").read_text(encoding="utf-8")
    missing_cmds = sorted(cmd for cmd in scripts if cmd not in protocols_text)
    assert not missing_cmds, (
        f"protocols/AGENTS.md missing console script entries from pyproject.toml: {missing_cmds}"
    )

    _assert_manifest_layers_in_sync(ROOT_DIR / "engine" / "AGENTS.md", LAYERS)
    _assert_manifest_layers_in_sync(ROOT_DIR / "setup" / "AGENTS.md", SETUP_LAYERS)
