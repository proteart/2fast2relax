# tests/ — Sector Source of Truth

## 1. Sector Role & Runtime Dependencies

`tests/` houses pure-Python architecture/unit/regression suites plus marker-gated OpenMM, PyRosetta, and opt-in end-to-end audit checks.

- **Runtime dependencies:** Pure-Python CI requires `pytest`, `numpy`, and `scipy`. Tests requiring `openmm` or `pyrosetta` are marked accordingly and deselected cleanly under `-m "not pyrosetta and not openmm"`.

## 2. Directory Inventory

| File | Markers | Coverage Scope |
| --- | --- | --- |
| `conftest.py` | `—` | Registers `--audit-*` CLI options, auto-skips `@pytest.mark.audit` unless `--audit-offline`/`--audit-online` is given (errors if both), formats non-quiet pytest terminal spacing, and provides `import_with_pyrosetta_stub`. |
| `test_architecture.py` | Pure + `openmm`, `pyrosetta` | Enforces `engine` downward DAG, full-AST 4-package layer boundaries and per-protocol allowlists, lazy `engine` imports, `engine.__all__` parity, `setup` decomposed helpers, `pyproject.toml`/`protocols` sync, and sector `AGENTS.md` manifest sync. |
| `test_audit.py` | Pure + `openmm`, `pyrosetta`, `audit` | Unit tests for `protocols.audit`, `protocols.patch`, and `core.nodes` (geometry, CLI validation, log contracts, physics bounds, streaming suppression, export collection, `--all` summaries) plus opt-in `test_audit`. |
| `test_cif.py` | `openmm` | Tests `setup.solvate._sanitize_openmm_cif_lines` occupancy normalization, `_struct_conn` filtering, quench relaxation, and `--solvation off --addh off` bare-water preservation. |
| `test_cli.py` | Pure | Tests `core.cli` parsers, output resolution, glob escaping, execution flags, relax scales, standardized CLI flags, and `--ligand-params` error paths. |
| `test_config.py` | Pure + `pyrosetta` | Tests frozen `ConstraintConfig`/`RelaxConfig`, `validate_relax_cli_args`, `extract_prepare_kwargs`, universal CLI padding contracts, and `run_batch_cli` lifecycle. |
| `test_console.py` | Pure | Tests `core.console` formatters (`section`, `protocol_banner`, multi-line `kv_block`, `warn`, `join_parts`, `format_table`, `StreamTable`) and `conftest.py` pytest terminal formatting. |
| `test_merge.py` | Pure | Tests `protocols.merge` determinism, directory/file exclusions, binary and broken-symlink skipping, idempotent overwrite/self-exclusion, CLI banner padding, `--quiet` 0-byte stdout, and missing-root exit handling. |
| `test_params.py` | `openmm` | Tests `setup.params` dihedral/ICOOR round-trip math and `parse_rosetta_params`. |
| `test_physics.py` | Pure + `openmm`, `pyrosetta` | Physics-invariant guardrails pinning core physical constants, torsion/Cartesian score weights, coordinate restraint scaling/anchoring, tether scaling, OpenMM PBC wrapping/metal variants/quench mass selection/PTM charges, and PyRosetta water pruning, `CYZ`/`HIS_D` patching, additive interface $\Delta G$, and `--tether` pull physics. |
| `test_primitives.py` | Pure | Tests `engine.primitives` math/parsers/ranking and all `engine.export` `build_*_export` schemas (including `score --ddg`). |
| `test_reformat.py` | `openmm` | Tests `setup.reformat.sanitize_raw_pdb` and `prepare_cleaned_solute` (AltLocs, waters, 5'-phosphate strip, gap splitting, chromophore `CONECT`, NaN/0-occ, grid-node sanitization, repaired-atom tracking). |
| `test_regressions.py` | Pure + `openmm`, `pyrosetta` | Regression coverage for formatting, residue sets, digit-chain parsing, interface overlap rejection, `ref_pose` base-pair and chromophore-link constraints, `_sanitize_rosetta_cif_lines`, live PyRosetta `_dump_pose_to_string()`/`dump_final_pose()`, non-protein RMSD fallbacks, fail-fast CLI/API validation, `init_pyrosetta` warning gating, `constraint_log_mode` decoupling, flat-kwarg > config precedence, `eff_record_history` dry-scoring gating, batch output collision checks, direct `dump_all_dir` overrides, and disulfide-safe subposes. |
| `test_reporting.py` | Pure | Tests `engine.reporting` summary/banner formatters and report printers, `format_export_summary`, `BatchExporter`, silent `init_pyrosetta`, warning gating, chain-prefixed `metal_swaps`, single-pose score `"terms"`, and protocol `OUTPUT`/`StreamTable` contracts. |

## 3. Import Rules & Layer Boundaries

- **Fixtures & stubs:** Prefer the shared `import_with_pyrosetta_stub` fixture in `conftest.py` when testing PyRosetta-adjacent import/validation paths in pure-Python CI.
- **Offline geometry:** Import `core.nodes` directly (`build_mock_pdb`, `NODES`, `MOCK_AUDIT_NODES`).
- **Ruff ignore:** `pyproject.toml` ignores `E402` inside `tests/*.py` to allow marker/import ordering when needed.

## 4. Public Exports & API Surface

- **`conftest.py`:** `pytest_addoption`, `pytest_collection_modifyitems`, `pytest_configure`, and the `import_with_pyrosetta_stub` fixture.
- **`test_architecture.py`:** Authoritative constants `LAYERS`, `SETUP_LAYERS`, `PROTOCOL_MODULES`, `PROTOCOL_ALLOWED_PACKAGES`, and helper `_load_pyproject_packaging`.

## 5. Task Routing ("Where to Edit")

- **Add a new layer rule, export check, or manifest check:** Edit `test_architecture.py`.
- **Add a new OpenMM or PyRosetta test:** Place in the matching `test_*.py` module, decorate with `@pytest.mark.openmm` and/or `@pytest.mark.pyrosetta`, and import heavy packages inside the test/fixture body.
- **Add audit harness options or fixtures:** Edit `conftest.py` and `test_audit.py`.

## 6. Critical Invariants & Gotchas

- **Never call `pytest.importorskip` at module top level:** Always decorate heavy tests with `@pytest.mark.openmm` / `@pytest.mark.pyrosetta` and defer `pytest.importorskip(...)` and heavy imports inside fixtures or test bodies so `pytest -v -m "not pyrosetta and not openmm"` deselects them cleanly with zero collection skips.
- **Opt-in audit gating:** `@pytest.mark.audit` skips by default unless `--audit-offline` or `--audit-online` is passed; passing both raises `pytest.UsageError`.
- **Architecture test parity:** `test_sector_agents_manifests_in_sync` enforces root router links, sector firewall/sync footers, two-way `.py` inventory parity, `[project.scripts]` parity in `protocols/AGENTS.md`, and exact `L{layer}` table parity in `setup/AGENTS.md` and `engine/AGENTS.md`.
- **Python 3.10 TOML fallback:** `_load_pyproject_packaging` in `test_architecture.py` falls back to regex parsing when `tomllib`/`tomli` are unavailable on Python 3.10.
- **Keep test suites free of repo residue:** Write temporary test artifacts exclusively to `tmp_path`.

## 7. Verification Commands

```bash
ruff check .
ruff format --check .
pytest -v -m "not pyrosetta and not openmm"
pytest -v tests/test_physics.py
pytest -v
pytest -v -m audit --audit-offline --audit-verbosity all --audit-seed 42
```

---
*Sync rule: When modifying files, exports, rules, or gotchas in this folder, update this `AGENTS.md` in the same commit.*
