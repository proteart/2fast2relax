# core/ — Sector Source of Truth

## 1. Sector Role & Runtime Dependencies

`core/` is the shared Layer-0 foundation for `setup/`, `engine/`, and `protocols/`. It provides domain constants, `argparse` CLI flag builders and validators, shared batch orchestration, terminal formatting primitives, and carved offline test structures.

- **Runtime dependencies:** Python standard library only at module top level (no OpenMM, PDBFixer, RDKit, NumPy, SciPy, or PyRosetta imports).

## 2. Directory Inventory

| File | Responsibility |
| --- | --- |
| `__init__.py` | Exposes `cif`, `cli`, `console`, `constants`, and `grid_nodes` submodules via `__all__`. |
| `cif.py` | Pure-stdlib mmCIF line tokenizer (`tokenize_cif_line`) shared across `setup/`, `engine/`, and `protocols/`. |
| `constants.py` | Single source of truth for physical cutoffs, restraint tolerances/stddevs, score weights, `CHAIN_ID_POOL`, core residue/base maps (`WATER_RESIDUES`, `CHROMOPHORE_RESIDUES`, `NATIVE_PTM_RESIDUES`, `METAL_RESIDUES`, `COORDINATING_METAL_ELEMENTS`, `STRUCTURAL_METAL_ELEMENTS`, `WATSON_CRICK_PATTERNS`, `NUCLEIC_BASE_MAP`, `CANONICAL_AA_ORDER`, metal donor/residue sets), and protocol defaults. |
| `cli.py` | Shared `argparse` flag builders, WSL/path normalization, input/output resolution, ligand/keep-het/chain/residue parsers, scale/DOF/mode validators, and unique output collision checks. |
| `console.py` | Flush-oriented stdlib console formatters (`section`, `protocol_banner`, `kv_block`, `warn`, `join_parts`, `pluralize`, `format_table`, and `StreamTable`). |
| `grid_nodes.py` | Wheel-safe, stdlib-only carved experimental RCSB motif nodes (`NODES`, `MOCK_AUDIT_NODES`) and `build_mock_pdb` assembler used by offline tests and `2fast2relax-audit --offline`. |

## 3. Import Rules & Layer Boundaries

- **Allowed imports:** Python stdlib and `core.*` only.
- **Forbidden imports:** Never import `setup`, `engine`, or `protocols` anywhere in `core/*.py` (full AST including function-local imports, enforced by `tests/test_architecture.py:test_four_package_layer_boundaries`).

## 4. Public Exports & API Surface

- **`core/__init__.py`:** `cif`, `cli`, `console`, `constants`, `grid_nodes`.
- **`core/cif.py`:** `tokenize_cif_line`.
- **`core/cli.py`:**
  - Path & formatting utilities: `windows_to_wsl_path`, `is_cif_path`, `infer_output_ext`, `input_stem`, `format_elapsed`, `exclude_structure_suffixes`.
  - Input parsers: `parse_chain_group`, `parse_residue_labels`, `parse_ligand_smiles`, `parse_ligand_params`, `parse_keep_het`.
  - Flag builders: `add_input_pdb_flag`, `add_output_flag`, `add_output_format_flag`, `add_seed_flag`, `add_verbosity_flags`, `add_pyrosetta_prep_flags`, `add_constraint_scale_flags`, `add_minimizer_flags`, `add_relax_scale_flag`, `add_relax_scope_flag`, `add_smallshear_flag`, `add_interface_definition_flags`, `add_interface_jitter_flags`, `add_interface_protocol_relax_flags`, `add_tether_flags`, `add_io_directory_flags`, `add_export_flags`, `add_dump_all_flag`, `add_constraint_control_flags`, `add_mobility_flags`, `add_scorefunction_flag`, `add_execution_mode_flags`, `add_pull_mode_flag`, `add_reference_flag`, `add_ph_flag`.
  - Resolution & validation: `validate_relax_scale`, `validate_finite_float`, `validate_shell_cutoff`, `validate_positive_int`, `validate_interface_jitter_args`, `resolve_input_files`, `resolve_output_file`, `check_unique_output_paths`, `extract_prepare_kwargs`, `extract_constraint_kwargs`, `resolve_execution_flags`, `extract_protocol_mode`, `normalize_prepare_kwargs`, `validate_relax_cli_args`.
- **`core/console.py`:** `section`, `print_section`, `protocol_banner`, `print_protocol_banner`, `kv_block`, `print_kv_block`, `warn`, `print_warn`, `join_parts`, `pluralize`, `format_table`, `StreamTable`.
- **`core/constants.py`:** Module-level constant names (physical cutoffs, weights, defaults, `CHAIN_ID_POOL`, residue/metal/PTM sets).
- **`core/grid_nodes.py`:** `AtomTuple`, `NODES`, `MOCK_AUDIT_NODES`, `build_mock_pdb`.

## 5. Task Routing ("Where to Edit")

- **Add/change a shared CLI flag or pre-init validator:** Edit `core/cli.py`; update `engine/config.py` if it belongs on `ConstraintConfig`/`RelaxConfig`, and update `tests/test_cli.py` and `tests/test_config.py`.
- **Change banners, KV alignment, tables, or streaming layout:** Edit `core/console.py`; verify `tests/test_console.py` and `tests/test_reporting.py`.
- **Change cutoffs, restraint tolerances, score weights, or protocol defaults:** Edit `core/constants.py`; check dependent assertions in `tests/test_physics.py`, `tests/test_primitives.py`, `tests/test_config.py`, and `README.md`.
- **Change mmCIF line tokenization:** Edit `core/cif.py` (`tokenize_cif_line`); verify `tests/test_cif.py`, `tests/test_reformat.py`, `tests/test_regressions.py`, and `tests/test_audit.py`.
- **Modify offline audit / fixture geometry:** Edit `core/grid_nodes.py` (keep stdlib-only); verify `tests/test_audit.py` and `tests/test_physics.py`.

## 6. Critical Invariants & Gotchas

- **No legacy CLI shims:** `add_quiet_flag`, `--hydratation` (renamed to `--hydration`), and removed negated flags (`--no-pymol`, `--exclude-waters`, `--keep-waters`, `--no-deprotonate-metals`, `--full-relax`, `--no-dump`, `--exclude-wt`, `--no-solvation`, `--structural-waters`, `--no-addh`, `--no-emit-params`, `--keep-nonstandard`, `--keep-buffers`, `--strip-glycans`, `--strip-heterogens`, `--keep-heterogens`) must not be reintroduced. Use `add_verbosity_flags`, `add_relax_scope_flag`, and the standardized choice flags.
- **`float | None` from `_parse_scale_or_off`:** Passing `off` disables a constraint class by returning `None`. Downstream callers in `engine/` and `protocols/` must accept `float | None` without assuming a numeric float.
- **Callback-based bare-path parsing in `parse_ligand_params`:** `parse_ligand_params` accepts an optional `parse_params_fn` callback (passed by `protocols/process.py`) to infer `name3` from bare `.params` paths without importing `setup.params` into `core/`.
- **Universal CLI padding & flush KV continuations:** `print_protocol_banner` defaults to `leading_blank=True`; non-quiet entrypoints emit one leading blank line and one trailing blank line with no triple newlines (`\n\n\n`). `kv_block` indents multi-line continuation lines flush under the value start (no `>` or `:` on continuations) and omits `None`/empty rows.
- **`format_table` rule width & trimming:** `format_table` computes `rule_len` from the un-trimmed formatted header (`len(raw_header)`), leaves the final column unpadded when `alignments=None`, and right-trims emitted header/data/footer lines.
- **Batch input globbing:** `resolve_input_files` scans `--input-directory` using `glob.glob(os.path.join(glob.escape(dir_path), "*"))` (escaping glob metacharacters in directory names), filters by lowercased extensions and excluded suffixes, and fails fast if both or neither of `input_pdb` and `input_directory` are supplied.
- **Wheel-safe offline nodes:** `core/grid_nodes.py` must stay stdlib-only and packaged inside `core/` because `2fast2relax-audit --offline` imports it from installed wheels.
- **No `core/entrypoints.py`:** That legacy shim is forbidden by `tests/test_architecture.py:test_packaging_entrypoints_in_sync`.

## 7. Verification Commands

```bash
ruff check .
ruff format --check .
pytest -v tests/test_cli.py tests/test_console.py tests/test_architecture.py
```

---
*Sync rule: When modifying files, exports, rules, or gotchas in this folder, update this `AGENTS.md` in the same commit.*
