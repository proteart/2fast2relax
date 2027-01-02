# protocols/ — Sector Source of Truth

## 1. Sector Role & Runtime Dependencies

`protocols/` implements the installable CLI commands (`[project.scripts]` in `pyproject.toml`) and Python protocol entrypoints.

- **Runtime dependencies:** Isolated per module so OpenMM, PyRosetta, standalone spec lookup, and stdlib subprocess stress tests do not pull in unrelated heavy dependencies.

## 2. Directory Inventory

| File | Console Command | Deps | Default Output Suffix / Artifacts | Export Builder |
| --- | --- | --- | --- | --- |
| `__init__.py` | `—` | None | Empty package marker (no eager imports). | `—` |
| `process.py` | `2fast2relax-process` | `core.*`, `setup.*` | `<stem>_processed.<ext>` + `<output_stem>_<RES>.params` (`REMARK 1/2/3`). | `—` |
| `relax.py` | `2fast2relax-relax` | `core.*`, `engine.*` | `<stem>_relaxed.<ext>` (`--dump-all` writes `<stem>_cycleXX_relaxed.<ext>`). | `build_relax_export` |
| `score.py` | `2fast2relax-score` | `core.*`, `engine.*` | Console report only (optional `--ddg` comparison). | `build_score_export` |
| `mutate.py` | `2fast2relax-mutate` | `core.*`, `engine.*` | Single variant `<stem>_<tag>.<ext>`; multi-variant/`--saturate` `<stem>_mutants/`. | `build_mutate_export` |
| `sample.py` | `2fast2relax-sample` | `core.*`, `engine.*` | `--dump-all` writes `<stem>_cloneXX_sampled.<ext>`. | `build_sample_interface_export` |
| `dissociate.py` | `2fast2relax-dissociate` | `core.*`, `engine.*` | `--dump-all` writes `<stem>_cloneXX_dY.YY_dissociated.<ext>`. | `build_dissociate_export` |
| `dock.py` | `2fast2relax-dock` | `core.*`, `engine.*` | Top-ranked `<stem>_docked.<ext>` (plus ranked clones on `--dump-all`). | `build_dock_export` |
| `patch.py` | `2fast2relax-cyz-correction` | Spec lookup + lazy `pyrosetta` fallback | Patches/reverts PyRosetta database `CYZ.params` with `CYZ.params.bak` backup. | `—` |
| `audit.py` | `2fast2relax-audit` | Stdlib + `core.*` (subprocesses) | Logs (`01_cyz_check.log`..`08_dissociate.log`), structures, `mock_scenario.json` (`--offline`), and `03_relax`..`08_dissociate` CSV/JSON exports. | Subprocess runner |
| `merge.py` | `2fast2relax-merge` | Stdlib + `core.*` | `<repo_root>/2fast2relax_merged.txt` (or `--output`). | `—` |

## 3. Import Rules & Layer Boundaries

- **`process.py`:** Uses `core.*` and `setup.*`; never imports `engine`.
- **`relax.py`, `score.py`, `mutate.py`, `sample.py`, `dissociate.py`, `dock.py`:** Use `core.*` and `engine.*`; never import `setup`.
- **`patch.py`:** Locates `CYZ.params` via `importlib.util.find_spec` with lazy `pyrosetta` fallback; never imports `setup`.
- **`audit.py`:** Uses stdlib and `core.{cli,console,constants,nodes}` only; never imports `setup` or `engine`.
- **`merge.py`:** Uses stdlib and `core.{cli,console}` only; never imports `setup`, `engine`, `openmm`, or `pyrosetta`.
- **`__init__.py`:** Must remain free of eager imports so `python -m protocols.<module>` stays decoupled across environments.
- Enforced by `tests/test_architecture.py` (`test_four_package_layer_boundaries`, `test_packaging_entrypoints_in_sync`).

## 4. Public Exports & API Surface

- **Every protocol module** exposes a top-level `def main()`, matched 1-to-1 with `pyproject.toml:[project.scripts]`, `tests/test_architecture.py:PROTOCOL_MODULES`, and `.github/workflows/ci.yml`.
- **PyRosetta protocols (`relax`, `score`, `mutate`, `sample`, `dissociate`, `dock`):** `__all__ = ["define_protocol", "run_protocol"]`.
- **`process.py`:** `__all__ = ["main"]`.
- **`patch.py`:** `get_cyz_params_path`, `apply_cyz_patch`, `main`.
- **`audit.py`:** `StepResult`, `MockScenario`, `build_mock_scenario`, `fetch_1atp_cif`, `validate_log_contracts`, `validate_csv_and_json`, `validate_physics_bounds`, `run_audit`, `main`.
- **`merge.py`:** `MergeResult`, `SKIP_DIRS`, `SKIP_DIR_GLOBS`, `SKIP_FILE_GLOBS`, `resolve_repo_root`, `merge_repository`, `main`.

## 5. Task Routing ("Where to Edit")

- **Add, rename, or remove a protocol command:** Update `protocols/<name>.py` (`def main()`), `[project.scripts]` in `pyproject.toml`, `PROTOCOL_MODULES` in `tests/test_architecture.py`, wheel module lists in `.github/workflows/ci.yml`, `README.md`, and this manifest.
- **Change shared prep/relax/export CLI flags or validation:** Prefer updating `core/cli.py` and `engine/config.py` first; keep protocol-specific conflicts validated before OpenMM/PyRosetta init.
- **Change audit log contracts, physics bounds, or summary layout:** Edit `protocols/audit.py` and update `tests/test_audit.py`.

## 6. Critical Invariants & Gotchas

- **Supported invocation paths:** Invoke commands via `2fast2relax-*` console scripts or `python -m protocols.<module>`. Never invoke `python protocols/<module>.py` directly from an uninstalled checkout because `sys.path[0]` becomes `protocols/` and breaks sibling imports.
- **Fail-fast validation before heavy init:** Missing inputs, `.gz` outputs, non-finite floats, invalid `--water-chain`, `--tether` conflicts (including `--relax full`, `--mode cartesian`, `--mode pack`, `--dof sidechain`, `do_torsion=False`, and orphan `--tether-offset`/`--stage2-mobile-jump`), `--shell-cutoff` bounds (`score` allows `0`, rejects `< 0`), `mutate --relax none` conflicts, `dissociate --separation <= max(scaled --distances)`, and batch output collisions (`check_unique_output_paths` in `process`, `relax`, `dock`, `mutate` when `--dump on`, and `sample`/`dissociate` when `--dump-all`) all fail before OpenMM/PyRosetta initialization.
- **Export builder gating:** Protocols invoke `build_*_export` only when `_exporter is not None and _exporter.enabled` to avoid wasted serialization work.
- **`score.py` verbosity & JSON schema:** `score.py` accepts both `--quiet` and `--verbose` via `add_verbosity_flags` for CLI symmetry (forwarding `verbose` to `init_pyrosetta`; full score/ΔΔG decompositions print by default) and emits per-term energies under `"terms"` in single-pose `define_protocol` results and JSON exports.
- **Non-mutating `define_protocol` & post-validation banners:** `protocols/relax.py:define_protocol` validates `shell_cutoff`, `relax_scale`, `reference` (`None`, `"initial"`, or `"current"`), and execution-mode flags before printing its opening KV block (`run_protocol` opts into `in_place=True`). `protocols/{sample,dissociate,dock,mutate}.py:define_protocol` clone `prepared.pose` before mutating FoldTrees and never overwrite caller-owned `prepared.pose` or `prepared.initial` in place.
- **`dock.py` Stage 1 tether weight:** Stage 1 passes `force_coordinate_weight=True` to `run_constrained_relax` so hotspot tethers stay active even when `--coordinate-scale off` disables Partner A coordinate restraints; Stage 2 leaves it `False`.
- **Constraint logging mode:** `protocols/{sample,dissociate,dock,mutate}.py` forward `constraint_log_mode` (`"once"` / `"none"`) to `engine/relaxation.py` so per-clone/per-variant constraint output obeys verbosity gating.
- **`dump_all_dir` overrides in logging:** `relax.py`, `sample.py`, and `dissociate.py` honor direct `protocol_kwargs["dump_all_dir"]` overrides even without `dump_all=True` when reporting output paths and banner schedule options.
- **`mutate.py` WT logging & tables:** `_log_wt_phase` (passed via `on_cache_lookup`) prints `"Processing wildtype control..."` only on cache misses and `"Wildtype control: cached"` on cache hits when verbose/detailed. The execution-order `=== POSE MUTAGENESIS ===` `StreamTable` starts with `Variant` (omitting `Rank`/`Sidechain`), whereas `=== POSE MUTAGENESIS SUMMARY ===` keeps sorted `Rank` and `Sidechain`.
- **`patch.py` preflight safety:** Validates `OLD_LINE`/`NEW_LINE` presence before printing the protocol banner and catches `(RuntimeError, OSError)` cleanly.
- **`audit.py` mode/verbosity contract & streamlined output:** Requires one of `(--offline | --online)` and one of `(--quiet | --default | --verbose | --all)`. Validates `input_path` before `mkdtemp` and cleans auto-created temp dirs on zero-step failures. When CPU offline mode disables solvation (`skip_solvation`), both the opening banner and `AUDIT SUMMARY` (including `--all` per-mode summaries) report `Solvation : off (CPU offline mode)`. `_run_streaming_step(..., suppress_output_section=True)` hides per-step `=== OUTPUT ===` blocks from live stdout on Steps 2–8 while preserving complete raw output in `logs/*.log` and returned text for `validate_log_contracts(...)`. `_collect_run_exports(workdir)` collects generated artifacts from disk (including in `quiet` mode), and summary KV blocks render `Passed` / (`Solvation` when CPU offline) / (`Directory`, `Logs` when kept, including in `--all` per-mode summaries) / `Exports` / `Elapsed` with no trailing `=== OUTPUT ===` section. Step 3 offline relax checks chain-prefixed metal swaps via `_METAL_SWAP_CYZ_RE`.
- **`merge.py` self-exclusion, broken symlinks, quiet mode, and CLI padding:** Registers `--quiet` directly on `ArgumentParser` (no `core.cli.add_quiet_flag` shim), emits 0 stdout bytes under `--quiet`, returns typed `MergeResult`, skips non-file entries (including broken symlinks), overwrites `<repo_root>/2fast2relax_merged.txt` (or `--output`) deterministically without including `_merged.txt`, `*_merged.txt`, binary files, or the resolved output target itself, and follows the single leading/trailing blank-line banner contract ending in `=== OUTPUT ===`.
- **Batch exclusions in `process.py`:** Batch scanning skips `_processed`, `_relaxed`, `_docked`, `_sampled`, and `_dissociated` structure suffixes.

## 7. Verification Commands

```bash
ruff check .
ruff format --check .
pytest -v tests/test_architecture.py tests/test_cli.py tests/test_audit.py
2fast2relax-audit --offline --all --seed 42
2fast2relax-audit --online --default
```

---
*Sync rule: When modifying files, exports, rules, or gotchas in this folder, update this `AGENTS.md` in the same commit.*
