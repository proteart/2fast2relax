# engine/ — Sector Source of Truth

## 1. Sector Role & Runtime Dependencies

`engine/` provides the lazy-loaded PyRosetta runtime for pose preparation, restraint construction, pose/chain operations, terminal reporting, CSV/JSON exporting, clean dry scoring, centralized 4+1 constrained relaxation, and mutagenesis.

- **Runtime dependencies:** PyRosetta and NumPy, plus `core.*`. Five submodules (`config.py`, `primitives.py`, `reporting.py`, `export.py`, `runner.py`) carry **zero top-level `pyrosetta` imports** so pure-Python CI executes without PyRosetta (`primitives.py` uses stdlib `math`, with no NumPy dependency).

## 2. Directory Inventory

| File | Layer | Responsibility |
| --- | --- | --- |
| `__init__.py` | `—` | PEP 562 lazy converger (`TYPE_CHECKING`, `_SYMBOL_MAP`, `__all__ = sorted(_SYMBOL_MAP)`, `__getattr__`) re-exporting public-only `engine` symbols. |
| `config.py` | `L0` | Frozen `ConstraintConfig` and `RelaxConfig` dataclasses (`from_args`, `as_kwargs`) with zero top-level `pyrosetta` imports. |
| `structures.py` | `L0` | `strip_virtual_root`, `.gz` text reader, `REMARK 3` discovery/injection (`ROSETTA_PARAMS`, `FIXED_CHROMOPHORE`), Rosetta mmCIF `_sanitize_rosetta_cif_lines`, `dump_prepared_pose`, `dump_final_pose`, and `resolve_dump_all_dir`. |
| `primitives.py` | `L0` | Pure stdlib (no NumPy, no `pyrosetta`) residue predicates, `sinusoidal_ramp`, relax/smallshear schedule math, site/mutation/saturation parsers, `rank_dock_poses`, and `compute_dissociation_metrics`. |
| `constraints.py` | `L1` | Coordinate (DSSP/pocket/ligand/water/chromophore), interface, reference-anchored Watson-Crick base-pair, metal coordination, chromophore-link, and hotspot-tether constraint builders. |
| `operations.py` | `L2` | Residue/chain selectors, jump maps, rigid-body perturbation/separation, disulfide-safe subpose slicing (`_get_disulfide_pairs`, `_restore_disulfides`), SVD patch-normal frames, overlap-checked `resolve_interface_chains`, and mobility selection. |
| `reporting.py` | `L3` | Pure-Python (no top-level `pyrosetta`) shared banner formatters (`format_scorefunction_label`, `format_relax_schedule_lines`, `format_mobility_summary`, `format_restraint_overrides`, `format_jitter_line`, `build_interface_protocol_banner_rows`), `format_table` wrapper, `format_*_summary*` helpers, `print_interface_fold_tree`, `_summarize_chain_tags`, `print_rmsd_report`, and structured console report printers. |
| `export.py` | `L3` | NumPy + stdlib (no top-level `pyrosetta`) `BatchExporter`, `emit_export`, `format_export_summary`, `_sanitize_for_json`, CSV/JSON writers, and `build_{score,mutate,sample_interface,dissociate,dock,relax}_export`. |
| `scoring.py` | `L4` | Torsion/Cartesian `ScoreFunction` factories, weight reset, dry scoring (`score_pose_dry`, `score_and_report_dry`), aligned Cα/nucleic/heavy RMSD fallbacks, disulfide-safe `InterfaceAnalyzerMover` metrics, `compute_dock_metrics`, per-residue energies, and pose ΔΔG. |
| `prepare.py` | `L5` | `PreparedPose`, silent `init_pyrosetta` / `init_batch_pyrosetta`, colliding `.params` resolution (`_get_tmp_params_dir`, `_resolve_colliding_params`, per-pose `PoseResidueTypeSet`), `load_pose`, water pruning, star/interface `FoldTree`, and metal deprotonation / `CYZ` `RamaPrePro` patching. |
| `relaxation.py` | `L5` | `MoveMap` / `PackerTask` builders, Small/Shear moves, centralized 4+1 `run_constrained_relax` (accepting frozen `ConstraintConfig`/`RelaxConfig` or flat kwargs, with decomposed MoveMap/StreamTable/dump helpers), and `run_{local,full,interface}_relax` wrappers. |
| `mutagenesis.py` | `L6` | Site/mutation token resolution against `Pose`, terminus/cutpoint-variant-preserving `apply_point_mutations`, sidechain χ/contact refresh, target validation, and cached WT baseline relaxation (`get_mutation_wt_baseline`). |
| `runner.py` | `L6` | Pure-Python top-level (`pyrosetta`-free at import time) PyRosetta batch CLI runner (`run_batch_cli`) coordinating `init_batch_pyrosetta`, `BatchExporter`, and batch banners/summaries. |

## 3. Import Rules & Layer Boundaries

- **Strict downward DAG:** Submodules in `engine/` may import only `engine.<sibling>` at a strictly lower layer number (`target < src`).
- **No self-converger imports:** Never write `from engine import ...` or direct `import engine...` inside `engine/*.py`.
- **No protocol imports:** Never import `protocols` anywhere in `engine/`.
- **No eager `pyrosetta` in pure submodules:** `config.py`, `primitives.py`, `reporting.py`, `export.py`, and `runner.py` must not import `pyrosetta` at top level (`export.py` checks `Pose` via `_is_rosetta_pose` only when `"pyrosetta" in sys.modules`; `runner.py` imports `engine.prepare.init_batch_pyrosetta` lazily inside `run_batch_cli`).
- Enforced by `tests/test_architecture.py` (`test_engine_strict_downward_imports`, `test_four_package_layer_boundaries`, `test_engine_lazy_import_no_pyrosetta`).

## 4. Public Exports & API Surface

- **Lazy converger (`engine/__init__.py`):** `__all__ = sorted(_SYMBOL_MAP)` contains public-only symbols (zero `_`-prefixed exports). `TYPE_CHECKING` imports and `_SYMBOL_MAP` must stay identical sets, enforced via AST in `tests/test_architecture.py`. `__getattr__` imports target submodules lazily and caches resolved attributes on module globals.
- **Explicit re-export aliases:** Higher-layer modules that re-export `engine.primitives` helpers must use explicit `from engine.primitives import fn as fn` aliases so Ruff `F401` treats them as intentional public re-exports.

## 5. Task Routing ("Where to Edit")

- **Add/change a lazy export:** Edit the source submodule and `engine/__init__.py` (`TYPE_CHECKING` and `_SYMBOL_MAP`; `__all__` derives automatically).
- **Add pure math, parsing, or ranking helpers:** Place in `engine/primitives.py` (`L0`, stdlib only); test in `tests/test_primitives.py`.
- **Change constraint geometry or `off` scale handling:** Edit `engine/constraints.py` (`L1`) and `engine/config.py` (`L0`); keep `float | None` annotations through `relaxation.py` and `protocols/`.
- **Change subpose slicing, disulfides, jump selection, or interface validation:** Edit `engine/operations.py` (`L2`).
- **Change summary wording or console tables:** Edit `engine/reporting.py` (`L3`); verify `tests/test_reporting.py`.
- **Change CSV/JSON columns or JSON sanitization:** Edit `engine/export.py` (`L3`); verify `tests/test_primitives.py`.
- **Change dry scoring, RMSD fallbacks, or dock/interface metrics:** Edit `engine/scoring.py` (`L4`).
- **Change PyRosetta init, `.params` collision handling, `FoldTree`, or metal/`CYZ` setup:** Edit `engine/prepare.py` (`L5`).
- **Change 4+1 relaxation, `MoveMap`, packer, or SmallShear moves:** Edit `engine/relaxation.py` (`L5`) and `engine/primitives.py` (`L0`).
- **Change point mutation chemistry or WT caching:** Edit `engine/mutagenesis.py` (`L6`).

## 6. Critical Invariants & Gotchas

- **`float | None` constraint scales:** `scale_pocket`, `scale_ligand`, `coordinate_scale`, and `interface_scale` may be `None` when disabled with `off`; guard before arithmetic or weight assignment.
- **Reference-anchored constraints:** `add_basepair_constraints`, `add_metal_coordination_constraints`, and `add_chromophore_link_constraints` measure reference targets on `ref_pose=initial` while adding constraints to the working `pose`, preventing constraint ratcheting across cycles (`add_chromophore_link_constraints` resolves connector and bonded heavy-atom neighbors by atom name across `pose` and `ref_pose`, using `pose` indices for `AtomID` and `ref_pose` coordinates for targets).
- **Non-overlapping interface chains:** `resolve_interface_chains` deduplicates `parsed_a`/`parsed_b` in order and raises `ValueError` on overlap so invalid `"A_A"` strings never reach `InterfaceAnalyzerMover`.
- **Virtual root, single-write Rosetta mmCIF sanitization, and `REMARK 3` round-trip:** `prepare_pose` appends a virtual root at `pose.total_residue()`. Always write user-facing outputs through `dump_prepared_pose` or `dump_final_pose` (never raw `pose.dump_pdb()`/`pose.dump_cif()`), which strip the virtual root, serialize in memory via `_dump_pose_to_string` (`std::ostringstream` or 1-arg `str`-returning `dump_cif`, with disk fallback), sanitize invalid/zero `_cell`/`_symmetry`/`_space_group` records via `_sanitize_rosetta_cif_lines`, and re-inject `REMARK 3 ROSETTA_PARAMS` and `FIXED_CHROMOPHORE` headers in a single write.
- **Dry scoring weight reset & ScoreFunction caching:** Final energies and ΔG/ΔΔG comparisons must evaluate through `score_pose_dry` / `score_and_report_dry` (or `reset_score_weights`), which remove constraints, strip waters unless requested, and clone cached clean base `ScoreFunction` instances (`_CLEAN_SCOREFXN_CACHE` or explicit `base_scorefxn`).
- **Vectorized spatial queries:** `engine/constraints.py:get_interface_residues`, `engine/operations.py:{get_residues_within_cutoff,get_pocket_residues}`, and `engine/prepare.py:strip_non_interacting_waters` use NumPy coordinate arrays rather than nested Python atom loops.
- **Metal coordination, bridging `HIS`, and `CYZ` `RamaPrePro`:** `deprotonate_all_coordinating_residues` leaves disulfide cysteines (`DISULFIDE`/`CYD`) and bridging histidines untouched; `_patch_cyz_rama_prepro` sets the `RamaPrePro` table for `CYZ` to `"CYS"` for both `pre_pro=False` and `pre_pro=True`.
- **Batch `.params` collisions:** `_resolve_colliding_params` rewrites colliding `NAME` entries to `<NAME>_EXT` files inside a per-process `mkdtemp` directory cleaned up via `atexit` (`_get_tmp_params_dir`), preserving 3-letter `IO_STRING`. Batch ligands sharing the same 3-letter `IO_STRING` register per-pose via `PoseResidueTypeSet` in `load_pose`.
- **Disulfide-safe subpose slicing and appending:** `extract_subpose_by_residues` and `compute_dock_metrics` preserve `CYD` connections via `_get_disulfide_pairs` and `_restore_disulfides` (stripping orphaned `DISULFIDE` variants when slicing a single partner), while multi-water subposes append via `append_residue_by_jump`.
- **Non-protein RMSD fallbacks & non-finite docking metrics:** `compute_dock_metrics` checks for protein `CA` atoms before `CA_rmsd` and falls back to `_aligned_interface_rmsd_by_pdb_key` (protein `CA` -> nucleic `C4'`/`P` -> non-water heavy atoms -> `0.0`). Preserve non-finite docking metrics rather than zeroing them out (guarding `nres_int` with `math.isfinite(dsasa)`); `rank_dock_poses` normalizes over finite values only and sorts non-finite entries last.
- **`BatchExporter._write` zero-stdout contract:** `_write` calls `write_csv_export` and `write_json_export` with `verbose=False` so `--quiet` runs produce zero stdout bytes. `build_dock_export` strips `"pose"` from JSON payloads.
- **`score --ddg` CSV vs. single-pose JSON:** In `build_score_export`, `mode == "ddg"` emits a single summary row unless `show_per_residue=True`; single-pose JSON stores per-term energies under `"terms"`.
- **WT baseline cache key & callback:** `get_mutation_wt_baseline` keys `local_relax=True` under `("local_relax", frozenset(mut_indices), ...)` so different local shells do not collide, and notifies callers via `on_cache_lookup(is_cached)`.
- **Terminus/cutpoint variant preservation:** `apply_point_mutations` refreshes the residue after `break_disulfide()` and preserves `LOWER_TERMINUS_VARIANT`, `UPPER_TERMINUS_VARIANT`, `CUTPOINT_LOWER`, and `CUTPOINT_UPPER` via `ResidueTypeFinder` + `ResidueFactory.create_residue` + `pose.replace_residue(..., True)`.
- **Silent `init_pyrosetta`, mismatch warnings & gated warnings:** `init_pyrosetta(..., verbose=...)` runs with `silent=True`, mutes noisy Rosetta tracers (`core.init`, `basic.random.init_random_generator`, `core.conformation.Conformation`, `core.io.mmcif.cif_reader`, `core.pose.util`), and records `_INIT_STATE` so subsequent calls when `was_init_called()` is `True` warn via `core.console.print_warn` on mismatched `threads`/`extra_flags` only when `verbose=True`; warnings in `pdb_labels_to_indices` and `compute_interface_metrics` use `core.console.print_warn` gated on `verbose`.
- **Non-mutating `run_constrained_relax`, config precedence, `eff_record_history`, & `constraint_log_mode`:** Standalone `run_constrained_relax` defaults to `in_place=False` (cloning `prepared.pose` and leaving `prepared.scorefxn_name`/`prepared.relax_history` untouched unless `in_place=True` is explicitly passed) and gates dry-scoring history capture on `eff_record_history = bool(record_history and is_standalone and in_place)` to avoid wasted dry scoring on quiet non-mutating calls. Explicit flat kwargs take precedence over `ConstraintConfig`/`RelaxConfig` fields (via `_UNSET`). Per-cycle constraint logging uses `constraint_log_mode: Literal["none", "once", "every_cycle"] | None` forwarded directly as `verbose=verb_cstr` to `add_constraints(..., detailed=None)`, where `detailed=None` forwards `verbose` directly to child restraint builders.
- **Chain-prefixed `metal_swaps` labels:** `prep_summary["metal_swaps"]` formats `<RES> <CHAIN>:<NUM>[<ICODE>] -> <NEW>` (falling back to `<NUM>[<ICODE>]` when chain ID is blank, or `<pose_idx>` when `pdb_info is None`), matching `chromophores` and `ptms`.

## 7. Verification Commands

```bash
ruff check .
ruff format --check .
pytest -v tests/test_architecture.py tests/test_primitives.py tests/test_reporting.py tests/test_config.py tests/test_regressions.py
pytest -v -m pyrosetta
```

---
*Sync rule: When modifying files, exports, rules, or gotchas in this folder, update this `AGENTS.md` in the same commit.*
