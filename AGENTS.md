# 2Fast2Relax — Knowledge Checkpoint

## Header & How to Use This Checkpoint

`AGENTS.md` is the canonical architecture, data-flow, and task-routing index for `2fast2relax` (`v1.0.0`).
Load this file at the start of any human or AI coding session before searching or editing the repository.
Use Sections 1–5 to route changes to the right package layer and public symbols, Section 6 to avoid scientific and packaging regressions, and Section 7 to run the matching verification suite.

---

## 1. Architecture & Dependency Boundaries

`2fast2relax` is organized as a pure-`pyproject.toml` (`setuptools.build_meta`) 4-package layout (`core`, `prep`, `engine`, `protocols`) plus `tests/`. Legacy shims (`setup.py`, `core/entrypoints.py`) do not exist and are explicitly forbidden by `tests/test_architecture.py`.

### Cross-Package Layer Rules (enforced via AST in `tests/test_architecture.py`)

| Package | Heavy Runtime Deps | Allowed Internal Imports | Forbidden Imports (`test_four_package_layer_boundaries`) |
| --- | --- | --- | --- |
| `core/` | None (stdlib only) | `core.*` (plus function-local lazy imports in `parse_ligand_params` and `run_batch_cli` in `core/cli.py`) | No top-level imports from `prep`, `engine`, or `protocols`; never imports `protocols` anywhere. |
| `prep/` | OpenMM, PDBFixer, RDKit, OpenFF/GAFF2, NumPy, SciPy | `core.*`, strictly lower `prep.*` layers (`reformat` L0 < `params` L1 < `solvate` L2) | Never imports `engine` or `protocols` anywhere. |
| `engine/` | PyRosetta, NumPy (4 submodules are pure Python) | `core.*`, strictly lower `engine.*` layers (L0–L6 below) | Never imports `protocols` or the `engine` converger (`from engine import ...`) inside `engine/*.py`. |
| `protocols/` | Split by protocol (see right) | `core.*`, and either `prep.*` (`protocols/process.py`), `engine.*` (`relax`, `score`, `mutate`, `sample`, `dissociate`, `dock`), stdlib+`core.*` (`stresstest`), or spec lookup with lazy `pyrosetta` fallback (`cyzpatch`) | `protocols/process.py` never imports `engine`; the other 8 protocols never import `prep`. |

### Internal `engine/` Strict Downward DAG (`test_engine_strict_downward_imports`)

Submodules in `engine/` must only import from `engine.<sibling>` at a strictly lower layer number:

- **L0**: `config`, `structures`, `primitives`
- **L1**: `constraints`
- **L2**: `operations`
- **L3**: `reporting`, `export`
- **L4**: `scoring`
- **L5**: `prepare`, `relaxation`
- **L6**: `mutagenesis`

### Lazy Converger & Pure-Python Submodules (`test_engine_lazy_import_no_pyrosetta`)

- `engine/__init__.py` exposes 116 symbols in `__all__` mapped 1-to-1 in `_SYMBOL_MAP` and loaded on demand via PEP 562 `__getattr__` (static imports live under `if TYPE_CHECKING:`).
- Four `engine` submodules have **zero top-level `pyrosetta` imports** and execute in bare NumPy/SciPy CI:
  - `engine/config.py` (`ConstraintConfig`, `RelaxConfig`)
  - `engine/primitives.py` (duck-typed residue predicates, schedule/ramp math, site/variant parsers, dock/dissociation ranking & metrics)
  - `engine/reporting.py` (`format_table`, `format_constraints_summary`, `format_rmsd_summary_lines`, `format_prep_summary_lines`, `print_rmsd_report`, and terminal report formatters)
  - `engine/export.py` (`BatchExporter`, `build_*_export`, CSV/JSON writers; `Pose` isinstance checks in `_is_rosetta_pose` run only when `"pyrosetta" in sys.modules`)
- `protocols/__init__.py` contains no eager imports, keeping `python -m protocols.<module>` decoupled across OpenMM vs. PyRosetta environments.

---

## 2. Repository Map

```text
.
├── .github/workflows/ci.yml   # Pure-Python lint, format, marker-filtered pytest, wheel smoke & zip checks
├── .gitignore                 # Ignores caches, virtualenvs (.venv/), build artifacts, and *.params outputs
├── AGENTS.md                  # Canonical architecture, data-flow, and task-routing index for agents/devs
├── pyproject.toml             # Package metadata (v1.0.0), [project.scripts], Ruff, pytest markers, pyright
├── env.yaml / requirements.txt# Conda-forge environment specs (OpenMM, PDBFixer, RDKit, OpenFF, AmberTools)
├── README.md                  # User quickstart, CUDA setup, and full CLI flag reference
├── LICENSE                    # MIT license
├── core/                      # Layer-0 stdlib utilities shared by prep, engine, and protocols
├── prep/                      # OpenMM / PDBFixer / RDKit structure cleaning, .params, and solvation stack
├── engine/                    # Lazy PyRosetta engine (constraints, 4+1 relax, scoring, mutagenesis, exports)
├── protocols/                 # 9 installable CLI & Python protocol modules (`2fast2relax-*`)
└── tests/                     # 177 pytest tests (135 pure-Python CI + 42 `@pytest.mark.{openmm,pyrosetta}`, incl. 1 opt-in `--stresstest-offline`/`--stresstest-online`)
```

| Tracked File | Runtime Deps | Primary Responsibility |
| --- | --- | --- |
| `core/__init__.py` | None | Exposes `cli`, `console`, and `constants` submodules. |
| `core/constants.py` | None | Physical cutoffs, restraint tolerances/stddevs, score weights, `CHAIN_ID_POOL`, residue sets, protocol defaults. |
| `core/cli.py` | None | `argparse` flag builders (`add_verbosity_flags`, `add_relax_scope_flag`, standardized `--waters`/`--deprotonation`/`--pymol`), path/WSL normalizers, mode/DOF/scale validators, `check_unique_output_paths`, `run_batch_cli`. |
| `core/console.py` | None | Stdlib console formatting (`flush=True`): `section`, `protocol_banner`, `print_protocol_banner` (default `leading_blank=True`), flush multi-line `kv_block`, `warn`, `join_parts` (` ··· `), `pluralize`, `format_table` (right-trimmed rows), and live `StreamTable`. |
| `core/grid_nodes.py` | None | Wheel-safe stdlib-only carved experimental RCSB motif nodes (`NODES`, `MOCK_STRESSTEST_NODES`) and `build_mock_pdb` assembler for offline grid tests and `2fast2relax-stresstest --offline`. |
| `prep/__init__.py` | OpenMM stack | Re-exports `generate_rosetta_params`, `parse_rosetta_params`, `register_unknown_ligands`, `sanitize_raw_pdb`, `solvate_fixed_pose`. |
| `prep/reformat.py` | OpenMM, PDBFixer | L0: Raw PDB/mmCIF sanitization, AltLoc/chain-break handling, PDBFixer heavy-atom/loop repair, chain/residue standardization. |
| `prep/params.py` | OpenMM, RDKit, OpenFF | L1: 3-tier ligand/PTM/chromophore parameterization (user `.params`, GAFF2, Tier-3 frozen XML) and `.params` ICOOR generation. |
| `prep/solvate.py` | OpenMM, SciPy | L2: Metal-aware protonation, TIP3P box equilibration/quench, water shell/structural pruning, mmCIF cleanup, `REMARK 1/2/3` output. |
| `engine/__init__.py` | None (lazy) | PEP 562 lazy converger (`_SYMBOL_MAP`, `__all__`) across `engine` submodules and `core.cli.format_elapsed`. |
| `engine/config.py` | None | L0: Frozen `ConstraintConfig` and `RelaxConfig` dataclasses (`from_args`, `as_kwargs`). |
| `engine/primitives.py` | None | L0: `is_water`/`is_metal`/`is_ligand`/`is_chromophore`, `sinusoidal_ramp` (stdlib `math`), `resolve_relax_schedule`, site/mutation parsers, `rank_dock_poses`, `compute_dissociation_metrics`. |
| `engine/structures.py` | PyRosetta | L0: `strip_virtual_root`, `.gz` reader, `REMARK 3` discovery/injection (`ROSETTA_PARAMS`, `FIXED_CHROMOPHORE`), Rosetta `.cif` invalid/zero `_cell`/`_symmetry`/`_space_group` sanitization (`_sanitize_rosetta_cif_lines`), `dump_final_pose`, `dump_prepared_pose`. |
| `engine/constraints.py` | PyRosetta, NumPy | L1: Coordinate (DSSP/pocket/ligand/water/chromophore), interface, Watson-Crick base-pair (`ref_pose`-anchored), metal (3-tuple return), chromophore-link (3-tuple return), and tether constraints. |
| `engine/operations.py` | PyRosetta, NumPy | L2: Residue/chain selectors, jump maps, rigid-body perturbation/separation, disulfide-safe subpose extraction (`_get_disulfide_pairs`, `_restore_disulfides`), SVD patch-normal frames, overlap-checked `resolve_interface_chains`, mobility resolution. |
| `engine/reporting.py` | None | L3: `format_table` (via `core.console`), shared banner formatters (`format_scorefunction_label`, `format_relax_schedule_lines`, `format_mobility_summary` with optional `default_scope`, `format_restraint_overrides`, `format_jitter_line`), stacked `format_*_summary*` helpers (`kept X waters`), `print_rmsd_report` (via `print_kv_block`), and structured console tables for score/ddG, mutagenesis, interface, dissociation, and docking reports. |
| `engine/export.py` | NumPy | L3: `BatchExporter`, `emit_export`, newline-stacked `format_export_summary`, `_sanitize_for_json`, CSV/JSON writers, and `build_{score,mutate,sample_interface,dissociate,dock,relax}_export`. |
| `engine/scoring.py` | PyRosetta, NumPy | L4: Torsion/Cartesian `ScoreFunction` factories, dry scoring, aligned Cα/nucleic/heavy RMSD (`_aligned_interface_rmsd_by_pdb_key`), disulfide-safe `InterfaceAnalyzerMover` metrics, per-residue energy & pose ΔΔG. |
| `engine/prepare.py` | PyRosetta | L5: `PreparedPose`, silent `init_pyrosetta`/`init_batch_pyrosetta` (muting `core.init`, `basic.random.init_random_generator`, `core.conformation.Conformation`, `core.io.mmcif.cif_reader`, `core.pose.util`), colliding `.params` resolution, `load_pose`, `waters='structural'|'all'|'none'` pruning, star/interface `FoldTree` (`print_interface_fold_tree`), metal deprotonation. |
| `engine/relaxation.py` | PyRosetta | L5: `MoveMap`/`PackerTask` builders, Small/Shear moves, centralized 4+1 `run_constrained_relax` (`use_pymol=False` default), and `run_{local,full,interface}_relax`. |
| `engine/mutagenesis.py` | PyRosetta | L6: Site/mutation token resolution against `Pose`, terminus/cutpoint-variant-preserving `apply_point_mutations`, sidechain χ/contact summaries, matched-WT baseline relaxation. |
| `protocols/__init__.py` | None | Empty package marker (no eager imports) enabling `python -m protocols.<module>` and console entrypoints. |
| `protocols/process.py` | OpenMM stack | CLI wrapper (`2fast2relax-process`) around `prep.solvate.solvate_fixed_pose` (also re-exports 12 `prep`/`core` helpers in `__all__`). |
| `protocols/relax.py` | PyRosetta | CLI & API (`2fast2relax-relax`) for centralized 4+1 whole-pose or local-shell relaxation. |
| `protocols/score.py` | PyRosetta | CLI & API (`2fast2relax-score`) for single-pose energy breakdown, per-residue ranking, and WT-vs-mutant `--ddg`. |
| `protocols/mutate.py` | PyRosetta | CLI & API (`2fast2relax-mutate`) for point/multi-site (`--mutate`) and saturation (`--saturate`, `--wildtype`) mutagenesis + ΔΔG. |
| `protocols/sample.py` | PyRosetta | CLI & API (`2fast2relax-sample`) for multi-clone rigid-body perturbation and bound/separated binding ΔG (`--relax {local,full}`). |
| `protocols/dissociate.py` | PyRosetta | CLI & API (`2fast2relax-dissociate`) for SVD-normal or COM pull-profile ΔG(d), gradient, and AUC analysis (`--relax {local,full}`). |
| `protocols/dock.py` | PyRosetta | CLI & API (`2fast2relax-dock`) for bilateral interface optimization (`--relax {local,full}`) and two-stage hotspot-tethered docking (`--tether`). |
| `protocols/cyzpatch.py` | None (spec lookup; lazy PyRosetta fallback) | CLI utility (`2fast2relax-cyz-correction`) to check, apply, or revert the `CYZ.params` `N-CA-CB` angle patch (`102.76° -> 110.60°`) without initializing PyRosetta. |
| `protocols/stresstest.py` | None (subprocesses) | CLI & API (`2fast2relax-stresstest`, `run_stresstest(mode=..., verbosity=...)`, `MockScenario`, `build_mock_scenario`) running the required `--offline` (`core.grid_nodes`) or `--online` (`1ATP`) + required `--quiet`/`--default`/`--verbose`/`--all` 8-step end-to-end stress test. |
| `tests/conftest.py` | None | Registers `--stresstest-offline`, `--stresstest-online`, `--stresstest-verbosity`, `--stresstest-seed`, `--stresstest-out`, `--stresstest-input`, `--stresstest-platform`, skips `@pytest.mark.stresstest` unless `--stresstest-offline` or `--stresstest-online` is passed (errors if both), formats non-quiet pytest terminal spacing/aligned Python path via `pytest_configure`, and provides the shared `import_with_pyrosetta_stub` fixture. |
| `tests/test_architecture.py` | Pure + markers | Enforces `engine` DAG, 4-package boundaries, lazy imports, `engine.__all__` parity, and `pyproject.toml`/`protocols` sync. |
| `tests/test_cli.py` | None | Unit tests for `core/cli.py` parsers, output resolution, execution flags, relax scale, standardized flags (`--waters`, `--deprotonation`, `--pymol`, `--relax`, `--hydration`, `process`/`mutate` AST checks), and `--ligand-params` error paths. |
| `tests/test_config.py` | Pure + `pyrosetta` | Tests frozen `ConstraintConfig`/`RelaxConfig`, `validate_relax_cli_args`, `extract_prepare_kwargs`, universal CLI padding contracts (`run_batch_cli`, `process.main`), and `run_batch_cli` lifecycle. |
| `tests/test_console.py` | None | Pure-Python unit tests for `core/console.py` helpers (`section`, `protocol_banner`, multi-line `kv_block`, `warn`, `join_parts`, `format_table`, `StreamTable`) and `tests/conftest.py` pytest terminal formatting. |
| `tests/test_primitives.py` | NumPy | Pure-Python tests for `engine/primitives.py` math/parsers and all `engine/export.py` `build_*_export` schemas (including `--ddg`). |
| `tests/test_regressions.py` | Pure + markers | Tests `format_table`, `print_rmsd_report`, `WATER_RESIDUES` superset, digit-chain parsing, `resolve_interface_chains` overlap rejection, `add_basepair_constraints` `ref_pose` anchoring, `_sanitize_rosetta_cif_lines`, non-protein RMSD fallbacks, CLI/API fail-fast validation, DNA+chromophore restraint plumbing, and disulfide-safe subpose/quiet-score regression. |
| `tests/test_reporting.py` | NumPy | Pure-Python tests for `engine/reporting.py` summary formatters, shared banner formatters, standardized report printers, `format_export_summary`, `BatchExporter`, silent `init_pyrosetta`, `relax` `use_pymol` contracts, warning gating, and protocol `OUTPUT`/`StreamTable` contracts. |
| `tests/fixtures/__init__.py` | None | Package marker for static test fixtures. |
| `tests/fixtures/grid_nodes.py` | None | Thin re-export of `core.grid_nodes` (`AtomTuple`, `MOCK_STRESSTEST_NODES`, `NODES`, `build_mock_pdb`). |
| `tests/test_stresstest.py` | Pure + `stresstest` | Unit tests for `protocols/stresstest.py`, `protocols/cyzpatch.py`, and `core/grid_nodes.py` (geometry/clearance, required `--offline`/`--online` and `--quiet`/`--default`/`--verbose`/`--all` validation, RCSB fetch, log contracts incl. verbose mutate & quiet forwarding, physics bounds, merged streaming banners, dependency skipping, offline scenario randomizer & flag matrix) plus opt-in `@pytest.mark.stresstest` `test_stresstest`. |
| `tests/test_reformat.py` | `openmm` marker | Tests `prep.reformat.sanitize_raw_pdb` (AltLocs, water normalization, 5'-phosphate strip, gap splitting, chromophore `CONECT`, NaN/0-occ, grid-node sanitization). |
| `tests/test_params.py` | `openmm` marker | Tests `prep.params` dihedral/ICOOR roundtrip math and `parse_rosetta_params`. |
| `tests/test_cif.py` | `openmm` marker | Tests `prep.solvate._sanitize_openmm_cif_lines` occupancy normalization and `_struct_conn` filtering. |

---

## 3. Entrypoints, CLI & Public API Surface

| Console Command (`[project.scripts]`) | Source Module (`:main`) | Python API Functions | Default Structure Outputs & Suffixes | Shared Config / Export Builders |
| --- | --- | --- | --- | --- |
| `2fast2relax-process` | `protocols/process.py` | `prep.solvate.solvate_fixed_pose` | `<stem>_processed.<ext>` + `<output_stem>_<RES>.params` (default `<stem>_processed_<RES>.params`, `REMARK 1/2/3`); batch excludes `_processed`, `_relaxed`, `_docked`, `_sampled`, `_dissociated`; standardized flags: `--solvation {on,off}`, `--waters {exclude,keep}`, `--hydration {shell,structural}`, `--addh {on,off}`, `--params {on,off}`, `--nonstandards {replace,keep}`, `--buffers {exclude,keep}`, `--glycans {keep,exclude}`, `--heterogens {keep,exclude}`, `--whitelist` | `parse_ligand_smiles`, `parse_ligand_params`, `parse_keep_het` |
| `2fast2relax-relax` | `protocols/relax.py` | `run_protocol`, `define_protocol` | `<stem>_relaxed.<ext>` (`--relax-scale 2` default = 10 cycles; `--dump-all` writes `<stem>_cycleXX_relaxed.<ext>`) | `PreparedPose`, `ConstraintConfig`, `RelaxConfig`, `build_relax_export` |
| `2fast2relax-score` | `protocols/score.py` | `run_protocol`, `define_protocol` | No structure dump; prints dry/wet breakdown, per-residue table, or `--ddg MUT` comparison | `PreparedPose`, `BatchExporter`, `build_score_export` |
| `2fast2relax-mutate` | `protocols/mutate.py` | `run_protocol`, `define_protocol` | Single variant: `<stem>_<tag>.<ext>` (or `--output`); multi-variant/`--saturate`: `<stem>_mutants/` (`--dump off` skips; `--wildtype {on,off}` toggles WT in saturation) | `PreparedPose`, `ConstraintConfig`, `RelaxConfig`, `build_mutate_export` |
| `2fast2relax-sample` | `protocols/sample.py` | `run_protocol`, `define_protocol` | `--clones 10` default, `--relax {local,full}`; dumps `<stem>_cloneXX_sampled.<ext>` only when `--dump-all` is set | `PreparedPose`, `ConstraintConfig`, `RelaxConfig`, `build_sample_interface_export` |
| `2fast2relax-dissociate` | `protocols/dissociate.py` | `run_protocol`, `define_protocol` | `--relax {local,full}`; samples `--distances` vs. `--separation 250.0` Å along `--pull-mode {svd,com}`; `--dump-all` writes `<stem>_cloneXX_dY.YY_dissociated.<ext>` | `PreparedPose`, `ConstraintConfig`, `RelaxConfig`, `build_dissociate_export` |
| `2fast2relax-dock` | `protocols/dock.py` | `run_protocol`, `define_protocol` | `--clones 25` default, `--relax {local,full}`; dumps top-ranked `<stem>_docked.<ext>` (plus ranked clones on `--dump-all`) | `PreparedPose`, `ConstraintConfig`, `RelaxConfig`, `build_dock_export` |
| `2fast2relax-cyz-correction` | `protocols/cyzpatch.py` | `apply_cyz_patch`, `get_cyz_params_path` | Mutates PyRosetta database `CYZ.params` in place with `CYZ.params.bak` backup (`--check`, `--revert`) | Standalone utility (no `PreparedPose` or `BatchExporter`) |
| `2fast2relax-stresstest` | `protocols/stresstest.py` | `run_stresstest`, `build_mock_scenario`, `MockScenario`, `fetch_1atp_cif`, `validate_log_contracts`, `validate_physics_bounds` | Temp dir or `--output-directory` with `logs/01_cyz_check.log`..`08_dissociate.log`, structures, `mock_scenario.json` (in `--offline`), and `03_relax`..`08_dissociate` CSV/JSON exports (required `--offline`/`--online` and `--quiet`/`--default`/`--verbose`/`--all`, `--input`, `--seed`, `--platform`, `--keep-files`) | Subprocess runner (stdlib + `core.{cli,console,constants,grid_nodes}` only) |

All commands can also be invoked via `python -m protocols.<module>` (e.g., `python -m protocols.relax --help`). Never invoke `python protocols/<module>.py` directly from an uninstalled checkout because `sys.path[0]` becomes `protocols/` and breaks `core`/`engine`/`prep` imports.

---

## 4. Core Data Flows & Shared State

### Flow A: Raw Structure -> OpenMM Preparation (`2fast2relax-process`)

1. **Sanitize & Repair (`prep/reformat.py`)**: `prepare_cleaned_solute` runs `sanitize_raw_pdb` (selects `--model`, resolves highest-occupancy AltLocs, normalizes `TIP3`/`TP5`/`SOL`/etc. to `HOH`, strips 5' nucleic phosphates, splits unmodeled polymer gaps into subchains, emits inline chromophore `CONECT` records, strips `NaN`/zero-occupancy atoms), repairs missing heavy/terminal atoms and optional loops (`--max-loop-length`, default `0`) via `PDBFixer`, and standardizes chain IDs (`CHAIN_ID_POOL`) and residue numbering (`per-chain`, `continuous`, or `keep`) via `standardize_solute_topology`.
2. **3-Tier Ligand/PTM/Chromophore Registration (`prep/params.py`)**: `register_unknown_ligands` detects non-standard residues and covalent polymer links (`_scan_unknown_links`), assigns bond orders via user `--ligand-params`, `--ligand-smiles`, or RCSB CCD templates (`fetch_ccd_template_mol`), harmonizes duplicate copies, registers OpenMM templates (GAFF2 `gaff-2.11` with fallback to Tier-3 frozen-solute harmonic XML), and writes ref2015 `.params` files (`generate_rosetta_params`).
3. **Solvate, Equilibrate & Emit (`prep/solvate.py`)**: `solvate_fixed_pose` assigns metal-coordinating protonation variants (`get_metal_aware_variants`: `CYX` thiolate, `HID`/`HIE`, `ASP`/`GLU`) at `--pH 7.4`, builds a periodic TIP3P box (`--padding 1.0` nm, `0.15` M NaCl unless `--solvation off`), runs energy minimization + 300 K Langevin equilibration (`15000` steps × `2.0` fs) + post-MD quench (`--quench-iter 1000`), wraps waters (`wrap_waters_minimum_image`), prunes bulk solvent to `--solvent-shell 0.5` nm (or `--hydration structural`), normalizes protein N-terminal `H` -> `H1`, sanitizes mmCIF output (`_sanitize_openmm_cif_lines`), and writes `REMARK 1/2` plus `REMARK 3 ROSETTA_PARAMS` and `REMARK 3 FIXED_CHROMOPHORE` headers.

### Flow B: Prepared Structure -> PyRosetta Engine (`protocols/{relax,score,mutate,sample,dissociate,dock}.py`)

1. **CLI Validation & Config Freezing (`core/cli.py`, `engine/config.py`)**: `main()` resolves single or `--input-directory` batch inputs (`resolve_input_files`), runs fail-fast numeric/conflict checks before PyRosetta init (`validate_relax_cli_args` plus protocol-specific `--shell-cutoff`, `--tether`, `--relax none`, and `--separation > max(scaled --distances)` checks), extracts `prepare_kwargs` (`extract_prepare_kwargs` with `--waters {structural,all,none}`, `--deprotonation {on,off}`, opt-in `--pymol`), and builds immutable `ConstraintConfig.from_args(args)` and `RelaxConfig.from_args(args)`.
2. **Batch Init & Exporter Lifecycle (`core/cli.py:run_batch_cli`)**: Calls `engine.prepare.init_batch_pyrosetta` once across multi-file batches (pre-loading non-colliding `REMARK 3 ROSETTA_PARAMS` into global `-extra_res_fa`) and initializes `engine.export.BatchExporter` (streams immediately for single input; aggregates `csv_rows` with `input_pdb` prefix and `json_records` list in batch mode before `exporter.finalize()`).
3. **Pose Construction (`engine/prepare.py:prepare_pose` -> `PreparedPose`)**: Loads PDB/mmCIF (`load_pose`, attaching per-pose `PoseResidueTypeSet` params when 3-letter `IO_STRING` codes collide across batch inputs), prunes waters according to `waters` (`"structural"` default, `"all"`, or `"none"`), appends a virtual root (`addVirtualResAsRoot`) with a star `FoldTree` (`build_fold_tree`; replaced by `build_interface_fold_tree` in `sample`/`dissociate`/`dock`), adjusts metal-coordinating sidechains (`deprotonate_all_coordinating_residues`), snapshots `initial = pose.clone()`, detects `coordinating_res_indices`, `pocket_res_indices`, and `chromophore_res_indices`, and creates paired torsion/Cartesian `ScoreFunction` instances (`ref2015_cart` default). Use `PreparedPose.clone()` when branching WT/mutant or bound/separated trajectories.
4. **Centralized 4+1 Relaxation & Scoring (`engine/relaxation.py`, `engine/scoring.py`)**: `run_constrained_relax` (and wrappers `run_local_relax`, `run_full_relax`, `run_interface_relax`) expands `relax_scale = N` via `resolve_relax_schedule(N)` into `4*N` sinusoidal `fa_rep` ramp cycles + `1*N` full-weight plateau cycles, rebuilding/applying restraints (`engine.constraints.add_constraints`, passing `ref_pose=initial` to metal, base-pair, and chromophore-link constraints), optional DSSP-scaled Small/Shear moves (`apply_smallshear_moves`), rotamer repacking (`run_repacking`), torsion minimization (`75` iters), and Cartesian minimization (`50` iters). Clean reporting uses `score_pose_dry` / `score_and_report_dry`, which clone the pose, remove constraints, strip waters (unless `--score-waters`), and score with a fresh `ScoreFunctionFactory.create_score_function(scorefxn_name)`.
5. **Pose Dump & Structured Export (`engine/structures.py`, `engine/export.py`)**: `dump_prepared_pose` -> `dump_final_pose` clones the pose, removes the virtual root (`strip_virtual_root`), re-injects `REMARK 3 ROSETTA_PARAMS` and `FIXED_CHROMOPHORE` headers (`# REMARK` after `data_` for `.cif`), and writes `.pdb` or `.cif`. `build_*_export` + `emit_export` serialize flat CSV tables and `_sanitize_for_json`-cleaned JSON payloads.

---

## 5. Task-to-File Routing Guide ("Where to Edit")

| Maintenance / Extension Task | Files & Symbols to Edit | Required Sync & Test Updates |
| --- | --- | --- |
| Add or modify a shared CLI flag or numeric validator | `core/cli.py` (`add_*_flag`, `extract_*`, `validate_relax_cli_args`); thread into `engine/config.py` (`ConstraintConfig` / `RelaxConfig`) if part of relax/constraint config | Add unit tests in `tests/test_cli.py` and `tests/test_config.py`; update CLI flag blocks in `README.md`. |
| Modify terminal banners, KV blocks, streaming tables, or verbosity formatting | `core/console.py` (`section`, `protocol_banner`, `kv_block`, `warn`, `format_table`, `StreamTable`), `core/cli.py` (`add_verbosity_flags`), `engine/reporting.py` (`format_*_summary*`, `print_*_report`) | Update `tests/test_console.py` and `tests/test_reporting.py`; keep `core/console.py` stdlib-only and `engine/reporting.py` free of top-level `pyrosetta` imports. |
| Change physical cutoffs, restraint weights, or protocol defaults | `core/constants.py` (single source of truth for cutoffs, tolerances, stddevs, score weights, default scales/clones) | Check dependent math/assertions in `tests/test_primitives.py`, `tests/test_config.py`, and `README.md` defaults. |
| Add a pure-Python helper (math, site/variant parsing, ranking) to `engine` | `engine/primitives.py` (L0; stdlib + `numpy` + `core` only); re-export in consuming higher-layer module with `foo as foo` if needed | Register in `engine/__init__.py` (`TYPE_CHECKING`, `_SYMBOL_MAP`, `__all__`) and `EXPECTED_EXPORTS` in `tests/test_architecture.py`; test in `tests/test_primitives.py`. |
| Export/remove any public symbol on `engine` | Source `engine/<submodule>.py` + `engine/__init__.py` (`TYPE_CHECKING` block, `_SYMBOL_MAP`, `__all__`) | Update `EXPECTED_EXPORTS` in `tests/test_architecture.py` (`test_engine_all_parity` & `test_engine_lazy_import_no_pyrosetta`). |
| Modify restraint geometry or `'off'` scale handling | `engine/constraints.py` (`add_constraints` and `add_*_constraints`), `engine/config.py` (`ConstraintConfig`), `core/cli.py` (`_parse_scale_or_off`) | Keep scale annotations `float \| None` across `engine/relaxation.py` and `protocols/{relax,mutate,sample,dissociate,dock}.py`; run `tests/test_config.py`. |
| Modify 4+1 relaxation schedule, `MoveMap`, packer, or SmallShear | `engine/primitives.py` (`resolve_relax_schedule`, `sinusoidal_ramp`, `resolve_smallshear_scale`) and `engine/relaxation.py` (`build_movemap`, `build_packer_task`, `run_constrained_relax`) | Run `tests/test_primitives.py`, `tests/test_config.py`, and full PyRosetta `pytest -v`. |
| Change CSV/JSON export columns or JSON sanitization | `engine/export.py` (`build_*_export`, `_sanitize_for_json`, `BatchExporter`) — keep free of top-level `pyrosetta` imports | Update schema assertions in `tests/test_primitives.py` (`test_build_exports`, `test_build_score_export_ddg`). |
| Modify PDB/mmCIF pre-cleaning, `.params` ICOOR/GAFF2, or OpenMM solvation | `prep/reformat.py` (L0), `prep/params.py` (L1), `prep/solvate.py` (L2); keep downward `prep` import order (`reformat` -> `params` -> `solvate`) | If renaming decomposed helpers in `prep/reformat.py` or `prep/params.py`, update `test_prep_decomposed_helpers_present` in `tests/test_architecture.py`; run `tests/test_{reformat,params,cif}.py`. |
| Add, rename, or remove a CLI protocol command | `protocols/<name>.py` (must define top-level `def main()`), `[project.scripts]` in `pyproject.toml`, wheel module lists in `.github/workflows/ci.yml` | Update `PROTOCOL_MODULES` in `tests/test_architecture.py` (`test_packaging_entrypoints_in_sync` enforces 1-to-1 parity) and `README.md`. |
| Add a new test requiring OpenMM or PyRosetta | `tests/test_*.py` decorated with `@pytest.mark.openmm` and/or `@pytest.mark.pyrosetta` plus `pytest.importorskip(...)` inside a fixture or test body | Verify both `pytest -v -m "not pyrosetta and not openmm"` (must deselect, 0 skipped) and `pytest -v` pass. |

---

## 6. Critical Invariants & Gotchas

- **Lazy `engine` Converger & Explicit Re-export Aliases**: `engine/__init__.py` `_SYMBOL_MAP`, `engine.__all__`, and `EXPECTED_EXPORTS` in `tests/test_architecture.py` must remain identical sets. Never add top-level `pyrosetta` imports to `engine/{config,primitives,reporting,export}.py`. When re-exporting `engine.primitives` helpers from `engine/{constraints,operations,relaxation,scoring,mutagenesis}.py`, keep explicit `from engine.primitives import fn as fn` aliases so Ruff `F401` treats them as intentional public re-exports.
- **Lazy `prep.params` Import in `core/cli.py`**: Inside `core.cli.parse_ligand_params`, `from prep.params import parse_rosetta_params` must remain inside the bare-`PATH` `else:` branch (not at function top) so explicit `RES=PATH` validation works in OpenMM-free environments.
- **Pytest Marker Deselection vs. Collection Skips**: Never place `pytest.importorskip("openmm")` or `pytest.importorskip("pyrosetta")` at module top level in `tests/*.py`. Always attach `@pytest.mark.openmm` / `@pytest.mark.pyrosetta` (or `pytestmark = ...`) and defer `pytest.importorskip(...)` + heavy package imports inside a fixture or test function so `pytest -v -m "not pyrosetta and not openmm"` cleanly **deselects** those tests instead of skipping at collection time.
- **Pure `pyproject.toml` Packaging, Python 3.10 Test Compatibility & Stale `egg-info`**: Do not reintroduce `setup.py` or `core/entrypoints.py` (`test_packaging_entrypoints_in_sync` asserts neither file exists, using a stdlib regex fallback when `tomllib`/`tomli` are absent on Python 3.10). If switching package versions locally after builds, delete any stale root `2fast2relax.egg-info/` directory so `importlib.metadata.version("2fast2relax")` does not read shadowed metadata from `sys.path[0]`.
- **`float | None` Constraint Scales (`--*-scale off`)**: `_parse_scale_or_off` returns `None` when a user passes `off` (disabling that restraint class). All signatures accepting `scale_pocket`, `scale_ligand`, `coordinate_scale`, or `interface_scale` across `engine/config.py`, `engine/constraints.py`, `engine/relaxation.py`, and `protocols/*.py` must accept and annotate `float | None` (never assume non-`None` float without guarding).
- **Dock `--tether` + `--coordinate-scale off` & Fail-Fast CLI/API Checks**: In `protocols/dock.py`, Stage 1 passes `force_coordinate_weight=True` to `run_constrained_relax` so the `coordinate_constraint` score term stays active for the hotspot tether even when `--coordinate-scale off` disables Partner A positional restraints (Stage 2 leaves it `False`). Missing positional `input_pdb` (`resolve_input_files`), missing `--ddg` mutant files (`protocols/score.py`), `.gz` output paths (`resolve_output_file`, `dump_final_pose`, `solvate_fixed_pose`), non-finite (`nan`/`inf`) float inputs, `--tether` conflicts (`--relax full`, `--mode cartesian`, `--mode pack`, `--dof sidechain`, and `--tether-offset`/`--stage2-mobile-jump` without `--tether`), `mutate` `--relax none` conflicts, `dissociate` `--separation <= max(scaled --distances)`, and `--shell-cutoff` bounds (`<= 0` except `score` which allows `0` and rejects `< 0`) all fail fast before `init_pyrosetta`.
- **No Legacy CLI Shims**: `add_quiet_flag`, `--hydratation` (renamed to `--hydration`), and legacy negated flags (`--no-pymol`, `--exclude-waters`, `--keep-waters`, `--no-deprotonate-metals`, `--full-relax`, `--no-dump`, `--exclude-wt`, `--no-solvation`, `--structural-waters`, `--no-addh`, `--no-emit-params`, `--keep-nonstandard`, `--keep-buffers`, `--strip-glycans`, `--strip-heterogens`, `--keep-heterogens`) have been removed. Use `add_verbosity_flags`, `add_relax_scope_flag`, and the standardized choice flags documented in Section 3.
- **Interface Chain Deduplication & Non-Overlap**: `engine/operations.py:resolve_interface_chains` deduplicates `parsed_a`/`parsed_b` in order and raises `ValueError` if `set(parsed_a) & set(parsed_b)` is non-empty, preventing invalid `"A_A"` strings from reaching `InterfaceAnalyzerMover`.
- **Reference-Anchored Base-Pair Constraints**: `engine/constraints.py:add_basepair_constraints(..., ref_pose=initial)` detects Watson-Crick pairs and measures reference H-bond distances and coplanarity target angles on `ref_pose` (matching `add_metal_coordination_constraints` and `add_chromophore_link_constraints`) while adding constraints to `pose`, preventing constraint ratcheting across relaxation cycles.
- **OpenMM mmCIF Sanitization & Zero-Occupancy Preservation**: `init_pyrosetta` passes `-ignore_zero_occupancy false`, and `prep/solvate.py:_sanitize_openmm_cif_lines` normalizes `0.0`/`0.00`/`?`/`.` occupancies to `1.00` and strips spurious intra-residue / inline-peptide `_struct_conn` rows so PyRosetta does not silently drop atoms on OpenMM-written `.cif` files.
- **Virtual Root, Rosetta mmCIF Cell Sanitization & `REMARK 3` Round-Trip**: `prepare_pose` appends a virtual root residue at `pose.total_residue()` and emits no pre-banner `--verbose` noise (only `print_warn` warnings). Never call raw `pose.dump_pdb()` / `pose.dump_cif()` for user-facing outputs—always use `dump_prepared_pose` or `dump_final_pose` (`engine/structures.py`), which clone and strip the virtual root (`strip_virtual_root`), strip invalid/zero `_cell.*`/`_symmetry.*`/`_space_group.*` records emitted by Rosetta's `dump_cif()` via `_sanitize_rosetta_cif_lines` (preserving valid positive crystal cells), and preserve `REMARK   3 ROSETTA_PARAMS` and `REMARK   3 FIXED_CHROMOPHORE` lines (prefixed with `# ` immediately after `data_` in mmCIF).
- **Dry Scoring Weight Reset**: Relaxation mutates active `ScoreFunction` weights (`fa_rep`, `coordinate_constraint`, `atom_pair_constraint`, `angle_constraint`, `dihedral_constraint`) across cycles. Final pose energies and ΔG/ΔΔG comparisons must evaluate via `score_pose_dry` / `score_and_report_dry` (or `reset_score_weights`), which remove constraints, strip waters (unless `include_waters=True`), and evaluate clean base weights.
- **Metal Coordination, Bridging `HIS`, and `CYZ` `RamaPrePro`**: `deprotonate_all_coordinating_residues` (`engine/prepare.py`) never alters disulfide cysteines (`DISULFIDE`/`CYD`) or bridging histidines coordinating metals on both `ND1` and `NE2` (`<=2.8` Å). Whenever `CYZ` is present or swapped in, `_patch_cyz_rama_prepro` must set the `RamaPrePro` mainchain torsion table to `"CYS"` for **both** `pre_pro=False` and `pre_pro=True`.
- **Batch `.params` Collisions**: Rosetta crashes if `-extra_res_fa` loads a `.params` whose `NAME` duplicates a built-in `fa_standard` type (e.g., `CRO`) or another batch ligand. `init_pyrosetta` rewrites colliding `NAME` headers to `<NAME>_EXT` files inside a per-process `mkdtemp` directory cleaned up via `atexit` (`_get_tmp_params_dir` / `_resolve_colliding_params`, preserving 3-letter `IO_STRING`), and defers batch `.params` sharing the same 3-letter `IO_STRING` to per-pose `PoseResidueTypeSet` registration in `load_pose` (with unbounded `_EXT<N>` probing).
- **Digit-Chain Labels & `2fast2relax-score --ddg` CSV Schema**: Bare digits like `"123"` parse as chainless residue numbers (`_parse_site_fields("123") == ("num", ("123", None))`) and raise `ValueError` on multi-chain poses; digit chain IDs require `"1:23"` or `"1G23"`. In `engine.export.build_score_export`, `mode == "ddg"` outputs a **single summary row** unless `show_per_residue=True` (`--per-residue`), which emits `MUT`-first, descending-`|ddg|` per-residue rows.
- **Disulfide-Safe Subpose & Pose Appending**: Rosetta's `pdbslice` (`engine/operations.py:extract_subpose_by_residues`) and `append_pose_to_pose` (`engine/scoring.py:compute_dock_metrics`) do not transfer `CYD` (`DISULFIDE` variant) partner connections. `_get_disulfide_pairs` and `_restore_disulfides` re-link all surviving disulfide pairs via `fix_disulfides` (0.0 Å drift) and strip orphaned `DISULFIDE` variants when slicing a single partner, while multi-water subposes append via `append_residue_by_jump`.
- **Silent PyRosetta Init, Gated Warnings & Universal CLI Padding**: `init_pyrosetta` passes `silent=True` and mutes `core.init`, `basic.random.init_random_generator`, `core.conformation.Conformation`, `core.io.mmcif.cif_reader`, and `core.pose.util`, and warnings in `pdb_labels_to_indices` and `compute_interface_metrics` use `core.console.print_warn` gated on `verbose` so `--quiet` emits 0 stdout bytes (including on disulfide-rich mmCIF complexes). Every non-quiet CLI entrypoint emits 1 leading blank line (`print_protocol_banner` defaults to `leading_blank=True`) and 1 trailing blank line (`run_batch_cli`, `process.main`, `cyzpatch`, `stresstest`), opens immediately with its opening `kv_block` (`> Input ...`) in both default and `--verbose` modes before any `=== INTERFACE FOLD TREE ===` or `=== SCORE DECOMPOSITION ===` section across all 7 CLI protocols, uses flush-aligned multi-line `kv_block` continuations, and uses `kept X waters (...)` wording.
- **Terminus/Cutpoint Variant Preservation in Mutagenesis**: `engine/mutagenesis.py:apply_point_mutations` refreshes `res` after `break_disulfide()` and preserves `LOWER_TERMINUS_VARIANT`, `UPPER_TERMINUS_VARIANT`, `CUTPOINT_LOWER`, and `CUTPOINT_UPPER` via `ResidueTypeFinder` + `ResidueFactory.create_residue` + `pose.replace_residue(..., True)` so mutating terminal residues retains `OXT`/terminus chemistry without Rosetta C++ warnings.
- **Mutate Streaming vs. Summary Tables**: `protocols/mutate.py`'s execution-order `=== POSE MUTAGENESIS ===` `StreamTable` starts with `Variant` and omits `Rank` and `Sidechain` (preserving conditional `--interface` columns), while `=== POSE MUTAGENESIS SUMMARY ===` (`engine/reporting.py:print_mutation_ensemble_report`) retains sorted `Rank` and dynamically sized `Sidechain`.
- **Non-Protein Interface RMSD Fallback & Constitutive `> Mobility :` Row**: `engine/scoring.py:compute_dock_metrics` checks for protein `CA` atoms before calling Rosetta's `CA_rmsd` and falls back to `_aligned_interface_rmsd_by_pdb_key` (protein `CA` -> nucleic `C4'`/`P` -> non-water heavy atoms -> `0.0`) whenever `CA_rmsd` is skipped or non-finite; `compute_rmsd_metrics` likewise guards `CA_rmsd` with `math.isfinite`. All 5 relaxation protocols (`relax`, `mutate`, `sample`, `dock`, `dissociate`) pass an explicit `default_scope` to `format_mobility_summary` so `> Mobility :` is always printed on default runs (while `format_mobility_summary(None, None, None)` still returns `None`).
- **Remediation Hardening (Stdlib Primitives, Prep Rollback & Protocol Guards)**: `engine/primitives.py` uses stdlib `math` (no NumPy), `rank_dock_poses` normalizes over finite values only and sorts non-finite entries last, `build_dock_export` strips `"pose"` from JSON payloads, and `get_mutation_wt_baseline` keys `local_relax=True` under `("local_relax", frozenset(mut_indices), ...)`. In `prep/`, mmCIF inputs synthesize `SEQRES` from `_entity_poly_seq` for `--max-loop-length > 0`, `add_h=False` preserves input ligand hydrogens, `register_unknown_ligands` rejects `RES != IO_STRING` mismatches, and `solvate_fixed_pose` unlinks newly created `.params` files on downstream failure (never user `--ligand-params` sources). Across `protocols/`, export builders are gated on `(_exporter is not None and _exporter.enabled)`, `process`/`relax`/`dock` reject batch output collisions via `check_unique_output_paths`, `dock` rejects `do_torsion=False` in `--tether` mode, `stresstest` validates `input_path` before `mkdtemp` and cleans auto-created temp dirs on 0-step failures, and `cyzpatch` validates `OLD_LINE`/`NEW_LINE` before printing the banner and catches `(RuntimeError, OSError)`.

---

## 7. Verification & Packaging Commands

Run all commands from the repository root:

```bash
# 1. Lint & formatting (Ruff target py310, line-length 100; E501 ignored, E402 ignored in tests/)
ruff check .
ruff format --check .

# 2. Fast pure-Python CI suite (requires only Python >=3.10, pytest, numpy, scipy)
#    Expect: 135 passed, 42 deselected, 0 skipped
pytest -v -m "not pyrosetta and not openmm"

# 3. Full test suite
#    - In bare env (no OpenMM/PyRosetta): 135 passed, 42 skipped
#    - In full 2fast2relax conda env (OpenMM + PyRosetta): 176 passed, 1 skipped (opt-in --stresstest-offline/--stresstest-online)
#    - Offline randomized stress test (quiet/default/verbose/all): 2fast2relax-stresstest --offline --all --seed 42
#    - Online live-RCSB 1ATP stress test: 2fast2relax-stresstest --online --default
pytest -v

# 4. Editable install (exposes 2fast2relax-* CLI commands without pulling PyPI deps over conda)
pip install --no-deps --no-build-isolation -e .

# 5. Non-editable wheel build, install & entrypoint smoke test outside the repo tree (mirrors CI)
python -m venv /tmp/wheel-test
/tmp/wheel-test/bin/pip install --no-deps .
(cd /tmp && /tmp/wheel-test/bin/python -c "
import importlib.metadata, importlib.util, shutil
assert importlib.metadata.version('2fast2relax') == '1.0.0'
for pkg in (
    'core', 'core.grid_nodes', 'prep', 'engine', 'protocols',
    'protocols.process', 'protocols.relax', 'protocols.score', 'protocols.mutate',
    'protocols.sample', 'protocols.dissociate', 'protocols.dock',
    'protocols.cyzpatch', 'protocols.stresstest',
):
    assert importlib.util.find_spec(pkg) is not None, f'Missing module: {pkg}'
for cmd in (
    '2fast2relax-process', '2fast2relax-relax', '2fast2relax-score',
    '2fast2relax-mutate', '2fast2relax-sample',
    '2fast2relax-dissociate', '2fast2relax-dock',
    '2fast2relax-cyz-correction', '2fast2relax-stresstest',
):
    assert shutil.which(cmd, path='/tmp/wheel-test/bin') is not None, f'Missing CLI: {cmd}'
")
rm -rf /tmp/wheel-test
```

---

## 8. Checkpoint Maintenance Checklist

Refresh `AGENTS.md` in the same commit whenever any of the following change:

- **Package/Module Layout or Layering**: Any file added, renamed, or moved under `core/`, `prep/`, `engine/`, `protocols/`, or `tests/`, or any change to `LAYERS` / `prep_layers` / `PROTOCOL_MODULES` in `tests/test_architecture.py` -> update Sections 1 and 2.
- **CLI Commands, Entrypoints, or Defaults**: Any change to `[project.scripts]` or `version` in `pyproject.toml`, protocol `run_protocol`/`define_protocol` signatures, output filename suffixes, or key defaults in `core/constants.py` -> update Sections 3, 4, and 7.
- **Public `engine` or `prep` APIs**: Any symbol added/removed in `engine/__init__.py` (`_SYMBOL_MAP` / `__all__`), `prep/__init__.py`, or `engine/config.py` dataclasses -> update Sections 1, 3, and 5.
- **Export Schemas or Scientific/Domain Invariants**: Any change to `REMARK 3` headers, virtual-root handling, dry-scoring behavior, metal/chromophore/ligand parameterization tiers, or `build_*_export` CSV/JSON schemas -> update Sections 4 and 6.
- **CI Workflow or Test Markers**: Any change to `.github/workflows/ci.yml`, pytest markers in `pyproject.toml`, or pure-vs-heavy test counts -> update Sections 6 and 7, then re-verify every path, symbol, and command in this file against disk.
