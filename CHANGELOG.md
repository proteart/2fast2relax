# Changelog

All notable changes to `2fast2relax` are documented in this file.

## [0.5.0] - 2027-01-01

### Architecture & Packaging
- Adopted a pure `pyproject.toml` (`setuptools.build_meta`) 4-package layout (`core`, `setup`, `engine`, `protocols`) with strict downward DAGs (`setup/` `L0`–`L2`, `engine/` `L0`–`L6`) and full-AST layer boundary enforcement in `tests/test_architecture.py`.
- Consolidated shared constants and mmCIF tokenization into `core/constants.py` and `core/cif.py` (stdlib-only at top level).
- Renamed `prep/` to `setup/`, `protocols/stresstest.py` to `protocols/audit.py`, `protocols/cyzpatch.py` to `protocols/patch.py`, and `core/grid_nodes.py` to `core/nodes.py`.
- Slimmed `engine/__init__.py` to a public-only PEP 562 lazy converger (`__all__ = sorted(_SYMBOL_MAP)`) with zero private (`_*`) exports, keeping pure-Python submodules (`config`, `primitives`, `reporting`, `export`, `runner`) free of top-level `pyrosetta` imports.
- Decomposed `setup/icoor.py`, `setup/reporting.py`, and `engine/runner.py` to decouple structure setup banners, ICOOR math, and batch CLI orchestration.
- Added sector-level `AGENTS.md` manifests with automated disk-parity verification and wheel exclusion checks.

### Features & Protocols
- **Structure setup (`2fast2relax-process`):** Added 3-tier ligand/PTM/chromophore parameterization, metal-aware protonation, explicit TIP3P solvation with fixed-solute/quench relaxation (including repaired-atom relaxation), mmCIF sanitization, and `REMARK 3 ROSETTA_PARAMS` / `FIXED_CHROMOPHORE` round-tripping.
- **PyRosetta protocols (`relax`, `score`, `mutate`, `sample`, `dissociate`, `dock`):**
  - Centralized 4+1 constrained torsion + Cartesian relaxation engine (`run_constrained_relax`) with `ConstraintConfig`/`RelaxConfig` support and explicit flat-kwarg precedence.
  - Added single-pose score breakdowns (`"terms"`), `--ddg` comparisons, terminus/cutpoint-variant-preserving mutagenesis with cached WT baselines, multi-clone interface sampling, SVD/COM dissociation profiling, and bilateral / `--tether` hotspot docking.
  - Added single-write in-memory pose serialization via `std::ostringstream` (with disk fallback), cached clean dry `ScoreFunction` factories, and vectorized NumPy spatial queries for pocket, interface, and water filtering.
- **Utilities:**
  - `2fast2relax-cyz-correction` (`protocols/patch.py`) for checking, applying, or reverting the PyRosetta `CYZ.params` ideal `N-CA-CB` angle patch without initializing PyRosetta.
  - `2fast2relax-audit` (`protocols/audit.py`) with explicit `--offline` (carved `core.nodes`) and `--online` (live-RCSB `1ATP`) modes and `--quiet`/`--default`/`--verbose`/`--all` verbosity verification.
  - `2fast2relax-merge` (`protocols/merge.py`) for deterministic UTF-8 repository snapshots (`2fast2relax_merged.txt`).

### Verification & Hardening
- Added three-tier physics-invariant test suite (`tests/test_physics.py`) pinning physical constants, torsion-vs-Cartesian score weights, restraint scaling/anchoring, tether scaling, OpenMM PBC/metal/quench/PTM rules, and PyRosetta water pruning/`CYZ`/`HIS_D`/additive ΔG/tether mechanics.
- Hardened fail-fast CLI and Python API validation across all protocols (non-finite numeric checks, batch output collision checks, non-mutating `define_protocol` defaults, `constraint_log_mode` decoupling, and `verbose`-gated `init_pyrosetta` mismatch warnings).
