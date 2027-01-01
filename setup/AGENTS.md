# setup/ — Sector Source of Truth

## 1. Sector Role & Runtime Dependencies

`setup/` handles raw PDB/mmCIF sanitization, missing-atom/optional-loop repair, 3-tier ligand/PTM/chromophore parameterization, metal-aware protonation, TIP3P explicit solvation/equilibration/pruning, and `REMARK 3` metadata emission for downstream PyRosetta protocols.

- **Runtime dependencies:** OpenMM, PDBFixer, RDKit, OpenFF/GAFF2 (AmberTools when running AM1-BCC), NumPy, and SciPy, plus `core.*`.

## 2. Directory Inventory

| File | Layer | Responsibility |
| --- | --- | --- |
| `__init__.py` | `—` | Re-exports the top-level structure setup API via `__all__`. |
| `reformat.py` | `L0` | Raw PDB/mmCIF sanitization, model selection, AltLoc/water/5'-phosphate cleanup, chain-break splitting, inline chromophore `CONECT` records, `SEQRES` synthesis for mmCIF, PDBFixer repair, residue/chain standardization, and `METAL_RESIDUES`/`NATIVE_PTM_RESIDUES` definitions. |
| `params.py` | `L1` | 3-tier non-standard residue parameterization (user `.params`, SMILES/RCSB CCD + GAFF2, Tier-3 frozen harmonic XML), bond-order/copy harmonization, and Rosetta `.params` ICOOR generation/parsing. |
| `solvate.py` | `L2` | Metal-aware protonation variants, periodic TIP3P box equilibration and quench, minimum-image water wrapping, shell/structural water pruning, mmCIF occupancy/`_struct_conn` sanitization, and `REMARK 1/2/3` file emission with `.params` rollback cleanup. |

## 3. Import Rules & Layer Boundaries

- **Allowed internal imports:** `core.*` and strictly downward `setup.*` imports (`reformat` `L0` < `params` `L1` < `solvate` `L2`).
- **Forbidden imports:** Never import `engine` or `protocols` anywhere in `setup/` (enforced via AST by `tests/test_architecture.py:test_four_package_layer_boundaries`).

## 4. Public Exports & API Surface

- **`setup/__init__.py`:** `generate_rosetta_params`, `parse_rosetta_params`, `register_unknown_ligands`, `sanitize_raw_pdb`, `solvate_fixed_pose`.
- **`setup/reformat.py`:** `sanitize_raw_pdb`, `standardize_solute_topology`, `consolidate_and_renumber_waters`, `prepare_cleaned_solute`, plus shared residue sets including `NATIVE_PTM_RESIDUES` and `METAL_RESIDUES` (imported by `setup/params.py` and `setup/solvate.py`).
- **`setup/params.py`:** `parse_rosetta_params`, `generate_rosetta_params`, `fetch_ccd_template_mol`, `register_unknown_ligands`.
- **`setup/solvate.py`:** `get_metal_aware_variants`, `wrap_waters_minimum_image`, `solvate_fixed_pose`.
- **Re-exported by `protocols/process.py`:** `consolidate_and_renumber_waters`, `fetch_ccd_template_mol`, `generate_rosetta_params`, `get_metal_aware_variants`, `parse_rosetta_params`, `prepare_cleaned_solute`, `register_unknown_ligands`, `sanitize_raw_pdb`, `solvate_fixed_pose`, `standardize_solute_topology`, `wrap_waters_minimum_image` (alongside `core.cli.windows_to_wsl_path`).

## 5. Task Routing ("Where to Edit")

- **AltLocs, water normalization, 5'-phosphate strip, gap splitting, chromophore `CONECT`, or PDBFixer loop repair:** Edit `setup/reformat.py` (`L0`); update `tests/test_reformat.py`.
- **Ligand/PTM/chromophore detection, CCD lookup, GAFF2/Tier-3 templates, or `.params` ICOOR math:** Edit `setup/params.py` (`L1`); update `tests/test_params.py`.
- **Metal-aware protonation, OpenMM minimization/MD/quench, hydration pruning, mmCIF cleanup, or `REMARK 1/2/3` headers:** Edit `setup/solvate.py` (`L2`); update `tests/test_cif.py`.
- **Decomposed helper renames:** Keep names in `test_setup_decomposed_helpers_present` (`tests/test_architecture.py`) synchronized when renaming helpers in `reformat.py` or `params.py`.

## 6. Critical Invariants & Gotchas

- **3-tier parameterization & ICOOR verification:** `register_unknown_ligands` resolves non-standard residues and covalent polymer links through user `.params` -> SMILES/RCSB CCD + GAFF2 (`gaff-2.11`) -> Tier-3 frozen-solute harmonic XML fallback. `RES != IO_STRING` mismatches are rejected fail-fast, and `generate_rosetta_params` validates generated ICOOR geometry round-trips.
- **Preserving input ligand hydrogens & bare waters when `add_h=False`:** Do not strip explicit ligand hydrogens when hydrogen addition is disabled. When `add_h=False`, `solvate=False`, and `strip_waters=False` (`--addh off --solvation off --waters keep`), skip `_protonate_bare_waters` so bare crystal `HOH` residues retain only `O`.
- **`SEQRES` handling for loop repair:** mmCIF inputs synthesize `SEQRES` from `_entity_poly_seq`; when `max_loop_length > 0` lacks `SEQRES` records (including after mmCIF-to-PDB conversion), emit a warning rather than silently assuming full sequence coverage.
- **Metal-aware protonation:** `get_metal_aware_variants` assigns coordinating `CYX` thiolate, `HID`/`HIE`, and `ASP`/`GLU` protonation states at target pH to preserve metal coordination geometry during OpenMM solvation.
- **Water chain validation:** `water_chain_override` in `solvate_fixed_pose` must be a single character from `CHAIN_ID_POOL`; on collision with a solute chain, warn (when verbose) and select the next free chain ID.
- **OpenMM mmCIF sanitization:** `_sanitize_openmm_cif_lines` normalizes zero/missing `_atom_site.occupancy` values (`0`, `0.0`, `0.000`, `?`, `.`) to `1.00` and drops intra-residue and adjacent inline-peptide `_struct_conn` rows using `_parse_signed_int` so PyRosetta does not drop atoms or fail parsing OpenMM-written `.cif` files.
- **Batch banner gating:** `solvate_fixed_pose` gates only the `PROCESS` protocol banner on `not _in_batch` so per-file KV summary blocks remain intact during batch runs.
- **`REMARK 1/2/3` headers & `.params` rollback:** Output structures carry `REMARK 3 ROSETTA_PARAMS` and `REMARK 3 FIXED_CHROMOPHORE` headers (prefixed with `# ` after `data_` in mmCIF). If output writing fails downstream, `solvate_fixed_pose` unlinks only newly created `.params` tracked in `created_params` (never user `--ligand-params` sources).
- **Guarded decomposed helpers:** `tests/test_architecture.py:test_setup_decomposed_helpers_present` asserts callable presence of `_extract_model_records`, `_group_and_filter_residues`, `_detect_polymer_chromophores`, `_segment_chains`, and `_serialize_pdb_with_conect` in `setup/reformat.py`, and `_choose_root_triple`, `_build_icoor_tree`, `_format_params_text`, `_scan_unknown_links`, `_resolve_ligand_mol`, `_harmonize_ligand_copy`, `_register_forcefield_template`, and `_emit_params_file` in `setup/params.py`.
- **`NATIVE_PTM_RESIDUES` placement:** `NATIVE_PTM_RESIDUES` and `METAL_RESIDUES` are defined in `setup/reformat.py` and imported by `setup/params.py` and `setup/solvate.py` (not in `core/constants.py`).
- **Repaired-atom & polymer-H quench relaxation:** `prepare_cleaned_solute` records PDBFixer-repaired heavy atoms in `log_out["repaired_heavy_atoms"]` as standardized `(chain_id, res_id, icode, atom_name)` tuples (surviving `modeller.delete(input_hs)`). `solvate_fixed_pose` creates the PME system with `constraints=None, rigidWater=True` (preserving SETTLE on TIP3P waters while avoiding mixed-mass H-bond constraints) and unfreezes only Amber14 polymer hydrogens (`PROTEIN_RESIDUES | NUCLEIC_RESIDUES`) and those repaired polymer heavy atoms during pre-MD minimization and post-MD quench, while keeping all `num_fixed_atoms` non-water solute atoms frozen during MD and keeping Tier-3, ligand, PTM, metal, and experimental heavy atoms at `mass = 0` throughout.

## 7. Verification Commands

```bash
ruff check .
ruff format --check .
pytest -v tests/test_reformat.py tests/test_params.py tests/test_cif.py
pytest -v -m openmm tests/test_architecture.py
```

---
*Sync rule: When modifying files, exports, rules, or gotchas in this folder, update this `AGENTS.md` in the same commit.*
