## 2fast2relax

[![License: MIT](https://img.shields.io/github/license/proteart/2fast2relax)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg?style=flat-square)](https://www.python.org/downloads/)

<img src="https://i.imgur.com/TELp0Mj.png" alt="2fast2relax figure" width="250" align="right">

An end-to-end structural biology and protein-engineering suite pairing OpenMM structure preparation and explicit-solvent equilibration with PyRosetta constrained relaxation, scoring, mutagenesis, interface $\Delta G$ sampling, dissociation profiling, and hotspot-tethered docking.

Handles proteins, DNA/RNA complexes, small-molecule ligands, native PTMs, covalently linked chromophores, metal coordination sites, and explicit structural hydration shells—supporting single structures or batch directories with automated `.params` generation, residue-level mobility controls, and structured CSV/JSON exports across all CLI protocols.

## Installation

#### Local (macOS / Linux / WSL2)

Installing exposes the 10 console commands `2fast2relax-process`, `2fast2relax-relax`, `2fast2relax-score`, `2fast2relax-mutate`, `2fast2relax-sample`, `2fast2relax-dissociate`, `2fast2relax-dock`, `2fast2relax-cyz-correction`, `2fast2relax-audit`, and `2fast2relax-merge` alongside `python -m protocols.<name>`.

```bash
git clone https://github.com/proteart/2fast2relax.git
cd 2fast2relax
conda env create -f env.yaml
conda activate 2fast2relax
python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
pip install --no-deps -e .
```

#### NVIDIA GPU acceleration

With `--platform auto` (the default), OpenMM checks platforms in order: `CUDA` → `OpenCL` → `CPU` → `Reference`.

```bash
nvidia-smi
python -c "import openmm; print([openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())])"
conda install -c conda-forge "openmm" "cuda-version=12"
2fast2relax-process input.pdb --platform CUDA
```

#### Google Colab

To enable GPU acceleration for OpenMM preparation on Colab, select a GPU runtime first (`Runtime → Change runtime type → GPU`).

```bash
!git clone https://github.com/proteart/2fast2relax.git /content/2fast2relax
%cd /content/2fast2relax

!pip install -q 'condacolab==0.1.*'
import condacolab
condacolab.install()

%cd /content/2fast2relax
!mamba install -y -c conda-forge --file requirements.txt
!pip install -q pyrosetta-installer
!python -c "import pyrosetta_installer; pyrosetta_installer.install_pyrosetta()"
!pip install --no-deps -e .
```

## Quickstart & Protocols

Run `<command> --help` (or `python -m protocols.<name> --help`) for the full option list.

| Command | Module | Purpose |
| :--- | :--- | :--- |
| **2fast2relax-process** | protocols.process | Clean structures, repair loops/atoms, parameterize ligands & PTMs, and equilibrate a TIP3P water shell in OpenMM. |
| **2fast2relax-relax** | protocols.relax | Run constrained 4+1 torsion & Cartesian relaxation in PyRosetta with optional SmallShear moves and CSV/JSON export. |
| **2fast2relax-score** | protocols.score | Compute single-pose energy breakdowns, per-residue rankings, WT-vs-mutant ΔΔG (--ddg), and interface metrics. |
| **2fast2relax-mutate** | protocols.mutate | Generate point mutants (--mutate) or saturation libraries (--saturate) with matched-WT local/full relaxation and ΔΔG. |
| **2fast2relax-sample** | protocols.sample | Sample multi-clone rigid-body perturbations to compute ensemble binding ΔG across bound and unbound states. |
| **2fast2relax-dissociate** | protocols.dissociate | Pull partners along the SVD normal or COM axis to profile ΔG(d), dissociation gradients, and AUC affinity. |
| **2fast2relax-dock** | protocols.dock | Run bilateral interface optimization or hotspot-tethered docking (--tether), ranked by i_e, s_c, and dSASA. |
| **2fast2relax-cyz-correction** | protocols.cyzpatch | Check, apply, or revert the PyRosetta CYZ.params ideal N-CA-CB angle patch (102.76° → 110.60°). |
| **2fast2relax-audit** | protocols.audit | Run the 8-step end-to-end audit in `--offline` (grid nodes) or `--online` (live-RCSB 1ATP) mode validating CLI contracts and physics bounds. |
| **2fast2relax-merge** | protocols.merge | Merge repository text files deterministically into a single UTF-8 snapshot (`<repo_root>/2fast2relax_merged.txt`). |

## Usage & CLI Flags

All examples below use the installed `2fast2relax-*` console commands (after `pip install --no-deps -e .`); `python -m protocols.<name>` accepts identical flags.

### 2fast2relax-process (protocols.process)

Cleans raw `.pdb`/`.cif` (and `.gz`) inputs, resolves AltLocs and chain breaks, repairs missing heavy atoms and optional short loops via PDBFixer, parameterizes non-standard ligands/chromophores/PTMs (3-tier `.params`/GAFF2/Tier-3 XML), protonates at target `--pH` with metal-aware variants, and equilibrates an explicit TIP3P hydration shell in OpenMM before standardizing chain/residue IDs and writing `REMARK 3` headers for PyRosetta.

```text
2fast2relax-process [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz)
--output PATH                                           Output structure path (.pdb or .cif; default: <input>_processed.<ext>)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--model INT                                             MODEL number to extract from multi-model files (default: 1)
--renumber {per-chain,continuous,keep}                  Residue renumbering mode (default: per-chain)
--water-chain CHAR                                      Explicit 1-char chain ID for retained waters (default: next sequential letter)
--buffers {exclude,keep}                                Crystallization buffers/salts/cryoprotectants (SO4, GOL, EDO, PEG, etc.) (default: exclude)
--glycans {keep,exclude}                                Carbohydrate/glycan residues (NAG, MAN, BMA, FUC, etc.) (default: keep)
--whitelist RES[,RES...]                                Whitelist specific buffer/heterogen/ion 3-letter code(s) to keep
--max-loop-length INT                                   Rebuild missing internal loops up to this length with PDBFixer (default: 0)
--padding FLOAT                                         Periodic box solvent padding in nm (default: 1.0)
--solvent-shell FLOAT                                   Retained hydration shell cutoff in nm (default: 0.5)
--solvation {on,off}                                    Run OpenMM explicit solvation and equilibration ('off' cleans, parameterizes, protonates, and standardizes only) (default: on)
--hydration {shell,structural}                          Retained water pruning mode: 'shell' (keep waters within --solvent-shell) or 'structural' (metal-coordinating <=2.8 Å and >=2-residue polar-bridging <=3.4 Å waters matching 2fast2relax-relax) (default: shell)
--ionic-strength FLOAT                                  Bulk ionic strength during equilibration in M (default: 0.15)
--steps INT                                             Equilibration steps (default: 15000 = 30 ps at 2 fs)
--timestep-fs FLOAT                                     MD integration timestep in fs (default: 2.0)
--quench-iter INT                                       Post-MD minimization iterations (0=full convergence, -1=skip, default: 1000)
--platform {auto,CUDA,OpenCL,CPU,Reference}             OpenMM platform (default: auto)
--pH FLOAT                                              Target pH for OpenMM hydrogen addition (default: 7.4)
--seed INT                                              Random seed for reproducible Langevin equilibration
--waters {exclude,keep}                                 Pre-existing input water (HOH) handling before solvation (default: exclude)
--addh {on,off}                                         Add hydrogens at target pH (default: on)
--heterogens {keep,exclude}                             Non-standard ligand handling ('exclude' strips instead of parameterizing) (default: keep)
--nonstandards {replace,keep}                           Non-standard polymer residues (e.g. MSE->MET) (default: replace)
--ligand-smiles RES=SMILES                              Explicit SMILES for ligand bond-order assignment (repeatable)
--ligand-params [RES=]PATH                              Existing Rosetta .params file for a ligand (repeatable)
--params {on,off}                                       Write Rosetta .params files alongside the processed structure (default: on)
--quiet                                                 Suppress terminal output
--verbose                                               Enable detailed sanitization, ligand parameterization, and water/protonation diagnostics
```

### 2fast2relax-relax (protocols.relax)

Runs centralized 4+1 constrained torsion + Cartesian relaxation in PyRosetta (scaled by `--relax-scale`; default `2` = 8 ramp + 2 plateau = 10 cycles) with sinusoidal `fa_rep` ramping, DSSP/pocket/ligand/metal/base-pair/interface/chromophore constraints, optional `--smallshear` backbone moves, residue-level mobility controls, and per-cycle CSV/JSON trajectory export.

```text
2fast2relax-relax [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; supports Windows or POSIX/WSL paths)
--output PATH                                           Output structure path (.pdb or .cif; default: <input>_relaxed.<ext>)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
--dump-all                                              Dump every relaxation cycle pose (<input>_cycleXX_relaxed.<ext>) in the output/input structure directory
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--pymol                                                 Stream relaxation frames to PyMOL via PyMOLMover (default: off)
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--pocket-cutoff FLOAT                                   Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)
--pocket-scale STR                                      Multiplier on pocket flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--ligand-scale STR                                      Multiplier on ligand flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--coordinate-scale STR                                  Multiplier on coordinate flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--interface-scale STR                                   Multiplier on interface flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--metal-constraint {on,off}                             Enable or disable metal coordination constraints (default: on)
--basepair-constraint {on,off}                          Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)
--quiet                                                 Suppress per-cycle score/RMSD logging
--verbose                                               Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs
--relax-scale N                                         Multiplier for the centralized 4+1 relaxation schedule (ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; default: 2)
--torsion-iterations INT                                Max iterations per torsion minimization (default: 75)
--cartesian-iterations INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                                       Minimizer convergence tolerance (default: 0.0001)
--reference {initial,current}                           Coordinate constraint reference pose: 'initial' (alpha=1) or 'current' (alpha=0) (default: sinusoidal initial->current morphing)
--mobile-residues RES [RES ...]                         Restrict mobility to specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --mobile-residues E166,F85 ligand)
--fixed-residues RES [RES ...]                          Freeze specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --fixed-residues ligand metal A:10-25)
--shell-cutoff [Å]                                      Activate local-shell relaxation within cutoff (Å) of --mobile-residues / target sites (bare flag = 8 Å)
--dof {all,sidechain,backbone}                          Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)
--scorefunction STR                                     Rosetta scorefunction name (default: ref2015_cart)
--mode {full,pack,minimize,torsion,cartesian}           Execution mode: full, pack, minimize, torsion, cartesian (default: full)
--smallshear [SCALE]                                    Apply DSSP-scaled Shear/Small backbone moves during fa_rep ramping; pass optional multiplier (bare flag or 1 = 1x, e.g. --smallshear 0.5 or --smallshear 2; default: 0 = off)
--smallshear-constant                                   Keep --smallshear move amplitudes constant across all cycles (works both with and without fa_rep ramping)
```

### 2fast2relax-score (protocols.score)

Evaluates dry or hydrated (`--score-waters`) single-pose weighted energy decompositions and per-residue energy rankings, or compares a mutant structure (`--ddg MUT_STRUCTURE`) against a WT reference for whole-pose, local-shell, per-residue, and optional interface $\Delta\Delta G$.

```text
2fast2relax-score [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; WT reference when --ddg is used)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--quiet                                                 Suppress terminal score/ΔΔG reports
--verbose                                               Accepted for CLI symmetry across protocols; full score/ΔΔG decompositions are shown by default
--ddg MUT_STRUCTURE                                     Mutated structure (.pdb/.cif) to compare against input_pdb (computes Mut - WT ΔΔG)
--scorefunction STR                                     Rosetta scorefunction name (default: ref2015_cart)
--per-residue                                           Print per-residue energy ranking (single mode) or per-residue ΔΔG table (--ddg mode)
--top INT                                               Maximum rows shown in --per-residue table; 0 = show all (default: 25)
--shell-cutoff FLOAT                                    Distance cutoff (Å) around mutated site(s) for local-shell ΔΔG summary (default: 8)
--min-ddg FLOAT                                         Minimum |ΔΔG| (REU) for non-mutated residues in --per-residue --ddg table (default: 0.05)
--interface                                             Also report InterfaceAnalyzerMover metrics (includes retained waters with --score-waters; auto-inferred for 2 solute chains or set --group-a/--group-b)
--group-a CHAINS [CHAINS ...]                           Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; auto-inferred for 2-chain poses)
--group-b CHAINS [CHAINS ...]                           Partner B chain IDs (e.g. --group-b E,F or --group-b EF; auto-inferred for 2-chain poses)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
```

### 2fast2relax-mutate (protocols.mutate)

Generates single/multi-point mutants (`--mutate`), per-site saturation mutagenesis libraries (`--saturate`), or comma-separated independent variant groups (`--mutate R42D, E166A F85W`) with fixed-neighbor packing by default or matched-WT centralized 4+1 (scaled by `--relax-scale`; 75/50 min iters) `--relax local` / `--relax full`, reporting whole-pose $\Delta\Delta G$, sidechain $\chi$ geometry, and optional interface $\Delta\Delta G$.

```text
2fast2relax-mutate [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; supports Windows or POSIX/WSL paths)
--output PATH                                           Output structure path (.pdb or .cif; single variant) or output directory (ensemble; default: <input>_<tag>.<ext> or <input>_mutants/)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--pymol                                                 Stream relaxation frames to PyMOL via PyMOLMover (default: off)
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--pocket-cutoff FLOAT                                   Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)
--pocket-scale STR                                      Multiplier on pocket flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--ligand-scale STR                                      Multiplier on ligand flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--coordinate-scale STR                                  Multiplier on coordinate flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--interface-scale STR                                   Multiplier on interface flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--metal-constraint {on,off}                             Enable or disable metal coordination constraints (default: on)
--basepair-constraint {on,off}                          Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)
--quiet                                                 Suppress per-variant and summary logging
--verbose                                               Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs
--mutate MUT [MUT ...]                                  Single/multi-point mutation(s); space/'+' groups co-mutations into one variant, commas separate independent variants (e.g. --mutate E166A F85W, R42D)
--saturate SITE [SITE ...]                              Site(s) for saturation mutagenesis; space/'+' couples symmetric sites into simultaneous mutants, commas separate independent site groups (e.g. --saturate E166, F85 or --saturate A53 B53, A54 B54)
--aa AAS                                                Allowed target 1-letter amino acids for --saturate (default: ACDEFGHIKLMNPQRSTVWY)
--exclude-aa AAS                                        1-letter amino acids to exclude from --saturate (e.g. --exclude-aa CP)
--wildtype {on,off}                                     Include WT identity in --saturate ensemble (default: on)
--force                                                 Allow mutating metal-coordinating or disulfide-bonded residues
--relax [{none,local,full}]                             Relaxation scope with matched WT control: 'none' (pack mutated sidechain only), 'local' (4+1 local-shell relax scaled by --relax-scale; default if bare --relax is passed), or 'full' (4+1 full-pose relax scaled by --relax-scale) (default: none)
--relax-scale N                                         Multiplier for the centralized 4+1 relaxation schedule (ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; default: 1)
--shell-cutoff FLOAT                                    Heavy-atom radius (Å) around mutated site(s) for --relax local and local-shell ΔΔG (default: 8)
--torsion-iterations INT                                Max iterations per torsion minimization (default: 75)
--cartesian-iterations INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                                       Minimizer convergence tolerance (default: 0.0001)
--reference {initial,current}                           Coordinate constraint reference pose: 'initial' (alpha=1) or 'current' (alpha=0) (default: sinusoidal initial->current morphing)
--mobile-residues RES [RES ...]                         Restrict mobility to specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --mobile-residues E166,F85 ligand)
--fixed-residues RES [RES ...]                          Freeze specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --fixed-residues ligand metal A:10-25)
--dof {all,sidechain,backbone}                          Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)
--mode {full,pack,minimize,torsion,cartesian}           Execution mode: full, pack, minimize, torsion, cartesian (default: full)
--scorefunction STR                                     Scorefunction for local relaxation and ΔΔG evaluation (default: ref2015_cart)
--per-residue                                           Print per-residue ΔΔG breakdown table for each variant
--top INT                                               Max rows shown in --per-residue ΔΔG table; 0 = all (default: 25)
--min-ddg FLOAT                                         Min |ΔΔG| (REU) for bystander residues in --per-residue table (default: 0.05)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--dump {on,off}                                         Write mutant structure file(s) to disk (default: on)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
--interface                                             Also compute InterfaceAnalyzerMover Δi_e / Δs_c / ΔdSASA (includes retained waters with --score-waters; auto-inferred for 2 solute chains or set --group-a/--group-b)
--group-a CHAINS [CHAINS ...]                           Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; auto-inferred for 2-chain poses)
--group-b CHAINS [CHAINS ...]                           Partner B chain IDs (e.g. --group-b E,F or --group-b EF; auto-inferred for 2-chain poses)
```

### 2fast2relax-sample (protocols.sample)

Runs multi-clone rigid-body perturbation, bound/separated interface relaxation (or 4+1 `--relax full`, scaled by `--relax-scale`), and ensemble binding $\Delta G$ analysis with optional per-residue $\Delta G$ rankings, interface composition, and CSV/JSON export.

```text
2fast2relax-sample [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; supports Windows or POSIX/WSL paths)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
--dump-all                                              Dump all complexed clone poses (<input>_cloneXX_sampled.<ext>) to --output-directory or the input structure directory (excludes separated reference poses)
--group-a CHAINS [CHAINS ...]                           Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; auto-inferred for 2-chain poses)
--group-b CHAINS [CHAINS ...]                           Partner B chain IDs (e.g. --group-b E,F or --group-b EF; auto-inferred for 2-chain poses)
--interface-cutoff FLOAT                                Heavy-atom interface detection cutoff in Å (default: 5.0)
--interface-name STR                                    Custom display label for terminal reports (default: '<A>-<B> interface')
--per-residue                                           Print per-residue ΔG rankings, interface size, and residue composition
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--pymol                                                 Stream relaxation frames to PyMOL via PyMOLMover (default: off)
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--pocket-cutoff FLOAT                                   Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)
--pocket-scale STR                                      Multiplier on pocket flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--ligand-scale STR                                      Multiplier on ligand flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--coordinate-scale STR                                  Multiplier on coordinate flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--interface-scale STR                                   Multiplier on interface flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--metal-constraint {on,off}                             Enable or disable metal coordination constraints (default: on)
--basepair-constraint {on,off}                          Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)
--quiet                                                 Suppress per-iteration and summary logging
--verbose                                               Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs
--clones INT                                            Number of perturbation/relaxation replicates (default: 10)
--translation-jitter FLOAT                              Max rigid-body translation jitter in Å (default: 0.25)
--rotation-jitter FLOAT                                 Max rigid-body rotation jitter in degrees (default: 1.25)
--jitter-scale FLOAT                                    Multiplier applied to translation and rotation jitter amplitudes, e.g. 0 to disable, 0.5 to halve, or 2 to double (default: 1)
--separation FLOAT                                      Partner separation distance in Å for unbound scoring (default: 250.0)
--pull-mode {svd,com}                                   Partner separation axis: 'svd' (interface plane normal with COM fallback) or 'com' (whole-partner COM-to-COM vector) (default: svd)
--relax-scale N                                         Multiplier for the centralized 4+1 relaxation schedule (ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; default: 1)
--torsion-iterations INT                                Max iterations per torsion minimization (default: 75)
--cartesian-iterations INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                                       Minimizer convergence tolerance (default: 0.0001)
--reference {initial,current}                           Coordinate constraint reference pose: 'initial' (alpha=1) or 'current' (alpha=0) (default: sinusoidal initial->current morphing)
--mobile-residues RES [RES ...]                         Restrict mobility to specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --mobile-residues E166,F85 ligand)
--fixed-residues RES [RES ...]                          Freeze specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --fixed-residues ligand metal A:10-25)
--shell-cutoff [Å]                                      Activate local-shell relaxation within cutoff (Å) of --mobile-residues / target sites (bare flag = 8 Å)
--dof {all,sidechain,backbone}                          Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)
--scorefunction STR                                     Rosetta scorefunction name (default: ref2015_cart)
--mode {full,pack,minimize,torsion,cartesian}           Execution mode: full, pack, minimize, torsion, cartesian (default: full)
--smallshear [SCALE]                                    Apply DSSP-scaled Shear/Small backbone moves (bare flag or 1 = 1x; float multiplier e.g. 0.5 or 2; default: 0 = off)
--relax {local,full}                                    Relaxation scope: 'local' (interface-focused 4+1 relaxation) or 'full' (full-pose 4+1 relaxation scaled by --relax-scale with interface repacking (75/50 min iters, initial->current coord ramp) across both partners in bound and separated states) (default: local)
```

### 2fast2relax-dissociate (protocols.dissociate)

Generates jittered bound replicate clones and pulls Partner B across a series of separation distances along the SVD interface normal or COM vector, computing per-distance $\Delta G(d)$, mean gradient $\Delta G$, and integrated AUC affinity metrics.

```text
2fast2relax-dissociate [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; supports Windows or POSIX/WSL paths)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
--dump-all                                              Dump all bound (d=0) and pull-distance clone poses (<input>_cloneXX_dY.YY_dissociated.<ext>) to --output-directory or the input structure directory (excludes separated reference poses)
--group-a CHAINS [CHAINS ...]                           Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; auto-inferred for 2-chain poses)
--group-b CHAINS [CHAINS ...]                           Partner B chain IDs (e.g. --group-b E,F or --group-b EF; auto-inferred for 2-chain poses)
--interface-cutoff FLOAT                                Heavy-atom interface detection cutoff in Å (default: 5.0)
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--pymol                                                 Stream relaxation frames to PyMOL via PyMOLMover (default: off)
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--pocket-cutoff FLOAT                                   Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)
--pocket-scale STR                                      Multiplier on pocket flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--ligand-scale STR                                      Multiplier on ligand flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--coordinate-scale STR                                  Multiplier on coordinate flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--interface-scale STR                                   Multiplier on interface flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--metal-constraint {on,off}                             Enable or disable metal coordination constraints (default: on)
--basepair-constraint {on,off}                          Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)
--quiet                                                 Suppress per-clone and summary logging
--verbose                                               Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs
--clones INT                                            Number of jittered bound replicate clones (default: 5)
--distances DISTANCES [DISTANCES ...]                   Separation distances in Å (default: 0.25 0.5 0.75 1 1.5 2 3 4 5 6 8 10 12)
--distance-scale FLOAT                                  Multiplier applied to separation distances, e.g. 0.5 to halve or 2 to double (default: 1)
--separation FLOAT                                      Per-clone unbound reference separation distance in Å (default: 250.0)
--pull-mode {svd,com}                                   Partner separation axis: 'svd' (interface plane normal with COM fallback) or 'com' (whole-partner COM-to-COM vector) (default: svd)
--translation-jitter FLOAT                              Max rigid-body translation jitter in Å (default: 0.25)
--rotation-jitter FLOAT                                 Max rigid-body rotation jitter in degrees (default: 1.25)
--jitter-scale FLOAT                                    Multiplier applied to translation and rotation jitter amplitudes, e.g. 0 to disable, 0.5 to halve, or 2 to double (default: 1)
--relax-scale N                                         Multiplier for the centralized 4+1 relaxation schedule (ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; default: 1)
--torsion-iterations INT                                Max iterations per torsion minimization (default: 75)
--cartesian-iterations INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                                       Minimizer convergence tolerance (default: 0.0001)
--reference {initial,current}                           Coordinate constraint reference pose: 'initial' (alpha=1) or 'current' (alpha=0) (default: sinusoidal initial->current morphing)
--mobile-residues RES [RES ...]                         Restrict mobility to specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --mobile-residues E166,F85 ligand)
--fixed-residues RES [RES ...]                          Freeze specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --fixed-residues ligand metal A:10-25)
--shell-cutoff [Å]                                      Activate local-shell relaxation within cutoff (Å) of --mobile-residues / target sites (bare flag = 8 Å)
--dof {all,sidechain,backbone}                          Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)
--scorefunction STR                                     Rosetta scorefunction name (default: ref2015_cart)
--mode {full,pack,minimize,torsion,cartesian}           Execution mode: full, pack, minimize, torsion, cartesian (default: full)
--smallshear [SCALE]                                    Apply DSSP-scaled Shear/Small backbone moves on bound clones (default: 0 = off)
--relax {local,full}                                    Relaxation scope: 'local' (interface-focused 4+1 relaxation) or 'full' (full-pose 4+1 relaxation scaled by --relax-scale with interface repacking (75/50 min iters, initial->current coord ramp) across both partners in bound, reference, and pull states) (default: local)
```

### 2fast2relax-dock (protocols.dock)

Runs multi-clone bilateral interface optimization (default) or two-stage hotspot-tethered docking (`--tether`: Stage 1 rigid-body pull onto the hotspot patch normal, Stage 2 Partner B backbone refinement) using the centralized 4+1 engine (scaled by `--relax-scale`), ranks clones by composite `i_e`, `s_c`, and `dSASA`, and dumps the top-ranked pose.

```text
2fast2relax-dock [input_pdb] [options]

input_pdb                                               Path to input structure (.pdb, .pdb.gz, .cif, .mmcif, .cif.gz; supports Windows or POSIX/WSL paths)
--output PATH                                           Output structure path (.pdb or .cif) for top-ranked clone (default: <input>_docked.<ext>)
--output-format {auto,pdb,cif}                          Output structure format when --output is omitted or in batch/--dump-all mode (default: auto = match input format)
--input-directory DIR                                   Batch-process all structure files in this directory instead of a single input_pdb
--output-directory DIR                                  Directory to write output structure files (created if missing)
--output-csv PATH                                       Export tabular summary/results to a CSV file
--output-json PATH                                      Export full structured results to a JSON file
--dump-all                                              Dump all ranked clone poses (<input>_rankXX_cloneYY_docked.<ext>) in the output/input structure directory
--group-a CHAINS [CHAINS ...]                           Partner A chain IDs (e.g. --group-a A,B,C,D or --group-a ABCD; auto-inferred for 2-chain poses)
--group-b CHAINS [CHAINS ...]                           Partner B chain IDs (e.g. --group-b E,F or --group-b EF; auto-inferred for 2-chain poses)
--interface-cutoff FLOAT                                Heavy-atom interface detection cutoff in Å (default: 5.0)
--threads INT                                           Number of PyRosetta threads (default: 1)
--seed INT                                              Constant random seed for reproducible relaxation (default: None)
--extra-flags STR                                       Additional raw flags passed to pyrosetta.init()
--pymol                                                 Stream relaxation frames to PyMOL via PyMOLMover (default: off)
--waters {structural,all,none}                          Water handling during pose preparation: 'structural' (keep metal-coordinating and polar-bridging waters), 'all' (keep all input waters), or 'none' (strip all waters) (default: structural)
--score-waters                                          Include retained waters during scoring, interface energy/ΔG, and ΔΔG evaluation
--deprotonation {on,off}                                Automatic deprotonation/tautomer adjustment of metal-coordinating residues (default: on)
--pocket-cutoff FLOAT                                   Distance cutoff (Å) around ligands/metals/chromophores for pocket detection (default: 4.0)
--pocket-scale STR                                      Multiplier on pocket flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--ligand-scale STR                                      Multiplier on ligand flat-bottom coordinate tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--coordinate-scale STR                                  Multiplier on coordinate flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--interface-scale STR                                   Multiplier on interface flat-bottom tolerance (0 = harmonic, 0.5 = half, 2 = 2x wider, 'off' = disabled; default: 1)
--metal-constraint {on,off}                             Enable or disable metal coordination constraints (default: on)
--basepair-constraint {on,off}                          Enable or disable nucleic acid Watson-Crick base-pair constraints (default: on)
--quiet                                                 Suppress per-clone and summary logging
--verbose                                               Enable detailed score decompositions, chain/jump tables, and per-cycle restraint logs
--clones INT                                            Number of perturbed sampling clones (default: 25)
--translation-jitter FLOAT                              Max rigid-body translation jitter in Å (default: 0.25)
--rotation-jitter FLOAT                                 Max rigid-body rotation jitter in degrees (default: 1.25)
--jitter-scale FLOAT                                    Multiplier applied to translation and rotation jitter amplitudes, e.g. 0 to disable, 0.5 to halve, or 2 to double (default: 1)
--relax-scale N                                         Multiplier for the centralized 4+1 relaxation schedule (ramp=4×N, plateau=1×N, total=5×N; e.g. 1=4+1, 2=8+2, 4=16+4, 5=20+5; default: 1)
--torsion-iterations INT                                Max iterations per torsion minimization (default: 75)
--cartesian-iterations INT                              Max iterations per Cartesian minimization (default: 50)
--tolerance FLOAT                                       Minimizer convergence tolerance (default: 0.0001)
--tether RES [RES ...]                                  Hotspot residue labels on Partner A (e.g. --tether E166 E144 F85 or E166,E144,F85) forming a patch whose outward normal guides Partner B
--tether-offset FLOAT                                   Partner B COM hover distance (Å) along the outward hotspot patch normal (default: auto from Partner B Rg)
--tether-stddev FLOAT                                   Harmonic tether stddev (Å) for hotspot patch guidance (default: 10)
--stage2-mobile-jump                                    Keep Partner B rigid-body jump mobile during Stage 2 (--tether mode only)
--top INT                                               Maximum ranked clones shown in summary table; 0 = show all (default: 50)
--reference {initial,current}                           Coordinate constraint reference pose: 'initial' (alpha=1) or 'current' (alpha=0) (default: sinusoidal initial->current morphing)
--mobile-residues RES [RES ...]                         Restrict mobility to specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --mobile-residues E166,F85 ligand)
--fixed-residues RES [RES ...]                          Freeze specific PDB residues/ranges, chains, or classes (protein, ligand, metal, water, nucleic, dna, rna; e.g. --fixed-residues ligand metal A:10-25)
--shell-cutoff [Å]                                      Activate local-shell relaxation within cutoff (Å) of --mobile-residues / target sites (bare flag = 8 Å)
--dof {all,sidechain,backbone}                          Degrees of freedom to optimize: 'all', 'sidechain', or 'backbone' (default: all)
--scorefunction STR                                     Rosetta scorefunction name (default: ref2015_cart)
--mode {full,pack,minimize,torsion,cartesian}           Execution mode: full, pack, minimize, torsion, cartesian (default: full)
--smallshear [SCALE]                                    Apply DSSP-scaled Shear/Small backbone moves on interface / Partner B before relaxation (default: 0 = off)
--relax {local,full}                                    Relaxation scope: 'local' (interface-focused 4+1 relaxation) or 'full' (full-pose 4+1 relaxation scaled by --relax-scale with interface repacking (75/50 min iters, initial->current coord ramp) in default mode; not supported with --tether) (default: local)
```

### 2fast2relax-cyz-correction (protocols.cyzpatch)

Patches PyRosetta's `CYZ.params` ideal `N-CA-CB` angle (`102.76° -> 110.60°`), saving a `CYZ.params.bak` backup alongside the upstream file. Mutually exclusive `--check` and `--revert` flags verify or restore the upstream parameters.

```text
2fast2relax-cyz-correction [options]

--check                                                 Verify whether CYZ.params is patched (exits with status 1 if unpatched)
--revert                                                Restore upstream CYZ.params
```

### 2fast2relax-audit (protocols.audit)

Requires explicitly selecting a mode (`--offline` or `--online`) **and** a verbosity level (`--quiet`, `--default`, `--verbose`, or `--all`). Executes all 8 end-to-end checks (`cyzpatch --check`, `process`, `relax`, `score`, `mutate`, `sample`, `dock`, and `dissociate`) via subprocess, verifying log contracts, exported CSV/JSON schemas, and physics sanity bounds.

```text
2fast2relax-audit (--offline | --online) (--quiet | --default | --verbose | --all) [options]

--offline                                               Run offline randomized single-pass plumbing check using core.grid_nodes
--online                                                Run live-RCSB 1ATP 8-step physics & contract audit (or pass --input for local 1ATP)
--quiet                                                 Forward --quiet to protocol steps (verifying 0 stdout bytes) and suppress terminal output on pass (writes failure summary to stderr on failure)
--default                                               Stream standard concise protocol output and final audit summary
--verbose                                               Forward --verbose to protocol steps and stream detailed decompositions, fold trees, and restraint logs
--all                                                   Run all three verbosity modes (--quiet, --default, and --verbose) sequentially
--output-directory DIR                                  Directory to store inputs, logs, structures, and CSV/JSON exports (default: temp dir)
--input PATH                                            Optional local 1ATP.cif or 1ATP.cif.gz path for --online mode (offline replay)
--seed INT                                              Random seed for audit steps (default: random for --offline, 42 for --online)
--platform {auto,CUDA,OpenCL,CPU,Reference}             OpenMM platform passed to protocols.process (default: auto)
--keep-files                                            Keep the temporary working directory on exit and print its path under AUDIT SUMMARY
```

### 2fast2relax-merge (protocols.merge)

Walks the repository root deterministically and overwrites `<repo_root>/2fast2relax_merged.txt` (or `--output`) with a single UTF-8 snapshot using `==================== <rel> ====================` headers. Skips build/cache directories, binary files, scratch structure/parameter outputs, `_merged.txt`, `*_merged.txt`, and the resolved output target itself.

```text
2fast2relax-merge [options]

--root DIR                                              Repository root directory (default: auto-detect from current directory)
--output PATH                                           Output merged text file (default: <repo_root>/2fast2relax_merged.txt)
--quiet                                                 Suppress terminal output
```

## Repository Layout

```text
2fast2relax/
├── core/                 # Shared constants, mmCIF tokenizer, console formatters, CLI helpers, and carved motif nodes (cif.py, cli.py, console.py, constants.py, grid_nodes.py)
├── setup/                # OpenMM / PDBFixer / RDKit structure setup stack (icoor.py, params.py, reformat.py, reporting.py, solvate.py)
├── engine/               # Lazy PyRosetta package (config, constraints, export, mutagenesis, operations, prepare, primitives, relaxation, reporting, runner, scoring, and structures)
├── protocols/            # 10 importable CLI protocol & utility modules
│   ├── audit.py
│   ├── cyzpatch.py
│   ├── dissociate.py
│   ├── dock.py
│   ├── merge.py
│   ├── mutate.py
│   ├── process.py
│   ├── relax.py
│   ├── sample.py
│   └── score.py
├── tests/                # Pure-Python, AST architecture, OpenMM, PyRosetta, and opt-in audit tests
└── pyproject.toml        # Packaging metadata, console scripts, Ruff, and pytest config
```

## Development

```bash
ruff check .
ruff format --check .
pytest -v
2fast2relax-audit --offline --default --seed 42
2fast2relax-audit --online --default
```
