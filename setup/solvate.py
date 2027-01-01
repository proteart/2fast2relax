from __future__ import annotations

import contextlib
import io
import math
import os
import re
import time
from collections.abc import Sequence

import numpy as np
import openmm as mm
from openmm import app, unit
from scipy.spatial import cKDTree

from core.cli import format_elapsed, infer_output_ext, is_cif_path, windows_to_wsl_path
from core.console import (
    format_table,
    pluralize,
    print_kv_block,
    print_protocol_banner,
    print_section,
    print_warn,
)
from core.constants import (
    CHAIN_ID_POOL,
    COORDINATING_METAL_ELEMENTS,
    METAL_COORDINATION_CUTOFF,
    METAL_RESIDUES,
    NATIVE_PTM_RESIDUES,
    STRUCTURAL_METAL_ELEMENTS,
    WATER_HBOND_CUTOFF,
    WATER_METAL_CUTOFF,
    WATER_MIN_POLAR_RESIDUES,
    WATER_POLAR_ELEMENTS,
)
from setup.params import register_unknown_ligands
from setup.reformat import (
    BULK_ION_RESIDUES,
    NUCLEIC_RESIDUES,
    PROTEIN_RESIDUES,
    RESNAME_NORMALIZATION,
    STANDARD_RESIDUES,
    WATER_RESIDUES,
    consolidate_and_renumber_waters,
    prepare_cleaned_solute,
)


def _create_simulation_with_fallback(
    topology: app.Topology,
    system: mm.System,
    dt_ps: float,
    friction_per_ps: float,
    platform_name: str = "auto",
    seed: int | None = None,
    verbose: bool = True,
) -> tuple[app.Simulation, mm.Platform]:
    """Create OpenMM Simulation with automatic platform fallback when platform_name == 'auto'."""
    available = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if not available:
        raise RuntimeError("No OpenMM platforms are available in this installation.")
    if platform_name and platform_name.lower() != "auto":
        candidates = [platform_name]
    else:
        candidates = [c for c in ("CUDA", "OpenCL", "CPU", "Reference") if c in available]
        if not candidates:
            candidates = [available[0]]

    last_exc = None
    for cand in candidates:
        try:
            plat = mm.Platform.getPlatformByName(cand)
            integrator = mm.LangevinMiddleIntegrator(
                300.0 * unit.kelvin,
                friction_per_ps / unit.picosecond,
                dt_ps * unit.picoseconds,
            )
            if seed is not None:
                integrator.setRandomNumberSeed(int(seed))
            sim = app.Simulation(topology, system, integrator, plat)
            return sim, plat
        except Exception as exc:
            last_exc = exc
            if len(candidates) > 1 and verbose:
                print_warn(f"OpenMM platform '{cand}' failed ({exc}); trying fallback platform...")
    raise RuntimeError(f"Could not initialize any OpenMM platform: {last_exc}") from last_exc


def get_metal_aware_variants(
    topology: app.Topology,
    positions: unit.Quantity,
    cutoff_nm: float = METAL_COORDINATION_CUTOFF * 0.1,
    verbose: bool = True,
) -> list[str | None]:
    """
    Assign CYX (for CYM thiolate) / HID / HIE / ASP / GLU variants for
    residues coordinating metal ions.
    """
    pos_nm = np.array([[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometers)])
    metal_indices = [
        atom.index
        for atom in topology.atoms()
        if atom.residue.name.strip().upper() in METAL_RESIDUES
        or (atom.element is not None and atom.element.symbol.upper() in COORDINATING_METAL_ELEMENTS)
    ]
    if not metal_indices:
        return [None] * topology.getNumResidues()

    disulfide_sgs = set()
    for a1, a2 in topology.bonds():
        if a1.name == "SG" and a2.name == "SG" and a1.residue != a2.residue:
            disulfide_sgs.add(a1.index)
            disulfide_sgs.add(a2.index)

    terminal_res_indices: set[int] = set()
    for chain in topology.chains():
        chain_res = list(chain.residues())
        if chain_res:
            terminal_res_indices.add(chain_res[0].index)
            terminal_res_indices.add(chain_res[-1].index)

    metal_coords = pos_nm[metal_indices]
    variants: list[str | None] = []
    for res in topology.residues():
        rname = res.name.strip().upper()
        if rname in ("CYS", "CYM"):
            sg = [a.index for a in res.atoms() if a.name == "SG" and a.index not in disulfide_sgs]
            if sg and np.linalg.norm(metal_coords - pos_nm[sg[0]], axis=1).min() < cutoff_nm:
                if res.index in terminal_res_indices:
                    if verbose:
                        print_warn(
                            f"Terminal cysteine {res.chain.id}:{res.id} coordinates "
                            "a metal, but Amber14 lacks NCYM/CCYM templates; keeping default "
                            "protonation"
                        )
                    variants.append(None)
                else:
                    variants.append("CYX")
                continue
        elif rname in ("HIS", "HID", "HIE", "HIP"):
            nd1 = [a.index for a in res.atoms() if a.name == "ND1"]
            ne2 = [a.index for a in res.atoms() if a.name == "NE2"]
            d_nd1 = np.linalg.norm(metal_coords - pos_nm[nd1[0]], axis=1).min() if nd1 else 999.0
            d_ne2 = np.linalg.norm(metal_coords - pos_nm[ne2[0]], axis=1).min() if ne2 else 999.0
            if d_nd1 < cutoff_nm and d_ne2 < cutoff_nm:
                if verbose:
                    print_warn(
                        f"Bridging histidine {res.chain.id}:{res.id} coordinates metals "
                        "on both ND1 and NE2; leaving default protonation "
                        "(Amber14 lacks imidazolate)"
                    )
                variants.append(None)
                continue
            if min(d_nd1, d_ne2) < cutoff_nm:
                variants.append("HIE" if d_nd1 < d_ne2 else "HID")
                continue
        elif rname in ("ASP", "ASH"):
            ods = [a.index for a in res.atoms() if a.name in ("OD1", "OD2")]
            if (
                ods
                and min(np.linalg.norm(metal_coords - pos_nm[i], axis=1).min() for i in ods)
                < cutoff_nm
            ):
                variants.append("ASP")
                continue
        elif rname in ("GLU", "GLH"):
            oes = [a.index for a in res.atoms() if a.name in ("OE1", "OE2")]
            if (
                oes
                and min(np.linalg.norm(metal_coords - pos_nm[i], axis=1).min() for i in oes)
                < cutoff_nm
            ):
                variants.append("GLU")
                continue
        variants.append(None)
    return variants


def wrap_waters_minimum_image(
    topology: app.Topology,
    positions: unit.Quantity,
    box_vectors: unit.Quantity,
    num_fixed_atoms: int,
) -> unit.Quantity:
    """
    Rigidly shift each water molecule (O and its hydrogens together) to the periodic
    image closest to the nearest fixed solute atom.
    """
    pos_nm = np.array(
        [[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    box_mat = np.array(
        [[v.x, v.y, v.z] for v in box_vectors.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    box_diag = np.diag(box_mat)
    if np.any(box_diag <= 0.0) or num_fixed_atoms <= 0:
        return positions

    solute_indices = [
        a.index
        for a in topology.atoms()
        if a.index < num_fixed_atoms and a.residue.name.strip().upper() not in WATER_RESIDUES
    ]
    if not solute_indices:
        return positions
    solute_coords = pos_nm[solute_indices]
    solute_center = 0.5 * (solute_coords.min(axis=0) + solute_coords.max(axis=0))
    solute_tree = cKDTree(solute_coords)

    for res in topology.residues():
        if res.name.strip().upper() not in WATER_RESIDUES:
            continue
        res_atoms = list(res.atoms())
        if not res_atoms:
            continue

        o_atoms = [a.index for a in res_atoms if a.element == app.element.oxygen]
        ref_idx = o_atoms[0] if o_atoms else res_atoms[0].index
        o_pos = pos_nm[ref_idx]

        coarse_shift = -np.round((o_pos - solute_center) / box_diag) * box_diag
        o_wrapped = o_pos + coarse_shift

        _, nearest_sol_idx = solute_tree.query(o_wrapped, k=1)
        sol_pos = solute_coords[nearest_sol_idx]
        fine_shift = -np.round((o_wrapped - sol_pos) / box_diag) * box_diag
        total_shift = coarse_shift + fine_shift

        for a in res_atoms:
            pos_nm[a.index] += total_shift

    return [mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in pos_nm] * unit.nanometers


def _protonate_bare_waters(
    modeller: app.Modeller,
) -> tuple[app.Modeller, int]:
    """Add TIP3P hydrogens to any kept crystal water residue that lacks hydrogens."""
    bare_waters = {
        res.index
        for res in modeller.topology.residues()
        if res.name.strip().upper() in WATER_RESIDUES and len(list(res.atoms())) < 3
    }
    if not bare_waters:
        return modeller, 0

    old_top = modeller.topology
    old_pos_nm = [
        np.array([p.x, p.y, p.z], dtype=np.float64)
        for p in modeller.positions.value_in_unit(unit.nanometers)
    ]
    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(old_top.getPeriodicBoxVectors())
    new_pos_nm: list[np.ndarray] = []
    old_to_new: dict[app.Atom, app.Atom] = {}
    new_bonds: list[tuple[app.Atom, app.Atom]] = []

    oh_len = 0.09572
    half_ang = np.radians(104.52 * 0.5)
    h1_off = np.array([oh_len * np.sin(half_ang), oh_len * np.cos(half_ang), 0.0])
    h2_off = np.array([-oh_len * np.sin(half_ang), oh_len * np.cos(half_ang), 0.0])

    for chain in old_top.chains():
        nc = new_top.addChain(chain.id)
        for res in chain.residues():
            nr = new_top.addResidue(res.name, nc, res.id, res.insertionCode)
            if res.index not in bare_waters:
                for a in res.atoms():
                    na = new_top.addAtom(a.name, a.element, nr)
                    old_to_new[a] = na
                    new_pos_nm.append(old_pos_nm[a.index])
            else:
                o_atom = next(
                    (a for a in res.atoms() if a.element == app.element.oxygen),
                    next(iter(res.atoms())),
                )
                o_xyz = old_pos_nm[o_atom.index]
                no = new_top.addAtom("O", app.element.oxygen, nr)
                nh1 = new_top.addAtom("H1", app.element.hydrogen, nr)
                nh2 = new_top.addAtom("H2", app.element.hydrogen, nr)
                old_to_new[o_atom] = no
                new_pos_nm.extend([o_xyz, o_xyz + h1_off, o_xyz + h2_off])
                new_bonds.extend([(no, nh1), (no, nh2)])

    for a1, a2 in old_top.bonds():
        if a1 in old_to_new and a2 in old_to_new:
            new_top.addBond(old_to_new[a1], old_to_new[a2])
    for a1, a2 in new_bonds:
        new_top.addBond(a1, a2)

    quant_pos = [
        mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_pos_nm
    ] * unit.nanometers
    return app.Modeller(new_top, quant_pos), len(bare_waters)


def _is_zero_or_missing_occ(tok: str) -> bool:
    """Return True if an mmCIF occupancy token is missing ('?', '.') or numerically zero."""
    if tok in ("?", "."):
        return True
    try:
        return float(tok) == 0.0
    except ValueError:
        return False


def _parse_signed_int(tok: str) -> int | None:
    """Parse a signed integer token (supporting negative residue numbers under --renumber keep)."""
    try:
        return int(tok)
    except ValueError:
        return None


def _is_inline_peptide_atom_pair(a1: str, a2: str) -> bool:
    """Return True for canonical or non-canonical inline peptide C-N connector atom pairs."""
    u1, u2 = a1.strip().upper(), a2.strip().upper()
    if {u1, u2} <= {"C", "C3", "N", "N1"}:
        return True
    return (
        (u1 == "C" and u2.startswith("N"))
        or (u2 == "C" and u1.startswith("N"))
        or (u1 == "N" and u2.startswith("C"))
        or (u2 == "N" and u1.startswith("C"))
    )


def _sanitize_openmm_cif_lines(body_lines: list[str]) -> list[str]:
    """
    Fix OpenMM PDBxFile.writeFile quirks for PyRosetta / standard mmCIF readers:
      1. Set missing/zero _atom_site.occupancy ('0', '0.0', '0.000', '?', '.') to '1.00'.
      2. Drop intra-residue and adjacent inline-peptide _struct_conn rows (which OpenMM
         emits for non-standard polymer residues like CRO without auth_* columns).
    """
    out: list[str] = []
    i = 0
    n = len(body_lines)

    while i < n:
        ln = body_lines[i]
        if ln.strip() == "loop_" and i + 1 < n:
            if body_lines[i + 1].lstrip().startswith("_atom_site."):
                cols: list[str] = []
                out.append(ln)
                i += 1
                while i < n and body_lines[i].lstrip().startswith("_atom_site."):
                    cols.append(body_lines[i].strip())
                    out.append(body_lines[i])
                    i += 1
                occ_idx = next(
                    (idx for idx, c in enumerate(cols) if c == "_atom_site.occupancy"),
                    None,
                )
                while i < n:
                    row = body_lines[i]
                    s = row.lstrip()
                    if not s or s.startswith(("#", "_", "loop_", "data_")):
                        break
                    if occ_idx is not None and s.startswith(("ATOM", "HETATM")):
                        toks = row.split()
                        if len(toks) == len(cols) and _is_zero_or_missing_occ(toks[occ_idx]):
                            toks[occ_idx] = "1.00"
                            row = " ".join(toks) + "\n"
                    out.append(row)
                    i += 1
                continue

            if body_lines[i + 1].lstrip().startswith("_struct_conn."):
                header_block = [ln]
                cols = []
                i += 1
                while i < n and body_lines[i].lstrip().startswith("_struct_conn."):
                    cols.append(body_lines[i].strip())
                    header_block.append(body_lines[i])
                    i += 1
                col_idx = {c: idx for idx, c in enumerate(cols)}
                kept_rows: list[str] = []
                while i < n:
                    row = body_lines[i]
                    s = row.lstrip()
                    if not s or s.startswith(("#", "_", "loop_", "data_")):
                        break
                    toks = row.split()
                    drop_row = False
                    if len(toks) == len(cols) and {
                        "_struct_conn.ptnr1_label_asym_id",
                        "_struct_conn.ptnr1_label_seq_id",
                        "_struct_conn.ptnr1_label_atom_id",
                        "_struct_conn.ptnr2_label_asym_id",
                        "_struct_conn.ptnr2_label_seq_id",
                        "_struct_conn.ptnr2_label_atom_id",
                    }.issubset(col_idx):
                        c1 = toks[col_idx["_struct_conn.ptnr1_label_asym_id"]]
                        s1 = toks[col_idx["_struct_conn.ptnr1_label_seq_id"]]
                        a1 = toks[col_idx["_struct_conn.ptnr1_label_atom_id"]]
                        c2 = toks[col_idx["_struct_conn.ptnr2_label_asym_id"]]
                        s2 = toks[col_idx["_struct_conn.ptnr2_label_seq_id"]]
                        a2 = toks[col_idx["_struct_conn.ptnr2_label_atom_id"]]
                        i1 = _parse_signed_int(s1)
                        i2 = _parse_signed_int(s2)
                        if (c1, s1) == (c2, s2) or (
                            c1 == c2
                            and i1 is not None
                            and i2 is not None
                            and abs(i1 - i2) == 1
                            and _is_inline_peptide_atom_pair(a1, a2)
                        ):
                            drop_row = True
                    if not drop_row:
                        kept_rows.append(row)
                    i += 1
                if kept_rows:
                    out.extend(header_block)
                    out.extend(kept_rows)
                continue

        out.append(ln)
        i += 1

    return out


def _default_output_pdb_path(input_path: str, output_format: str = "auto") -> str:
    """Derive clean <stem>_processed.{pdb|cif} path from .pdb, .pdb.gz, .cif, .mmcif, or .cif.gz."""
    stem = input_path[:-3] if input_path.lower().endswith(".gz") else input_path
    base, _ = os.path.splitext(stem)
    return f"{base}_processed{infer_output_ext(input_path, output_format)}"


def _find_non_structural_waters(
    modeller: app.Modeller,
    num_fixed_atoms: int | None = None,
) -> list[app.Residue]:
    """
    Return water residues that neither coordinate a metal (<=2.8 Å) nor
    bridge >=2 polar residues (<=3.4 Å).
    """
    pos_nm = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometers)],
        dtype=np.float64,
    )
    polar_elems = {el.upper() for el in WATER_POLAR_ELEMENTS}
    structural_metal_res = METAL_RESIDUES | {"NA", "K"}

    metal_coords_nm = []
    polar_coords_nm = []
    polar_res_ids = []
    for a in modeller.topology.atoms():
        if num_fixed_atoms is not None and a.index >= num_fixed_atoms:
            break
        rname = a.residue.name.strip().upper()
        if rname in WATER_RESIDUES:
            continue
        elem_sym = a.element.symbol.upper() if a.element is not None else ""
        if rname in structural_metal_res or elem_sym in STRUCTURAL_METAL_ELEMENTS:
            metal_coords_nm.append(pos_nm[a.index])
        elif elem_sym in polar_elems:
            polar_coords_nm.append(pos_nm[a.index])
            polar_res_ids.append(a.residue.index)

    metal_tree = cKDTree(np.array(metal_coords_nm)) if metal_coords_nm else None
    polar_tree = cKDTree(np.array(polar_coords_nm)) if polar_coords_nm else None

    pruned: list[app.Residue] = []
    for res in modeller.topology.residues():
        if res.name.strip().upper() not in WATER_RESIDUES:
            continue
        o_atoms = [a.index for a in res.atoms() if a.element == app.element.oxygen]
        o_xyz = pos_nm[o_atoms[0] if o_atoms else next(iter(res.atoms())).index]

        keep_wat = False
        if metal_tree is not None and metal_tree.query(o_xyz, k=1)[0] <= WATER_METAL_CUTOFF * 0.1:
            keep_wat = True
        elif polar_tree is not None:
            hits = polar_tree.query_ball_point(o_xyz, r=WATER_HBOND_CUTOFF * 0.1)
            if len({polar_res_ids[h] for h in hits}) >= WATER_MIN_POLAR_RESIDUES:
                keep_wat = True
        if not keep_wat:
            pruned.append(res)
    return pruned


_MAPPING_LEFT_RE = re.compile(
    r"^Chain\s+(\S+)\s+\(\s*([^,]+?)\s*,\s*(\d+)\s+res\)(?:\s*\(([^)]+)\))?$"
)


def _mapping_entries_to_chain_rows(
    mapping_entries: list[tuple[str, str, str]],
) -> list[tuple[str, str, str, str, str]]:
    """Parse standardization mapping_entries into (Chain, Class, Res, Original, Standardized)."""
    rows: list[tuple[str, str, str, str, str]] = []
    for left, mid, right in mapping_entries:
        m = _MAPPING_LEFT_RE.match(left.strip())
        if m:
            cid, cls_raw, res_count, extra = m.groups()
            cls_label = f"{cls_raw.strip()} ({extra.strip()})" if extra else cls_raw.strip()
        else:
            cid, cls_label, res_count = left.strip(), "", ""
        orig = mid.strip()
        if orig.startswith("original "):
            orig = orig[len("original ") :]
        rows.append((cid, cls_label, res_count, orig, right.strip()))
    return rows


def _format_process_options(
    *,
    ph: float = 7.4,
    renumber_mode: str = "per-chain",
    solvate: bool = True,
    padding_nm: float = 1.0,
    shell_nm: float = 0.5,
    structural_waters: bool = False,
    target_model: int = 1,
    water_chain_override: str | None = None,
    strip_buffers: bool = True,
    strip_glycans: bool = False,
    strip_heterogens: bool = False,
    replace_nonstandard: bool = True,
    strip_waters: bool = True,
    add_h: bool = True,
    emit_params: bool = True,
    max_loop_length: int = 0,
    keep_het: set[str] | None = None,
    ionic_strength_molar: float = 0.15,
    seed: int | None = None,
) -> list[str]:
    """Build flush-aligned Options KV lines for `2fast2relax-process`, omitting default toggles."""
    opts: list[str] = [
        f"pH = {ph:g}",
        f"renumber = {renumber_mode}",
    ]
    if not solvate:
        opts.append("solvation = off")
        if structural_waters:
            opts.append("hydration = structural")
    else:
        opts.append(f"padding = {padding_nm:g} nm")
        if structural_waters:
            opts.append("hydration = structural")
        else:
            opts.append(f"shell = {shell_nm:g} nm")
        if not math.isclose(float(ionic_strength_molar), 0.15, rel_tol=0.0, abs_tol=1e-9):
            opts.append(f"ionic strength = {float(ionic_strength_molar):g} M")
    if int(target_model) != 1:
        opts.append(f"model = {int(target_model)}")
    if water_chain_override:
        opts.append(f"water chain = {water_chain_override}")
    if not strip_buffers:
        opts.append("buffers = keep")
    if strip_glycans:
        opts.append("glycans = exclude")
    if strip_heterogens:
        opts.append("heterogens = exclude")
    if not replace_nonstandard:
        opts.append("nonstandards = keep")
    if not strip_waters:
        opts.append("input waters = keep")
    if not add_h:
        opts.append("addh = off")
    if not emit_params:
        opts.append("params = off")
    if int(max_loop_length) > 0:
        opts.append(f"max loop = {int(max_loop_length)}")
    if keep_het:
        opts.append(f"whitelist = {', '.join(sorted(str(h) for h in keep_het))}")
    if seed is not None:
        opts.append(f"seed = {int(seed)}")
    return opts


def _format_quench_label(quench_iterations: int) -> str:
    """Format post-MD quench iterations for the Dynamics summary row."""
    q = int(quench_iterations)
    if q < 0:
        return "quench = off"
    if q == 0:
        return "quench = converged"
    return f"quench = {q}"


def _select_quench_mobile_solute_indices(
    topology: app.Topology,
    num_fixed_atoms: int,
    repaired_heavy_keys: set[tuple[str, str, str, str]],
) -> tuple[list[int], int, int]:
    """
    Return solute atom indices safe to relax during OpenMM minimization/quench:
      - Amber14 polymer hydrogens (PROTEIN_RESIDUES | NUCLEIC_RESIDUES)
      - PDBFixer-repaired polymer heavy/terminal atoms (e.g., OXT, rebuilt sidechains/loops)
    Strictly excludes Tier-3 frozen XML residues, ligands, PTMs, metals, and crystal heavy atoms.
    """
    polymer_res = PROTEIN_RESIDUES | NUCLEIC_RESIDUES
    mobile_indices: list[int] = []
    n_mobile_h = 0
    n_mobile_repaired = 0
    for atom in topology.atoms():
        if atom.index >= num_fixed_atoms:
            break
        res = atom.residue
        if res.name.strip().upper() not in polymer_res:
            continue
        if atom.element == app.element.hydrogen:
            mobile_indices.append(atom.index)
            n_mobile_h += 1
        elif (
            repaired_heavy_keys
            and (
                res.chain.id,
                str(res.id).strip(),
                res.insertionCode.strip(),
                atom.name.strip(),
            )
            in repaired_heavy_keys
        ):
            mobile_indices.append(atom.index)
            n_mobile_repaired += 1
    return mobile_indices, n_mobile_h, n_mobile_repaired


def _toggle_solute_masses(
    simulation: app.Simulation,
    system: mm.System,
    masses_by_index: dict[int, unit.Quantity],
    *,
    freeze: bool,
) -> None:
    """Toggle particle masses between 0 and physical mass, reinitializing Context safely."""
    if not masses_by_index:
        return
    state = simulation.context.getState(getPositions=True)
    positions = state.getPositions()
    box_vectors = state.getPeriodicBoxVectors()
    zero_mass = 0.0 * unit.dalton
    for idx, orig_mass in masses_by_index.items():
        system.setParticleMass(idx, zero_mass if freeze else orig_mass)
    simulation.context.reinitialize(preserveState=False)
    simulation.context.setPeriodicBoxVectors(*box_vectors)
    simulation.context.setPositions(positions)


def solvate_fixed_pose(
    input_pdb: str,
    output_pdb: str | None = None,
    padding_nm: float = 1.0,
    shell_nm: float = 0.5,
    ionic_strength_molar: float = 0.15,
    equilibration_steps: int = 15000,
    timestep_fs: float = 2.0,
    quench_iterations: int = 1000,
    platform_name: str = "auto",
    strip_waters: bool = True,
    add_h: bool = True,
    strip_heterogens: bool = False,
    strip_glycans: bool = False,
    replace_nonstandard: bool = True,
    ligand_smiles: dict[str, str] | None = None,
    ligand_params: dict[str, str] | None = None,
    emit_params: bool = True,
    target_model: int = 1,
    strip_buffers: bool = True,
    keep_het: set[str] | None = None,
    renumber_mode: str = "per-chain",
    water_chain_override: str | None = None,
    max_loop_length: int = 0,
    seed: int | None = None,
    structural_waters: bool = False,
    solvate: bool = True,
    ph: float = 7.4,
    output_format: str = "auto",
    verbose: bool = True,
    detailed: bool = False,
    _in_batch: bool = False,
) -> str:
    t_start = time.perf_counter()
    if not math.isfinite(float(ph)) or not (0.0 <= float(ph) <= 14.0):
        raise ValueError(f"--pH must be between 0 and 14 (got {ph}).")
    if int(target_model) < 1:
        raise ValueError(f"--model must be >= 1 (got {target_model}).")
    if int(max_loop_length) < 0:
        raise ValueError(f"--max-loop-length must be >= 0 (got {max_loop_length}).")
    if not math.isfinite(float(ionic_strength_molar)) or float(ionic_strength_molar) < 0.0:
        raise ValueError(
            f"--ionic-strength must be a finite number >= 0 (got {ionic_strength_molar})."
        )
    if int(equilibration_steps) < 0:
        raise ValueError(f"--steps must be >= 0 (got {equilibration_steps}).")
    if int(quench_iterations) < -1:
        raise ValueError(f"--quench-iter must be >= -1 (got {quench_iterations}).")
    if renumber_mode not in ("per-chain", "continuous", "keep"):
        raise ValueError(
            f"Invalid --renumber mode {renumber_mode!r}; expected 'per-chain', 'continuous', or 'keep'."
        )
    if water_chain_override is not None:
        w_cid = water_chain_override.strip()
        if len(w_cid) != 1 or w_cid not in CHAIN_ID_POOL:
            raise ValueError(
                "--water-chain must be a single character from [A-Za-z0-9] "
                f"(got {water_chain_override!r})."
            )

    input_pdb = windows_to_wsl_path(input_pdb)
    if output_pdb is not None:
        output_pdb = windows_to_wsl_path(output_pdb)
        if output_pdb.lower().endswith(".gz"):
            raise ValueError(
                f"Compressed .gz output paths are not supported (got {output_pdb!r}); "
                "use .pdb or .cif."
            )

    if not os.path.exists(input_pdb):
        raise FileNotFoundError(f"Input structure not found: {input_pdb}")
    if not solvate and structural_waters and strip_waters:
        raise ValueError(
            "--hydration structural with --solvation off requires --waters keep "
            "(otherwise all input waters are already stripped)."
        )
    if solvate:
        if not math.isfinite(float(padding_nm)) or float(padding_nm) <= 0.0:
            raise ValueError(f"--padding must be a finite number > 0 (got {padding_nm}).")
        if not math.isfinite(float(shell_nm)) or float(shell_nm) < 0.0:
            raise ValueError(f"--solvent-shell must be a finite number >= 0 (got {shell_nm}).")
        if not structural_waters and shell_nm >= padding_nm:
            raise ValueError(
                f"--solvent-shell ({shell_nm} nm) must be smaller than --padding ({padding_nm} nm) "
                "so the retained hydration shell does not cross periodic box images."
            )
        if not math.isfinite(float(timestep_fs)) or float(timestep_fs) <= 0.0:
            raise ValueError(f"--timestep-fs must be a finite number > 0 (got {timestep_fs}).")
    if output_pdb is None:
        output_pdb = _default_output_pdb_path(input_pdb, output_format=output_format)
    output_dir = os.path.dirname(os.path.abspath(output_pdb))

    if not solvate:
        platform_label = "none (--solvation off)"
    elif platform_name and platform_name.lower() != "auto":
        platform_label = platform_name
    else:
        available_plats = [
            mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())
        ]
        platform_label = next(
            (c for c in ("CUDA", "OpenCL", "CPU", "Reference") if c in available_plats),
            "auto",
        )

    if verbose:
        opts = _format_process_options(
            ph=ph,
            renumber_mode=renumber_mode,
            solvate=solvate,
            padding_nm=padding_nm,
            shell_nm=shell_nm,
            structural_waters=structural_waters,
            target_model=target_model,
            water_chain_override=water_chain_override,
            strip_buffers=strip_buffers,
            strip_glycans=strip_glycans,
            strip_heterogens=strip_heterogens,
            replace_nonstandard=replace_nonstandard,
            strip_waters=strip_waters,
            add_h=add_h,
            emit_params=emit_params,
            max_loop_length=max_loop_length,
            keep_het=keep_het,
            ionic_strength_molar=ionic_strength_molar,
            seed=seed,
        )
        if not _in_batch:
            print_protocol_banner("PROCESS")
        print_kv_block(
            [
                ("Input", os.path.basename(input_pdb)),
                ("Platform", platform_label),
                ("Options", opts),
            ]
        )

    # 1-4. Clean raw PDB/mmCIF, patch via PDBFixer, and standardize solute topology
    clean_log: dict = {}
    modeller, _, last_global_res, mapping_entries = prepare_cleaned_solute(
        input_pdb=input_pdb,
        target_model=target_model,
        strip_buffers=strip_buffers,
        strip_waters=strip_waters,
        strip_glycans=strip_glycans,
        strip_heterogens=strip_heterogens,
        replace_nonstandard=replace_nonstandard,
        keep_het=keep_het,
        max_loop_length=max_loop_length,
        add_h=add_h,
        renumber_mode=renumber_mode,
        verbose=verbose,
        log_out=clean_log,
    )

    # 5. Load Amber14 + TIP3P and parameterize non-standard ligands
    #    (GAFF2 + Tier-3 fallback + .params)
    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    params_prefix = os.path.splitext(os.path.basename(output_pdb))[0]
    user_source_params = {os.path.abspath(p) for p in (ligand_params or {}).values()}
    param_log: dict = {}
    modeller, emitted_params = register_unknown_ligands(
        modeller=modeller,
        forcefield=forcefield,
        strip_heterogens=strip_heterogens,
        ligand_smiles=ligand_smiles,
        ligand_params=ligand_params,
        emit_params_dir=output_dir,
        emit_params=emit_params,
        params_prefix=params_prefix,
        ph=ph,
        add_h=add_h,
        verbose=verbose,
        log_out=param_log,
        keep_het=keep_het,
    )
    created_params = [
        os.path.abspath(p) for p in emitted_params if os.path.abspath(p) not in user_source_params
    ]

    try:
        if verbose:
            ligands_parts: list[str] = []
            if param_log.get("gaff_registered"):
                ligands_parts.append(f"GAFF2 = {', '.join(param_log['gaff_registered'])}")
            if param_log.get("tier3_registered"):
                ligands_parts.append(f"Tier3 = {', '.join(param_log['tier3_registered'])}")
            if param_log.get("user_params"):
                ligands_parts.append(f"user = {', '.join(param_log['user_params'])}")
            if param_log.get("emitted_params"):
                ligands_parts.append(f"parameters = {', '.join(param_log['emitted_params'])}")
            if param_log.get("native_ptms"):
                ligands_parts.append(f"PTM = {', '.join(param_log['native_ptms'])}")
            if not detailed and param_log.get("added_atoms", 0) > 0:
                ligands_parts.append(f"+{pluralize(param_log['added_atoms'], 'atom')}")
            sanitize_rows: list[tuple[str, str | Sequence[str | None] | None]] = [
                ("Cleaned", clean_log.get("cleaned_parts") or "none"),
                ("Repaired", clean_log.get("repaired_parts") or "none"),
                ("Ligands", ligands_parts or None),
            ]
            if detailed:
                if clean_log.get("buffer_residues_stripped"):
                    sanitize_rows.append(
                        ("Buffers", ", ".join(clean_log["buffer_residues_stripped"]))
                    )
                if clean_log.get("glycans_stripped"):
                    sanitize_rows.append(("Glycans", ", ".join(clean_log["glycans_stripped"])))
                has_param_diag = bool(
                    param_log.get("gaff_registered")
                    or param_log.get("tier3_registered")
                    or param_log.get("added_atoms", 0) > 0
                    or param_log.get("added_bonds", 0) > 0
                )
                if has_param_diag:
                    diag_parts = [
                        f"GAFF2 = {len(param_log.get('gaff_registered', []))}",
                        f"Tier3 = {len(param_log.get('tier3_registered', []))}",
                        f"+{pluralize(param_log.get('added_atoms', 0), 'atom')}",
                        f"+{pluralize(param_log.get('added_bonds', 0), 'bond')}",
                    ]
                    sanitize_rows.append(("Details", ", ".join(diag_parts)))
            print_section("SANITIZE & PARAMETERIZE")
            print_kv_block(sanitize_rows)

        if keep_het and verbose:
            norm_keep = {
                RESNAME_NORMALIZATION.get(h.strip().upper(), h.strip().upper()) for h in keep_het
            }
            if "CL" in norm_keep:
                print_warn(
                    "Kept 'CL' ion uses Amber14 without a .params file; "
                    "verify your PyRosetta fa_standard build enables CL"
                )
            exotic_metals = norm_keep & {"CD", "HG", "PB", "SR", "BA", "RB", "CS", "LI"}
            if exotic_metals:
                print_warn(
                    f"Kept ion(s) {', '.join(sorted(exotic_metals))} are emitted "
                    "as TYPE LIGAND .params (not METAL) for PyRosetta"
                )

        # 6. Register disulfide bonds and add hydrogens at target pH with metal-aware variants
        modeller.topology.createDisulfideBonds(modeller.positions)
        bare_waters_protonated = 0
        if add_h:
            variants = get_metal_aware_variants(
                modeller.topology, modeller.positions, verbose=verbose
            )
            modeller.addHydrogens(forcefield, pH=float(ph), variants=variants)
        elif solvate and not strip_waters:
            modeller, bare_waters_protonated = _protonate_bare_waters(modeller)

        num_fixed_atoms = modeller.topology.getNumAtoms()
        if num_fixed_atoms == 0:
            raise ValueError("No solute atoms remain after cleanup/filtering; cannot solvate.")

        dynamics_summary: str | list[str | None]
        if solvate:
            nonbonded_cutoff_nm = 1.0
            pos_arr = np.array(
                [[p.x, p.y, p.z] for p in modeller.positions.value_in_unit(unit.nanometers)]
            )
            min_extent = (
                float((pos_arr.max(axis=0) - pos_arr.min(axis=0)).min()) if len(pos_arr) else 0.0
            )
            min_required_padding = max(padding_nm, 0.5 * (2.2 * nonbonded_cutoff_nm - min_extent))

            # 7. Add explicit water shell + neutralizing bulk counterions
            modeller.addSolvent(
                forcefield,
                model="tip3p",
                padding=min_required_padding * unit.nanometers,
                ionicStrength=ionic_strength_molar * unit.molar,
                neutralize=True,
            )

            # 8. Build PME system with rigid TIP3P waters (SETTLE) and harmonic solute X-H bonds
            #    so polymer hydrogens can relax against mass=0 crystal heavy atoms during
            #    minimization/quench without violating OpenMM's massless-particle constraint rule
            system = forcefield.createSystem(
                modeller.topology,
                nonbondedMethod=app.PME,
                nonbondedCutoff=nonbonded_cutoff_nm * unit.nanometers,
                constraints=None,
                rigidWater=True,
            )

            repaired_heavy_keys = clean_log.get("repaired_heavy_atoms", set())
            relaxable_indices, n_relax_h, n_relax_repaired = _select_quench_mobile_solute_indices(
                modeller.topology,
                num_fixed_atoms,
                repaired_heavy_keys,
            )
            relaxable_masses = {i: system.getParticleMass(i) for i in relaxable_indices}
            relaxable_set = set(relaxable_masses)

            # 9. Freeze non-water solute atoms (except polymer H and PDBFixer-repaired polymer
            #    heavy atoms during minimization/quench); tether kept crystal-water O so
            #    H1/H2 optimize under SETTLE
            kept_water_o_restraint = None
            for atom in modeller.topology.atoms():
                if atom.index >= num_fixed_atoms:
                    break
                if atom.residue.name.strip().upper() in WATER_RESIDUES:
                    if atom.element == app.element.oxygen:
                        if kept_water_o_restraint is None:
                            kept_water_o_restraint = mm.CustomExternalForce(
                                "0.5 * k_wat * periodicdistance(x, y, z, x0, y0, z0)^2"
                            )
                            kept_water_o_restraint.addGlobalParameter("k_wat", 25000.0)
                            kept_water_o_restraint.addPerParticleParameter("x0")
                            kept_water_o_restraint.addPerParticleParameter("y0")
                            kept_water_o_restraint.addPerParticleParameter("z0")
                            system.addForce(kept_water_o_restraint)
                        p = modeller.positions[atom.index].value_in_unit(unit.nanometers)
                        kept_water_o_restraint.addParticle(atom.index, [p.x, p.y, p.z])
                elif atom.index not in relaxable_set:
                    system.setParticleMass(atom.index, 0.0 * unit.dalton)

            dt_ps = timestep_fs * 0.001
            simulation, platform = _create_simulation_with_fallback(
                topology=modeller.topology,
                system=system,
                dt_ps=dt_ps,
                friction_per_ps=2.0,
                platform_name=platform_name,
                seed=seed,
                verbose=verbose,
            )
            simulation.context.setPositions(modeller.positions)

            # 10. Tight initial minimization -> 1 ps gentle 1 fs warmup ->
            #     NVT equilibration -> Post-MD quench
            simulation.minimizeEnergy(
                tolerance=1.0 * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations=2000,
            )
            min_state = simulation.context.getState(getPositions=True)
            min_positions = min_state.getPositions()
            min_box = min_state.getPeriodicBoxVectors()

            def _set_vels(temp_k: float, salt: int = 0) -> None:
                if seed is not None:
                    simulation.context.setVelocitiesToTemperature(
                        temp_k * unit.kelvin, int(seed) + salt
                    )
                else:
                    simulation.context.setVelocitiesToTemperature(temp_k * unit.kelvin)

            def _run_thermalize_and_equilibrate(
                prod_dt_ps: float, prod_steps: int, prod_friction: float, salt: int = 0
            ) -> None:
                simulation.integrator.setStepSize(0.001 * unit.picoseconds)
                simulation.integrator.setFriction(5.0 / unit.picosecond)
                simulation.integrator.setTemperature(50.0 * unit.kelvin)
                _set_vels(50.0, salt=salt)
                for temp_k, n_warm in ((50.0, 200), (150.0, 300), (300.0, 500)):
                    simulation.integrator.setTemperature(temp_k * unit.kelvin)
                    simulation.step(n_warm)

                simulation.integrator.setFriction(prod_friction / unit.picosecond)
                simulation.integrator.setStepSize(prod_dt_ps * unit.picoseconds)
                simulation.integrator.setTemperature(300.0 * unit.kelvin)
                simulation.step(prod_steps)

            if equilibration_steps > 0:
                _toggle_solute_masses(simulation, system, relaxable_masses, freeze=True)
                sim_ps = equilibration_steps * dt_ps
                retried_safe = False
                try:
                    _run_thermalize_and_equilibrate(
                        dt_ps, equilibration_steps, prod_friction=2.0, salt=0
                    )
                except mm.OpenMMException as exc:
                    if "nan" not in str(exc).lower():
                        raise
                    retried_safe = True
                    safe_dt_ps = min(dt_ps, 0.001)
                    safe_steps = max(equilibration_steps, round(sim_ps / safe_dt_ps))
                    if verbose:
                        print_warn(
                            f"OpenMM NaN at {timestep_fs:.1f} fs; resetting and retrying "
                            f"at {safe_dt_ps * 1000:.1f} fs with stronger damping..."
                        )
                    simulation.context.reinitialize(preserveState=False)
                    simulation.context.setPeriodicBoxVectors(*min_box)
                    simulation.context.setPositions(min_positions)
                    simulation.minimizeEnergy(
                        tolerance=0.5 * unit.kilojoule_per_mole / unit.nanometer,
                        maxIterations=1000,
                    )
                    _run_thermalize_and_equilibrate(
                        safe_dt_ps, safe_steps, prod_friction=5.0, salt=17
                    )

                for cool_temp in (200.0, 100.0):
                    simulation.integrator.setTemperature(cool_temp * unit.kelvin)
                    simulation.step(500)

                quench_part = _format_quench_label(quench_iterations)
                if quench_iterations >= 0:
                    _toggle_solute_masses(simulation, system, relaxable_masses, freeze=False)
                    simulation.minimizeEnergy(
                        tolerance=0.1 * unit.kilojoule_per_mole / unit.nanometer,
                        maxIterations=quench_iterations,
                    )
                    if n_relax_repaired > 0:
                        quench_part = f"{quench_part} ({n_relax_h} H + {n_relax_repaired} repaired)"
                    elif n_relax_h > 0:
                        quench_part = f"{quench_part} ({n_relax_h} H)"
                eff_dt_fs = min(timestep_fs, 1.0) if retried_safe else timestep_fs
                dynamics_summary = [
                    f"{platform.getName()}",
                    pluralize(num_fixed_atoms, "fixed atom"),
                    f"equilibration = {sim_ps:.1f} ps ({eff_dt_fs:g} fs)",
                    quench_part,
                ]
            else:
                if quench_iterations >= 0:
                    simulation.minimizeEnergy(
                        tolerance=0.1 * unit.kilojoule_per_mole / unit.nanometer,
                        maxIterations=quench_iterations,
                    )
                dynamics_summary = [
                    f"{platform.getName()}",
                    pluralize(num_fixed_atoms, "fixed atom"),
                    "minimization only",
                ]

            # 11. Wrap waters to nearest periodic solute image and strip added bulk counterions
            state = simulation.context.getState(getPositions=True, enforcePeriodicBox=False)
            del simulation
            wrapped_positions = wrap_waters_minimum_image(
                modeller.topology,
                state.getPositions(),
                state.getPeriodicBoxVectors(),
                num_fixed_atoms,
            )
            clean_modeller = app.Modeller(modeller.topology, wrapped_positions)

            bulk_ions = [
                res
                for res in clean_modeller.topology.residues()
                if res.name.strip().upper() in BULK_ION_RESIDUES
                and all(a.index >= num_fixed_atoms for a in res.atoms())
            ]

            # 12. Prune bulk waters beyond shell_nm (or keep only metal/bridging
            #     structural waters matching 2fast2relax)
            distant_waters = []

            if structural_waters:
                distant_waters = _find_non_structural_waters(clean_modeller, num_fixed_atoms)
            else:
                pos_nm = np.array(
                    [
                        [p.x, p.y, p.z]
                        for p in clean_modeller.positions.value_in_unit(unit.nanometers)
                    ]
                )
                fixed_nonwater_idx = [
                    a.index
                    for a in clean_modeller.topology.atoms()
                    if a.index < num_fixed_atoms
                    and a.residue.name.strip().upper() not in WATER_RESIDUES
                ]
                solute_tree = cKDTree(
                    pos_nm[
                        fixed_nonwater_idx if fixed_nonwater_idx else list(range(num_fixed_atoms))
                    ]
                )

                for res in clean_modeller.topology.residues():
                    if res.name.strip().upper() in WATER_RESIDUES:
                        if all(a.index < num_fixed_atoms for a in res.atoms()):
                            continue
                        res_indices = [atom.index for atom in res.atoms()]
                        min_dist = solute_tree.query(pos_nm[res_indices], k=1)[0].min()
                        if min_dist > shell_nm:
                            distant_waters.append(res)

            to_delete = bulk_ions + distant_waters
            if to_delete:
                clean_modeller.delete(to_delete)
        else:
            dynamics_summary = "skipped (--solvation off)"
            clean_modeller = modeller
            distant_waters = []
            if structural_waters:
                distant_waters = _find_non_structural_waters(clean_modeller)
                clean_modeller.delete(distant_waters)

        # 13. Consolidate all retained waters into clean sequential water chain(s)
        used_solute_cids = {
            c.id
            for c in clean_modeller.topology.chains()
            if any(r.name.strip().upper() not in WATER_RESIDUES for r in c.residues())
        }
        if water_chain_override is not None:
            water_cid = water_chain_override.strip()
            if water_cid in used_solute_cids and verbose:
                print_warn(
                    f"--water-chain '{water_cid}' collides with a solute chain; "
                    "selecting next free chain ID"
                )
        else:
            water_cid = next((c for c in CHAIN_ID_POOL if c not in used_solute_cids), "W")

        clean_modeller, kept_waters, water_chain_summaries = consolidate_and_renumber_waters(
            modeller=clean_modeller,
            water_chain_id=water_cid,
            renumber_mode=renumber_mode,
            start_global_res_num=last_global_res,
        )

        for actual_wat_cid, chunk_n, wat_span in water_chain_summaries:
            left_col = f"Chain {actual_wat_cid} (Water  , {chunk_n:4d} res) (HOH)"
            wat_label = "hydration shell" if solvate else "kept waters"
            mapping_entries.append((left_col, wat_label, wat_span))

        max_left = max((len(left) for left, _, _ in mapping_entries), default=0)
        max_mid = max((len(m) for _, m, _ in mapping_entries), default=0)
        mapping_lines = [
            f"{left:<{max_left}s} : {mid:<{max_mid}s} -> {right}"
            for left, mid, right in mapping_entries
        ]

        if not solvate:
            if structural_waters:
                waters_summary = (
                    f"kept {pluralize(kept_waters, 'water')} "
                    f"(structural, {len(distant_waters)} non-structural pruned)"
                )
            else:
                waters_summary = f"kept {pluralize(kept_waters, 'water')} (no solvation)"
        elif structural_waters:
            waters_summary = (
                f"kept {pluralize(kept_waters, 'water')} (structural, {len(distant_waters)} pruned)"
            )
        else:
            waters_summary = (
                f"kept {pluralize(kept_waters, 'water')} "
                f"(shell <= {shell_nm:g} nm, {len(distant_waters)} pruned)"
            )

        if verbose:
            solv_rows: list[tuple[str, str | Sequence[str | None] | None]] = [
                ("Dynamics", dynamics_summary),
                ("Waters", waters_summary),
            ]
            if detailed and bare_waters_protonated > 0:
                solv_rows.append(
                    ("Protonated", pluralize(bare_waters_protonated, "bare crystal water"))
                )
            print_section("SOLVATION & STANDARDIZATION")
            print_kv_block(solv_rows)
            chain_rows = _mapping_entries_to_chain_rows(mapping_entries)
            if chain_rows:
                print()
                print(
                    format_table(
                        ("Chain", "Class", "Residues", "Original", "Standardized"),
                        chain_rows,
                        sep="  ",
                        alignments=("<", "<", ">", "<", "<"),
                    )
                )

        for chain in clean_modeller.topology.chains():
            chain_res = list(chain.residues())
            if not chain_res:
                continue
            first_res = chain_res[0]
            if first_res.name.strip().upper() in PROTEIN_RESIDUES:
                atom_map = {a.name.strip().upper(): a for a in first_res.atoms()}
                if {"H", "H2", "H3"}.issubset(atom_map) and "H1" not in atom_map:
                    atom_map["H"].name = "H1"

        # 14. Write PDB or mmCIF with REMARK mapping & params header for PyRosetta
        want_cif = is_cif_path(output_pdb)
        pdb_buf = io.StringIO()
        if want_cif:
            app.PDBxFile.writeFile(
                clean_modeller.topology,
                clean_modeller.positions,
                pdb_buf,
                keepIds=True,
            )
        else:
            app.PDBFile.writeFile(
                clean_modeller.topology,
                clean_modeller.positions,
                pdb_buf,
                keepIds=True,
            )

        bonded_nonstd_indices = {
            a.residue.index
            for a1, a2 in clean_modeller.topology.bonds()
            if a1.residue.index != a2.residue.index
            for a in (a1, a2)
            if a.residue.name.strip().upper() not in STANDARD_RESIDUES
        }
        fixed_chromophores = [
            (res.chain.id, f"{res.id}{res.insertionCode.strip()}", res.name.strip().upper())
            for res in clean_modeller.topology.residues()
            if res.index in bonded_nonstd_indices
            and res.name.strip().upper() not in NATIVE_PTM_RESIDUES
        ]

        mode_tag = "STANDARDIZED & SOLVATED" if solvate else "STANDARDIZED"
        header_lines = [f"REMARK   1 {mode_tag} FOR PYROSETTA FROM {os.path.basename(input_pdb)}\n"]
        header_lines.extend(f"REMARK   2 {mline}\n" for mline in mapping_lines)
        for p_path in emitted_params:
            abs_p = os.path.abspath(p_path)
            remark_p = os.path.basename(abs_p) if os.path.dirname(abs_p) == output_dir else abs_p
            header_lines.append(f"REMARK   3 ROSETTA_PARAMS {remark_p}\n")
        for cid, rid, rname in fixed_chromophores:
            header_lines.append(f"REMARK   3 FIXED_CHROMOPHORE {cid}:{rid} {rname}\n")

        os.makedirs(output_dir, exist_ok=True)
        with open(output_pdb, "w", encoding="utf-8") as f:
            if want_cif:
                body_lines = _sanitize_openmm_cif_lines(
                    pdb_buf.getvalue().splitlines(keepends=True)
                )
                comment_lines = [f"# {h}" for h in header_lines]
                insert_at = next(
                    (i + 1 for i, ln in enumerate(body_lines) if ln.startswith("data_")), 0
                )
                f.writelines(body_lines[:insert_at] + comment_lines + body_lines[insert_at:])
            else:
                f.writelines(header_lines)
                f.write(pdb_buf.getvalue())
    except BaseException:
        for p_path in created_params:
            with contextlib.suppress(OSError):
                if os.path.isfile(p_path):
                    os.unlink(p_path)
        raise

    total_elapsed = format_elapsed(time.perf_counter() - t_start)
    if verbose:
        print_section("OUTPUT")
        print_kv_block(
            [
                ("Structure", output_pdb),
                ("Parameters", emitted_params or None),
                ("Elapsed", total_elapsed),
            ]
        )
    return output_pdb
