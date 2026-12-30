"""Pure-Python utilities shared across engine (no PyRosetta runtime imports)."""

from __future__ import annotations

import math
import re
import statistics
from typing import TYPE_CHECKING

from core.cli import validate_relax_scale
from core.constants import (
    CANONICAL_AA_1TO3,
    CANONICAL_AA_ORDER,
    CHROMOPHORE_RESIDUES,
    DEFAULT_RELAX_SCALE,
    DOCK_RANK_WEIGHT_DSASA,
    DOCK_RANK_WEIGHT_IE,
    DOCK_RANK_WEIGHT_SC,
    RELAX_BASE_PLATEAU_CYCLES,
    RELAX_BASE_RAMP_CYCLES,
    WATER_RESIDUES,
)

if TYPE_CHECKING:
    from pyrosetta.rosetta.core.conformation import Residue


def is_water(res: Residue) -> bool:
    """Return True if residue is a water molecule."""
    return res.is_water() or res.name3().strip().upper() in WATER_RESIDUES


def is_metal(res: Residue) -> bool:
    """Return True if residue is a non-virtual metal ion."""
    if res.is_virtual_residue() or is_water(res):
        return False
    return res.is_metal()


def is_ligand(res: Residue) -> bool:
    """Return True if residue is a non-virtual, non-water, non-metal ligand."""
    if res.is_virtual_residue() or is_water(res) or is_metal(res):
        return False
    return res.is_ligand()


def is_chromophore(res: Residue) -> bool:
    """Return True if residue is a covalently-embedded or known fluorescent protein chromophore."""
    if res.is_virtual_residue() or is_water(res) or is_metal(res):
        return False
    if res.name3().strip().upper() in CHROMOPHORE_RESIDUES:
        return True
    return (
        res.is_polymer()
        and not res.is_DNA()
        and not res.is_RNA()
        and not res.is_carbohydrate()
        and not res.has("CA")
        and res.nheavyatoms() >= 10
    )


def _parse_site_fields(
    tok: str, *, with_target: bool = False
) -> tuple[str, tuple[str | None, ...]] | None:
    """Parse a PDB site or mutation token into (kind, groups).

    Checks numeric-only tokens before single-prefix tokens so bare numbers like
    ``'123'`` are never misparsed as digit-chain ``'1'`` + residue ``23`` on
    37+-chain complexes.
    """
    t_pat = r"([A-Za-z])" if with_target else ""
    m_colon = re.fullmatch(rf"([A-Za-z0-9]):([A-Za-z])?(-?\d+)([A-Za-z])?{t_pat}", tok)
    if m_colon:
        return "colon", m_colon.groups()
    m_num = re.fullmatch(rf"(-?\d+)([A-Za-z])?{t_pat}", tok)
    if m_num:
        return "num", m_num.groups()
    m_two = re.fullmatch(rf"([A-Za-z0-9])([A-Za-z])(-?\d+)([A-Za-z])?{t_pat}", tok)
    if m_two:
        return "two", m_two.groups()
    lead = r"[A-Za-z]" if with_target else r"[A-Za-z0-9]"
    m_one = re.fullmatch(rf"({lead})(-?\d+)([A-Za-z])?{t_pat}", tok)
    if m_one:
        return "one", m_one.groups()
    return None


def _residue_display_label(res, resnum: int, icode: str) -> str:
    """Format residue label (e.g. 'L42', 'L42A', 'ATP301', 'DG12')."""
    if is_ligand(res) or is_metal(res) or is_chromophore(res) or res.is_DNA() or res.is_RNA():
        return f"{res.name3().strip()}{resnum}{icode}"
    return f"{res.name1()}{resnum}{icode}"


def sinusoidal_ramp(start: float, end: float, n_steps: int) -> list[float]:
    """Generate sinusoidal ramp values from start to end."""
    if n_steps < 2:
        return [float(end)] * max(n_steps, 0)
    return [
        float(start + (end - start) * 0.5 * (1.0 - math.cos(math.pi * i / (n_steps - 1))))
        for i in range(n_steps)
    ]


def resolve_smallshear_scale(
    base_scale: float,
    cycle_idx: int,
    *,
    ramp_cycles: int,
    total_cycles: int | None = None,
    constant: bool = False,
    fa_ramping: bool = True,
) -> float:
    """
    Compute per-cycle SmallShear amplitude multiplier (0-based `cycle_idx`):
      - constant=True: returns `base_scale` across cycles regardless of `fa_ramping`.
      - constant=False & fa_ramping=True: decays from `base_scale` across `ramp_cycles`
        and returns 0.0 on plateau cycles (`cycle_idx >= ramp_cycles`).
      - constant=False & fa_ramping=False: decays from `base_scale` across `total_cycles`
        (or `ramp_cycles` if `total_cycles` is None).
    """
    if float(base_scale) <= 0.0:
        return 0.0

    if constant:
        return float(base_scale)

    span = (
        ramp_cycles if fa_ramping else (total_cycles if total_cycles is not None else ramp_cycles)
    )
    if span <= 0 or cycle_idx >= span:
        return 0.0
    if span == 1:
        return float(base_scale)
    return float(base_scale) * max(0.0, 1.0 - (cycle_idx / float(span)))


def resolve_relax_schedule(
    relax_scale: int = DEFAULT_RELAX_SCALE,
) -> tuple[int, int, int]:
    """Return (total_cycles, ramp_cycles, plateau_cycles) for the centralized 4+1 schedule."""
    scale = validate_relax_scale(relax_scale)
    ramp_len = RELAX_BASE_RAMP_CYCLES * scale
    plateau_len = RELAX_BASE_PLATEAU_CYCLES * scale
    return ramp_len + plateau_len, ramp_len, plateau_len


def compute_dissociation_metrics(
    clone_curves: list[dict[float, float]],
    distances: list[float],
) -> tuple[list[dict], dict[str, float]]:
    """Aggregate per-distance ΔG replicates and compute pure-REU gradient affinity metrics."""
    if not clone_curves:
        raise ValueError("clone_curves must not be empty.")
    if not distances:
        raise ValueError("distances must not be empty.")

    sorted_dists = sorted(distances)
    per_distance: list[dict] = []
    for dist in sorted_dists:
        vals = [curve[dist] for curve in clone_curves]
        per_distance.append(
            {
                "distance": dist,
                "replicate_dgs": vals,
                "mean_dg": statistics.mean(vals),
                "sd_dg": statistics.stdev(vals) if len(vals) > 1 else 0.0,
            }
        )

    rep_bound_dg = [curve[sorted_dists[0]] for curve in clone_curves]
    rep_mean_dg = [statistics.mean(curve[d] for d in sorted_dists) for curve in clone_curves]
    rep_auc: list[float] = []
    for curve in clone_curves:
        auc = sum(
            0.5
            * (curve[sorted_dists[i]] + curve[sorted_dists[i + 1]])
            * (sorted_dists[i + 1] - sorted_dists[i])
            for i in range(len(sorted_dists) - 1)
        )
        rep_auc.append(auc)

    summary = {
        "mean_bound_dg_reu": statistics.mean(rep_bound_dg),
        "sd_bound_dg_reu": statistics.stdev(rep_bound_dg) if len(rep_bound_dg) > 1 else 0.0,
        "mean_gradient_dg_reu": statistics.mean(rep_mean_dg),
        "sd_gradient_dg_reu": statistics.stdev(rep_mean_dg) if len(rep_mean_dg) > 1 else 0.0,
        "mean_auc_reu_ang": statistics.mean(rep_auc),
        "sd_auc_reu_ang": statistics.stdev(rep_auc) if len(rep_auc) > 1 else 0.0,
    }
    return per_distance, summary


def rank_dock_poses(
    dock_entries: list[dict],
    *,
    weight_dsasa: float = DOCK_RANK_WEIGHT_DSASA,
    weight_ie: float = DOCK_RANK_WEIGHT_IE,
    weight_sc: float = DOCK_RANK_WEIGHT_SC,
) -> list[dict]:
    """
    Rank docked clones by min-max normalized weighted dSASA,
    interface_energy (lower=better), and sc.
    """
    if not dock_entries:
        return []

    def _finite_bounds(vals: list[float]) -> tuple[float, float] | None:
        finite = [v for v in vals if math.isfinite(v)]
        if not finite:
            return None
        return min(finite), max(finite)

    dsasa_bounds = _finite_bounds([e["dSASA"] for e in dock_entries])
    ie_bounds = _finite_bounds([e["interface_energy"] for e in dock_entries])
    sc_bounds = _finite_bounds([e["sc"] for e in dock_entries])

    def _norm(val: float, lo: float, hi: float) -> float:
        return (val - lo) / (hi - lo + 1e-8)

    ranked: list[dict] = []
    for entry in dock_entries:
        dsasa = entry["dSASA"]
        ie = entry["interface_energy"]
        sc = entry["sc"]
        dsasa_n = (
            _norm(dsasa, *dsasa_bounds)
            if (dsasa_bounds is not None and math.isfinite(dsasa))
            else 0.0
        )
        ie_n = (
            (1.0 - _norm(ie, *ie_bounds)) if (ie_bounds is not None and math.isfinite(ie)) else 0.0
        )
        sc_n = _norm(sc, *sc_bounds) if (sc_bounds is not None and math.isfinite(sc)) else 0.0
        composite = weight_dsasa * dsasa_n + weight_ie * ie_n + weight_sc * sc_n
        ranked.append({**entry, "rank_score": composite})

    def _sort_key(e: dict) -> tuple[bool, float, float]:
        has_nonfinite = not (
            math.isfinite(e["dSASA"])
            and math.isfinite(e["interface_energy"])
            and math.isfinite(e["sc"])
        )
        ie_val = e["interface_energy"]
        return (
            has_nonfinite,
            -e["rank_score"],
            ie_val if math.isfinite(ie_val) else float("inf"),
        )

    ranked.sort(key=_sort_key)
    return ranked


def parse_mutate_variants(entries: list[str] | str) -> list[list[str]]:
    """
    Parse --mutate tokens into independent variants:
      - Commas (',') separate independent variants (e.g. 'E166A, F85W' -> [['E166A'], ['F85W']]).
      - Whitespace or '+' groups co-mutations within one variant
        (e.g. 'E166A F85W, A:53A+B:53A' -> [['E166A', 'F85W'], ['A:53A', 'B:53A']]).
    """
    joined = entries if isinstance(entries, str) else " ".join(entries)
    variants: list[list[str]] = []
    for chunk in joined.split(","):
        tokens = [t for t in re.split(r"[\s+]+", chunk.strip()) if t]
        if tokens:
            variants.append(tokens)
    if not variants:
        raise ValueError("No valid mutations parsed from --mutate.")
    return variants


def parse_saturate_groups(entries: list[str] | str) -> list[list[str]]:
    """
    Parse --saturate tokens into site groups:
      - Commas (',') separate independent saturation runs (e.g. 'E166, F85' -> [['E166'], ['F85']]).
      - Whitespace or '+' couples symmetric sites into simultaneous saturation
        (e.g. 'A53 B53, A54+B54' -> [['A53', 'B53'], ['A54', 'B54']]).
    """
    joined = entries if isinstance(entries, str) else " ".join(entries)
    groups: list[list[str]] = []
    for chunk in joined.split(","):
        tokens = [t for t in re.split(r"[\s+]+", chunk.strip()) if t]
        if tokens:
            groups.append(tokens)
    if not groups:
        raise ValueError("No valid site labels parsed from --saturate.")
    return groups


def parse_aa_list(aa_str: str | None, exclude_str: str | None) -> list[str]:
    """Parse target 1-letter amino acid list and apply optional exclusions."""
    base = (
        list(CANONICAL_AA_ORDER)
        if not aa_str
        else [c for c in aa_str.upper().replace(",", "").replace(" ", "") if c]
    )
    bad = [c for c in base if c not in CANONICAL_AA_1TO3]
    if bad:
        raise ValueError(f"Invalid amino acid code(s) in --aa: {bad}")
    excl = set((exclude_str or "").upper().replace(",", "").replace(" ", ""))
    out: list[str] = []
    for c in base:
        if c not in excl and c not in out:
            out.append(c)
    if not out:
        raise ValueError("No target amino acids remaining after applying --aa / --exclude-aa.")
    return out
