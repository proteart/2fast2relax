from __future__ import annotations

import math
import re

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
