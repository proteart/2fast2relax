from __future__ import annotations

import gzip
import math
import os
import time
from collections.abc import Iterable

from pyrosetta import rosetta
from pyrosetta.rosetta.core.pose import Pose

from core.cif import tokenize_cif_line
from core.cli import format_elapsed, is_cif_path, windows_to_wsl_path
from core.console import print_kv_block, print_warn


def strip_virtual_root(pose: Pose) -> Pose:
    """Remove trailing virtual root residue from pose in place if present."""
    if pose.total_residue() > 0 and pose.residue(pose.total_residue()).type().is_virtual_residue():
        pose.delete_residue_slow(pose.total_residue())
    return pose


def open_text_maybe_gz(path: str):
    """Open a plain-text or .gz-compressed file for UTF-8 reading."""
    if path.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def discover_rosetta_params(
    input_pdb_paths: str | Iterable[str],
    *,
    require_exists: bool = True,
    verbose: bool = False,
) -> list[str]:
    """Read REMARK   3 ROSETTA_PARAMS entries from PDB or mmCIF (# REMARK   3) inputs."""
    paths = [input_pdb_paths] if isinstance(input_pdb_paths, str) else list(input_pdb_paths)
    extra_params: list[str] = []

    for raw_path in paths:
        pdb_path = windows_to_wsl_path(raw_path)
        if not os.path.isfile(pdb_path):
            continue
        pdb_dir = os.path.dirname(os.path.abspath(pdb_path))
        with open_text_maybe_gz(pdb_path) as f:
            for raw_line in f:
                line = raw_line[1:].lstrip() if raw_line.startswith("#") else raw_line
                if line.startswith("REMARK   3 ROSETTA_PARAMS"):
                    pname = windows_to_wsl_path(line.split("ROSETTA_PARAMS", 1)[1].strip())
                    ppath = (
                        pname
                        if os.path.isabs(pname)
                        else os.path.abspath(os.path.join(pdb_dir, pname))
                    )
                    if require_exists and not os.path.exists(ppath):
                        if verbose:
                            print_warn(f"Skipping missing REMARK 3 ROSETTA_PARAMS file: {ppath}")
                        continue
                    if ppath not in extra_params:
                        extra_params.append(ppath)

    return extra_params


def discover_fixed_chromophore_remarks(input_pdb_path: str) -> set[tuple[str, str, str]]:
    """Read REMARK   3 FIXED_CHROMOPHORE <chain>:<resnum> <resname> entries from PDB or mmCIF."""
    tags: set[tuple[str, str, str]] = set()
    pdb_path = windows_to_wsl_path(input_pdb_path)
    if not os.path.isfile(pdb_path):
        return tags
    with open_text_maybe_gz(pdb_path) as f:
        for raw_line in f:
            line = raw_line[1:].lstrip() if raw_line.startswith("#") else raw_line
            if line.startswith("REMARK   3 FIXED_CHROMOPHORE"):
                parts = line.split("FIXED_CHROMOPHORE", 1)[1].strip().split()
                if len(parts) >= 2 and ":" in parts[0]:
                    cid, rid = parts[0].split(":", 1)
                    tags.add((cid.strip(), rid.strip(), parts[1].strip().upper()))
    return tags


def _build_remark3_lines(
    out_pose: Pose,
    out_dir: str,
    *,
    extra_params: Iterable[str] | None = None,
    chromophore_res_indices: Iterable[int] | None = None,
    source_pdb_path: str | None = None,
) -> list[str]:
    """Build REMARK 3 ROSETTA_PARAMS and FIXED_CHROMOPHORE headers for dumped PDBs/mmCIFs."""
    remark_lines: list[str] = []

    # 1. Resolve ROSETTA_PARAMS paths relative to out_dir (or absolute if elsewhere)
    resolved_params: list[str] = []
    if extra_params is not None:
        for p in extra_params:
            abs_p = os.path.abspath(windows_to_wsl_path(p))
            if abs_p not in resolved_params:
                resolved_params.append(abs_p)
    elif source_pdb_path:
        resolved_params = discover_rosetta_params(source_pdb_path, require_exists=False)

    for abs_p in resolved_params:
        remark_p = os.path.basename(abs_p) if os.path.dirname(abs_p) == out_dir else abs_p
        remark_lines.append(f"REMARK   3 ROSETTA_PARAMS {remark_p}\n")

    # 2. Emit FIXED_CHROMOPHORE tags from pose indices (or fallback to source PDB)
    if chromophore_res_indices is not None:
        pdb_info = out_pose.pdb_info()
        n_res = out_pose.total_residue()
        for idx in sorted(set(chromophore_res_indices)):
            if 1 <= idx <= n_res:
                cid = (
                    pdb_info.chain(idx).strip()
                    if pdb_info is not None
                    else str(out_pose.chain(idx))
                )
                rid = (
                    f"{pdb_info.number(idx)}{pdb_info.icode(idx).strip()}"
                    if pdb_info is not None
                    else str(idx)
                )
                rname = out_pose.residue(idx).name3().strip().upper()
                remark_lines.append(f"REMARK   3 FIXED_CHROMOPHORE {cid}:{rid} {rname}\n")
    elif source_pdb_path:
        for cid, rid, rname in sorted(discover_fixed_chromophore_remarks(source_pdb_path)):
            remark_lines.append(f"REMARK   3 FIXED_CHROMOPHORE {cid}:{rid} {rname}\n")

    return remark_lines


_REQUIRED_CELL_KEYS = (
    "_cell.length_a",
    "_cell.length_b",
    "_cell.length_c",
    "_cell.angle_alpha",
    "_cell.angle_beta",
    "_cell.angle_gamma",
)
_CELL_RELATED_PREFIXES = ("_cell.", "_symmetry.", "_space_group.")


def _is_cif_block_boundary(stripped_line: str) -> bool:
    """Return True if a stripped line ends an active mmCIF loop_ data block."""
    if not stripped_line:
        return True
    low = stripped_line.lower()
    if low.startswith(("_", "#")):
        return True
    first = low.split(None, 1)[0]
    return first == "loop_" or first.startswith(("data_", "save_", "stop_", "global_"))


def _is_positive_finite_cif_float(token: str) -> bool:
    """Return True iff `token` parses as a finite float strictly greater than 0."""
    if token in ("", "?", "."):
        return False
    try:
        val = float(token)
    except ValueError:
        return False
    return math.isfinite(val) and val > 0.0


def _skip_cif_loop_data(
    lines: list[str],
    start: int,
    *,
    collect_tokens: bool = True,
) -> tuple[int, list[str]]:
    """Advance past a `loop_` data block and return `(end_index, tokens)`."""
    tokens: list[str] = []
    i = start
    n = len(lines)
    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if raw.startswith(";"):
            if collect_tokens:
                val_lines = [raw[1:]]
                i += 1
                while i < n and not lines[i].startswith(";"):
                    val_lines.append(lines[i])
                    i += 1
                if i < n:
                    i += 1
                tokens.append("".join(val_lines).strip())
            else:
                i += 1
                while i < n and not lines[i].startswith(";"):
                    i += 1
                if i < n:
                    i += 1
            continue
        if _is_cif_block_boundary(stripped):
            break
        if collect_tokens:
            tokens.extend(tokenize_cif_line(stripped))
        i += 1
    return i, tokens


def _sanitize_rosetta_cif_lines(lines: list[str]) -> list[str]:
    """
    Strip invalid/zero `_cell.*` (and paired `_symmetry.*`/`_space_group.*`) records
    emitted by PyRosetta's `dump_cif()` when no crystal unit cell is present.

    If `_cell.*` records exist and all 6 required parameters (`length_{a,b,c}`,
    `angle_{alpha,beta,gamma}`) are finite and strictly positive, the input is
    returned unchanged.
    """
    has_cell = False
    cell_values: dict[str, list[str]] = {}
    n = len(lines)
    i = 0

    # Pass 1: inspect _cell.* parameters across key-value and loop_ blocks.
    while i < n:
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if stripped.lower() == "loop_":
            j = i + 1
            headers: list[str] = []
            while j < n and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip().split(None, 1)[0].lower())
                j += 1
            is_cell_loop = any(h.startswith("_cell.") for h in headers)
            end_idx, data_tokens = _skip_cif_loop_data(lines, j, collect_tokens=is_cell_loop)
            if is_cell_loop:
                has_cell = True
                ncols = len(headers)
                if ncols > 0:
                    for row_start in range(0, len(data_tokens), ncols):
                        row = data_tokens[row_start : row_start + ncols]
                        for col, val in zip(headers, row, strict=False):
                            if col in _REQUIRED_CELL_KEYS:
                                cell_values.setdefault(col, []).append(val)
            i = end_idx
            continue
        if stripped.startswith("_"):
            parts = tokenize_cif_line(stripped)
            tag = parts[0].lower() if parts else ""
            if tag.startswith("_cell."):
                has_cell = True
                val = ""
                if len(parts) >= 2:
                    val = parts[1]
                elif i + 1 < n and not _is_cif_block_boundary(lines[i + 1].strip()):
                    next_parts = tokenize_cif_line(lines[i + 1].strip())
                    val = next_parts[0] if next_parts else ""
                if tag in _REQUIRED_CELL_KEYS:
                    cell_values.setdefault(tag, []).append(val)
        i += 1

    if not has_cell:
        return list(lines)

    cell_valid = all(
        bool(cell_values.get(key))
        and all(_is_positive_finite_cif_float(v) for v in cell_values[key])
        for key in _REQUIRED_CELL_KEYS
    )
    if cell_valid:
        return list(lines)

    # Pass 2: strip all _cell.*, _symmetry.*, and _space_group.* records/loops.
    out: list[str] = []
    i = 0
    while i < n:
        stripped = lines[i].strip()
        if stripped.lower() == "loop_":
            j = i + 1
            headers = []
            while j < n and lines[j].strip().startswith("_"):
                headers.append(lines[j].strip().split(None, 1)[0].lower())
                j += 1
            end_idx, _ = _skip_cif_loop_data(lines, j, collect_tokens=False)
            if headers and all(h.startswith(_CELL_RELATED_PREFIXES) for h in headers):
                i = end_idx
                continue
            out.extend(lines[i:end_idx])
            i = end_idx
            continue
        if stripped.startswith("_"):
            parts = tokenize_cif_line(stripped)
            tag = parts[0].lower() if parts else ""
            if tag.startswith(_CELL_RELATED_PREFIXES):
                i += 1
                if len(parts) == 1 and i < n:
                    if lines[i].startswith(";"):
                        i += 1
                        while i < n and not lines[i].startswith(";"):
                            i += 1
                        if i < n:
                            i += 1
                    elif not _is_cif_block_boundary(lines[i].strip()):
                        i += 1
                continue
        out.append(lines[i])
        i += 1
    return out


def _dump_pose_to_string(out_pose: Pose, *, is_cif: bool) -> str | None:
    """Serialize a Rosetta Pose to an in-memory PDB/mmCIF string via std::ostringstream."""
    try:
        oss = rosetta.std.ostringstream()
        if is_cif:
            try:
                res = rosetta.core.io.mmcif.dump_cif(out_pose, oss)
                if isinstance(res, str) and res:
                    return res
            except (AttributeError, TypeError):
                try:
                    res = rosetta.core.io.mmcif.dump_cif(out_pose)
                    if isinstance(res, str) and res:
                        return res
                except (AttributeError, TypeError):
                    out_pose.dump_cif(oss)
        else:
            out_pose.dump_pdb(oss)
        text = oss.str()
        return text if isinstance(text, str) and text else None
    except (AttributeError, TypeError, RuntimeError):
        return None


def dump_final_pose(
    pose: Pose,
    output_pdb_path: str,
    verbose: bool = True,
    start_time: float | None = None,
    *,
    extra_params: Iterable[str] | None = None,
    chromophore_res_indices: Iterable[int] | None = None,
    source_pdb_path: str | None = None,
) -> str:
    """
    Strip virtual root, preserve REMARK 3 headers, write PDB/mmCIF to disk,
    and log elapsed time.
    """
    output_pdb_path = windows_to_wsl_path(output_pdb_path)
    if output_pdb_path.lower().endswith(".gz"):
        raise ValueError(
            f"Compressed .gz output paths are not supported (got {output_pdb_path!r}); "
            "use .pdb or .cif."
        )
    out_dir = os.path.dirname(os.path.abspath(output_pdb_path))
    os.makedirs(out_dir, exist_ok=True)

    out_pose = strip_virtual_root(pose.clone())
    remark_lines = _build_remark3_lines(
        out_pose,
        out_dir,
        extra_params=extra_params,
        chromophore_res_indices=chromophore_res_indices,
        source_pdb_path=source_pdb_path,
    )

    if is_cif_path(output_pdb_path):
        cif_body = _dump_pose_to_string(out_pose, is_cif=True)
        if cif_body is not None:
            lines = cif_body.splitlines(keepends=True)
            sanitized = _sanitize_rosetta_cif_lines(lines)
            if remark_lines:
                comment_lines = [f"# {r}" for r in remark_lines]
                insert_at = next(
                    (i + 1 for i, ln in enumerate(sanitized) if ln.startswith("data_")), 0
                )
                sanitized = sanitized[:insert_at] + comment_lines + sanitized[insert_at:]
            with open(output_pdb_path, "w", encoding="utf-8") as f:
                f.writelines(sanitized)
        else:
            out_pose.dump_cif(output_pdb_path)
            with open(output_pdb_path, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            sanitized = _sanitize_rosetta_cif_lines(lines)
            modified = sanitized != lines
            if remark_lines:
                comment_lines = [f"# {r}" for r in remark_lines]
                insert_at = next(
                    (i + 1 for i, ln in enumerate(sanitized) if ln.startswith("data_")), 0
                )
                sanitized = sanitized[:insert_at] + comment_lines + sanitized[insert_at:]
                modified = True
            if modified:
                with open(output_pdb_path, "w", encoding="utf-8") as f:
                    f.writelines(sanitized)
    else:
        pdb_body = _dump_pose_to_string(out_pose, is_cif=False)
        if pdb_body is not None:
            with open(output_pdb_path, "w", encoding="utf-8") as f:
                if remark_lines:
                    f.writelines(remark_lines)
                f.write(pdb_body)
        else:
            out_pose.dump_pdb(output_pdb_path)
            if remark_lines:
                with open(output_pdb_path, encoding="utf-8", errors="replace") as f:
                    pdb_body = f.read()
                with open(output_pdb_path, "w", encoding="utf-8") as f:
                    f.writelines(remark_lines)
                    f.write(pdb_body)

    if verbose:
        print_kv_block(
            [
                ("Output", output_pdb_path),
                (
                    "Elapsed",
                    format_elapsed(time.perf_counter() - start_time)
                    if start_time is not None
                    else None,
                ),
            ],
            leading_blank=True,
        )
    return output_pdb_path


def dump_prepared_pose(
    prepared,
    output_pdb_path: str,
    *,
    pose: Pose | None = None,
    verbose: bool = True,
    start_time: float | None = None,
) -> str:
    """Dump `pose` (or `prepared.pose`) preserving `prepared`'s REMARK 3 metadata."""
    return dump_final_pose(
        prepared.pose if pose is None else pose,
        output_pdb_path,
        verbose=verbose,
        start_time=start_time,
        extra_params=prepared.extra_params,
        chromophore_res_indices=prepared.chromophore_res_indices,
        source_pdb_path=prepared.input_pdb_path,
    )


def resolve_dump_all_dir(
    input_pdb_path: str,
    output_directory: str | None = None,
) -> str:
    """Resolve target directory for --dump-all poses (defaults to input PDB's directory)."""
    if output_directory is not None:
        target_dir = windows_to_wsl_path(output_directory)
    else:
        target_dir = os.path.dirname(os.path.abspath(windows_to_wsl_path(input_pdb_path)))
    os.makedirs(target_dir, exist_ok=True)
    return target_dir
