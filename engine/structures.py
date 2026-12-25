from __future__ import annotations

import gzip
import os
import time
from collections.abc import Iterable

from pyrosetta.rosetta.core.pose import Pose

from core.cli import format_elapsed, is_cif_path, windows_to_wsl_path
from core.console import print_kv_block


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
                    if (not require_exists or os.path.exists(ppath)) and ppath not in extra_params:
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
        out_pose.dump_cif(output_pdb_path)
        if remark_lines:
            with open(output_pdb_path, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            comment_lines = [f"# {r}" for r in remark_lines]
            insert_at = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("data_")), 0)
            with open(output_pdb_path, "w", encoding="utf-8") as f:
                f.writelines(lines[:insert_at] + comment_lines + lines[insert_at:])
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
