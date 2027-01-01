"""Repository text-snapshot utility for 2fast2relax."""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
from pathlib import Path
from typing import TypedDict

from core.cli import format_elapsed, windows_to_wsl_path
from core.console import (
    print_kv_block,
    print_protocol_banner,
    print_section,
    print_warn,
)

__all__ = [
    "MergeResult",
    "SKIP_DIRS",
    "SKIP_DIR_GLOBS",
    "SKIP_FILE_GLOBS",
    "resolve_repo_root",
    "merge_repository",
    "main",
]


class MergeResult(TypedDict):
    root: str
    output: str
    files_merged: int
    files_skipped: int
    bytes: int


SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "dist",
    "build",
}

SKIP_DIR_GLOBS = ("*.egg-info",)

SKIP_FILE_GLOBS = (
    "_merged.txt",
    "*_merged.txt",
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.so",
    "*.whl",
    "*.gz",
    "*.zip",
    "*.params",
    "*_processed.*",
    "*_relaxed.*",
    "*_docked.*",
    "*_sampled.*",
    "*_dissociated.*",
)


def _should_skip_dir(name: str) -> bool:
    return name in SKIP_DIRS or any(fnmatch.fnmatch(name, pat) for pat in SKIP_DIR_GLOBS)


def _should_skip_file(name: str) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in SKIP_FILE_GLOBS)


def resolve_repo_root(explicit_root: str | None = None) -> Path:
    """Resolve the repository root directory from an explicit path or auto-detection."""
    if explicit_root is not None:
        root = Path(windows_to_wsl_path(explicit_root)).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Repository root directory not found: {root}")
        return root

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
            return candidate

    pkg_root = Path(__file__).resolve().parent.parent
    if (pkg_root / "pyproject.toml").is_file():
        return pkg_root

    return cwd


def merge_repository(
    root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> MergeResult:
    """Walk the repository deterministically and overwrite a single UTF-8 snapshot file."""
    repo_root = resolve_repo_root(str(root) if root is not None else None)
    if output_path is not None:
        out_file = Path(windows_to_wsl_path(str(output_path))).expanduser().resolve()
    else:
        out_file = (repo_root / "2fast2relax_merged.txt").resolve()

    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if not _should_skip_dir(d))
        for fname in filenames:
            if _should_skip_file(fname):
                continue
            fpath = Path(dirpath) / fname
            if not fpath.is_file():
                continue
            if fpath.resolve() == out_file:
                continue
            collected.append(fpath)

    collected.sort(key=lambda p: p.relative_to(repo_root).as_posix())

    chunks: list[str] = []
    included = 0
    skipped_binary = 0
    for fpath in collected:
        raw = fpath.read_bytes()
        if b"\x00" in raw:
            skipped_binary += 1
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            skipped_binary += 1
            continue
        rel = fpath.relative_to(repo_root).as_posix()
        chunks.append(f"\n==================== {rel} ====================\n{text}")
        included += 1

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("".join(chunks), encoding="utf-8", newline="\n")

    return {
        "root": str(repo_root),
        "output": str(out_file),
        "files_merged": included,
        "files_skipped": skipped_binary,
        "bytes": out_file.stat().st_size,
    }


def main() -> None:
    """CLI entrypoint for 2fast2relax-merge."""
    parser = argparse.ArgumentParser(
        description="Merge repository text files into a single UTF-8 snapshot."
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Repository root directory (default: auto-detect from current directory).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output merged text file (default: <repo_root>/2fast2relax_merged.txt).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal output.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    try:
        result = merge_repository(root=args.root, output_path=args.output)
    except (FileNotFoundError, OSError) as exc:
        print_warn(str(exc), stream=sys.stderr)
        sys.exit(1)

    if not args.quiet:
        print_protocol_banner("MERGE")
        print_kv_block(
            [
                ("Root", result["root"]),
                (
                    "Files",
                    f"{result['files_merged']} merged ({result['files_skipped']} binary skipped)",
                ),
            ]
        )
        print_section("OUTPUT")
        print_kv_block(
            [
                ("Merged", f"{result['output']} ({result['bytes'] / 1024:.1f} KB)"),
                ("Elapsed", format_elapsed(time.perf_counter() - t_start)),
            ]
        )
        print(flush=True)


if __name__ == "__main__":
    main()
