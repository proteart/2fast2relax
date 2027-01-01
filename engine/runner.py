"""PyRosetta batch CLI runner orchestrating init, exporter lifecycle, and input loop."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from typing import Any

from core.cli import format_elapsed
from core.console import print_kv_block, print_protocol_banner, print_section


def run_batch_cli(
    input_files: list[str],
    prepare_kwargs: dict,
    args: argparse.Namespace,
    run_one_fn: Callable[[str, dict, Any], Any],
    *,
    protocol_name: str | None = None,
) -> None:
    """Shared PyRosetta batch initialization, exporter lifecycle, and input loop."""
    from engine.export import BatchExporter
    from engine.prepare import init_batch_pyrosetta

    verbose = not bool(getattr(args, "quiet", False))
    t_batch = time.perf_counter()
    prepare_kwargs = init_batch_pyrosetta(input_files, prepare_kwargs, verbose=verbose)
    is_batch = len(input_files) > 1
    exporter = BatchExporter(
        getattr(args, "output_csv", None),
        getattr(args, "output_json", None),
        is_batch=is_batch,
        verbose=verbose,
    )

    if is_batch and verbose:
        print_protocol_banner(protocol_name or "BATCH", batch_count=len(input_files))

    for idx, in_path in enumerate(input_files, start=1):
        if is_batch and verbose:
            print_section(
                f"[{idx}/{len(input_files)}] {os.path.basename(in_path)}",
                leading_blank=(idx > 1),
            )
        run_one_fn(in_path, prepare_kwargs, exporter)

    export_summary = exporter.finalize()
    if is_batch and verbose:
        print_section("BATCH SUMMARY")
        print_kv_block(
            [
                ("Completed", f"{len(input_files)}/{len(input_files)} structures"),
                ("Export", export_summary if isinstance(export_summary, str) else None),
                ("Elapsed", format_elapsed(time.perf_counter() - t_batch)),
            ]
        )
    if verbose and input_files:
        print(flush=True)
