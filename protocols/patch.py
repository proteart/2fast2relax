from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from core.console import print_kv_block, print_protocol_banner, print_warn

OLD_LINE = "ICOOR_INTERNAL    CB  -118.371758   77.240662    1.528861   CA    N     C"
NEW_LINE = "ICOOR_INTERNAL    CB  -119.999992   69.400002    1.528861   CA    N     C"
_CYZ_REL_PATH = Path("chemical/residue_type_sets/fa_standard/residue_types/l-caa/CYZ.params")


def get_cyz_params_path() -> Path:
    spec = importlib.util.find_spec("pyrosetta")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand = Path(loc) / "database" / _CYZ_REL_PATH
            if cand.is_file():
                return cand

    db_env = os.environ.get("PYROSETTA_DATABASE", "").strip()
    if db_env:
        cand = Path(db_env) / _CYZ_REL_PATH
        if cand.is_file():
            return cand

    try:
        import pyrosetta
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyRosetta is not installed; cannot locate CYZ.params.") from exc

    if not pyrosetta.rosetta.basic.was_init_called():
        pyrosetta.init("-mute all", silent=True)
    return Path(pyrosetta.rosetta.basic.database.full_name(str(_CYZ_REL_PATH)))


def apply_cyz_patch(revert: bool = False, check: bool = False) -> None:
    cyz_path = get_cyz_params_path()
    text = cyz_path.read_text(encoding="utf-8")

    if check and NEW_LINE not in text and OLD_LINE not in text:
        raise RuntimeError(
            f"Neither expected CB ICOOR line was found in {cyz_path}; "
            "this PyRosetta release may already use updated parameters."
        )
    if not check and not revert and NEW_LINE not in text and OLD_LINE not in text:
        raise RuntimeError(
            f"Expected upstream CB ICOOR line not found in {cyz_path}; "
            "this PyRosetta release may already use updated parameters."
        )

    print_protocol_banner("CYZ-CORRECTION")

    def _finish(rows: list[tuple[str, str]], *, exit_code: int | None = None) -> None:
        print_kv_block(rows)
        print(flush=True)
        if exit_code is not None:
            sys.exit(exit_code)

    if check:
        if NEW_LINE in text:
            _finish([("Status", "[OK] CYZ.params is patched"), ("Target", str(cyz_path))])
            return
        _finish(
            [
                (
                    "Status",
                    "[UNPATCHED] CYZ.params still has upstream N-CA-CB angle (102.76°)",
                ),
                ("Target", str(cyz_path)),
            ],
            exit_code=1,
        )

    if revert:
        bak_path = cyz_path.with_suffix(".params.bak")
        if bak_path.exists():
            shutil.copy2(bak_path, cyz_path)
            _finish(
                [
                    ("Status", f"[OK] Restored from {bak_path.name}"),
                    ("Target", str(cyz_path)),
                ]
            )
            return
        if NEW_LINE in text:
            cyz_path.write_text(text.replace(NEW_LINE, OLD_LINE, 1), encoding="utf-8")
            _finish(
                [
                    ("Status", "[OK] Reverted CYZ CB ICOOR"),
                    ("Target", str(cyz_path)),
                ]
            )
        else:
            _finish(
                [
                    ("Status", "[SKIP] Already at upstream defaults"),
                    ("Target", str(cyz_path)),
                ]
            )
        return

    if NEW_LINE in text:
        _finish(
            [
                ("Status", "[OK] CYZ.params is already patched"),
                ("Target", str(cyz_path)),
            ]
        )
        return

    bak_path = cyz_path.with_suffix(".params.bak")
    if not bak_path.exists():
        shutil.copy2(cyz_path, bak_path)

    cyz_path.write_text(text.replace(OLD_LINE, NEW_LINE, 1), encoding="utf-8")
    _finish(
        [
            ("Status", "[OK] Patched CYZ N-CA-CB angle (102.76° -> 110.60°)"),
            ("Target", str(cyz_path)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch PyRosetta CYZ.params ideal N-CA-CB geometry."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--check",
        action="store_true",
        help="Verify whether CYZ.params is patched (exits with status 1 if unpatched).",
    )
    group.add_argument(
        "--revert",
        action="store_true",
        help="Restore upstream CYZ.params.",
    )
    args = parser.parse_args()
    try:
        apply_cyz_patch(revert=args.revert, check=args.check)
    except (RuntimeError, OSError) as exc:
        print_warn(str(exc), stream=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
