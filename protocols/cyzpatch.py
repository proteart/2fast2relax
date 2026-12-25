from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pyrosetta

from core.console import print_kv_block, print_protocol_banner

OLD_LINE = "ICOOR_INTERNAL    CB  -118.371758   77.240662    1.528861   CA    N     C"
NEW_LINE = "ICOOR_INTERNAL    CB  -119.999992   69.400002    1.528861   CA    N     C"


def get_cyz_params_path() -> Path:
    if not pyrosetta.rosetta.basic.was_init_called():
        pyrosetta.init("-mute all")
    return Path(
        pyrosetta.rosetta.basic.database.full_name(
            "chemical/residue_type_sets/fa_standard/residue_types/l-caa/CYZ.params"
        )
    )


def apply_cyz_patch(revert: bool = False, check: bool = False) -> None:
    cyz_path = get_cyz_params_path()
    text = cyz_path.read_text(encoding="utf-8")

    print_protocol_banner("CYZ-CORRECTION")

    if check:
        if NEW_LINE in text:
            print_kv_block([("Status", "[OK] CYZ.params is patched"), ("Target", str(cyz_path))])
            return
        if OLD_LINE in text:
            print_kv_block(
                [
                    (
                        "Status",
                        "[UNPATCHED] CYZ.params still has upstream N-CA-CB angle (102.76°)",
                    ),
                    ("Target", str(cyz_path)),
                ]
            )
            sys.exit(1)
        raise RuntimeError(
            f"Neither expected CB ICOOR line was found in {cyz_path}; "
            "this PyRosetta release may already use updated parameters."
        )

    if revert:
        bak_path = cyz_path.with_suffix(".params.bak")
        if bak_path.exists():
            shutil.copy2(bak_path, cyz_path)
            print_kv_block(
                [
                    ("Status", f"[OK] Restored from {bak_path.name}"),
                    ("Target", str(cyz_path)),
                ]
            )
            return
        if NEW_LINE in text:
            cyz_path.write_text(text.replace(NEW_LINE, OLD_LINE, 1), encoding="utf-8")
            print_kv_block(
                [
                    ("Status", "[OK] Reverted CYZ CB ICOOR"),
                    ("Target", str(cyz_path)),
                ]
            )
        else:
            print_kv_block(
                [
                    ("Status", "[SKIP] Already at upstream defaults"),
                    ("Target", str(cyz_path)),
                ]
            )
        return

    if NEW_LINE in text:
        print_kv_block(
            [
                ("Status", "[OK] CYZ.params is already patched"),
                ("Target", str(cyz_path)),
            ]
        )
        return

    if OLD_LINE not in text:
        raise RuntimeError(
            f"Expected upstream CB ICOOR line not found in {cyz_path}; "
            "this PyRosetta release may already use updated parameters."
        )

    bak_path = cyz_path.with_suffix(".params.bak")
    if not bak_path.exists():
        shutil.copy2(cyz_path, bak_path)

    cyz_path.write_text(text.replace(OLD_LINE, NEW_LINE, 1), encoding="utf-8")
    print_kv_block(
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
    apply_cyz_patch(revert=args.revert, check=args.check)


if __name__ == "__main__":
    main()
