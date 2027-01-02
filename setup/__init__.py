"""OpenMM / PDBFixer / RDKit structure preparation and parameterization utilities."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from setup.params import (
        generate_rosetta_params as generate_rosetta_params,
    )
    from setup.params import (
        parse_rosetta_params as parse_rosetta_params,
    )
    from setup.params import (
        register_unknown_ligands as register_unknown_ligands,
    )
    from setup.reformat import sanitize_raw_pdb as sanitize_raw_pdb
    from setup.solvate import solvate_fixed_pose as solvate_fixed_pose

_SYMBOL_MAP: dict[str, str] = {
    "generate_rosetta_params": "setup.params",
    "parse_rosetta_params": "setup.params",
    "register_unknown_ligands": "setup.params",
    "sanitize_raw_pdb": "setup.reformat",
    "solvate_fixed_pose": "setup.solvate",
}

__all__ = sorted(_SYMBOL_MAP)


def __getattr__(name: str) -> Any:
    mod_name = _SYMBOL_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
