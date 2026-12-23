from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from typing import Any

from core.cli import (
    extract_constraint_kwargs,
    extract_protocol_mode,
    validate_relax_scale,
)
from core.constants import (
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_MINIMIZER_TOLERANCE,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    DEFAULT_RELAX_SCALE,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    LIGAND_CONSTRAINT_SCALE,
    POCKET_CONSTRAINT_SCALE,
)


@dataclass(frozen=True)
class ConstraintConfig:
    """Immutable constraint settings shared across PyRosetta relaxation protocols."""

    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE
    add_coordinate: bool = True
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE
    coord_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE
    add_interface: bool = True
    interface_scale: float | None = INTERFACE_CONSTRAINT_SCALE
    interface_tolerance: float = INTERFACE_DISTANCE_TOLERANCE
    add_metal: bool = True
    add_basepair: bool = True

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> ConstraintConfig:
        kw = extract_constraint_kwargs(args)
        return cls(
            scale_pocket=kw["scale_pocket"],
            scale_ligand=kw["scale_ligand"],
            add_coordinate=kw["add_coordinate"],
            coordinate_scale=kw["coordinate_scale"],
            coord_tolerance=float(
                getattr(args, "coord_tolerance", COORDINATE_CONSTRAINT_TOLERANCE)
            ),
            add_interface=kw["add_interface"],
            interface_scale=kw["interface_scale"],
            interface_tolerance=float(
                getattr(args, "interface_tolerance", INTERFACE_DISTANCE_TOLERANCE)
            ),
            add_metal=kw["add_metal"],
            add_basepair=kw["add_basepair"],
        )

    def as_kwargs(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RelaxConfig:
    """Immutable relaxation schedule, minimizer, mode, and DOF settings."""

    relax_scale: int = DEFAULT_RELAX_SCALE
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE
    score_only: bool = False
    pack_only: bool = False
    min_only: bool = False
    torsion_only: bool = False
    cartesian_only: bool = False
    do_pack: bool = True
    do_torsion: bool = True
    do_cartesian: bool = True
    sidechain_only: bool = False
    backbone_only: bool = False
    reference: str | None = None

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> RelaxConfig:
        scale = validate_relax_scale(int(getattr(args, "relax_scale", DEFAULT_RELAX_SCALE)))
        mode_kw = extract_protocol_mode(args)
        return cls(
            relax_scale=scale,
            torsion_max_iter=int(
                getattr(args, "torsion_iterations", CONSTRAINED_TORSION_MINIMIZER_ITERATIONS)
            ),
            cartesian_max_iter=int(
                getattr(args, "cartesian_iterations", CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS)
            ),
            tolerance=float(getattr(args, "tolerance", CONSTRAINED_MINIMIZER_TOLERANCE)),
            score_only=mode_kw["score_only"],
            pack_only=mode_kw["pack_only"],
            min_only=mode_kw["min_only"],
            torsion_only=mode_kw["torsion_only"],
            cartesian_only=mode_kw["cartesian_only"],
            do_pack=mode_kw["do_pack"],
            do_torsion=mode_kw["do_torsion"],
            do_cartesian=mode_kw["do_cartesian"],
            sidechain_only=mode_kw["sidechain_only"],
            backbone_only=mode_kw["backbone_only"],
            reference=getattr(args, "reference", None),
        )

    def as_kwargs(
        self, *, include_score_only: bool = True, include_mode_flags: bool = True
    ) -> dict[str, Any]:
        kw = asdict(self)
        if not include_mode_flags:
            for key in (
                "score_only",
                "pack_only",
                "min_only",
                "torsion_only",
                "cartesian_only",
            ):
                kw.pop(key, None)
        elif not include_score_only:
            kw.pop("score_only", None)
        return kw
