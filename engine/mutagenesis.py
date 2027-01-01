from __future__ import annotations

from collections.abc import Callable, Iterable

from pyrosetta import rosetta
from pyrosetta.rosetta.core.chemical import ResidueTypeFinder, VariantType
from pyrosetta.rosetta.core.conformation import ResidueFactory
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import ScoreFunction
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from pyrosetta.rosetta.utility import vector1_core_chemical_VariantType

from core.constants import CANONICAL_AA_1TO3
from engine.operations import (
    _pose_solute_chains,
    extract_subpose_by_chains,
    get_residues_within_cutoff,
    is_ptm,
)
from engine.primitives import (
    _parse_site_fields,
    is_chromophore,
    is_ligand,
    is_metal,
    is_water,
)
from engine.primitives import (
    parse_aa_list as parse_aa_list,
)
from engine.primitives import (
    parse_mutate_variants as parse_mutate_variants,
)
from engine.primitives import (
    parse_saturate_groups as parse_saturate_groups,
)
from engine.relaxation import (
    build_packer_task,
    run_full_relax,
    run_local_relax,
    run_repacking,
)
from engine.scoring import compute_dock_metrics


def resolve_site_token(pose: Pose, token: str) -> tuple[int, str, str]:
    """
    Resolve a residue site token to (res_idx, chain, pdb_res_str).
    Single leading char is parsed as chain ID ('E166'); two leading chars as chain + WT ('EL166').
    Also accepts 'E:166', 'E:L166', 'E166A' (icode), or '42' on 1-chain poses.
    """
    pdb_info = pose.pdb_info()
    if pdb_info is None:
        raise ValueError("Pose has no PDBInfo; cannot resolve PDB residue site labels.")

    tok = token.strip()
    solute_chains = _pose_solute_chains(pose)
    chain: str | None = None
    wt_hint: str | None = None
    resnum: int | None = None
    icode = " "

    parsed = _parse_site_fields(tok)
    if parsed is None:
        raise ValueError(
            f"Invalid residue site specification '{token}'. Expected e.g. 'E166' or 'E:166'."
        )

    kind, groups = parsed
    if kind in ("colon", "two"):
        chain, wt_hint, resnum_s, ic = groups
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "
    elif kind == "num":
        if len(solute_chains) != 1:
            raise ValueError(
                f"Site '{token}' has no chain ID, but pose has multiple chains: {solute_chains}."
            )
        chain = solute_chains[0]
        resnum_s, ic = groups
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "
    else:
        first, resnum_s, ic = groups
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "
        if first in solute_chains:
            chain = first
        elif len(solute_chains) == 1:
            chain = solute_chains[0]
            wt_hint = first
        else:
            raise ValueError(
                f"Cannot resolve chain for site '{token}' "
                f"(available solute chains: {solute_chains})."
            )

    if chain is None or resnum is None:
        raise ValueError(
            f"Invalid residue site specification '{token}'. Expected e.g. 'E166' or 'E:166'."
        )

    idx = pdb_info.pdb2pose(chain, resnum, icode)
    if idx <= 0:
        raise ValueError(
            f"Residue site '{token}' ({chain}:{resnum}{icode.strip()}) not found in pose."
        )

    if wt_hint is not None:
        actual_wt = pose.residue(idx).name1().upper()
        if actual_wt != wt_hint.upper():
            raise ValueError(
                f"WT mismatch at '{token}': expected {wt_hint.upper()}, "
                f"found {actual_wt} ({pose.residue(idx).name3().strip()})."
            )

    return idx, chain, f"{resnum}{icode.strip()}"


def resolve_mutation_token(pose: Pose, token: str) -> tuple[int, str, str, str]:
    """
    Resolve a point mutation token to (res_idx, chain, pdb_res_str, target_aa1).
    Single leading letter is parsed as WT residue on 1-chain poses ('L42A', 'L42->A', '42A');
    multi-chain poses require an explicit chain prefix ('E:166A', 'E:L166A', 'EL166A', 'E:L166->A').
    """
    pdb_info = pose.pdb_info()
    if pdb_info is None:
        raise ValueError("Pose has no PDBInfo; cannot resolve PDB mutation labels.")

    tok = token.strip().replace("->", "")
    solute_chains = _pose_solute_chains(pose)
    chain: str | None = None
    wt_hint: str | None = None
    resnum: int | None = None
    icode = " "
    target_aa: str | None = None

    parsed = _parse_site_fields(tok, with_target=True)
    if parsed is None:
        raise ValueError(
            f"Invalid mutation specification '{token}'. "
            "Expected e.g. 'L42A' (1-chain) or 'E:166A' / 'E:L166A' (multi-chain)."
        )

    kind, groups = parsed
    if kind in ("colon", "two"):
        chain, wt_hint, resnum_s, ic, target_aa = groups
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "
    elif kind == "num":
        if len(solute_chains) != 1:
            raise ValueError(
                f"Mutation '{token}' has no chain ID, "
                f"but pose has multiple chains: {solute_chains}."
            )
        chain = solute_chains[0]
        resnum_s, ic, target_aa = groups
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "
    else:
        wt_hint, resnum_s, ic, target_aa = groups
        if len(solute_chains) != 1:
            raise ValueError(
                f"Mutation '{token}' has no chain ID "
                f"(single leading letter '{wt_hint}' is parsed as WT residue), "
                f"but pose has multiple chains: {solute_chains}. "
                f"Use e.g. '{solute_chains[0]}:{token}' or '{solute_chains[0]}{token}'."
            )
        chain = solute_chains[0]
        assert resnum_s is not None
        resnum = int(resnum_s)
        icode = ic if ic else " "

    if chain is None or resnum is None or target_aa is None:
        raise ValueError(
            f"Invalid mutation specification '{token}'. "
            "Expected e.g. 'L42A' (1-chain) or 'E:166A' / 'E:L166A' (multi-chain)."
        )

    target_aa = target_aa.upper()
    if target_aa not in CANONICAL_AA_1TO3:
        raise ValueError(f"Unsupported target amino acid '{target_aa}' in '{token}'.")

    idx = pdb_info.pdb2pose(chain, resnum, icode)
    if idx <= 0:
        raise ValueError(
            f"Mutation site '{token}' ({chain}:{resnum}{icode.strip()}) not found in pose."
        )

    if wt_hint is not None:
        actual_wt = pose.residue(idx).name1().upper()
        if actual_wt != wt_hint.upper():
            raise ValueError(
                f"WT mismatch at '{token}': expected {wt_hint.upper()}, "
                f"found {actual_wt} ({pose.residue(idx).name3().strip()})."
            )

    return idx, chain, f"{resnum}{icode.strip()}", target_aa


def apply_point_mutations(
    pose: Pose,
    mutations: list[tuple[int, str]],
    scorefxn_pack: ScoreFunction,
    *,
    pack_mutated: bool = True,
    fixed_packer_residues: Iterable[int] | None = None,
) -> list[dict]:
    """
    Apply canonical point mutations in place via MutateResidue, optionally packing strictly
    the mutated residue(s) (neighbors untouched), and return sidechain geometry summaries.
    """
    pdb_info = pose.pdb_info()
    wt_records: list[tuple[int, str, str, str, str]] = []
    mut_indices: list[int] = []

    for res_idx, target_aa1 in mutations:
        res = pose.residue(res_idx)
        chain = pdb_info.chain(res_idx) if pdb_info is not None else str(pose.chain(res_idx))
        pdb_num = (
            f"{pdb_info.number(res_idx)}{pdb_info.icode(res_idx).strip()}"
            if pdb_info is not None
            else str(res_idx)
        )
        wt_aa1 = res.name1().upper()
        wt_records.append((res_idx, chain, pdb_num, wt_aa1, target_aa1))
        target_name3 = CANONICAL_AA_1TO3[target_aa1]
        if res.name3().strip().upper() != target_name3 or is_ptm(res):
            if res.type().is_disulfide_bonded():
                partner_idx = int(
                    rosetta.core.conformation.get_disulf_partner(pose.conformation(), int(res_idx))
                )
                if partner_idx > 0:
                    rosetta.core.conformation.break_disulfide(
                        pose.conformation(), int(res_idx), partner_idx
                    )
                res = pose.residue(res_idx)

            preserved_variants = vector1_core_chemical_VariantType()
            for v_type in (
                VariantType.LOWER_TERMINUS_VARIANT,
                VariantType.UPPER_TERMINUS_VARIANT,
                VariantType.CUTPOINT_LOWER,
                VariantType.CUTPOINT_UPPER,
            ):
                if res.type().has_variant_type(v_type):
                    preserved_variants.append(v_type)

            target_type = None
            if len(preserved_variants) > 0:
                rts = pose.residue_type_set_for_pose()
                finder = ResidueTypeFinder(rts)
                finder.residue_base_name(target_name3)
                finder.variants(preserved_variants)
                target_type = finder.get_representative_type()

            if target_type is not None:
                new_res = ResidueFactory.create_residue(target_type, res, pose.conformation())
                pose.replace_residue(int(res_idx), new_res, True)
            else:
                mutater = MutateResidue()
                mutater.set_target(int(res_idx))
                mutater.set_res_name(target_name3)
                mutater.apply(pose)
            mut_indices.append(int(res_idx))

    pose.update_residue_neighbors()

    if pack_mutated and mut_indices:
        fixed_set = set(fixed_packer_residues or ()) - set(mut_indices)
        packer_task = build_packer_task(
            pose,
            repack_residues=mut_indices,
            fixed_residues=fixed_set,
        )
        run_repacking(pose, scorefxn_pack, packer_task)

    sidechain_info: list[dict] = [
        {
            "res_idx": res_idx,
            "chain": chain,
            "pdb_num": pdb_num,
            "wt_aa1": wt_aa1,
            "mut_aa1": target_aa1,
            "label": f"{chain}:{wt_aa1}{pdb_num}{target_aa1}",
        }
        for res_idx, chain, pdb_num, wt_aa1, target_aa1 in wt_records
    ]
    return refresh_sidechain_info(pose, sidechain_info)


def refresh_sidechain_info(pose: Pose, sidechains: list[dict]) -> list[dict]:
    """Refresh sidechain chi angles and 4 Å non-water contact counts in place."""
    for sc in sidechains:
        r_idx = int(sc["res_idx"])
        res = pose.residue(r_idx)
        sc["chis"] = [float(res.chi(c)) for c in range(1, res.nchi() + 1)]
        sc["contacts_4A"] = len(
            get_residues_within_cutoff(
                pose,
                [r_idx],
                4.0,
                include_targets=False,
                exclude_virtual=True,
                exclude_waters=True,
            )
        )
    return sidechains


def validate_mutation_target(
    pose: Pose,
    res_idx: int,
    token: str,
    *,
    chromophore_residues: set[int],
    coordinating_residues: set[int],
    force: bool,
) -> None:
    """
    Guard against mutating non-protein, chromophore, metal-coordinating,
    or disulfide residues.
    """
    res = pose.residue(res_idx)
    if (
        res.is_virtual_residue()
        or is_water(res)
        or is_metal(res)
        or is_ligand(res)
        or res.is_DNA()
        or res.is_RNA()
        or res_idx in chromophore_residues
        or is_chromophore(res)
        or not res.is_protein()
    ):
        raise ValueError(
            f"Cannot mutate non-protein / fixed chromophore residue '{token}' "
            f"(pose index {res_idx}, {res.name3().strip()})."
        )
    if res_idx in coordinating_residues and not force:
        raise ValueError(
            f"Residue '{token}' (index {res_idx}) coordinates a metal ion; "
            "pass --force to mutate it."
        )
    if res.type().is_disulfide_bonded() and not force:
        raise ValueError(
            f"Residue '{token}' (index {res_idx}) is disulfide-bonded; "
            "pass --force to break the disulfide and mutate it."
        )


def get_mutation_wt_baseline(
    prepared,
    wt_baseline_cache: dict[tuple, tuple],
    mut_indices: list[int],
    shell_residues: set[int] | None = None,
    *,
    local_relax: bool = False,
    full_relax: bool = False,
    fixed_packer_residues: set[int] | None = None,
    seed: int | None = None,
    do_iface: bool = False,
    resolved_a: list[str] | None = None,
    resolved_b: list[str] | None = None,
    scorefxn_clean: ScoreFunction | None = None,
    local_relax_kwargs: dict | None = None,
    full_relax_kwargs: dict | None = None,
    on_cache_lookup: Callable[[bool], None] | None = None,
) -> tuple:
    """
    Return cached (wt_pose, wt_subpose, wt_iface) matched to
    default / local_relax / full_relax.
    """
    fixed_pack = (
        fixed_packer_residues
        if fixed_packer_residues is not None
        else ((full_relax_kwargs or {}).get("fixed_packer_residues") or set())
    )
    unfixed_mut: frozenset[int] = frozenset()
    if full_relax:
        unfixed_mut = frozenset(set(mut_indices) & fixed_pack)
        key: tuple = ("full_relax", unfixed_mut)
    elif local_relax:
        key = (
            "local_relax",
            frozenset(mut_indices),
            frozenset(shell_residues) if shell_residues is not None else None,
        )
    else:
        key = ("default",)

    is_cached = key in wt_baseline_cache
    if on_cache_lookup is not None:
        on_cache_lookup(is_cached)

    if key not in wt_baseline_cache:
        wt_pose = prepared.pose.clone()
        if full_relax:
            if seed is not None:
                rosetta.numeric.random.rg().set_seed(int(seed))
            kw = dict(full_relax_kwargs or {})
            if fixed_packer_residues is not None:
                kw["fixed_packer_residues"] = fixed_packer_residues
            run_full_relax(
                prepared,
                wt_pose,
                mut_indices=list(unfixed_mut),
                **kw,
            )
        elif local_relax:
            if seed is not None:
                rosetta.numeric.random.rg().set_seed(int(seed))
            kw = dict(local_relax_kwargs or {})
            if fixed_packer_residues is not None:
                kw["fixed_packer_residues"] = fixed_packer_residues
            run_local_relax(
                prepared,
                wt_pose,
                mut_indices,
                shell_residues=shell_residues,
                **kw,
            )

        wt_iface = None
        wt_subpose = None
        if do_iface:
            if not resolved_a or not resolved_b or scorefxn_clean is None:
                raise ValueError(
                    "Interface baseline requires resolved_a, resolved_b, and scorefxn_clean."
                )
            combined = list(resolved_a) + list(resolved_b)
            wt_subpose = extract_subpose_by_chains(wt_pose, combined, exclude_waters=True)
            wt_iface = compute_dock_metrics(
                wt_pose,
                wt_subpose,
                list(resolved_a),
                list(resolved_b),
                scorefxn_clean,
                include_waters=prepared.score_waters,
            )
        wt_baseline_cache[key] = (wt_pose, wt_subpose, wt_iface)
    return wt_baseline_cache[key]
