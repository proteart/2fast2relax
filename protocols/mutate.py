from __future__ import annotations

import argparse
import math
import os
import time

from pyrosetta import rosetta
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

from core.cli import (
    add_constraint_control_flags,
    add_constraint_scale_flags,
    add_execution_mode_flags,
    add_export_flags,
    add_input_pdb_flag,
    add_interface_definition_flags,
    add_io_directory_flags,
    add_minimizer_flags,
    add_mobility_flags,
    add_output_flag,
    add_output_format_flag,
    add_pyrosetta_prep_flags,
    add_reference_flag,
    add_relax_scale_flag,
    add_relax_scope_flag,
    add_scorefunction_flag,
    add_verbosity_flags,
    check_unique_output_paths,
    extract_prepare_kwargs,
    infer_output_ext,
    input_stem,
    normalize_prepare_kwargs,
    parse_chain_group,
    parse_residue_labels,
    resolve_execution_flags,
    resolve_input_files,
    resolve_output_file,
    validate_relax_cli_args,
    validate_relax_scale,
    windows_to_wsl_path,
)
from core.console import (
    StreamTable,
    join_parts,
    pluralize,
    print_kv_block,
    print_protocol_banner,
    print_section,
)
from core.constants import (
    CANONICAL_AA_ORDER,
    CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    CONSTRAINED_MINIMIZER_TOLERANCE,
    CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    COORDINATE_CONSTRAINT_SCALE,
    COORDINATE_CONSTRAINT_TOLERANCE,
    DDG_MIN_ABS_THRESHOLD,
    DEFAULT_RELAX_SCALE,
    INTERFACE_CONSTRAINT_SCALE,
    INTERFACE_DISTANCE_TOLERANCE,
    LIGAND_CONSTRAINT_SCALE,
    LOCAL_SHELL_CUTOFF,
    POCKET_CONSTRAINT_SCALE,
    SCORE_DEFAULT_SCOREFXN,
)
from engine import (
    BatchExporter,
    ConstraintConfig,
    RelaxConfig,
    apply_point_mutations,
    build_mutate_export,
    compare_interface_metrics,
    compute_dock_metrics,
    compute_mutation_shell_residues,
    compute_pose_ddg,
    dump_prepared_pose,
    emit_export,
    format_elapsed,
    format_prep_summary_lines,
    get_mutation_wt_baseline,
    get_residue_sets,
    parse_aa_list,
    parse_mutate_variants,
    parse_saturate_groups,
    print_interface_comparison,
    print_mutation_ensemble_report,
    print_pose_ddg_report,
    refresh_sidechain_info,
    reset_score_weights,
    residue_pdb_key,
    resolve_base_scorefunctions,
    resolve_interface_chains,
    resolve_mobility_selection,
    resolve_mutation_token,
    resolve_relax_schedule,
    resolve_site_token,
    run_batch_cli,
    run_full_relax,
    run_local_relax,
    score_and_report_dry,
    validate_mutation_target,
)
from engine.prepare import (
    PreparedPose,
    prepare_pose,
)
from engine.reporting import (
    format_mobility_summary,
    format_relax_schedule_lines,
    format_restraint_overrides,
    format_scorefunction_label,
)

__all__ = [
    "define_protocol",
    "run_protocol",
]


def define_protocol(
    prepared: PreparedPose,
    *,
    mutate: list[str] | str | None = None,
    saturate: list[str] | None = None,
    aa_list: str | None = None,
    exclude_aa: str | None = None,
    include_wt: bool = True,
    local_relax: bool = False,
    full_relax: bool = False,
    relax_scale: int = DEFAULT_RELAX_SCALE,
    shell_cutoff: float = LOCAL_SHELL_CUTOFF,
    torsion_max_iter: int = CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
    cartesian_max_iter: int = CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
    tolerance: float = CONSTRAINED_MINIMIZER_TOLERANCE,
    scale_pocket: float | None = POCKET_CONSTRAINT_SCALE,
    scale_ligand: float | None = LIGAND_CONSTRAINT_SCALE,
    add_coordinate: bool = True,
    coordinate_scale: float | None = COORDINATE_CONSTRAINT_SCALE,
    coord_tolerance: float = COORDINATE_CONSTRAINT_TOLERANCE,
    add_interface: bool = True,
    interface_scale: float | None = INTERFACE_CONSTRAINT_SCALE,
    interface_tolerance: float = INTERFACE_DISTANCE_TOLERANCE,
    add_metal: bool = True,
    add_basepair: bool = True,
    mobile_residues: list[str] | None = None,
    fixed_residues: list[str] | None = None,
    sidechain_only: bool = False,
    backbone_only: bool = False,
    pack_only: bool = False,
    min_only: bool = False,
    torsion_only: bool = False,
    cartesian_only: bool = False,
    do_pack: bool | None = None,
    do_torsion: bool | None = None,
    do_cartesian: bool | None = None,
    reference: str | None = None,
    scorefxn_name: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    compute_interface: bool = False,
    show_per_residue: bool = False,
    top_n: int = 25,
    min_abs_ddg: float = DDG_MIN_ABS_THRESHOLD,
    force: bool = False,
    dump: bool = True,
    seed: int | None = None,
    detailed: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Generate single/multi-point mutants, comma-delimited mutant batches, or saturation
    mutagenesis ensembles. By default, places & packs only the mutated sidechain(s) with
    neighbors and backbone frozen; pass --relax local or --relax full for centralized 4+1
    relaxation (scaled by --relax-scale).
    """
    eff_do_pack, eff_do_torsion, eff_do_cartesian = resolve_execution_flags(
        pack_only=pack_only,
        min_only=min_only,
        torsion_only=torsion_only,
        cartesian_only=cartesian_only,
        sidechain_only=sidechain_only,
        backbone_only=backbone_only,
        do_pack=do_pack,
        do_torsion=do_torsion,
        do_cartesian=do_cartesian,
    )
    relax_scale = validate_relax_scale(relax_scale)
    if not (local_relax or full_relax) and (
        min_only or torsion_only or cartesian_only or backbone_only
    ):
        raise ValueError(
            "--mode minimize/torsion/cartesian and --dof backbone "
            "require --relax local or --relax full in mutate mode."
        )

    pose = prepared.pose
    if not (mutate or saturate):
        raise ValueError("Specify at least one of --mutate or --saturate.")

    eff_scorefxn_name, base_scorefxn_torsion, base_scorefxn_cartesian = resolve_base_scorefunctions(
        prepared, scorefxn_name
    )

    scorefxn_pack = reset_score_weights(
        base_scorefxn_torsion, is_cartesian=False, coordinate_scale=coordinate_scale
    )
    scorefxn_clean = ScoreFunctionFactory.create_score_function(eff_scorefxn_name)

    if not math.isfinite(float(shell_cutoff)) or float(shell_cutoff) <= 0.0:
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {shell_cutoff}).")
    if local_relax and full_relax:
        raise ValueError("Cannot specify both local_relax and full_relax.")

    use_relax = bool(local_relax or full_relax)
    if not use_relax and (mobile_residues or fixed_residues):
        raise ValueError(
            "--mobile-residues and --fixed-residues require --relax local or --relax full "
            "in mutate mode (without relaxation, all non-mutated residues are already frozen)."
        )
    if not use_relax and reference is not None:
        raise ValueError("--reference requires --relax local or --relax full in mutate mode.")

    resolved_mobile = resolve_mobility_selection(
        pose,
        mobile_labels=mobile_residues,
        fixed_labels=fixed_residues,
        verbose=verbose,
    )

    res_sets = get_residue_sets(pose)
    chromophore_residues = res_sets["chromophore"] | prepared.chromophore_res_indices

    fixed_all_residues = set(chromophore_residues)

    fixed_packer_residues = (
        res_sets["virtual"]
        | res_sets["water"]
        | res_sets["metal"]
        | res_sets["ligand"]
        | chromophore_residues
        | prepared.coordinating_res_indices
    )

    # Build normalized list of variants: list of (tag, [(res_idx, target_aa1), ...])
    variants: list[tuple[str, list[tuple[int, str]]]] = []

    if mutate:
        for token_list in parse_mutate_variants(mutate):
            mut_pairs: list[tuple[int, str]] = []
            tag_parts: list[str] = []
            seen_idx: set[int] = set()
            for tok in token_list:
                r_idx, chain, pdb_num, aa1 = resolve_mutation_token(pose, tok)
                if r_idx in seen_idx:
                    raise ValueError(
                        f"Duplicate mutation site '{tok}' in variant: {' '.join(token_list)}"
                    )
                seen_idx.add(r_idx)
                validate_mutation_target(
                    pose,
                    r_idx,
                    tok,
                    chromophore_residues=chromophore_residues,
                    coordinating_residues=prepared.coordinating_res_indices,
                    force=force,
                )
                wt1 = pose.residue(r_idx).name1().upper()
                mut_pairs.append((r_idx, aa1))
                tag_parts.append(f"{chain}_{wt1}{pdb_num}{aa1}")
            variants.append(("+".join(tag_parts), mut_pairs))

    if saturate:
        target_aas = parse_aa_list(aa_list, exclude_aa)
        for site_group in parse_saturate_groups(saturate):
            resolved_group: list[tuple[int, str, str, str]] = []
            seen_idx: set[int] = set()
            for site_tok in site_group:
                r_idx, chain, pdb_num = resolve_site_token(pose, site_tok)
                if r_idx in seen_idx:
                    raise ValueError(
                        f"Duplicate site '{site_tok}' in coupled --saturate group: "
                        f"{' '.join(site_group)}"
                    )
                seen_idx.add(r_idx)
                validate_mutation_target(
                    pose,
                    r_idx,
                    site_tok,
                    chromophore_residues=chromophore_residues,
                    coordinating_residues=prepared.coordinating_res_indices,
                    force=force,
                )
                wt1 = pose.residue(r_idx).name1().upper()
                resolved_group.append((r_idx, chain, pdb_num, wt1))

            for aa1 in target_aas:
                if not include_wt and all(aa1 == wt1 for _, _, _, wt1 in resolved_group):
                    continue
                mut_pairs = [(r_idx, aa1) for r_idx, _, _, _ in resolved_group]
                tag = "+".join(
                    f"{chain}_{wt1}{pdb_num}{aa1}" for _, chain, pdb_num, wt1 in resolved_group
                )
                variants.append((tag, mut_pairs))

    if not variants:
        raise ValueError("No variants generated (check --saturate / --aa / --exclude-aa).")

    seen_tags: set[str] = set()
    dup_tags: list[str] = []
    for tag, _ in variants:
        if tag in seen_tags and tag not in dup_tags:
            dup_tags.append(tag)
        seen_tags.add(tag)
    if dup_tags:
        raise ValueError(
            f"Duplicate variant(s) generated (would overwrite outputs): {', '.join(dup_tags)}."
        )

    if use_relax and resolved_mobile is not None:
        all_mut_sites = sorted({r_idx for _, pairs in variants for r_idx, _ in pairs})
        excluded_mut_sites = [r for r in all_mut_sites if r not in resolved_mobile]
        if excluded_mut_sites:
            labels = [
                f"{c}:{n}{ic}"
                for c, n, ic in (residue_pdb_key(pose, r) for r in excluded_mut_sites)
            ]
            raise ValueError(
                f"Mutated site(s) {', '.join(labels)} are excluded by "
                "--mobile-residues / --fixed-residues; "
                "mutated residues must remain mobile when using --relax local or --relax full."
            )

    do_iface = bool(compute_interface or group_a or group_b)
    resolved_a: list[str] = []
    resolved_b: list[str] = []
    if do_iface:
        resolved_a, resolved_b = resolve_interface_chains(
            pose, prepared.chain_ids, group_a, group_b
        )

    shared_relax_kwargs = {
        "relax_scale": relax_scale,
        "resolved_mobile": resolved_mobile,
        "res_sets": res_sets,
        "chromophore_res_indices": chromophore_residues,
        "fixed_packer_residues": fixed_packer_residues,
        "torsion_max_iter": torsion_max_iter,
        "cartesian_max_iter": cartesian_max_iter,
        "tolerance": tolerance,
        "scale_pocket": scale_pocket,
        "scale_ligand": scale_ligand,
        "add_coordinate": add_coordinate,
        "coordinate_scale": coordinate_scale,
        "coord_tolerance": coord_tolerance,
        "add_interface": add_interface,
        "interface_scale": interface_scale,
        "interface_tolerance": interface_tolerance,
        "add_metal": add_metal,
        "add_basepair": add_basepair,
        "sidechain_only": sidechain_only,
        "backbone_only": backbone_only,
        "do_pack": eff_do_pack,
        "do_torsion": eff_do_torsion,
        "do_cartesian": eff_do_cartesian,
        "reference": reference,
        "scorefxn_name": eff_scorefxn_name,
        "base_scorefxn_torsion": base_scorefxn_torsion,
        "base_scorefxn_cartesian": base_scorefxn_cartesian,
        "verbose_constraints_once": bool(verbose and detailed),
        "detailed": detailed,
        "verbose": False,
    }
    local_relax_kwargs = {
        **shared_relax_kwargs,
        "shell_cutoff": shell_cutoff,
        "fixed_all_residues": fixed_all_residues,
    }
    full_relax_kwargs = {
        **shared_relax_kwargs,
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
    }

    wt_shell_cache: dict[frozenset[int], set[int]] = {}
    wt_baseline_cache: dict[tuple, tuple] = {}
    baseline_kwargs = {
        "local_relax": local_relax,
        "full_relax": full_relax,
        "fixed_packer_residues": fixed_packer_residues,
        "seed": seed,
        "do_iface": do_iface,
        "resolved_a": resolved_a,
        "resolved_b": resolved_b,
        "scorefxn_clean": scorefxn_clean,
        "local_relax_kwargs": local_relax_kwargs,
        "full_relax_kwargs": full_relax_kwargs,
    }

    results: list[dict] = []
    n_var = len(variants)
    is_single = n_var == 1
    stream_mode = bool(verbose and not is_single and not detailed and not show_per_residue)

    if verbose:
        ps = prepared.prep_summary or {}
        eff_seed = seed if seed is not None else ps.get("seed")
        if full_relax:
            mode_label = "full relax"
        elif local_relax:
            mode_label = "local relax"
        else:
            mode_label = "fixed-neighbor"
        num_cycles = resolve_relax_schedule(relax_scale)[0] if use_relax else 0
        var_part = f"{pluralize(n_var, 'variant')}{', saturation' if saturate else ''}"
        extra_schedule: list[str] = []
        if saturate:
            if not include_wt:
                extra_schedule.append("wildtype = off")
            if aa_list:
                extra_schedule.append(f"aa = {aa_list}")
            if exclude_aa:
                extra_schedule.append(f"exclude aa = {exclude_aa}")
        if force:
            extra_schedule.append("force = on")
        if not dump:
            extra_schedule.append("dump = off")
        if show_per_residue:
            extra_schedule.append("per-residue = on")

        if use_relax:
            schedule_lines = format_relax_schedule_lines(
                leading_lines=(var_part, mode_label),
                num_cycles=num_cycles,
                relax_scale=relax_scale,
                pack_only=pack_only,
                min_only=min_only,
                torsion_only=torsion_only,
                cartesian_only=cartesian_only,
                sidechain_only=sidechain_only,
                backbone_only=backbone_only,
                reference=reference,
                torsion_max_iter=torsion_max_iter,
                cartesian_max_iter=cartesian_max_iter,
                tolerance=tolerance,
                seed=eff_seed,
                threads=ps.get("threads", 1),
                use_pymol=bool(ps.get("use_pymol", False)),
                extra_flags=ps.get("extra_flags", ""),
                trailing_lines=extra_schedule,
            )
            restraints_val = format_restraint_overrides(
                {
                    "scale_pocket": scale_pocket,
                    "scale_ligand": scale_ligand,
                    "add_coordinate": add_coordinate,
                    "coordinate_scale": coordinate_scale,
                    "coord_tolerance": coord_tolerance,
                    "add_interface": add_interface,
                    "interface_scale": interface_scale,
                    "interface_tolerance": interface_tolerance,
                    "add_metal": add_metal,
                    "add_basepair": add_basepair,
                }
            )
        else:
            schedule_lines = format_relax_schedule_lines(
                leading_lines=(var_part, "fixed-neighbor", "0 cycles"),
                seed=eff_seed,
                threads=ps.get("threads", 1),
                use_pymol=bool(ps.get("use_pymol", False)),
                extra_flags=ps.get("extra_flags", ""),
                trailing_lines=extra_schedule,
            )
            restraints_val = None

        mobility_val = format_mobility_summary(
            mobile_residues,
            fixed_residues,
            shell_cutoff if local_relax else None,
            default_scope=(
                "all residues" if full_relax else (None if local_relax else "mutated site only")
            ),
        )
        sfxn_label = format_scorefunction_label(
            eff_scorefxn_name, score_waters=bool(prepared.score_waters)
        )
        setup_rows: list[tuple[str, str | list[str] | None]] = [
            ("Input", os.path.basename(prepared.input_pdb_path)),
            *format_prep_summary_lines(ps),
        ]
        if do_iface:
            setup_rows.append(("Interface", f"{''.join(resolved_a)} vs {''.join(resolved_b)}"))
        setup_rows.extend(
            [
                ("Scorefunction", sfxn_label),
                ("Schedule", schedule_lines),
                ("Mobility", mobility_val),
                ("Restraints", restraints_val),
            ]
        )
        print_kv_block(setup_rows)

        if detailed:
            score_and_report_dry(
                pose,
                prepared.initial,
                terms=None,
                leading_blank=True,
                scorefxn_name=eff_scorefxn_name,
                include_waters=prepared.score_waters,
                verbose=True,
            )

    stream_table: StreamTable | None = None
    if stream_mode:
        print_section("POSE MUTAGENESIS")
        headers = ["Variant", "Score (REU)", "ΔΔG (REU)", "ΔShell", "Δfa_rep"]
        aligns = ["<", ">", ">", ">", ">"]
        if do_iface:
            headers.extend(["ΔEnergy", "ΔShape", "ΔSASA"])
            aligns.extend([">", ">", ">"])
        widths = [len(h) for h in headers]
        widths[0] = max(len("Variant"), max(len(t) for t, _ in variants))
        stream_table = StreamTable(headers, widths, aligns)
        stream_table.print_header(leading_blank=False)

    for idx_v, (tag, mut_pairs) in enumerate(variants, start=1):
        mut_indices = [r for r, _ in mut_pairs]

        if verbose and (detailed or show_per_residue):
            if full_relax:
                mode_tag = "FULL RELAXATION"
            elif local_relax:
                mode_tag = "LOCAL RELAXATION"
            else:
                mode_tag = "MUTATE"
            print_section(f"{mode_tag} : {tag} ({idx_v}/{n_var})")

        if seed is not None:
            rosetta.numeric.random.rg().set_seed(int(seed))

        mut_pose = pose.clone()
        mut_pose.remove_constraints()
        mut_pose.update_residue_neighbors()

        # Always place the mutated residue(s); pack only mutated site(s)
        # if no --relax local / --relax full
        sidechains = apply_point_mutations(
            mut_pose,
            mut_pairs,
            scorefxn_pack,
            pack_mutated=(not use_relax) and eff_do_pack,
            fixed_packer_residues=fixed_packer_residues,
        )

        def _log_wt_phase(is_cached: bool) -> None:
            if verbose and detailed:
                if is_cached:
                    print("Wildtype control: cached", flush=True)
                else:
                    print("Processing wildtype control...\n", flush=True)

        if full_relax:
            wt_ref_pose, wt_subpose, wt_iface = get_mutation_wt_baseline(
                prepared,
                wt_baseline_cache,
                mut_indices,
                None,
                on_cache_lookup=_log_wt_phase,
                **baseline_kwargs,
            )
            if verbose and detailed:
                print("\nProcessing mutant...\n", flush=True)
            if seed is not None:
                rosetta.numeric.random.rg().set_seed(int(seed))
            run_full_relax(prepared, mut_pose, mut_indices=mut_indices, **full_relax_kwargs)
        elif local_relax:
            site_key = frozenset(mut_indices)
            if site_key not in wt_shell_cache:
                wt_shell_cache[site_key] = compute_mutation_shell_residues(
                    pose, mut_indices, shell_cutoff, resolved_mobile=resolved_mobile
                )
            union_shell = wt_shell_cache[site_key] | compute_mutation_shell_residues(
                mut_pose, mut_indices, shell_cutoff, resolved_mobile=resolved_mobile
            )
            wt_ref_pose, wt_subpose, wt_iface = get_mutation_wt_baseline(
                prepared,
                wt_baseline_cache,
                mut_indices,
                union_shell,
                on_cache_lookup=_log_wt_phase,
                **baseline_kwargs,
            )
            if verbose and detailed:
                print("\nProcessing mutant...\n", flush=True)
            if seed is not None:
                rosetta.numeric.random.rg().set_seed(int(seed))
            run_local_relax(
                prepared, mut_pose, mut_indices, shell_residues=union_shell, **local_relax_kwargs
            )
        else:
            wt_ref_pose, wt_subpose, wt_iface = get_mutation_wt_baseline(
                prepared, wt_baseline_cache, mut_indices, None, **baseline_kwargs
            )

        if use_relax:
            refresh_sidechain_info(mut_pose, sidechains)

        if prepared.pmm is not None:
            prepared.pmm.apply(mut_pose)

        site_seed_keys = [residue_pdb_key(pose, r) for r in mut_indices]
        ddg_res = compute_pose_ddg(
            wt_ref_pose,
            mut_pose,
            scorefxn_name=eff_scorefxn_name,
            shell_cutoff=shell_cutoff,
            include_waters=prepared.score_waters,
            shell_seed_keys=site_seed_keys,
        )
        d_fa_rep = next(
            (t["ddg"] for t in ddg_res["term_breakdown"] if t["term"] == "fa_rep"),
            0.0,
        )

        iface_comp = None
        if do_iface and wt_iface is not None and wt_subpose is not None:
            mut_iface = compute_dock_metrics(
                mut_pose,
                wt_subpose,
                resolved_a,
                resolved_b,
                scorefxn_clean,
                include_waters=prepared.score_waters,
            )
            iface_comp = compare_interface_metrics(wt_iface, mut_iface)

        entry = {
            "tag": tag,
            "mutations": mut_pairs,
            "pose": mut_pose,
            "sidechains": sidechains,
            "wt_score": ddg_res["wt_score"],
            "mut_score": ddg_res["mut_score"],
            "ddg": ddg_res["total_ddg"],
            "shell_ddg": ddg_res["shell_ddg"],
            "mut_site_ddg": ddg_res["mut_site_ddg"],
            "d_ref": ddg_res["mut_site_d_ref"],
            "d_fa_rep": d_fa_rep,
            "ca_rmsd": ddg_res["ca_rmsd"],
            "ddg_detail": ddg_res,
            "interface_comparison": iface_comp,
        }
        results.append(entry)

        if stream_table is not None:
            row = [
                tag,
                f"{entry['mut_score']:.2f}",
                f"{entry['ddg']:+.2f}",
                f"{entry['shell_ddg']:+.2f}",
                f"{entry['d_fa_rep']:+.2f}",
            ]
            if do_iface:
                if iface_comp is not None:
                    row.extend(
                        [
                            f"{iface_comp['ddg_ie']:+.2f}",
                            f"{iface_comp['d_sc']:+.3f}",
                            f"{iface_comp['d_dsasa']:+.1f}",
                        ]
                    )
                else:
                    row.extend(["-", "-", "-"])
            stream_table.print_row(row)
        elif verbose:
            sc_rows = [
                (
                    sc["label"],
                    join_parts(
                        ", ".join(f"chi{i + 1} = {val:.1f}°" for i, val in enumerate(sc["chis"]))
                        if sc["chis"]
                        else "no sidechain chi",
                        f"contacts (<= 4 Å) = {sc['contacts_4A']}",
                    ),
                )
                for sc in sidechains
            ]
            if is_single and not detailed and not show_per_residue:
                print_section(f"SIDECHAIN : {tag}")
            print_kv_block(sc_rows, leading_blank=bool(detailed and use_relax))
            print_pose_ddg_report(
                ddg_res,
                show_per_residue=show_per_residue,
                top_n=top_n,
                min_abs_ddg=min_abs_ddg,
            )
            if iface_comp is not None:
                print_interface_comparison(
                    f"{''.join(resolved_a)}-{''.join(resolved_b)}",
                    iface_comp["wt"],
                    iface_comp["mut"],
                )

    if verbose and not is_single:
        print_mutation_ensemble_report(
            results, has_interface=do_iface, local_relax=local_relax, full_relax=full_relax
        )

    best = min(results, key=lambda e: e["ddg"])
    prepared.pose = best["pose"]

    return {
        "variants": results,
        "best_variant": best,
    }


def run_protocol(
    input_pdb: str,
    output_path: str | None = None,
    *,
    out_dir: str | None = None,
    output_format: str = "auto",
    dump: bool = True,
    output_csv: str | None = None,
    output_json: str | None = None,
    group_a: list[str] | str | None = None,
    group_b: list[str] | str | None = None,
    prepare_kwargs: dict | None = None,
    protocol_kwargs: dict | None = None,
    _exporter: BatchExporter | None = None,
) -> dict:
    """Execute mutagenesis protocol and dump single mutant PDB or mutant ensemble folder."""
    t_start = time.perf_counter()
    prep_kw = normalize_prepare_kwargs(prepare_kwargs)
    proto_kw = dict(protocol_kwargs or {})
    proto_kw.setdefault("seed", prep_kw.get("seed"))
    proto_kw.setdefault("verbose", prep_kw.get("verbose", True))
    proto_kw.setdefault("detailed", prep_kw.get("detailed", False))
    verbose = bool(proto_kw["verbose"])
    is_batch = _exporter is not None and _exporter.is_batch

    prepared = prepare_pose(input_pdb, **prep_kw)
    if verbose and not is_batch:
        print_protocol_banner("MUTATE", leading_blank=True)
    proto_group_a = proto_kw.pop("group_a", None)
    proto_group_b = proto_kw.pop("group_b", None)
    if group_a is None:
        group_a = proto_group_a
    if group_b is None:
        group_b = proto_group_b
    if "dump" in proto_kw:
        proto_kw.pop("dump")

    result = define_protocol(
        prepared,
        group_a=group_a,
        group_b=group_b,
        dump=dump,
        **proto_kw,
    )

    variants = result["variants"]
    raw_in = (
        prepared.input_pdb_path[:-3]
        if prepared.input_pdb_path.lower().endswith(".gz")
        else prepared.input_pdb_path
    )
    stem = os.path.splitext(raw_in)[0]
    base_stem = input_stem(prepared.input_pdb_path)
    out_ext = infer_output_ext(prepared.input_pdb_path, output_format)
    dumped_paths: list[str] = []
    output_label: str | None = None

    if dump:
        if len(variants) == 1:
            v = variants[0]
            out_pdb = resolve_output_file(
                prepared.input_pdb_path,
                output_path,
                out_dir,
                f"_{v['tag']}{out_ext}",
                output_format=output_format,
            )
            dump_prepared_pose(prepared, out_pdb, pose=v["pose"], verbose=False, start_time=None)
            dumped_paths.append(out_pdb)
            output_label = out_pdb
        else:
            if output_path is not None:
                out_p = windows_to_wsl_path(output_path)
                if out_dir is not None and not os.path.isabs(out_p):
                    target_dir = os.path.join(windows_to_wsl_path(out_dir), out_p)
                else:
                    target_dir = out_p
            elif out_dir is not None:
                target_dir = os.path.join(windows_to_wsl_path(out_dir), f"{base_stem}_mutants")
            else:
                target_dir = f"{stem}_mutants"
            os.makedirs(target_dir, exist_ok=True)
            for v in variants:
                out_pdb = os.path.join(target_dir, f"{base_stem}_{v['tag']}{out_ext}")
                dump_prepared_pose(
                    prepared, out_pdb, pose=v["pose"], verbose=False, start_time=None
                )
                dumped_paths.append(out_pdb)
            output_label = f"{pluralize(len(dumped_paths), 'mutant structure')} -> {target_dir}"

    result["dumped_paths"] = dumped_paths

    export_summary: str | None = None
    if (
        output_csv is not None
        or output_json is not None
        or (_exporter is not None and _exporter.enabled)
    ):
        csv_rows, json_obj = build_mutate_export(
            result,
            input_pdb=prepared.input_pdb_path,
            show_per_residue=bool(proto_kw.get("show_per_residue", False)),
            include_input=is_batch,
        )
        export_summary = emit_export(
            csv_rows,
            json_obj,
            output_csv=output_csv,
            output_json=output_json,
            exporter=_exporter,
            verbose=verbose,
        )

    if verbose:
        rows: list[tuple[str, str | None]] = [
            ("Output", output_label),
            ("Export", export_summary),
            ("Elapsed", format_elapsed(time.perf_counter() - t_start)),
        ]
        print_section("OUTPUT")
        print_kv_block(rows)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run 2Fast2Relax point mutagenesis, comma-delimited variant batches, or saturation "
            "mutagenesis with optional centralized 4+1 --relax local or --relax full."
        )
    )
    add_input_pdb_flag(parser)
    add_output_flag(
        parser,
        help_text=(
            "Output structure path (.pdb or .cif; single variant) or output directory "
            "(ensemble; default: <input>_<tag>.<ext> or <input>_mutants/)"
        ),
    )
    add_io_directory_flags(parser)

    prep = add_pyrosetta_prep_flags(parser)
    add_constraint_scale_flags(prep)
    add_constraint_control_flags(prep)
    add_verbosity_flags(prep, quiet_help="Suppress per-variant and summary logging")

    mut = parser.add_argument_group("Mutation specification")
    mut.add_argument(
        "--mutate",
        nargs="+",
        default=None,
        metavar="MUT",
        help=(
            "Single/multi-point mutation(s); space/'+' groups co-mutations into one variant, "
            "commas separate independent variants (e.g. --mutate E166A F85W, R42D)"
        ),
    )
    mut.add_argument(
        "--saturate",
        nargs="+",
        default=None,
        metavar="SITE",
        help=(
            "Site(s) for saturation mutagenesis; space/'+' couples symmetric sites into "
            "simultaneous mutants, commas separate independent site groups "
            "(e.g. --saturate E166, F85 or --saturate A53 B53, A54 B54)"
        ),
    )
    mut.add_argument(
        "--aa",
        default=None,
        metavar="AAS",
        help=f"Allowed target 1-letter amino acids for --saturate (default: {CANONICAL_AA_ORDER})",
    )
    mut.add_argument(
        "--exclude-aa",
        default=None,
        metavar="AAS",
        help="1-letter amino acids to exclude from --saturate (e.g. --exclude-aa CP)",
    )
    mut.add_argument(
        "--wildtype",
        choices=("on", "off"),
        default="on",
        help="Include WT identity in --saturate ensemble (default: on)",
    )
    mut.add_argument(
        "--force",
        action="store_true",
        help="Allow mutating metal-coordinating or disulfide-bonded residues",
    )

    relax = parser.add_argument_group("Local/full relaxation & scoring")
    add_relax_scope_flag(
        relax,
        choices=("none", "local", "full"),
        default="none",
        optional_const="local",
        help_text=(
            "Relaxation scope with matched WT control: 'none' (pack mutated sidechain only), "
            "'local' (4+1 local-shell relax scaled by --relax-scale; "
            "default if bare --relax is passed), "
            "or 'full' (4+1 full-pose relax scaled by --relax-scale) (default: none)"
        ),
    )
    add_relax_scale_flag(relax)
    relax.add_argument(
        "--shell-cutoff",
        type=float,
        default=LOCAL_SHELL_CUTOFF,
        help=(
            "Heavy-atom radius (Å) around mutated site(s) for --relax local and local-shell ΔΔG "
            f"(default: {LOCAL_SHELL_CUTOFF:g})"
        ),
    )
    add_minimizer_flags(
        relax,
        torsion_default=CONSTRAINED_TORSION_MINIMIZER_ITERATIONS,
        cart_default=CONSTRAINED_CARTESIAN_MINIMIZER_ITERATIONS,
        tolerance_default=CONSTRAINED_MINIMIZER_TOLERANCE,
    )
    add_reference_flag(relax)
    add_mobility_flags(relax, include_relax_shell=False)
    add_execution_mode_flags(relax)
    add_scorefunction_flag(
        relax,
        default_scorefxn=SCORE_DEFAULT_SCOREFXN,
        help_text=(
            "Scorefunction for local relaxation and ΔΔG evaluation "
            f"(default: {SCORE_DEFAULT_SCOREFXN})"
        ),
    )
    relax.add_argument(
        "--per-residue",
        action="store_true",
        help="Print per-residue ΔΔG breakdown table for each variant",
    )
    relax.add_argument(
        "--top",
        type=int,
        default=25,
        help="Max rows shown in --per-residue ΔΔG table; 0 = all (default: 25)",
    )
    relax.add_argument(
        "--min-ddg",
        type=float,
        default=DDG_MIN_ABS_THRESHOLD,
        help=(
            "Min |ΔΔG| (REU) for bystander residues in --per-residue table "
            f"(default: {DDG_MIN_ABS_THRESHOLD:g})"
        ),
    )

    out = parser.add_argument_group("Output options")
    add_output_format_flag(out)
    out.add_argument(
        "--dump",
        choices=("on", "off"),
        default="on",
        help="Write mutant structure file(s) to disk (default: on)",
    )
    add_export_flags(out)

    iface = parser.add_argument_group("Optional interface metrics")
    iface.add_argument(
        "--interface",
        action="store_true",
        help=(
            "Also compute InterfaceAnalyzerMover Δi_e / Δs_c / ΔdSASA "
            "(includes retained waters with --score-waters; "
            "auto-inferred for 2 solute chains or set --group-a/--group-b)"
        ),
    )
    add_interface_definition_flags(iface, include_cutoff=False)

    args = parser.parse_args()
    input_files = resolve_input_files(args.input_pdb, args.input_directory)
    if len(input_files) > 1 and args.output is not None:
        raise ValueError(
            "Cannot specify --output with multiple input files; use --output-directory instead."
        )
    validate_relax_cli_args(args)
    if not (args.mutate or args.saturate):
        raise ValueError("Specify at least one of --mutate or --saturate.")
    if not math.isfinite(float(args.shell_cutoff)) or float(args.shell_cutoff) <= 0.0:
        raise ValueError(f"--shell-cutoff must be > 0 and finite (got {args.shell_cutoff}).")
    is_multi_variant = bool(args.saturate) or (
        bool(args.mutate) and len(parse_mutate_variants(args.mutate)) > 1
    )
    if args.output is not None:
        out_low = windows_to_wsl_path(args.output).lower()
        if out_low.endswith(".gz"):
            raise ValueError(
                f"Compressed .gz output paths are not supported (got {args.output!r}); "
                "use .pdb or .cif."
            )
        if is_multi_variant and out_low.endswith((".pdb", ".cif", ".mmcif")):
            raise ValueError(
                f"--output must be a directory path (not a structure file like {args.output!r}) "
                "when generating multiple variants."
            )
    if len(input_files) > 1 and args.dump == "on":
        if is_multi_variant:
            out_targets = [
                os.path.join(
                    windows_to_wsl_path(args.output_directory)
                    if args.output_directory
                    else os.path.dirname(os.path.abspath(p)),
                    f"{input_stem(p)}_mutants",
                )
                for p in input_files
            ]
        else:
            out_targets = [
                resolve_output_file(
                    p, None, args.output_directory, "_mut", output_format=args.output_format
                )
                for p in input_files
            ]
        check_unique_output_paths(out_targets)

    prepare_kwargs = extract_prepare_kwargs(args)
    constraint_cfg = ConstraintConfig.from_args(args)
    relax_cfg = RelaxConfig.from_args(args)
    group_a = parse_chain_group(args.group_a)
    group_b = parse_chain_group(args.group_b)
    mobile_residues = parse_residue_labels(args.mobile_residues)
    fixed_residues = parse_residue_labels(args.fixed_residues)

    use_relax = args.relax in ("local", "full")
    if not use_relax and (
        relax_cfg.min_only
        or relax_cfg.torsion_only
        or relax_cfg.cartesian_only
        or relax_cfg.backbone_only
    ):
        raise ValueError(
            "--mode minimize/torsion/cartesian and --dof backbone "
            "require --relax local or --relax full in mutate mode."
        )
    if not use_relax and (mobile_residues or fixed_residues):
        raise ValueError(
            "--mobile-residues and --fixed-residues require --relax local or --relax full "
            "in mutate mode (without relaxation, all non-mutated residues are already frozen)."
        )
    if not use_relax and args.reference is not None:
        raise ValueError("--reference requires --relax local or --relax full in mutate mode.")

    protocol_kwargs = {
        **constraint_cfg.as_kwargs(),
        **relax_cfg.as_kwargs(),
        "mutate": args.mutate,
        "saturate": args.saturate,
        "aa_list": args.aa,
        "exclude_aa": args.exclude_aa,
        "include_wt": args.wildtype == "on",
        "local_relax": args.relax == "local",
        "full_relax": args.relax == "full",
        "shell_cutoff": args.shell_cutoff,
        "mobile_residues": mobile_residues,
        "fixed_residues": fixed_residues,
        "scorefxn_name": args.scorefunction,
        "compute_interface": args.interface,
        "show_per_residue": args.per_residue,
        "top_n": args.top,
        "min_abs_ddg": args.min_ddg,
        "force": args.force,
        "seed": args.seed,
        "detailed": bool(args.verbose),
        "verbose": not args.quiet,
    }

    run_batch_cli(
        input_files,
        prepare_kwargs,
        args,
        lambda in_path, prep_kw, exporter: run_protocol(
            input_pdb=in_path,
            output_path=args.output,
            out_dir=args.output_directory,
            output_format=args.output_format,
            dump=args.dump == "on",
            group_a=group_a,
            group_b=group_b,
            prepare_kwargs=prep_kw,
            protocol_kwargs=protocol_kwargs,
            _exporter=exporter,
        ),
        protocol_name="MUTATE",
    )


if __name__ == "__main__":
    main()
