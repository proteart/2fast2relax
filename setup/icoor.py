from __future__ import annotations

import math

import numpy as np

ROSETTA_TYPE_TO_ELEMENT = {
    "H": "H",
    "HPOL": "H",
    "HARO": "H",
    "HAPO": "H",
    "HNBB": "H",
    "HS": "H",
    "HXL": "H",
    "C": "C",
    "CH0": "C",
    "CH1": "C",
    "CH2": "C",
    "CH3": "C",
    "AROC": "C",
    "CNH2": "C",
    "COO": "C",
    "CABB": "C",
    "COBB": "C",
    "CARB": "C",
    "C_AR": "C",
    "CS": "C",
    "CA": "C",
    "N": "N",
    "NLYS": "N",
    "NTRP": "N",
    "NHIS": "N",
    "NH2O": "N",
    "NARG": "N",
    "NPRO": "N",
    "NBB": "N",
    "N_AR": "N",
    "NPYL": "N",
    "NIMA": "N",
    "NAM": "N",
    "N3": "N",
    "O": "O",
    "OH": "O",
    "OARO": "O",
    "ONH2": "O",
    "OOC": "O",
    "OCBB": "O",
    "OET2": "O",
    "OET3": "O",
    "OS": "O",
    "OH2": "O",
    "OP": "O",
    "S": "S",
    "SH1": "S",
    "S2": "S",
    "SO": "S",
    "P": "P",
    "PHOS": "P",
    "P5": "P",
    "F": "F",
    "CL": "Cl",
    "BR": "Br",
    "I": "I",
    "B": "B",
    "BSP2": "B",
    "SI": "Si",
    "SE": "Se",
    "NA1P": "Na",
    "K1P": "K",
    "MG2P": "Mg",
    "CA2P": "Ca",
    "ZN2P": "Zn",
    "FE2P": "Fe",
    "FE3P": "Fe",
    "MN2P": "Mn",
    "CU2P": "Cu",
    "CU1P": "Cu",
    "CO2P": "Co",
    "NI2P": "Ni",
    "LI1P": "Li",
    "BA2P": "Ba",
    "CD2P": "Cd",
}

ROSETTA_STD_CHARGES = {
    "CNH2": 0.550,
    "COO": 0.620,
    "CH1": -0.090,
    "CH2": -0.180,
    "CH3": -0.270,
    "aroC": -0.115,
    "Ntrp": -0.610,
    "Nhis": -0.530,
    "NH2O": -0.470,
    "Nlys": -0.620,
    "Narg": -0.750,
    "Npro": -0.370,
    "OH": -0.660,
    "Oaro": -0.660,
    "ONH2": -0.550,
    "OOC": -0.760,
    "S": -0.160,
    "Phos": 1.160,
    "F": -0.250,
    "Cl": -0.150,
    "Br": -0.120,
    "I": -0.100,
    "Hpol": 0.420,
    "Haro": 0.115,
    "Hapo": 0.090,
    "Bsp2": 0.300,
    "Zn2p": 2.000,
    "Fe3p": 3.000,
    "Fe2p": 2.000,
    "Mg2p": 2.000,
    "Ca2p": 2.000,
    "Mn2p": 2.000,
    "Cu2p": 2.000,
    "Co2p": 2.000,
    "Ni2p": 2.000,
    "Na1p": 1.000,
    "K1p": 1.000,
}

ELEMENT_LJ_PARAMS = {
    "H": (0.2471, 0.0657, 1.008),
    "B": (0.3638, 0.7531, 10.811),
    "C": (0.3400, 0.4577, 12.011),
    "N": (0.3250, 0.7113, 14.007),
    "O": (0.3000, 0.8786, 15.999),
    "F": (0.3118, 0.2552, 18.998),
    "Na": (0.2439, 0.3658, 22.990),
    "Mg": (0.2126, 0.4644, 24.305),
    "Si": (0.3826, 1.6820, 28.086),
    "P": (0.3742, 0.8368, 30.974),
    "S": (0.3564, 1.0460, 32.060),
    "Cl": (0.3471, 1.1088, 35.450),
    "K": (0.3038, 0.8104, 39.098),
    "Ca": (0.2850, 0.9960, 40.078),
    "Mn": (0.2638, 0.0544, 54.938),
    "Fe": (0.2594, 0.0544, 55.845),
    "Co": (0.2559, 0.0586, 58.933),
    "Ni": (0.2525, 0.0628, 58.693),
    "Cu": (0.3114, 0.0209, 63.546),
    "Zn": (0.2462, 0.5188, 65.380),
    "As": (0.3769, 1.2929, 74.922),
    "Se": (0.3746, 1.2175, 78.971),
    "Br": (0.3732, 1.0502, 79.904),
    "Mo": (0.2719, 0.2343, 95.950),
    "Ru": (0.2640, 0.2343, 101.07),
    "I": (0.4009, 1.4184, 126.90),
    "Pt": (0.2454, 0.3347, 195.08),
    "Au": (0.2934, 0.1632, 196.97),
    "Li": (0.2126, 0.0765, 6.941),
    "Rb": (0.3526, 0.1674, 85.468),
    "Sr": (0.3103, 0.4950, 87.620),
    "Cd": (0.2538, 0.5188, 112.41),
    "Cs": (0.3910, 0.3766, 132.91),
    "Ba": (0.3782, 0.1966, 137.33),
    "Hg": (0.2410, 0.3347, 200.59),
    "Pb": (0.3297, 0.7950, 207.20),
}


def _calc_dihedral_deg(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> float:
    """Compute signed IUPAC/Rosetta dihedral angle (p1-p2-p3-p4) in degrees (-180, 180]."""
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3
    b2_norm = float(np.linalg.norm(b2))
    if b2_norm < 1e-12:
        return 0.0
    b2_hat = b2 / b2_norm
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    if n1_norm < 1e-12 or n2_norm < 1e-12:
        return 0.0
    x = float(np.dot(n1, n2))
    y = float(np.dot(np.cross(n1, n2), b2_hat))
    return float(math.degrees(math.atan2(y, x)))


def _calc_icoor(
    child_xyz: np.ndarray,
    s1_xyz: np.ndarray,
    s2_xyz: np.ndarray,
    s3_xyz: np.ndarray,
    is_stub_def: bool = False,
) -> tuple[float, float, float]:
    """
    Compute Rosetta ICOOR_INTERNAL (phi_deg, theta_deg, d_ang) for child given
    (stub1, stub2, stub3): theta = 180 - angle(child, s1, s2), phi = dihedral(child, s1, s2, s3).
    """
    v_c = child_xyz - s1_xyz
    d = float(np.linalg.norm(v_c))
    if d < 1e-10:
        return 0.0, 0.0, 0.0

    v_12 = s2_xyz - s1_xyz
    n_12 = float(np.linalg.norm(v_12))
    if n_12 < 1e-10:
        return 0.0, 180.0, d

    cos_ang = float(np.clip(np.dot(v_c, v_12) / (d * n_12), -1.0, 1.0))
    bond_angle_deg = float(math.degrees(math.acos(cos_ang)))
    theta = 180.0 - bond_angle_deg

    if is_stub_def or theta < 1e-2 or theta > (180.0 - 1e-2):
        phi = 0.0
    else:
        phi = _calc_dihedral_deg(child_xyz, s1_xyz, s2_xyz, s3_xyz)
    return phi, theta, d


def _build_xyz_from_icoor(
    phi_deg: float,
    theta_deg: float,
    d_ang: float,
    s1_xyz: np.ndarray,
    s2_xyz: np.ndarray,
    s3_xyz: np.ndarray,
) -> np.ndarray:
    """Exact inverse of _calc_icoor (matches Rosetta core::kinematics::Stub::spherical)."""
    v1 = s1_xyz - s2_xyz
    n1 = float(np.linalg.norm(v1))
    if n1 < 1e-10:
        return s1_xyz + np.array([d_ang, 0.0, 0.0], dtype=np.float64)
    e1 = v1 / n1

    v3_raw = np.cross(e1, s3_xyz - s2_xyz)
    n3 = float(np.linalg.norm(v3_raw))
    if n3 < 1e-10:
        trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(e1, trial))) > 0.9:
            trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v3_raw = np.cross(e1, trial)
        n3 = float(np.linalg.norm(v3_raw))
    e3 = v3_raw / n3
    e2 = np.cross(e3, e1)

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    return s1_xyz + d_ang * (
        math.cos(th) * e1 + math.sin(th) * math.cos(ph) * e2 + math.sin(th) * math.sin(ph) * e3
    )


def _is_bond_in_ring(u: str, v: str, adj: dict[str, list[str]]) -> bool:
    """Return True if edge (u, v) belongs to any cycle in undirected graph adj."""
    visited = {u}
    stack = [nbr for nbr in adj.get(u, []) if nbr != v]
    while stack:
        cur = stack.pop()
        if cur == v:
            return True
        if cur in visited:
            continue
        visited.add(cur)
        for nbr in adj.get(cur, []):
            if nbr not in visited:
                stack.append(nbr)
    return False


def _kabsch_proper_max_error(p_ref: np.ndarray, q_test: np.ndarray) -> float:
    """Compute max atomic deviation (Å) after optimal proper (det=+1) Kabsch superposition."""
    if len(p_ref) <= 1:
        return 0.0
    p_c = p_ref - p_ref.mean(axis=0)
    q_c = q_test - q_test.mean(axis=0)
    H = q_c.T @ p_c
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if float(np.linalg.det(Vt.T @ U.T)) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    q_aligned = q_c @ R.T
    return float(np.linalg.norm(p_c - q_aligned, axis=1).max())


def _verify_icoor_roundtrip(
    icoor_rows: list[dict],
    coords_ang: dict[str, np.ndarray],
) -> float:
    """
    Reconstruct all 3D coordinates strictly from ICOOR_INTERNAL rows using Rosetta's
    stub geometry and return the max atomic error (Angstrom) after proper Kabsch alignment.
    """
    if not icoor_rows:
        return float("inf")

    rebuilt: dict[str, np.ndarray] = {}

    for idx, rec in enumerate(icoor_rows):
        ch = rec["child"]
        s1, s2, s3 = rec["stub1"], rec["stub2"], rec["stub3"]

        if idx == 0:
            rebuilt[ch] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        elif idx == 1:
            rebuilt[ch] = np.array([rec["d"], 0.0, 0.0], dtype=np.float64)
        elif idx == 2 and s1 in rebuilt and s2 in rebuilt:
            v1 = rebuilt[s1] - rebuilt[s2]
            n1 = float(np.linalg.norm(v1))
            e1 = v1 / max(n1, 1e-10)
            trial = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(e1, trial))) > 0.9:
                trial = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            e3 = np.cross(e1, trial)
            e3 /= max(float(np.linalg.norm(e3)), 1e-10)
            e2 = np.cross(e3, e1)
            th = math.radians(rec["theta"])
            rebuilt[ch] = rebuilt[s1] + rec["d"] * (math.cos(th) * e1 + math.sin(th) * e2)
        elif s1 in rebuilt and s2 in rebuilt and s3 in rebuilt:
            rebuilt[ch] = _build_xyz_from_icoor(
                rec["phi"],
                rec["theta"],
                rec["d"],
                rebuilt[s1],
                rebuilt[s2],
                rebuilt[s3],
            )
        else:
            return float("inf")

    common = [name for name in coords_ang if name in rebuilt]
    if len(common) != len(coords_ang):
        return float("inf")
    if len(common) <= 1:
        return 0.0
    if len(common) == 2:
        d_ref = float(np.linalg.norm(coords_ang[common[0]] - coords_ang[common[1]]))
        d_reb = float(np.linalg.norm(rebuilt[common[0]] - rebuilt[common[1]]))
        return abs(d_ref - d_reb)

    p_ref = np.array([coords_ang[n] for n in common], dtype=np.float64)
    q_reb = np.array([rebuilt[n] for n in common], dtype=np.float64)
    return _kabsch_proper_max_error(p_ref, q_reb)


def _is_collinear(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, tol_deg: float = 10.0) -> bool:
    """Return True if angle(p1-p2-p3) is within tol_deg of 0 or 180 degrees."""
    v1 = p1 - p2
    v2 = p3 - p2
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return True
    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    ang = math.degrees(math.acos(cos_a))
    return ang < tol_deg or ang > (180.0 - tol_deg)


def _find_rotatable_chis(
    mol,
    parent_map: dict[int, int],
) -> list[tuple[int, int, int, int]]:
    """
    Identify heavy-atom rotatable single bonds (a-b-c-d) oriented along
    the ICOOR spanning tree.
    """
    from rdkit import Chem

    chis: list[tuple[int, int, int, int]] = []
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None

    def _is_valid_chi(a_i: int, b_i: int, c_i: int, d_i: int) -> bool:
        if conf is None:
            return True
        pts = [
            np.array([p.x, p.y, p.z], dtype=np.float64)
            for p in (conf.GetAtomPosition(k) for k in (a_i, b_i, c_i, d_i))
        ]
        return not (
            _is_collinear(pts[0], pts[1], pts[2], tol_deg=5.0)
            or _is_collinear(pts[1], pts[2], pts[3], tol_deg=5.0)
        )

    def _is_amide_bond(a1, a2) -> bool:
        for c_at, n_at in ((a1, a2), (a2, a1)):
            if c_at.GetSymbol() == "C" and n_at.GetSymbol() == "N":
                for b in c_at.GetBonds():
                    if (
                        b.GetBondType() == Chem.BondType.DOUBLE
                        and b.GetOtherAtom(c_at).GetSymbol() == "O"
                    ):
                        return True
        return False

    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.GetIsAromatic() or bond.IsInRing():
            continue
        u = bond.GetBeginAtom()
        v = bond.GetEndAtom()
        if u.GetSymbol() == "H" or v.GetSymbol() == "H":
            continue
        if _is_amide_bond(u, v):
            continue

        u_idx, v_idx = u.GetIdx(), v.GetIdx()
        if parent_map.get(v_idx) == u_idx:
            b_idx, c_idx = u_idx, v_idx
        elif parent_map.get(u_idx) == v_idx:
            b_idx, c_idx = v_idx, u_idx
        else:
            continue

        a_idx = parent_map.get(b_idx)
        if a_idx is None or mol.GetBondBetweenAtoms(a_idx, b_idx) is None:
            continue

        d_cands = [
            n.GetIdx()
            for n in mol.GetAtomWithIdx(c_idx).GetNeighbors()
            if parent_map.get(n.GetIdx()) == c_idx and n.GetSymbol() != "H"
        ]
        chosen_d = next((d_i for d_i in d_cands if _is_valid_chi(a_idx, b_idx, c_idx, d_i)), None)
        if chosen_d is not None:
            chis.append((a_idx, b_idx, c_idx, chosen_d))
    return chis


def _choose_root_triple(
    mol,
    adj: dict[int, list[int]],
    coords_by_idx: dict[int, np.ndarray],
    cand_nbrs: list[int],
    nbr_idx: int,
) -> tuple[int, int, int] | None:
    """Select a non-collinear bonded (r0, r1, r2) root triple for ICOOR tree construction."""
    n_atoms = mol.GetNumAtoms()
    root_triple: tuple[int, int, int] | None = None
    center_order = sorted(
        cand_nbrs,
        key=lambda i: float(np.linalg.norm(coords_by_idx[i] - coords_by_idx[nbr_idx])),
    )
    for r1 in center_order:
        nbrs_r1 = adj[r1]
        for r0 in nbrs_r1:
            for r2 in nbrs_r1:
                if r2 == r0:
                    continue
                if (
                    not _is_collinear(
                        coords_by_idx[r0], coords_by_idx[r1], coords_by_idx[r2], tol_deg=15.0
                    )
                    and mol.GetAtomWithIdx(r0).GetSymbol() != "H"
                    and mol.GetAtomWithIdx(r2).GetSymbol() != "H"
                ):
                    root_triple = (r0, r1, r2)
                    break
            if root_triple is not None:
                break
        if root_triple is not None:
            break

    if root_triple is None and n_atoms >= 3:
        for r1 in range(n_atoms):
            for r0 in adj[r1]:
                for r2 in adj[r1]:
                    if r2 != r0 and not _is_collinear(
                        coords_by_idx[r0], coords_by_idx[r1], coords_by_idx[r2], tol_deg=5.0
                    ):
                        root_triple = (r0, r1, r2)
                        break
                if root_triple is not None:
                    break
            if root_triple is not None:
                break

    if root_triple is None and n_atoms >= 3:
        best_bonded = None
        best_area = -1.0
        for r1_cand in center_order:
            nbrs_r1 = adj[r1_cand]
            if len(nbrs_r1) < 2:
                continue
            for idx_a in range(len(nbrs_r1)):
                for idx_b in range(idx_a + 1, len(nbrs_r1)):
                    ra, rb = nbrs_r1[idx_a], nbrs_r1[idx_b]
                    area = float(
                        np.linalg.norm(
                            np.cross(
                                coords_by_idx[r1_cand] - coords_by_idx[ra],
                                coords_by_idx[rb] - coords_by_idx[r1_cand],
                            )
                        )
                    )
                    if area > best_area:
                        best_area = area
                        best_bonded = (ra, r1_cand, rb)
        if best_bonded is not None:
            root_triple = best_bonded
        else:
            r0 = center_order[0]
            r1 = adj[r0][0] if adj[r0] else (1 if r0 == 0 else 0)
            rest = [i for i in range(n_atoms) if i not in (r0, r1)]
            r2 = max(
                rest,
                key=lambda i: float(
                    np.linalg.norm(
                        np.cross(
                            coords_by_idx[r1] - coords_by_idx[r0],
                            coords_by_idx[i] - coords_by_idx[r1],
                        )
                    )
                ),
            )
            root_triple = (r0, r1, r2)

    return root_triple


def _build_icoor_tree(
    n_atoms: int,
    atom_names: list[str],
    adj: dict[int, list[int]],
    coords_by_idx: dict[int, np.ndarray],
    root_triple: tuple[int, int, int] | None,
) -> tuple[list[dict], list[int], dict[int, int], list[tuple[int, int]]]:
    """Build Rosetta ICOOR_INTERNAL spanning tree and record any bridge bonds."""
    icoor_rows: list[dict] = []
    placed: list[int] = []
    placed_set: set[int] = set()
    parent_map: dict[int, int] = {}
    bridge_bonds: list[tuple[int, int]] = []

    if n_atoms == 1:
        n0 = atom_names[0]
        icoor_rows.append(
            {"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n0, "stub3": n0}
        )
        placed = [0]
        placed_set = {0}
    elif n_atoms == 2:
        n0, n1 = atom_names[0], atom_names[1]
        d01 = float(np.linalg.norm(coords_by_idx[1] - coords_by_idx[0]))
        icoor_rows.append(
            {"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n1, "stub3": n1}
        )
        icoor_rows.append(
            {
                "child": n1,
                "phi": 0.0,
                "theta": 180.0,
                "d": d01,
                "stub1": n0,
                "stub2": n1,
                "stub3": n1,
            }
        )
        placed = [0, 1]
        placed_set = {0, 1}
        if 1 not in adj[0]:
            bridge_bonds.append((0, 1))
    else:
        assert root_triple is not None
        r0, r1, r2 = root_triple
        n0, n1, n2 = atom_names[r0], atom_names[r1], atom_names[r2]
        d01 = float(np.linalg.norm(coords_by_idx[r1] - coords_by_idx[r0]))
        _, th2, d12 = _calc_icoor(
            coords_by_idx[r2],
            coords_by_idx[r1],
            coords_by_idx[r0],
            coords_by_idx[r2],
            is_stub_def=True,
        )

        icoor_rows.append(
            {"child": n0, "phi": 0.0, "theta": 0.0, "d": 0.0, "stub1": n0, "stub2": n1, "stub3": n2}
        )
        icoor_rows.append(
            {
                "child": n1,
                "phi": 0.0,
                "theta": 180.0,
                "d": d01,
                "stub1": n0,
                "stub2": n1,
                "stub3": n2,
            }
        )
        icoor_rows.append(
            {"child": n2, "phi": 0.0, "theta": th2, "d": d12, "stub1": n1, "stub2": n0, "stub3": n2}
        )

        placed = [r0, r1, r2]
        placed_set = {r0, r1, r2}
        parent_map[r1] = r0
        parent_map[r2] = r1
        if r1 not in adj[r0]:
            bridge_bonds.append((r0, r1))
        if r2 not in adj[r1]:
            bridge_bonds.append((r1, r2))
        queue = [r0, r1, r2]
        while len(placed_set) < n_atoms:
            if not queue:
                unplaced = [i for i in range(n_atoms) if i not in placed_set]
                best_u, best_p = min(
                    ((u, p) for u in unplaced for p in placed),
                    key=lambda up: float(
                        np.linalg.norm(coords_by_idx[up[0]] - coords_by_idx[up[1]])
                    ),
                )
                parent_map[best_u] = best_p
                bridge_bonds.append((best_u, best_p))
                queue.append(best_u)
                s1 = best_p
                placed_nbrs_s1 = [x for x in adj[s1] if x in placed_set and x != s1]
                parent_s1 = parent_map.get(s1)
                if parent_s1 is not None and parent_s1 in placed_set:
                    s2 = parent_s1
                elif placed_nbrs_s1:
                    s2 = placed_nbrs_s1[0]
                else:
                    s2 = next(x for x in placed if x != s1)
                s3_cands = [x for x in placed if x not in (s1, s2)]
                s3 = max(
                    s3_cands,
                    key=lambda x: float(
                        np.linalg.norm(
                            np.cross(
                                coords_by_idx[s1] - coords_by_idx[s2],
                                coords_by_idx[x] - coords_by_idx[s2],
                            )
                        )
                    ),
                )
                phi, th, d = _calc_icoor(
                    coords_by_idx[best_u], coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[s3]
                )
                icoor_rows.append(
                    {
                        "child": atom_names[best_u],
                        "phi": phi,
                        "theta": th,
                        "d": d,
                        "stub1": atom_names[s1],
                        "stub2": atom_names[s2],
                        "stub3": atom_names[s3],
                    }
                )
                placed.append(best_u)
                placed_set.add(best_u)
                continue

            cur = queue.pop(0)
            for child in adj[cur]:
                if child in placed_set:
                    continue
                s1 = cur
                parent_map[child] = s1

                s2_cands: list[int] = []
                if s1 in parent_map and parent_map[s1] in placed_set and parent_map[s1] != s1:
                    s2_cands.append(parent_map[s1])
                for nb in adj[s1]:
                    if nb in placed_set and nb != s1 and nb not in s2_cands:
                        s2_cands.append(nb)
                for p in placed:
                    if p != s1 and p not in s2_cands:
                        s2_cands.append(p)
                s2 = s2_cands[0]

                s3_cands: list[int] = []
                if (
                    s2 in parent_map
                    and parent_map[s2] in placed_set
                    and parent_map[s2] not in (s1, s2)
                ):
                    s3_cands.append(parent_map[s2])
                for nb in adj[s2]:
                    if nb in placed_set and nb not in (s1, s2) and nb not in s3_cands:
                        s3_cands.append(nb)
                for nb in adj[s1]:
                    if nb in placed_set and nb not in (s1, s2) and nb not in s3_cands:
                        s3_cands.append(nb)
                for p in placed:
                    if p not in (s1, s2) and p not in s3_cands:
                        s3_cands.append(p)

                s3 = next(
                    (
                        c
                        for c in s3_cands
                        if not _is_collinear(
                            coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[c], tol_deg=5.0
                        )
                    ),
                    max(
                        s3_cands,
                        key=lambda c: float(
                            np.linalg.norm(
                                np.cross(
                                    coords_by_idx[s1] - coords_by_idx[s2],
                                    coords_by_idx[c] - coords_by_idx[s2],
                                )
                            )
                        ),
                    ),
                )

                phi, th, d = _calc_icoor(
                    coords_by_idx[child], coords_by_idx[s1], coords_by_idx[s2], coords_by_idx[s3]
                )
                icoor_rows.append(
                    {
                        "child": atom_names[child],
                        "phi": phi,
                        "theta": th,
                        "d": d,
                        "stub1": atom_names[s1],
                        "stub2": atom_names[s2],
                        "stub3": atom_names[s3],
                    }
                )
                placed.append(child)
                placed_set.add(child)
                queue.append(child)

    return icoor_rows, placed, parent_map, bridge_bonds


def _format_params_text(
    mol,
    resname: str,
    atom_names: list[str],
    ros_types: list[str],
    charges: list[float],
    adj: dict[int, list[int]],
    bridge_bonds: list[tuple[int, int]],
    chis: list[tuple[int, int, int, int]],
    nbr_idx: int,
    nbr_radius: float,
    icoor_rows: list[dict],
    polymer_connects: dict | None,
) -> str:
    """Serialize atoms, bonds, polymer connectors, CHI torsions, and ICOOR rows to .params text."""
    from rdkit import Chem

    n_atoms = mol.GetNumAtoms()
    is_polymer = bool(polymer_connects)
    name_to_idx = {aname: i for i, aname in enumerate(atom_names)}
    lines = [
        f"NAME {resname}",
        f"IO_STRING {resname:>3s} {'X' if is_polymer else 'Z'}",
        f"TYPE {'POLYMER' if is_polymer else 'LIGAND'}",
        "AA UNK",
    ]
    for i in range(n_atoms):
        aname = atom_names[i]
        rtype = ros_types[i]
        q = charges[i]
        lines.append(f"ATOM {aname:<4s} {rtype:<5s} X    {q:8.4f}")

    for b in mol.GetBonds():
        n_u = atom_names[b.GetBeginAtomIdx()]
        n_v = atom_names[b.GetEndAtomIdx()]
        if b.GetIsAromatic() or b.GetBondType() == Chem.BondType.AROMATIC:
            order = "4"
        elif b.GetBondType() == Chem.BondType.DOUBLE:
            order = "2"
        elif b.GetBondType() == Chem.BondType.TRIPLE:
            order = "3"
        else:
            order = "1"
        lines.append(f"BOND_TYPE {n_u:<4s} {n_v:<4s} {order}")

    for u_idx, v_idx in bridge_bonds:
        lines.append(f"BOND_TYPE {atom_names[u_idx]:<4s} {atom_names[v_idx]:<4s} 1")

    if is_polymer and polymer_connects:
        low_a = polymer_connects.get("lower_atom")
        up_a = polymer_connects.get("upper_atom")
        if low_a in name_to_idx:
            lines.append(f"LOWER_CONNECT {low_a}")
        if up_a in name_to_idx:
            lines.append(f"UPPER_CONNECT {up_a}")
        lines.append("PROPERTIES POLYMER ACHIRAL_BACKBONE")
        if low_a in name_to_idx and up_a in name_to_idx:
            from collections import deque

            q = deque([[name_to_idx[low_a]]])
            seen_mc = {name_to_idx[low_a]}
            mc_path = None
            target_idx = name_to_idx[up_a]
            while q:
                path = q.popleft()
                if path[-1] == target_idx:
                    mc_path = path
                    break
                for nb in adj[path[-1]]:
                    if nb not in seen_mc and mol.GetAtomWithIdx(nb).GetSymbol() != "H":
                        seen_mc.add(nb)
                        q.append(path + [nb])
            if mc_path:
                lines.append("MAINCHAIN_ATOMS " + " ".join(atom_names[idx] for idx in mc_path))

    for chi_i, (a, b, c, d) in enumerate(chis, start=1):
        lines.append(
            f"CHI {chi_i:d} {atom_names[a]:<4s} {atom_names[b]:<4s} "
            f"{atom_names[c]:<4s} {atom_names[d]:<4s}"
        )

    lines.append(f"NBR_ATOM {atom_names[nbr_idx]}")
    lines.append(f"NBR_RADIUS {nbr_radius:.6f}")

    for rec in icoor_rows:
        lines.append(
            f"ICOOR_INTERNAL {rec['child']:<6s} "
            f"{rec['phi']:11.6f} {rec['theta']:11.6f} {rec['d']:10.6f} "
            f"{rec['stub1']:<4s} {rec['stub2']:<4s} {rec['stub3']:<4s}"
        )

    return "\n".join(lines) + "\n"
