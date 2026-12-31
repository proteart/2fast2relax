from __future__ import annotations

import gzip
import io
import math
import re

import numpy as np
import openmm as mm
from openmm import app, unit
from pdbfixer import PDBFixer

from core.console import pluralize, print_warn
from core.constants import (
    CHAIN_ID_POOL,
    CHROMOPHORE_RESIDUES,
)
from core.constants import (
    WATER_RESIDUES as ROSETTA_WATER_RESIDUES,
)

try:
    from pdbfixer.pdbfixer import substitutions as PDBFIXER_SUBSTITUTIONS
except ImportError:
    PDBFIXER_SUBSTITUTIONS = {
        "MSE": "MET",
        "SEP": "SER",
        "TPO": "THR",
        "PTR": "TYR",
        "CSO": "CYS",
        "CSD": "CYS",
        "CME": "CYS",
        "OCS": "CYS",
        "KCX": "LYS",
        "MLY": "LYS",
        "M3L": "LYS",
        "ALY": "LYS",
        "HYP": "PRO",
        "PCA": "GLU",
        "ABA": "ALA",
        "NLE": "LEU",
        "5MU": "U",
        "PSU": "U",
        "OMC": "C",
        "OMG": "G",
        "2MG": "G",
    }

PROTEIN_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "ASH",
    "CYS",
    "CYX",
    "CYM",
    "GLN",
    "GLU",
    "GLH",
    "GLY",
    "HIS",
    "HID",
    "HIE",
    "HIP",
    "ILE",
    "LEU",
    "LYS",
    "LYN",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "ACE",
    "NME",
}

NUCLEIC_RESIDUES = {
    "DA",
    "DT",
    "DG",
    "DC",
    "DA5",
    "DT5",
    "DG5",
    "DC5",
    "DA3",
    "DT3",
    "DG3",
    "DC3",
    "A",
    "U",
    "G",
    "C",
    "A5",
    "U5",
    "G5",
    "C5",
    "A3",
    "U3",
    "G3",
    "C3",
}

WATER_RESIDUES = ROSETTA_WATER_RESIDUES | {"TIP3", "T3P", "SOL", "SPC", "DOD", "H2O"}
METAL_RESIDUES = {"ZN", "MG", "CA", "FE", "FE2", "MN", "CO", "NI", "CU", "CU1"}
BULK_ION_RESIDUES = {"NA", "CL", "NA+", "CL-", "K", "K+", "SOD", "CLA", "POT"}

GLYCAN_RESIDUES = {
    "NAG",
    "NDG",
    "BMA",
    "MAN",
    "FUC",
    "FUL",
    "GAL",
    "GLC",
    "BGC",
    "A2G",
    "NGA",
    "SIA",
    "SLB",
    "XYS",
    "XYP",
    "RAM",
    "LAT",
    "SUC",
    "MAL",
    "TRE",
}

NATIVE_PTM_RESIDUES = {
    "SEP",
    "TPO",
    "PTR",
    "ALY",
    "MLZ",
    "MLY",
    "M3L",
    "HYP",
}

STANDARD_RESIDUES = (
    PROTEIN_RESIDUES | NUCLEIC_RESIDUES | WATER_RESIDUES | METAL_RESIDUES | {"NA", "CL", "K"}
)

CRYSTAL_ARTIFACTS = {
    "SO4",
    "PO4",
    "GOL",
    "EDO",
    "PEG",
    "PGE",
    "PG4",
    "1PE",
    "P6G",
    "PE4",
    "PE8",
    "DMS",
    "ACT",
    "ACY",
    "FMT",
    "TRS",
    "MPD",
    "MES",
    "EPE",
    "CIT",
    "TAR",
    "BME",
    "DTT",
    "NO3",
    "SCN",
    "CAC",
    "IOD",
    "BR",
    "F",
    "LI",
    "RB",
    "CS",
    "SR",
    "BA",
    "CD",
    "HG",
    "PB",
    "UNX",
    "UNL",
    "DUM",
    "MBO",
    "NHE",
    "B3P",
    "BTB",
    "MRD",
}

RESNAME_NORMALIZATION = {
    # Protein protonation / force-field aliases
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "HISD": "HIS",
    "HISE": "HIS",
    "HISH": "HIS",
    "CYM": "CYS",
    "CYX": "CYS",
    "CYZ": "CYS",
    "CYS2": "CYS",
    "CSS": "CYS",
    "ASH": "ASP",
    "ASPP": "ASP",
    "GLH": "GLU",
    "GLUP": "GLU",
    "LYN": "LYS",
    "LSN": "LYS",
    "ARN": "ARG",
    "NMA": "NME",
    # Nucleic acid aliases (Amber / CHARMM / old PDB)
    "DA5": "DA",
    "DA3": "DA",
    "DAN": "DA",
    "DT5": "DT",
    "DT3": "DT",
    "DTN": "DT",
    "THY": "DT",
    "T": "DT",
    "DG5": "DG",
    "DG3": "DG",
    "DGN": "DG",
    "DC5": "DC",
    "DC3": "DC",
    "DCN": "DC",
    "A5": "A",
    "A3": "A",
    "AN": "A",
    "RA": "A",
    "RA5": "A",
    "RA3": "A",
    "ADE": "A",
    "U5": "U",
    "U3": "U",
    "UN": "U",
    "RU": "U",
    "RU5": "U",
    "RU3": "U",
    "URA": "U",
    "G5": "G",
    "G3": "G",
    "GN": "G",
    "RG": "G",
    "RG5": "G",
    "RG3": "G",
    "GUA": "G",
    "C5": "C",
    "C3": "C",
    "CN": "C",
    "RC": "C",
    "RC5": "C",
    "RC3": "C",
    "CYT": "C",
    # Solvent aliases
    "WAT": "HOH",
    "TIP3": "HOH",
    "TP3": "HOH",
    "TP5": "HOH",
    "T3P": "HOH",
    "SOL": "HOH",
    "SPC": "HOH",
    "DOD": "HOH",
    "H2O": "HOH",
    # Monatomic ion aliases
    "SOD": "NA",
    "NA+": "NA",
    "CLA": "CL",
    "CL-": "CL",
    "POT": "K",
    "K+": "K",
    "CAL": "CA",
    "CA2": "CA",
    "ZN2": "ZN",
    "MG2": "MG",
    "MN2": "MN",
    "CU2": "CU",
    "CO2": "CO",
    "NI2": "NI",
    "FE3": "FE",
}

FIVE_PRIME_PHOSPHATE_ATOMS = {
    "P",
    "OP1",
    "OP2",
    "OP3",
    "O1P",
    "O2P",
    "O3P",
    "HOP2",
    "HOP3",
}

VALID_ELEMENTS = {
    "H",
    "HE",
    "LI",
    "BE",
    "B",
    "C",
    "N",
    "O",
    "F",
    "NE",
    "NA",
    "MG",
    "AL",
    "SI",
    "P",
    "S",
    "CL",
    "AR",
    "K",
    "CA",
    "SC",
    "TI",
    "V",
    "CR",
    "MN",
    "FE",
    "CO",
    "NI",
    "CU",
    "ZN",
    "GA",
    "GE",
    "AS",
    "SE",
    "BR",
    "KR",
    "RB",
    "SR",
    "Y",
    "ZR",
    "NB",
    "MO",
    "TC",
    "RU",
    "RH",
    "PD",
    "AG",
    "CD",
    "IN",
    "SN",
    "SB",
    "TE",
    "I",
    "XE",
    "CS",
    "BA",
    "LA",
    "CE",
    "PR",
    "ND",
    "PM",
    "SM",
    "EU",
    "GD",
    "TB",
    "DY",
    "HO",
    "ER",
    "TM",
    "YB",
    "LU",
    "HF",
    "TA",
    "W",
    "RE",
    "OS",
    "IR",
    "PT",
    "AU",
    "HG",
    "TL",
    "PB",
    "BI",
}

TWO_LETTER_LIGAND_ELEMENTS = {
    "CL",
    "BR",
    "NA",
    "MG",
    "FE",
    "ZN",
    "CA",
    "MN",
    "CU",
    "CO",
    "NI",
    "SE",
    "SI",
    "AL",
    "AS",
    "AG",
    "AU",
    "PT",
    "PD",
    "RU",
    "RH",
    "IR",
    "MO",
    "HG",
    "CD",
    "PB",
    "LI",
    "BA",
    "SR",
    "CS",
    "RB",
    "SN",
    "BI",
    "TI",
    "CR",
    "GA",
    "GE",
    "OS",
    "RE",
}


def _tokenize_cif_row(line: str) -> list[str]:
    """Tokenize a single mmCIF data line, handling single/double quoted strings."""
    tokens: list[str] = []
    n = len(line)
    i = 0
    while i < n:
        while i < n and line[i].isspace():
            i += 1
        if i >= n or line[i] == "#":
            break
        if line[i] in ("'", '"'):
            quote = line[i]
            i += 1
            start = i
            while i < n and not (line[i] == quote and (i + 1 == n or line[i + 1].isspace())):
                i += 1
            tokens.append(line[start:i])
            if i < n and line[i] == quote:
                i += 1
        else:
            start = i
            while i < n and not line[i].isspace():
                i += 1
            tokens.append(line[start:i])
    return tokens


def _parse_cif_tables(cif_text: str) -> dict[str, list[dict[str, str]]]:
    """Extract lightweight row dicts for selected mmCIF categories."""
    wanted = ("_entity_poly_seq.", "_entity_poly.", "_struct_asym.", "_atom_site.")
    tables: dict[str, list[dict[str, str]]] = {p[:-1]: [] for p in wanted}
    lines = cif_text.splitlines()
    n = len(lines)
    i = 0
    kv_buckets: dict[str, dict[str, str]] = {}

    while i < n:
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        if stripped.lower() == "loop_":
            i += 1
            cols: list[str] = []
            while i < n and lines[i].strip().startswith("_"):
                cols.append(lines[i].strip().split(None, 1)[0].lower())
                i += 1
            cat = next((p[:-1] for p in wanted if cols and cols[0].startswith(p)), None)
            data_tokens: list[str] = []
            while i < n:
                raw = lines[i]
                st = raw.strip()
                if raw.startswith(";"):
                    val_parts = [raw[1:]]
                    i += 1
                    while i < n and not lines[i].startswith(";"):
                        val_parts.append(lines[i])
                        i += 1
                    if i < n:
                        i += 1
                    if cat is not None:
                        data_tokens.append("".join(val_parts).strip())
                    continue
                if (
                    not st
                    or st.startswith(("_", "#"))
                    or st.split(None, 1)[0].lower() == "loop_"
                    or st.lower().startswith(("data_", "save_", "stop_", "global_"))
                ):
                    break
                if cat is not None:
                    data_tokens.extend(_tokenize_cif_row(st))
                i += 1
            if cat is not None and cols:
                ncols = len(cols)
                prefix_len = len(cat) + 1
                short_cols = [c[prefix_len:] for c in cols]
                rows = tables[cat]
                for start in range(0, len(data_tokens) - ncols + 1, ncols):
                    rows.append(
                        dict(zip(short_cols, data_tokens[start : start + ncols], strict=True))
                    )
            continue
        if stripped.startswith("_"):
            toks = _tokenize_cif_row(stripped)
            if toks:
                tag = toks[0].lower()
                cat = next((p[:-1] for p in wanted if tag.startswith(p)), None)
                if cat is not None:
                    field = tag[len(cat) + 1 :]
                    val = toks[1] if len(toks) >= 2 else ""
                    if not val and i + 1 < n and not lines[i + 1].strip().startswith(("_", "#")):
                        nxt = _tokenize_cif_row(lines[i + 1].strip())
                        val = nxt[0] if nxt else ""
                    kv_buckets.setdefault(cat, {})[field] = val
        i += 1

    for cat, row in kv_buckets.items():
        if row:
            tables[cat].append(row)
    return tables


def _extract_cif_seqres_lines(
    cif_text: str,
    chain_id_map: dict[str, str],
) -> list[str]:
    """Synthesize PDB SEQRES records from mmCIF _entity_poly_seq mapped to emitted chain IDs."""
    tables = _parse_cif_tables(cif_text)
    poly_seq_rows = tables["_entity_poly_seq"]
    if not poly_seq_rows:
        return []

    entity_seqs: dict[str, list[str]] = {}
    seen_ent_num: set[tuple[str, str]] = set()
    for row in poly_seq_rows:
        ent_id = row.get("entity_id", "").strip()
        mon_id = row.get("mon_id", "").strip().upper()
        num = row.get("num", "").strip()
        if not ent_id or not mon_id or mon_id in ("?", "."):
            continue
        if num and (ent_id, num) in seen_ent_num:
            continue
        if num:
            seen_ent_num.add((ent_id, num))
        entity_seqs.setdefault(ent_id, []).append(mon_id)

    if not entity_seqs:
        return []

    entity_to_chains: dict[str, list[str]] = {}

    def _add_chain(ent_id: str, cid: str) -> None:
        if ent_id not in entity_seqs or not cid or cid in ("?", "."):
            return
        mapped = chain_id_map.get(cid, cid)
        if len(mapped) == 1:
            lst = entity_to_chains.setdefault(ent_id, [])
            if mapped not in lst:
                lst.append(mapped)

    # 1. Direct _atom_site.label_entity_id -> auth_asym_id / label_asym_id
    label_to_auth: dict[str, str] = {}
    for row in tables["_atom_site"]:
        lbl = row.get("label_asym_id", "").strip()
        auth = row.get("auth_asym_id", "").strip()
        if lbl and auth and auth not in ("?", "."):
            label_to_auth.setdefault(lbl, auth)
        ent_id = row.get("label_entity_id", "").strip()
        cid = auth if (auth and auth not in ("?", ".")) else lbl
        if ent_id and cid:
            _add_chain(ent_id, cid)

    # 2. _struct_asym.id -> entity_id mapped through label_to_auth
    for row in tables["_struct_asym"]:
        asym_id = row.get("id", "").strip()
        ent_id = row.get("entity_id", "").strip()
        if asym_id and ent_id:
            _add_chain(ent_id, label_to_auth.get(asym_id, asym_id))

    # 3. _entity_poly.pdbx_strand_id fallback (comma-separated auth chain IDs)
    for row in tables["_entity_poly"]:
        ent_id = row.get("entity_id", "").strip()
        strands = row.get("pdbx_strand_id", "").strip()
        if ent_id and strands and strands not in ("?", "."):
            for part in strands.split(","):
                _add_chain(ent_id, part.strip())

    seqres_lines: list[str] = []
    emitted_chains: set[str] = set()
    for ent_id, seq in entity_seqs.items():
        n_res = len(seq)
        for cid in entity_to_chains.get(ent_id, ()):
            if cid in emitted_chains:
                continue
            emitted_chains.add(cid)
            for ser, start in enumerate(range(0, n_res, 13), start=1):
                chunk = " ".join(f"{r:>3s}" for r in seq[start : start + 13])
                seqres_lines.append(f"SEQRES {ser:3d} {cid:1s} {n_res:4d}  {chunk}\n")
    return seqres_lines


def _can_keep_pdb_ids(topology: app.Topology) -> bool:
    """Return True iff all chain IDs (<=1 char) and residue IDs (-999..9999) fit PDB columns."""
    for chain in topology.chains():
        if len(chain.id) > 1:
            return False
        for res in chain.residues():
            try:
                rnum = int(res.id)
            except (TypeError, ValueError):
                return False
            if not (-999 <= rnum <= 9999):
                return False
    return True


def _read_input_as_pdb_lines(input_path: str, target_model: int = 1) -> tuple[list[str], bool]:
    """Read .pdb, .ent, .pdb.gz, .cif, .mmcif, or .cif.gz into PDB text lines."""
    lower = input_path.lower()
    is_gz = lower.endswith(".gz")
    stripped_ext = lower[:-3] if is_gz else lower

    if stripped_ext.endswith((".cif", ".mmcif")):
        if is_gz:
            with gzip.open(input_path, "rt", encoding="utf-8", errors="replace") as gz_f:
                cif_text = gz_f.read()
        else:
            with open(input_path, encoding="utf-8", errors="replace") as f:
                cif_text = f.read()
        pdbx = app.PDBxFile(io.StringIO(cif_text))
        n_frames = pdbx.getNumFrames() if hasattr(pdbx, "getNumFrames") else 1
        if target_model < 1 or target_model > n_frames:
            raise ValueError(
                f"Requested --model {target_model}, "
                f"but mmCIF input only contained {n_frames} model(s)."
            )
        positions = pdbx.getPositions(frame=target_model - 1) if n_frames > 1 else pdbx.positions
        keep_ids = _can_keep_pdb_ids(pdbx.topology)
        buf = io.StringIO()
        try:
            app.PDBFile.writeFile(pdbx.topology, positions, buf, keepIds=keep_ids)
        except ValueError:
            keep_ids = False
            buf = io.StringIO()
            app.PDBFile.writeFile(pdbx.topology, positions, buf, keepIds=False)
        pdb_lines = buf.getvalue().splitlines(keepends=True)

        chain_id_map: dict[str, str] = {}
        for c_idx, chain in enumerate(pdbx.topology.chains()):
            if keep_ids and len(chain.id) == 1:
                chain_id_map.setdefault(chain.id, chain.id)
            elif not keep_ids and c_idx < len(CHAIN_ID_POOL):
                chain_id_map.setdefault(chain.id, CHAIN_ID_POOL[c_idx])
        seqres_lines = _extract_cif_seqres_lines(cif_text, chain_id_map)
        return seqres_lines + pdb_lines, True

    if is_gz:
        with gzip.open(input_path, "rt", encoding="utf-8", errors="replace") as f:
            return f.readlines(), False
    with open(input_path, encoding="utf-8", errors="replace") as f:
        return f.readlines(), False


def _parse_conect_serials(cline: str) -> list[str]:
    """Parse 5-column fixed-width atom serials from a PDB CONECT record."""
    padded = cline.rstrip("\r\n")
    serials = []
    for start in range(6, min(len(padded), 31), 5):
        s = padded[start : start + 5].strip()
        if s:
            serials.append(s)
    return serials


def _format_pdb_atom_name(name: str, elem_sym: str) -> str:
    """Format a 1-4 character PDB atom name into fixed-width 4-char columns 13-16."""
    clean = name.strip()[:4]
    if len(clean) == 4:
        return clean
    if len(elem_sym) == 2 and clean.upper().startswith(elem_sym.upper()):
        return f"{clean:<4s}"
    return f" {clean:<3s}"


def _infer_element_symbol(res_name: str, atom_name_raw: str, raw_elem: str, is_poly: bool) -> str:
    """
    Infer valid chemical element symbol (Title-case, e.g. 'C', 'Cl', 'Fe')
    when PDB cols 77-78 are blank or invalid.
    """
    cand = "".join(ch for ch in raw_elem.strip() if ch.isalpha()).upper()
    if cand == "D":
        return "H"
    # Guard against bad PDBs putting 'CA' in element col for protein alpha-carbon
    if cand in VALID_ELEMENTS and not (
        is_poly and cand == "CA" and atom_name_raw.strip().upper() == "CA"
    ):
        return cand.capitalize()

    aname = atom_name_raw.strip().upper()
    rname = res_name.strip().upper()

    # Monatomic metal / bulk ion residues
    if rname in (METAL_RESIDUES | BULK_ION_RESIDUES):
        letters = "".join(ch for ch in rname if ch.isalpha()).upper()
        if letters in VALID_ELEMENTS:
            return letters.capitalize()

    # Standard polymers: first letter (after optional leading digit on H names like 1HG2)
    if is_poly or rname in WATER_RESIDUES:
        if aname and aname[0].isdigit():
            for ch in aname:
                if ch.isalpha():
                    return ch.upper()
        if aname == "SE" or (rname == "MSE" and aname.startswith("SE")):
            return "Se"
        for ch in aname:
            if ch.isalpha():
                return ch.upper()
        return "C"

    # Ligands / heterogens: check 2-letter symbols first
    # (respecting PDB col-13 alignment when helpful)
    alpha_only = "".join(ch for ch in aname if ch.isalpha())
    if aname.startswith("CA") and len(aname) >= 3 and aname[2:].isdigit():
        return "C"
    if len(alpha_only) >= 2 and alpha_only[:2] in TWO_LETTER_LIGAND_ELEMENTS:
        two = alpha_only[:2]
        if two in (
            "CL",
            "BR",
            "FE",
            "ZN",
            "MG",
            "MN",
            "CU",
            "NI",
            "SE",
            "PT",
            "AU",
            "AG",
            "MO",
            "RU",
        ):
            return two.capitalize()
        if not atom_name_raw.startswith(" ") and two in VALID_ELEMENTS:
            return two.capitalize()
    if aname and aname[0].isdigit():
        for ch in aname:
            if ch.isalpha():
                return ch.upper()
    if alpha_only and alpha_only[0] in VALID_ELEMENTS:
        return alpha_only[0].upper()
    return "C"


def _make_unique_pdb_atom_name(prefix: str, used_names: set[str], start: int = 1) -> str:
    """Generate a unique <= 4-char alphanumeric PDB atom name not present in used_names."""
    clean_pref = "".join(ch for ch in prefix.upper() if ch.isalnum())[:2] or "X"
    max_num = 999 if len(clean_pref) == 1 else 99
    idx = start
    while idx <= max_num:
        cand = f"{clean_pref}{idx}"
        if cand not in used_names:
            used_names.add(cand)
            return cand
        idx += 1
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for a in alphabet:
        for b in alphabet:
            cand = f"{clean_pref[0]}{a}{b}"
            if cand not in used_names:
                used_names.add(cand)
                return cand
    raise RuntimeError(f"Exhausted unique 4-char PDB atom names for prefix '{prefix}'.")


def _normalize_polymer_atom_name(norm_rname: str, atom_strip: str, rclass: str) -> str:
    """Normalize legacy / CHARMM / Amber / GROMACS atom names to standard PDB conventions."""
    if rclass == "prot":
        if norm_rname == "ILE" and atom_strip == "CD":
            return "CD1"
        if atom_strip in ("OT1", "OC1", "O1"):
            return "O"
        if atom_strip in ("OT2", "OC2", "O2"):
            return "OXT"
        return atom_strip
    if rclass == "nuc":
        if atom_strip == "O1P":
            return "OP1"
        if atom_strip == "O2P":
            return "OP2"
        if atom_strip == "O3P":
            return "OP3"
        if "*" in atom_strip:
            atom_strip = atom_strip.replace("*", "'")
        if norm_rname == "DT" and atom_strip == "C5M":
            return "C7"
        return atom_strip
    if rclass == "wat":
        if atom_strip in ("OH2", "OW", "O1"):
            return "O"
        if atom_strip in ("HW1", "H01", "D1"):
            return "H1"
        if atom_strip in ("HW2", "H02", "D2"):
            return "H2"
        return atom_strip
    if rclass == "met":
        return norm_rname.rstrip("0123456789+-")
    return atom_strip


def _extract_model_records(
    raw_lines: list[str],
    target_model: int,
    *,
    input_pdb: str,
    is_cif: bool,
    stats: dict,
) -> tuple[list[dict], list[str], bool, set[tuple]]:
    """Extract target MODEL ATOM/HETATM/CONECT records and detect microheterogeneity sites."""
    # 1. Extract target MODEL block if MODEL records exist
    has_models = any(line.startswith("MODEL ") or line.strip() == "MODEL" for line in raw_lines)
    model_lines = []
    if has_models:
        found_target = False
        in_target = False
        for line in raw_lines:
            if line.startswith("MODEL ") or line.strip() == "MODEL":
                stats["models_seen"] += 1
                parts = line.split()
                current_model = (
                    int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else stats["models_seen"]
                )
                in_target = current_model == target_model
                if in_target:
                    found_target = True
                continue
            if line.startswith("ENDMDL"):
                in_target = False
                continue
            if in_target or line.startswith("CONECT"):
                model_lines.append(line)
        if not found_target:
            raise ValueError(
                f"Requested --model {target_model}, "
                f"but input only contained {stats['models_seen']} model(s)."
            )
    else:
        if not is_cif and target_model != 1:
            raise ValueError(f"Requested --model {target_model}, but input only contained 1 model.")
        stats["models_seen"] = 1
        model_lines = raw_lines

    conect_lines = []
    raw_atom_records = []
    ter_epoch = 0

    for line in model_lines:
        if line.startswith("TER"):
            ter_epoch += 1
        elif line.startswith("CONECT"):
            conect_lines.append(line if line.endswith("\n") else line + "\n")
        elif line.startswith(("ATOM  ", "HETATM")):
            padded = line.rstrip("\r\n").ljust(80)
            rec_type = padded[:6].strip()
            serial_str = padded[6:11].strip()
            atom_name_raw = padded[12:16]
            alt_loc = padded[16:17]
            res_name = padded[17:21].strip().upper()
            raw_chain_id = padded[21:22]  # keep ' ' distinct from 'A'!
            res_seq = padded[22:26].strip()
            i_code = padded[26:27]
            raw_elem = padded[76:78]

            if not res_name or not atom_name_raw.strip():
                continue

            try:
                x = float(padded[30:38])
                y = float(padded[38:46])
                z = float(padded[46:54])
            except ValueError:
                stats["nan_atoms_stripped"] += 1
                continue

            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                stats["nan_atoms_stripped"] += 1
                continue

            try:
                occ = float(padded[54:60])
            except ValueError:
                occ = 1.0

            raw_atom_records.append(
                {
                    "line": padded,
                    "rec_type": rec_type,
                    "serial_str": serial_str,
                    "atom_name_raw": atom_name_raw,
                    "atom_strip": atom_name_raw.strip().upper(),
                    "alt_loc": alt_loc,
                    "res_name": res_name,
                    "chain_id": raw_chain_id,
                    "res_seq": res_seq,
                    "i_code": i_code,
                    "ter_epoch": ter_epoch,
                    "raw_elem": raw_elem,
                    "xyz": np.array([x, y, z], dtype=np.float64),
                    "occ": occ,
                }
            )

    if not raw_atom_records:
        raise ValueError(f"No valid ATOM/HETATM coordinate records found in {input_pdb}")

    any_positive_occ = any(r["occ"] > 0.0 for r in raw_atom_records)

    # Pre-detect microheterogeneity sites (>1 non-solvent resname with AltLoc at the same site)
    site_resnames: dict[tuple, set[str]] = {}
    site_has_altloc: set[tuple] = set()
    for rec in raw_atom_records:
        rname = rec["res_name"]
        norm_check = RESNAME_NORMALIZATION.get(rname, rname)
        if norm_check in (WATER_RESIDUES | METAL_RESIDUES | BULK_ION_RESIDUES):
            continue
        s4 = (rec["ter_epoch"], rec["chain_id"], rec["res_seq"], rec["i_code"])
        site_resnames.setdefault(s4, set()).add(rname)
        if rec["alt_loc"].strip():
            site_has_altloc.add(s4)
    microhet_sites = {
        s4 for s4, names in site_resnames.items() if len(names) > 1 and s4 in site_has_altloc
    }

    return raw_atom_records, conect_lines, any_positive_occ, microhet_sites


def _group_and_filter_residues(
    raw_atom_records: list[dict],
    any_positive_occ: bool,
    microhet_sites: set[tuple],
    *,
    strip_buffers: bool,
    strip_waters: bool,
    strip_glycans: bool,
    replace_nonstandard: bool,
    keep_het: set[str],
    stats: dict,
) -> list[dict]:
    """Group atoms into residues, filter buffers/waters/glycans, resolve AltLocs, and normalize."""
    # 2. Group atoms into residues (respecting TER epochs) and filter buffers/waters/glycans/ghosts
    residues = []
    res_key_to_idx: dict[tuple, int] = {}
    stripped_buffers_set = set()
    stripped_glycans_set = set()
    stripped_waters_set = set()

    for rec in raw_atom_records:
        rname = rec["res_name"]
        if rname in ("DUM", "UNX") or rec["atom_strip"] == "DUM":
            continue

        norm_check = RESNAME_NORMALIZATION.get(rname, rname)
        disp_cid = rec["chain_id"] if rec["chain_id"].strip() else "_"

        if strip_waters and norm_check in WATER_RESIDUES:
            stripped_waters_set.add((rec["ter_epoch"], disp_cid, rec["res_seq"], rec["i_code"]))
            continue

        if strip_glycans and rname in GLYCAN_RESIDUES and rname not in keep_het:
            stripped_glycans_set.add(f"{rname}({disp_cid}:{rec['res_seq']}{rec['i_code'].strip()})")
            continue

        if strip_buffers and rname in CRYSTAL_ARTIFACTS and rname not in keep_het:
            stripped_buffers_set.add(f"{rname}({disp_cid}:{rec['res_seq']}{rec['i_code'].strip()})")
            continue

        if any_positive_occ and rec["occ"] <= 0.0:
            stats["zero_occ_atoms_stripped"] += 1
            continue

        s4 = (rec["ter_epoch"], rec["chain_id"], rec["res_seq"], rec["i_code"])
        use_4tuple_key = (
            rec["rec_type"] == "ATOM"
            or rname in NATIVE_PTM_RESIDUES
            or rname in CHROMOPHORE_RESIDUES
            or (
                s4 in microhet_sites
                and norm_check not in (WATER_RESIDUES | METAL_RESIDUES | BULK_ION_RESIDUES)
            )
        )
        res_key = s4 if use_4tuple_key else (*s4, rname)
        if res_key not in res_key_to_idx:
            res_key_to_idx[res_key] = len(residues)
            residues.append(
                {
                    "ter_epoch": rec["ter_epoch"],
                    "chain_id": rec["chain_id"],
                    "res_seq": rec["res_seq"],
                    "i_code": rec["i_code"],
                    "res_name": rname,
                    "atoms": [],
                }
            )
        residues[res_key_to_idx[res_key]]["atoms"].append(rec)

    stats["buffer_residues_stripped"] = sorted(stripped_buffers_set)
    stats["glycans_stripped"] = sorted(stripped_glycans_set)
    stats["waters_stripped_early"] = len(stripped_waters_set)

    # 3. Classify helper
    def _effective_res_class(norm_rname: str) -> str:
        if norm_rname in PROTEIN_RESIDUES:
            return "prot"
        if norm_rname in NUCLEIC_RESIDUES:
            return "nuc"
        if norm_rname in WATER_RESIDUES:
            return "wat"
        if norm_rname in METAL_RESIDUES or (
            norm_rname in {"NA", "CL", "K"} and norm_rname in keep_het
        ):
            return "met"
        if norm_rname in {"NA", "CL", "K"}:
            return "ion"
        if (
            replace_nonstandard
            and norm_rname in PDBFIXER_SUBSTITUTIONS
            and norm_rname not in CHROMOPHORE_RESIDUES
            and norm_rname not in NATIVE_PTM_RESIDUES
            and norm_rname not in keep_het
        ):
            sub_target = PDBFIXER_SUBSTITUTIONS[norm_rname]
            if sub_target in PROTEIN_RESIDUES:
                return "prot"
            if sub_target in NUCLEIC_RESIDUES:
                return "nuc"
        return "lig"

    # 4. Resolve AltLocs per residue, normalize names/elements, deduplicate ligand atom names
    cleaned_residues = []

    for res in residues:
        atoms = res["atoms"]
        if not atoms:
            continue

        alt_codes = sorted({a["alt_loc"] for a in atoms if a["alt_loc"].strip()})
        if alt_codes:
            stats["altloc_residues_resolved"] += 1
            best_alt = max(
                alt_codes,
                key=lambda c: (
                    float(np.mean([a["occ"] for a in atoms if a["alt_loc"] == c])),
                    1 if c == "A" else 0,
                    -alt_codes.index(c),
                ),
            )
            filtered = [a for a in atoms if not a["alt_loc"].strip() or a["alt_loc"] == best_alt]
            alt_atoms = [a for a in filtered if a["alt_loc"] == best_alt]
            if alt_atoms:
                res["res_name"] = alt_atoms[0]["res_name"]
            elif filtered:
                res["res_name"] = filtered[0]["res_name"]
        else:
            filtered = atoms
            if filtered:
                res["res_name"] = filtered[0]["res_name"]

        res_name_str = str(res["res_name"])
        norm_rname = RESNAME_NORMALIZATION.get(res_name_str, res_name_str)
        rclass = _effective_res_class(norm_rname)
        is_poly = rclass in ("prot", "nuc")
        is_poly_like = is_poly or (norm_rname in NATIVE_PTM_RESIDUES)
        norm_rclass = "prot" if norm_rname in NATIVE_PTM_RESIDUES else rclass

        for a in filtered:
            a["norm_res_name"] = norm_rname
            a["elem_sym"] = _infer_element_symbol(
                norm_rname, a["atom_name_raw"], a["raw_elem"], is_poly_like
            )
            new_strip = _normalize_polymer_atom_name(norm_rname, a["atom_strip"], norm_rclass)
            a["atom_strip"] = new_strip
            a["atom_name"] = _format_pdb_atom_name(new_strip, a["elem_sym"])

        if rclass == "lig":
            dedup_atoms = []
            used_names: set[str] = set()
            for a in filtered:
                if any(
                    float(np.linalg.norm(a["xyz"] - prev["xyz"])) < 0.01 for prev in dedup_atoms
                ):
                    continue
                aname = a["atom_strip"]
                if aname in used_names:
                    new_name = _make_unique_pdb_atom_name(a["elem_sym"], used_names)
                    a["atom_strip"] = new_name
                    a["atom_name"] = _format_pdb_atom_name(new_name, a["elem_sym"])
                    stats["ligand_atom_names_deduped"] += 1
                else:
                    used_names.add(aname)
                dedup_atoms.append(a)
        else:
            seen_names = {}
            for a in filtered:
                aname = a["atom_strip"]
                if aname not in seen_names or a["alt_loc"].strip():
                    seen_names[aname] = a
            dedup_atoms = list(seen_names.values())

        res["norm_res_name"] = norm_rname
        res["eff_class"] = rclass
        res["atoms"] = dedup_atoms
        cleaned_residues.append(res)

    return cleaned_residues


def _detect_polymer_chromophores(
    cleaned_residues: list[dict],
    stats: dict,
) -> list[tuple[dict, dict]]:
    """Detect inline covalently-linked polymer chromophores/PTMs and collect peptide CONECT pairs."""

    # 4b. Detect covalently-linked backbone chromophores (e.g. CRO, CH6, CRQ, NRQ, GYS)
    #     and keep them inline in their host protein chain with explicit peptide CONECTs.
    def _find_peptide_connector(
        res_dict: dict,
        target_xyz: np.ndarray,
        elem_want: str,
        pref_names: tuple[str, ...],
        cutoff_ang: float = 1.9,
    ) -> dict | None:
        cands = [
            a
            for a in res_dict["atoms"]
            if a["elem_sym"].upper() == elem_want
            and float(np.linalg.norm(a["xyz"] - target_xyz)) <= cutoff_ang
        ]
        if not cands:
            return None
        return min(
            cands,
            key=lambda a: (
                0 if a["atom_strip"] in pref_names else 1,
                float(np.linalg.norm(a["xyz"] - target_xyz)),
            ),
        )

    chromophore_peptide_bonds: list[tuple[dict, dict]] = []
    stats["polymer_chromophores"] = []
    stats["polymer_chromophore_names"] = set()
    stats["inline_ptms"] = []
    stats["inline_ptm_names"] = set()

    def _is_peptide_neighbor(r_cand: dict | None) -> bool:
        return r_cand is not None and (
            r_cand["eff_class"] == "prot"
            or r_cand["norm_res_name"] in NATIVE_PTM_RESIDUES
            or r_cand["norm_res_name"] in CHROMOPHORE_RESIDUES
        )

    for idx_r, res in enumerate(cleaned_residues):
        if res["eff_class"] != "lig" or res["norm_res_name"] in GLYCAN_RESIDUES:
            continue
        prev_r = cleaned_residues[idx_r - 1] if idx_r > 0 else None
        next_r = cleaned_residues[idx_r + 1] if idx_r + 1 < len(cleaned_residues) else None

        lower_pair = None
        if (
            prev_r is not None
            and _is_peptide_neighbor(prev_r)
            and prev_r["chain_id"] == res["chain_id"]
        ):
            prev_c = next((a for a in prev_r["atoms"] if a["atom_strip"] == "C"), None) or next(
                (a for a in prev_r["atoms"] if a["atom_strip"] == "C3"), None
            )
            if prev_c is not None:
                chrom_n = _find_peptide_connector(res, prev_c["xyz"], "N", ("N1", "N"))
                if chrom_n is not None:
                    lower_pair = (prev_c, chrom_n)

        upper_pair = None
        if (
            next_r is not None
            and _is_peptide_neighbor(next_r)
            and next_r["chain_id"] == res["chain_id"]
        ):
            next_n = next((a for a in next_r["atoms"] if a["atom_strip"] == "N"), None) or next(
                (a for a in next_r["atoms"] if a["atom_strip"] == "N1"), None
            )
            if next_n is not None:
                chrom_c = _find_peptide_connector(res, next_n["xyz"], "C", ("C3", "C"))
                if chrom_c is not None:
                    upper_pair = (chrom_c, next_n)

        if lower_pair is not None or upper_pair is not None:
            res["eff_class"] = "prot"
            res["is_polymer_chromophore"] = True
            res["chrom_lower_atom"] = lower_pair[1]["atom_strip"] if lower_pair else None
            res["chrom_upper_atom"] = upper_pair[0]["atom_strip"] if upper_pair else None
            if lower_pair is not None:
                chromophore_peptide_bonds.append(lower_pair)
            if upper_pair is not None:
                chromophore_peptide_bonds.append(upper_pair)
            disp_cid = res["chain_id"] if res["chain_id"].strip() else "_"
            label = f"{res['norm_res_name']}({disp_cid}:{res['res_seq']}{res['i_code'].strip()})"
            if res["norm_res_name"] in NATIVE_PTM_RESIDUES:
                stats["inline_ptms"].append(label)
                stats["inline_ptm_names"].add(res["norm_res_name"])
            else:
                stats["polymer_chromophores"].append(label)
                stats["polymer_chromophore_names"].add(res["norm_res_name"])

    return chromophore_peptide_bonds


def _segment_chains(
    cleaned_residues: list[dict],
    *,
    split_unmodeled_gaps: bool,
    peptide_gap_cutoff_ang: float,
    nucleic_gap_cutoff_ang: float,
    stats: dict,
) -> list[tuple[str, list[dict]]]:
    """Segment cleaned residues into contiguous chains, splitting gaps and validating termini."""

    # 5. Group into contiguous segments respecting TER, chain ID, residue class, and physical gaps
    def _get_atom_xyz(res_dict: dict, atom_name: str) -> np.ndarray | None:
        for a in res_dict["atoms"]:
            if a["atom_strip"] == atom_name:
                return a["xyz"]
        return None

    segments: list[tuple[str, list[dict]]] = []
    prev_ter = None
    prev_orig_chain = None
    prev_class: str | None = None
    prev_res = None
    curr_segment: list[dict] = []

    for res in cleaned_residues:
        orig_cid = res["chain_id"]
        rclass = str(res["eff_class"])
        cur_ter = res["ter_epoch"]

        is_chrom_bridge = (
            prev_res is not None
            and orig_cid == prev_orig_chain
            and rclass == "prot"
            and prev_class == "prot"
            and (
                (res.get("is_polymer_chromophore") and res.get("chrom_lower_atom") is not None)
                or (
                    prev_res.get("is_polymer_chromophore")
                    and prev_res.get("chrom_upper_atom") is not None
                )
            )
        )

        need_new_seg = False
        if (
            (cur_ter != prev_ter and not is_chrom_bridge)
            or orig_cid != prev_orig_chain
            or rclass != prev_class
        ):
            need_new_seg = True
        elif split_unmodeled_gaps and prev_res is not None:
            if rclass == "prot":
                if prev_res["norm_res_name"] == "NME" or res["norm_res_name"] == "ACE":
                    need_new_seg = True
                elif prev_res.get("is_polymer_chromophore") or res.get("is_polymer_chromophore"):
                    prev_c_name = (
                        prev_res["chrom_upper_atom"]
                        if (
                            prev_res.get("is_polymer_chromophore")
                            and prev_res.get("chrom_upper_atom")
                        )
                        else "C"
                    )
                    res_n_name = (
                        res["chrom_lower_atom"]
                        if (res.get("is_polymer_chromophore") and res.get("chrom_lower_atom"))
                        else "N"
                    )
                    c_xyz = _get_atom_xyz(prev_res, prev_c_name)
                    n_xyz = _get_atom_xyz(res, res_n_name)
                    linked = (
                        c_xyz is not None
                        and n_xyz is not None
                        and float(np.linalg.norm(c_xyz - n_xyz)) <= 1.9
                    )
                    if not linked:
                        need_new_seg = True
                        stats["chain_breaks_split"] += 1
                else:
                    c_xyz = _get_atom_xyz(prev_res, "C")
                    n_xyz = _get_atom_xyz(res, "N")
                    if c_xyz is not None and n_xyz is not None:
                        if float(np.linalg.norm(c_xyz - n_xyz)) > peptide_gap_cutoff_ang:
                            need_new_seg = True
                            stats["chain_breaks_split"] += 1
                    else:
                        ca1 = _get_atom_xyz(prev_res, "CA")
                        ca2 = _get_atom_xyz(res, "CA")
                        if (
                            ca1 is not None
                            and ca2 is not None
                            and float(np.linalg.norm(ca1 - ca2)) > 4.5
                        ):
                            need_new_seg = True
                            stats["chain_breaks_split"] += 1
            elif rclass == "nuc":
                o3_xyz = _get_atom_xyz(prev_res, "O3'")
                p_xyz = _get_atom_xyz(res, "P")
                if (
                    o3_xyz is not None
                    and p_xyz is not None
                    and float(np.linalg.norm(o3_xyz - p_xyz)) > nucleic_gap_cutoff_ang
                ):
                    need_new_seg = True
                    stats["chain_breaks_split"] += 1

        if need_new_seg and curr_segment and prev_class is not None:
            segments.append((prev_class, curr_segment))
            curr_segment = []

        curr_segment.append(res)
        prev_ter = cur_ter
        prev_orig_chain = orig_cid
        prev_class = rclass
        prev_res = res

    if curr_segment and prev_class is not None:
        segments.append((prev_class, curr_segment))

    # 6. Validate polymer segments: drop orphan ACE/NME caps, 1-residue stubs,
    #    stray OXT/OP3, and 5'-phosphates
    valid_segments: list[tuple[str, list[dict]]] = []
    for seg_class, seg_res_list in segments:
        if seg_class == "prot":
            while seg_res_list and seg_res_list[0]["norm_res_name"] == "NME":
                r0 = seg_res_list.pop(0)
                cid_disp = r0["chain_id"] if r0["chain_id"].strip() else "_"
                stats["single_res_stubs_dropped"].append(
                    f"{r0['res_name']}({cid_disp}:{r0['res_seq']})"
                )
            while seg_res_list and seg_res_list[-1]["norm_res_name"] == "ACE":
                r1 = seg_res_list.pop()
                cid_disp = r1["chain_id"] if r1["chain_id"].strip() else "_"
                stats["single_res_stubs_dropped"].append(
                    f"{r1['res_name']}({cid_disp}:{r1['res_seq']})"
                )

        if seg_class in ("prot", "nuc") and len(seg_res_list) < 2:
            for r0 in seg_res_list:
                cid_disp = r0["chain_id"] if r0["chain_id"].strip() else "_"
                stats["single_res_stubs_dropped"].append(
                    f"{r0['res_name']}({cid_disp}:{r0['res_seq']}{r0['i_code'].strip()})"
                )
            continue

        if seg_class == "prot":
            for r_int in seg_res_list[:-1]:
                r_int["atoms"] = [a for a in r_int["atoms"] if a["atom_strip"] != "OXT"]

        if seg_class == "nuc" and seg_res_list:
            first_nuc = seg_res_list[0]
            before_n = len(first_nuc["atoms"])
            first_nuc["atoms"] = [
                a for a in first_nuc["atoms"] if a["atom_strip"] not in FIVE_PRIME_PHOSPHATE_ATOMS
            ]
            if len(first_nuc["atoms"]) < before_n:
                stats["five_prime_phosphates_stripped"] += 1
            for r_rest in seg_res_list[1:]:
                r_rest["atoms"] = [
                    a for a in r_rest["atoms"] if a["atom_strip"] not in ("OP3", "O3P")
                ]

        valid_segments.append((seg_class, seg_res_list))

    return valid_segments


def _serialize_pdb_with_conect(
    valid_segments: list[tuple[str, list[dict]]],
    seqres_by_chain: dict[str, list[str]],
    conect_lines: list[str],
    chromophore_peptide_bonds: list[tuple[dict, dict]],
    *,
    split_unmodeled_gaps: bool,
    stats: dict,
) -> str:
    """Re-serialize cleaned segments into PDB text with clean serials, SEQRES, and safe CONECTs."""
    # 7. Re-serialize cleaned PDB lines with clean serials, element cols, and NO stale CRYST1
    out_lines = []
    old_to_new_serial: dict[str, int] = {}
    serial_class: dict[str, str] = {}
    ambiguous_old_serials: set[str] = set()
    new_serial = 0
    temp_chain_idx = 0

    # Consolidate water segments so TER-delimited waters do not exhaust the 62-chain pool
    merged_segments: list[tuple[str, list[dict]]] = []
    pooled_waters: list[dict] = []
    for seg_class, seg_res_list in valid_segments:
        if seg_class == "wat":
            pooled_waters.extend(seg_res_list)
        else:
            merged_segments.append((seg_class, seg_res_list))
    if pooled_waters:
        merged_segments.append(("wat", pooled_waters))

    preserve_seqres = (not split_unmodeled_gaps) and bool(seqres_by_chain)
    emitted_seqres_lines: list[str] = []
    emitted_seqres_orig_cids: set[str] = set()

    for seg_class, seg_res_list in merged_segments:
        if temp_chain_idx >= len(CHAIN_ID_POOL):
            raise RuntimeError("Exceeded maximum 62 PDB chain IDs during sanitization.")
        tcid = CHAIN_ID_POOL[temp_chain_idx]
        temp_chain_idx += 1
        is_poly = seg_class in ("prot", "nuc")

        if preserve_seqres and is_poly and seg_res_list:
            orig_cid = seg_res_list[0]["chain_id"]
            if orig_cid in seqres_by_chain and orig_cid not in emitted_seqres_orig_cids:
                emitted_seqres_orig_cids.add(orig_cid)
                for sline in seqres_by_chain[orig_cid]:
                    emitted_seqres_lines.append(sline[:11] + tcid + sline[12:])

        for local_idx, res in enumerate(seg_res_list, start=1):
            if local_idx > 1 and (local_idx - 1) % 9999 == 0:
                if temp_chain_idx >= len(CHAIN_ID_POOL):
                    raise RuntimeError("Exceeded maximum 62 PDB chain IDs during sanitization.")
                tcid = CHAIN_ID_POOL[temp_chain_idx]
                temp_chain_idx += 1
            orig_num_ok = (
                preserve_seqres
                and is_poly
                and bool(re.fullmatch(r"-?\d+", res["res_seq"]))
                and -999 <= int(res["res_seq"]) <= 9999
            )
            if orig_num_ok:
                res_num = int(res["res_seq"])
                icode_out = res["i_code"]
            else:
                res_num = ((local_idx - 1) % 9999) + 1
                icode_out = " "
            rname = res["norm_res_name"]

            disp_cid = res["chain_id"] if res["chain_id"].strip() else "_"
            orig_label = f"{disp_cid}:{res['res_seq']}{res['i_code'].strip()}"
            stats["orig_res_labels"][(tcid, str(res_num), icode_out.strip())] = (
                orig_label,
                res["res_name"],
            )
            stats["orig_res_labels"][(tcid, str(res_num))] = (orig_label, res["res_name"])

            rec_prefix = (
                "HETATM"
                if res.get("is_polymer_chromophore")
                else ("ATOM  " if is_poly else "HETATM")
            )
            for a in res["atoms"]:
                new_serial += 1
                serial_disp = ((new_serial - 1) % 99999) + 1
                a["new_serial"] = serial_disp
                old_s = a["serial_str"]
                if old_s:
                    if old_s in old_to_new_serial:
                        ambiguous_old_serials.add(old_s)
                    else:
                        old_to_new_serial[old_s] = serial_disp
                        serial_class[old_s] = seg_class

                x, y, z = a["xyz"]
                elem_col = f"{a['elem_sym']:>2s}"
                bfac_str = a["line"][60:66]
                try:
                    bfac = float(bfac_str)
                    if not math.isfinite(bfac):
                        bfac = 0.0
                except ValueError:
                    bfac = 0.0
                bfac = max(-99.99, min(999.99, bfac))

                new_line = (
                    f"{rec_prefix}"
                    f"{serial_disp:5d} "
                    f"{a['atom_name']}"
                    f" "
                    f"{rname[:3]:>3s} "
                    f"{tcid:1s}"
                    f"{res_num:4d}{icode_out:1s}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}"
                    f"  1.00{bfac:6.2f}          "
                    f"{elem_col}\n"
                )
                out_lines.append(new_line)

        if is_poly:
            out_lines.append("TER\n")

    # 8. Rewrite CONECT records safely (skip metal/water/deleted/ambiguous/self links)
    if new_serial <= 99999:
        emitted_conect_pairs: set[tuple[int, int]] = set()
        for cline in conect_lines:
            serials = _parse_conect_serials(cline)
            if len(serials) < 2:
                continue
            s0 = serials[0]
            if s0 in ambiguous_old_serials or s0 not in old_to_new_serial:
                continue
            c0 = serial_class.get(s0, "")
            if c0 in ("met", "ion", "wat"):
                stats["metal_conects_stripped"] += 1
                continue
            kept_partners = []
            for sp in serials[1:]:
                if sp == s0 or sp in ambiguous_old_serials or sp not in old_to_new_serial:
                    continue
                cp = serial_class.get(sp, "")
                if cp in ("met", "ion", "wat"):
                    stats["metal_conects_stripped"] += 1
                    continue
                kept_partners.append(old_to_new_serial[sp])
            if kept_partners:
                new_s0 = old_to_new_serial[s0]
                for p in kept_partners[:4]:
                    emitted_conect_pairs.add((min(new_s0, p), max(new_s0, p)))
                partner_str = "".join(f"{p:5d}" for p in kept_partners[:4])
                out_lines.append(f"CONECT{new_s0:5d}{partner_str}\n")

        # Ensure explicit CONECT links for detected inline chromophore peptide bonds
        for a_u, a_v in chromophore_peptide_bonds:
            s_u = a_u.get("new_serial")
            s_v = a_v.get("new_serial")
            if s_u is None or s_v is None:
                continue
            pair_key = (min(s_u, s_v), max(s_u, s_v))
            if pair_key not in emitted_conect_pairs:
                emitted_conect_pairs.add(pair_key)
                out_lines.append(f"CONECT{s_u:5d}{s_v:5d}\n")
                out_lines.append(f"CONECT{s_v:5d}{s_u:5d}\n")
    elif conect_lines or chromophore_peptide_bonds:
        stats["conect_overflow_skipped"] = True
        stats["chromophore_conect_overflow"] = bool(chromophore_peptide_bonds)
    out_lines.append("END\n")
    return "".join(emitted_seqres_lines + out_lines)


def sanitize_raw_pdb(
    input_pdb: str,
    target_model: int = 1,
    strip_buffers: bool = True,
    strip_waters: bool = True,
    strip_glycans: bool = False,
    replace_nonstandard: bool = True,
    keep_het: set[str] | None = None,
    split_unmodeled_gaps: bool = True,
    peptide_gap_cutoff_ang: float = 2.5,
    nucleic_gap_cutoff_ang: float = 2.8,
) -> tuple[str, dict]:
    """
    Pre-clean raw PDB/mmCIF text before PDBFixer:
      1. Supports .pdb, .pdb.gz, .cif, .mmcif, .cif.gz.
      2. Selects target MODEL (default 1) from multi-model files.
      3. Respects TER boundaries and keeps blank chain IDs distinct from 'A'.
      4. Resolves alternate locations (AltLoc) by highest mean occupancy (tie-break: 'A').
      5. Strips crystallization buffers, dummy/zero-occ/NaN atoms, optional waters & glycans.
      6. Normalizes CHARMM/Amber/GROMACS/old-PDB residue & atom names and missing elements.
      7. Splits unmodeled polymer gaps with TER, drops 1-res stubs & orphan ACE/NME caps,
         strips 5'-terminal nucleic phosphates and stray internal OXT/OP3.
      8. Deduplicates ligand atom names and rewrites safe CONECT records
         (stripping metal/water links).
    """
    keep_het = {
        RESNAME_NORMALIZATION.get(h.strip().upper(), h.strip().upper()) for h in (keep_het or set())
    }
    stats = {
        "models_seen": 0,
        "altloc_residues_resolved": 0,
        "buffer_residues_stripped": [],
        "glycans_stripped": [],
        "waters_stripped_early": 0,
        "zero_occ_atoms_stripped": 0,
        "nan_atoms_stripped": 0,
        "chain_breaks_split": 0,
        "single_res_stubs_dropped": [],
        "five_prime_phosphates_stripped": 0,
        "metal_conects_stripped": 0,
        "ligand_atom_names_deduped": 0,
        "conect_overflow_skipped": False,
        "chromophore_conect_overflow": False,
        "orig_res_labels": {},
    }

    raw_lines, is_cif = _read_input_as_pdb_lines(input_pdb, target_model=target_model)

    seqres_by_chain: dict[str, list[str]] = {}
    for line in raw_lines:
        if line.startswith("SEQRES") and len(line) >= 12:
            seqres_by_chain.setdefault(line[11:12], []).append(
                line if line.endswith("\n") else line + "\n"
            )
    stats["seqres_count"] = sum(len(v) for v in seqres_by_chain.values())

    raw_atom_records, conect_lines, any_positive_occ, microhet_sites = _extract_model_records(
        raw_lines, target_model, input_pdb=input_pdb, is_cif=is_cif, stats=stats
    )
    cleaned_residues = _group_and_filter_residues(
        raw_atom_records,
        any_positive_occ,
        microhet_sites,
        strip_buffers=strip_buffers,
        strip_waters=strip_waters,
        strip_glycans=strip_glycans,
        replace_nonstandard=replace_nonstandard,
        keep_het=keep_het,
        stats=stats,
    )
    chromophore_peptide_bonds = _detect_polymer_chromophores(cleaned_residues, stats)
    valid_segments = _segment_chains(
        cleaned_residues,
        split_unmodeled_gaps=split_unmodeled_gaps,
        peptide_gap_cutoff_ang=peptide_gap_cutoff_ang,
        nucleic_gap_cutoff_ang=nucleic_gap_cutoff_ang,
        stats=stats,
    )
    pdb_text = _serialize_pdb_with_conect(
        valid_segments,
        seqres_by_chain,
        conect_lines,
        chromophore_peptide_bonds,
        split_unmodeled_gaps=split_unmodeled_gaps,
        stats=stats,
    )
    return pdb_text, stats


def standardize_solute_topology(
    modeller: app.Modeller,
    orig_res_labels: dict[tuple[str, ...], tuple[str, str]],
    renumber_mode: str = "per-chain",
    keep_het: set[str] | None = None,
    strip_heterogens: bool = False,
    log_out: dict | None = None,
    repaired_atom_keys: set[tuple[int, str, str, str]] | None = None,
) -> tuple[app.Modeller, int, int, list[tuple[str, str, str]]]:
    """
    Order solute chains deterministically, rename chains sequentially from 'A',
    and renumber residues cleanly:
      1. Protein chains       -> A, B, ...
      2. Nucleic acid chains  -> next letters
      3. Standalone ligands   -> next letters (one unique chain ID per ligand molecule)
      4. Structural metals    -> next letter (grouped into one metal chain)
    """
    if renumber_mode not in ("per-chain", "continuous", "keep"):
        raise ValueError(
            f"Invalid renumber_mode={renumber_mode!r}; expected 'per-chain', 'continuous', or 'keep'."
        )
    keep_het = {
        RESNAME_NORMALIZATION.get(h.strip().upper(), h.strip().upper()) for h in (keep_het or set())
    }
    old_top = modeller.topology
    old_pos_nm = [
        np.array([p.x, p.y, p.z], dtype=np.float64)
        for p in modeller.positions.value_in_unit(unit.nanometers)
    ]

    protein_groups: list[list[app.Residue]] = []
    nucleic_groups: list[list[app.Residue]] = []
    ligand_groups: list[list[app.Residue]] = []
    metal_residues: list[app.Residue] = []
    stripped_heterogen_names: set[str] = set()
    kept_water_residues: list[app.Residue] = []

    bonded_res_pairs: set[tuple[int, int]] = set()
    polymer_chromophore_res_indices: set[int] = set()
    for a1, a2 in old_top.bonds():
        r1, r2 = a1.residue, a2.residue
        if r1.index != r2.index:
            bonded_res_pairs.add((r1.index, r2.index))
            bonded_res_pairs.add((r2.index, r1.index))
            if r1.chain == r2.chain:
                n1, n2 = r1.name.strip().upper(), r2.name.strip().upper()
                prot_like = PROTEIN_RESIDUES | NATIVE_PTM_RESIDUES | CHROMOPHORE_RESIDUES
                if n1 in prot_like and n2 not in STANDARD_RESIDUES and n2 not in GLYCAN_RESIDUES:
                    polymer_chromophore_res_indices.add(r2.index)
                if n2 in prot_like and n1 not in STANDARD_RESIDUES and n1 not in GLYCAN_RESIDUES:
                    polymer_chromophore_res_indices.add(r1.index)

    for chain in old_top.chains():
        curr_prot: list[app.Residue] = []
        curr_nuc: list[app.Residue] = []

        for res in chain.residues():
            rname = res.name.strip().upper()
            if rname in WATER_RESIDUES:
                kept_water_residues.append(res)
                continue
            if rname in METAL_RESIDUES:
                metal_residues.append(res)
                continue
            if rname in BULK_ION_RESIDUES:
                if rname in keep_het:
                    metal_residues.append(res)
                continue

            is_prot = (rname in PROTEIN_RESIDUES) or (res.index in polymer_chromophore_res_indices)
            is_nuc = rname in NUCLEIC_RESIDUES

            if is_prot:
                if curr_nuc:
                    nucleic_groups.append(curr_nuc)
                    curr_nuc = []
                if curr_prot and (curr_prot[-1].index, res.index) not in bonded_res_pairs:
                    c_prev = [a.index for a in curr_prot[-1].atoms() if a.name == "C"]
                    n_curr = [a.index for a in res.atoms() if a.name == "N"]
                    if (
                        c_prev
                        and n_curr
                        and float(np.linalg.norm(old_pos_nm[c_prev[0]] - old_pos_nm[n_curr[0]]))
                        > 0.25
                    ):
                        protein_groups.append(curr_prot)
                        curr_prot = []
                curr_prot.append(res)
            elif is_nuc:
                if curr_prot:
                    protein_groups.append(curr_prot)
                    curr_prot = []
                if curr_nuc:
                    o3_prev = [a.index for a in curr_nuc[-1].atoms() if a.name == "O3'"]
                    p_curr = [a.index for a in res.atoms() if a.name == "P"]
                    if (
                        o3_prev
                        and p_curr
                        and float(np.linalg.norm(old_pos_nm[o3_prev[0]] - old_pos_nm[p_curr[0]]))
                        > 0.28
                    ):
                        nucleic_groups.append(curr_nuc)
                        curr_nuc = []
                curr_nuc.append(res)
            else:
                if curr_prot:
                    protein_groups.append(curr_prot)
                    curr_prot = []
                if curr_nuc:
                    nucleic_groups.append(curr_nuc)
                    curr_nuc = []
                if strip_heterogens and rname not in keep_het:
                    stripped_heterogen_names.add(rname)
                else:
                    ligand_groups.append([res])

        if curr_prot:
            protein_groups.append(curr_prot)
        if curr_nuc:
            nucleic_groups.append(curr_nuc)

    if stripped_heterogen_names:
        het_str = ", ".join(sorted(stripped_heterogen_names))
        if log_out is not None:
            log_out.setdefault("cleaned_parts", []).append(f"heterogens={het_str}")
    ordered_groups: list[tuple[str, list[app.Residue]]] = []
    for g in protein_groups:
        ordered_groups.append(("Protein", g))
    for g in nucleic_groups:
        ordered_groups.append(("Nucleic", g))
    for g in ligand_groups:
        ordered_groups.append(("Ligand", g))
    if metal_residues:
        ordered_groups.append(("Metal", metal_residues))

    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(None)
    new_pos_nm = []
    old_to_new_atom = {}
    mapping_entries: list[tuple[str, str, str]] = []

    chain_pool_idx = 0
    global_res_counter = 0

    for category, res_list in ordered_groups:
        if chain_pool_idx >= len(CHAIN_ID_POOL):
            raise RuntimeError(
                "Exceeded 62 1-character PDB chain IDs "
                f"({len(ordered_groups)} solute chains/ligands)."
            )
        new_cid = CHAIN_ID_POOL[chain_pool_idx]
        chain_pool_idx += 1
        new_chain = new_top.addChain(new_cid)

        first_orig = orig_res_labels.get(
            (res_list[0].chain.id, str(res_list[0].id), res_list[0].insertionCode.strip()),
            orig_res_labels.get(
                (res_list[0].chain.id, str(res_list[0].id)),
                (
                    f"{res_list[0].chain.id}:{res_list[0].id}{res_list[0].insertionCode.strip()}",
                    res_list[0].name,
                ),
            ),
        )[0]
        last_orig = orig_res_labels.get(
            (res_list[-1].chain.id, str(res_list[-1].id), res_list[-1].insertionCode.strip()),
            orig_res_labels.get(
                (res_list[-1].chain.id, str(res_list[-1].id)),
                (
                    f"{res_list[-1].chain.id}:{res_list[-1].id}{res_list[-1].insertionCode.strip()}",
                    res_list[-1].name,
                ),
            ),
        )[0]

        first_new_id = None
        last_new_id = None

        used_res_ids: set[tuple[str, str]] = set()
        next_fallback_id = 1

        for local_idx, res in enumerate(res_list, start=1):
            global_res_counter += 1
            new_icode = ""
            if renumber_mode == "continuous":
                new_res_id = str(((global_res_counter - 1) % 9999) + 1)
            elif renumber_mode == "keep" and category != "Metal":
                orig_lbl = orig_res_labels.get(
                    (res.chain.id, str(res.id), res.insertionCode.strip()),
                    orig_res_labels.get(
                        (res.chain.id, str(res.id)),
                        (f"{res.chain.id}:{res.id}{res.insertionCode.strip()}", res.name),
                    ),
                )[0]
                raw_part = orig_lbl.split(":", 1)[-1]
                raw_num = raw_part.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
                new_icode = raw_part[len(raw_num) :][:1]
                if re.fullmatch(r"-?\d+", raw_num) and -999 <= int(raw_num) <= 9999:
                    new_res_id = raw_num
                else:
                    new_res_id = str(local_idx)
                    new_icode = ""
            else:
                new_res_id = str(local_idx)

            if (new_res_id, new_icode) in used_res_ids:
                while (str(next_fallback_id), "") in used_res_ids:
                    next_fallback_id += 1
                new_res_id = str(next_fallback_id)
                new_icode = ""
                next_fallback_id += 1
            used_res_ids.add((new_res_id, new_icode))

            if first_new_id is None:
                first_new_id = f"{new_res_id}{new_icode}"
            last_new_id = f"{new_res_id}{new_icode}"

            new_res = new_top.addResidue(res.name.strip().upper(), new_chain, new_res_id, new_icode)
            for atom in res.atoms():
                new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                old_to_new_atom[atom] = new_atom
                new_pos_nm.append(old_pos_nm[atom.index])

        res_names_preview = ",".join(sorted({r.name.strip() for r in res_list}))
        extra_tag = f" ({res_names_preview})" if category in ("Ligand", "Metal") else ""
        left_col = f"Chain {new_cid} ({category:<7s}, {len(res_list):4d} res){extra_tag}"
        orig_span = first_orig if len(res_list) == 1 else f"{first_orig}..{last_orig}"
        new_span = (
            f"{new_cid}:{first_new_id}"
            if len(res_list) == 1
            else f"{new_cid}:{first_new_id}..{last_new_id}"
        )
        mapping_entries.append((left_col, f"original {orig_span}", new_span))

    if kept_water_residues:
        wat_chain = new_top.addChain("_")
        for local_idx, res in enumerate(kept_water_residues, start=1):
            new_res = new_top.addResidue("HOH", wat_chain, str(local_idx), "")
            for atom in res.atoms():
                new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                old_to_new_atom[atom] = new_atom
                new_pos_nm.append(old_pos_nm[atom.index])

    for a1, a2 in old_top.bonds():
        if a1 in old_to_new_atom and a2 in old_to_new_atom:
            na1, na2 = old_to_new_atom[a1], old_to_new_atom[a2]
            if na1.residue.chain != na2.residue.chain and {na1.name, na2.name} in (
                {"C", "N"},
                {"O3'", "P"},
            ):
                continue
            new_top.addBond(na1, na2)

    if log_out is not None:
        repaired_std_keys: set[tuple[str, str, str, str]] = set()
        if repaired_atom_keys:
            for old_a, new_a in old_to_new_atom.items():
                old_key = (
                    old_a.residue.chain.index,
                    str(old_a.residue.id).strip(),
                    old_a.residue.insertionCode.strip(),
                    old_a.name.strip(),
                )
                if old_key in repaired_atom_keys:
                    repaired_std_keys.add(
                        (
                            new_a.residue.chain.id,
                            str(new_a.residue.id).strip(),
                            new_a.residue.insertionCode.strip(),
                            new_a.name.strip(),
                        )
                    )
        log_out["repaired_heavy_atoms"] = repaired_std_keys

    quant_pos = [
        mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_pos_nm
    ] * unit.nanometers
    return app.Modeller(new_top, quant_pos), chain_pool_idx, global_res_counter, mapping_entries


def consolidate_and_renumber_waters(
    modeller: app.Modeller,
    water_chain_id: str,
    renumber_mode: str = "per-chain",
    start_global_res_num: int = 0,
) -> tuple[app.Modeller, int, list[tuple[str, int, str]]]:
    """
    Consolidate all retained waters into clean sequential water chain(s) at the end
    of the topology (automatically spilling into a new chain ID every 9,999 waters
    so PyRosetta never encounters duplicate residue numbers within one chain).
    """
    old_top = modeller.topology
    old_pos_nm = [
        np.array([p.x, p.y, p.z], dtype=np.float64)
        for p in modeller.positions.value_in_unit(unit.nanometers)
    ]

    new_top = app.Topology()
    new_top.setPeriodicBoxVectors(None)
    new_pos_nm = []
    old_to_new_atom = {}
    water_residues = []
    used_cids = set()

    for chain in old_top.chains():
        non_wat = [r for r in chain.residues() if r.name.strip().upper() not in WATER_RESIDUES]
        wat = [r for r in chain.residues() if r.name.strip().upper() in WATER_RESIDUES]
        water_residues.extend(wat)

        if not non_wat:
            continue

        used_cids.add(chain.id)
        new_chain = new_top.addChain(chain.id)
        for res in non_wat:
            new_res = new_top.addResidue(res.name, new_chain, res.id, res.insertionCode)
            for atom in res.atoms():
                new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                old_to_new_atom[atom] = new_atom
                new_pos_nm.append(old_pos_nm[atom.index])

    def _pick_free_cid(preferred: str | None = None) -> str:
        if preferred and preferred not in used_cids:
            used_cids.add(preferred)
            return preferred
        for cand in CHAIN_ID_POOL:
            if cand not in used_cids:
                used_cids.add(cand)
                return cand
        raise RuntimeError("Ran out of 1-character PDB chain IDs (62 max).")

    water_chain_summaries: list[tuple[str, int, str]] = []
    if water_residues:
        idx_cursor = 0
        chunk_idx = 0
        global_offset = start_global_res_num
        while idx_cursor < len(water_residues):
            use_continuous = renumber_mode == "continuous" and global_offset < 9999
            max_in_chain = (9999 - global_offset) if use_continuous else 9999
            chunk = water_residues[idx_cursor : idx_cursor + max_in_chain]
            cid = _pick_free_cid(water_chain_id if chunk_idx == 0 else None)
            wat_chain = new_top.addChain(cid)

            first_id = None
            last_id = None
            for local_i, res in enumerate(chunk, start=1):
                res_num = (global_offset + local_i) if use_continuous else local_i
                res_id = str(res_num)
                if first_id is None:
                    first_id = res_id
                last_id = res_id

                new_res = new_top.addResidue("HOH", wat_chain, res_id, "")
                for atom in res.atoms():
                    new_atom = new_top.addAtom(atom.name, atom.element, new_res)
                    old_to_new_atom[atom] = new_atom
                    new_pos_nm.append(old_pos_nm[atom.index])

            global_offset += len(chunk)
            idx_cursor += len(chunk)
            chunk_idx += 1
            water_chain_summaries.append((cid, len(chunk), f"{cid}:{first_id}..{last_id}"))

    for a1, a2 in old_top.bonds():
        if a1 in old_to_new_atom and a2 in old_to_new_atom:
            new_top.addBond(old_to_new_atom[a1], old_to_new_atom[a2])

    quant_pos = [
        mm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in new_pos_nm
    ] * unit.nanometers
    return app.Modeller(new_top, quant_pos), len(water_residues), water_chain_summaries


def prepare_cleaned_solute(
    input_pdb: str,
    target_model: int = 1,
    strip_buffers: bool = True,
    strip_waters: bool = True,
    strip_glycans: bool = False,
    strip_heterogens: bool = False,
    replace_nonstandard: bool = True,
    keep_het: set[str] | None = None,
    max_loop_length: int = 0,
    add_h: bool = True,
    renumber_mode: str = "per-chain",
    verbose: bool = True,
    log_out: dict | None = None,
) -> tuple[app.Modeller, int, int, list[tuple[str, str, str]]]:
    """
    Full PDB/mmCIF cleanup pipeline before ligand parameterization & solvation:
      1. Sanitize raw PDB/mmCIF text.
      2. Patch non-standard residues, optional short loops, and missing heavy atoms via PDBFixer.
      3. Strip pre-existing polymer hydrogens if re-protonating at pH 7.4.
      4. Standardize solute chain order, chain IDs, and residue numbering.
    """
    cleaned_parts: list[str] = []
    repaired_parts: list[str] = []
    warnings: list[str] = []

    keep_het = {
        RESNAME_NORMALIZATION.get(h.strip().upper(), h.strip().upper()) for h in (keep_het or set())
    }
    cleaned_pdb_str, clean_stats = sanitize_raw_pdb(
        input_pdb=input_pdb,
        target_model=target_model,
        strip_buffers=strip_buffers,
        strip_waters=strip_waters,
        strip_glycans=strip_glycans,
        replace_nonstandard=replace_nonstandard,
        keep_het=keep_het,
        split_unmodeled_gaps=(max_loop_length <= 0),
    )

    if clean_stats["models_seen"] > 1:
        cleaned_parts.append(f"model {target_model}/{clean_stats['models_seen']}")
    if clean_stats["altloc_residues_resolved"] > 0:
        cleaned_parts.append(f"{clean_stats['altloc_residues_resolved']} AltLoc")
    if clean_stats["buffer_residues_stripped"]:
        cleaned_parts.append(pluralize(len(clean_stats["buffer_residues_stripped"]), "buffer"))
    if clean_stats["glycans_stripped"]:
        cleaned_parts.append(pluralize(len(clean_stats["glycans_stripped"]), "glycan"))
    if clean_stats["waters_stripped_early"] > 0:
        cleaned_parts.append(pluralize(clean_stats["waters_stripped_early"], "crystal water"))
    if clean_stats["zero_occ_atoms_stripped"] > 0:
        cleaned_parts.append(
            pluralize(clean_stats["zero_occ_atoms_stripped"], "zero-occupancy atom")
        )
    if clean_stats["nan_atoms_stripped"] > 0:
        cleaned_parts.append(pluralize(clean_stats["nan_atoms_stripped"], "NaN atom"))
    if clean_stats["chain_breaks_split"] > 0:
        cleaned_parts.append(f"{pluralize(clean_stats['chain_breaks_split'], 'gap')} split")
    if clean_stats["single_res_stubs_dropped"]:
        cleaned_parts.append(
            f"{pluralize(len(clean_stats['single_res_stubs_dropped']), 'stub')} dropped"
        )
    if clean_stats["five_prime_phosphates_stripped"] > 0:
        cleaned_parts.append(f"{clean_stats['five_prime_phosphates_stripped']} 5'-P stripped")
    if clean_stats["ligand_atom_names_deduped"] > 0:
        cleaned_parts.append(
            f"{pluralize(clean_stats['ligand_atom_names_deduped'], 'ligand name')} deduplicated"
        )
    if clean_stats["metal_conects_stripped"] > 0:
        cleaned_parts.append(
            pluralize(clean_stats["metal_conects_stripped"], "metal CONECT record")
        )
    if clean_stats.get("conect_overflow_skipped"):
        extra_msg = (
            " (including inline chromophore peptide links!)"
            if clean_stats.get("chromophore_conect_overflow")
            else ""
        )
        warn_msg = f"Solute exceeded 99,999 PDB atom serials; skipped CONECT emission{extra_msg}"
        warnings.append(warn_msg)
        if verbose:
            print_warn(warn_msg)
    if clean_stats.get("polymer_chromophores"):
        repaired_parts.append(f"chrom {', '.join(clean_stats['polymer_chromophores'])}")
    if clean_stats.get("inline_ptms"):
        repaired_parts.append(f"PTMs {', '.join(clean_stats['inline_ptms'])}")
    if max_loop_length > 0 and clean_stats.get("seqres_count", 0) == 0:
        warn_msg = (
            "--max-loop-length > 0 requested, but input contains no SEQRES records "
            "(PDBFixer cannot rebuild missing loops without sequence metadata)"
        )
        warnings.append(warn_msg)
        if verbose:
            print_warn(warn_msg)

    fixer = PDBFixer(pdbfile=io.StringIO(cleaned_pdb_str))
    if replace_nonstandard:
        fixer.findNonstandardResidues()
        protected_poly = (
            clean_stats.get("polymer_chromophore_names", set())
            | clean_stats.get("inline_ptm_names", set())
            | CHROMOPHORE_RESIDUES
            | NATIVE_PTM_RESIDUES
            | (keep_het or set())
        )
        if fixer.nonstandardResidues:
            fixer.nonstandardResidues = [
                (r, rep)
                for r, rep in fixer.nonstandardResidues
                if r.name.strip().upper() not in protected_poly
            ]
        if fixer.nonstandardResidues:
            replaced = [f"{r.name}->{rep}" for r, rep in fixer.nonstandardResidues]
            fixer.replaceNonstandardResidues()
            repaired_parts.append(f"nonstd {','.join(replaced)}")

    fixer.findMissingResidues()
    if max_loop_length > 0 and fixer.missingResidues:
        chain_lengths = {i: len(list(c.residues())) for i, c in enumerate(fixer.topology.chains())}
        kept_loops = {
            (c_idx, r_idx): res_names
            for (c_idx, r_idx), res_names in fixer.missingResidues.items()
            if 0 < r_idx < chain_lengths.get(c_idx, 0) and len(res_names) <= max_loop_length
        }
        fixer.missingResidues = kept_loops
        if kept_loops:
            repaired_parts.append(f"{len(kept_loops)} loops rebuilt")
    else:
        fixer.missingResidues = {}

    def _atom_topo_key(atom: app.Atom) -> tuple[int, str, str, str]:
        res = atom.residue
        return (res.chain.index, str(res.id).strip(), res.insertionCode.strip(), atom.name.strip())

    pre_heavy_keys = {
        _atom_topo_key(a) for a in fixer.topology.atoms() if a.element != app.element.hydrogen
    }
    fixer.findMissingAtoms()
    n_missing_heavy = sum(len(atoms) for atoms in fixer.missingAtoms.values()) + sum(
        len(atoms) for atoms in fixer.missingTerminals.values()
    )
    fixer.addMissingAtoms()
    repaired_heavy_keys: set[tuple[int, str, str, str]] = {
        _atom_topo_key(a)
        for a in fixer.topology.atoms()
        if a.element != app.element.hydrogen and _atom_topo_key(a) not in pre_heavy_keys
    }
    if n_missing_heavy > 0:
        repaired_parts.append(f"{n_missing_heavy} heavy/term atoms")

    if max_loop_length > 0:
        raw_pos_nm = fixer.positions.value_in_unit(unit.nanometers)
        pos_nm_chk = np.array([[p.x, p.y, p.z] for p in raw_pos_nm], dtype=np.float64)
        split_before_res_indices: set[int] = set()
        split_nuc_first_indices: set[int] = set()
        prot_check = (
            PROTEIN_RESIDUES
            | NATIVE_PTM_RESIDUES
            | CHROMOPHORE_RESIDUES
            | clean_stats.get("polymer_chromophore_names", set())
        )
        for chain in fixer.topology.chains():
            prev_r = None
            for r in chain.residues():
                if prev_r is not None:
                    r_name = r.name.strip().upper()
                    p_name = prev_r.name.strip().upper()
                    if r_name in prot_check and p_name in prot_check:
                        c_idx = [a.index for a in prev_r.atoms() if a.name == "C"] or [
                            a.index for a in prev_r.atoms() if a.name == "C3"
                        ]
                        n_idx = [a.index for a in r.atoms() if a.name == "N"] or [
                            a.index for a in r.atoms() if a.name == "N1"
                        ]
                        if (
                            c_idx
                            and n_idx
                            and float(np.linalg.norm(pos_nm_chk[c_idx[0]] - pos_nm_chk[n_idx[0]]))
                            > 0.25
                        ):
                            split_before_res_indices.add(r.index)
                    elif r_name in NUCLEIC_RESIDUES and p_name in NUCLEIC_RESIDUES:
                        o3_idx = [a.index for a in prev_r.atoms() if a.name == "O3'"]
                        p_idx = [a.index for a in r.atoms() if a.name == "P"]
                        if (
                            o3_idx
                            and p_idx
                            and float(np.linalg.norm(pos_nm_chk[o3_idx[0]] - pos_nm_chk[p_idx[0]]))
                            > 0.28
                        ):
                            split_before_res_indices.add(r.index)
                            split_nuc_first_indices.add(r.index)
                prev_r = r

        if split_before_res_indices:
            split_top = app.Topology()
            split_pos = []
            old_to_new = {}
            dropped_split_stubs: list[str] = []
            for chain in fixer.topology.chains():
                sub_segs: list[list[app.Residue]] = []
                cur_seg: list[app.Residue] = []
                for r in chain.residues():
                    if r.index in split_before_res_indices and cur_seg:
                        sub_segs.append(cur_seg)
                        cur_seg = []
                    cur_seg.append(r)
                if cur_seg:
                    sub_segs.append(cur_seg)

                for seg in sub_segs:
                    seg_names = [r.name.strip().upper() for r in seg]
                    is_prot_seg = any(n in prot_check for n in seg_names)
                    is_nuc_seg = any(n in NUCLEIC_RESIDUES for n in seg_names)
                    if is_prot_seg:
                        while seg and seg[0].name.strip().upper() == "NME":
                            r0 = seg.pop(0)
                            dropped_split_stubs.append(f"{r0.name}({chain.id}:{r0.id})")
                        while seg and seg[-1].name.strip().upper() == "ACE":
                            r1 = seg.pop()
                            dropped_split_stubs.append(f"{r1.name}({chain.id}:{r1.id})")
                    if (is_prot_seg or is_nuc_seg) and len(seg) < 2:
                        for r0 in seg:
                            dropped_split_stubs.append(f"{r0.name}({chain.id}:{r0.id})")
                        continue
                    cur_chain = split_top.addChain(chain.id)
                    for r in seg:
                        nr = split_top.addResidue(r.name, cur_chain, r.id, r.insertionCode)
                        for a in r.atoms():
                            if (
                                r.index in split_nuc_first_indices
                                and a.name.strip().upper() in FIVE_PRIME_PHOSPHATE_ATOMS
                            ):
                                continue
                            na = split_top.addAtom(a.name, a.element, nr)
                            old_to_new[a] = na
                            p = raw_pos_nm[a.index]
                            split_pos.append(mm.Vec3(float(p.x), float(p.y), float(p.z)))
            if dropped_split_stubs:
                cleaned_parts.append(f"{len(dropped_split_stubs)} post-split stubs")
            for a1, a2 in fixer.topology.bonds():
                if a1 in old_to_new and a2 in old_to_new:
                    na1, na2 = old_to_new[a1], old_to_new[a2]
                    if na1.residue.chain != na2.residue.chain and {na1.name, na2.name} in (
                        {"C", "N"},
                        {"O3'", "P"},
                    ):
                        continue
                    split_top.addBond(na1, na2)

            repaired_split_keys = {
                _atom_topo_key(na)
                for old_a, na in old_to_new.items()
                if _atom_topo_key(old_a) in repaired_heavy_keys
            }
            pre_pass2_heavy_keys = {
                _atom_topo_key(a) for a in split_top.atoms() if a.element != app.element.hydrogen
            }
            split_buf = io.StringIO()
            app.PDBFile.writeFile(split_top, split_pos * unit.nanometers, split_buf, keepIds=True)
            fixer = PDBFixer(pdbfile=io.StringIO(split_buf.getvalue()))
            fixer.missingResidues = {}
            fixer.findMissingAtoms()
            n_term_patched = sum(len(v) for v in fixer.missingTerminals.values())
            fixer.addMissingAtoms()
            repaired_heavy_keys = {
                k
                for a in fixer.topology.atoms()
                if a.element != app.element.hydrogen
                and (
                    (k := _atom_topo_key(a)) in repaired_split_keys or k not in pre_pass2_heavy_keys
                )
            }
            cleaned_parts.append(f"{len(split_before_res_indices)} unbuilt breaks split")
            if n_term_patched > 0:
                repaired_parts.append(f"{n_term_patched} term atoms")

    modeller = app.Modeller(fixer.topology, fixer.positions)
    if add_h:
        input_hs = [
            atom
            for atom in modeller.topology.atoms()
            if atom.element == app.element.hydrogen
            and atom.residue.name.strip().upper() in (PROTEIN_RESIDUES | NUCLEIC_RESIDUES)
        ]
        if input_hs:
            modeller.delete(input_hs)
            repaired_parts.append(f"{len(input_hs)} H stripped")

    if log_out is not None:
        log_out["cleaned_parts"] = cleaned_parts
        log_out["repaired_parts"] = repaired_parts
        log_out["warnings"] = warnings
        log_out["buffer_residues_stripped"] = clean_stats["buffer_residues_stripped"]
        log_out["glycans_stripped"] = clean_stats["glycans_stripped"]

    return standardize_solute_topology(
        modeller=modeller,
        orig_res_labels=clean_stats["orig_res_labels"],
        renumber_mode=renumber_mode,
        keep_het=keep_het,
        strip_heterogens=strip_heterogens,
        log_out=log_out,
        repaired_atom_keys=repaired_heavy_keys,
    )
