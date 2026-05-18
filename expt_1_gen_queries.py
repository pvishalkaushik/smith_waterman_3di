import os
import json
import numpy as np
from Bio.PDB import PDBParser, NeighborSearch, is_aa
import mini3di

# -----------------------------
# INIT
# -----------------------------
parser = PDBParser(QUIET=True)
encoder = mini3di.Encoder()

CUTOFF = 8.0
WINDOW = 5


# -----------------------------
# SAFE CONVERSION
# -----------------------------
def to_py(x):
    """Convert numpy / weird types into JSON-safe Python types."""
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# -----------------------------
# STEP 1: find ATP pocket residues
# -----------------------------
def get_atp_pocket_residues(structure, ligand="ATP", cutoff=8.0):
    atoms = list(structure.get_atoms())
    ns = NeighborSearch(atoms)

    ligand_atoms = [
        a for a in atoms
        if a.get_parent().resname.strip() == ligand
    ]

    pocket = set()

    for latom in ligand_atoms:
        neighbors = ns.search(latom.coord, cutoff)
        for atom in neighbors:
            res = atom.get_parent()
            if is_aa(res, standard=True):
                pocket.add(res)

    return pocket


# -----------------------------
# STEP 2: build ordered chain mapping
# -----------------------------
def get_chain_residues(chain):
    residues = [
        r for r in chain.get_residues()
        if is_aa(r, standard=True)
    ]
    residues.sort(key=lambda r: r.id[1])  # sequence order
    return residues


def build_index(residues):
    res_to_idx = {res: i for i, res in enumerate(residues)}
    return res_to_idx


# -----------------------------
# STEP 3: encode chain to 3Di
# -----------------------------
def encode_chain(chain):
    states = encoder.encode_chain(chain)

    residues = get_chain_residues(chain)

    # align safety check
    if len(states) != len(residues):
        min_len = min(len(states), len(residues))
        states = states[:min_len]
        residues = residues[:min_len]

    return residues, list(states)


# -----------------------------
# STEP 4: extract ±WINDOW fragments
# -----------------------------
def extract_windows(residues, states, pocket_set, res_to_idx):
    pocket_indices = []

    for r in pocket_set:
        if r in res_to_idx:
            pocket_indices.append(res_to_idx[r])

    pocket_indices = sorted(set(pocket_indices))

    windows = []

    for idx in pocket_indices:
        start = max(0, idx - WINDOW)
        end = min(len(states), idx + WINDOW + 1)

        frag = states[start:end]

        windows.append((start, end, frag))

    return windows


# -----------------------------
# STEP 5: merge overlapping windows
# -----------------------------
def merge_windows(windows):
    if not windows:
        return []

    windows.sort(key=lambda x: x[0])

    merged = []
    cur_s, cur_e, cur_seq = windows[0]

    for s, e, seq in windows[1:]:
        if s <= cur_e:  # overlap
            overlap = cur_e - s

            if overlap > 0:
                cur_seq.extend(seq[overlap:])
            else:
                cur_seq.extend(seq)

            cur_e = max(cur_e, e)
        else:
            merged.append(cur_seq)
            cur_s, cur_e, cur_seq = s, e, seq

    merged.append(cur_seq)
    return merged


# -----------------------------
# STEP 6: process one PDB
# -----------------------------
def build_query(pdb_path):
    structure = parser.get_structure("x", pdb_path)

    pocket_residues = get_atp_pocket_residues(structure, cutoff=CUTOFF)

    results = []

    for model in structure:
        for chain in model:

            residues, states = encode_chain(chain)
            res_to_idx = build_index(residues)

            windows = extract_windows(residues, states, pocket_residues, res_to_idx)
            merged = merge_windows(windows)

            for seq in merged:

                seq_clean = [int(to_py(x)) for x in seq]

                if len(seq_clean) == 0:
                    continue

                results.append({
                    "pdb": os.path.basename(pdb_path),
                    "chain": chain.id,
                    "start": int(seq_clean[0]),
                    "end": int(seq_clean[-1]),
                    "3di": seq_clean
                })

            break  # only first model

    return results


# -----------------------------
# STEP 7: run dataset
# -----------------------------
pdb_files = [
    "1ATP.pdb",
    "1FIN.pdb"
]

all_queries = []

for pdb in pdb_files:
    print(f"Processing {pdb} ...")
    all_queries.extend(build_query(f"./kinase_templates/{pdb}"))


# -----------------------------
# STEP 8: save JSON
# -----------------------------
output = {
    "description": "ATP binding pocket 3Di motifs (±5 residue windows, merged)",
    "queries": all_queries
}

with open("atp_pocket_queries.json", "w") as f:
    json.dump(output, f, indent=2)

print("Saved → atp_pocket_queries.json")