import os
import csv
import json
import random

from Bio.PDB import PDBParser
import mini3di
from biotite.database import afdb


# ----------------------------
# CONFIG
# ----------------------------
PDB_DIR = "afdb_dataset"
OUT_DIR = "dataset"

os.makedirs(PDB_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

parser = PDBParser(QUIET=True)
encoder = mini3di.Encoder()


# ----------------------------
# KINASES (40 target samples later)
# ----------------------------
kinase_ids = [
"B5MCJ9","O00141","O00238","O00311","O00418","O00444","O00506","O14578",
"O14730","O14733","O14757","O14874","O14920","O14936","O14965","O14976",
"O15021","O15075","O15111","O15146","O15164","O15197","O15264","O15530",
"O43187","O43283","O43293","O43318","O43353","O43683","O43781","O43930",
"O60229","O60285","O60307","O60566","O60674","O60885","O75116","O75385",
"O75460","O75582","O75676","O75716","O75914","O75962","O76039","O94768"
]


# ----------------------------
# FASTA PARSER (E. coli negatives)
# ----------------------------
def extract_uniprot_ids(fasta_path):
    ids = []

    with open(fasta_path, "r") as f:
        for line in f:
            if line.startswith(">"):
                parts = line.strip().split("|")
                if len(parts) >= 2:
                    ids.append(parts[1])

    return list(set(ids))


# ----------------------------
# AFDB FETCH (SAVE TO DIR)
# ----------------------------
def fetch(uid):
    try:
        return afdb.fetch(
            uid,
            format="pdb",
            target_path=PDB_DIR
        )
    except:
        return None


# ----------------------------
# 3Di ENCODING
# ----------------------------
def encode(pdb_file):
    try:
        structure = parser.get_structure("x", pdb_file)

        for chain in structure.get_chains():
            return encoder.build_sequence(
                encoder.encode_chain(chain)
            )
    except:
        return None


# ----------------------------
# PROCESS PROTEIN
# ----------------------------
def process(uid):
    print("Processing:", uid)

    files = fetch(uid)

    if not files:
        return None, None

    pdb_path = files if isinstance(files, str) else files[0]

    seq = encode(pdb_path)

    return pdb_path, seq


# ----------------------------
# BUILD DATASET
# ----------------------------
def build(ids, label, max_n):
    data = []

    random.shuffle(ids)

    for uid in ids:
        if len(data) >= max_n:
            break

        pdb_path, seq = process(uid)

        if seq is None:
            continue

        data.append({
            "id": uid,
            "label": label,
            "pdb": pdb_path,
            "seq": seq
        })

    return data


# ----------------------------
# LOAD E. COLI IDS
# ----------------------------
ecoli_ids = extract_uniprot_ids("ecoli.fasta")

print("E. coli pool:", len(ecoli_ids))


# ----------------------------
# BUILD (STRICT 40 / 160)
# ----------------------------
positives = build(kinase_ids, 1, 40)
negatives = build(ecoli_ids, 0, 160)

dataset = positives + negatives


# ----------------------------
# SAVE 3Di JSON
# ----------------------------
json_path = os.path.join(OUT_DIR, "dataset_3di.json")

with open(json_path, "w") as f:
    json.dump(dataset, f)


# ----------------------------
# SAVE LABEL CSV
# ----------------------------
csv_path = os.path.join(OUT_DIR, "labels.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "label", "pdb_path"])

    for item in dataset:
        writer.writerow([
            item["id"],
            item["label"],
            item["pdb"]
        ])


# ----------------------------
# SUMMARY
# ----------------------------
print("\nDONE")
print("Total:", len(dataset))
print("Kinases:", len(positives))
print("E. coli:", len(negatives))
print("Saved:", json_path, csv_path)