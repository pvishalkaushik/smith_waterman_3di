import json
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

from Bio.PDB import PDBParser, is_aa
import mini3di

parser = PDBParser(QUIET=True)


# =========================================================
# LOAD & GROUP QUERIES (FIXED FOR YOUR JSON)
# =========================================================
def load_queries(path):

    with open(path, "r") as f:
        data = json.load(f)

    groups = {}

    # group by template protein (pdb field)
    temp = {}

    for q in data["queries"]:
        pdb = q["pdb"]
        seq = [int(x) for x in q["3di"]]

        if pdb not in temp:
            temp[pdb] = []

        temp[pdb].append(seq)

    keys = list(temp.keys())

    if len(keys) != 2:
        print("WARNING: expected 2 templates, got:", keys)

    return temp[keys[0]], temp[keys[1]]


qA, qB = load_queries("atp_pocket_queries.json")


# =========================================================
# SMITH-WATERMAN (3Di INTEGER)
# =========================================================
def smith_waterman(seq1, seq2, match, mismatch, gap=-1):

    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)
    length = np.zeros((n + 1, m + 1), dtype=np.int32)

    best_score = 0.0
    best_len = 0

    for i in range(1, n + 1):
        a = seq1[i - 1]

        for j in range(1, m + 1):
            b = seq2[j - 1]

            diag = dp[i - 1][j - 1] + (match if a == b else mismatch)
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap

            best = max(0, diag, up, left)
            dp[i][j] = best

            if best == 0:
                length[i][j] = 0
            elif best == diag:
                length[i][j] = length[i - 1][j - 1] + 1
            elif best == up:
                length[i][j] = length[i - 1][j] + 1
            else:
                length[i][j] = length[i][j - 1] + 1

            if best > best_score:
                best_score = best
                best_len = length[i][j]

    return best_score, best_len

# =========================================================
# NORMALIZATION (IMPORTANT FIX)
# =========================================================
def normalize(score, qlen, tlen):
    return score / np.sqrt(qlen * tlen + 1e-6)


# =========================================================
# SCORE ONE TEMPLATE (ALL STRANDS)
# =========================================================
def score_template(template_strands, protein_seq, match, mismatch):

    total = 0.0
    total_len = 0

    tlen = len(protein_seq)

    for strand in template_strands:

        if len(strand) < 3:
            continue

        score, align_len = smith_waterman(strand, protein_seq, match, mismatch)

        if align_len == 0:
            continue

        norm = normalize(score, len(strand), align_len)

        total += norm * len(strand)   # keep your weighting scheme
        total_len += len(strand)

    if total_len == 0:
        return 0.0

    return total / total_len

# =========================================================
# SCORE PROTEIN (2 TEMPLATES → 2 SCORES)
# =========================================================
def score_protein(seq, qA, qB, match, mismatch):

    score_A = score_template(qA, seq, match, mismatch)
    score_B = score_template(qB, seq, match, mismatch)

    return score_A, score_B


# =========================================================
# LOAD DATASET (3Di ENCODING)
# =========================================================
def load_dataset(csv_path="dataset/labels.csv"):

    import csv

    encoder = mini3di.Encoder()
    dataset = []

    with open(csv_path) as f:
        reader = csv.DictReader(f)

        for row in tqdm(list(reader), desc="Loading dataset"):

            try:
                struct = parser.get_structure("x", row["pdb_path"])

                for chain in struct.get_chains():

                    residues = [r for r in chain.get_residues() if is_aa(r, standard=True)]
                    states = encoder.encode_chain(chain)

                    seq = list(states[:min(len(states), len(residues))])

                    dataset.append({
                        "id": row["id"],
                        "label": int(row["label"]),
                        "seq": seq
                    })

                    break

            except Exception:
                continue

    return dataset


dataset = load_dataset()


# =========================================================
# THRESHOLD SWEEP
# =========================================================
def sweep_threshold(scores, labels):

    scores = np.array(scores)
    labels = np.array(labels)

    low, high = np.percentile(scores, [10, 95])
    thresholds = np.linspace(low, high, 60)

    best_f1 = -1
    best_t = 0
    best_pred = None

    for t in thresholds:

        pred = (scores >= t).astype(int)

        prec = precision_score(labels, pred, zero_division=0)
        rec = recall_score(labels, pred, zero_division=0)

        f1 = (2 * prec * rec) / (prec + rec + 1e-8)

        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            best_pred = pred

    return best_t, best_pred, best_f1


# =========================================================
# SWEEP OVER MATCH/MISMATCH
# =========================================================
match_vals = [1, 2, 3]
mismatch_vals = [-1, -2, -3]

results = []

for match in match_vals:
    for mismatch in mismatch_vals:

        print(f"\nMATCH={match}, MISMATCH={mismatch}")

        scores = []
        labels = []

        for item in tqdm(dataset, desc="Scoring"):

            sA, sB = score_protein(item["seq"], qA, qB, match, mismatch)

            score = max(sA, sB)

            scores.append(score)
            labels.append(item["label"])

        threshold, preds, f1 = sweep_threshold(scores, labels)

        print("Best threshold:", threshold)
        print("F1:", f1)
        print("Accuracy:", accuracy_score(labels, preds))
        print("Precision:", precision_score(labels, preds))
        print("Recall:", recall_score(labels, preds))
        print("Confusion:\n", confusion_matrix(labels, preds))

        results.append({
            "match": match,
            "mismatch": mismatch,
            "threshold": threshold,
            "f1": f1
        })


# =========================================================
# SUMMARY
# =========================================================
print("\n=== FINAL RESULTS ===")
for r in results:
    print(r)