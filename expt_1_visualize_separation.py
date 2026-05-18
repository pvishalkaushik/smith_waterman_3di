import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from scipy.stats import gaussian_kde

from Bio.PDB import PDBParser, is_aa
import mini3di

parser = PDBParser(QUIET=True)


# =========================================================
# LOAD DATASET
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

            except:
                continue

    return dataset


dataset = load_dataset()


# =========================================================
# LOAD QUERIES
# =========================================================
def load_queries(path):

    import json

    with open(path, "r") as f:
        data = json.load(f)

    temp = {}

    for q in data["queries"]:
        pdb = q["pdb"]
        seq = [int(x) for x in q["3di"]]

        if pdb not in temp:
            temp[pdb] = []

        temp[pdb].append(seq)

    keys = list(temp.keys())
    return temp[keys[0]], temp[keys[1]]


qA, qB = load_queries("atp_pocket_queries.json")


# =========================================================
# SMITH-WATERMAN
# =========================================================
def smith_waterman(seq1, seq2, match, mismatch, gap=-1):

    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=np.float32)

    best = 0.0

    for i in range(1, n + 1):
        a = seq1[i - 1]

        for j in range(1, m + 1):
            b = seq2[j - 1]

            diag = dp[i - 1][j - 1] + (match if a == b else mismatch)
            up = dp[i - 1][j] + gap
            left = dp[i][j - 1] + gap

            dp[i][j] = max(0, diag, up, left)
            best = max(best, dp[i][j])

    return best


def score_template(template, seq, match, mismatch):

    total = 0.0
    total_len = 0

    for strand in template:

        if len(strand) < 3:
            continue

        score = smith_waterman(strand, seq, match, mismatch)

        total += score
        total_len += len(strand)

    return total / total_len if total_len else 0.0


def score_protein(seq, qA, qB, match=3, mismatch=-1):

    return max(
        score_template(qA, seq, match, mismatch),
        score_template(qB, seq, match, mismatch)
    )


# =========================================================
# COMPUTE SCORES
# =========================================================
def compute_scores(dataset, match=3, mismatch=-1):

    scores = []
    labels = []

    for item in tqdm(dataset, desc="Scoring"):

        score = score_protein(item["seq"], qA, qB, match, mismatch)

        scores.append(score)
        labels.append(item["label"])

    return np.array(scores), np.array(labels)


# =========================================================
# FIND BEST THRESHOLD (MAX ACCURACY)
# =========================================================
def find_best_threshold(scores, labels):

    thresholds = np.linspace(
        np.percentile(scores, 5),
        np.percentile(scores, 95),
        80
    )

    best_t = 0
    best_acc = -1

    for t in thresholds:

        preds = (scores >= t).astype(int)
        acc = accuracy_score(labels, preds)

        if acc > best_acc:
            best_acc = acc
            best_t = t

    return best_t, best_acc


# =========================================================
# KDE PLOT + THRESHOLD
# =========================================================
def plot_kde(scores, labels):

    atp_scores = scores[labels == 1]
    non_scores = scores[labels == 0]

    threshold, acc = find_best_threshold(scores, labels)

    kde_atp = gaussian_kde(atp_scores)
    kde_non = gaussian_kde(non_scores)

    x = np.linspace(min(scores), max(scores), 300)

    plt.figure(figsize=(8,5))

    plt.plot(x, kde_non(x), label="Non-ATP", color="blue")
    plt.plot(x, kde_atp(x), label="ATP-binding", color="red")

    plt.axvline(threshold, linestyle="--", color="black",
                label=f"Best threshold = {threshold:.3f}")

    plt.xlabel("Smith-Waterman Score")
    plt.ylabel("Density (KDE)")
    plt.title("ATP vs Non-ATP Separation using SW Scores")
    plt.legend()

    plt.show()

    preds = (scores >= threshold).astype(int)

    print("\n=== PERFORMANCE ===")
    print("Accuracy:", accuracy_score(labels, preds))
    print("Precision:", precision_score(labels, preds, zero_division=0))
    print("Recall:", recall_score(labels, preds, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(labels, preds))
    print("Best threshold:", threshold)


# =========================================================
# RUN FULL PIPELINE
# =========================================================
scores, labels = compute_scores(dataset)
plot_kde(scores, labels)