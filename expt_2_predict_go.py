import os
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from joblib import Parallel, delayed

from sklearn.preprocessing import normalize, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier

# =========================================================
# CONFIG
# =========================================================

SEED = 42
TEST_SIZE = 0.2
TOP_K = 5

# Avoid nested oversubscription
N_JOBS = min(8, os.cpu_count())

SW_MATRIX_PATH = "sw_similarity_matrix_unnormalized.npy"
IDS_PATH = "protein_ids_unnormalized.npy"

EMBED_DIR = "/databases/smith_waterman/esm_embeddings/650M"
ESM_LAYER = 33

ANNOTATION_CSV = "protein_function_annotations.csv"

MIN_GO_FREQ = 5


# =========================================================
# LOAD SW
# =========================================================

SW = np.load(SW_MATRIX_PATH)
sw_ids = np.load(IDS_PATH)
sw_ids = np.array(sw_ids)

print("Loaded SW matrix:", SW.shape)


# =========================================================
# LOAD GO ANNOTATIONS
# =========================================================

df = pd.read_csv(ANNOTATION_CSV)

df = df[df["go_id"].notna()].copy()
df = df[df["go_id"] != ""].copy()

df["uniprot_id"] = (
    df["uniprot_id"]
    .astype(str)
    .str.split("-")
    .str[0]
)

protein_to_go = (
    df.groupby("uniprot_id")["go_id"]
    .apply(set)
    .to_dict()
)


# =========================================================
# ALIGN IDS
# =========================================================

uniprots = np.array([x.split("-")[1] for x in sw_ids])

mask = np.array([u in protein_to_go for u in uniprots])

idx_keep = np.where(mask)[0]

sw_ids = sw_ids[idx_keep]
uniprots = uniprots[idx_keep]

SW = SW[np.ix_(idx_keep, idx_keep)]

labels = [protein_to_go[u] for u in uniprots]

print("Proteins with GO annotations:", len(sw_ids))


# =========================================================
# FILTER RARE GO TERMS
# =========================================================

go_counts = {}

for gos in labels:
    for g in gos:
        go_counts[g] = go_counts.get(g, 0) + 1

valid_terms = {
    g for g, c in go_counts.items()
    if c >= MIN_GO_FREQ
}

labels = [
    {g for g in gos if g in valid_terms}
    for gos in labels
]

mask_nonempty = np.array([len(gos) > 0 for gos in labels])

sw_ids = sw_ids[mask_nonempty]
uniprots = uniprots[mask_nonempty]

SW = SW[np.ix_(mask_nonempty, mask_nonempty)]

labels = [labels[i] for i in range(len(labels)) if mask_nonempty[i]]

print("Proteins after GO filtering:", len(labels))
print("GO terms:", len(valid_terms))


# =========================================================
# NORMALIZE SW MATRIX
# =========================================================

diag = np.diag(SW).copy()
diag = np.where(diag <= 0, 1e-8, diag)

SW_norm = SW / np.sqrt(np.outer(diag, diag))
SW_norm = np.nan_to_num(SW_norm)

print("SW normalized")


# =========================================================
# LOAD ESM EMBEDDINGS
# =========================================================

def load_esm(pid):

    try:

        path = os.path.join(EMBED_DIR, pid + ".pt")

        if not os.path.exists(path):
            return None

        data = torch.load(path, map_location="cpu")

        x = data["representations"][ESM_LAYER].numpy()

        # remove BOS/EOS if present
        if x.shape[0] > 2:
            x = x[1:-1]

        x = x.mean(axis=0)

        return x.astype(np.float32)

    except Exception:
        return None


loaded = Parallel(n_jobs=N_JOBS)(
    delayed(load_esm)(pid)
    for pid in tqdm(sw_ids, desc="Loading ESM")
)

valid_idx = [i for i, x in enumerate(loaded) if x is not None]

if len(valid_idx) == 0:
    raise ValueError("No ESM embeddings loaded")

print(f"Loaded embeddings: {len(valid_idx)} / {len(sw_ids)}")


# =========================================================
# KEEP ONLY VALID ESM PROTEINS
# =========================================================

sw_ids = sw_ids[valid_idx]
uniprots = uniprots[valid_idx]

SW_norm = SW_norm[np.ix_(valid_idx, valid_idx)]

labels = [labels[i] for i in valid_idx]

X_esm = np.stack([loaded[i] for i in valid_idx])

X_esm = normalize(X_esm)

print("ESM shape:", X_esm.shape)


# =========================================================
# LABEL MATRIX
# =========================================================

all_terms = sorted({
    g for s in labels for g in s
})

term_to_idx = {
    t: i for i, t in enumerate(all_terms)
}

Y = np.zeros(
    (len(labels), len(all_terms)),
    dtype=np.int8
)

for i, gos in enumerate(labels):
    for g in gos:
        Y[i, term_to_idx[g]] = 1

print("Label matrix:", Y.shape)


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================

idx_all = np.arange(len(Y))

train_idx, test_idx = train_test_split(
    idx_all,
    test_size=TEST_SIZE,
    random_state=SEED,
    shuffle=True
)

print("Train:", len(train_idx))
print("Test:", len(test_idx))


# =========================================================
# SW EMBEDDINGS (NO LEAKAGE)
# =========================================================

SW_train = SW_norm[np.ix_(train_idx, train_idx)]

# IMPORTANT:
# test proteins compared ONLY against train proteins
SW_test = SW_norm[np.ix_(test_idx, train_idx)]

svd = TruncatedSVD(
    n_components=256,
    random_state=SEED
)

X_train_sw = svd.fit_transform(SW_train)
X_test_sw = svd.transform(SW_test)

scaler_sw = StandardScaler()

X_train_sw = scaler_sw.fit_transform(X_train_sw)
X_test_sw = scaler_sw.transform(X_test_sw)

print("SW embeddings complete")


# =========================================================
# ESM SPLIT
# =========================================================

X_train_esm = X_esm[train_idx]
X_test_esm = X_esm[test_idx]

Y_train = Y[train_idx]
Y_test = Y[test_idx]


# =========================================================
# FUSED FEATURES
# =========================================================

X_train_fused = np.concatenate(
    [X_train_sw, X_train_esm],
    axis=1
)

X_test_fused = np.concatenate(
    [X_test_sw, X_test_esm],
    axis=1
)


# =========================================================
# MODELS
# =========================================================

def get_models():

    return {

        "logreg": OneVsRestClassifier(
            LogisticRegression(
                max_iter=3000,
                n_jobs=1
            )
        ),

        "svm": OneVsRestClassifier(
            LinearSVC()
        )
    }


# =========================================================
# AP@K
# =========================================================

def ap_at_k(true_vec, scores, k):

    order = np.argsort(-scores)[:k]

    hits = 0
    ap = 0.0

    denom = min(np.sum(true_vec), k)

    if denom == 0:
        return 0.0

    for i, idx in enumerate(order):

        if true_vec[idx] == 1:

            hits += 1
            ap += hits / (i + 1)

    return ap / denom


# =========================================================
# EVALUATION
# =========================================================

def evaluate(model, X_test, Y_test):

    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)

    elif hasattr(model, "predict_proba"):
        scores = model.predict_proba(X_test)

    else:
        raise ValueError("No scoring method")

    precisions = []
    recalls = []
    ap_list = []

    hit1 = 0
    hit3 = 0
    hit5 = 0

    for i in range(len(X_test)):

        true = set(np.where(Y_test[i] == 1)[0])

        if len(true) == 0:
            continue

        order = np.argsort(-scores[i])

        top1 = set(order[:1])
        top3 = set(order[:3])
        top5 = set(order[:5])

        hit1 += int(len(true & top1) > 0)
        hit3 += int(len(true & top3) > 0)
        hit5 += int(len(true & top5) > 0)

        precisions.append(len(true & top5) / 5)
        recalls.append(len(true & top5) / len(true))

        ap_list.append(
            ap_at_k(Y_test[i], scores[i], TOP_K)
        )

    return {

        "Hit@1": hit1 / len(X_test),
        "Hit@3": hit3 / len(X_test),
        "Hit@5": hit5 / len(X_test),

        "P@5": np.mean(precisions),
        "R@5": np.mean(recalls),

        "mAP@5": np.mean(ap_list)
    }


# =========================================================
# TRAIN / EVAL
# =========================================================

tasks = {

    "SW": (
        X_train_sw,
        X_test_sw
    ),

    "ESM": (
        X_train_esm,
        X_test_esm
    ),

    "FUSED": (
        X_train_fused,
        X_test_fused
    )
}

results = {}

for feature_name, (Xtr, Xte) in tasks.items():

    print("\n====================================")
    print("FEATURE SET:", feature_name)
    print("====================================")

    results[feature_name] = {}

    for model_name, model in get_models().items():

        print(f"\nTraining {model_name}")

        model.fit(Xtr, Y_train)

        metrics = evaluate(
            model,
            Xte,
            Y_test
        )

        results[feature_name][model_name] = metrics


# =========================================================
# PRINT RESULTS
# =========================================================

print("\n========================================")
print("FINAL RESULTS")
print("========================================")

for feature_name, res in results.items():

    print(f"\n### {feature_name}")

    for model_name, metrics in res.items():

        print(f"\n{model_name}")

        for k, v in metrics.items():

            print(f"{k}: {v:.4f}")