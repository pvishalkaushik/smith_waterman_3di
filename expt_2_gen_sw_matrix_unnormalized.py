import os
import gzip
import math
import numpy as np

from tqdm import tqdm
from multiprocessing import Pool, cpu_count

from numba import njit

from Bio.PDB import PDBParser, is_aa, Polypeptide
import mini3di


# =========================================================
# CONFIG
# =========================================================

PDB_DIR = "/databases/af_structures"

OUTPUT_MATRIX = "sw_similarity_matrix_unnormalized.npy"
OUTPUT_IDS = "protein_ids_unnormalized.npy"
OUTPUT_FASTA = "proteins_uunormalized.fasta"

MATCH = 3.0
MISMATCH = -1.0
GAP = -1.0

N_WORKERS = min(16, max(1, cpu_count() - 1))
MIN_LEN = 20


# =========================================================
# INIT
# =========================================================

parser = PDBParser(QUIET=True)
encoder = mini3di.Encoder()


# =========================================================
# LOAD STRUCTURES
# =========================================================

def load_all_sequences(pdb_dir):

    proteins = []

    pdb_files = sorted([
        f for f in os.listdir(pdb_dir)
        if f.endswith(".pdb.gz")
    ])

    print(f"\nFound {len(pdb_files)} pdb.gz files")

    for fname in tqdm(pdb_files, desc="Encoding structures"):

        path = os.path.join(pdb_dir, fname)

        try:

            with gzip.open(path, "rt") as handle:

                structure = parser.get_structure(fname, handle)

                for chain in structure.get_chains():

                    residues = [
                        r for r in chain.get_residues()
                        if is_aa(r, standard=True)
                    ]

                    if len(residues) < MIN_LEN:
                        continue

                    states = encoder.encode_chain(chain)

                    seq_3di = states[:min(len(states), len(residues))]

                    if len(seq_3di) < MIN_LEN:
                        continue

                    seq_3di = np.array(seq_3di, dtype=np.uint8)

                    aa_seq = []
                    for r in residues[:len(seq_3di)]:

                        try:
                            aa_seq.append(Polypeptide.three_to_one(r.resname))
                        except:
                            aa_seq.append("X")

                    proteins.append({
                        "id": fname.replace(".pdb.gz", ""),
                        "seq_3di": seq_3di,
                        "aa_seq": "".join(aa_seq),
                        "length": len(seq_3di)
                    })

                    break

        except Exception as e:
            print(f"Failed: {fname} -> {e}")

    return proteins


# =========================================================
# FASTA WRITER
# =========================================================

def write_fasta(proteins, output_path):

    print("\n========================================")
    print("WRITING FASTA")
    print("========================================")

    with open(output_path, "w") as f:

        for p in tqdm(proteins, desc="Writing FASTA"):

            f.write(f">{p['id']}\n")
            f.write(f"{p['aa_seq']}\n")

    print(f"\nSaved FASTA -> {output_path}")


# =========================================================
# NUMBA SW (NO NORMALIZATION VERSION)
# =========================================================

@njit(cache=True)
def smith_waterman_numba(seq1, seq2, match, mismatch, gap):

    n = len(seq1)
    m = len(seq2)

    prev = np.zeros(m + 1, dtype=np.float32)
    curr = np.zeros(m + 1, dtype=np.float32)

    best = 0.0

    for i in range(1, n + 1):

        a = seq1[i - 1]

        for j in range(1, m + 1):

            b = seq2[j - 1]

            if a == b:
                score = match
            else:
                score = mismatch

            diag = prev[j - 1] + score
            up = prev[j] + gap
            left = curr[j - 1] + gap

            val = diag

            if up > val:
                val = up
            if left > val:
                val = left
            if val < 0:
                val = 0

            curr[j] = val

            if val > best:
                best = val

        prev, curr = curr, prev
        curr[:] = 0  # safe reset

    return best


# =========================================================
# GLOBALS FOR WORKERS
# =========================================================

GLOBAL_SEQS = None
GLOBAL_N = None


def init_worker(seqs):

    global GLOBAL_SEQS, GLOBAL_N

    GLOBAL_SEQS = seqs
    GLOBAL_N = len(seqs)

    # warmup compile
    _ = smith_waterman_numba(
        np.array([1, 2, 3], dtype=np.uint8),
        np.array([1, 2, 3], dtype=np.uint8),
        MATCH, MISMATCH, GAP
    )


# =========================================================
# COMPUTE ROW
# =========================================================

def compute_row(i):

    seq_i = GLOBAL_SEQS[i]

    row = np.zeros(GLOBAL_N, dtype=np.float32)

    for j in range(i, GLOBAL_N):

        seq_j = GLOBAL_SEQS[j]

        # ❗ NO NORMALIZATION (as requested)
        score = smith_waterman_numba(
            seq_i,
            seq_j,
            MATCH,
            MISMATCH,
            GAP
        )

        row[j] = score

    return i, row


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("LOADING STRUCTURES")
    print("========================================")

    proteins = load_all_sequences(PDB_DIR)

    N = len(proteins)

    print(f"\nLoaded {N} proteins")

    ids = np.array([p["id"] for p in proteins])
    seqs = [p["seq_3di"] for p in proteins]

    lengths = np.array([len(s) for s in seqs])

    print("\nSequence statistics:")
    print(f"Min length: {lengths.min()}")
    print(f"Max length: {lengths.max()}")
    print(f"Mean length: {lengths.mean():.1f}")

    # -----------------------------------------------------
    # SAVE IDS
    # -----------------------------------------------------

    np.save(OUTPUT_IDS, ids)
    print(f"\nSaved IDs -> {OUTPUT_IDS}")

    # -----------------------------------------------------
    # FASTA
    # -----------------------------------------------------

    write_fasta(proteins, OUTPUT_FASTA)

    # -----------------------------------------------------
    # MATRIX
    # -----------------------------------------------------

    print("\n========================================")
    print("ALLOCATING MATRIX")
    print("========================================")

    matrix = np.zeros((N, N), dtype=np.float32)

    print(f"Matrix size: {matrix.nbytes / 1024**3:.2f} GB")

    # -----------------------------------------------------
    # COMPUTE ALL VS ALL
    # -----------------------------------------------------

    total_pairs = (N * (N + 1)) // 2

    print("\n========================================")
    print("COMPUTING SW MATRIX (NO NORMALIZATION)")
    print("========================================")

    print(f"Workers: {N_WORKERS}")
    print(f"Total proteins: {N}")
    print(f"Total pairs: {total_pairs:,}")

    with Pool(
        processes=N_WORKERS,
        initializer=init_worker,
        initargs=(seqs,)
    ) as pool:

        results = pool.imap_unordered(
            compute_row,
            range(N),
            chunksize=1
        )

        for i, row in tqdm(results, total=N, desc="SW rows"):

            matrix[i, i:] = row[i:]

    # -----------------------------------------------------
    # SYMMETRIZE
    # -----------------------------------------------------

    print("\n========================================")
    print("SYMMETRIZING")
    print("========================================")

    matrix = matrix + matrix.T - np.diag(np.diag(matrix))

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    print("\n========================================")
    print("SAVING")
    print("========================================")

    np.save(OUTPUT_MATRIX, matrix)

    print(f"\nSaved -> {OUTPUT_MATRIX}")
    print("Shape:", matrix.shape)

    print("\nDone.")