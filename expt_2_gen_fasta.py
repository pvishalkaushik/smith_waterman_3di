import os
import gzip

from tqdm import tqdm

from Bio.PDB import PDBParser, is_aa
from Bio.SeqUtils import seq1


# =========================================================
# CONFIG
# =========================================================

PDB_DIR = "/databases/af_structures"
OUTPUT_FASTA = "proteins.fasta"

MIN_LEN = 20


# =========================================================
# INIT
# =========================================================

parser = PDBParser(QUIET=True)


# =========================================================
# EXTRACT AA SEQUENCE
# =========================================================

def extract_sequence(chain):

    residues = [
        r for r in chain.get_residues()
        if is_aa(r, standard=True)
    ]

    if len(residues) < MIN_LEN:
        return None

    seq = []

    for r in residues:

        try:

            aa = seq1(r.resname)

            if len(aa) == 1:
                seq.append(aa)
            else:
                seq.append("X")

        except:
            seq.append("X")

    return "".join(seq)


# =========================================================
# WRITE FASTA
# =========================================================

def write_fasta():

    pdb_files = sorted([
        f for f in os.listdir(PDB_DIR)
        if f.endswith(".pdb.gz")
    ])

    print(f"\nFound {len(pdb_files)} structures")

    written = 0
    skipped = 0

    with open(OUTPUT_FASTA, "w") as out:

        for fname in tqdm(pdb_files, desc="Generating FASTA"):

            path = os.path.join(PDB_DIR, fname)

            try:

                with gzip.open(path, "rt") as handle:

                    structure = parser.get_structure(fname, handle)

                    found = False

                    for chain in structure.get_chains():

                        seq = extract_sequence(chain)

                        if seq is None:
                            continue

                        protein_id = fname.replace(".pdb.gz", "")

                        out.write(f">{protein_id}\n")
                        out.write(seq + "\n")

                        written += 1
                        found = True

                        break

                    if not found:
                        skipped += 1

            except Exception as e:

                print(f"\nFailed: {fname}")
                print(e)

                skipped += 1

    print("\n========================================")
    print("DONE")
    print("========================================")
    print(f"Written proteins: {written}")
    print(f"Skipped proteins: {skipped}")
    print(f"Saved FASTA -> {OUTPUT_FASTA}")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    write_fasta()