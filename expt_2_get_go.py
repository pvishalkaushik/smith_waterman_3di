import os
import re
import time
import requests
import pandas as pd

from tqdm import tqdm

# =========================================================
# CONFIG
# =========================================================

PDB_DIR = "/databases/af_structures_sac"

OUTPUT_CSV = "protein_function_annotations.csv"

BATCH_SIZE = 20

# =========================================================
# EXTRACT IDS
# =========================================================

def extract_uniprot_ids(pdb_dir):

    ids = []

    pattern = re.compile(r"AF-([A-Z0-9]+)-F1")

    for fname in os.listdir(pdb_dir):

        if not fname.endswith(".pdb.gz"):
            continue

        m = pattern.search(fname)

        if m:
            ids.append(m.group(1))

    return sorted(list(set(ids)))


# =========================================================
# FETCH FULL RECORDS
# =========================================================

def fetch_annotations(ids):

    url = "https://rest.uniprot.org/uniprotkb/search"

    query = " OR ".join([f"accession:{x}" for x in ids])

    params = {
        "query": query,
        "format": "json",
        "size": len(ids)
    }

    r = requests.get(url, params=params)

    if r.status_code != 200:
        print("Failed request")
        return []

    data = r.json()

    rows = []

    for entry in data["results"]:

        accession = entry.get("primaryAccession", "")

        reviewed = (
            entry.get("entryType", "")
            == "UniProtKB reviewed (Swiss-Prot)"
        )

        # -------------------------------------------------
        # PROTEIN NAME
        # -------------------------------------------------

        protein_name = ""

        try:
            protein_name = (
                entry["proteinDescription"]
                ["recommendedName"]
                ["fullName"]
                ["value"]
            )
        except:
            pass

        # -------------------------------------------------
        # ORGANISM
        # -------------------------------------------------

        organism = ""

        try:
            organism = (
                entry["organism"]
                ["scientificName"]
            )
        except:
            pass

        # -------------------------------------------------
        # EC NUMBER
        # -------------------------------------------------

        ec_number = ""

        try:
            ec_number = (
                entry["proteinDescription"]
                ["recommendedName"]
                ["ecNumbers"][0]
                ["value"]
            )
        except:
            pass

        # -------------------------------------------------
        # GO TERMS
        # -------------------------------------------------

        go_terms = []

        for ref in entry.get("uniProtKBCrossReferences", []):

            if ref["database"] != "GO":
                continue

            go_id = ref["id"]

            props = {
                p["key"]: p["value"]
                for p in ref.get("properties", [])
            }

            term = props.get("GoTerm", "")

            namespace = ""
            go_name = ""

            if ":" in term:
                namespace, go_name = term.split(":", 1)

            go_terms.append({
                "go_id": go_id,
                "go_name": go_name,
                "go_namespace": namespace
            })

        # -------------------------------------------------
        # STORE
        # -------------------------------------------------

        rows.append({
            "uniprot_id": accession,
            "protein_name": protein_name,
            "organism": organism,
            "reviewed": reviewed,
            "ec_number": ec_number,
            "n_go_terms": len(go_terms),
            "go_terms": go_terms
        })

    return rows


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    ids = extract_uniprot_ids(PDB_DIR)

    print(f"\nFound {len(ids)} UniProt IDs")

    all_rows = []

    # -----------------------------------------------------
    # BATCH QUERY
    # -----------------------------------------------------

    for i in tqdm(range(0, len(ids), BATCH_SIZE)):

        batch = ids[i:i+BATCH_SIZE]

        rows = fetch_annotations(batch)

        all_rows.extend(rows)

        time.sleep(0.2)

    # -----------------------------------------------------
    # FLATTEN FOR CSV
    # -----------------------------------------------------

    flat_rows = []

    for r in all_rows:

        if len(r["go_terms"]) == 0:

            flat_rows.append({
                "uniprot_id": r["uniprot_id"],
                "protein_name": r["protein_name"],
                "organism": r["organism"],
                "reviewed": r["reviewed"],
                "ec_number": r["ec_number"],
                "go_id": "",
                "go_name": "",
                "go_namespace": ""
            })

        else:

            for go in r["go_terms"]:

                flat_rows.append({
                    "uniprot_id": r["uniprot_id"],
                    "protein_name": r["protein_name"],
                    "organism": r["organism"],
                    "reviewed": r["reviewed"],
                    "ec_number": r["ec_number"],
                    "go_id": go["go_id"],
                    "go_name": go["go_name"],
                    "go_namespace": go["go_namespace"]
                })

    df = pd.DataFrame(flat_rows)

    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nSaved -> {OUTPUT_CSV}")

    # -----------------------------------------------------
    # SUMMARY
    # -----------------------------------------------------

    annotated = (
        df["go_id"] != ""
    ).sum()

    print("\n========================================")
    print("SUMMARY")
    print("========================================")

    print(f"Proteins: {len(set(df['uniprot_id']))}")
    print(f"GO annotations: {annotated}")