"""
scripts/build_localization_annotation.py

Produces two things from one pass over UniProt:
  1. The DARPA-required functional annotation piece: subcellular
     localization per human protein.
  2. A reusable feature lookup table for the interaction model: bucketed
     localization category (human side) and a heuristic functional class
     (viral side: structural / non-structural / accessory), motivated by
     the biology point that entry-stage viral proteins (spike/hemagglutinin
     -like) plausibly pair with membrane/extracellular human proteins, while
     replication-machinery proteins plausibly pair with intracellular ones.

Does NOT train a new predictor -- reuses UniProt's own curated annotations
(for reviewed/Swiss-Prot entries) via the REST API, same pattern already
used in fix_polyprotein_embeddings.py. "Unknown" is an explicit category,
not a guess, so the model can distinguish "predicted X" from "we don't know."

Output: two TSVs --
  results/annotation/human_localization.tsv   (human_acc, category, raw_text)
  results/annotation/viral_functional_class.tsv (pathogen_acc, category, matched_keyword)
"""

import json
import os
import re
import sys
import time

import pandas as pd
import requests

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    OUT_HUMAN = snakemake.output.human_localization
    OUT_VIRAL = snakemake.output.viral_class
except NameError:
    TRAIN_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/human_virus_pairs_train.tsv"
    TEST_TSV = sys.argv[2] if len(sys.argv) > 2 else "data/curated/human_virus_pairs_test.tsv"
    OUT_HUMAN = sys.argv[3] if len(sys.argv) > 3 else "results/annotation/human_localization.tsv"
    OUT_VIRAL = sys.argv[4] if len(sys.argv) > 4 else "results/annotation/viral_functional_class.tsv"
    print(f"Standalone mode: train={TRAIN_TSV}, test={TEST_TSV}")
    print(f"  human_localization -> {OUT_HUMAN}")
    print(f"  viral_functional_class -> {OUT_VIRAL}")

os.makedirs(os.path.dirname(OUT_HUMAN) or ".", exist_ok=True)

# Bucket keywords, checked in order, first match wins. Based on standard
# UniProt "Subcellular location [CC]" free-text phrasing.
LOCALIZATION_BUCKETS = [
    ("nucleus", ["nucleus", "nuclear", "chromatin", "nucleolus"]),
    ("membrane_cell_surface", ["cell membrane", "plasma membrane", "cell surface", "membrane"]),
    ("secreted_extracellular", ["secreted", "extracellular"]),
    ("er", ["endoplasmic reticulum"]),
    ("mitochondrion", ["mitochondri"]),
    ("cytoplasm", ["cytoplasm", "cytosol"]),
]

# Viral functional-class heuristic, checked against the protein name/description.
VIRAL_CLASS_KEYWORDS = [
    ("structural", ["spike", "envelope", "capsid", "hemagglutinin", "haemagglutinin",
                    "glycoprotein", "nucleocapsid", "matrix protein", "neuraminidase"]),
    ("non_structural", ["polymerase", "protease", "helicase", "replicase",
                        "reverse transcriptase", "integrase", "methyltransferase",
                        "nsp", "non-structural"]),
]


def bucket_localization(raw_text):
    if not raw_text or not isinstance(raw_text, str):
        return "unknown"
    text_lower = raw_text.lower()
    for bucket, keywords in LOCALIZATION_BUCKETS:
        if any(kw in text_lower for kw in keywords):
            return bucket
    return "other"


def bucket_viral_class(name_text):
    if not name_text or not isinstance(name_text, str):
        return "unknown"
    text_lower = name_text.lower()
    for bucket, keywords in VIRAL_CLASS_KEYWORDS:
        for kw in keywords:
            if kw in text_lower:
                return bucket, kw
    return "accessory_or_unknown", None


RAW_CACHE_DIR = "results/annotation/.uniprot_raw_cache"


def fetch_uniprot_entry(accession, retries=2):
    """Disk-cached: if we've already fetched this accession's raw UniProt
    JSON (regardless of whether earlier parsing logic on top of it was
    buggy), reuse it instead of re-hitting the API. This is what lets a
    parsing bug get fixed and re-run in seconds rather than repeating a
    30-60 minute network wait -- exactly the situation that just happened
    with the SUBCELLULAR LOCATION commentType typo."""
    os.makedirs(RAW_CACHE_DIR, exist_ok=True)
    cache_path = os.path.join(RAW_CACHE_DIR, f"{accession}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            content = f.read()
        if content == "null":
            return None
        return json.loads(content)

    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code == 404:
                with open(cache_path, "w") as f:
                    f.write("null")
                return None
            resp.raise_for_status()
            data = resp.json()
            with open(cache_path, "w") as f:
                f.write(resp.text)
            return data
        except requests.RequestException as e:
            if attempt == retries:
                print(f"  WARNING: failed to fetch {accession} after {retries + 1} attempts: {e}")
                return None
            time.sleep(1.5 * (attempt + 1))


def extract_subcellular_location_text(entry):
    """Pulls free text from UniProt's 'SUBCELLULAR_LOCATION' comment section."""
    texts = []
    for comment in entry.get("comments", []):
        if comment.get("commentType") == "SUBCELLULAR LOCATION":
            for loc in comment.get("subcellularLocations", []):
                val = loc.get("location", {}).get("value")
                if val:
                    texts.append(val)
    return "; ".join(texts) if texts else None


def extract_protein_name(entry):
    try:
        return entry["proteinDescription"]["recommendedName"]["fullName"]["value"]
    except (KeyError, TypeError):
        pass
    # fallback to submission name if no recommended name
    try:
        return entry["proteinDescription"]["submissionNames"][0]["fullName"]["value"]
    except (KeyError, TypeError, IndexError):
        return None


def collect_unique_accessions(files, col):
    accs = set()
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=[col])
        accs.update(df[col].dropna().unique())
    return sorted(accs)


def main():
    human_accs = collect_unique_accessions([TRAIN_TSV, TEST_TSV], "human_acc")
    viral_accs = collect_unique_accessions([TRAIN_TSV, TEST_TSV], "pathogen_acc")
    print(f"{len(human_accs):,} unique human accessions, {len(viral_accs):,} unique viral accessions")

    # --- Human localization ---
    human_rows = []
    for i, acc in enumerate(human_accs):
        entry = fetch_uniprot_entry(acc)
        raw_text = extract_subcellular_location_text(entry) if entry else None
        category = bucket_localization(raw_text)
        human_rows.append({"human_acc": acc, "category": category, "raw_text": raw_text})
        if (i + 1) % 200 == 0:
            print(f"  human localization: {i + 1}/{len(human_accs)}")

    human_df = pd.DataFrame(human_rows)
    human_df.to_csv(OUT_HUMAN, sep="\t", index=False)
    print(f"\nWrote {OUT_HUMAN}")
    print(human_df["category"].value_counts())

    # --- Viral functional class ---
    viral_rows = []
    for i, acc in enumerate(viral_accs):
        entry = fetch_uniprot_entry(acc)
        name = extract_protein_name(entry) if entry else None
        category, matched_kw = bucket_viral_class(name)
        viral_rows.append({
            "pathogen_acc": acc, "category": category,
            "matched_keyword": matched_kw, "protein_name": name,
        })
        if (i + 1) % 200 == 0:
            print(f"  viral functional class: {i + 1}/{len(viral_accs)}")

    viral_df = pd.DataFrame(viral_rows)
    viral_df.to_csv(OUT_VIRAL, sep="\t", index=False)
    print(f"\nWrote {OUT_VIRAL}")
    print(viral_df["category"].value_counts())

    print("\nNOTE: 'unknown'/'accessory_or_unknown' are legitimate, explicit "
          "categories -- they mean 'not confidently determined', not a "
          "guessed default. Report the coverage rate (% non-unknown) in the "
          "feasibility write-up as an honest limitation, same way the "
          "ELM/DMI 11.6% coverage figure was reported earlier.")


if __name__ == "__main__":
    main()
