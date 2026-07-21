"""
scripts/build_go_annotation.py

Extracts binary GO-category presence flags from the UniProt raw JSON
cache already built by build_localization_annotation.py
(results/annotation/.uniprot_raw_cache/) -- NO new API calls needed,
this just re-parses data already on disk.

DESIGN CHOICE, deliberate: presence/absence of a small, curated set of
GO categories, NOT the total number of GO terms a protein has. Term
COUNT is a well-known annotation-frequency bias in the literature --
heavily-studied proteins accumulate more GO terms over time simply
because more experiments have been run on them, independent of real
biology. That's the same circularity concern flagged for raw BioGRID
degree. Presence/absence of specific, mechanistically-chosen categories
is a categorical signal, not a studied-ness proxy, so it doesn't carry
the same risk (same reasoning as the localization bucketing).

Categories chosen based on the biology already established in this
project: the disorder/motif literature review found viral hijacking
concentrates on immune signaling and RNA-processing machinery via short
linear motifs, not broad domain-domain interfaces. Categories:

  Human side (from Biological Process / Molecular Function GO terms):
    - immune_response       (immune system process, innate/adaptive immunity)
    - rna_processing         (mRNA processing, splicing, translation)
    - ubiquitin_proteasome   (protein ubiquitination, proteasomal degradation)
    - vesicle_trafficking    (vesicle-mediated transport, endosome, Golgi)
    - innate_immune_signaling (interferon, pattern recognition, NF-kB, TLR)
    - viral_process          (GO's own 'viral process' / 'defense response
                               to virus' terms -- proteins UniProt/GO
                               curators have already flagged as
                               virus-relevant through unrelated curation)
    - rna_binding            (RNA binding, molecular function)

  NOTE ON EVIDENCE CODES: this uses ALL GO annotations regardless of
  evidence type (experimental like IDA, or computational like IEA).
  Mixing these is a known simplification -- IEA annotations are lower
  confidence. Reported as an explicit limitation rather than silently
  ignored; filtering to experimental-only is a reasonable follow-up if
  this feature proves useful and time permits.

Output: results/annotation/human_go_features.tsv, one row per human_acc,
one 0/1 column per category.
"""

import json
import os
import sys

import pandas as pd

RAW_CACHE_DIR = "results/annotation/.uniprot_raw_cache"

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    OUT_PATH = snakemake.output.human_go
except NameError:
    TRAIN_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/human_virus_pairs_train.tsv"
    TEST_TSV = sys.argv[2] if len(sys.argv) > 2 else "data/curated/human_virus_pairs_test.tsv"
    OUT_PATH = sys.argv[3] if len(sys.argv) > 3 else "results/annotation/human_go_features.tsv"
    print(f"Standalone mode: train={TRAIN_TSV}, test={TEST_TSV}")
    print(f"  output -> {OUT_PATH}")

os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

# category_name -> (ontology_prefix, [substring keywords]) -- checked
# against the lowercased GoTerm value's text AFTER the "P:"/"F:"/"C:" prefix.
# Prefix must match too (e.g. don't match "P:" terms when looking for "F:").
GO_CATEGORIES = {
    "immune_response": ("P", ["immune response", "immune system process",
                               "adaptive immune", "innate immune"]),
    "rna_processing": ("P", ["mrna processing", "rna splicing", "mrna export",
                              "translation", "rna processing"]),
    "ubiquitin_proteasome": ("P", ["ubiquitin", "proteasom"]),
    "vesicle_trafficking": ("P", ["vesicle-mediated transport", "endosom", "golgi"]),
    "innate_immune_signaling": ("P", ["interferon", "pattern recognition",
                                       "nf-kappab", "toll-like receptor",
                                       "nf-kb", "pattern-recognition"]),
    "viral_process": ("P", ["viral process", "defense response to virus",
                             "response to virus"]),
    "rna_binding": ("F", ["rna binding"]),
}


def load_cached_entry(accession):
    path = os.path.join(RAW_CACHE_DIR, f"{accession}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        content = f.read()
    if content == "null":
        return None
    return json.loads(content)


def extract_go_flags(entry):
    """Returns {category_name: 0/1} for one UniProt entry."""
    flags = {cat: 0 for cat in GO_CATEGORIES}
    if entry is None:
        return flags  # explicit all-zero -- "no data", not "no GO terms"

    go_terms = []  # list of (prefix, lowercase_term_text)
    for xref in entry.get("uniProtKBCrossReferences", []):
        if xref.get("database") != "GO":
            continue
        for prop in xref.get("properties", []):
            if prop.get("key") == "GoTerm":
                val = prop.get("value", "")
                if ":" in val:
                    prefix, text = val.split(":", 1)
                    go_terms.append((prefix.strip(), text.strip().lower()))

    for cat, (want_prefix, keywords) in GO_CATEGORIES.items():
        for prefix, text in go_terms:
            if prefix == want_prefix and any(kw in text for kw in keywords):
                flags[cat] = 1
                break
    return flags


def collect_unique_accessions(files, col):
    accs = set()
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=[col])
        accs.update(df[col].dropna().unique())
    return sorted(accs)


def main():
    if not os.path.isdir(RAW_CACHE_DIR):
        raise FileNotFoundError(
            f"{RAW_CACHE_DIR} not found. This script reuses the raw UniProt "
            f"JSON cache built by build_localization_annotation.py -- run "
            f"that script first (it should already have been run)."
        )

    human_accs = collect_unique_accessions([TRAIN_TSV, TEST_TSV], "human_acc")
    print(f"{len(human_accs):,} unique human accessions")

    rows = []
    n_missing_cache = 0
    for acc in human_accs:
        entry = load_cached_entry(acc)
        if entry is None:
            n_missing_cache += 1
        flags = extract_go_flags(entry)
        rows.append({"human_acc": acc, **flags})

    if n_missing_cache:
        print(f"WARNING: {n_missing_cache}/{len(human_accs)} accessions not found "
              f"in the raw cache (all-zero flags used for these) -- if this is a "
              f"large fraction, the localization script may not have been run "
              f"for the full accession list, or the cache was cleared.")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, sep="\t", index=False)
    print(f"\nWrote {OUT_PATH}")
    for cat in GO_CATEGORIES:
        n_pos = int(df[cat].sum())
        print(f"  {cat}: {n_pos:,} / {len(df):,} ({100*n_pos/len(df):.1f}%) proteins flagged")

    print("\nNOTE: presence/absence of curated categories, NOT term counts -- "
          "deliberately avoids the annotation-frequency circularity risk "
          "flagged for raw BioGRID degree. Uses all evidence codes "
          "(experimental + computational/IEA) -- report this as a known "
          "simplification if this feature is used in the writeup.")


if __name__ == "__main__":
    main()
