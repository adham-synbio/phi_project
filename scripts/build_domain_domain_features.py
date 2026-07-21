"""
scripts/build_domain_domain_features.py

Builds a PAIR-level feature (unlike everything else added so far, which
was per-protein): for each (human_acc, pathogen_acc) pair in the dataset,
flag whether the human protein carries a Pfam domain known to physically
interact with a Pfam domain on the viral protein, per the 3did database
of structurally-resolved domain-domain interactions.

Two literature reviews of viral-host PPI prediction specifically (not
just general PPI) found domain-domain association was the SINGLE BEST
individual feature category -- ranking above network topology and amino
acid composition. This is a structural/physical compatibility signal,
genuinely different in kind from sequence embeddings, GO function, or
network position.

STEP 1 (free, no new fetches): extract Pfam domain IDs per protein from
the UniProt raw JSON cache already built by build_localization_annotation.py.

STEP 2 (needs a ONE-TIME MANUAL DOWNLOAD): 3did's bulk download requires
going through their website -- there's no stable, scrapable direct-file
URL, and irbbarcelona.org isn't reachable from this environment's network
allowlist. Before running this script:
  1. Go to https://3did.irbbarcelona.org/download.php
  2. Download 3did_flat.gz (contains interacting domain pairs)
  3. gunzip it and place at data/raw/3did_flat.txt

STEP 3: for every unique (human_acc, pathogen_acc) pair actually present
in train/test, check whether ANY combination of the human protein's Pfam
domains and the viral protein's Pfam domains appears in the 3did
interacting-pairs set. Binary flag, not a count -- same reasoning as GO
categories: presence of a specific structural compatibility signal, not
a number that could double as a studied-ness proxy.

NO CIRCULARITY CONCERN: 3did is built from solved PDB structures,
completely independent of our own curated interaction labels or of how
often either protein has been studied in the PPI literature specifically.

Output: results/annotation/domain_pair_features.tsv
  columns: human_acc, pathogen_acc, domain_pair_flag,
           human_pfam_count, viral_pfam_count (for coverage diagnostics)
"""

import json
import os
import re
import sys

import pandas as pd
import numpy as np

RAW_CACHE_DIR = "results/annotation/.uniprot_raw_cache"

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    THREEDID_FLAT = snakemake.input.threedid
    OUT_PATH = snakemake.output.domain_pairs
except NameError:
    TRAIN_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/human_virus_pairs_train.tsv"
    TEST_TSV = sys.argv[2] if len(sys.argv) > 2 else "data/curated/human_virus_pairs_test.tsv"
    THREEDID_FLAT = sys.argv[3] if len(sys.argv) > 3 else "data/raw/3did_flat.txt"
    OUT_PATH = sys.argv[4] if len(sys.argv) > 4 else "results/annotation/domain_pair_features.tsv"
    print(f"Standalone mode: train={TRAIN_TSV}, test={TEST_TSV}, 3did={THREEDID_FLAT}")
    print(f"  output -> {OUT_PATH}")

os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)

PFAM_ID_RE = re.compile(r"PF\d{5}")


def load_cached_entry(accession):
    path = os.path.join(RAW_CACHE_DIR, f"{accession}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        content = f.read()
    if content == "null":
        return None
    return json.loads(content)


def extract_pfam_domains(entry):
    """Returns a set of Pfam accession IDs (e.g. 'PF00001') for one entry."""
    domains = set()
    if entry is None:
        return domains
    for xref in entry.get("uniProtKBCrossReferences", []):
        if xref.get("database") == "Pfam":
            domains.add(xref.get("id"))
    return domains


def parse_3did_flat(path):
    """Parses 3did_flat format. #=ID lines contain the two domain names
    plus their Pfam accessions -- we extract any PFxxxxx-pattern tokens
    from each #=ID line (exactly 2 expected per line) and treat that as
    one interacting domain pair. // marks the end of each domain-pair
    block (multiple #=3D structural instances can follow one #=ID, but we
    only need the #=ID line itself for pair membership)."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. This must be downloaded manually first -- "
            f"see this script's module docstring for the exact steps "
            f"(3did requires going through their website, no stable direct-"
            f"file URL available, and irbbarcelona.org isn't reachable from "
            f"this environment)."
        )

    pairs = set()
    n_id_lines = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#=ID"):
                n_id_lines += 1
                pfam_ids = PFAM_ID_RE.findall(line)
                if len(pfam_ids) >= 2:
                    pairs.add(frozenset([pfam_ids[0], pfam_ids[1]]))
    print(f"  parsed {n_id_lines:,} #=ID lines from {path}, "
          f"{len(pairs):,} unique domain pairs extracted")
    if n_id_lines == 0:
        print(f"  WARNING: no #=ID lines found -- confirm this is the correct "
              f"3did_flat file (unzipped, not still .gz) and hasn't been "
              f"truncated or corrupted during download.")
    return pairs


def main():
    train_df = pd.read_csv(TRAIN_TSV, sep="\t")
    test_df = pd.read_csv(TEST_TSV, sep="\t")
    all_pairs_df = pd.concat([
        train_df[["human_acc", "pathogen_acc"]],
        test_df[["human_acc", "pathogen_acc"]],
    ]).drop_duplicates().reset_index(drop=True)
    print(f"{len(all_pairs_df):,} unique (human_acc, pathogen_acc) pairs across train+test")

    human_accs = sorted(all_pairs_df["human_acc"].unique())
    viral_accs = sorted(all_pairs_df["pathogen_acc"].unique())
    print(f"  ({len(human_accs):,} unique human, {len(viral_accs):,} unique viral proteins)")

    print("\nExtracting Pfam domains from cached UniProt data (no new API calls)...")
    human_domains = {acc: extract_pfam_domains(load_cached_entry(acc)) for acc in human_accs}
    viral_domains = {acc: extract_pfam_domains(load_cached_entry(acc)) for acc in viral_accs}

    n_human_no_domains = sum(1 for d in human_domains.values() if len(d) == 0)
    n_viral_no_domains = sum(1 for d in viral_domains.values() if len(d) == 0)
    print(f"  {n_human_no_domains:,}/{len(human_accs):,} human proteins have NO Pfam domains "
          f"in UniProt's annotation")
    print(f"  {n_viral_no_domains:,}/{len(viral_accs):,} viral proteins have NO Pfam domains "
          f"in UniProt's annotation")

    print(f"\nParsing 3did interacting-domain-pairs from {THREEDID_FLAT}...")
    interacting_pairs = parse_3did_flat(THREEDID_FLAT)

    print("\nComputing pair-level domain-domain compatibility flags...")
    # NOTE: deliberately NOT using df.iterrows() here -- it reconstructs a
    # full pandas Series object per row, which is a well-known severe
    # performance trap (often 50-100x slower than plain iteration). For
    # 254,716 rows that's the difference between ~1-1.5 hours and well
    # under a minute, even though the actual per-row work (a handful of
    # set lookups) is trivially cheap either way.
    human_accs_arr = all_pairs_df["human_acc"].to_numpy()
    viral_accs_arr = all_pairs_df["pathogen_acc"].to_numpy()

    flags = np.zeros(len(all_pairs_df), dtype=np.int8)
    h_pfam_counts = np.zeros(len(all_pairs_df), dtype=np.int32)
    v_pfam_counts = np.zeros(len(all_pairs_df), dtype=np.int32)

    for i, (h_acc, v_acc) in enumerate(zip(human_accs_arr, viral_accs_arr)):
        h_doms = human_domains.get(h_acc, set())
        v_doms = viral_domains.get(v_acc, set())
        h_pfam_counts[i] = len(h_doms)
        v_pfam_counts[i] = len(v_doms)
        for hd in h_doms:
            found = False
            for vd in v_doms:
                if frozenset([hd, vd]) in interacting_pairs:
                    flags[i] = 1
                    found = True
                    break
            if found:
                break
        if (i + 1) % 50000 == 0:
            print(f"  {i + 1:,}/{len(all_pairs_df):,} pairs processed")

    out_df = pd.DataFrame({
        "human_acc": human_accs_arr, "pathogen_acc": viral_accs_arr,
        "domain_pair_flag": flags, "human_pfam_count": h_pfam_counts,
        "viral_pfam_count": v_pfam_counts,
    })
    n_flagged = int(flags.sum())
    out_df.to_csv(OUT_PATH, sep="\t", index=False)
    print(f"\nWrote {OUT_PATH}")
    print(f"  {n_flagged:,} / {len(out_df):,} pairs ({100*n_flagged/len(out_df):.1f}%) "
          f"flagged as having a known-compatible domain pair")
    print(f"\nNOTE: coverage depends on both proteins having Pfam annotations AND "
          f"3did having resolved a structure for that domain combination -- this "
          f"will likely be a low percentage (structural coverage is always "
          f"incomplete). Report the coverage rate honestly, same as GO/localization.")


if __name__ == "__main__":
    main()
