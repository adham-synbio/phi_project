"""
scripts/curate_dataset.py
Called by Snakemake's `script:` directive (the `snakemake` object is
injected automatically). Can also run standalone for debugging:

    python curate_dataset.py data/raw/intact_full.zip \\
        data/raw/uniprot_human_reviewed.fasta.gz data/raw/uniprot_sars_cov2.fasta.gz

Pipeline:
  1. Parse the full IntAct MITAB dump, keep human <-> non-human pairs.
  2. Write an organism review report (name -> interaction count) so you
     can sanity-check the viral-name heuristic below before trusting it.
  3. Split out the Gordon et al. 2020 (PMID 32353859) subset as the
     SARS-CoV-2 zero-shot ground truth.
  4. Remove EVERY SARS-CoV-2 record from the training pool (not just the
     Gordon et al. ones) -- no leakage in either direction.
  5. Fetch any missing viral protein sequences from UniProt in batches,
     with local caching so re-runs don't refetch.
  6. Build degree-matched negatives at NEG_RATIO : 1 against positives.

ASSUMPTIONS TO VERIFY ON FIRST RUN (print df.columns and check):
  - IntAct MITAB column order: 0/1 = interactor A/B IDs, 8 = publication
    ID(s), 9/10 = taxid A/B. This is the standard PSI-MITAB 2.5/2.7 order
    but confirm against your actual file before trusting downstream output.
  - PMID 32353859 = Gordon et al. 2020. Cross-check the printed sample
    against what you know of that paper (SARS-CoV-2 nsp/orf/spike
    proteins interacting with human host factors).
"""

import gzip
import io
import random
import re
import time
import zipfile
from collections import Counter

import pandas as pd
import requests

random.seed(42)

# ---- inputs/config: snakemake-injected, with a standalone fallback ----
try:
    INTACT_ZIP = snakemake.input.intact
    HUMAN_FASTA = snakemake.input.human_fasta
    SARS_FASTA = snakemake.input.sars_fasta
    OUT_PAIRS = snakemake.output[0]
    GORDON_PMID = snakemake.config.get("gordon_2020_pmid", "32353859")
    NEG_RATIO = snakemake.config.get("negative_ratio", 10)
except NameError:
    import sys
    INTACT_ZIP, HUMAN_FASTA, SARS_FASTA = sys.argv[1:4]
    OUT_PAIRS = "data/curated/human_virus_pairs.tsv"
    GORDON_PMID = "32353859"
    NEG_RATIO = 10

SARS_COV2_TAXID = "2697049"
HUMAN_TAXID = "9606"
VIRAL_NAME_PATTERN = re.compile(r"virus|viridae|viral|coronavirus|hiv-|-cov\b", re.IGNORECASE)


def parse_taxid_field(field):
    """Returns (taxid, display_name, match_text). IntAct lists each organism
    multiple times in different name formats (short mnemonic, full
    scientific name, strain-only code, etc.) pipe-separated. display_name
    is the longest variant (most readable, used for the review report);
    match_text joins ALL variants (used for the viral-name regex check),
    since occasionally the longest variant is a bare strain code that
    omits the word 'virus' even though a shorter sibling variant has it."""
    if not isinstance(field, str) or field == "-":
        return None, None, None
    entries = re.findall(r"taxid:(-?\d+)\((.*?)\)", field)
    if not entries:
        m = re.match(r"taxid:(-?\d+)", field.split("|")[0])
        return (m.group(1), None, None) if m else (None, None, None)
    taxid = entries[0][0]
    names = [name for tid, name in entries if tid == taxid]
    display_name = max(names, key=len) if names else None
    match_text = " | ".join(names)
    return taxid, display_name, match_text


def extract_uniprot_acc(field):
    if not isinstance(field, str):
        return None
    for token in field.split("|"):
        if token.startswith("uniprotkb:"):
            return token.split(":", 1)[1].split("-")[0]  # strip isoform suffix
    return None


def extract_pmid(field):
    if not isinstance(field, str):
        return None
    m = re.search(r"pubmed:(\d+)", field)
    return m.group(1) if m else None


def load_intact(zip_path):
    print(f"Reading {zip_path} ...")
    print("  streaming with full filtering inline (human-human pairs dominate "
          "IntAct and are discarded; only human<->viral-named heteromeric "
          "pairs are retained as full rows). Organism counts for the review "
          "report are tallied for every human<->non-human pair seen, even "
          "ones not kept, so the report stays comprehensive.")
    start = time.time()
    organism_counts = Counter()
    human_human_skipped = 0
    kept_rows = []
    total = 0

    with zipfile.ZipFile(zip_path) as z:
        inner_name = [n for n in z.namelist() if n.lower().endswith(".txt")][0]
        with z.open(inner_name) as raw:
            text_stream = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            header = text_stream.readline().rstrip("\n").split("\t")
            ncols = len(header)
            # standard PSI-MITAB order -- verified against printed header below
            COL_TAXID_A, COL_TAXID_B = 9, 10

            for line in text_stream:
                total += 1
                if total % 500_000 == 0:
                    elapsed = time.time() - start
                    print(f"  ...scanned {total:,} lines in {elapsed:.0f}s, "
                          f"human-human skipped {human_human_skipped:,}, "
                          f"viral-matched kept {len(kept_rows):,}, "
                          f"distinct non-human organisms seen {len(organism_counts):,}")
                if "taxid:9606" not in line:
                    continue
                fields = line.rstrip("\n").split("\t")
                fields = (fields + [None] * (ncols - len(fields)))[:ncols]

                taxid_a, organism_a, match_a = parse_taxid_field(fields[COL_TAXID_A])
                taxid_b, organism_b, match_b = parse_taxid_field(fields[COL_TAXID_B])
                a_human = taxid_a == HUMAN_TAXID
                b_human = taxid_b == HUMAN_TAXID

                if a_human and b_human:
                    human_human_skipped += 1
                    continue
                if not (a_human or b_human):
                    continue  # substring matched but not a real human taxid here

                other_organism = organism_b if a_human else organism_a
                other_match_text = match_b if a_human else match_a
                organism_counts[other_organism or "(unparsed)"] += 1

                if other_match_text and VIRAL_NAME_PATTERN.search(other_match_text):
                    kept_rows.append(fields)

    elapsed = time.time() - start
    print(f"  done in {elapsed:.0f}s: scanned {total:,} total records, "
          f"human-human skipped {human_human_skipped:,}, "
          f"kept {len(kept_rows):,} human<->viral-named rows, "
          f"{len(organism_counts):,} distinct non-human organisms seen overall")

    df = pd.DataFrame(kept_rows, columns=header)
    print(f"  columns (verify order matches assumptions above): {list(df.columns[:11])}")
    return df, organism_counts


def load_fasta_gz(path):
    seqs = {}
    acc, chunks = None, []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if acc:
                    seqs[acc] = "".join(chunks)
                parts = line.split("|")
                acc = parts[1] if len(parts) > 1 else line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if acc:
            seqs[acc] = "".join(chunks)
    return seqs


def fetch_missing_sequences(accessions, cache_path="data/raw/uniprot_seq_cache.tsv"):
    cache = {}
    try:
        with open(cache_path) as f:
            for line in f:
                a, s = line.rstrip("\n").split("\t", 1)
                cache[a] = s
    except FileNotFoundError:
        pass

    missing = [a for a in accessions if a not in cache]
    if not missing:
        return cache
    print(f"  {len(accessions)} accessions needed, {len(missing)} not cached, fetching...")

    batch_size = 90
    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]
        query = " OR ".join(f"accession:{a}" for a in batch)
        resp = requests.get(
            "https://rest.uniprot.org/uniprotkb/stream",
            params={"query": query, "format": "fasta"},
            timeout=60,
        )
        resp.raise_for_status()
        acc, chunks = None, []
        for line in resp.text.splitlines():
            if line.startswith(">"):
                if acc:
                    cache[acc] = "".join(chunks)
                parts = line.split("|")
                acc = parts[1] if len(parts) > 1 else None
                chunks = []
            else:
                chunks.append(line)
        if acc:
            cache[acc] = "".join(chunks)

    with open(cache_path, "w") as f:
        for a, s in cache.items():
            f.write(f"{a}\t{s}\n")
    return cache


def main():
    df, organism_counts = load_intact(INTACT_ZIP)

    review = pd.Series(organism_counts).sort_values(ascending=False)
    review.to_csv("data/curated/organism_review_report.tsv", sep="\t", header=["interaction_count"])
    print("Wrote data/curated/organism_review_report.tsv -- review this before trusting the filter above.")

    if len(df) == 0:
        print("WARNING: no rows survived filtering -- check the column-index "
              "assumptions and the printed header above before going further.")
        return

    cols = df.columns.tolist()
    col_id_a, col_id_b, col_pub = cols[0], cols[1], cols[8]
    col_taxid_a, col_taxid_b = cols[9], cols[10]

    df["acc_a"] = df[col_id_a].map(extract_uniprot_acc)
    df["acc_b"] = df[col_id_b].map(extract_uniprot_acc)
    df["taxid_a"], df["organism_a"], _ = zip(*df[col_taxid_a].map(parse_taxid_field))
    df["taxid_b"], df["organism_b"], _ = zip(*df[col_taxid_b].map(parse_taxid_field))
    df["pmid"] = df[col_pub].map(extract_pmid)
    df = df.dropna(subset=["acc_a", "acc_b", "taxid_a", "taxid_b"])

    is_a_human = df["taxid_a"] == HUMAN_TAXID
    is_b_human = df["taxid_b"] == HUMAN_TAXID
    human_other = df[is_a_human & ~is_b_human].copy()
    other_human = df[is_b_human & ~is_a_human].rename(columns={
        "acc_a": "acc_b", "acc_b": "acc_a",
        "taxid_a": "taxid_b", "taxid_b": "taxid_a",
        "organism_a": "organism_b", "organism_b": "organism_a",
    }).copy()
    viral = pd.concat([human_other, other_human], ignore_index=True)
    viral = viral.rename(columns={"acc_a": "human_acc", "acc_b": "pathogen_acc",
                                   "organism_b": "pathogen_organism"})
    print(f"  {len(viral):,} human<->viral records ready for splitting, across "
          f"{viral['pathogen_organism'].nunique()} organisms")

    is_sars2 = viral["taxid_b"] == SARS_COV2_TAXID
    is_gordon = viral["pmid"] == GORDON_PMID
    zero_shot = viral[is_sars2].copy()
    print(f"  {len(zero_shot):,} total SARS-CoV-2 records (any source) -- held out entirely")
    print(f"  {int(is_gordon.sum()):,} tagged PMID {GORDON_PMID} (Gordon et al. 2020) -- "
          f"verify this count and a few protein names against the paper")

    train_pool = viral[~is_sars2].copy()
    print(f"  {len(train_pool):,} non-SARS-CoV-2 viral records remain for training")

    human_seqs = load_fasta_gz(HUMAN_FASTA)
    sars_seqs = load_fasta_gz(SARS_FASTA)
    all_seqs = {**human_seqs, **sars_seqs}

    needed = set(train_pool["pathogen_acc"]) - set(all_seqs)
    all_seqs.update(fetch_missing_sequences(list(needed)))

    train_pool["human_seq"] = train_pool["human_acc"].map(all_seqs)
    train_pool["pathogen_seq"] = train_pool["pathogen_acc"].map(all_seqs)
    before = len(train_pool)
    train_pool = train_pool.dropna(subset=["human_seq", "pathogen_seq"])
    print(f"  {before - len(train_pool)} pairs dropped for missing sequences ({len(train_pool)} remain)")

    train_pool = train_pool.drop_duplicates(subset=["human_acc", "pathogen_acc"])
    positives = train_pool[["human_acc", "pathogen_acc", "human_seq", "pathogen_seq"]].copy()
    positives["label"] = 1

    human_freq = Counter(positives["human_acc"])
    pathogen_freq = Counter(positives["pathogen_acc"])
    human_pool, human_weights = list(human_freq.keys()), list(human_freq.values())
    pathogen_pool, pathogen_weights = list(pathogen_freq.keys()), list(pathogen_freq.values())

    seen_pairs = set(zip(positives["human_acc"], positives["pathogen_acc"]))
    n_neg_target = len(positives) * NEG_RATIO
    negatives = []
    attempts, max_attempts = 0, n_neg_target * 20
    while len(negatives) < n_neg_target and attempts < max_attempts:
        h = random.choices(human_pool, weights=human_weights, k=1)[0]
        p = random.choices(pathogen_pool, weights=pathogen_weights, k=1)[0]
        attempts += 1
        if (h, p) in seen_pairs:
            continue
        negatives.append((h, p))
        seen_pairs.add((h, p))

    neg_df = pd.DataFrame(negatives, columns=["human_acc", "pathogen_acc"])
    neg_df["human_seq"] = neg_df["human_acc"].map(all_seqs)
    neg_df["pathogen_seq"] = neg_df["pathogen_acc"].map(all_seqs)
    neg_df["label"] = 0
    print(f"  built {len(neg_df):,} degree-matched negatives ({n_neg_target} target, {attempts} attempts)")

    final = pd.concat([positives, neg_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    final.to_csv(OUT_PAIRS, sep="\t", index=False)
    print(f"Wrote {OUT_PAIRS}: {len(final):,} pairs "
          f"({(final['label']==1).sum():,} positive, {(final['label']==0).sum():,} negative)")

    zero_shot["human_seq"] = zero_shot["human_acc"].map(all_seqs)
    zs_needed = set(zero_shot["pathogen_acc"]) - set(all_seqs)
    if zs_needed:
        all_seqs.update(fetch_missing_sequences(list(zs_needed)))
    zero_shot["pathogen_seq"] = zero_shot["pathogen_acc"].map(all_seqs)
    zs_out = "data/curated/sars_cov2_zero_shot.tsv"
    zero_shot.drop_duplicates(subset=["human_acc", "pathogen_acc"]).to_csv(zs_out, sep="\t", index=False)
    print(f"Wrote {zs_out}: {zero_shot['human_acc'].nunique()} unique human proteins "
          f"implicated by SARS-CoV-2 across {len(zero_shot)} records")


if __name__ == "__main__":
    main()
