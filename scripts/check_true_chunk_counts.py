"""
scripts/check_true_chunk_counts.py

CORRECTED version of check_chunk_count_distribution.py.

The previous check read chunk counts from the H5 cache -- but
extract_chunk_embeddings.py already caps chunks at MAX_CHUNKS=8 BEFORE
writing to the H5 file:

    chunks = chunks[:MAX_CHUNKS]  # cap for batch-memory reasons

So the H5 file can structurally never show a chunk count above 8,
regardless of true protein length. Reading shape[0] from the cache to
check "how many exceed the cap" was checking already-truncated data
against itself -- guaranteed to always report 0% truncated. That was a
bug in the diagnostic, not a real answer.

This version computes the TRUE chunk count directly from sequence length
(ceil(len(seq) / esm2_max_length)), independent of the cache, to find out
how many proteins actually lose real chunks to the cap.
"""

import math

import h5py
import pandas as pd

TRAIN_TSV = "data/curated/human_virus_pairs_train.tsv"
TEST_TSV = "data/curated/human_virus_pairs_test.tsv"
HUMAN_H5 = "embeddings/human_chunks_full.h5"
VIRAL_H5 = "embeddings/viral_chunks_full.h5"
MAX_CHUNKS = 8
ESM2_MAX_LENGTH = 512  # must match esm2_max_length in config/full.yaml -- verify before trusting output


def collect_sequences(files, acc_col, seq_col):
    seqs = {}
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=[acc_col, seq_col])
        for acc, seq in zip(df[acc_col], df[seq_col]):
            if isinstance(seq, str) and seq and acc not in seqs:
                seqs[acc] = seq
    return seqs


def true_chunk_count(seq_len, max_length):
    return math.ceil(seq_len / max_length)


def main():
    print(f"Using ESM2_MAX_LENGTH={ESM2_MAX_LENGTH} -- CONFIRM this matches "
          f"esm2_max_length in config/full.yaml before trusting this output.\n")

    human_seqs = collect_sequences([TRAIN_TSV, TEST_TSV], "human_acc", "human_seq")
    viral_seqs = collect_sequences([TRAIN_TSV, TEST_TSV], "pathogen_acc", "pathogen_seq")

    human_true = {acc: true_chunk_count(len(s), ESM2_MAX_LENGTH) for acc, s in human_seqs.items()}
    viral_true = {acc: true_chunk_count(len(s), ESM2_MAX_LENGTH) for acc, s in viral_seqs.items()}

    human_over = {acc: n for acc, n in human_true.items() if n > MAX_CHUNKS}
    viral_over = {acc: n for acc, n in viral_true.items() if n > MAX_CHUNKS}

    print(f"Human: {len(human_true):,} proteins, {len(human_over):,} "
          f"({100*len(human_over)/len(human_true):.1f}%) truly exceed {MAX_CHUNKS} chunks")
    if human_over:
        vals = sorted(human_over.values())
        print(f"  true chunk counts for these: min={vals[0]}, median={vals[len(vals)//2]}, max={vals[-1]}")
        print(f"  worst offenders: {sorted(human_over.items(), key=lambda x: -x[1])[:5]}")

    print(f"\nViral: {len(viral_true):,} proteins, {len(viral_over):,} "
          f"({100*len(viral_over)/len(viral_true):.1f}%) truly exceed {MAX_CHUNKS} chunks")
    if viral_over:
        vals = sorted(viral_over.values())
        print(f"  true chunk counts for these: min={vals[0]}, median={vals[len(vals)//2]}, max={vals[-1]}")
        print(f"  worst offenders: {sorted(viral_over.items(), key=lambda x: -x[1])[:5]}")

    # Cross-reference with the 3,574 multi-chunk-both-sides test subset
    test_df = pd.read_csv(TEST_TSV, sep="\t")
    test_df = test_df[
        test_df["human_acc"].isin(human_true) & test_df["pathogen_acc"].isin(viral_true)
    ].copy()
    test_df["human_true_n"] = test_df["human_acc"].map(human_true)
    test_df["viral_true_n"] = test_df["pathogen_acc"].map(viral_true)

    both_multi = (test_df["human_true_n"] > 1) & (test_df["viral_true_n"] > 1)
    subset = test_df[both_multi]
    print(f"\n--- Cross-reference with multi-chunk-both-sides test subset ---")
    print(f"{len(subset):,} pairs (compare to known 3,574 -- note this uses TRUE "
          f"chunk count, so the exact count may shift slightly vs the h5-based one)")

    either_over = (subset["human_true_n"] > MAX_CHUNKS) | (subset["viral_true_n"] > MAX_CHUNKS)
    print(f"  {either_over.sum():,} / {len(subset):,} pairs ({100*either_over.mean():.1f}%) "
          f"have at least one side TRULY exceeding {MAX_CHUNKS} chunks (real truncation)")

    if either_over.sum() / max(len(subset), 1) > 0.15:
        print(f"\n  --> Meaningful fraction truncated. Raising max_chunks is a well-targeted "
              f"next step -- worth re-running extraction with a higher cap.")
    elif either_over.sum() > 0:
        print(f"\n  --> Some truncation present but a minority of the subset. Raising "
              f"max_chunks could still help partially, but isn't likely the whole story.")
    else:
        print(f"\n  --> No truncation at all in this subset -- confirms the cap genuinely "
              f"isn't the bottleneck here. The gap is likely data volume (fewer positive "
              f"examples for multi-domain pairs) or scoring-MLP capacity, not chunk coverage.")


if __name__ == "__main__":
    main()
