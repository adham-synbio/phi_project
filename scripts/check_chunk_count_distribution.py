"""
scripts/check_chunk_count_distribution.py

Diagnostic: how many proteins in the chunk-embedding cache have MORE real
chunks than max_chunks=8 allows -- i.e. how many are still silently
truncated even in the "keep chunks separate" pipeline. Cross-references
against the 3,574 multi-chunk-both-sides test pairs specifically, since
that's the subset MIL max-pool still underperforms on (0.564 AUROC vs
~0.70 elsewhere).

No model loading, no GPU needed -- just reads chunk counts out of the
H5 files' dataset shapes (fast, cheap, all this needs is Drive I/O).
"""

import h5py
import numpy as np
import pandas as pd

TEST_TSV = "data/curated/human_virus_pairs_test.tsv"
HUMAN_H5 = "embeddings/human_chunks_full.h5"
VIRAL_H5 = "embeddings/viral_chunks_full.h5"
MAX_CHUNKS = 8


def get_chunk_counts(h5_path):
    """Returns {accession: real_chunk_count}, reading dataset shape only
    (arr.shape[0]) -- doesn't load the actual embedding data into memory."""
    counts = {}
    with h5py.File(h5_path, "r") as f:
        for k in f.keys():
            counts[k] = f[k].shape[0]
    return counts


def summarize(counts, label):
    vals = np.array(list(counts.values()))
    n_total = len(vals)
    n_over_cap = int((vals > MAX_CHUNKS).sum())
    print(f"\n{label}: {n_total:,} proteins total")
    print(f"  chunk count distribution: min={vals.min()}, median={int(np.median(vals))}, "
          f"max={vals.max()}, mean={vals.mean():.2f}")
    print(f"  {n_over_cap:,} proteins ({100*n_over_cap/n_total:.1f}%) have MORE than "
          f"{MAX_CHUNKS} real chunks -- these are TRUNCATED even in the chunk cache")
    if n_over_cap:
        over = vals[vals > MAX_CHUNKS]
        print(f"    of those, chunk counts range {over.min()}-{over.max()}, "
              f"median {int(np.median(over))}")
        # how many chunks get silently dropped, on average, for the truncated ones
        dropped = over - MAX_CHUNKS
        print(f"    average chunks silently dropped per truncated protein: {dropped.mean():.1f}")
    return vals, n_over_cap


def main():
    human_counts = get_chunk_counts(HUMAN_H5)
    viral_counts = get_chunk_counts(VIRAL_H5)

    human_vals, human_over = summarize(human_counts, "Human proteins")
    viral_vals, viral_over = summarize(viral_counts, "Viral proteins")

    # Now specifically look at the 3,574 test pairs where both sides are
    # "multi-chunk" (>1 real chunk) -- the subset MIL max-pool still
    # underperforms on. How many of THOSE specifically involve a
    # truncated (>8 chunk) protein on at least one side?
    test_df = pd.read_csv(TEST_TSV, sep="\t")
    test_df = test_df[
        test_df["human_acc"].isin(human_counts) & test_df["pathogen_acc"].isin(viral_counts)
    ].copy()

    test_df["human_nchunks"] = test_df["human_acc"].map(human_counts)
    test_df["viral_nchunks"] = test_df["pathogen_acc"].map(viral_counts)

    both_multi = (test_df["human_nchunks"] > 1) & (test_df["viral_nchunks"] > 1)
    subset = test_df[both_multi]
    print(f"\n--- Cross-reference with the 6.4% multi-chunk-both-sides test subset ---")
    print(f"{len(subset):,} pairs (should match the known 3,574)")

    either_truncated = (subset["human_nchunks"] > MAX_CHUNKS) | (subset["viral_nchunks"] > MAX_CHUNKS)
    both_truncated = (subset["human_nchunks"] > MAX_CHUNKS) & (subset["viral_nchunks"] > MAX_CHUNKS)
    print(f"  {either_truncated.sum():,} / {len(subset):,} pairs ({100*either_truncated.mean():.1f}%) "
          f"have at least one side truncated beyond max_chunks={MAX_CHUNKS}")
    print(f"  {both_truncated.sum():,} / {len(subset):,} pairs ({100*both_truncated.mean():.1f}%) "
          f"have BOTH sides truncated")

    if either_truncated.sum() > 0:
        print(f"\n  --> If this is a large fraction of the underperforming subset, raising "
              f"max_chunks is a promising, targeted next step.")
    else:
        print(f"\n  --> Truncation is NOT the bottleneck here -- the underperforming pairs "
              f"already have all their real chunks available under the current cap. "
              f"The gap likely lies elsewhere (e.g. the scoring MLP itself, or the amount "
              f"of training data available for these less-common multi-domain cases).")

    # Also show the breakdown restricted to just the still-failing subset,
    # to make the comparison concrete
    print(f"\n  For context, chunk count stats within just this 3,574-pair subset:")
    print(f"    human side: median={int(subset['human_nchunks'].median())}, "
          f"max={int(subset['human_nchunks'].max())}")
    print(f"    viral side: median={int(subset['viral_nchunks'].median())}, "
          f"max={int(subset['viral_nchunks'].max())}")


if __name__ == "__main__":
    main()
