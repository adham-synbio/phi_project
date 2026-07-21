"""
scripts/create_validation_split.py

Carves a validation set out of the existing TRAINING data, using the
mmseqs2 cluster assignments already computed by cluster_split.py
(data/clusters/pathogen_clusters.tsv). The original split only produced
train/test -- no validation set was ever built, which is why early
stopping / best-checkpoint selection in finetune_lora_go.py (and
similar) had no choice but to peek at the test set.

METHOD: pathogen_clusters.tsv already has a 'split' column (train/test)
per cluster, from the original clustering run. We take a random subset
of clusters CURRENTLY LABELED 'train' and relabel them 'val' -- this
preserves the same cluster-disjoint guarantee the original split had
(whole clusters move together, so near-identical pathogen variants can't
end up split across train and val), one level down. The TEST set and its
clusters are never touched.

Selection targets a target fraction of TRAIN PAIRS (not train clusters)
ending up in validation, since cluster sizes vary a lot (see the earlier
diagnostic: P0DTD1-style entries dominate some clusters) -- picking by
cluster count alone could produce a wildly over- or under-sized val set.

Outputs (originals are left completely untouched):
  data/curated/human_virus_pairs_train_v2.tsv  (train minus val pairs)
  data/curated/human_virus_pairs_val.tsv        (the new validation set)
  data/clusters/pathogen_clusters_v2.tsv        (updated split column,
                                                  for provenance/reuse)
"""

import os
import sys

import numpy as np
import pandas as pd

try:
    CLUSTERS_TSV = snakemake.input.clusters
    TRAIN_TSV = snakemake.input.train
    OUT_TRAIN_V2 = snakemake.output.train_v2
    OUT_VAL = snakemake.output.val
    OUT_CLUSTERS_V2 = snakemake.output.clusters_v2
    VAL_FRACTION = snakemake.config.get("val_fraction", 0.12)
    SEED = snakemake.config.get("val_split_seed", 42)
except NameError:
    CLUSTERS_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/clusters/pathogen_clusters.tsv"
    TRAIN_TSV = sys.argv[2] if len(sys.argv) > 2 else "data/curated/human_virus_pairs_train.tsv"
    OUT_TRAIN_V2 = sys.argv[3] if len(sys.argv) > 3 else "data/curated/human_virus_pairs_train_v2.tsv"
    OUT_VAL = sys.argv[4] if len(sys.argv) > 4 else "data/curated/human_virus_pairs_val.tsv"
    OUT_CLUSTERS_V2 = sys.argv[5] if len(sys.argv) > 5 else "data/clusters/pathogen_clusters_v2.tsv"
    VAL_FRACTION = float(sys.argv[6]) if len(sys.argv) > 6 else 0.12
    SEED = int(sys.argv[7]) if len(sys.argv) > 7 else 42
    print(f"Standalone mode: clusters={CLUSTERS_TSV}, train={TRAIN_TSV}")
    print(f"  train_v2 -> {OUT_TRAIN_V2}")
    print(f"  val -> {OUT_VAL}")
    print(f"  clusters_v2 -> {OUT_CLUSTERS_V2}")
    print(f"  target val_fraction={VAL_FRACTION}, seed={SEED}")

os.makedirs(os.path.dirname(OUT_TRAIN_V2) or ".", exist_ok=True)


def main():
    clusters_df = pd.read_csv(CLUSTERS_TSV, sep="\t")
    print(f"Loaded {len(clusters_df):,} cluster-membership rows "
          f"({clusters_df['cluster_rep'].nunique():,} unique clusters)")

    split_counts = clusters_df.groupby("split")["member_acc"].nunique()
    print(f"  cluster-member split counts (proteins): {dict(split_counts)}")

    train_clusters_df = clusters_df[clusters_df["split"] == "train"]
    train_cluster_reps = sorted(train_clusters_df["cluster_rep"].unique())
    print(f"  {len(train_cluster_reps):,} unique clusters currently in train")

    train_df = pd.read_csv(TRAIN_TSV, sep="\t")
    print(f"Loaded {len(train_df):,} training pairs")

    # Map each pathogen_acc in the train pairs TSV to its cluster_rep, so
    # we know how many PAIRS (not just proteins) each cluster is worth --
    # this is what determines val set SIZE, since cluster sizes vary a lot.
    acc_to_cluster = dict(zip(clusters_df["member_acc"], clusters_df["cluster_rep"]))
    train_df["cluster_rep"] = train_df["pathogen_acc"].map(acc_to_cluster)

    n_unmapped = train_df["cluster_rep"].isna().sum()
    if n_unmapped:
        print(f"  WARNING: {n_unmapped:,} training pairs have a pathogen_acc not "
              f"found in the cluster mapping -- these will stay in train "
              f"unconditionally (can't be cluster-assigned to val safely)")

    pairs_per_cluster = train_df.groupby("cluster_rep").size().to_dict()

    # Shuffle train clusters, greedily add to val set until we hit the
    # target fraction of TRAIN PAIRS (not clusters).
    rng = np.random.RandomState(SEED)
    shuffled_clusters = list(train_cluster_reps)
    rng.shuffle(shuffled_clusters)

    total_train_pairs = len(train_df)
    target_val_pairs = int(total_train_pairs * VAL_FRACTION)

    val_clusters = set()
    running_val_pairs = 0
    for c in shuffled_clusters:
        if running_val_pairs >= target_val_pairs:
            break
        val_clusters.add(c)
        running_val_pairs += pairs_per_cluster.get(c, 0)

    print(f"\nSelected {len(val_clusters):,} / {len(train_cluster_reps):,} train clusters "
          f"for validation, covering ~{running_val_pairs:,} pairs "
          f"(target was {target_val_pairs:,}, {VAL_FRACTION*100:.0f}% of {total_train_pairs:,})")

    is_val = train_df["cluster_rep"].isin(val_clusters)
    val_df = train_df[is_val].drop(columns=["cluster_rep"])
    train_v2_df = train_df[~is_val].drop(columns=["cluster_rep"])

    print(f"\nFinal split: train_v2={len(train_v2_df):,} pairs "
          f"({int(train_v2_df.shape[0])}), val={len(val_df):,} pairs")
    print(f"  train_v2 positive rate: {train_v2_df['label'].mean():.4f}")
    print(f"  val positive rate: {val_df['label'].mean():.4f}")

    # Sanity check: no cluster should appear in both train_v2 and val
    train_v2_accs = set(train_v2_df["pathogen_acc"].map(acc_to_cluster).dropna())
    val_accs = set(val_df["pathogen_acc"].map(acc_to_cluster).dropna())
    overlap = train_v2_accs & val_accs
    print(f"\n  [sanity check] cluster overlap between train_v2 and val: {len(overlap)} "
          f"(MUST be 0)")
    if overlap:
        raise RuntimeError(
            f"Cluster overlap detected between train_v2 and val ({len(overlap)} "
            f"clusters) -- the split logic has a bug, do not use these files."
        )

    val_df.to_csv(OUT_VAL, sep="\t", index=False)
    train_v2_df.to_csv(OUT_TRAIN_V2, sep="\t", index=False)
    print(f"\nWrote {OUT_TRAIN_V2}")
    print(f"Wrote {OUT_VAL}")

    # Update cluster provenance file too, for anyone who wants to trace
    # which clusters are now val vs train
    clusters_v2_df = clusters_df.copy()
    clusters_v2_df.loc[clusters_v2_df["cluster_rep"].isin(val_clusters), "split"] = "val"
    clusters_v2_df.to_csv(OUT_CLUSTERS_V2, sep="\t", index=False)
    print(f"Wrote {OUT_CLUSTERS_V2} (split column updated: train clusters moved to val)")

    print(f"\nNOTE: the original {TRAIN_TSV} and the test TSV are UNTOUCHED -- "
          f"this only adds new files. Scripts need to be pointed at "
          f"{OUT_TRAIN_V2} (as the new training set) and {OUT_VAL} (for "
          f"early-stopping/best-checkpoint selection) going forward for "
          f"any run where a validation set matters.")


if __name__ == "__main__":
    main()
