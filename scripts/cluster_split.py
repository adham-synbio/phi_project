"""
scripts/cluster_split.py

This is the step that determines whether benchmark numbers are defensible
under the Park & Marcotte C3 critique DARPA cites by name in the topic:
naive random pair splitting lets near-identical pathogen protein variants
(multiple flu strains, multiple HIV isolates, etc.) leak across train and
test, which inflates apparent accuracy without testing real generalization.

We cluster ONLY the pathogen side (not human) by sequence identity via
mmseqs2, then assign whole CLUSTERS -- not individual proteins -- to
train or test. A pair's split is entirely determined by which cluster its
pathogen protein falls into.

The human side is deliberately NOT cluster-split: the deployment scenario
is screening a novel pathogen against an already-known human proteome, so
held-out generalization on the human side isn't the claim being tested
here. Repeating human proteins across splits, paired with cluster-disjoint
pathogen proteins, is correct for this evaluation, not a leak.

Requires mmseqs2 on PATH. Install on Colab first:
    !wget -q https://github.com/soedinglab/MMseqs2/releases/latest/download/mmseqs-linux-avx2.tar.gz
    !tar xzf mmseqs-linux-avx2.tar.gz
    import os
    os.environ["PATH"] += ":" + os.path.abspath("mmseqs/bin")
"""

import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

random.seed(42)

try:
    IN_PAIRS = snakemake.input[0]
    OUT_TRAIN = snakemake.output.train
    OUT_TEST = snakemake.output.test
    OUT_CLUSTERS = snakemake.output.clusters
    MIN_SEQ_ID = snakemake.config.get("cluster_min_seq_id", 0.3)
    TEST_FRACTION = snakemake.config.get("cluster_test_fraction", 0.2)
except NameError:
    IN_PAIRS = sys.argv[1] if len(sys.argv) > 1 else "data/curated/human_virus_pairs.tsv"
    OUT_TRAIN = "data/curated/human_virus_pairs_train.tsv"
    OUT_TEST = "data/curated/human_virus_pairs_test.tsv"
    OUT_CLUSTERS = "data/clusters/pathogen_clusters.tsv"
    MIN_SEQ_ID = 0.3
    TEST_FRACTION = 0.2

WORKDIR = Path("/content/mmseqs_local_work")
# IMPORTANT: this must be LOCAL disk, not a Drive-mounted path. Drive's FUSE
# mount doesn't support setting Unix execute permissions, and mmseqs2
# writes + executes a small shell script into its working directory as
# part of easy-cluster -- that silently fails with EACCES (error 13) on
# Drive. Final results are still written to OUT_CLUSTERS/OUT_TRAIN/OUT_TEST
# (Drive paths, for persistence) at the end of main().
WORKDIR.mkdir(parents=True, exist_ok=True)
Path(OUT_CLUSTERS).parent.mkdir(parents=True, exist_ok=True)
FASTA_PATH = WORKDIR / "pathogen_proteins.fasta"
CLUSTER_PREFIX = str(WORKDIR / "clusterRes")
TMP_DIR = str(WORKDIR / "tmp")


def write_pathogen_fasta(df):
    unique = df.drop_duplicates(subset=["pathogen_acc"])[["pathogen_acc", "pathogen_seq"]]
    with open(FASTA_PATH, "w") as f:
        for acc, seq in zip(unique["pathogen_acc"], unique["pathogen_seq"]):
            if isinstance(seq, str) and seq:
                f.write(f">{acc}\n{seq}\n")
    print(f"  wrote {len(unique):,} unique pathogen sequences to {FASTA_PATH}")
    return len(unique)


def run_mmseqs():
    cmd = [
        "mmseqs", "easy-cluster", str(FASTA_PATH), CLUSTER_PREFIX, TMP_DIR,
        "--min-seq-id", str(MIN_SEQ_ID),
        "-c", "0.8", "--cov-mode", "1",
        "-v", "1",
    ]
    print(f"  running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("mmseqs2 FAILED. stdout:\n", result.stdout)
        print("stderr:\n", result.stderr)
        raise RuntimeError(
            "mmseqs2 did not run successfully -- check it's installed and "
            "on PATH (see module docstring for the install command)."
        )
    print("  mmseqs2 clustering complete")


def load_cluster_assignments():
    cluster_file = f"{CLUSTER_PREFIX}_cluster.tsv"
    clusters = pd.read_csv(cluster_file, sep="\t", header=None,
                            names=["cluster_rep", "member_acc"])
    print(f"  {clusters['cluster_rep'].nunique():,} clusters found for "
          f"{len(clusters):,} pathogen proteins at {MIN_SEQ_ID*100:.0f}% identity")
    return clusters


def main():
    df = pd.read_csv(IN_PAIRS, sep="\t")
    print(f"Loaded {len(df):,} pairs ({(df['label']==1).sum():,} positive, "
          f"{(df['label']==0).sum():,} negative)")

    write_pathogen_fasta(df)
    run_mmseqs()
    clusters = load_cluster_assignments()

    cluster_reps = clusters["cluster_rep"].unique().tolist()
    random.shuffle(cluster_reps)
    n_test_clusters = max(1, int(len(cluster_reps) * TEST_FRACTION))
    test_reps = set(cluster_reps[:n_test_clusters])

    clusters["split"] = clusters["cluster_rep"].map(
        lambda r: "test" if r in test_reps else "train"
    )
    clusters.to_csv(OUT_CLUSTERS, sep="\t", index=False)
    print(f"  {len(test_reps):,}/{len(cluster_reps):,} clusters assigned to test "
          f"({TEST_FRACTION*100:.0f}% target)")

    acc_to_split = dict(zip(clusters["member_acc"], clusters["split"]))
    df["split"] = df["pathogen_acc"].map(acc_to_split)

    unmapped = df["split"].isna().sum()
    if unmapped:
        print(f"  WARNING: {unmapped} pairs have a pathogen_acc not found in "
              f"cluster output -- dropping these rather than guessing a split")
        df = df.dropna(subset=["split"])

    train_df = df[df["split"] == "train"].drop(columns=["split"])
    test_df = df[df["split"] == "test"].drop(columns=["split"])

    train_df.to_csv(OUT_TRAIN, sep="\t", index=False)
    test_df.to_csv(OUT_TEST, sep="\t", index=False)

    print(f"Wrote {OUT_TRAIN}: {len(train_df):,} pairs "
          f"({(train_df['label']==1).sum():,} positive, {(train_df['label']==0).sum():,} negative)")
    print(f"Wrote {OUT_TEST}: {len(test_df):,} pairs "
          f"({(test_df['label']==1).sum():,} positive, {(test_df['label']==0).sum():,} negative)")

    train_clusters = set(clusters[clusters["split"] == "train"]["cluster_rep"])
    test_clusters = set(clusters[clusters["split"] == "test"]["cluster_rep"])
    overlap = train_clusters & test_clusters
    print(f"  cluster overlap sanity check: {len(overlap)} clusters in both splits (must be 0)")
    if overlap:
        raise RuntimeError("Cluster overlap detected between train/test -- this "
                            "should be impossible and means the split logic has a bug.")


if __name__ == "__main__":
    main()
