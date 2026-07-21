"""
scripts/build_biogrid_network_features.py

Builds human-human PPI network features (centrality + optional node2vec
embeddings) from a locally-downloaded BioGRID tab3 file, for the human
proteins already in our train/test set.

WHY THIS NEEDS A MANUAL DOWNLOAD STEP FIRST:
BioGRID's bulk downloads require accepting terms through their web UI
(https://downloads.thebiogrid.org/BioGRID) -- there's no unauthenticated
programmatic fetch available. Before running this script:
  1. Go to https://downloads.thebiogrid.org/BioGRID
  2. Download the current BIOGRID-ORGANISM-Homo_sapiens-*.tab3.txt.gz release
  3. Unzip and place it at data/raw/biogrid_human.tab3.txt

WHY tab3 FORMAT SPECIFICALLY: it includes 'SWISS-PROT Accessions Interactor
A/B' columns directly, so we can build the graph using the exact same
UniProt accessions already used everywhere else in this pipeline -- no
separate Entrez/gene-symbol-to-UniProt mapping step needed, which removes
a real source of silent mismatches.

CIRCULARITY WARNING (read before trusting any AUROC gain from these
features): our negative sampling was degree-matched specifically to
prevent the model from learning "high-degree protein = interactor" as a
shortcut. Raw degree centrality risks reintroducing exactly that
shortcut. Betweenness centrality and clustering coefficient capture
network *position/role* rather than raw connectivity count, and are less
directly cancelled out by degree-matched negatives -- but still verify
any AUROC gain holds under ablation (with vs. without these features, on
the same held-out test set) before believing it reflects real biology
rather than a re-opened data leak.

Output: results/annotation/human_network_features.tsv
  columns: human_acc, degree, betweenness, closeness, clustering_coef,
           in_biogrid (bool -- proteins not found in BioGRID get 0s and
           in_biogrid=False, an explicit "missing" signal, not an assumed
           zero-connectivity claim)
"""

import os
import sys

import networkx as nx
import pandas as pd

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    BIOGRID_TAB3 = snakemake.input.biogrid
    OUT_FEATURES = snakemake.output.features
    COMPUTE_BETWEENNESS = snakemake.config.get("compute_betweenness", True)
except NameError:
    TRAIN_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/human_virus_pairs_train.tsv"
    TEST_TSV = sys.argv[2] if len(sys.argv) > 2 else "data/curated/human_virus_pairs_test.tsv"
    BIOGRID_TAB3 = sys.argv[3] if len(sys.argv) > 3 else "data/raw/biogrid_human.tab3.txt"
    OUT_FEATURES = sys.argv[4] if len(sys.argv) > 4 else "results/annotation/human_network_features.tsv"
    COMPUTE_BETWEENNESS = True
    print(f"Standalone mode: biogrid={BIOGRID_TAB3}")
    print(f"  output -> {OUT_FEATURES}")

os.makedirs(os.path.dirname(OUT_FEATURES) or ".", exist_ok=True)


def collect_unique_human_accessions(files):
    accs = set()
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=["human_acc"])
        accs.update(df["human_acc"].dropna().unique())
    return sorted(accs)


def load_biogrid_edges(tab3_path):
    """Reads BioGRID tab3 format, extracts (SWISS-PROT acc A, SWISS-PROT
    acc B) edges. A single BioGRID interactor entry can list multiple
    SWISS-PROT accessions separated by '|' -- we take the first as primary,
    consistent with how most downstream tools handle this field.

    IMPORTANT: BioGRID's organism-split files (e.g. the Homo_sapiens file)
    can include interactions where only ONE side is actually human -- e.g.
    a human-SARS-CoV-2 interaction may appear in the Homo_sapiens file
    because a human protein is one of the two interactors. If we don't
    filter explicitly, viral proteins could silently leak into what's
    supposed to be a pure human-human network and corrupt the centrality
    features (a viral protein masquerading as a human neighbor). So we
    filter directly on the 'Organism Name Interactor A/B' columns, requiring
    BOTH sides to be Homo sapiens, rather than trusting the filename."""
    if not os.path.exists(tab3_path):
        raise FileNotFoundError(
            f"{tab3_path} not found. This file must be downloaded manually first -- "
            f"see the module docstring for the exact steps (BioGRID requires "
            f"accepting terms through their web UI, no programmatic fetch available)."
        )

    df = pd.read_csv(tab3_path, sep="\t", low_memory=False)
    col_a = "SWISS-PROT Accessions Interactor A"
    col_b = "SWISS-PROT Accessions Interactor B"
    org_col_a = "Organism Name Interactor A"
    org_col_b = "Organism Name Interactor B"
    missing = [c for c in (col_a, col_b, org_col_a, org_col_b) if c not in df.columns]
    if missing:
        raise RuntimeError(
            f"Expected columns {missing} not found in {tab3_path}. "
            f"Columns present: {list(df.columns)[:20]}... "
            f"Confirm this is a tab3-format download, not tab2 or MITAB, and "
            f"check for a slightly different organism-column naming in this release."
        )

    n_before = len(df)
    both_human = (df[org_col_a] == "Homo sapiens") & (df[org_col_b] == "Homo sapiens")
    n_cross_species = int((~both_human).sum())
    if n_cross_species:
        print(f"  FILTERED OUT {n_cross_species:,} / {n_before:,} records where at least "
              f"one side is NOT Homo sapiens (e.g. human-virus interactions that "
              f"appear in this organism-split file) -- these do not belong in a "
              f"pure human-human network and would have corrupted centrality features.")
    df = df[both_human]

    def first_acc(val):
        if not isinstance(val, str) or val == "-":
            return None
        return val.split("|")[0].strip()

    df["acc_a"] = df[col_a].map(first_acc)
    df["acc_b"] = df[col_b].map(first_acc)
    edges_df = df[["acc_a", "acc_b"]].dropna()
    edges_df = edges_df[edges_df["acc_a"] != edges_df["acc_b"]]  # drop self-loops
    print(f"  loaded {n_before:,} raw BioGRID records, {len(edges_df):,} valid "
          f"human-human edges with resolvable SWISS-PROT accessions on both sides "
          f"(after organism filtering)")
    return list(edges_df[["acc_a", "acc_b"]].itertuples(index=False, name=None))



def main():
    human_accs = collect_unique_human_accessions([TRAIN_TSV, TEST_TSV])
    print(f"{len(human_accs):,} unique human accessions in our dataset")

    print(f"Loading BioGRID network from {BIOGRID_TAB3}...")
    edges = load_biogrid_edges(BIOGRID_TAB3)

    G = nx.Graph()
    G.add_edges_from(edges)
    print(f"  built graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    n_our_accs_in_graph = sum(1 for a in human_accs if a in G)
    print(f"  {n_our_accs_in_graph:,} / {len(human_accs):,} "
          f"({100 * n_our_accs_in_graph / len(human_accs):.1f}%) of our human "
          f"proteins are present in the BioGRID network")

    print("Computing degree centrality (fast, exact)...")
    degree_dict = dict(G.degree())

    print("Computing clustering coefficient (fast, exact)...")
    clustering_dict = nx.clustering(G)

    betweenness_dict = {}
    closeness_dict = {}
    if COMPUTE_BETWEENNESS:
        # Exact betweenness on a network this size (BioGRID human ~20-25K
        # nodes) is expensive (O(V*E)). Use an approximation via k sampled
        # source nodes -- standard practice for large networks, and
        # networkx's built-in support for this.
        n_nodes = G.number_of_nodes()
        k_samples = min(500, n_nodes)
        print(f"  Computing approximate betweenness centrality "
              f"(k={k_samples} sampled sources, standard for graphs this size)...")
        betweenness_dict = nx.betweenness_centrality(G, k=k_samples, seed=42)

        print("  Computing closeness centrality (this can be slow on large "
              "graphs -- restricting to our proteins' connected component "
              "only would be a fallback if this hangs)...")
        # Closeness centrality per-node is much cheaper than betweenness;
        # compute only for nodes we actually need to save time.
        needed_nodes = [a for a in human_accs if a in G]
        for i, node in enumerate(needed_nodes):
            closeness_dict[node] = nx.closeness_centrality(G, u=node)
            if (i + 1) % 500 == 0:
                print(f"    closeness: {i + 1}/{len(needed_nodes)}")

    rows = []
    for acc in human_accs:
        in_graph = acc in G
        rows.append({
            "human_acc": acc,
            "degree": degree_dict.get(acc, 0),
            "betweenness": betweenness_dict.get(acc, 0.0),
            "closeness": closeness_dict.get(acc, 0.0),
            "clustering_coef": clustering_dict.get(acc, 0.0),
            "in_biogrid": in_graph,
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_FEATURES, sep="\t", index=False)
    print(f"\nWrote {OUT_FEATURES}")
    print(out_df.describe())
    print(f"\n{(~out_df['in_biogrid']).sum():,} / {len(out_df):,} proteins not "
          f"found in BioGRID -- these get 0s with in_biogrid=False, an "
          f"explicit 'missing data' flag, not an assumed zero-connectivity claim.")

    print("\nREMINDER: before using these features to claim an AUROC "
          "improvement, run the with/without ablation and check the gain "
          "holds -- see circularity warning in this script's docstring.")


if __name__ == "__main__":
    main()
