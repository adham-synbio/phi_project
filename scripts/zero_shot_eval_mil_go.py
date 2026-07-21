"""
scripts/zero_shot_eval_mil_go.py

Corrected version of zero_shot_eval.py, scoring with the actual best-
validated model (MIL max-pool over chunk embeddings + GO features,
AUROC 0.7266 on the held-out test set) rather than the superseded simple
pooled-embedding InteractionMLP the original script used (checkpoint
checkpoints/interaction_head.pt, embeddings/human_pooled.h5 /
viral_pooled.h5 -- confirmed from the project's Snakefile rule).

Any zero-shot numbers previously reported (recall@k, micro AUROC/AUPR)
came from the wrong model and should be treated as stale -- regenerate
with this script before citing zero-shot results anywhere in the proposal.

Reuses the exact loaders, model class, and scoring logic from
generate_predictions_mil_go.py (imported directly) rather than
reimplementing them, same approach already used in time_pipeline_e2e.py.

USAGE:
    python scripts/zero_shot_eval_mil_go.py

Output columns / metrics match the original script's report format
(recall_at_k, micro_auroc, micro_aupr, etc.) so anything already written
referencing those field names still applies -- only the numbers behind
them change.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_predictions_mil_go import (
    MILMaxPoolInteractionModel,
    load_chunk_embeddings,
    load_go_features,
    augment_tensor,
    zero_pad_to_match,
    score_pathogen_against_pool,
)

ZERO_SHOT_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/sars_cov2_zero_shot.tsv"
HUMAN_CHUNKS_H5 = sys.argv[2] if len(sys.argv) > 2 else "embeddings/human_chunks_full.h5"
VIRAL_CHUNKS_H5 = sys.argv[3] if len(sys.argv) > 3 else "embeddings/viral_chunks_full.h5"
HUMAN_GO_TSV = sys.argv[4] if len(sys.argv) > 4 else "results/annotation/human_go_features.tsv"
CHECKPOINT = sys.argv[5] if len(sys.argv) > 5 else "checkpoints/mil_maxpool_net_none_loc_False_go_True_seed_42.pt"
OUT_REPORT = sys.argv[6] if len(sys.argv) > 6 else "results/zero_shot/sars_cov2_report_mil_go.json"
MAX_CHUNKS = 8
MLP_HIDDEN = 128
GORDON_PMID = "32353859"
TOP_KS = [10, 50, 100]

os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print(f"Loading cached chunk embeddings: {HUMAN_CHUNKS_H5}, {VIRAL_CHUNKS_H5}")
    human_idx, human_tensor, human_mask = load_chunk_embeddings(HUMAN_CHUNKS_H5, MAX_CHUNKS)
    viral_idx, viral_tensor, viral_mask = load_chunk_embeddings(VIRAL_CHUNKS_H5, MAX_CHUNKS)
    human_accs = list(human_idx.keys())
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral proteins available")

    go_lookup, go_dim = load_go_features(HUMAN_GO_TSV)
    human_tensor = augment_tensor(human_tensor, human_mask, human_accs, go_lookup, go_dim)
    human_tensor, viral_tensor = zero_pad_to_match(human_tensor, viral_tensor)
    final_dim = human_tensor.shape[-1]
    print(f"  final per-chunk feature dim: {final_dim} (should be 1287)")

    model = MILMaxPoolInteractionModel(final_dim, MLP_HIDDEN).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print(f"  loaded checkpoint: {CHECKPOINT}")

    df = pd.read_csv(ZERO_SHOT_TSV, sep="\t")
    df["pmid"] = df["pmid"].astype(str)
    gordon = df[df["pmid"] == GORDON_PMID].copy()
    print(f"Loaded {len(df):,} total SARS-CoV-2 records, "
          f"{len(gordon):,} tagged PMID {GORDON_PMID} (Gordon et al. 2020)")

    gordon_covered = gordon[
        gordon["human_acc"].isin(human_idx) & gordon["pathogen_acc"].isin(viral_idx)
    ]
    n_dropped = len(gordon) - len(gordon_covered)
    if n_dropped:
        print(f"  WARNING: {n_dropped} Gordon et al. pairs dropped -- "
              f"accession not found in cached embeddings")

    candidate_pool_size = len(human_accs)
    print(f"  candidate pool: {candidate_pool_size:,} human proteins "
          f"(the subset we embedded, NOT the full ~20k human reference "
          f"proteome -- a real scope limitation, stated plainly)")

    viral_groups = gordon_covered.groupby("pathogen_acc")["human_acc"].apply(set)
    print(f"  {len(viral_groups)} distinct SARS-CoV-2 viral proteins with known Gordon et al. interactors")

    recall_at_k = {k: [] for k in TOP_KS}
    percentile_ranks = []
    all_probs = []
    all_labels = []

    for pathogen_acc, true_positive_set in viral_groups.items():
        v_row = viral_idx[pathogen_acc]
        probs = score_pathogen_against_pool(model, viral_tensor[v_row], viral_mask[v_row], human_tensor, human_mask, device)

        ranked_order = np.argsort(probs)[::-1]
        ranked_accs = [human_accs[i] for i in ranked_order]
        rank_lookup = {acc: rank for rank, acc in enumerate(ranked_accs)}

        # Per-pair (not per-protein-normalized) recall@k: each individual
        # true-positive pair is checked independently against whether its
        # human partner lands in the top-k of THIS pathogen protein's
        # ranking, then averaged over all pairs pooled together (micro
        # averaging, consistent with the micro_auroc/micro_aupr naming
        # below). Confirmed against the original script's reported scale
        # before writing this: a per-protein-normalized version would have
        # produced numbers roughly 5-10x too large given ~25 positives per
        # protein on average.
        for acc in true_positive_set:
            if acc in rank_lookup:
                r = rank_lookup[acc]
                percentile_ranks.append(r / candidate_pool_size)
                for k in TOP_KS:
                    recall_at_k[k].append(1 if r < k else 0)

        labels = np.array([1 if acc in true_positive_set else 0 for acc in human_accs])
        all_probs.append(probs)
        all_labels.append(labels)

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    micro_auroc = roc_auc_score(all_labels, all_probs)
    micro_aupr = average_precision_score(all_labels, all_probs)

    report = {
        "architecture": "mil_maxpool_with_go_features",
        "checkpoint": CHECKPOINT,
        "n_total_sars_cov2_records": int(len(df)),
        "n_gordon_2020_pairs": int(len(gordon)),
        "n_gordon_2020_pairs_evaluated": int(len(gordon_covered)),
        "n_gordon_pairs_dropped_missing_embeddings": int(n_dropped),
        "n_viral_proteins_evaluated": int(len(viral_groups)),
        "candidate_pool_size": int(candidate_pool_size),
        "candidate_pool_caveat": ("limited to human proteins present in our "
                                   "curated data, not the full reference proteome"),
        "recall_at_k": {str(k): float(np.mean(v)) for k, v in recall_at_k.items()},
        "median_percentile_rank_of_true_positives": (
            float(np.median(percentile_ranks)) if percentile_ranks else None
        ),
        "micro_auroc": float(micro_auroc),
        "micro_aupr": float(micro_aupr),
        "micro_aupr_random_baseline": float(all_labels.mean()),
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print("\nZero-shot recovery results (SARS-CoV-2, held out entirely from training), MIL+GO model:")
    for k in TOP_KS:
        print(f"  Recall@{k}: {report['recall_at_k'][str(k)]:.4f}  "
              f"(chance = {k/candidate_pool_size:.4f}, "
              f"{report['recall_at_k'][str(k)] / (k/candidate_pool_size):.1f}x)")
    if report["median_percentile_rank_of_true_positives"] is not None:
        print(f"  Median percentile rank of true positives: "
              f"{report['median_percentile_rank_of_true_positives']:.3f} "
              f"(0 = always top-ranked, 1 = bottom, 0.5 = random)")
    print(f"  Micro AUROC: {micro_auroc:.4f}")
    print(f"  Micro AUPR:  {micro_aupr:.4f}  (random baseline = {all_labels.mean():.4f})")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
