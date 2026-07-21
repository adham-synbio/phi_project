"""
scripts/zero_shot_eval.py

Arguably the single most important number for Phase I feasibility
documentation: demonstrates recovery of known host-pathogen interactions
on SARS-CoV-2, a pathogen system entirely absent from training (verified
separately -- curate_dataset.py removed every SARS-CoV-2 record from the
training pool before this checkpoint was ever trained).

Ground truth: the Gordon et al. 2020 subset (PMID 32353859) of
sars_cov2_zero_shot.tsv -- the exact reference interactome DARPA's topic
cites by name for this validation.

Evaluation design mirrors actual deployment: for each SARS-CoV-2 viral
protein with known Gordon et al. interactors, score it against the full
candidate pool of human proteins we have embeddings for, rank by
predicted probability, and check where the true interactors land.

SCOPE CAVEAT, stated plainly rather than glossed over: the candidate pool
is the ~7,000 human proteins present in our curated data, NOT the full
~20,000-protein human reference proteome. State this explicitly in any
write-up of these numbers -- recall against a smaller candidate pool is
an easier task than a true whole-proteome screen, and a reviewer who
knows this field will ask.

Metrics:
  - Recall@K (macro-averaged across viral proteins)
  - Micro AUROC/AUPR (all viral-protein x candidate pairs pooled)
  - Median percentile rank of true positives within their candidate pool
"""

import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

try:
    ZERO_SHOT_TSV = snakemake.input.zero_shot
    HUMAN_H5 = snakemake.input.human_emb
    VIRAL_H5 = snakemake.input.viral_emb
    CHECKPOINT = snakemake.input.checkpoint
    OUT_REPORT = snakemake.output[0]
    HIDDEN_DIM = snakemake.config.get("mlp_hidden_dim", 256)
    GORDON_PMID = str(snakemake.config.get("gordon_2020_pmid", "32353859"))
    TOP_KS = snakemake.config.get("recall_at_k", [10, 50, 100])
except NameError:
    import yaml
    ZERO_SHOT_TSV, HUMAN_H5, VIRAL_H5, CHECKPOINT = sys.argv[1:5]
    OUT_REPORT = "results/zero_shot/sars_cov2_report.json"
    cfg_path = os.environ.get("PPI_CONFIG", "config/debug.yaml")
    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    HIDDEN_DIM = _cfg.get("mlp_hidden_dim", 256)
    GORDON_PMID = str(_cfg.get("gordon_2020_pmid", "32353859"))
    TOP_KS = _cfg.get("recall_at_k", [10, 50, 100])
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"hidden_dim={HIDDEN_DIM}, gordon_pmid={GORDON_PMID}, top_ks={TOP_KS}")

os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)
CHUNK = 4096  # candidate-pool batch size per inference call


class InteractionMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_embeddings(h5_path):
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        matrix = np.stack([f[k][:] for k in keys]).astype(np.float32)
    return {k: i for i, k in enumerate(keys)}, matrix


def score_against_pool(model, viral_emb, candidate_matrix, device):
    n = candidate_matrix.shape[0]
    probs = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            v_tile = np.tile(viral_emb, (end - start, 1))
            x = np.concatenate([candidate_matrix[start:end], v_tile], axis=1)
            logits = model(torch.from_numpy(x).to(device)).cpu().numpy()
            probs[start:end] = 1 / (1 + np.exp(-logits))
    return probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    human_idx, human_matrix = load_embeddings(HUMAN_H5)
    viral_idx, viral_matrix = load_embeddings(VIRAL_H5)
    input_dim = human_matrix.shape[1] + viral_matrix.shape[1]
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral embeddings available")

    model = InteractionMLP(input_dim, HIDDEN_DIM).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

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

    candidate_accs = list(human_idx.keys())
    candidate_matrix = human_matrix
    print(f"  candidate pool: {len(candidate_accs):,} human proteins "
          f"(the subset we embedded, NOT the full ~20k human reference "
          f"proteome -- a real scope limitation, state it plainly)")

    viral_groups = gordon_covered.groupby("pathogen_acc")["human_acc"].apply(set)
    print(f"  {len(viral_groups)} distinct SARS-CoV-2 viral proteins with "
          f"known Gordon et al. interactors to evaluate")

    recall_at_k = {k: [] for k in TOP_KS}
    percentile_ranks = []
    all_scores, all_labels = [], []

    for viral_acc, true_partners in viral_groups.items():
        v_emb = viral_matrix[viral_idx[viral_acc]]
        probs = score_against_pool(model, v_emb, candidate_matrix, device)

        order = np.argsort(-probs)
        ranked_accs = [candidate_accs[i] for i in order]
        labels = np.array([1 if a in true_partners else 0 for a in candidate_accs])
        all_scores.append(probs)
        all_labels.append(labels)

        for k in TOP_KS:
            hit = len(set(ranked_accs[:k]) & true_partners) / max(len(true_partners), 1)
            recall_at_k[k].append(hit)

        rank_lookup = {acc: r for r, acc in enumerate(ranked_accs)}
        for partner in true_partners:
            if partner in rank_lookup:
                percentile_ranks.append(rank_lookup[partner] / len(candidate_accs))

    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    micro_auroc = roc_auc_score(all_labels, all_scores)
    micro_aupr = average_precision_score(all_labels, all_scores)

    report = {
        "n_total_sars_cov2_records": int(len(df)),
        "n_gordon_2020_pairs": int(len(gordon)),
        "n_gordon_2020_pairs_evaluated": int(len(gordon_covered)),
        "n_gordon_pairs_dropped_missing_embeddings": int(n_dropped),
        "n_viral_proteins_evaluated": int(len(viral_groups)),
        "candidate_pool_size": int(len(candidate_accs)),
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

    print("\nZero-shot recovery results (SARS-CoV-2, held out entirely from training):")
    for k in TOP_KS:
        print(f"  Recall@{k}: {report['recall_at_k'][str(k)]:.3f}")
    if report["median_percentile_rank_of_true_positives"] is not None:
        print(f"  Median percentile rank of true positives: "
              f"{report['median_percentile_rank_of_true_positives']:.3f} "
              f"(0 = always top-ranked, 1 = bottom, 0.5 = random)")
    print(f"  Micro AUROC: {micro_auroc:.4f}")
    print(f"  Micro AUPR:  {micro_aupr:.4f}  (random baseline = {all_labels.mean():.4f})")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
