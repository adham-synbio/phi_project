"""
scripts/train_interaction_head.py

SENSE-PPI-style embedding-plus-head classifier: concatenated mean-pooled
ESM-2 embeddings (human + pathogen) fed into a small MLP. Deliberately
simpler than D-SCRIPT's per-residue contact-map architecture -- the right
scope for a Phase I feasibility demonstration, not a corner cut.

Trains on human_virus_pairs_train.tsv, evaluates on
human_virus_pairs_test.tsv (the cluster-disjoint benchmark split from
cluster_split.py), and writes both the checkpoint and a benchmark report
(AUROC/AUPR/MCC).

Resume behavior: if a checkpoint already exists, it's loaded and training
is skipped -- delete the checkpoint file to force a fresh run.
"""

import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    HUMAN_H5 = snakemake.input.human_emb
    VIRAL_H5 = snakemake.input.viral_emb
    OUT_CHECKPOINT = snakemake.output.checkpoint
    OUT_REPORT = snakemake.output.report
    HIDDEN_DIM = snakemake.config.get("mlp_hidden_dim", 256)
    NUM_EPOCHS = snakemake.config.get("num_epochs", 5)
    LR = snakemake.config.get("learning_rate", 1e-3)
    BATCH_SIZE = snakemake.config.get("train_batch_size", 256)
except NameError:
    import yaml
    TRAIN_TSV, TEST_TSV, HUMAN_H5, VIRAL_H5 = sys.argv[1:5]

    # CLI contract for standalone mode:
    #   argv[5] = config path (default: config/debug.yaml)
    #   argv[6] = checkpoint output path (default: checkpoints/interaction_head.pt)
    #   argv[7] = benchmark report output path (default: results/benchmarks/benchmark_report.json)
    # Explicit args, not an env var -- os.environ doesn't reliably survive
    # Colab session restarts/reconnects, which already caused a full-scale
    # run to silently use debug settings once. An explicit argument is
    # visible directly in the command you type, with no ambient state to
    # lose track of.
    cfg_path = sys.argv[5] if len(sys.argv) > 5 else "config/debug.yaml"
    OUT_CHECKPOINT = sys.argv[6] if len(sys.argv) > 6 else "checkpoints/interaction_head.pt"
    OUT_REPORT = sys.argv[7] if len(sys.argv) > 7 else "results/benchmarks/benchmark_report.json"

    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: config path {cfg_path} does not exist -- using hardcoded defaults")
    HIDDEN_DIM = _cfg.get("mlp_hidden_dim", 256)
    NUM_EPOCHS = _cfg.get("num_epochs", 5)
    LR = _cfg.get("learning_rate", 1e-3)
    BATCH_SIZE = _cfg.get("train_batch_size", 256)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"hidden_dim={HIDDEN_DIM}, epochs={NUM_EPOCHS}, lr={LR}, batch={BATCH_SIZE}")
    print(f"  checkpoint -> {OUT_CHECKPOINT}")
    print(f"  report -> {OUT_REPORT}")

os.makedirs(os.path.dirname(OUT_CHECKPOINT) or ".", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)


def load_embeddings(h5_path):
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        matrix = np.stack([f[k][:] for k in keys]).astype(np.float32)
    return {k: i for i, k in enumerate(keys)}, matrix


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
        return self.net(x).squeeze(-1)  # raw logits


def build_xy(df, human_idx, human_matrix, viral_idx, viral_matrix, label):
    h_idx = df["human_acc"].map(human_idx)
    p_idx = df["pathogen_acc"].map(viral_idx)
    valid = h_idx.notna() & p_idx.notna()
    n_missing = int((~valid).sum())
    if n_missing:
        print(f"  [{label}] WARNING: {n_missing} rows skipped, embeddings not found")
    h_idx = h_idx[valid].astype(int).to_numpy()
    p_idx = p_idx[valid].astype(int).to_numpy()
    X = np.concatenate([human_matrix[h_idx], viral_matrix[p_idx]], axis=1)
    y = df.loc[valid, "label"].to_numpy(dtype=np.float32)
    print(f"  [{label}] built {len(y):,} examples, {int(y.sum()):,} positive")
    return X, y


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("Loading cached embeddings...")
    human_idx, human_matrix = load_embeddings(HUMAN_H5)
    viral_idx, viral_matrix = load_embeddings(VIRAL_H5)
    input_dim = human_matrix.shape[1] + viral_matrix.shape[1]
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral embeddings, "
          f"input_dim={input_dim}")

    train_df = pd.read_csv(TRAIN_TSV, sep="\t")
    test_df = pd.read_csv(TEST_TSV, sep="\t")
    X_train, y_train = build_xy(train_df, human_idx, human_matrix, viral_idx, viral_matrix, "train")
    X_test, y_test = build_xy(test_df, human_idx, human_matrix, viral_idx, viral_matrix, "test")

    model = InteractionMLP(input_dim, HIDDEN_DIM).to(device)

    if os.path.exists(OUT_CHECKPOINT):
        print(f"Checkpoint already exists at {OUT_CHECKPOINT} -- loading and "
              f"skipping training. Delete this file to force a fresh run.")
        model.load_state_dict(torch.load(OUT_CHECKPOINT, map_location=device))
    else:
        pos_weight = torch.tensor(
            [(y_train == 0).sum() / max((y_train == 1).sum(), 1)], device=device
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        print(f"Training: {NUM_EPOCHS} epochs, batch_size={BATCH_SIZE}, "
              f"pos_weight={pos_weight.item():.2f} (upweights positives to "
              f"offset the ~10:1 negative:positive imbalance)")

        n = len(X_train)
        start = time.time()
        for epoch in range(NUM_EPOCHS):
            model.train()
            perm = np.random.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                xb = torch.from_numpy(X_train[idx]).to(device)
                yb = torch.from_numpy(y_train[idx]).to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            elapsed = time.time() - start
            print(f"  epoch {epoch + 1}/{NUM_EPOCHS}: loss={epoch_loss / n:.4f} "
                  f"(elapsed {elapsed:.0f}s)")

        torch.save(model.state_dict(), OUT_CHECKPOINT)
        print(f"Saved checkpoint to {OUT_CHECKPOINT}")

    model.eval()
    with torch.no_grad():
        logit_chunks = []
        for i in range(0, len(X_test), 1024):
            xb = torch.from_numpy(X_test[i:i + 1024]).to(device)
            logit_chunks.append(model(xb).cpu().numpy())
        logits = np.concatenate(logit_chunks)
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    mcc = matthews_corrcoef(y_test, preds)

    report = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "hidden_dim": HIDDEN_DIM,
        "num_epochs": NUM_EPOCHS,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print("\nBenchmark results (cluster-disjoint held-out test set):")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f})")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
