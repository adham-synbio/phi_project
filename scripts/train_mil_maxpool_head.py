"""
scripts/train_mil_maxpool_head.py

Multiple-instance-learning (MIL) max-pooling interaction head.

Motivation (from the stratified diagnostic run): both the mean-pooled MLP
and the cross-attention model collapse to near-random on large multi-domain
proteins (~6.4% of pairs), while both perform reasonably (~0.70-0.71 AUROC)
on standard single-domain proteins. The common cause: both architectures
score based on a SINGLE vector per protein (mean-pooled, or attention-pooled
-- which is still an average, just a weighted one). If the true interaction
signal lives in one small motif/domain and the rest of the protein is
irrelevant, any form of averaging dilutes that signal before the classifier
ever sees it.

This model does no averaging before scoring. Instead:
  1. Score EVERY (human_chunk_i, viral_chunk_j) pair with a small MLP,
     producing an (m x n) score matrix per protein pair.
  2. Take the MAX over that matrix as the pair-level prediction.

This is the standard MIL framing: we only have a pair-level (bag-level)
label ("these two proteins interact: yes/no"), not chunk-pair-level labels
("this specific domain pair is the interface"). Max-pooling over instance
scores, trained end-to-end with the bag-level label via backprop, is the
textbook way to handle this -- no new labels are needed or invented.

Reuses:
  - The exact same chunk-embedding .h5 cache produced by
    extract_chunk_embeddings.py (same files used for the cross-attention
    model -- no re-embedding).
  - The exact same cluster-disjoint train/test TSVs.
  - The exact same benchmark metrics (AUROC/AUPR/MCC) so results are
    directly comparable to both the MLP (0.6956) and cross-attention
    (0.6657) baselines.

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
    HUMAN_H5 = snakemake.input.human_chunks
    VIRAL_H5 = snakemake.input.viral_chunks
    OUT_CHECKPOINT = snakemake.output.checkpoint
    OUT_REPORT = snakemake.output.report
    MAX_CHUNKS = snakemake.config.get("max_chunks", 8)
    MLP_HIDDEN = snakemake.config.get("mil_mlp_hidden", 128)
    NUM_EPOCHS = snakemake.config.get("num_epochs", 40)
    LR = snakemake.config.get("learning_rate", 1e-3)
    BATCH_SIZE = snakemake.config.get("train_batch_size", 256)
except NameError:
    import yaml
    TRAIN_TSV, TEST_TSV, HUMAN_H5, VIRAL_H5 = sys.argv[1:5]
    cfg_path = sys.argv[5] if len(sys.argv) > 5 else "config/debug.yaml"
    OUT_CHECKPOINT = sys.argv[6] if len(sys.argv) > 6 else "checkpoints/mil_maxpool_head.pt"
    OUT_REPORT = sys.argv[7] if len(sys.argv) > 7 else "results/benchmarks/mil_maxpool_report.json"

    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: config path {cfg_path} does not exist -- using hardcoded defaults")
    MAX_CHUNKS = _cfg.get("max_chunks", 8)
    MLP_HIDDEN = _cfg.get("mil_mlp_hidden", 128)
    NUM_EPOCHS = _cfg.get("num_epochs", 40)
    LR = _cfg.get("learning_rate", 1e-3)
    BATCH_SIZE = _cfg.get("train_batch_size", 256)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"max_chunks={MAX_CHUNKS}, mlp_hidden={MLP_HIDDEN}, "
          f"epochs={NUM_EPOCHS}, lr={LR}, batch={BATCH_SIZE}")
    print(f"  checkpoint -> {OUT_CHECKPOINT}")
    print(f"  report -> {OUT_REPORT}")

os.makedirs(os.path.dirname(OUT_CHECKPOINT) or ".", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)

# Very small negative sentinel for masked-out (padding) chunk-pair scores,
# so they never win the max -- must survive float32 arithmetic without
# overflow/-inf issues.
MASKED_SCORE_FILL = -1e4


class MILMaxPoolInteractionModel(nn.Module):
    """
    Scores every (human_chunk_i, viral_chunk_j) pair with a shared small MLP
    on the concatenated pair, then takes the max valid score as the
    pair-level prediction (logit). This is deliberately close in spirit to
    the original flat MLP (train_interaction_head.py) -- same
    concat-then-MLP scoring function -- just applied m x n times per pair
    instead of once on mean-pooled vectors, with max instead of averaging.
    """

    def __init__(self, embed_dim, mlp_hidden, dropout=0.2):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(embed_dim * 2, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, 1),
        )

    def forward(self, human_chunks, human_mask, viral_chunks, viral_mask):
        """
        human_chunks: (B, Ch, D)   human_mask: (B, Ch) bool, True = real chunk
        viral_chunks: (B, Cv, D)   viral_mask: (B, Cv) bool
        Returns: (B,) pair-level logits
        """
        B, Ch, D = human_chunks.shape
        Cv = viral_chunks.shape[1]

        # Build every (i, j) pair via broadcasting, without a python loop:
        # h_exp: (B, Ch, Cv, D), v_exp: (B, Ch, Cv, D)
        h_exp = human_chunks.unsqueeze(2).expand(B, Ch, Cv, D)
        v_exp = viral_chunks.unsqueeze(1).expand(B, Ch, Cv, D)
        pair_feats = torch.cat([h_exp, v_exp], dim=-1)  # (B, Ch, Cv, 2D)

        scores = self.scorer(pair_feats.reshape(B * Ch * Cv, 2 * D))
        scores = scores.reshape(B, Ch, Cv)  # (B, Ch, Cv) raw chunk-pair logits

        # Mask out any pair touching a padding chunk on either side.
        valid_pair_mask = human_mask.unsqueeze(2) & viral_mask.unsqueeze(1)  # (B, Ch, Cv)
        scores = scores.masked_fill(~valid_pair_mask, MASKED_SCORE_FILL)

        pair_logit, _ = scores.reshape(B, Ch * Cv).max(dim=1)
        return pair_logit


def load_chunk_embeddings(h5_path, max_chunks):
    """Returns (idx dict, padded_tensor (N, max_chunks, D), mask (N, max_chunks)).
    Identical loader to train_cross_attention_head.py -- same cache format."""
    with h5py.File(h5_path, "r") as f:
        stored_max_chunks = f.attrs.get("max_chunks", None)
        if stored_max_chunks is not None and stored_max_chunks != max_chunks:
            raise RuntimeError(
                f"{h5_path} was built with max_chunks={stored_max_chunks}, but "
                f"current config specifies max_chunks={max_chunks}. These must match."
            )
        keys = list(f.keys())
        dim = f[keys[0]].shape[-1]
        tensor = np.zeros((len(keys), max_chunks, dim), dtype=np.float32)
        mask = np.zeros((len(keys), max_chunks), dtype=bool)
        for i, k in enumerate(keys):
            arr = f[k][:]
            nc = min(arr.shape[0], max_chunks)
            tensor[i, :nc] = arr[:nc]
            mask[i, :nc] = True
    idx = {k: i for i, k in enumerate(keys)}
    return idx, tensor, mask


def build_row_indices(df, acc_col, idx_map, label):
    row_idx = df[acc_col].map(idx_map)
    valid = row_idx.notna()
    n_missing = int((~valid).sum())
    if n_missing:
        print(f"  [{label}] WARNING: {n_missing} rows skipped, chunk embeddings not found")
    return row_idx, valid


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("Loading cached chunk embeddings (same cache as cross-attention model)...")
    human_idx, human_tensor, human_mask = load_chunk_embeddings(HUMAN_H5, MAX_CHUNKS)
    viral_idx, viral_tensor, viral_mask = load_chunk_embeddings(VIRAL_H5, MAX_CHUNKS)
    embed_dim = human_tensor.shape[-1]
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral proteins, "
          f"embed_dim={embed_dim}, max_chunks={MAX_CHUNKS}")

    train_df = pd.read_csv(TRAIN_TSV, sep="\t")
    test_df = pd.read_csv(TEST_TSV, sep="\t")

    def prep(df, tag):
        h_row_idx, valid_h = build_row_indices(df, "human_acc", human_idx, "human")
        df = df[valid_h].reset_index(drop=True)
        h_row_idx = h_row_idx[valid_h].astype(int).to_numpy()

        v_row_idx, valid_v = build_row_indices(df, "pathogen_acc", viral_idx, "viral")
        valid_v_arr = valid_v.to_numpy()
        h_row_idx = h_row_idx[valid_v_arr]
        v_row_idx = v_row_idx[valid_v].astype(int).to_numpy()
        df = df[valid_v].reset_index(drop=True)

        y = df["label"].to_numpy(dtype=np.float32)
        print(f"  [{tag}] built {len(y):,} examples, {int(y.sum()):,} positive")
        return h_row_idx, v_row_idx, y

    h_idx_train, v_idx_train, y_train = prep(train_df, "train")
    h_idx_test, v_idx_test, y_test = prep(test_df, "test")

    # Sanity check: this MUST match the row counts used for the cross-attention
    # benchmark (55,578 test rows in the earlier diagnostic run), since it's
    # the same TSVs and the same chunk H5 files. If it doesn't match, the
    # embedding cache or TSVs have drifted and results won't be comparable.
    print(f"  [sanity] test set size: {len(y_test):,} "
          f"(compare against known cross-attention/MLP benchmark test size)")

    model = MILMaxPoolInteractionModel(embed_dim, MLP_HIDDEN).to(device)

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
              f"pos_weight={pos_weight.item():.2f}")

        n = len(y_train)
        start = time.time()
        for epoch in range(NUM_EPOCHS):
            model.train()
            perm = np.random.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, BATCH_SIZE):
                idx = perm[i:i + BATCH_SIZE]
                h_rows = h_idx_train[idx]
                v_rows = v_idx_train[idx]
                hb = torch.from_numpy(human_tensor[h_rows]).to(device)
                hmb = torch.from_numpy(human_mask[h_rows]).to(device)
                vb = torch.from_numpy(viral_tensor[v_rows]).to(device)
                vmb = torch.from_numpy(viral_mask[v_rows]).to(device)
                yb = torch.from_numpy(y_train[idx]).to(device)

                optimizer.zero_grad()
                logits = model(hb, hmb, vb, vmb)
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
        for i in range(0, len(y_test), 512):
            h_rows = h_idx_test[i:i + 512]
            v_rows = v_idx_test[i:i + 512]
            hb = torch.from_numpy(human_tensor[h_rows]).to(device)
            hmb = torch.from_numpy(human_mask[h_rows]).to(device)
            vb = torch.from_numpy(viral_tensor[v_rows]).to(device)
            vmb = torch.from_numpy(viral_mask[v_rows]).to(device)
            logit_chunks.append(model(hb, hmb, vb, vmb).cpu().numpy())
        logits = np.concatenate(logit_chunks)
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    mcc = matthews_corrcoef(y_test, preds)

    report = {
        "architecture": "mil_maxpool",
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "max_chunks": MAX_CHUNKS,
        "mlp_hidden": MLP_HIDDEN,
        "num_epochs": NUM_EPOCHS,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print("\nBenchmark results (cluster-disjoint held-out test set, MIL max-pool):")
    print(f"  AUROC: {auroc:.4f}   (MLP baseline: 0.6956, cross-attn baseline: 0.6657)")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f})")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
