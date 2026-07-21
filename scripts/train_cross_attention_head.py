"""
scripts/train_cross_attention_head.py

Replaces the flat MLP-on-concatenated-pooled-vectors architecture with a
cross-attention model: each protein is represented as a small set of
chunk embeddings (not one pre-squashed vector), and the human protein's
chunks attend to the pathogen protein's chunks (and vice versa) before
pooling and classifying. This gives the model a way to represent "this
region of protein A relates to this region of protein B" -- something
the MLP architecture had no mechanism for at all.

Trains on human_virus_pairs_train.tsv, evaluates on
human_virus_pairs_test.tsv (same cluster-disjoint split used for the MLP
benchmark, so results are directly comparable).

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
    PROJ_DIM = snakemake.config.get("attn_proj_dim", 256)
    NUM_HEADS = snakemake.config.get("attn_num_heads", 4)
    MLP_HIDDEN = snakemake.config.get("attn_mlp_hidden", 128)
    NUM_EPOCHS = snakemake.config.get("num_epochs", 40)
    LR = snakemake.config.get("learning_rate", 1e-3)
    BATCH_SIZE = snakemake.config.get("train_batch_size", 256)
except NameError:
    import yaml
    TRAIN_TSV, TEST_TSV, HUMAN_H5, VIRAL_H5 = sys.argv[1:5]
    cfg_path = sys.argv[5] if len(sys.argv) > 5 else "config/debug.yaml"
    OUT_CHECKPOINT = sys.argv[6] if len(sys.argv) > 6 else "checkpoints/cross_attention_head.pt"
    OUT_REPORT = sys.argv[7] if len(sys.argv) > 7 else "results/benchmarks/cross_attention_report.json"

    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: config path {cfg_path} does not exist -- using hardcoded defaults")
    MAX_CHUNKS = _cfg.get("max_chunks", 8)
    PROJ_DIM = _cfg.get("attn_proj_dim", 256)
    NUM_HEADS = _cfg.get("attn_num_heads", 4)
    MLP_HIDDEN = _cfg.get("attn_mlp_hidden", 128)
    NUM_EPOCHS = _cfg.get("num_epochs", 40)
    LR = _cfg.get("learning_rate", 1e-3)
    BATCH_SIZE = _cfg.get("train_batch_size", 256)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"max_chunks={MAX_CHUNKS}, proj_dim={PROJ_DIM}, heads={NUM_HEADS}, "
          f"mlp_hidden={MLP_HIDDEN}, epochs={NUM_EPOCHS}, lr={LR}, batch={BATCH_SIZE}")
    print(f"  checkpoint -> {OUT_CHECKPOINT}")
    print(f"  report -> {OUT_REPORT}")

os.makedirs(os.path.dirname(OUT_CHECKPOINT) or ".", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)


class CrossAttentionInteractionModel(nn.Module):
    def __init__(self, embed_dim, proj_dim, num_heads, mlp_hidden, dropout=0.2):
        super().__init__()
        self.human_proj = nn.Linear(embed_dim, proj_dim)
        self.viral_proj = nn.Linear(embed_dim, proj_dim)
        self.cross_attn_h2v = nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_v2h = nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 2, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, human_chunks, human_mask, viral_chunks, viral_mask):
        h = self.human_proj(human_chunks)   # (B, Ch, P)
        v = self.viral_proj(viral_chunks)   # (B, Cv, P)

        # nn.MultiheadAttention's key_padding_mask: True = ignore this position
        h_pad = ~human_mask
        v_pad = ~viral_mask

        attended_h, _ = self.cross_attn_h2v(h, v, v, key_padding_mask=v_pad)
        attended_v, _ = self.cross_attn_v2h(v, h, h, key_padding_mask=h_pad)

        h_pooled = self._masked_mean(attended_h, human_mask)
        v_pooled = self._masked_mean(attended_v, viral_mask)

        combined = torch.cat([h_pooled, v_pooled], dim=-1)
        return self.classifier(combined).squeeze(-1)

    @staticmethod
    def _masked_mean(x, mask):
        mask = mask.unsqueeze(-1).float()
        summed = (x * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        return summed / counts


def load_chunk_embeddings(h5_path, max_chunks):
    """Returns (idx dict, padded_tensor (N, max_chunks, D), mask (N, max_chunks))."""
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

    print("Loading cached chunk embeddings...")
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
        print(f"  [{tag}] built {len(y):,} examples, {int(y.sum()):,} positive "
              f"(indices only -- embeddings gathered per-batch, not duplicated upfront)")
        return h_row_idx, v_row_idx, y

    h_idx_train, v_idx_train, y_train = prep(train_df, "train")
    h_idx_test, v_idx_test, y_test = prep(test_df, "test")

    model = CrossAttentionInteractionModel(embed_dim, PROJ_DIM, NUM_HEADS, MLP_HIDDEN).to(device)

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
                # Gather only this batch's embeddings from the compact
                # per-protein tensors -- this is the fix: no full-dataset
                # duplication, just a small (batch_size, max_chunks, dim) slice.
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
        for i in range(0, len(y_test), 1024):
            h_rows = h_idx_test[i:i + 1024]
            v_rows = v_idx_test[i:i + 1024]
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
        "architecture": "cross_attention",
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "max_chunks": MAX_CHUNKS,
        "proj_dim": PROJ_DIM,
        "num_heads": NUM_HEADS,
        "num_epochs": NUM_EPOCHS,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print("\nBenchmark results (cluster-disjoint held-out test set, cross-attention):")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f})")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
