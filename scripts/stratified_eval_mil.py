"""
scripts/stratified_eval_mil.py

Reproduces the same diagnostic split used earlier (both_multi vs ~both_multi,
based on real chunk count > 1 on both sides) but scores with the new MIL
max-pool model instead of MLP/cross-attention. This is the test that
actually matters: does MIL max-pooling fix the multi-domain-protein
collapse (0.515 MLP / 0.497 cross-attn on that subset), or does it hit
the same wall?

Run this AFTER train_mil_maxpool_head.py has produced checkpoints/mil_maxpool_head.pt.
"""

import sys

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

TRAIN_TSV = "data/curated/human_virus_pairs_train.tsv"
TEST_TSV = "data/curated/human_virus_pairs_test.tsv"
HUMAN_H5 = "embeddings/human_chunks_full.h5"
VIRAL_H5 = "embeddings/viral_chunks_full.h5"
CHECKPOINT = "checkpoints/mil_maxpool_head.pt"
MAX_CHUNKS = 8
MLP_HIDDEN = 128

MASKED_SCORE_FILL = -1e4


class MILMaxPoolInteractionModel(nn.Module):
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
        B, Ch, D = human_chunks.shape
        Cv = viral_chunks.shape[1]
        h_exp = human_chunks.unsqueeze(2).expand(B, Ch, Cv, D)
        v_exp = viral_chunks.unsqueeze(1).expand(B, Ch, Cv, D)
        pair_feats = torch.cat([h_exp, v_exp], dim=-1)
        scores = self.scorer(pair_feats.reshape(B * Ch * Cv, 2 * D)).reshape(B, Ch, Cv)
        valid_pair_mask = human_mask.unsqueeze(2) & viral_mask.unsqueeze(1)
        scores = scores.masked_fill(~valid_pair_mask, MASKED_SCORE_FILL)
        pair_logit, _ = scores.reshape(B, Ch * Cv).max(dim=1)
        return pair_logit


def load_chunk_embeddings(h5_path, max_chunks):
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        dim = f[keys[0]].shape[-1]
        tensor = np.zeros((len(keys), max_chunks, dim), dtype=np.float32)
        mask = np.zeros((len(keys), max_chunks), dtype=bool)
        n_chunks_real = np.zeros(len(keys), dtype=np.int32)
        for i, k in enumerate(keys):
            arr = f[k][:]
            nc = min(arr.shape[0], max_chunks)
            tensor[i, :nc] = arr[:nc]
            mask[i, :nc] = True
            n_chunks_real[i] = arr.shape[0]  # real count, even if > max_chunks
    idx = {k: i for i, k in enumerate(keys)}
    return idx, tensor, mask, n_chunks_real


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    human_idx, human_tensor, human_mask, human_nchunks = load_chunk_embeddings(HUMAN_H5, MAX_CHUNKS)
    viral_idx, viral_tensor, viral_mask, viral_nchunks = load_chunk_embeddings(VIRAL_H5, MAX_CHUNKS)
    embed_dim = human_tensor.shape[-1]

    test_df = pd.read_csv(TEST_TSV, sep="\t")
    h_row = test_df["human_acc"].map(human_idx)
    v_row = test_df["pathogen_acc"].map(viral_idx)
    valid = h_row.notna() & v_row.notna()
    test_df = test_df[valid].reset_index(drop=True)
    h_row = h_row[valid].astype(int).to_numpy()
    v_row = v_row[valid].astype(int).to_numpy()
    y = test_df["label"].to_numpy(dtype=np.float32)

    print(f"{len(y):,} / {len(valid):,} test rows valid")

    # Same definition as before: "real multi-chunk" means the ORIGINAL
    # sequence produced more than 1 chunk (not just that max_chunks allows
    # room for more) -- i.e. this is a genuinely multi-domain protein.
    h_is_multi = human_nchunks[h_row] > 1
    v_is_multi = viral_nchunks[v_row] > 1
    both_multi = h_is_multi & v_is_multi
    print(f"{both_multi.sum():,} pairs have real multi-chunk proteins on BOTH sides "
          f"({100 * both_multi.mean():.1f}% of test set)")

    model = MILMaxPoolInteractionModel(embed_dim, MLP_HIDDEN).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    def score_mil(hi, vi):
        probs = np.zeros(len(hi), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(hi), 512):
                hb = torch.from_numpy(human_tensor[hi[i:i + 512]]).to(device)
                hmb = torch.from_numpy(human_mask[hi[i:i + 512]]).to(device)
                vb = torch.from_numpy(viral_tensor[vi[i:i + 512]]).to(device)
                vmb = torch.from_numpy(viral_mask[vi[i:i + 512]]).to(device)
                probs[i:i + 512] = 1 / (1 + np.exp(-model(hb, hmb, vb, vmb).cpu().numpy()))
        return probs

    mil_probs = score_mil(h_row, v_row)

    def report(mask, name):
        if mask.sum() < 10:
            print(f"{name}: too few examples ({mask.sum()})")
            return
        auc = roc_auc_score(y[mask], mil_probs[mask])
        print(f"{name} (n={mask.sum():,}, {y[mask].mean():.3f} positive rate):")
        print(f"  MIL max-pool AUROC: {auc:.4f}")
        print(f"  (compare: MLP 0.515 / cross-attn 0.497 on multi-chunk subset,")
        print(f"            MLP 0.705 / cross-attn 0.675 on single-chunk-side subset,")
        print(f"            MLP 0.696 / cross-attn 0.666 overall)\n")

    report(both_multi, "Both sides multi-chunk (the failure mode we're targeting)")
    report(~both_multi, "At least one side single-chunk")
    report(np.ones(len(y), dtype=bool), "Overall (sanity check vs known MIL 0.6907)")


if __name__ == "__main__":
    main()
