"""
scripts/stratified_eval_mil_with_features.py

Same diagnostic as stratified_eval_mil.py, but scores with the
feature-augmented MIL model (checkpoints/mil_maxpool_net_no_degree_loc_True.pt)
instead of the plain MIL model. This is the real test of the +0.02 aggregate
AUROC gain (0.6907 -> 0.7116): does it come from fixing the targeted
multi-domain-protein failure mode (0.564 in the plain MIL model), or purely
from improvement on the already-strong single-chunk subset (0.699)?

Must reproduce the exact same feature-construction logic used in
train_mil_maxpool_with_features.py (same network_mode/use_localization
settings used to train the loaded checkpoint) or the loaded weights won't
match the input it's fed.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from train_mil_maxpool_with_features import (
    MILMaxPoolInteractionModel,
    load_chunk_embeddings,
    load_network_features,
    load_localization_features,
    augment_tensor,
)

TEST_TSV = "data/curated/human_virus_pairs_test.tsv"
HUMAN_H5 = "embeddings/human_chunks_full.h5"
VIRAL_H5 = "embeddings/viral_chunks_full.h5"
NETWORK_FEATURES = "results/annotation/human_network_features.tsv"
HUMAN_LOC = "results/annotation/human_localization.tsv"
VIRAL_CLASS = "results/annotation/viral_functional_class.tsv"
CHECKPOINT = "checkpoints/mil_maxpool_net_no_degree_loc_True_seed_42.pt"  # FINAL-epoch weights, not best-on-test
MAX_CHUNKS = 8
MLP_HIDDEN = 128
NETWORK_MODE = "no_degree"  # must match what the loaded checkpoint was trained with
USE_LOCALIZATION = True     # must match what the loaded checkpoint was trained with


def load_chunk_embeddings_with_true_counts(h5_path, max_chunks):
    """Like load_chunk_embeddings, but also returns the TRUE (pre-cap) chunk
    count read from the h5 array shape -- note this is still post-extraction
    -cap (max_chunks=8 was applied at extraction time too), so this can only
    detect chunk counts up to 8, same limitation as the original stratified
    check. Good enough to reproduce the same both_multi split as before."""
    import h5py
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
            n_chunks_real[i] = arr.shape[0]
    idx = {k: i for i, k in enumerate(keys)}
    return idx, tensor, mask, n_chunks_real


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    human_idx, human_tensor, human_mask, human_nchunks = \
        load_chunk_embeddings_with_true_counts(HUMAN_H5, MAX_CHUNKS)
    viral_idx, viral_tensor, viral_mask, viral_nchunks = \
        load_chunk_embeddings_with_true_counts(VIRAL_H5, MAX_CHUNKS)

    human_acc_by_row = {v: k for k, v in human_idx.items()}
    viral_acc_by_row = {v: k for k, v in viral_idx.items()}
    human_acc_list = [human_acc_by_row[i] for i in range(len(human_idx))]
    viral_acc_list = [viral_acc_by_row[i] for i in range(len(viral_idx))]

    # Reproduce the exact same feature augmentation used at training time
    if NETWORK_MODE != "none":
        net_lookup, net_dim = load_network_features(NETWORK_FEATURES, NETWORK_MODE)
        human_tensor = augment_tensor(human_tensor, human_mask, human_acc_list, net_lookup, net_dim)

    if USE_LOCALIZATION:
        human_loc_lookup, viral_class_lookup, human_loc_dim, viral_class_dim = \
            load_localization_features(HUMAN_LOC, VIRAL_CLASS)
        human_tensor = augment_tensor(human_tensor, human_mask, human_acc_list,
                                       human_loc_lookup, human_loc_dim)
        viral_tensor = augment_tensor(viral_tensor, viral_mask, viral_acc_list,
                                       viral_class_lookup, viral_class_dim)

    if human_tensor.shape[-1] != viral_tensor.shape[-1]:
        diff = human_tensor.shape[-1] - viral_tensor.shape[-1]
        if diff > 0:
            pad = np.zeros((*viral_tensor.shape[:-1], diff), dtype=np.float32)
            viral_tensor = np.concatenate([viral_tensor, pad], axis=-1)
        else:
            pad = np.zeros((*human_tensor.shape[:-1], -diff), dtype=np.float32)
            human_tensor = np.concatenate([human_tensor, pad], axis=-1)

    final_dim = human_tensor.shape[-1]
    print(f"final per-chunk feature dim: {final_dim}")

    test_df = pd.read_csv(TEST_TSV, sep="\t")
    h_row = test_df["human_acc"].map(human_idx)
    v_row = test_df["pathogen_acc"].map(viral_idx)
    valid = h_row.notna() & v_row.notna()
    test_df = test_df[valid].reset_index(drop=True)
    h_row = h_row[valid].astype(int).to_numpy()
    v_row = v_row[valid].astype(int).to_numpy()
    y = test_df["label"].to_numpy(dtype=np.float32)
    print(f"{len(y):,} test rows valid")

    h_is_multi = human_nchunks[h_row] > 1
    v_is_multi = viral_nchunks[v_row] > 1
    both_multi = h_is_multi & v_is_multi
    print(f"{both_multi.sum():,} pairs have real multi-chunk proteins on BOTH sides "
          f"({100 * both_multi.mean():.1f}% of test set)")

    model = MILMaxPoolInteractionModel(final_dim, MLP_HIDDEN).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    def score(hi, vi):
        probs = np.zeros(len(hi), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(hi), 512):
                hb = torch.from_numpy(human_tensor[hi[i:i + 512]]).to(device)
                hmb = torch.from_numpy(human_mask[hi[i:i + 512]]).to(device)
                vb = torch.from_numpy(viral_tensor[vi[i:i + 512]]).to(device)
                vmb = torch.from_numpy(viral_mask[vi[i:i + 512]]).to(device)
                probs[i:i + 512] = 1 / (1 + np.exp(-model(hb, hmb, vb, vmb).cpu().numpy()))
        return probs

    probs = score(h_row, v_row)

    def report(mask, name):
        if mask.sum() < 10:
            print(f"{name}: too few examples ({mask.sum()})")
            return
        auc = roc_auc_score(y[mask], probs[mask])
        print(f"{name} (n={mask.sum():,}, {y[mask].mean():.3f} positive rate):")
        print(f"  Feature-augmented MIL AUROC: {auc:.4f}")
        print(f"  (compare: plain MIL max-pool 0.564 (multi-chunk) / 0.699 (single-chunk) / 0.691 (overall))\n")

    report(both_multi, "Both sides multi-chunk (the failure mode we're targeting)")
    report(~both_multi, "At least one side single-chunk")
    report(np.ones(len(y), dtype=bool), "Overall (sanity check vs known 0.7116)")


if __name__ == "__main__":
    main()
