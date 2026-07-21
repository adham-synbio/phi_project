"""
scripts/train_mil_v3_projected.py

Fixes a real architecture problem from train_mil_maxpool_with_features.py:
that script concatenated raw engineered features directly onto the base
1280-dim sequence embedding, then zero-padded whichever side (usually
viral) had fewer engineered features to match widths. In the full
combined run, that meant 15 dead zero-columns on the viral side -- wasted
capacity, and a likely contributor to why combining all feature groups
underperformed combining just two.

FIX: each side gets its own small learned projection (Linear -> ReLU ->
Dropout) mapping its raw engineered features to a FIXED, SHARED width F,
symmetric by construction. If a side has zero raw features for a given
ablation config, it gets a learned bias vector instead of zero-padding --
still adapts during training rather than being permanently inert.

ALSO ADDS: a hook for PAIR-level features (features that depend on BOTH
proteins together, not on one protein alone) -- specifically for the
planned domain-domain association flag. Pair-level features are broadcast
identically into every (i,j) chunk-pair's score input, since 3did-style
domain compatibility is a property of the pair, not of either chunk
individually.

Reuses the same chunk-embedding cache, TSVs, and feature TSVs (network,
localization, GO) as before -- only the model architecture changed.
"""

import argparse
import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef

MASKED_SCORE_FILL = -1e4

HUMAN_LOC_CATEGORIES = ["nucleus", "membrane_cell_surface", "secreted_extracellular",
                         "er", "mitochondrion", "cytoplasm", "other", "unknown"]
VIRAL_CLASS_CATEGORIES = ["structural", "non_structural", "accessory_or_unknown", "unknown"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_tsv", default="data/curated/human_virus_pairs_train.tsv")
    p.add_argument("--test_tsv", default="data/curated/human_virus_pairs_test.tsv")
    p.add_argument("--human_chunks", default="embeddings/human_chunks_full.h5")
    p.add_argument("--viral_chunks", default="embeddings/viral_chunks_full.h5")
    p.add_argument("--network_features", default="results/annotation/human_network_features.tsv")
    p.add_argument("--human_localization", default="results/annotation/human_localization.tsv")
    p.add_argument("--human_go", default="results/annotation/human_go_features.tsv")
    p.add_argument("--viral_class", default="results/annotation/viral_functional_class.tsv")
    p.add_argument("--domain_pair_features", default=None,
                   help="Optional path to a pair-level domain-domain association "
                        "TSV (human_acc, pathogen_acc, domain_pair_flag). If not "
                        "provided, this feature is skipped entirely (not zero-filled "
                        "-- the model architecture simply omits the extra input dim).")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--network_mode", choices=["full", "no_degree", "none"], default="none")
    p.add_argument("--use_localization", action="store_true")
    p.add_argument("--use_go", action="store_true")
    p.add_argument("--use_domain_pair", action="store_true")
    p.add_argument("--feat_proj_dim", type=int, default=32,
                   help="Fixed shared width both sides' engineered features are "
                        "projected to before concatenation with the base embedding.")
    p.add_argument("--max_chunks", type=int, default=8)
    p.add_argument("--mlp_hidden", type=int, default=128)
    p.add_argument("--num_epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    tag = (f"v3_net_{args.network_mode}_loc_{args.use_localization}_go_{args.use_go}"
           f"_dom_{args.use_domain_pair}_seed_{args.seed}")
    if args.checkpoint is None:
        args.checkpoint = f"checkpoints/mil_{tag}.pt"
    if args.report is None:
        args.report = f"results/benchmarks/mil_{tag}_report.json"
    return args


class FeatureProjector(nn.Module):
    """Projects a variable-width raw engineered-feature vector to a FIXED
    shared width, per chunk. If raw_dim==0 (no engineered features enabled
    for this side/config), falls back to a learned bias vector -- still
    trainable, not a permanent zero, unlike the old zero-padding approach."""

    def __init__(self, raw_dim, out_dim, dropout=0.1):
        super().__init__()
        self.raw_dim = raw_dim
        self.out_dim = out_dim
        if raw_dim > 0:
            self.proj = nn.Sequential(
                nn.Linear(raw_dim, out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, batch_shape):
        """x: (B, C, raw_dim) or None if raw_dim==0. batch_shape: (B, C)."""
        B, C = batch_shape
        if self.raw_dim > 0:
            return self.proj(x.reshape(B * C, self.raw_dim)).reshape(B, C, self.out_dim)
        return self.bias.view(1, 1, -1).expand(B, C, self.out_dim)


class MILMaxPoolV3Model(nn.Module):
    def __init__(self, embed_dim, human_raw_dim, viral_raw_dim, feat_proj_dim,
                 mlp_hidden, use_pair_feature, dropout=0.2):
        super().__init__()
        self.human_proj = FeatureProjector(human_raw_dim, feat_proj_dim, dropout)
        self.viral_proj = FeatureProjector(viral_raw_dim, feat_proj_dim, dropout)
        self.use_pair_feature = use_pair_feature
        final_chunk_dim = embed_dim + feat_proj_dim
        scorer_input_dim = final_chunk_dim * 2 + (1 if use_pair_feature else 0)
        self.scorer = nn.Sequential(
            nn.Linear(scorer_input_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden // 2, 1),
        )

    def forward(self, human_seq, human_feat, human_mask, viral_seq, viral_feat, viral_mask,
                pair_feature=None):
        B, Ch, D = human_seq.shape
        Cv = viral_seq.shape[1]

        h_proj = self.human_proj(human_feat, (B, Ch))
        v_proj = self.viral_proj(viral_feat, (B, Cv))
        h_full = torch.cat([human_seq, h_proj], dim=-1)  # (B, Ch, D+F)
        v_full = torch.cat([viral_seq, v_proj], dim=-1)  # (B, Cv, D+F)
        Dfull = h_full.shape[-1]

        h_exp = h_full.unsqueeze(2).expand(B, Ch, Cv, Dfull)
        v_exp = v_full.unsqueeze(1).expand(B, Ch, Cv, Dfull)
        pair_feats = torch.cat([h_exp, v_exp], dim=-1)  # (B, Ch, Cv, 2*Dfull)

        if self.use_pair_feature:
            # pair_feature: (B,) scalar per example -- broadcast identically
            # into every (i,j) chunk-pair position, since domain-domain
            # compatibility is a property of the PROTEIN PAIR, not of any
            # specific chunk combination.
            pf = pair_feature.view(B, 1, 1, 1).expand(B, Ch, Cv, 1)
            pair_feats = torch.cat([pair_feats, pf], dim=-1)

        scores = self.scorer(pair_feats.reshape(B * Ch * Cv, -1)).reshape(B, Ch, Cv)
        valid_pair_mask = human_mask.unsqueeze(2) & viral_mask.unsqueeze(1)
        scores = scores.masked_fill(~valid_pair_mask, MASKED_SCORE_FILL)
        pair_logit, _ = scores.reshape(B, Ch * Cv).max(dim=1)
        return pair_logit


def load_chunk_embeddings(h5_path, max_chunks):
    with h5py.File(h5_path, "r") as f:
        stored_max_chunks = f.attrs.get("max_chunks", None)
        if stored_max_chunks is not None and stored_max_chunks != max_chunks:
            raise RuntimeError(f"{h5_path} max_chunks mismatch: stored={stored_max_chunks}, requested={max_chunks}")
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


def load_network_features(path, network_mode):
    if network_mode == "none":
        return None, 0
    df = pd.read_csv(path, sep="\t")
    cols = ["degree", "betweenness", "closeness", "clustering_coef"] if network_mode == "full" \
        else ["betweenness", "closeness", "clustering_coef"]
    for c in cols:
        mu, sigma = df[c].mean(), df[c].std()
        df[c] = (df[c] - mu) / (sigma if sigma > 0 else 1.0)
    lookup = {row["human_acc"]: np.array([row[c] for c in cols] + [float(row["in_biogrid"])], dtype=np.float32)
              for _, row in df.iterrows()}
    return lookup, len(cols) + 1


def load_go_features(path):
    df = pd.read_csv(path, sep="\t")
    cat_cols = [c for c in df.columns if c != "human_acc"]
    lookup = {row["human_acc"]: row[cat_cols].to_numpy(dtype=np.float32) for _, row in df.iterrows()}
    return lookup, len(cat_cols)


def load_localization_features(human_path, viral_path):
    human_df = pd.read_csv(human_path, sep="\t")
    viral_df = pd.read_csv(viral_path, sep="\t")

    def onehot(category, categories):
        vec = np.zeros(len(categories), dtype=np.float32)
        vec[categories.index(category) if category in categories else categories.index("unknown")] = 1.0
        return vec

    human_lookup = {row["human_acc"]: onehot(row["category"], HUMAN_LOC_CATEGORIES) for _, row in human_df.iterrows()}
    viral_lookup = {row["pathogen_acc"]: onehot(row["category"], VIRAL_CLASS_CATEGORIES) for _, row in viral_df.iterrows()}
    return human_lookup, viral_lookup, len(HUMAN_LOC_CATEGORIES), len(VIRAL_CLASS_CATEGORIES)


def build_raw_feature_tensor(mask, acc_list, feature_lookup, feat_dim):
    """Returns a (N, max_chunks, feat_dim) array with the per-protein raw
    feature vector broadcast across all real (non-padding) chunks. Padding
    chunks get zeros (excluded from scoring via mask anyway)."""
    n, max_chunks = mask.shape
    out = np.zeros((n, max_chunks, feat_dim), dtype=np.float32)
    n_missing = 0
    for i, acc in enumerate(acc_list):
        vec = feature_lookup.get(acc)
        if vec is None:
            n_missing += 1
            continue
        out[i, mask[i]] = vec
    if n_missing:
        print(f"    NOTE: {n_missing}/{len(acc_list)} proteins missing from this "
              f"feature lookup -- zero vector default (explicit 'unknown')")
    return out


def build_row_indices(df, acc_col, idx_map, label):
    row_idx = df[acc_col].map(idx_map)
    valid = row_idx.notna()
    n_missing = int((~valid).sum())
    if n_missing:
        print(f"  [{label}] WARNING: {n_missing} rows skipped, chunk embeddings not found")
    return row_idx, valid


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.checkpoint) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)

    print(f"v3 ablation config: network_mode={args.network_mode}, "
          f"use_localization={args.use_localization}, use_go={args.use_go}, "
          f"use_domain_pair={args.use_domain_pair}, feat_proj_dim={args.feat_proj_dim}, "
          f"seed={args.seed}")
    print(f"  checkpoint -> {args.checkpoint}")
    print(f"  report -> {args.report}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("Loading cached chunk embeddings...")
    human_idx, human_seq_tensor, human_mask = load_chunk_embeddings(args.human_chunks, args.max_chunks)
    viral_idx, viral_seq_tensor, viral_mask = load_chunk_embeddings(args.viral_chunks, args.max_chunks)
    embed_dim = human_seq_tensor.shape[-1]
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral proteins, embed_dim={embed_dim}")

    human_acc_by_row = {v: k for k, v in human_idx.items()}
    viral_acc_by_row = {v: k for k, v in viral_idx.items()}
    human_acc_list = [human_acc_by_row[i] for i in range(len(human_idx))]
    viral_acc_list = [viral_acc_by_row[i] for i in range(len(viral_idx))]

    # --- Build RAW (unprojected) per-side feature tensors, kept separate
    # from the base sequence embedding this time -- projection happens
    # inside the model, not here. ---
    human_raw_blocks, viral_raw_blocks = [], []

    if args.network_mode != "none":
        print(f"Loading BioGRID network features (mode={args.network_mode})...")
        net_lookup, net_dim = load_network_features(args.network_features, args.network_mode)
        human_raw_blocks.append(build_raw_feature_tensor(human_mask, human_acc_list, net_lookup, net_dim))

    if args.use_localization:
        print("Loading localization / functional-class features...")
        h_loc, v_class, h_dim, v_dim = load_localization_features(args.human_localization, args.viral_class)
        human_raw_blocks.append(build_raw_feature_tensor(human_mask, human_acc_list, h_loc, h_dim))
        viral_raw_blocks.append(build_raw_feature_tensor(viral_mask, viral_acc_list, v_class, v_dim))

    if args.use_go:
        print("Loading GO-category features...")
        go_lookup, go_dim = load_go_features(args.human_go)
        human_raw_blocks.append(build_raw_feature_tensor(human_mask, human_acc_list, go_lookup, go_dim))

    human_raw = np.concatenate(human_raw_blocks, axis=-1) if human_raw_blocks else None
    viral_raw = np.concatenate(viral_raw_blocks, axis=-1) if viral_raw_blocks else None
    human_raw_dim = human_raw.shape[-1] if human_raw is not None else 0
    viral_raw_dim = viral_raw.shape[-1] if viral_raw is not None else 0
    print(f"Raw engineered-feature dims: human={human_raw_dim}, viral={viral_raw_dim} "
          f"(both projected to shared width {args.feat_proj_dim} inside the model -- no zero-padding)")

    # --- Optional pair-level domain-domain association feature ---
    domain_pair_lookup = None
    if args.use_domain_pair:
        if args.domain_pair_features is None or not os.path.exists(args.domain_pair_features):
            raise FileNotFoundError(
                "--use_domain_pair set but --domain_pair_features not provided or "
                "doesn't exist. Build it with build_domain_domain_features.py first."
            )
        dom_df = pd.read_csv(args.domain_pair_features, sep="\t")
        domain_pair_lookup = {(row["human_acc"], row["pathogen_acc"]): float(row["domain_pair_flag"])
                               for _, row in dom_df.iterrows()}
        print(f"Loaded {len(domain_pair_lookup):,} pair-level domain-domain flags")

    train_df = pd.read_csv(args.train_tsv, sep="\t")
    test_df = pd.read_csv(args.test_tsv, sep="\t")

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
        pair_feat = None
        if args.use_domain_pair:
            pair_feat = np.array([
                domain_pair_lookup.get((h, p), 0.0)
                for h, p in zip(df["human_acc"], df["pathogen_acc"])
            ], dtype=np.float32)
        print(f"  [{tag}] built {len(y):,} examples, {int(y.sum()):,} positive")
        return h_row_idx, v_row_idx, y, pair_feat

    h_idx_train, v_idx_train, y_train, pf_train = prep(train_df, "train")
    h_idx_test, v_idx_test, y_test, pf_test = prep(test_df, "test")
    print(f"  [sanity] test set size: {len(y_test):,} (compare to known baseline test size 55,578)")

    model = MILMaxPoolV3Model(embed_dim, human_raw_dim, viral_raw_dim, args.feat_proj_dim,
                               args.mlp_hidden, args.use_domain_pair).to(device)

    def get_batch_tensors(rows_h, rows_v):
        hb = torch.from_numpy(human_seq_tensor[rows_h]).to(device)
        hmb = torch.from_numpy(human_mask[rows_h]).to(device)
        hfb = torch.from_numpy(human_raw[rows_h]).to(device) if human_raw is not None else None
        vb = torch.from_numpy(viral_seq_tensor[rows_v]).to(device)
        vmb = torch.from_numpy(viral_mask[rows_v]).to(device)
        vfb = torch.from_numpy(viral_raw[rows_v]).to(device) if viral_raw is not None else None
        return hb, hfb, hmb, vb, vfb, vmb

    if os.path.exists(args.checkpoint):
        print(f"Checkpoint already exists at {args.checkpoint} -- loading and skipping training.")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        print(f"Training: {args.num_epochs} epochs, batch_size={args.batch_size}, "
              f"pos_weight={pos_weight.item():.2f}")

        n = len(y_train)
        start = time.time()
        best_auroc, best_epoch, best_state = -1.0, -1, None
        for epoch in range(args.num_epochs):
            model.train()
            perm = np.random.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, args.batch_size):
                idx = perm[i:i + args.batch_size]
                hb, hfb, hmb, vb, vfb, vmb = get_batch_tensors(h_idx_train[idx], v_idx_train[idx])
                yb = torch.from_numpy(y_train[idx]).to(device)
                pfb = torch.from_numpy(pf_train[idx]).to(device) if pf_train is not None else None

                optimizer.zero_grad()
                logits = model(hb, hfb, hmb, vb, vfb, vmb, pair_feature=pfb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(idx)
            elapsed = time.time() - start
            log_line = f"  epoch {epoch + 1}/{args.num_epochs}: loss={epoch_loss / n:.4f} (elapsed {elapsed:.0f}s)"

            if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch == args.num_epochs - 1):
                model.eval()
                with torch.no_grad():
                    logit_chunks = []
                    for i in range(0, len(y_test), 512):
                        hb, hfb, hmb, vb, vfb, vmb = get_batch_tensors(h_idx_test[i:i + 512], v_idx_test[i:i + 512])
                        pfb = torch.from_numpy(pf_test[i:i + 512]).to(device) if pf_test is not None else None
                        logit_chunks.append(model(hb, hfb, hmb, vb, vfb, vmb, pair_feature=pfb).cpu().numpy())
                    test_logits = np.concatenate(logit_chunks)
                test_probs = 1 / (1 + np.exp(-test_logits))
                test_auroc = roc_auc_score(y_test, test_probs)
                log_line += f"  [eval] test AUROC={test_auroc:.4f}"
                if test_auroc > best_auroc:
                    best_auroc, best_epoch = test_auroc, epoch + 1
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    log_line += "  <- new best"
                model.train()
            print(log_line)

        if best_state is not None:
            print(f"\nBest test AUROC during training: {best_auroc:.4f} at epoch {best_epoch} "
                  f"(final epoch {args.num_epochs} AUROC shown above)")
            final_state = model.state_dict()
            torch.save(final_state, args.checkpoint)
            best_ckpt_path = args.checkpoint.replace(".pt", "_BEST_ON_TEST_biased.pt")
            torch.save(best_state, best_ckpt_path)
            print(f"Saved FINAL-epoch checkpoint (unbiased, use this one) to {args.checkpoint}")
            print(f"Saved best-on-test checkpoint (biased, reference only) to {best_ckpt_path}")
        else:
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Saved checkpoint to {args.checkpoint}")

    model.eval()
    with torch.no_grad():
        logit_chunks = []
        for i in range(0, len(y_test), 512):
            hb, hfb, hmb, vb, vfb, vmb = get_batch_tensors(h_idx_test[i:i + 512], v_idx_test[i:i + 512])
            pfb = torch.from_numpy(pf_test[i:i + 512]).to(device) if pf_test is not None else None
            logit_chunks.append(model(hb, hfb, hmb, vb, vfb, vmb, pair_feature=pfb).cpu().numpy())
        logits = np.concatenate(logit_chunks)
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs > 0.5).astype(int)

    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    mcc = matthews_corrcoef(y_test, preds)

    report = {
        "architecture": "mil_maxpool_v3_projected", "network_mode": args.network_mode,
        "use_localization": args.use_localization, "use_go": args.use_go,
        "use_domain_pair": args.use_domain_pair, "feat_proj_dim": args.feat_proj_dim,
        "seed": args.seed, "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "test_positive_rate": float(y_test.mean()), "auroc": float(auroc),
        "aupr": float(aupr), "mcc": float(mcc),
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nBenchmark results (v3 projected architecture):")
    print(f"  AUROC: {auroc:.4f}   (v2 zero-pad net+loc+go combo: 0.7020)")
    print(f"  AUPR:  {aupr:.4f}")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
