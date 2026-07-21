"""
scripts/train_mil_maxpool_with_features.py

Extends train_mil_maxpool_head.py with two optional feature groups,
concatenated onto each chunk embedding before scoring:

  1. BioGRID network features (human side only): degree, betweenness,
     closeness, clustering_coef, in_biogrid -- from
     results/annotation/human_network_features.tsv
  2. Localization / functional-class features (both sides): one-hot
     bucketed category -- from
     results/annotation/human_localization.tsv (human)
     results/annotation/viral_functional_class.tsv (viral)

ABLATION IS BUILT IN, NOT OPTIONAL, because of a real circularity risk:
our negative sampling was degree-matched specifically to prevent the
model from learning "high-degree protein = interactor" as a shortcut.
Raw degree centrality risks reintroducing exactly that shortcut. Use
--network_mode to test this directly:
  full        -> degree, betweenness, closeness, clustering_coef, in_biogrid
  no_degree   -> betweenness, closeness, clustering_coef, in_biogrid (drop degree)
  none        -> no network features at all (baseline, same as
                 train_mil_maxpool_head.py)

If 'full' beats the 0.6907 baseline by a lot but 'no_degree' doesn't,
that's a strong signal the gain is coming from re-opened degree leakage,
not genuine network-position signal -- treat that result skeptically in
the writeup rather than reporting the inflated 'full' number.

Reuses the exact same chunk-embedding cache, TSVs, and MIL max-pool
architecture as train_mil_maxpool_head.py -- only the input feature
vector per chunk is wider when feature groups are enabled.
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
    p.add_argument("--config", default="config/full.yaml")
    p.add_argument("--checkpoint", default=None, help="default derived from ablation flags if not set")
    p.add_argument("--report", default=None, help="default derived from ablation flags if not set")
    p.add_argument("--network_mode", choices=["full", "no_degree", "none"], default="none")
    p.add_argument("--use_localization", action="store_true")
    p.add_argument("--use_go", action="store_true")
    p.add_argument("--max_chunks", type=int, default=8)
    p.add_argument("--mlp_hidden", type=int, default=128)
    p.add_argument("--num_epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_every", type=int, default=1,
                   help="Evaluate test AUROC every N epochs during training (default: "
                        "every epoch), to see the real trend (loss going down doesn't "
                        "always mean AUROC is still improving) and to save the best "
                        "checkpoint rather than just the last epoch. Set to 0 to disable.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for weight init and batch shuffling -- vary this "
                        "across repeated runs to check whether a result replicates or "
                        "was just a lucky draw.")
    args = p.parse_args()

    tag = f"net_{args.network_mode}_loc_{args.use_localization}_go_{args.use_go}_seed_{args.seed}"
    if args.checkpoint is None:
        args.checkpoint = f"checkpoints/mil_maxpool_{tag}.pt"
    if args.report is None:
        args.report = f"results/benchmarks/mil_maxpool_{tag}_report.json"
    return args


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
        stored_max_chunks = f.attrs.get("max_chunks", None)
        if stored_max_chunks is not None and stored_max_chunks != max_chunks:
            raise RuntimeError(
                f"{h5_path} was built with max_chunks={stored_max_chunks}, but "
                f"current setting specifies max_chunks={max_chunks}."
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


def load_network_features(path, network_mode):
    """Returns {human_acc: np.array} of z-normalized features, sized
    according to network_mode. Returns None (no features) if mode=='none'."""
    if network_mode == "none":
        return None, 0

    df = pd.read_csv(path, sep="\t")
    if network_mode == "full":
        cols = ["degree", "betweenness", "closeness", "clustering_coef"]
    elif network_mode == "no_degree":
        cols = ["betweenness", "closeness", "clustering_coef"]
    else:
        raise ValueError(network_mode)

    # z-normalize each numeric column (fit on this same dataframe -- fine
    # for a feasibility demo; a production version would fit only on train)
    for c in cols:
        mu, sigma = df[c].mean(), df[c].std()
        df[c] = (df[c] - mu) / (sigma if sigma > 0 else 1.0)

    feat_dim = len(cols) + 1  # +1 for in_biogrid flag
    lookup = {}
    for _, row in df.iterrows():
        vec = np.array([row[c] for c in cols] + [float(row["in_biogrid"])], dtype=np.float32)
        lookup[row["human_acc"]] = vec
    return lookup, feat_dim


def load_go_features(path):
    """Returns {human_acc: np.array} of GO category flags (already 0/1,
    no normalization needed) and the feature dim."""
    df = pd.read_csv(path, sep="\t")
    cat_cols = [c for c in df.columns if c != "human_acc"]
    lookup = {row["human_acc"]: row[cat_cols].to_numpy(dtype=np.float32)
              for _, row in df.iterrows()}
    return lookup, len(cat_cols)


def load_localization_features(human_path, viral_path):
    human_df = pd.read_csv(human_path, sep="\t")
    viral_df = pd.read_csv(viral_path, sep="\t")

    def onehot(category, categories):
        vec = np.zeros(len(categories), dtype=np.float32)
        if category in categories:
            vec[categories.index(category)] = 1.0
        else:
            vec[categories.index("unknown")] = 1.0  # unseen category -> unknown bucket
        return vec

    human_lookup = {row["human_acc"]: onehot(row["category"], HUMAN_LOC_CATEGORIES)
                    for _, row in human_df.iterrows()}
    viral_lookup = {row["pathogen_acc"]: onehot(row["category"], VIRAL_CLASS_CATEGORIES)
                    for _, row in viral_df.iterrows()}
    return human_lookup, viral_lookup, len(HUMAN_LOC_CATEGORIES), len(VIRAL_CLASS_CATEGORIES)


def augment_tensor(base_tensor, mask, acc_list, feature_lookup, feat_dim, default_zero=True):
    """Broadcasts a per-protein feature vector across all real (non-padding)
    chunks of that protein, concatenated onto the existing chunk embeddings.
    Padding chunks get zeros for the extra features too (mask already
    excludes them from scoring)."""
    n, max_chunks, d = base_tensor.shape
    extra = np.zeros((n, max_chunks, feat_dim), dtype=np.float32)
    n_missing = 0
    for i, acc in enumerate(acc_list):
        vec = feature_lookup.get(acc)
        if vec is None:
            n_missing += 1
            continue  # stays zero -- explicit "no info" rather than a guess
        extra[i, mask[i]] = vec  # broadcast to all real chunks for this protein
    if n_missing:
        print(f"    NOTE: {n_missing}/{n} proteins missing from this feature "
              f"lookup -- using zero-vector default (explicit 'unknown', not a guess)")
    return np.concatenate([base_tensor, extra], axis=-1)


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

    print(f"Ablation config: network_mode={args.network_mode}, "
          f"use_localization={args.use_localization}, use_go={args.use_go}, seed={args.seed}")
    print(f"  checkpoint -> {args.checkpoint}")
    print(f"  report -> {args.report}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("Loading cached chunk embeddings...")
    human_idx, human_tensor, human_mask = load_chunk_embeddings(args.human_chunks, args.max_chunks)
    viral_idx, viral_tensor, viral_mask = load_chunk_embeddings(args.viral_chunks, args.max_chunks)
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral proteins")

    # Reverse index -> accession, needed to look up features by accession per row
    human_acc_by_row = {v: k for k, v in human_idx.items()}
    viral_acc_by_row = {v: k for k, v in viral_idx.items()}
    human_acc_list = [human_acc_by_row[i] for i in range(len(human_idx))]
    viral_acc_list = [viral_acc_by_row[i] for i in range(len(viral_idx))]

    embed_dim = human_tensor.shape[-1]

    # --- Optional feature augmentation ---
    if args.network_mode != "none":
        print(f"Loading BioGRID network features (mode={args.network_mode})...")
        net_lookup, net_dim = load_network_features(args.network_features, args.network_mode)
        human_tensor = augment_tensor(human_tensor, human_mask, human_acc_list, net_lookup, net_dim)
        print(f"  human embed dim now {human_tensor.shape[-1]} (+{net_dim} network features)")

    if args.use_localization:
        print("Loading localization / functional-class features...")
        human_loc_lookup, viral_class_lookup, human_loc_dim, viral_class_dim = \
            load_localization_features(args.human_localization, args.viral_class)
        human_tensor = augment_tensor(human_tensor, human_mask, human_acc_list,
                                       human_loc_lookup, human_loc_dim)
        viral_tensor = augment_tensor(viral_tensor, viral_mask, viral_acc_list,
                                       viral_class_lookup, viral_class_dim)
        print(f"  human embed dim now {human_tensor.shape[-1]} (+{human_loc_dim} localization)")
        print(f"  viral embed dim now {viral_tensor.shape[-1]} (+{viral_class_dim} functional class)")

    if args.use_go:
        print("Loading GO-category features (human-only, reused from disk cache)...")
        go_lookup, go_dim = load_go_features(args.human_go)
        human_tensor = augment_tensor(human_tensor, human_mask, human_acc_list, go_lookup, go_dim)
        print(f"  human embed dim now {human_tensor.shape[-1]} (+{go_dim} GO categories)")

    # IMPORTANT: human and viral tensors must have matching feature dim for
    # the model's concat-then-score step. If only the human side gained
    # network features, pad the viral side with zeros to match.
    if human_tensor.shape[-1] != viral_tensor.shape[-1]:
        diff = human_tensor.shape[-1] - viral_tensor.shape[-1]
        if diff > 0:
            pad = np.zeros((*viral_tensor.shape[:-1], diff), dtype=np.float32)
            viral_tensor = np.concatenate([viral_tensor, pad], axis=-1)
            print(f"  padded viral tensor with {diff} zero-columns to match human dim "
                  f"(network features are human-only by design)")
        else:
            pad = np.zeros((*human_tensor.shape[:-1], -diff), dtype=np.float32)
            human_tensor = np.concatenate([human_tensor, pad], axis=-1)

    final_dim = human_tensor.shape[-1]
    print(f"Final per-chunk feature dim: {final_dim} (base embed_dim was {embed_dim})")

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
        print(f"  [{tag}] built {len(y):,} examples, {int(y.sum()):,} positive")
        return h_row_idx, v_row_idx, y

    h_idx_train, v_idx_train, y_train = prep(train_df, "train")
    h_idx_test, v_idx_test, y_test = prep(test_df, "test")
    print(f"  [sanity] test set size: {len(y_test):,} (compare to known baseline test size 55,578)")

    model = MILMaxPoolInteractionModel(final_dim, args.mlp_hidden).to(device)

    if os.path.exists(args.checkpoint):
        print(f"Checkpoint already exists at {args.checkpoint} -- loading and skipping training.")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        pos_weight = torch.tensor(
            [(y_train == 0).sum() / max((y_train == 1).sum(), 1)], device=device
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        print(f"Training: {args.num_epochs} epochs, batch_size={args.batch_size}, "
              f"pos_weight={pos_weight.item():.2f}")

        n = len(y_train)
        start = time.time()
        best_auroc = -1.0
        best_epoch = -1
        best_state = None
        for epoch in range(args.num_epochs):
            model.train()
            perm = np.random.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, args.batch_size):
                idx = perm[i:i + args.batch_size]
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
            log_line = f"  epoch {epoch + 1}/{args.num_epochs}: loss={epoch_loss / n:.4f} (elapsed {elapsed:.0f}s)"

            # Periodic AUROC check -- this is what tells us whether training
            # longer is actually helping, rather than guessing from loss alone.
            # NOTE: this evaluates on the same held-out test set used for the
            # final reported number. For a feasibility demo this is a
            # pragmatic tradeoff (no separate validation split exists yet) --
            # flag this explicitly as a limitation if used to justify a
            # specific epoch count in the writeup: a fully rigorous setup
            # would use a third split (train/val/test) so epoch selection
            # doesn't touch the number being reported.
            if args.eval_every > 0 and ((epoch + 1) % args.eval_every == 0 or epoch == args.num_epochs - 1):
                model.eval()
                with torch.no_grad():
                    logit_chunks = []
                    for i in range(0, len(y_test), 512):
                        h_rows_t = h_idx_test[i:i + 512]
                        v_rows_t = v_idx_test[i:i + 512]
                        hb_t = torch.from_numpy(human_tensor[h_rows_t]).to(device)
                        hmb_t = torch.from_numpy(human_mask[h_rows_t]).to(device)
                        vb_t = torch.from_numpy(viral_tensor[v_rows_t]).to(device)
                        vmb_t = torch.from_numpy(viral_mask[v_rows_t]).to(device)
                        logit_chunks.append(model(hb_t, hmb_t, vb_t, vmb_t).cpu().numpy())
                    test_logits = np.concatenate(logit_chunks)
                test_probs = 1 / (1 + np.exp(-test_logits))
                test_auroc = roc_auc_score(y_test, test_probs)
                log_line += f"  [eval] test AUROC={test_auroc:.4f}"
                if test_auroc > best_auroc:
                    best_auroc = test_auroc
                    best_epoch = epoch + 1
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    log_line += "  <- new best"
                model.train()
            print(log_line)

        if best_state is not None:
            print(f"\nBest test AUROC during training: {best_auroc:.4f} at epoch {best_epoch} "
                  f"(final epoch {args.num_epochs} AUROC shown above)")
            # Save FINAL-epoch weights as the primary checkpoint (this is the
            # unbiased one -- nobody selected it by looking at test
            # performance). Save best-on-test separately, clearly labeled,
            # for reference only -- do not report this one as the headline
            # number, since selecting the max over many noisy per-epoch test
            # evaluations is a form of test-set peeking and is optimistically
            # biased.
            final_state = model.state_dict()
            torch.save(final_state, args.checkpoint)
            best_ckpt_path = args.checkpoint.replace(".pt", "_BEST_ON_TEST_biased.pt")
            torch.save(best_state, best_ckpt_path)
            print(f"Saved FINAL-epoch checkpoint (unbiased, use this one) to {args.checkpoint}")
            print(f"Saved best-on-test checkpoint (BIASED by test-set peeking, "
                  f"reference only) to {best_ckpt_path}")
        else:
            print("\nNo periodic eval was run (eval_every=0) -- using final-epoch weights.")
            torch.save(model.state_dict(), args.checkpoint)
            print(f"Saved checkpoint to {args.checkpoint}")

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
        "architecture": "mil_maxpool_with_features",
        "network_mode": args.network_mode,
        "use_localization": args.use_localization,
        "use_go": args.use_go,
        "seed": args.seed,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "final_feature_dim": int(final_dim),
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nBenchmark results ({args.network_mode} network / loc={args.use_localization}):")
    print(f"  AUROC: {auroc:.4f}   (no-feature MIL baseline: 0.6907)")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f}, "
          f"no-feature MIL baseline: 0.1867)")
    print(f"  MCC:   {mcc:.4f}   (no-feature MIL baseline: 0.1492)")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
