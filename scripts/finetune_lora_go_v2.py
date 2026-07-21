"""
scripts/finetune_lora_go.py

Same as finetune_lora.py (LoRA fine-tuning of ESM-2, resumable checkpoints,
per-epoch validation, early stopping) with one addition: GO-term features
are concatenated onto the classifier head's input, the same feature that
gave the best single-feature result on frozen embeddings (0.727 AUROC vs
0.691 baseline MIL) in the feature-augmentation experiments.

WHY THIS NEEDS A SEPARATE SCRIPT rather than just editing finetune_lora.py:
GO features are looked up by human protein accession (human_acc), which the
plain LoRA script never used -- it only ever sees human_seq/pathogen_seq
text. Keeping this as a separate file means the plain no-GO LoRA run stays
untouched and comparable, same "isolate the one variable" discipline used
for the MIL feature ablations.

ARCHITECTURE CHANGE: ClassifierHead's input width grows from embed_dim*2 to
embed_dim*2 + go_dim (go_dim is read from the GO features file's column
count at runtime, not hardcoded, so this doesn't silently break if the
curated GO category list changes). GO features are human-only, so they are
appended once per pair -- no zero-padding trick needed here since this
isn't matching two per-protein tensors of equal width (that pattern was
for the chunk-based MIL model; here there's already a single concatenated
vector by design).

Missing GO lookups (a human_acc not present in the GO features file) get an
explicit zero vector -- "unknown", not a guess -- same convention used for
missing BioGRID network features.

Resume/checkpoint/early-stopping behavior is identical to finetune_lora.py;
see that file's docstring for details. Re-running the same command after an
interruption resumes automatically.
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
from transformers import AutoModel, AutoTokenizer

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    print("ERROR: peft not installed. Run: pip install peft accelerate -q")
    raise

try:
    TRAIN_TSV = snakemake.input.train
    TEST_TSV = snakemake.input.test
    VAL_TSV = snakemake.input.val
    OUT_CHECKPOINT = snakemake.output.checkpoint
    OUT_REPORT = snakemake.output.report
    MODEL_NAME = snakemake.config.get("esm2_model", "facebook/esm2_t33_650M_UR50D")
    FT_MAX_LENGTH = snakemake.config.get("finetune_max_length", 512)
    LORA_R = snakemake.config.get("lora_r", 8)
    LORA_ALPHA = snakemake.config.get("lora_alpha", 16)
    LORA_DROPOUT = snakemake.config.get("lora_dropout", 0.05)
    LORA_TARGETS = snakemake.config.get("lora_target_modules", ["query", "key", "value"])
    MICRO_BATCH = snakemake.config.get("finetune_micro_batch_size", 4)
    GRAD_ACCUM = snakemake.config.get("finetune_grad_accum_steps", 8)
    FT_LR = snakemake.config.get("finetune_lr", 2e-4)
    FT_EPOCHS = snakemake.config.get("finetune_epochs", 2)
    TRAIN_SUBSAMPLE = snakemake.config.get("finetune_train_subsample", 2000)
    VAL_SUBSAMPLE = snakemake.config.get("finetune_val_subsample", 2000)
    TEST_SUBSAMPLE = snakemake.config.get("finetune_test_subsample", 500)
    USE_GRAD_CKPT = snakemake.config.get("finetune_grad_checkpointing", True)
    EVAL_EVERY_EPOCHS = snakemake.config.get("finetune_eval_every_epochs", 0)
    SAVE_EVERY_UPDATES = snakemake.config.get("finetune_save_every_updates", 100)
    EARLY_STOP_PATIENCE = snakemake.config.get("finetune_early_stop_patience", 0)
    USE_GO = snakemake.config.get("finetune_use_go", True)
    GO_FEATURES_PATH = snakemake.config.get("finetune_go_features_path",
                                             "results/annotation/human_go_features.tsv")
except NameError:
    import yaml
    TRAIN_TSV, TEST_TSV, VAL_TSV = sys.argv[1:4]
    cfg_path = sys.argv[4] if len(sys.argv) > 4 else "config/debug.yaml"
    OUT_CHECKPOINT = sys.argv[5] if len(sys.argv) > 5 else "checkpoints/lora_finetune.pt"
    OUT_REPORT = sys.argv[6] if len(sys.argv) > 6 else "results/benchmarks/lora_finetune_report.json"

    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: config path {cfg_path} does not exist -- using hardcoded defaults")
    MODEL_NAME = _cfg.get("esm2_model", "facebook/esm2_t33_650M_UR50D")
    FT_MAX_LENGTH = _cfg.get("finetune_max_length", 512)
    LORA_R = _cfg.get("lora_r", 8)
    LORA_ALPHA = _cfg.get("lora_alpha", 16)
    LORA_DROPOUT = _cfg.get("lora_dropout", 0.05)
    LORA_TARGETS = _cfg.get("lora_target_modules", ["query", "key", "value"])
    MICRO_BATCH = _cfg.get("finetune_micro_batch_size", 4)
    GRAD_ACCUM = _cfg.get("finetune_grad_accum_steps", 8)
    FT_LR = _cfg.get("finetune_lr", 2e-4)
    FT_EPOCHS = _cfg.get("finetune_epochs", 2)
    TRAIN_SUBSAMPLE = _cfg.get("finetune_train_subsample", 2000)
    VAL_SUBSAMPLE = _cfg.get("finetune_val_subsample", 2000)
    TEST_SUBSAMPLE = _cfg.get("finetune_test_subsample", 500)
    USE_GRAD_CKPT = _cfg.get("finetune_grad_checkpointing", True)
    EVAL_EVERY_EPOCHS = _cfg.get("finetune_eval_every_epochs", 0)
    SAVE_EVERY_UPDATES = _cfg.get("finetune_save_every_updates", 100)
    EARLY_STOP_PATIENCE = _cfg.get("finetune_early_stop_patience", 0)
    USE_GO = _cfg.get("finetune_use_go", True)
    GO_FEATURES_PATH = _cfg.get("finetune_go_features_path",
                                 "results/annotation/human_go_features.tsv")
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"model={MODEL_NAME}, lora_r={LORA_R}, micro_batch={MICRO_BATCH}, "
          f"grad_accum={GRAD_ACCUM} (effective batch={MICRO_BATCH*GRAD_ACCUM}), "
          f"lr={FT_LR}, epochs={FT_EPOCHS}, "
          f"train_subsample={TRAIN_SUBSAMPLE}, val_subsample={VAL_SUBSAMPLE}, "
          f"test_subsample={TEST_SUBSAMPLE}, "
          f"save_every_updates={SAVE_EVERY_UPDATES}, early_stop_patience={EARLY_STOP_PATIENCE}, "
          f"use_go={USE_GO}")
    print(f"  train={TRAIN_TSV}")
    print(f"  val={VAL_TSV}  (used for early-stopping/best-checkpoint selection)")
    print(f"  test={TEST_TSV}  (touched ONLY ONCE, for final reported metrics)")
    print(f"  checkpoint -> {OUT_CHECKPOINT}")
    print(f"  report -> {OUT_REPORT}")

os.makedirs(os.path.dirname(OUT_CHECKPOINT) or ".", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)

_root, _ext = os.path.splitext(OUT_CHECKPOINT)
BEST_CHECKPOINT = f"{_root}_best{_ext}"


class ClassifierHead(nn.Module):
    def __init__(self, embed_dim, go_dim=0, hidden_dim=256, dropout=0.2):
        super().__init__()
        input_dim = embed_dim * 2 + go_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, combined):
        return self.net(combined).squeeze(-1)


def mean_pool(last_hidden_state, input_ids, attention_mask, tokenizer):
    special_ids = {tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}
    mask = attention_mask.clone().float()
    for sid in special_ids:
        if sid is not None:
            mask = mask * (input_ids != sid).float()
    summed = (last_hidden_state * mask.unsqueeze(-1)).sum(dim=1)
    counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return summed / counts


def load_and_subsample(path, n, seed=42):
    df = pd.read_csv(path, sep="\t")
    if n is not None and n < len(df):
        frac = n / len(df)
        parts = [group.sample(frac=frac, random_state=seed) for _, group in df.groupby("label")]
        df = pd.concat(parts, ignore_index=True)
    return df


def load_go_features(path):
    """Returns (lookup dict: human_acc -> np.float32 array, go_dim, column names).
    Missing accessions get an explicit zero vector at lookup time -- see
    get_go_batch -- rather than being silently dropped or imputed."""
    if not path or not os.path.exists(path):
        print(f"WARNING: GO features path '{path}' not found -- GO features disabled for this run.")
        return {}, 0, []
    go_df = pd.read_csv(path, sep="\t")
    feature_cols = [c for c in go_df.columns if c != "human_acc"]
    lookup = {
        row["human_acc"]: row[feature_cols].to_numpy(dtype=np.float32)
        for _, row in go_df.iterrows()
    }
    print(f"Loaded GO features: {len(lookup):,} accessions, {len(feature_cols)} categories "
          f"({', '.join(feature_cols)})")
    return lookup, len(feature_cols), feature_cols


def get_go_batch(batch_df, go_lookup, go_dim, device):
    """Look up GO vector per row by human_acc; explicit zero vector ('unknown',
    not a guess) for any accession missing from the lookup table."""
    if go_dim == 0:
        return None
    n_missing = 0
    vecs = []
    for acc in batch_df["human_acc"]:
        v = go_lookup.get(acc)
        if v is None:
            v = np.zeros(go_dim, dtype=np.float32)
            n_missing += 1
        vecs.append(v)
    if n_missing:
        get_go_batch.total_missing = getattr(get_go_batch, "total_missing", 0) + n_missing
    return torch.from_numpy(np.stack(vecs)).to(device)


def forward_pass(peft_model, tokenizer, human_seqs, viral_seqs, device, max_length):
    all_seqs = human_seqs + viral_seqs
    inputs = tokenizer(all_seqs, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = peft_model(**inputs)
    pooled = mean_pool(outputs.last_hidden_state, inputs["input_ids"],
                        inputs["attention_mask"], tokenizer)
    b = len(human_seqs)
    return pooled[:b], pooled[b:]


def evaluate(peft_model, head, tokenizer, df, device, max_length, micro_batch, go_lookup, go_dim):
    peft_model.eval()
    head.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for i in range(0, len(df), micro_batch):
            batch = df.iloc[i:i + micro_batch]
            h_seqs = batch["human_seq"].tolist()
            v_seqs = batch["pathogen_seq"].tolist()
            labels = batch["label"].to_numpy(dtype=np.float32)
            h_pooled, v_pooled = forward_pass(peft_model, tokenizer, h_seqs, v_seqs, device, max_length)
            combined = torch.cat([h_pooled, v_pooled], dim=-1)
            go_vec = get_go_batch(batch, go_lookup, go_dim, device)
            if go_vec is not None:
                combined = torch.cat([combined, go_vec], dim=-1)
            logits = head(combined).cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            all_probs.append(probs)
            all_labels.append(labels)
    return np.concatenate(all_probs), np.concatenate(all_labels)


def save_checkpoint(path, peft_model, head, optimizer, epoch, updates_done_this_epoch,
                     global_update_count, best_auroc, evals_since_improve):
    tmp_path = path + ".tmp"
    torch.save({
        "peft_model": peft_model.state_dict(),
        "head": head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "updates_done_this_epoch": updates_done_this_epoch,
        "global_update_count": global_update_count,
        "best_auroc": best_auroc,
        "evals_since_improve": evals_since_improve,
    }, tmp_path)
    os.replace(tmp_path, path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    go_lookup, go_dim, go_cols = ({}, 0, [])
    if USE_GO:
        go_lookup, go_dim, go_cols = load_go_features(GO_FEATURES_PATH)
    else:
        print("GO features disabled (finetune_use_go=false) -- running as plain LoRA.")

    print(f"Loading base model {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModel.from_pretrained(MODEL_NAME)

    if USE_GRAD_CKPT:
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
        print("  gradient checkpointing enabled (trades compute for memory)")

    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS, bias="none",
    )
    try:
        peft_model = get_peft_model(base_model, lora_config).to(device)
    except ValueError:
        print("ERROR wrapping model with LoRA -- target_modules likely don't match "
              "this model's actual layer names. Modules containing "
              "query/key/value/dense:")
        for name, _ in base_model.named_modules():
            if any(k in name for k in ["query", "key", "value", "dense"]):
                print(" ", name)
        raise

    n_trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in peft_model.parameters())
    print(f"  LoRA trainable params: {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.3f}%)")

    embed_dim = base_model.config.hidden_size
    head = ClassifierHead(embed_dim, go_dim=go_dim).to(device)
    print(f"  classifier head input dim: {embed_dim * 2 + go_dim} "
          f"({embed_dim} x 2 pooled embeddings + {go_dim} GO features)")

    print(f"Loading data (subsampling train to {TRAIN_SUBSAMPLE}, val to {VAL_SUBSAMPLE}, "
          f"test to {TEST_SUBSAMPLE})...")
    train_df = load_and_subsample(TRAIN_TSV, TRAIN_SUBSAMPLE)
    val_df = load_and_subsample(VAL_TSV, VAL_SUBSAMPLE)
    test_df = load_and_subsample(TEST_TSV, TEST_SUBSAMPLE)
    print(f"  train: {len(train_df):,} pairs ({int(train_df['label'].sum())} positive)")
    print(f"  val:   {len(val_df):,} pairs ({int(val_df['label'].sum())} positive) "
          f"-- used for early-stopping / best-checkpoint selection")
    print(f"  test:  {len(test_df):,} pairs ({int(test_df['label'].sum())} positive) "
          f"-- touched ONLY ONCE, at the very end, for final reported metrics")

    if go_dim:
        n_train_covered = train_df["human_acc"].isin(go_lookup.keys()).sum()
        print(f"  GO coverage on train: {n_train_covered:,}/{len(train_df):,} pairs have a "
              f"known human_acc in the GO table ({100 * n_train_covered / len(train_df):.1f}%)")

    y_train_all = train_df["label"].to_numpy()
    pos_weight = torch.tensor(
        [(y_train_all == 0).sum() / max((y_train_all == 1).sum(), 1)], device=device
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=FT_LR)

    # ---- resume logic ----
    start_epoch = 0
    resume_update_offset = 0
    global_update_count = 0
    best_auroc = -1.0
    evals_since_improve = 0

    if os.path.exists(OUT_CHECKPOINT):
        print(f"Found existing checkpoint at {OUT_CHECKPOINT} -- resuming training from it.")
        # PyTorch 2.6+ changed torch.load's default to weights_only=True,
        # which blocks loading checkpoints containing non-tensor objects
        # (e.g. best_auroc as a numpy scalar). This is our own checkpoint,
        # created by this same script -- safe to disable that restriction.
        state = torch.load(OUT_CHECKPOINT, map_location=device, weights_only=False)
        peft_model.load_state_dict(state["peft_model"], strict=False)
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state["epoch"]
        resume_update_offset = state.get("updates_done_this_epoch", 0)
        global_update_count = state.get("global_update_count", 0)
        best_auroc = state.get("best_auroc", -1.0)
        evals_since_improve = state.get("evals_since_improve", 0)
        print(f"  resuming at epoch {start_epoch + 1}/{FT_EPOCHS}, "
              f"{resume_update_offset} optimizer updates already done this epoch, "
              f"{global_update_count} total updates so far, "
              f"best_auroc so far = {best_auroc:.4f}")
    else:
        print("No existing checkpoint found -- starting fresh.")

    epoch = start_epoch - 1  # in case the loop below never executes
    if start_epoch >= FT_EPOCHS:
        print("Checkpoint shows training already complete for the configured "
              "epoch count -- skipping straight to final evaluation.")
    else:
        print(f"Training: {FT_EPOCHS} epochs, micro_batch={MICRO_BATCH}, "
              f"grad_accum={GRAD_ACCUM} (effective batch={MICRO_BATCH * GRAD_ACCUM}), "
              f"pos_weight={pos_weight.item():.2f}, go_dim={go_dim}")
        print("NOTE: this is much slower per-step than the cached-embedding "
              "training elsewhere in this pipeline -- every step is a live "
              "forward+backward pass through the model, not a cached lookup.")

        n = len(train_df)
        start = time.time()
        stop_early = False

        for epoch in range(start_epoch, FT_EPOCHS):
            peft_model.train()
            head.train()
            perm = train_df.sample(frac=1, random_state=epoch).reset_index(drop=True)
            epoch_loss = 0.0
            n_loss_terms = 0
            optimizer.zero_grad()

            resuming_this_epoch = (epoch == start_epoch and resume_update_offset > 0)
            skip_micro_steps = resume_update_offset * GRAD_ACCUM if resuming_this_epoch else 0
            update_count_this_epoch = resume_update_offset if resuming_this_epoch else 0
            if resuming_this_epoch:
                print(f"  epoch {epoch + 1}: skipping first {skip_micro_steps} micro-batches "
                      f"already covered before the interruption")

            for step_i, i in enumerate(range(0, n, MICRO_BATCH)):
                if step_i < skip_micro_steps:
                    continue

                batch = perm.iloc[i:i + MICRO_BATCH]
                h_seqs = batch["human_seq"].tolist()
                v_seqs = batch["pathogen_seq"].tolist()
                labels = torch.from_numpy(batch["label"].to_numpy(dtype=np.float32)).to(device)

                h_pooled, v_pooled = forward_pass(peft_model, tokenizer, h_seqs, v_seqs, device, FT_MAX_LENGTH)
                combined = torch.cat([h_pooled, v_pooled], dim=-1)
                go_vec = get_go_batch(batch, go_lookup, go_dim, device)
                if go_vec is not None:
                    combined = torch.cat([combined, go_vec], dim=-1)
                logits = head(combined)
                loss = criterion(logits, labels) / GRAD_ACCUM
                loss.backward()
                epoch_loss += loss.item() * GRAD_ACCUM * len(batch)
                n_loss_terms += len(batch)

                if (step_i + 1) % GRAD_ACCUM == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    update_count_this_epoch += 1
                    global_update_count += 1

                    if SAVE_EVERY_UPDATES and global_update_count % SAVE_EVERY_UPDATES == 0:
                        save_checkpoint(OUT_CHECKPOINT, peft_model, head, optimizer,
                                         epoch, update_count_this_epoch, global_update_count,
                                         best_auroc, evals_since_improve)
                        elapsed = time.time() - start
                        print(f"  epoch {epoch + 1}, step {step_i}/{n // MICRO_BATCH}, "
                              f"elapsed {elapsed:.0f}s -- checkpoint saved "
                              f"({global_update_count} total updates)")
                elif step_i % 100 == 0:
                    elapsed = time.time() - start
                    print(f"  epoch {epoch + 1}, step {step_i}/{n // MICRO_BATCH}, elapsed {elapsed:.0f}s")

            optimizer.step()
            optimizer.zero_grad()
            update_count_this_epoch += 1
            global_update_count += 1

            elapsed = time.time() - start
            avg_loss = epoch_loss / max(n_loss_terms, 1)
            note = " (partial -- epoch resumed partway through)" if resuming_this_epoch else ""
            n_missing = getattr(get_go_batch, "total_missing", 0)
            miss_note = f", GO lookup misses so far: {n_missing:,}" if go_dim else ""
            print(f"epoch {epoch + 1}/{FT_EPOCHS}: loss={avg_loss:.4f}{note} "
                  f"(elapsed {elapsed:.0f}s){miss_note}")

            save_checkpoint(OUT_CHECKPOINT, peft_model, head, optimizer,
                             epoch + 1, 0, global_update_count,
                             best_auroc, evals_since_improve)

            if EVAL_EVERY_EPOCHS and (epoch + 1) % EVAL_EVERY_EPOCHS == 0:
                probs_ep, y_ep = evaluate(peft_model, head, tokenizer, val_df, device,
                                           FT_MAX_LENGTH, MICRO_BATCH, go_lookup, go_dim)
                auroc_ep = roc_auc_score(y_ep, probs_ep)
                aupr_ep = average_precision_score(y_ep, probs_ep)
                print(f"  [epoch {epoch + 1} VAL eval] AUROC={auroc_ep:.4f} AUPR={aupr_ep:.4f} "
                      f"(random baseline={y_ep.mean():.4f}) -- this is validation, not test")
                peft_model.train()
                head.train()

                if auroc_ep > best_auroc:
                    best_auroc = auroc_ep
                    evals_since_improve = 0
                    save_checkpoint(BEST_CHECKPOINT, peft_model, head, optimizer,
                                     epoch + 1, 0, global_update_count,
                                     best_auroc, evals_since_improve)
                    print(f"  new best AUROC ({best_auroc:.4f}) -- saved to {BEST_CHECKPOINT}")
                else:
                    evals_since_improve += 1
                    print(f"  no improvement over best ({best_auroc:.4f}): "
                          f"{evals_since_improve} eval(s) since last improvement")
                    if EARLY_STOP_PATIENCE and evals_since_improve >= EARLY_STOP_PATIENCE:
                        print(f"Early stopping: no improvement for "
                              f"{EARLY_STOP_PATIENCE} consecutive eval checks.")
                        stop_early = True

            if stop_early:
                break

        print(f"Training loop finished after epoch {epoch + 1} "
              f"({global_update_count} total optimizer updates).")

    used_checkpoint = "final training state"
    if os.path.exists(BEST_CHECKPOINT):
        print(f"Loading best checkpoint ({BEST_CHECKPOINT}) for final evaluation, "
              f"rather than the latest (possibly overfit) state.")
        best_state = torch.load(BEST_CHECKPOINT, map_location=device, weights_only=False)
        peft_model.load_state_dict(best_state["peft_model"], strict=False)
        head.load_state_dict(best_state["head"])
        used_checkpoint = BEST_CHECKPOINT
    else:
        print("No best checkpoint found (EVAL_EVERY_EPOCHS may be 0, or training "
              "never reached an eval point) -- evaluating the final training state instead.")

    print("Evaluating on TEST set (first and only time it is touched)...")
    probs, y_test = evaluate(peft_model, head, tokenizer, test_df, device,
                              FT_MAX_LENGTH, MICRO_BATCH, go_lookup, go_dim)
    preds = (probs > 0.5).astype(int)

    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    mcc = matthews_corrcoef(y_test, preds)

    report = {
        "architecture": "lora_finetune_go" if go_dim else "lora_finetune",
        "esm2_model": MODEL_NAME,
        "use_go": bool(go_dim),
        "go_categories": go_cols,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "checkpoint_used_for_eval": used_checkpoint,
        "checkpoint_selected_via": "validation set (not test)" if os.path.exists(BEST_CHECKPOINT) else "final training state",
        "global_update_count": global_update_count,
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "lora_r": LORA_R,
        "trainable_param_fraction": n_trainable / n_total,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nLoRA fine-tuning results (HONEST -- test set touched exactly once, "
          f"n={len(test_df)}, use_go={bool(go_dim)}, using {used_checkpoint}):")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f})")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
