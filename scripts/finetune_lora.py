"""
scripts/finetune_lora.py

Tests whether fine-tuning ESM-2's own representations (not just training a
head on frozen embeddings) closes some of the gap to published methods
like PLM-interact, which fine-tune end-to-end. Uses LoRA (Low-Rank
Adaptation) rather than full fine-tuning: the 650M base model stays
frozen, and small trainable low-rank matrices are injected into the
attention layers, updated jointly with a classifier head on top.

SCOPE: deliberately kept architecturally identical to the working MLP
baseline (mean-pooled human + pathogen representations, concatenated,
small classifier) -- fine-tuning is the ONLY variable being changed here,
not also the downstream architecture. This isolates whether fine-tuning
itself helps, rather than repeating the earlier mistake of changing
multiple things at once and not being able to attribute the result.

THIS IS A FUNDAMENTALLY SLOWER TRAINING REGIME than everything else in
this pipeline: every step requires a live forward+backward pass through
the model for both proteins in a pair, since there's no cached-embedding
shortcut once the encoder itself is being updated. Default settings here
use a SMALL SUBSAMPLE for a first smoke-test run to validate correctness
before committing real time to a larger run -- this integration (peft +
ESM2 + our custom dual-encoder joint training) hasn't been tested before,
so expect the first attempt may need a debugging pass, same as everything
else built today.

Sequences are truncated to finetune_max_length (no chunking) for
tractability -- reintroduces the truncation limitation we otherwise fixed
elsewhere, accepted here as a scope tradeoff for a time-boxed experiment.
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
    TEST_SUBSAMPLE = snakemake.config.get("finetune_test_subsample", 500)
    USE_GRAD_CKPT = snakemake.config.get("finetune_grad_checkpointing", True)
except NameError:
    import yaml
    TRAIN_TSV, TEST_TSV = sys.argv[1:3]
    cfg_path = sys.argv[3] if len(sys.argv) > 3 else "config/debug.yaml"
    OUT_CHECKPOINT = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/lora_finetune.pt"
    OUT_REPORT = sys.argv[5] if len(sys.argv) > 5 else "results/benchmarks/lora_finetune_report.json"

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
    TEST_SUBSAMPLE = _cfg.get("finetune_test_subsample", 500)
    USE_GRAD_CKPT = _cfg.get("finetune_grad_checkpointing", True)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"model={MODEL_NAME}, lora_r={LORA_R}, micro_batch={MICRO_BATCH}, "
          f"grad_accum={GRAD_ACCUM} (effective batch={MICRO_BATCH*GRAD_ACCUM}), "
          f"lr={FT_LR}, epochs={FT_EPOCHS}, "
          f"train_subsample={TRAIN_SUBSAMPLE}, test_subsample={TEST_SUBSAMPLE}")
    print(f"  checkpoint -> {OUT_CHECKPOINT}")
    print(f"  report -> {OUT_REPORT}")

os.makedirs(os.path.dirname(OUT_CHECKPOINT) or ".", exist_ok=True)
os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)


class ClassifierHead(nn.Module):
    def __init__(self, embed_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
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
        # stratified by label so the subsample keeps the same imbalance ratio
        df = df.groupby("label", group_keys=False).apply(
            lambda g: g.sample(frac=n / len(df), random_state=seed)
        ).reset_index(drop=True)
    return df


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


def evaluate(peft_model, head, tokenizer, df, device, max_length, micro_batch):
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
            logits = head(combined).cpu().numpy()
            probs = 1 / (1 + np.exp(-logits))
            all_probs.append(probs)
            all_labels.append(labels)
    return np.concatenate(all_probs), np.concatenate(all_labels)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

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
    head = ClassifierHead(embed_dim).to(device)

    print(f"Loading data (subsampling train to {TRAIN_SUBSAMPLE}, test to {TEST_SUBSAMPLE})...")
    train_df = load_and_subsample(TRAIN_TSV, TRAIN_SUBSAMPLE)
    test_df = load_and_subsample(TEST_TSV, TEST_SUBSAMPLE)
    print(f"  train: {len(train_df):,} pairs ({int(train_df['label'].sum())} positive)")
    print(f"  test:  {len(test_df):,} pairs ({int(test_df['label'].sum())} positive)")

    if os.path.exists(OUT_CHECKPOINT):
        print(f"Checkpoint already exists at {OUT_CHECKPOINT} -- loading and "
              f"skipping training. Delete this file to force a fresh run.")
        state = torch.load(OUT_CHECKPOINT, map_location=device)
        peft_model.load_state_dict(state["peft_model"], strict=False)
        head.load_state_dict(state["head"])
    else:
        y_train_all = train_df["label"].to_numpy()
        pos_weight = torch.tensor(
            [(y_train_all == 0).sum() / max((y_train_all == 1).sum(), 1)], device=device
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        trainable_params = [p for p in peft_model.parameters() if p.requires_grad] + list(head.parameters())
        optimizer = torch.optim.Adam(trainable_params, lr=FT_LR)
        print(f"Training: {FT_EPOCHS} epochs, micro_batch={MICRO_BATCH}, "
              f"grad_accum={GRAD_ACCUM} (effective batch={MICRO_BATCH * GRAD_ACCUM}), "
              f"pos_weight={pos_weight.item():.2f}")
        print("NOTE: this is much slower per-step than the cached-embedding "
              "training elsewhere in this pipeline -- every step is a live "
              "forward+backward pass through the model, not a cached lookup.")

        n = len(train_df)
        start = time.time()
        for epoch in range(FT_EPOCHS):
            peft_model.train()
            head.train()
            perm = train_df.sample(frac=1, random_state=epoch).reset_index(drop=True)
            epoch_loss = 0.0
            optimizer.zero_grad()
            for step_i, i in enumerate(range(0, n, MICRO_BATCH)):
                batch = perm.iloc[i:i + MICRO_BATCH]
                h_seqs = batch["human_seq"].tolist()
                v_seqs = batch["pathogen_seq"].tolist()
                labels = torch.from_numpy(batch["label"].to_numpy(dtype=np.float32)).to(device)

                h_pooled, v_pooled = forward_pass(peft_model, tokenizer, h_seqs, v_seqs, device, FT_MAX_LENGTH)
                combined = torch.cat([h_pooled, v_pooled], dim=-1)
                logits = head(combined)
                loss = criterion(logits, labels) / GRAD_ACCUM
                loss.backward()
                epoch_loss += loss.item() * GRAD_ACCUM * len(batch)

                if (step_i + 1) % GRAD_ACCUM == 0:
                    optimizer.step()
                    optimizer.zero_grad()

                if step_i % 20 == 0:
                    elapsed = time.time() - start
                    print(f"  epoch {epoch + 1}, step {step_i}/{n // MICRO_BATCH}, "
                          f"elapsed {elapsed:.0f}s")

            optimizer.step()
            optimizer.zero_grad()
            elapsed = time.time() - start
            print(f"epoch {epoch + 1}/{FT_EPOCHS}: loss={epoch_loss / n:.4f} "
                  f"(elapsed {elapsed:.0f}s)")

        torch.save({"peft_model": peft_model.state_dict(), "head": head.state_dict()}, OUT_CHECKPOINT)
        print(f"Saved checkpoint to {OUT_CHECKPOINT}")

    print("Evaluating...")
    probs, y_test = evaluate(peft_model, head, tokenizer, test_df, device, FT_MAX_LENGTH, MICRO_BATCH)
    preds = (probs > 0.5).astype(int)

    auroc = roc_auc_score(y_test, probs)
    aupr = average_precision_score(y_test, probs)
    mcc = matthews_corrcoef(y_test, preds)

    report = {
        "architecture": "lora_finetune",
        "n_train": len(train_df),
        "n_test": len(test_df),
        "note": "SUBSAMPLED train/test for a time-boxed experiment -- not "
                "directly comparable sample size to the full MLP/cross-attention "
                "benchmarks, though metrics themselves are computed the same way",
        "test_positive_rate": float(y_test.mean()),
        "auroc": float(auroc),
        "aupr": float(aupr),
        "mcc": float(mcc),
        "lora_r": LORA_R,
        "trainable_param_fraction": n_trainable / n_total,
    }
    with open(OUT_REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nLoRA fine-tuning results (subsampled test set, n={len(test_df)}):")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  AUPR:  {aupr:.4f}  (random baseline = {y_test.mean():.4f})")
    print(f"  MCC:   {mcc:.4f}")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
