"""
scripts/extract_embeddings.py

Extracts mean-pooled ESM-2 embeddings for every unique human and pathogen
protein appearing across the train/test/zero-shot files, caching results
in two consolidated HDF5 files (one per accession per dataset, not one
file per protein on disk -- see storage design discussion).

Resume-safe: on rerun, skips any accession already present in the output
file, so an interrupted Colab session just picks up where it left off.

Model size is config-driven (esm2_model), so the same script runs the
35M debug variant on Colab CPU and the 650M full variant on Lambda GPU
without any code changes.

FIXED (previously a known limitation): sequences longer than
esm2_max_length are no longer truncated -- they're split into
non-overlapping chunks, each embedded separately, then combined via a
length-weighted mean (see embed_long_sequence). This was added after
discovering ~180 pathogen proteins over 1024 residues in the curated
dataset (large DNA/RNA virus proteins, polyproteins like SARS-CoV-2's
ORF1ab, etc.) -- truncating them was silently discarding most of their
sequence, and inconsistent application of an earlier one-off fix (only
applied to SARS-CoV-2's polyprotein) measurably hurt zero-shot AUROC by
creating a train/eval representation mismatch. This chunking approach is
applied uniformly to every long sequence in every split, closing that
inconsistency off entirely rather than special-casing individual proteins.
"""

import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

try:
    TRAIN = snakemake.input.train
    TEST = snakemake.input.test
    ZERO_SHOT = snakemake.input.zero_shot
    OUT_HUMAN = snakemake.output.human
    OUT_VIRAL = snakemake.output.viral
    MODEL_NAME = snakemake.config.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    MAX_LENGTH = snakemake.config.get("esm2_max_length", 512)
    BATCH_SIZE = snakemake.config.get("embed_batch_size", 8)
    USE_FP16 = snakemake.config.get("use_fp16", False)
except NameError:
    import yaml
    TRAIN, TEST, ZERO_SHOT = sys.argv[1:4]
    OUT_HUMAN = "embeddings/human_pooled.h5"
    OUT_VIRAL = "embeddings/viral_pooled.h5"

    # Standalone mode: config path is selectable via PPI_CONFIG env var,
    # defaulting to config/debug.yaml. This is the fix for a real bug:
    # hardcoding this path meant there was no way to point standalone runs
    # at config/full.yaml without silently still reading debug settings --
    # exactly the mismatch that cost real debugging time previously.
    cfg_path = os.environ.get("PPI_CONFIG", "config/debug.yaml")
    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    MODEL_NAME = _cfg.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    MAX_LENGTH = _cfg.get("esm2_max_length", 512)
    BATCH_SIZE = _cfg.get("embed_batch_size", 32)
    USE_FP16 = _cfg.get("use_fp16", False)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"model={MODEL_NAME}, max_length={MAX_LENGTH}, batch={BATCH_SIZE}, "
          f"fp16={USE_FP16}")

os.makedirs(os.path.dirname(OUT_HUMAN) or ".", exist_ok=True)


def collect_sequences(files, acc_col, seq_col):
    seqs = {}
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=[acc_col, seq_col])
        for acc, seq in zip(df[acc_col], df[seq_col]):
            if isinstance(seq, str) and seq and acc not in seqs:
                seqs[acc] = seq
    return seqs


def get_existing_keys(h5_path):
    if not os.path.exists(h5_path):
        return set()
    with h5py.File(h5_path, "r") as f:
        return set(f.keys())


def mean_pool(last_hidden_state, input_ids, attention_mask, tokenizer):
    special_ids = {tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}
    mask = attention_mask.clone().float()
    for sid in special_ids:
        if sid is not None:
            mask = mask * (input_ids != sid).float()
    summed = (last_hidden_state * mask.unsqueeze(-1)).sum(dim=1)
    counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return summed / counts


def run_model(model, inputs, device, use_fp16):
    with torch.no_grad():
        if use_fp16 and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(**inputs)
        else:
            outputs = model(**inputs)
    return outputs


def embed_single(seq, model, tokenizer, device, max_length, use_fp16=False):
    inputs = tokenizer([seq], return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = run_model(model, inputs, device, use_fp16)
    pooled = mean_pool(outputs.last_hidden_state.float(), inputs["input_ids"],
                        inputs["attention_mask"], tokenizer)
    return pooled.cpu().numpy()[0]


def embed_long_sequence(seq, model, tokenizer, device, max_length, use_fp16=False):
    """For sequences exceeding max_length: split into non-overlapping
    chunks, embed each separately, return the length-weighted mean.
    Replaces truncation (which silently discards everything past
    max_length) with a representation reflecting the whole sequence.
    Applied uniformly to ANY long sequence -- no per-protein curation
    lookup required, unlike the earlier UniProt-chain-based approach,
    which only works for the handful of proteins with curated cleavage
    annotations and doesn't scale to the ~180 long proteins found here."""
    chunks = [seq[i:i + max_length] for i in range(0, len(seq), max_length)]
    chunk_embs = [embed_single(c, model, tokenizer, device, max_length, use_fp16) for c in chunks]
    weights = np.array([len(c) for c in chunks], dtype=np.float32)
    weights = weights / weights.sum()
    return (np.stack(chunk_embs) * weights[:, None]).sum(axis=0)


def embed_and_cache(seqs_dict, out_path, model, tokenizer, device, label):
    existing = get_existing_keys(out_path)
    todo = {k: v for k, v in seqs_dict.items() if k not in existing}
    print(f"[{label}] {len(seqs_dict):,} total, {len(existing):,} already "
          f"cached, {len(todo):,} to embed")
    if not todo:
        return

    short_items = [(a, s) for a, s in todo.items() if len(s) <= MAX_LENGTH]
    long_items = [(a, s) for a, s in todo.items() if len(s) > MAX_LENGTH]
    if long_items:
        print(f"[{label}]   {len(long_items)} sequences exceed max_length "
              f"({MAX_LENGTH}) -- chunking + aggregating instead of truncating")

    mode = "a" if os.path.exists(out_path) else "w"
    start = time.time()
    with h5py.File(out_path, mode) as f:
        for i in range(0, len(short_items), BATCH_SIZE):
            batch = short_items[i:i + BATCH_SIZE]
            accs = [a for a, _ in batch]
            seqs = [s for _, s in batch]

            inputs = tokenizer(seqs, return_tensors="pt", padding=True,
                                truncation=True, max_length=MAX_LENGTH)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = run_model(model, inputs, device, USE_FP16)

            pooled = mean_pool(outputs.last_hidden_state.float(), inputs["input_ids"],
                                inputs["attention_mask"], tokenizer)
            pooled = pooled.cpu().numpy()

            for acc, vec in zip(accs, pooled):
                if acc not in f:
                    f.create_dataset(acc, data=vec)

            done = min(i + BATCH_SIZE, len(short_items))
            if (i // BATCH_SIZE) % 20 == 0 or done == len(short_items):
                elapsed = time.time() - start
                rate = done / elapsed if elapsed > 0 else 0
                print(f"[{label}]   short: {done:,}/{len(short_items):,} "
                      f"in {elapsed:.0f}s ({rate:.1f}/s)")

        for i, (acc, seq) in enumerate(long_items):
            vec = embed_long_sequence(seq, model, tokenizer, device, MAX_LENGTH, USE_FP16)
            if acc not in f:
                f.create_dataset(acc, data=vec)
            if i % 20 == 0 or i == len(long_items) - 1:
                print(f"[{label}]   long: {i + 1}/{len(long_items)} chunked-embedded")

    print(f"[{label}] done: {len(todo):,} new embeddings written to {out_path}")


def main():
    print(f"Loading model {MODEL_NAME} (max_length={MAX_LENGTH}, batch_size={BATCH_SIZE})")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    files = [TRAIN, TEST, ZERO_SHOT]
    human_seqs = collect_sequences(files, "human_acc", "human_seq")
    viral_seqs = collect_sequences(files, "pathogen_acc", "pathogen_seq")
    print(f"Collected {len(human_seqs):,} unique human proteins, "
          f"{len(viral_seqs):,} unique pathogen proteins across all splits")

    embed_and_cache(human_seqs, OUT_HUMAN, model, tokenizer, device, "human")
    embed_and_cache(viral_seqs, OUT_VIRAL, model, tokenizer, device, "viral")


if __name__ == "__main__":
    main()
