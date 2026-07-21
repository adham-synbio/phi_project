"""
scripts/extract_chunk_embeddings.py

Produces multi-chunk embeddings (a small matrix per protein, not one
flattened vector) for the cross-attention interaction head. This is what
lets the model attend across different regions of each protein instead
of comparing two pre-squashed single vectors.

EFFICIENCY: a short protein (<= esm2_max_length) already gets embedded in
exactly one forward pass today -- that's already functionally "one
chunk." So short proteins' chunk embeddings are copied directly from the
existing pooled .h5 files, no recomputation. Only long proteins (whose
per-chunk embeddings were previously computed then immediately averaged
away in extract_embeddings.py) need fresh forward passes here, to keep
those per-chunk embeddings *unaggregated* this time.

Each protein's chunk count is capped at max_chunks (config, default 8) to
bound batch memory during training. This means the most extreme
polyproteins (e.g. P0DTD1 at ~14 chunks) are still partially truncated --
a real, smaller residual limitation, not a complete fix -- but coverage
improves substantially over both the original single-pass truncation and
even the length-weighted-mean aggregate used by the MLP head.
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
    SRC_HUMAN_POOLED = snakemake.input.human_pooled
    SRC_VIRAL_POOLED = snakemake.input.viral_pooled
    OUT_HUMAN = snakemake.output.human
    OUT_VIRAL = snakemake.output.viral
    MODEL_NAME = snakemake.config.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    MAX_LENGTH = snakemake.config.get("esm2_max_length", 512)
    MAX_CHUNKS = snakemake.config.get("max_chunks", 8)
    USE_FP16 = snakemake.config.get("use_fp16", False)
except NameError:
    import yaml
    TRAIN, TEST, ZERO_SHOT = sys.argv[1:4]
    SRC_HUMAN_POOLED = sys.argv[4]
    SRC_VIRAL_POOLED = sys.argv[5]
    cfg_path = sys.argv[6] if len(sys.argv) > 6 else "config/debug.yaml"
    OUT_HUMAN = sys.argv[7] if len(sys.argv) > 7 else "embeddings/human_chunks.h5"
    OUT_VIRAL = sys.argv[8] if len(sys.argv) > 8 else "embeddings/viral_chunks.h5"

    _cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            _cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: config path {cfg_path} does not exist -- using hardcoded defaults")
    MODEL_NAME = _cfg.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    MAX_LENGTH = _cfg.get("esm2_max_length", 512)
    MAX_CHUNKS = _cfg.get("max_chunks", 8)
    USE_FP16 = _cfg.get("use_fp16", False)
    print(f"Standalone mode: loaded from {cfg_path} -- "
          f"model={MODEL_NAME}, max_length={MAX_LENGTH}, max_chunks={MAX_CHUNKS}, fp16={USE_FP16}")
    print(f"  human_chunks -> {OUT_HUMAN}")
    print(f"  viral_chunks -> {OUT_VIRAL}")

os.makedirs(os.path.dirname(OUT_HUMAN) or ".", exist_ok=True)


def collect_sequences(files, acc_col, seq_col):
    seqs = {}
    for path in files:
        df = pd.read_csv(path, sep="\t", usecols=[acc_col, seq_col])
        for acc, seq in zip(df[acc_col], df[seq_col]):
            if isinstance(seq, str) and seq and acc not in seqs:
                seqs[acc] = seq
    return seqs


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


def embed_single(seq, model, tokenizer, device, max_length, use_fp16):
    inputs = tokenizer([seq], return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    outputs = run_model(model, inputs, device, use_fp16)
    pooled = mean_pool(outputs.last_hidden_state.float(), inputs["input_ids"],
                        inputs["attention_mask"], tokenizer)
    return pooled.cpu().numpy()[0]


def get_existing_keys(h5_path, expected_model):
    if not os.path.exists(h5_path):
        return set()
    with h5py.File(h5_path, "r") as f:
        stored_model = f.attrs.get("model_name", None)
        stored_max_chunks = f.attrs.get("max_chunks", None)
        if stored_model is not None and stored_model != expected_model:
            raise RuntimeError(
                f"{h5_path} was built with model '{stored_model}', but the "
                f"current config specifies '{expected_model}'. Refusing to "
                f"silently reuse a mismatched cache -- delete/rename this "
                f"file, or point to a different output path, then rerun."
            )
        if stored_max_chunks is not None and stored_max_chunks != MAX_CHUNKS:
            raise RuntimeError(
                f"{h5_path} was built with max_chunks={stored_max_chunks}, but "
                f"current config specifies max_chunks={MAX_CHUNKS}. Delete/"
                f"rename this file, or point to a different output path, then rerun."
            )
        return set(f.keys())


def process(seqs_dict, src_pooled_path, out_path, model, tokenizer, device, label):
    # Verify the source pooled file actually matches the configured model --
    # otherwise short proteins get silently copied from the wrong-dimension
    # source while long proteins get freshly computed at the right dimension,
    # producing a corrupted, mixed-dimension file that wouldn't error until
    # much later in a confusing way.
    with h5py.File(src_pooled_path, "r") as f_src:
        src_model = f_src.attrs.get("model_name", None)
        if src_model is not None and src_model != MODEL_NAME:
            raise RuntimeError(
                f"{src_pooled_path} was built with model '{src_model}', but "
                f"the current config specifies '{MODEL_NAME}'. Refusing to "
                f"use it as the source for short-protein chunk copies -- "
                f"pass the correct pooled embeddings file for this model."
            )
        elif src_model is None:
            print(f"[{label}]   NOTE: {src_pooled_path} has no stored model "
                  f"provenance -- proceeding without verification, trusting "
                  f"you passed the right file")
        else:
            print(f"[{label}]   verified {src_pooled_path} matches configured model '{MODEL_NAME}'")

    existing = get_existing_keys(out_path, MODEL_NAME)
    todo = {k: v for k, v in seqs_dict.items() if k not in existing}
    print(f"[{label}] {len(seqs_dict):,} total, {len(existing):,} already "
          f"cached, {len(todo):,} to process")
    if not todo:
        return

    short_accs = {a: s for a, s in todo.items() if len(s) <= MAX_LENGTH}
    long_accs = {a: s for a, s in todo.items() if len(s) > MAX_LENGTH}
    print(f"[{label}]   {len(short_accs):,} short (reusing existing pooled "
          f"embeddings as single chunk, no recompute)")
    print(f"[{label}]   {len(long_accs):,} long (fresh per-chunk forward "
          f"passes, cap at {MAX_CHUNKS} chunks)")

    mode = "a" if os.path.exists(out_path) else "w"
    with h5py.File(out_path, mode) as f_out:
        if "model_name" not in f_out.attrs:
            f_out.attrs["model_name"] = MODEL_NAME
            f_out.attrs["max_chunks"] = MAX_CHUNKS

        # short proteins: copy existing pooled vector as a (1, D) "chunk"
        if short_accs:
            with h5py.File(src_pooled_path, "r") as f_src:
                n_missing_src = 0
                for acc in short_accs:
                    if acc not in f_src:
                        n_missing_src += 1
                        continue
                    vec = f_src[acc][:]
                    f_out.create_dataset(acc, data=vec[None, :])  # shape (1, D)
                if n_missing_src:
                    print(f"[{label}]   WARNING: {n_missing_src} short accessions "
                          f"not found in {src_pooled_path} -- skipped")

        # long proteins: real chunking, kept unaggregated this time
        start = time.time()
        for i, (acc, seq) in enumerate(long_accs.items()):
            chunks = [seq[j:j + MAX_LENGTH] for j in range(0, len(seq), MAX_LENGTH)]
            n_total_chunks = len(chunks)
            chunks = chunks[:MAX_CHUNKS]  # cap for batch-memory reasons
            chunk_embs = np.stack([
                embed_single(c, model, tokenizer, device, MAX_LENGTH, USE_FP16)
                for c in chunks
            ])
            f_out.create_dataset(acc, data=chunk_embs)
            if i % 20 == 0 or i == len(long_accs) - 1:
                elapsed = time.time() - start
                cap_note = f" (capped from {n_total_chunks})" if n_total_chunks > MAX_CHUNKS else ""
                print(f"[{label}]   long: {i + 1}/{len(long_accs)} in {elapsed:.0f}s{cap_note}")

    print(f"[{label}] done: {len(todo):,} new chunk-embedding entries written to {out_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    files = [TRAIN, TEST, ZERO_SHOT]
    human_seqs = collect_sequences(files, "human_acc", "human_seq")
    viral_seqs = collect_sequences(files, "pathogen_acc", "pathogen_seq")
    print(f"Collected {len(human_seqs):,} unique human proteins, "
          f"{len(viral_seqs):,} unique pathogen proteins across all splits")

    # Only load the (large) model if there's actually a long sequence needing
    # fresh computation -- otherwise this whole run is just cheap H5 copies.
    any_long = any(len(s) > MAX_LENGTH for s in list(human_seqs.values()) + list(viral_seqs.values()))
    model, tokenizer = None, None
    if any_long:
        print(f"Loading model {MODEL_NAME} for long-sequence chunk embedding...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    else:
        print("No long sequences found needing recomputation -- skipping model load")

    process(human_seqs, SRC_HUMAN_POOLED, OUT_HUMAN, model, tokenizer, device, "human")
    process(viral_seqs, SRC_VIRAL_POOLED, OUT_VIRAL, model, tokenizer, device, "viral")


if __name__ == "__main__":
    main()
