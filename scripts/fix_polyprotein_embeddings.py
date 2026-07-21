"""
scripts/fix_polyprotein_embeddings.py

Targeted fix for P0DTD1 (SARS-CoV-2 ORF1ab, 7,096 residues) and any other
accession too long to survive esm2_max_length truncation intact. P0DTD1
alone accounts for 134 of the 271 Gordon et al. 2020 zero-shot ground
truth interactions -- truncating it to 512 residues represents only nsp1
and part of nsp2, silently discarding nsp3 through nsp16, including the
RdRp (nsp12) and helicase (nsp13) that much of Gordon et al.'s screen
actually targeted.

SCOPE LIMITATION, stated plainly: this fixes the EMBEDDING (so the whole
polyprotein's sequence content is reflected, not just its N-terminal
slice), NOT the interaction ATTRIBUTION. IntAct's curated records tag
these interactions against the parent polyprotein accession, not the
specific nsp Gordon et al. actually cloned as bait -- we don't have that
per-interaction mapping. What this DOES do is make sure the model sees
signal from the whole protein rather than being blind to 93% of it.

Method: fetch UniProt's "Chain" feature annotations (documented mature-
protein cleavage boundaries), embed each chain segment separately (some
large chains, e.g. nsp3 at ~1945 aa, may still be partially truncated at
CHUNK_MAX_LENGTH -- this is a real, smaller residual limitation, not a
complete fix), then replace the single truncated embedding with the
length-weighted mean of the chain embeddings.

TARGET_ACCESSIONS is a list on purpose -- other viruses (e.g. Hepatitis C
virus) also use a polyprotein strategy. This run only fixes the one
confirmed, high-impact case; extending the list is a documented follow-up
once other long accessions are identified in future pathogen coverage.
"""

import os
import sys

import h5py
import numpy as np
import requests
import torch
from transformers import AutoModel, AutoTokenizer

try:
    VIRAL_H5 = snakemake.input[0]
    MODEL_NAME = snakemake.config.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    CHUNK_MAX_LENGTH = snakemake.config.get("polyprotein_chunk_max_length", 1024)
    TARGET_ACCESSIONS = snakemake.config.get("long_polyprotein_accessions", ["P0DTD1"])
except NameError:
    import yaml
    VIRAL_H5 = sys.argv[1] if len(sys.argv) > 1 else "embeddings/viral_pooled.h5"
    _cfg = {}
    if os.path.exists("config/debug.yaml"):
        with open("config/debug.yaml") as f:
            _cfg = yaml.safe_load(f) or {}
    MODEL_NAME = _cfg.get("esm2_model", "facebook/esm2_t12_35M_UR50D")
    CHUNK_MAX_LENGTH = _cfg.get("polyprotein_chunk_max_length", 1024)
    TARGET_ACCESSIONS = _cfg.get("long_polyprotein_accessions", ["P0DTD1"])
    print(f"Standalone mode: model={MODEL_NAME}, "
          f"chunk_max_length={CHUNK_MAX_LENGTH}, targets={TARGET_ACCESSIONS}")


def fetch_uniprot_entry(accession):
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return resp.json()


def extract_chains(entry):
    """Returns [(name, start, end)] 1-indexed inclusive, for Chain features."""
    chains = []
    for feat in entry.get("features", []):
        if feat.get("type") == "Chain":
            loc = feat["location"]
            start = loc["start"]["value"]
            end = loc["end"]["value"]
            desc = feat.get("description", "unnamed chain")
            chains.append((desc, start, end))
    return chains


def mean_pool(last_hidden_state, input_ids, attention_mask, tokenizer):
    special_ids = {tokenizer.cls_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}
    mask = attention_mask.clone().float()
    for sid in special_ids:
        if sid is not None:
            mask = mask * (input_ids != sid).float()
    summed = (last_hidden_state * mask.unsqueeze(-1)).sum(dim=1)
    counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
    return summed / counts


def embed_sequence(seq, model, tokenizer, device, max_length):
    inputs = tokenizer([seq], return_tensors="pt", truncation=True, max_length=max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    pooled = mean_pool(outputs.last_hidden_state, inputs["input_ids"],
                        inputs["attention_mask"], tokenizer)
    return pooled.cpu().numpy()[0]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    for accession in TARGET_ACCESSIONS:
        print(f"\nFixing {accession}...")
        entry = fetch_uniprot_entry(accession)
        full_seq = entry["sequence"]["value"]
        print(f"  full length: {len(full_seq)} residues")

        chains = extract_chains(entry)
        chains_before = len(chains)
        chains = [(name, start, end) for name, start, end in chains
                  if not (start == 1 and end == len(full_seq))]
        n_filtered = chains_before - len(chains)
        print(f"  {chains_before} chain annotations found, {n_filtered} excluded "
              f"as whole-sequence entries (not cleavage products), "
              f"{len(chains)} real segments remain")
        if not chains:
            print(f"  WARNING: no chain features found for {accession} -- "
                  f"skipping, leaving its existing (truncated) embedding in place")
            continue

        chain_embeddings, chain_lengths = [], []
        for name, start, end in chains:
            seg_seq = full_seq[start - 1:end]  # UniProt positions: 1-indexed inclusive
            if not seg_seq:
                continue
            emb = embed_sequence(seg_seq, model, tokenizer, device, CHUNK_MAX_LENGTH)
            chain_embeddings.append(emb)
            chain_lengths.append(len(seg_seq))
            flag = " (still truncated)" if len(seg_seq) > CHUNK_MAX_LENGTH else ""
            print(f"    {name}: {start}-{end} ({len(seg_seq)} aa){flag}")

        chain_embeddings = np.stack(chain_embeddings)
        weights = np.array(chain_lengths, dtype=np.float32)
        weights = weights / weights.sum()
        aggregate = (chain_embeddings * weights[:, None]).sum(axis=0)

        with h5py.File(VIRAL_H5, "a") as f:
            if accession in f:
                del f[accession]
            f.create_dataset(accession, data=aggregate.astype(np.float32))
        print(f"  wrote length-weighted aggregate embedding for {accession} "
              f"({len(chains)} chains) to {VIRAL_H5}")


if __name__ == "__main__":
    main()
