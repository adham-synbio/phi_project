"""
scripts/generate_predictions.py

The missing link between "we have a trained interaction model" and "we can
run pathway enrichment / mechanistic hypothesis generation on its output."
Nothing in the pipeline currently saves a ranked predictions table to disk
-- zero_shot_eval.py scores candidates internally for evaluation metrics,
but never writes the ranked list out. This script does that: given one or
more pathogen protein accessions, score against the full cached human
proteome using the trained InteractionMLP checkpoint, and write both a
full ranked predictions table and a plain foreground list (top-N human
accessions) ready to feed directly into:

    pathway_enrichment.py       --foreground <foreground.txt>
    mechanistic_hypothesis_elm.py --predictions <predictions.tsv>

MODEL ARCHITECTURE: reuses the exact InteractionMLP class from
train_interaction_head.py -- input is the concatenation of [human_embedding,
viral_embedding], NOT the reverse order. Getting this order wrong silently
produces garbage scores without erroring (the checkpoint will load fine
since the shapes match either way), so it's hardcoded to match training
exactly, not left as a guessable default.

USAGE (single pathogen protein):
    python generate_predictions.py \\
        --pathogen-acc P0DTC3 \\
        --top-n 50 \\
        --out-prefix results/predictions/P0DTC3

    Writes:
        results/predictions/P0DTC3_predictions.tsv   (full ranked table, all human candidates)
        results/predictions/P0DTC3_foreground.txt    (top-N human accessions, one per line)

USAGE (batch, e.g. every protein in your SARS-CoV-2 zero-shot set):
    python generate_predictions.py \\
        --pathogen-tsv data/curated/sars_cov2_zero_shot.tsv \\
        --pathogen-col pathogen_acc \\
        --top-n 50 \\
        --out-dir results/predictions

    Writes one _predictions.tsv / _foreground.txt pair per distinct
    pathogen accession, plus a combined results/predictions/all_predictions.tsv
    (top-N per pathogen only, not the full cross product -- keeps the
    combined file a reasonable size) in the exact column format
    (pathogen_uniprot, human_uniprot, probability) that
    mechanistic_hypothesis_elm.py and pathway_enrichment.py's batch mode
    both expect.

DEFAULTS assume the full-scale run's file names
(embeddings/human_pooled_full.h5, checkpoints/interaction_head_full.pt).
Pass --human-h5 / --viral-h5 / --checkpoint explicitly if you're still on
debug-scale artifacts (embeddings/human_pooled.h5, checkpoints/interaction_head.pt).
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

CHUNK = 4096  # candidate-pool batch size per inference call, same as zero_shot_eval.py


class InteractionMLP(nn.Module):
    """Must match train_interaction_head.py's architecture exactly -- do
    not edit independently of that file, or checkpoint loading will either
    fail loudly (shape mismatch) or, worse, succeed silently with garbage
    weights-to-layer mapping if dimensions happen to coincide."""

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # raw logits


def load_embeddings(h5_path):
    with h5py.File(h5_path, "r") as f:
        keys = list(f.keys())
        matrix = np.stack([f[k][:] for k in keys]).astype(np.float32)
    return {k: i for i, k in enumerate(keys)}, matrix


def score_pathogen_against_pool(model, viral_emb, human_matrix, device):
    """Returns a probability array aligned with human_matrix's row order.
    Tiles the single pathogen-protein embedding across the whole human
    candidate pool, same batching pattern as zero_shot_eval.py's
    score_against_pool -- kept identical so throughput/behavior is
    consistent with what's already been validated there."""
    n = human_matrix.shape[0]
    probs = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, CHUNK):
            end = min(start + CHUNK, n)
            v_tile = np.tile(viral_emb, (end - start, 1))
            x = np.concatenate([human_matrix[start:end], v_tile], axis=1)  # [human, viral] -- must match training order
            logits = model(torch.from_numpy(x).to(device)).cpu().numpy()
            probs[start:end] = 1 / (1 + np.exp(-logits))
    return probs


def score_one_pathogen(pathogen_acc, viral_idx, viral_matrix, human_accs, human_matrix, model, device, top_n):
    if pathogen_acc not in viral_idx:
        print(f"  SKIP {pathogen_acc}: not found in viral embedding cache")
        return None
    viral_emb = viral_matrix[viral_idx[pathogen_acc]]
    probs = score_pathogen_against_pool(model, viral_emb, human_matrix, device)

    ranked = pd.DataFrame({"human_uniprot": human_accs, "probability": probs})
    ranked = ranked.sort_values("probability", ascending=False).reset_index(drop=True)
    ranked.insert(0, "pathogen_uniprot", pathogen_acc)
    return ranked.head(top_n) if top_n else ranked


def write_outputs(ranked_df, out_prefix, top_n_for_foreground):
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    pred_path = f"{out_prefix}_predictions.tsv"
    ranked_df.to_csv(pred_path, sep="\t", index=False)

    fg_path = f"{out_prefix}_foreground.txt"
    foreground = ranked_df.head(top_n_for_foreground)["human_uniprot"].tolist()
    Path(fg_path).write_text("\n".join(foreground))

    print(f"  wrote {len(ranked_df)}-row predictions -> {pred_path}")
    print(f"  wrote {len(foreground)}-protein foreground list -> {fg_path}")
    return pred_path, fg_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pathogen-acc", help="single pathogen UniProt accession")
    parser.add_argument("--pathogen-tsv", help="TSV containing multiple pathogen accessions (batch mode)")
    parser.add_argument("--pathogen-col", default="pathogen_acc", help="column name in --pathogen-tsv")
    parser.add_argument("--human-h5", default="embeddings/human_pooled_full.h5")
    parser.add_argument("--viral-h5", default="embeddings/viral_pooled_full.h5")
    parser.add_argument("--checkpoint", default="checkpoints/interaction_head_full.pt")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--top-n", type=int, default=50, help="how many top-scoring human proteins go into the foreground list")
    parser.add_argument("--out-prefix", help="single-pathogen mode output prefix, e.g. results/predictions/P0DTC3")
    parser.add_argument("--out-dir", default="results/predictions", help="batch mode output directory")
    args = parser.parse_args()

    if not args.pathogen_acc and not args.pathogen_tsv:
        parser.error("Provide either --pathogen-acc (single) or --pathogen-tsv (batch)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print(f"Loading cached embeddings: {args.human_h5}, {args.viral_h5}")
    human_idx, human_matrix = load_embeddings(args.human_h5)
    viral_idx, viral_matrix = load_embeddings(args.viral_h5)
    human_accs = list(human_idx.keys())
    input_dim = human_matrix.shape[1] + viral_matrix.shape[1]
    print(f"  {len(human_idx):,} human, {len(viral_idx):,} viral embeddings, input_dim={input_dim}")
    print(f"  candidate pool for scoring: {len(human_accs):,} human proteins "
          f"(the subset with cached embeddings, not the full ~20k reference proteome)")

    model = InteractionMLP(input_dim, args.hidden_dim).to(device)
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: checkpoint not found at {args.checkpoint}. "
              f"Pass --checkpoint explicitly if you're on debug-scale artifacts "
              f"(likely checkpoints/interaction_head.pt).", file=sys.stderr)
        sys.exit(1)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    if args.pathogen_acc:
        out_prefix = args.out_prefix or f"{args.out_dir}/{args.pathogen_acc}"
        print(f"\nScoring {args.pathogen_acc} against {len(human_accs):,} human candidates...")
        ranked = score_one_pathogen(args.pathogen_acc, viral_idx, viral_matrix, human_accs, human_matrix, model, device, top_n=None)
        if ranked is None:
            sys.exit(1)
        write_outputs(ranked, out_prefix, args.top_n)

    else:
        df = pd.read_csv(args.pathogen_tsv, sep="\t")
        if args.pathogen_col not in df.columns:
            print(f"ERROR: column '{args.pathogen_col}' not in {args.pathogen_tsv}. "
                  f"Columns present: {list(df.columns)}", file=sys.stderr)
            sys.exit(1)
        pathogen_accs = sorted(df[args.pathogen_col].dropna().unique())
        print(f"\nBatch mode: {len(pathogen_accs)} distinct pathogen proteins from {args.pathogen_tsv}")

        combined_rows = []
        for i, acc in enumerate(pathogen_accs):
            print(f"\n[{i+1}/{len(pathogen_accs)}] {acc}")
            ranked_full = score_one_pathogen(acc, viral_idx, viral_matrix, human_accs, human_matrix, model, device, top_n=None)
            if ranked_full is None:
                continue
            out_prefix = f"{args.out_dir}/{acc}"
            write_outputs(ranked_full, out_prefix, args.top_n)
            combined_rows.append(ranked_full.head(args.top_n))

        if combined_rows:
            combined = pd.concat(combined_rows, ignore_index=True)
            combined_path = f"{args.out_dir}/all_predictions.tsv"
            combined.to_csv(combined_path, sep="\t", index=False)
            print(f"\nWrote combined top-{args.top_n}-per-pathogen table "
                  f"({len(combined)} rows) -> {combined_path}")
            print("This is the file to pass as --predictions to pathway_enrichment.py "
                  "(batch mode) and mechanistic_hypothesis_elm.py.")


if __name__ == "__main__":
    main()
