"""
scripts/time_pipeline_e2e.py  (REWRITTEN)

Instruments a full end-to-end run -- pathogen sequence in, scored/annotated
report out -- against DARPA's stated timing requirement: "complete core
predictions within 15 minutes and full characterization reports within
one hour on standard computing hardware" (topic DPA26BZ03-DV014).

WHY THIS IS A REWRITE, NOT THE ORIGINAL SCRIPT: the first version of this
script (written before the model correction documented elsewhere in this
project) timed the WRONG, superseded architecture -- it loaded
checkpoints/interaction_head_full.pt (a simple pooled-embedding MLP)
against human_pooled_full.h5. That is not the model this project actually
validated as best (MIL max-pool over chunk embeddings + GO features,
AUROC 0.7266). Running the old script would have produced a technically-
valid timing number for a system that isn't the one in the proposal --
the same category of problem as citing the wrong AUROC. This version times
the ACTUAL best-validated pipeline, reusing the exact loaders, model class,
and scoring logic from generate_predictions_mil_go.py rather than
reimplementing them a third time (importing directly from that file, so a
future fix there is automatically reflected here too).

STRUCTURAL CHANGE, not just a checkpoint swap: in the corrected model, GO
features are concatenated onto the human embeddings BEFORE scoring -- GO is
a MODEL INPUT now, not just a reported annotation. That means the GO
lookup now belongs inside the 15-minute CORE PREDICTION budget (stage 2),
not only the 1-hour FULL REPORT budget where the original script placed it
(as a separate post-hoc annotation stage). This script reflects that.

ALSO NEW vs. the original: pathway enrichment and mechanistic hypothesis
generation didn't exist yet when the first version of this script was
written. Both are real, now-built pipeline stages that a genuine "full
characterization report" would include, so they're timed here too --
making this a more complete full-report measurement than the original,
not just a corrected one. Both stages reuse the already-tested functions
from pathway_enrichment.py and mechanistic_hypothesis_elm.py directly.

DESIGN: uses the SARS-CoV-2 zero-shot set (data/curated/sars_cov2_zero_shot.tsv)
as the pathogen input, the established zero-shot precedent in this project.

HONESTY-CRITICAL DESIGN DECISION: the production chunk-extraction script
(extract_chunk_embeddings.py) has a real optimization where SHORT proteins
(~85% of them) skip fresh ESM-2 computation entirely and just copy an
already-cached pooled embedding. That optimization is valid in production
because those proteins were already seen before. It is NOT valid here: a
genuinely novel pathogen has no pre-existing cache to reuse, for short or
long proteins alike. So stage 1 below deliberately does NOT take that
shortcut -- every pathogen protein gets a full fresh ESM-2 forward pass
(chunked at 512 residues, capped at max_chunks=8), regardless of length.
This makes the measured stage 1 time somewhat SLOWER than production would
be on a previously-unseen-but-short protein reappearing later, which is
the conservative (honest, not inflated) choice for a novel-pathogen timing
claim.

HONEST LIMITATION (carried over from the original script, still true):
pathway enrichment and mechanistic hypothesis generation both depend on
UniProt/ELM database lookups for the HUMAN side and gene-symbol mapping --
these work correctly here because the human proteome side is a stable,
pre-annotated reference set, not because the pipeline has solved from-
sequence functional annotation for unannotated pathogen proteins. That
capability gap (stated in the original script) still applies to any
GO/localization features specifically claimed for the pathogen side.

Stages timed:
  1. Pathogen chunk-embedding extraction (FORCED fresh, 650M ESM-2, no
     cache reuse of any kind -- see design note above)
  2. Interaction scoring: MIL max-pool + GO features (best-validated
     model). Human embeddings AND human GO features are reused from
     cache (correct: one-time precompute, not part of the novel-pathogen
     critical path). GO lookup is now inside this stage since it's a
     model input.
     -> CORE PREDICTION = stage 1 + 2, target 15 minutes
  3. Pathway enrichment (GSEApy) on the top-N shortlist per pathogen protein
  4. Mechanistic hypothesis generation (ELM/gget) on the same shortlist
  5. Report assembly (trivial)
     -> FULL REPORT = stage 1+2+3+4+5, target 1 hour

USAGE:
  python scripts/time_pipeline_e2e.py

  Run in a Colab session with the GPU free of other jobs (LoRA training,
  etc.) -- GPU contention would inflate these numbers and defeat the
  purpose of an honest measurement.
"""

import json
import math
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_predictions_mil_go import (
    MILMaxPoolInteractionModel,
    load_chunk_embeddings,
    load_go_features,
    augment_tensor,
    zero_pad_to_match,
    score_pathogen_against_pool,
)
import pathway_enrichment as pe
import mechanistic_hypothesis_elm as mhe

ZERO_SHOT_TSV = sys.argv[1] if len(sys.argv) > 1 else "data/curated/sars_cov2_zero_shot.tsv"
HUMAN_CHUNKS_H5 = sys.argv[2] if len(sys.argv) > 2 else "embeddings/human_chunks_full.h5"
HUMAN_GO_TSV = sys.argv[3] if len(sys.argv) > 3 else "results/annotation/human_go_features.tsv"
CHECKPOINT = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/mil_maxpool_net_none_loc_False_go_True_seed_42.pt"
OUT_REPORT = sys.argv[5] if len(sys.argv) > 5 else "results/reports/timing_report.json"
ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"   # must match config/full.yaml -- this is the 650M production model
ESM2_MAX_LENGTH = 512                          # must match config/full.yaml's esm2_max_length
MAX_CHUNKS = 8                                 # must match config/full.yaml's max_chunks
MLP_HIDDEN = 128
TOP_N_FOR_SHORTLIST = 50                       # matches generate_predictions_mil_go.py's default
PROB_THRESHOLD = 0.7                           # matches the threshold used in the real pathway/mechanism runs

os.makedirs(os.path.dirname(OUT_REPORT) or ".", exist_ok=True)

CORE_PREDICTION_TARGET_SEC = 15 * 60   # 15 minutes
FULL_REPORT_TARGET_SEC = 60 * 60        # 1 hour


def mean_pool_excluding_special_tokens(hidden_states, attention_mask):
    """Standard masked mean-pool: average per-residue hidden states,
    excluding padding (and, since ESM-2's attention_mask already excludes
    CLS/EOS by convention in this project's existing extraction pipeline,
    special tokens too). Matches the pooling convention already used in
    extract_embeddings.py."""
    mask = attention_mask.unsqueeze(-1).float()
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def extract_fresh_chunk_embedding(seq, tokenizer, model, device, max_length=ESM2_MAX_LENGTH, max_chunks=MAX_CHUNKS):
    """
    Forces a full fresh ESM-2 forward pass for every chunk of this
    sequence -- deliberately does NOT take the production shortcut of
    reusing a cached pooled embedding for short sequences (see module
    docstring's honesty-critical design decision). Returns (n_chunks, dim)
    array, chunked at max_length residues, capped at max_chunks.
    """
    n_true_chunks = math.ceil(len(seq) / max_length)
    n_chunks = min(n_true_chunks, max_chunks)
    chunk_embeddings = []
    with torch.no_grad():
        for i in range(n_chunks):
            sub_seq = seq[i * max_length:(i + 1) * max_length]
            inputs = tokenizer([sub_seq], return_tensors="pt", truncation=True, max_length=max_length + 2)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            pooled = mean_pool_excluding_special_tokens(outputs.last_hidden_state, inputs["attention_mask"])
            chunk_embeddings.append(pooled.cpu().numpy()[0])
    return np.stack(chunk_embeddings)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type != "cuda":
        print("WARNING: running on CPU. This will NOT represent 'standard computing "
              "hardware' GPU timing expected by the topic -- results from a CPU run "
              "should not be reported as the timing benchmark.")

    timings = {}
    wall_clock_start = time.time()

    # ================================================================
    # STAGE 1: Fresh pathogen chunk-embedding extraction
    # ================================================================
    zs_df = pd.read_csv(ZERO_SHOT_TSV, sep="\t")
    pathogen_col = "pathogen_acc" if "pathogen_acc" in zs_df.columns else "pathogen_uniprot"
    seq_col = "pathogen_seq" if "pathogen_seq" in zs_df.columns else "pathogen_sequence"
    pathogen_seqs = dict(zip(zs_df[pathogen_col], zs_df[seq_col]))
    pathogen_seqs = {k: v for k, v in pathogen_seqs.items() if isinstance(v, str) and v}
    print(f"\n[Stage 1] Extracting FRESH chunk embeddings for {len(pathogen_seqs)} "
          f"pathogen proteins using {ESM2_MODEL} (no cache reuse, incl. short proteins)...")
    stage1_start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(ESM2_MODEL)
    esm_model = AutoModel.from_pretrained(ESM2_MODEL).to(device).eval()

    pathogen_accs = list(pathogen_seqs.keys())
    per_protein_chunks = {}
    for acc in pathogen_accs:
        per_protein_chunks[acc] = extract_fresh_chunk_embedding(pathogen_seqs[acc], tokenizer, esm_model, device)

    embed_dim = next(iter(per_protein_chunks.values())).shape[-1]
    viral_tensor = np.zeros((len(pathogen_accs), MAX_CHUNKS, embed_dim), dtype=np.float32)
    viral_mask = np.zeros((len(pathogen_accs), MAX_CHUNKS), dtype=bool)
    for i, acc in enumerate(pathogen_accs):
        arr = per_protein_chunks[acc]
        viral_tensor[i, :arr.shape[0]] = arr
        viral_mask[i, :arr.shape[0]] = True
    viral_idx = {acc: i for i, acc in enumerate(pathogen_accs)}

    del esm_model  # free GPU memory before loading the interaction model
    torch.cuda.empty_cache() if device.type == "cuda" else None

    stage1_elapsed = time.time() - stage1_start
    timings["stage1_pathogen_chunk_embedding_extraction_sec"] = stage1_elapsed
    print(f"  Stage 1 complete: {stage1_elapsed:.1f}s ({stage1_elapsed/len(pathogen_accs):.2f}s/protein)")

    # ================================================================
    # STAGE 2: Interaction scoring -- MIL max-pool + GO features.
    # Human chunk embeddings AND human GO features are REUSED from cache
    # (correct: one-time precompute, not part of the novel-pathogen
    # critical path). GO lookup is inside this stage because GO is now a
    # MODEL INPUT, not just a reported annotation -- see module docstring.
    # ================================================================
    print(f"\n[Stage 2] Scoring against cached human proteome + GO features "
          f"(best-validated model, checkpoint={CHECKPOINT})...")
    stage2_start = time.time()

    human_idx, human_tensor, human_mask = load_chunk_embeddings(HUMAN_CHUNKS_H5, MAX_CHUNKS)
    human_accs = list(human_idx.keys())
    print(f"  loaded {len(human_accs):,} cached human chunk embeddings")

    go_lookup, go_dim = load_go_features(HUMAN_GO_TSV)
    human_tensor_aug = augment_tensor(human_tensor, human_mask, human_accs, go_lookup, go_dim)
    human_tensor_aug, viral_tensor_aug = zero_pad_to_match(human_tensor_aug, viral_tensor)
    final_dim = human_tensor_aug.shape[-1]
    print(f"  final per-chunk feature dim: {final_dim} (should be 1287)")

    model = MILMaxPoolInteractionModel(final_dim, MLP_HIDDEN).to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()

    all_predictions = []
    for acc in pathogen_accs:
        v_row = viral_idx[acc]
        probs = score_pathogen_against_pool(
            model, viral_tensor_aug[v_row], viral_mask[v_row], human_tensor_aug, human_mask, device
        )
        ranked = pd.DataFrame({"human_uniprot": human_accs, "probability": probs})
        ranked = ranked.sort_values("probability", ascending=False).reset_index(drop=True)
        ranked.insert(0, "pathogen_uniprot", acc)
        all_predictions.append(ranked.head(TOP_N_FOR_SHORTLIST))

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    n_pairs = len(pathogen_accs) * len(human_accs)

    stage2_elapsed = time.time() - stage2_start
    timings["stage2_interaction_scoring_sec"] = stage2_elapsed
    timings["n_pairs_scored"] = n_pairs
    print(f"  Stage 2 complete: {stage2_elapsed:.1f}s ({n_pairs:,} candidate pairs scored)")

    core_prediction_elapsed = stage1_elapsed + stage2_elapsed
    timings["CORE_PREDICTION_total_sec"] = core_prediction_elapsed
    print(f"\n  >>> CORE PREDICTION (stages 1+2): {core_prediction_elapsed:.1f}s "
          f"= {core_prediction_elapsed/60:.2f} min "
          f"(target: {CORE_PREDICTION_TARGET_SEC/60:.0f} min) -- "
          f"{'PASS' if core_prediction_elapsed <= CORE_PREDICTION_TARGET_SEC else 'FAIL'}")

    # ================================================================
    # STAGE 3: Pathway enrichment on the shortlisted predictions.
    # Reuses pathway_enrichment.py's actual tested functions directly.
    # ================================================================
    print(f"\n[Stage 3] Pathway enrichment (probability >= {PROB_THRESHOLD})...")
    stage3_start = time.time()

    shortlist = predictions_df[predictions_df["probability"] >= PROB_THRESHOLD]
    background = pe.build_universe_from_curated_tables()
    bg_map = pe.get_background_symbols(background)
    n_enriched = 0
    for acc, group in shortlist.groupby("pathogen_uniprot"):
        result = pe.run_enrichment(group["human_uniprot"].tolist(), background,
                                    f"results/reports/_timing_tmp_{acc}", bg_map=bg_map)
        if result is not None and len(result) > 0:
            n_enriched += 1

    stage3_elapsed = time.time() - stage3_start
    timings["stage3_pathway_enrichment_sec"] = stage3_elapsed
    print(f"  Stage 3 complete: {stage3_elapsed:.1f}s ({n_enriched} pathogen proteins with significant terms)")

    # ================================================================
    # STAGE 4: Mechanistic hypothesis generation on the same shortlist.
    # Reuses mechanistic_hypothesis_elm.py's actual tested functions.
    # ================================================================
    print(f"\n[Stage 4] Mechanistic hypothesis generation ({len(shortlist)} shortlisted pairs)...")
    stage4_start = time.time()

    mhe.ensure_elm_database_ready()
    n_mechanism = 0
    for _, row in shortlist.iterrows():
        res = mhe.run_elm_check(row["pathogen_uniprot"], row["human_uniprot"])
        if res["status"] == "mechanism_hypothesis_found":
            n_mechanism += 1

    stage4_elapsed = time.time() - stage4_start
    timings["stage4_mechanistic_hypothesis_sec"] = stage4_elapsed
    print(f"  Stage 4 complete: {stage4_elapsed:.1f}s ({n_mechanism}/{len(shortlist)} pairs got a named mechanism)")

    # ================================================================
    # STAGE 5: Report assembly (trivial)
    # ================================================================
    stage5_start = time.time()
    _ = predictions_df.to_dict(orient="records")  # simulate assembling the final report object
    stage5_elapsed = time.time() - stage5_start
    timings["stage5_report_assembly_sec"] = stage5_elapsed

    full_report_elapsed = core_prediction_elapsed + stage3_elapsed + stage4_elapsed + stage5_elapsed
    timings["FULL_REPORT_total_sec"] = full_report_elapsed
    print(f"\n  >>> FULL REPORT (stages 1+2+3+4+5): {full_report_elapsed:.1f}s "
          f"= {full_report_elapsed/60:.2f} min "
          f"(target: {FULL_REPORT_TARGET_SEC/60:.0f} min / {FULL_REPORT_TARGET_SEC/3600:.1f} hr) -- "
          f"{'PASS' if full_report_elapsed <= FULL_REPORT_TARGET_SEC else 'FAIL'}")

    wall_clock_total = time.time() - wall_clock_start
    timings["wall_clock_total_sec"] = wall_clock_total
    timings["device"] = str(device)
    timings["n_pathogen_proteins"] = len(pathogen_accs)
    timings["n_human_proteins_scored"] = len(human_accs)
    timings["esm2_model"] = ESM2_MODEL
    timings["checkpoint"] = CHECKPOINT
    timings["core_prediction_target_sec"] = CORE_PREDICTION_TARGET_SEC
    timings["core_prediction_pass"] = core_prediction_elapsed <= CORE_PREDICTION_TARGET_SEC
    timings["full_report_target_sec"] = FULL_REPORT_TARGET_SEC
    timings["full_report_pass"] = full_report_elapsed <= FULL_REPORT_TARGET_SEC
    timings["design_note"] = (
        "Stage 1 forces fresh embedding extraction for ALL pathogen proteins, "
        "including short ones that production would normally serve from cache -- "
        "a genuinely novel pathogen has no such cache, so this is the honest "
        "(not inflated) choice. GO lookup is inside stage 2 because GO is a "
        "model input for the corrected best-validated architecture, not just a "
        "reported annotation."
    )

    with open(OUT_REPORT, "w") as f:
        json.dump(timings, f, indent=2)
    print(f"\nWrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
