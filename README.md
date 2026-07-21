# Real-Time Pathogen-Host Interactome Prediction

Reference implementation for the Phase I feasibility results reported in the
DARPA DPA26BZ03-DV014 white paper (Topic: Real-Time Pathogen-Host
Interactome Prediction). This repo reproduces the headline benchmark
(AUROC 0.7266, AUPR 0.1970, MCC 0.2046, cluster-disjoint held-out test set)
and the downstream zero-shot validation, functional annotation, and
mechanistic hypothesis results.

## What's the winning model?

A multiple-instance-learning (MIL) max-pool MLP scored over **frozen**
ESM-2 chunk embeddings, with GO category features concatenated on the
human side. Not a fine-tuned language model -- the backbone is frozen,
only the small MLP head (~1.3MB) is trained. This outperformed a
LoRA-fine-tuned alternative (0.7266 vs. 0.6375 AUROC, honestly evaluated
without test-set peeking), so this repo ships only the winning model --
no LoRA checkpoints included.

## Repo structure

```
scripts/
  fetch_virhostnet.py              raw data acquisition (VirHostNet via indra)
  curate_dataset.py                merge/dedupe sources into curated pair list
  cluster_split.py                 sequence-identity-clustered train/test split
  extract_embeddings.py            pooled ESM-2 embeddings
  extract_chunk_embeddings.py      chunk-level ESM-2 embeddings (for MIL)
  build_go_annotation.py           GO category features (used by winning model)
  build_localization_annotation.py subcellular localization features
  build_domain_domain_features.py  Pfam/3did domain-domain compatibility features
  train_mil_maxpool_with_features.py   trains/evaluates the winning model
  zero_shot_eval_mil_go.py         SARS-CoV-2 zero-shot validation
  generate_predictions_mil_go.py   ranked predictions for a given pathogen protein
  pathway_enrichment.py            GO-BP over-representation (GSEApy)
  mechanistic_hypothesis_elm.py    ELM/DMI motif-domain mechanistic hypotheses
  time_pipeline_e2e.py             end-to-end timing harness (15-min/1-hr targets)

config/
  debug.yaml                       small/fast settings for local sanity checks
  full.yaml                        settings used to produce the reported numbers

checkpoints/
  mil_maxpool_net_none_loc_False_go_True_seed_42.pt   the winning checkpoint

data/
  curated/sars_cov2_zero_shot.tsv  small, included directly
  download_data.sh                 fetches the large files below

results/annotation/
  human_go_features.tsv            small, included directly
  human_localization.tsv           small, included directly
```

## Setup

```bash
conda env create -f environment.yml
conda activate ppi_project
```

## Large files (not in git)

Train/test TSVs (314MB / 56MB), the chunk/pooled embedding `.h5` caches,
and the 3did domain-interaction reference file are hosted on Google Drive
rather than committed to git.

```bash
pip install gdown
bash data/download_data.sh
```

## Quick check: verify the reported numbers (no training required)

The included checkpoint is already trained. Pointing the training script
at its existing path causes it to skip training and evaluate only:

```bash
python scripts/train_mil_maxpool_with_features.py \
    data/curated/human_virus_pairs_train.tsv \
    data/curated/human_virus_pairs_test.tsv \
    embeddings/human_chunks_full.h5 \
    embeddings/viral_chunks_full.h5 \
    config/full.yaml \
    --network_mode none --use_go --seed 42 \
    checkpoints/mil_maxpool_net_none_loc_False_go_True_seed_42.pt \
    results/benchmarks/mil_maxpool_report.json
```

Expected output: `AUROC: 0.7266  AUPR: 0.1970  MCC: 0.2046`.

## Full reproduction (retrain from scratch)

Delete or rename the checkpoint above, then rerun the same command --
seed 42 with `config/full.yaml` should reproduce the same result.

## Downstream results

```bash
# SARS-CoV-2 zero-shot validation (Gordon et al. 2020)
python scripts/zero_shot_eval_mil_go.py

# Ranked predictions for a single pathogen protein
python scripts/generate_predictions_mil_go.py \
    --pathogen-acc P0DTC2 --top-n 50 --out-prefix results/predictions/P0DTC2

# Pathway enrichment + mechanistic hypotheses on generated predictions
python scripts/pathway_enrichment.py
python scripts/mechanistic_hypothesis_elm.py

# End-to-end timing harness against the 15-minute/1-hour targets
python scripts/time_pipeline_e2e.py
```

## Known limitations (stated plainly, not glossed over)

- GO/localization/pathway-enrichment annotation depends on existing UniProt
  and pathway-database records; this is not yet a from-sequence predictor
  for pathogens with no prior database entry.
- Domain-domain features require the 3did reference file (included in the
  Drive download); this feature was not part of the winning model's inputs.
