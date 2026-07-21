#!/usr/bin/env bash
# Downloads the large files not tracked in git: train/test TSVs, the four
# embedding caches (pooled + chunk-level, human + viral), and the 3did
# domain-domain interaction reference file. Everything needed to reproduce
# the winning MIL+GO checkpoint (AUROC 0.7266) besides what's already in
# this repo.
#
# Usage:
#   pip install gdown
#   bash data/download_data.sh

set -e

DRIVE_FOLDER_ID="1sh4QAl9oOuauoEBZ5H20Dm_yU0mjrtpN"

echo "Downloading large data files from Google Drive (~1.1GB total)..."
gdown --folder "https://drive.google.com/drive/folders/${DRIVE_FOLDER_ID}" -O data/large_files_tmp

echo "Placing files into expected paths..."
mkdir -p data/curated embeddings data/raw

mv data/large_files_tmp/human_virus_pairs_train.tsv data/curated/
mv data/large_files_tmp/human_virus_pairs_test.tsv   data/curated/
mv data/large_files_tmp/human_pooled_full.h5         embeddings/
mv data/large_files_tmp/viral_pooled_full.h5         embeddings/
mv data/large_files_tmp/human_chunks_full.h5         embeddings/
mv data/large_files_tmp/viral_chunks_full.h5         embeddings/
mv data/large_files_tmp/3did_flat.txt                data/raw/

rmdir data/large_files_tmp

echo "Done. Verify sizes (expected: ~314MB, ~56MB, ~38MB, ~6MB, ~66MB, ~10MB, ~635MB):"
du -h \
  data/curated/human_virus_pairs_train.tsv \
  data/curated/human_virus_pairs_test.tsv \
  embeddings/human_pooled_full.h5 \
  embeddings/viral_pooled_full.h5 \
  embeddings/human_chunks_full.h5 \
  embeddings/viral_chunks_full.h5 \
  data/raw/3did_flat.txt
