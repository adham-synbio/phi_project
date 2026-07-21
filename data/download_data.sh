#!/usr/bin/env bash
# Downloads the large files not tracked in git: train/test TSVs, chunk/pooled
# embedding caches, and the 3did domain-domain interaction reference file.
# Everything needed to reproduce the winning MIL+GO checkpoint (AUROC 0.7266)
# except this data lives in the repo already.
#
# Usage:
#   pip install gdown
#   bash data/download_data.sh

set -e

# TODO: replace with the actual shared Google Drive folder link/ID
DRIVE_FOLDER_ID="REPLACE_WITH_FOLDER_ID"

echo "Downloading large data files from Google Drive..."
gdown --folder "https://drive.google.com/drive/folders/${DRIVE_FOLDER_ID}" -O data/large_files_tmp

echo "Placing files into expected paths..."
mkdir -p data/curated embeddings data/raw
mv data/large_files_tmp/human_virus_pairs_train.tsv data/curated/
mv data/large_files_tmp/human_virus_pairs_test.tsv   data/curated/
mv data/large_files_tmp/human_pooled_full.h5         embeddings/ 2>/dev/null || true
mv data/large_files_tmp/viral_pooled_full.h5         embeddings/ 2>/dev/null || true
mv data/large_files_tmp/human_chunks_full.h5         embeddings/ 2>/dev/null || true
mv data/large_files_tmp/viral_chunks_full.h5         embeddings/ 2>/dev/null || true
mv data/large_files_tmp/3did_flat.txt                data/raw/   2>/dev/null || true
rmdir data/large_files_tmp 2>/dev/null || true

echo "Done. Verify sizes:"
du -h data/curated/human_virus_pairs_train.tsv data/curated/human_virus_pairs_test.tsv embeddings/*.h5 2>/dev/null
