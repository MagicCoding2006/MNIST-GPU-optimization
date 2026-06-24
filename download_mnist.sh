#!/usr/bin/env bash
# Download and unpack the MNIST dataset (IDX format) into ./data.
# Uses the CVDF mirror because yann.lecun.com is frequently unavailable.
set -euo pipefail

DATA_DIR="$(dirname "$0")/data"
BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"

FILES=(
  train-images-idx3-ubyte
  train-labels-idx1-ubyte
  t10k-images-idx3-ubyte
  t10k-labels-idx1-ubyte
)

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

for f in "${FILES[@]}"; do
  if [[ -f "$f" ]]; then
    echo "have $f"
    continue
  fi
  echo "downloading $f.gz ..."
  curl -fsSL "$BASE_URL/$f.gz" -o "$f.gz"
  gunzip -f "$f.gz"
  echo "  -> $f"
done

echo "MNIST ready in $DATA_DIR"
