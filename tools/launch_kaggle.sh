#!/bin/bash
# Push the four training notebooks to Kaggle from a local clone of this repository.
# Usage: bash tools/launch_kaggle.sh            (needs the Kaggle CLI and ~/.kaggle/kaggle.json)
set -eu
cd "$(dirname "$0")/.."
for d in notebooks/*/; do
  echo "== $(basename "$d")"
  kaggle kernels push -p "$d"
done
echo "Check status with: kaggle kernels status muzammalhussain11/<name>"
