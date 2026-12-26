#!/bin/bash
# Push training notebooks to Kaggle from a local clone of this repository.
# Usage: bash tools/launch_kaggle.sh                 all notebooks
#        bash tools/launch_kaggle.sh hpr-ant-cpu ...  only the named ones
# Needs the Kaggle CLI and ~/.kaggle/kaggle.json. Pushes are spaced out to stay under Kaggle's rate limit.
set -eu
cd "$(dirname "$0")/.."
names=("$@")
[ ${#names[@]} -eq 0 ] && names=($(ls notebooks))
for n in "${names[@]}"; do
  echo "== $n"
  kaggle kernels push -p "notebooks/$n"
  sleep 20
done
echo "Check status with: kaggle kernels status muzammalhussain11/<name>"
