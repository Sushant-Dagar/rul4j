#!/usr/bin/env bash
# Downloads the NASA C-MAPSS raw files (about 45 MB) into data/raw/.
# They are taken from the companion Python project, which keeps NASA's original files.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f data/raw/train_FD001.txt ]; then
  echo "data/raw already has the C-MAPSS files"
  exit 0
fi
tmp="$(mktemp -d)"
git clone --quiet --depth 1 --filter=blob:none --sparse https://github.com/Sushant-Dagar/turbofan-rul.git "$tmp"
git -C "$tmp" sparse-checkout set data/raw
mkdir -p data/raw
cp "$tmp"/data/raw/*.txt data/raw/
rm -rf "$tmp"
echo "C-MAPSS files are in data/raw/"
