#!/usr/bin/env bash
set -euo pipefail

MODE="arxiv"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

python3 paper/check_submission.py

mkdir -p paper/dist
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

cp paper/main.tex paper/references.bib "$TMP_DIR/"
mkdir -p "$TMP_DIR/figures"
cp paper/figures/*.tex "$TMP_DIR/figures/" 2>/dev/null || true
cp paper/figures/*.pdf "$TMP_DIR/figures/" 2>/dev/null || true

if [[ "$MODE" == "blind" ]]; then
  sed -i 's/\\anonymousfalse/\\anonymoustrue/' "$TMP_DIR/main.tex"
  OUT_TAR="paper/dist/bfg_diff_blind.tar.gz"
else
  sed -i 's/\\anonymoustrue/\\anonymousfalse/' "$TMP_DIR/main.tex"
  OUT_TAR="paper/dist/bfg_diff_arxiv.tar.gz"
fi

tar -czf "$OUT_TAR" -C "$TMP_DIR" main.tex references.bib figures
echo "Packaged $OUT_TAR"
