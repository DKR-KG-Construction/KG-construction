#!/usr/bin/env bash
# Downloads Re-DocRED (MIT-licensed repo; text derived from Wikipedia, CC BY-SA) at a PINNED commit
# and verifies checksums. The data is not redistributed in this repo (see .gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=ccfb54f5ddf5836027c87badda10f6dfc56efaac
DEST=${REDOCRED_DATA_DIR:-data/Re-DocRED}
mkdir -p "$DEST"
cp scripts/CHECKSUMS.sha256 "$DEST/CHECKSUMS.sha256"
if [ "$#" -eq 0 ]; then set -- train dev test; fi
for split in "$@"; do
  case "$split" in train|dev|test) ;; *) echo "Unknown split: $split" >&2; exit 1 ;; esac
  f="${split}_revised.json"
  if [ ! -f "$DEST/$f" ]; then
    tmp=$(mktemp "$DEST/$f.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    curl -fL "https://raw.githubusercontent.com/tonytan48/Re-DocRED/$COMMIT/data/$f" -o "$tmp"
    expected=$(awk -v file="$f" '{sub(/\r$/, "")} $2 == file {print $1}' scripts/CHECKSUMS.sha256)
    printf '%s  %s\n' "$expected" "$tmp" | sha256sum -c -
    mv "$tmp" "$DEST/$f"
    trap - EXIT
  fi
  (cd "$DEST" && awk -v file="$f" '{sub(/\r$/, "")} $2 == file {print}' CHECKSUMS.sha256 | sha256sum -c -)
done
echo "Re-DocRED ready in $DEST (commit $COMMIT)"
