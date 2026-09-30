#!/usr/bin/env bash
# Stage dist/space/ for a Hugging Face Space push. Does NOT push anything.
# Usage: scripts/build_space.sh [--demo path/to/demo.tif]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/dist/space"
DEMO=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demo) DEMO="${2:?--demo needs a path}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

rm -rf "$OUT"
mkdir -p "$OUT"

cp -R "$REPO"/app/. "$OUT"/
mkdir -p "$OUT/myotube"
(cd "$REPO/myotube" && find . -type f -name '*.py' -print0 | while IFS= read -r -d '' f; do
  mkdir -p "$OUT/myotube/$(dirname "$f")"
  cp "$f" "$OUT/myotube/$f"
done)
find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
cp "$REPO/LICENSE" "$REPO/CITATION.cff" "$OUT"/

SHA="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]]; then SHA="${SHA}-dirty"; fi
echo "$SHA" > "$OUT/VERSION"

if [[ -n "$DEMO" ]]; then
  [[ -f "$DEMO" ]] || { echo "demo file not found: $DEMO" >&2; exit 1; }
  mkdir -p "$OUT/examples"
  cp "$DEMO" "$OUT/examples/"
fi

echo "Staged Space at: $OUT (version $SHA)"
cat <<MSG

Next steps (run yourself; nothing was pushed):
  1. In your own terminal: hf auth login
  2. Create the Space (SDK: Gradio, hardware: ZeroGPU) on huggingface.co
  3. cd "$OUT" && git init && git remote add space https://huggingface.co/spaces/<user>/<name>
     git add -A && git commit -m "Deploy MyoMeasure $SHA" && git push space HEAD:main
  See docs/web_app.md for cost guardrails.
MSG
