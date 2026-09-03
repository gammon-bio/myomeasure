#!/usr/bin/env bash
# Launcher for the MyoMeasure workflow.
#
# Why this exists:
#   * It stamps a fresh run_id IN THE SHELL and passes it via --config, so the value is
#     identical across Snakemake's worker re-parses (and survives crossing to cluster
#     nodes) — avoiding the non-deterministic-timestamp bug.
#   * It runs with `conda run --no-capture-output` so Snakemake's progress STREAMS live
#     instead of being buffered until the end.
#
# Usage:
#   ./run.sh "/Volumes/.../20260616"                                  # full run
#   ./run.sh "/Volumes/.../20260616" -n                               # dry-run (flags pass through)
#   ./run.sh "/Volumes/.../20260616" wells_per_inference_batch=12 keep_masks=true
#
# Tokens that look like key=value are appended to --config; everything else (e.g. -n, -j4)
# is forwarded to snakemake as-is. Override the env name or run_id via SNAKE_ENV / RUN_ID.
set -eo pipefail

if [ $# -lt 1 ]; then
  echo "usage: $0 <source-folder> [snakemake flags] [config key=value ...]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="$1"; shift

SNAKE_ENV="${SNAKE_ENV:-snakemake}"
SCRIPTS_DIR="${SCRIPTS_DIR:-$HERE}"   # default: repo root (run_inference.py lives here)
SHA="$(git -C "$SCRIPTS_DIR" rev-parse --short HEAD 2>/dev/null || echo nogit)"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_${SHA}}"

CONFIG=(source="$SOURCE" run_id="$RUN_ID")
FLAGS=()
for a in "$@"; do
  if [[ "$a" == *=* && "$a" != -* ]]; then CONFIG+=("$a"); else FLAGS+=("$a"); fi
done

echo "[run.sh] run_id=$RUN_ID"
echo "[run.sh] source=$SOURCE"
exec conda run --no-capture-output -n "$SNAKE_ENV" \
  snakemake --workflow-profile "$HERE/profiles/local" \
    "${FLAGS[@]}" --config "${CONFIG[@]}"
