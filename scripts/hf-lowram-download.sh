#!/usr/bin/env bash
# earlyoom-safe Hugging Face model downloader for DGX Sparks running a live LLM.
#
# Why: On a 128 GB unified-memory DGX Spark with ~6-8 GiB free RAM while serving a large model,
# huggingface_hub's default Xet downloader can allocate ~2 GiB of chunk buffers and trigger
# earlyoom (SIGTERM / exit 143). Disabling Xet and capping workers to 2 keeps RSS around ~120 MiB
# while still saturating typical 300-500 Mbps links.
#
# Usage:
#   ./scripts/hf-lowram-download.sh <repo_id> <local_dir> [--revision <sha>] [--hf-bin /path/to/hf]
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <repo_id> <local_dir> [--revision <sha>] [--hf-bin <path>]" >&2
  exit 2
fi

REPO="$1"
DEST="$2"
shift 2

REVISION=""
HF_BIN="${HF_BIN:-$(command -v hf || command -v huggingface-cli || true)}"
MAX_WORKERS="${MAX_WORKERS:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --revision) REVISION="$2"; shift 2 ;;
    --hf-bin) HF_BIN="$2"; shift 2 ;;
    --max-workers) MAX_WORKERS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$HF_BIN" || ! -x "$HF_BIN" ]]; then
  echo "ERROR: 'hf' CLI not found. Install huggingface_hub or pass --hf-bin /path/to/hf." >&2
  exit 1
fi

mkdir -p "$DEST"

CMD=("$HF_BIN" download "$REPO" --local-dir "$DEST" --max-workers "$MAX_WORKERS")
[[ -z "$REVISION" ]] || CMD+=(--revision "$REVISION")

echo "[hf-lowram] Downloading $REPO ${REVISION:+@ $REVISION} -> $DEST (HF_HUB_DISABLE_XET=1, workers=$MAX_WORKERS)"
HF_HUB_DISABLE_XET=1 "${CMD[@]}"
echo "[hf-lowram] Download complete: $DEST"
