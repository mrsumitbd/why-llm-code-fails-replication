#!/bin/bash
# On the LOGIN node, inside tmux (~75 GB): bash scripts/narval/download_models.sh [model keys...]
# Llama-3.1-8B-Instruct is gated: accept the licence on its Hub page with the account
# behind HF_TOKEN first, then `export HF_TOKEN=...` (or `hf auth login`).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/narval/env.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python -m rg5.models download "$@"
echo "Pinned revisions written to $RG5_MODELS_LOCK; commit it so runs are reproducible."
