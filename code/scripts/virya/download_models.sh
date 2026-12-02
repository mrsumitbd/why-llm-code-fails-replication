#!/bin/bash
# On the Virya SUBMIT node (inside tmux): bash scripts/virya/download_models.sh deepseek-coder-6.7b codellama-7b
# Uses the revisions pinned in models.lock.json (copied from Narval), so weights are identical.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/virya/env.sh
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
python -m rg5.models download "$@"
