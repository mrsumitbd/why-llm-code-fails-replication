#!/bin/bash
# RQ2c follow-up (CPU, rg5.rq2.switch): when an edit along the attribute-exists direction
# replaces a wrong attribute name, is the new token the start of a real member of that object?
# Extracts the test/dev repo .py files to $SLURM_TMPDIR as rq2_attr_label.sbatch does.
#   ROWS=$RG5_WORK/rq2/ablate_v2 sbatch scripts/narval/rq2_switch.sbatch
# Writes $ROWS/switch_summary.json.
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-switch
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd "${RG5_ROOT:-$HOME/mechanistic-interpretability}"
source scripts/narval/env.sh
TMP="${SLURM_TMPDIR:-/tmp}/rg5-attr"
mkdir -p "$TMP/src"
cat study/targets_test.jsonl study/targets_dev.jsonl > "$TMP/targets.jsonl"
{ head -n 1 study/oracle_test_excluded.csv; tail -n +2 study/oracle_test_excluded.csv; \
  tail -n +2 study/oracle_dev_excluded.csv; } > "$TMP/excluded.csv"
python - "$TMP/targets.jsonl" <<'PY' | sort -u > "$TMP/repos.txt"
import json, sys
for ln in open(sys.argv[1]):
    if ln.strip():
        print(json.loads(ln)["repo"].replace("/", "__"))
PY
while read -r R; do
    T="$RG5_WORK/study/src/$R.tar"
    [ -f "$T" ] || { echo "missing tar $R"; continue; }
    mkdir -p "$TMP/src/$R"
    tar -xf "$T" -C "$TMP/src/$R" --strip-components=1 --wildcards --no-anchored '*.py' 2>/dev/null || true
done < "$TMP/repos.txt"
echo "extracted $(ls "$TMP/src" | wc -l) repos"
ROWS="${ROWS:-$RG5_WORK/rq2/ablate_v2}"
python -m rg5.rq2.switch --rows "$ROWS" --labels "${LABELS:-$RG5_WORK/rq2/attrprobe/labels.jsonl}" \
    --evals "$RG5_WORK/study/evals/testdev.jsonl" --targets "$TMP/targets.jsonl" \
    --src "$TMP/src" --out "$ROWS/switch_summary.json"
