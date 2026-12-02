#!/bin/bash
# RQ2c attribute-exists labels for the main study (CPU): static "exists / missing" labels for
# every attribute read in the test+dev generations. Repo checkouts are packed as tars, so the
# .py files of each test/dev repo are extracted to $SLURM_TMPDIR first.
# Writes $RG5_WORK/rq2/attrprobe/labels.jsonl and label_stats.json.
#   sbatch scripts/narval/rq2_attr_label.sbatch
#   OUT=$RG5_WORK/rq2/attrprobe_v2 sbatch scripts/narval/rq2_attr_label.sbatch  (relabel elsewhere)
#SBATCH --account=def-daslab
#SBATCH --job-name=rg5-rq2-attr-label
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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
python -m rg5.rq1.attrprobe label --evals "$RG5_WORK/study/evals/testdev.jsonl" \
    --targets "$TMP/targets.jsonl" --gens "$RG5_WORK/study/generations" --src "$TMP/src" \
    --excluded "$TMP/excluded.csv" --out "${OUT:-$RG5_WORK/rq2/attrprobe}"
