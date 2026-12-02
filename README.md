# Replication package: Why LLM-Generated Code Fails the Way It Does

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24510912.svg)](https://doi.org/10.5281/zenodo.24510912)

Replication package for "Why LLM-Generated Code Fails the Way It Does: A Mechanistic
Account and Its Use for Repair" (Musfiqur Rahman, Mahi Begoug, Emad Shihab; Concordia
University), submitted to ACM TOSEM.

Archived on Zenodo at every release: concept DOI
[10.5281/zenodo.24510912](https://doi.org/10.5281/zenodo.24510912) (always resolves to the
latest version). The large files (generations, per-token measures, trained weights) are in
a separate Zenodo data record, [10.5281/zenodo.24724855](https://doi.org/10.5281/zenodo.24724855).

## What you can reproduce, and how long it takes

| Level | What | Needs | Time |
|---|---|---|---|
| 1. Tables | Every number in every table of the paper, from the released result files | Python 3.11, CPU | minutes |
| 2. Statistics | The statistical analyses behind the tables (mixed models, bootstraps, probes on stored states) | Python 3.11, CPU, the data record | hours |
| 3. Full pipeline | Generation, replay of internal states, interventions, LoRA | 1 A100 (40 GB) per model, Apptainer | GPU-weeks |

Level 1 is what reviewers usually run; `tables/check.py` compares the rebuilt numbers with
the paper's LaTeX sources and reports every difference.

## Setup

```bash
git clone https://github.com/mrsumitbd/why-llm-code-fails-replication
cd why-llm-code-fails-replication
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e "code[analysis]"          # pandas, pyarrow, scipy, statsmodels
# levels 2-3 only: pip install -e "code[analysis,gpu]" (torch, transformers, nnsight)
```

Level 1 runs on the summaries already in `results/`. For levels 2 and 3, download the data
record ([10.5281/zenodo.24724855](https://doi.org/10.5281/zenodo.24724855)) and unpack its
archives into `results/` (`tar -xzf rq1.tar.gz -C results`, …); they mirror the study's
working layout (`results/rq1/test/…`).

## Level 1: rebuild and check the tables

```bash
python tables/build.py --results results            # print every table body
python tables/check.py --results results --paper paper/sections
```

`check.py` exits with status 1 if any number differs from the paper at the paper's
precision.

| Paper table | Builder | Input files (under `results/`) |
|---|---|---|
| RQ1 outcomes | `rq1:outcomes` | `rq1/test/outcomes.csv` |
| RQ1 source classes | `rq1:source` | `rq1/class_contrasts.json` |
| RQ1 late-MLP DLA | `rq1:mlp` | `rq1/{test,dev}/mech_attn/mechanism.json` |
| RQ2a tuned lens | `rq2:lens` | `rq2/lens/test_summary.json` |
| RQ2b patching and knockout | `rq2:patching` | `rq2/{test,dev}/patching_summary.json` |
| RQ2b context knockout | `rq2:knockout` | `rq2/test/attention_summary.json` |
| RQ2b per-model attribution | `rq2:permodel` | `rq2/permodel/test/permodel.json` |
| RQ2c attribute-exists probe | `rq2:attrprobe` | `rq2/rq2c_v2/attrprobe_v2/<model>_attr_probe.json` |
| RQ3 same-token gap | `rq3:gap` | `rq3/test/sametoken_summary.json` |
| RQ3 pass-rate change | `rq3:pass` | `rq3/sensitivity.json` |
| RQ3 fixes and breaks | `rq3:fixbreak` | `rq3/sensitivity.json` |
| RQ3 fix attribution | `rq3:fixattr` | `rq3/test/fixattr_summary.json` |
| RQ4 training-free arms | `rq4:steer` | `rq4/report/test_arms_v2.json` |
| RQ4 probe-triggered context | `rq4:trigger` | `rq4/report/trigger_v2.json` |
| RQ4 layer-band LoRA | `rq4:lora` | `rq4/report/lora_test.json`, `rq4/report/general.json` |
| RQ5 library selection | `rq5:library` | `rq5/caseA_test_all_lens.json`, `rq5/where_p/caseA_test_all_lens_where_p.json` |
| RQ5 detection | `rq5:detect` | `rq5/caseC_test.json` |

The summary files these builders read are in `results/` in this repository (3 MB), so
Level 1 needs no download. The tables of models, research questions and context
conditions are descriptive and have no builder. Four cells are not rebuilt from the
released summaries; `tables/SOURCES.md` lists them and where they come from. Because the
summaries store four decimals, `check.py` accepts a difference of one unit in the
paper's last digit; anything larger is reported.

Sensitivity results that are reported in the text rather than in a table are also in
`results/`: context budgets (`rq3/test/sametoken_summary_b4000.json`, `_b16000.json`),
the non-linear probe check (`rq2/rq2c_v2/nonlinear/`) and the RQ5 two-sided readouts
(`rq5/where_p/`).

## The data record

| Archive | Contents |
|---|---|
| `study.tar.gz` | Main-study generations and test outcomes |
| `rq1.tar.gz` | RQ1 failing tokens, matched controls, per-token measures (test, dev) |
| `rq2.tar.gz` | Tuned lenses, attribute-exists probe labels and scores, ablation and patching rows |
| `rq3.tar.gz` | RQ3 context segments, generations, test outcomes, same-token and fix-attribution rows |
| `rq4.tar.gz` | RQ4 directions, gate tuning, generations, test outcomes, LoRA adapters, confirmation sample |
| `rq5.tar.gz` | RQ5 cases, lens readouts and detection summaries |
| `SHA256SUMS` | Checksums of the archives |

Stored hidden states are not included (about 24 GB); they are regenerated by the Level 3
pipeline from the released code and weights.

## Level 2: rerun the statistics

Each analysis is a module of the `rg5` package in `code/`; every module's docstring gives
its command line. The analyses added for the review checklist:

| Analysis | Command |
|---|---|
| A priori power from the pilot | `python -m rg5.study.power --pilot study/pilot/evaluations.jsonl.gz` |
| RQ1 error vs. control mixed models, Krippendorff's α | `python -m rg5.study.mechanism …` |
| RQ1 late-layer window sensitivity | `python -m rg5.study.window --tokens results/rq1/test/mech_attn/tokens.csv --replay results/rq1/test/replay --out window.json` |
| RQ1 dependency-split sensitivity | `python -m rg5.study.deps --outcomes results/rq1/test/outcomes.csv --out deps.json` |
| RQ3 simultaneous (Bonferroni) intervals | `python -m rg5.rq3.report … --ci-level 0.99917 --n-boot 20000` |
| RQ3 context-budget sensitivity (4,000 / 16,000 chars) | `sbatch --array=0-1 code/scripts/narval/rq3_context_budget.sbatch`, then `rq3_sametoken.sbatch` with `CONTEXTS=…_b$B.jsonl TAG=_b$B` and `python -m rg5.rq3.report` |
| RQ2c non-linear probe check | `python -m rg5.rq2.nonlinear --model <model> --attr results/rq2/attrprobe_v2` |

## Level 3: the full pipeline

Cluster job scripts are in `code/scripts/narval/` (Slurm) in the order the paper describes
them; `code/models.lock.json` pins the model revisions. Model weights are not
redistributed. Test environments are Apptainer images built from `study/build_recipes.csv`.

## Layout

| Folder | Contents |
|---|---|
| `code/` | The `rg5` Python package and cluster job scripts |
| `study/` | Repository list, snapshot revisions, splits, targets (test, dev, RQ4 confirmation), memorised-target list, pilot outcomes (for the power analysis) |
| `tables/` | `build.py` (one builder per table) and `check.py` |
| `paper/` | The LaTeX sources the checker reads |
| `results/` | Summary result files for Level 1 (in git); larger files come from the data record |

## Licence

Code is MIT-licensed and the data we produced is CC BY 4.0 (see `LICENSE`). Code from the studied repositories, inside the targets and generations,
keeps its own licence; only repositories whose licence allows redistribution are included.
