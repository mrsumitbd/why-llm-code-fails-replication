"""RQ4 check after the RQ2c labeller fix (PR #76): does the gate or the direction change?

RQ4's gate (a cross-fitted logistic probe) and its direction (cross-fitted difference in
means) were fitted on the first attribute labels, which marked some standard-library
submodule reads (e.g. urllib.request) as missing. The probe captures were re-labelled in
$RG5_WORK/rq2/attrprobe_v2. Per model, on the v2 reads at RQ4's layer, this reports:

- how many labelled reads exist and how many are missing, old vs new labels where the same
  read (gen_key, token_index, attr) has both;
- the RQ4 gate as used (old weights, rg5.rq4.tune) scored against the new labels: AUROC,
  and at the fixed threshold p >= 0.47, precision and recall;
- a gate refitted on the new labels with the same folds and L2: AUROC, and the agreement of
  its p >= 0.47 decisions with the old gate (Jaccard of the fired reads, share of reads
  where the two decide differently);
- the cosine between the old and the refitted difference-in-means direction.

If the old gate scores the new labels about as well as a refitted one and the two fire on
the same reads, RQ4's arms ran with an essentially unchanged gate and need no rerun.

    python -m rg5.rq4.labelfix --v1 $RG5_WORK/rq2/attrprobe --v2 $RG5_WORK/rq2/attrprobe_v2 \
        --dirs $RG5_WORK/rq4/dirs --out $RG5_WORK/rq4/report/labelfix.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = ("qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b")


def run(args) -> None:
    import numpy as np

    from rg5.rq1.early import auroc, group_folds
    from rg5.rq2.ablate import first_occurrences
    from rg5.rq4.tune import fit_probe

    out = {}
    for m in MODELS:
        dz = np.load(args.dirs / f"{m}_directions.npz")
        pz = np.load(args.dirs / f"{m}_probe.npz")
        layer = int(dz["layer"])
        meta2 = [json.loads(ln) for ln in (args.v2 / f"{m}_attr.jsonl").open()]
        meta1 = [json.loads(ln) for ln in (args.v1 / f"{m}_attr.jsonl").open()]
        keep = first_occurrences(meta2)
        X = np.load(args.v2 / f"{m}_attr.npy", mmap_mode="r")
        H = np.asarray(X[keep, layer], dtype=np.float32)
        rows = [meta2[i] for i in keep]
        y2 = np.array([r["label"] == 0 for r in rows], float)
        key = lambda r: (r["gen_key"], r["token_index"], r["attr"])  # noqa: E731
        old = {key(r): r["label"] for r in meta1}
        both = [k for k, r in enumerate(rows) if key(r) in old]
        flipped = sum((old[key(rows[k])] == 0) != (rows[k]["label"] == 0) for k in both)
        # old gate, held out as RQ4 used it: each read scored by the fold that did not see
        # its repository (repo_fold.json); repositories without labelled reads: fold mean
        rf = json.loads((args.dirs / f"{m}_repo_fold.json").read_text())
        Wf, Bf = pz["W"], pz["B"]
        logit_old = np.array([H[k] @ (Wf[rf[r["repo"]]] if r["repo"] in rf else Wf.mean(0))
                              + (Bf[rf[r["repo"]]] if r["repo"] in rf else Bf.mean())
                              for k, r in enumerate(rows)])  # fmt: skip
        p_old = 1 / (1 + np.exp(-logit_old))
        y1 = np.array([old[key(r)] == 0 for r in rows], float)
        folds = group_folds([r["repo"] for r in rows])
        fold_of = np.zeros(len(rows), int)
        for f, (_, te) in enumerate(folds):
            fold_of[te] = f
        W2, B2, logit2 = fit_probe(H, y2, fold_of, args.l2)
        p_new = 1 / (1 + np.exp(-logit2))
        fo, fn = p_old >= args.threshold, p_new >= args.threshold
        miss = y2 == 1
        d_old = dz["D"].mean(0)
        d_old /= np.linalg.norm(d_old)
        diff = H[miss].mean(0) - H[~miss].mean(0)
        d_new = diff / np.linalg.norm(diff)
        out[m] = {
            "layer": layer, "reads": len(rows), "missing_new": int(miss.sum()),
            "reads_in_both": len(both), "label_flipped": int(flipped),
            "old_gate": {"auroc_new_labels": round(auroc(y2, p_old), 4),
                         "auroc_old_labels": round(auroc(y1, p_old), 4),
                         "precision": round(float((fo & miss).sum() / max(1, fo.sum())), 4),
                         "recall": round(float((fo & miss).sum() / max(1, miss.sum())), 4),
                         "fires": int(fo.sum())},
            "refit_gate": {"auroc_new_labels": round(auroc(y2, logit2), 4),
                           "precision": round(float((fn & miss).sum() / max(1, fn.sum())), 4),
                           "recall": round(float((fn & miss).sum() / max(1, miss.sum())), 4),
                           "fires": int(fn.sum())},
            "gate_jaccard": round(float((fo & fn).sum() / max(1, (fo | fn).sum())), 4),
            "gate_disagree_share": round(float((fo != fn).mean()), 5),
            "direction_cosine": round(float(d_old @ d_new), 4),
        }  # fmt: skip
        print(m, json.dumps(out[m]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.rq4.labelfix")
    p.add_argument("--v1", type=Path, required=True)
    p.add_argument("--v2", type=Path, required=True)
    p.add_argument("--dirs", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.47)
    p.add_argument("--l2", type=float, default=10.0)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
