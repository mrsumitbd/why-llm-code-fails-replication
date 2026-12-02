"""Sensitivity of the RQ1 late-layer attribution to the choice of "late" layers.

RQ1 sums direct logit attribution over the last third of the layers (layer >= 2n // 3).
This module recomputes `attn_late` and `mlp_late` for other windows (last quarter, last
half, and the last third itself as a check) from the per-layer attributions in the replay,
and refits the RQ1 error-vs-control mixed model (rg5.study.mechanism.error_effects) on the
same token pairs, as is and at equal confidence.

    python -m rg5.study.window --tokens runs/rq1/test/mech_attn/tokens.csv \
        --replay runs/rq1/test/replay --out runs/rq1/test/window.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Window = fraction of depth at which "late" starts (inclusive), as lo = round(n * start).
WINDOWS = {"last_quarter": (3, 4), "last_third": (2, 3), "last_half": (1, 2)}


def per_layer(replay_dir: Path) -> dict:
    out = {}
    for f in sorted(replay_dir.glob("*.jsonl")):
        model = f.stem
        for line in f.open():
            if not line.strip():
                continue
            r = json.loads(line)
            out[(model, int(r["case"]), r["role"])] = (r["dla_attn"], r["dla_mlp"])
    return out


def refit(tokens: Path, replay: Path) -> dict:
    import pandas as pd

    from rg5.study.mechanism import error_effects

    d = pd.read_csv(tokens)
    keep = d.groupby("case").role.nunique()
    d = d[d.case.isin(keep[keep == 2].index)].copy()
    layers = per_layer(replay)
    keys = [(m, int(c.split(":")[-1]), r) for m, c, r in zip(d.model, d.case, d.role)]
    missing = sum(k not in layers for k in keys)
    res: dict = {"tokens": len(d), "missing_replay": missing, "windows": {}}
    for name, (num, den) in WINDOWS.items():
        attn, mlp = [], []
        for k in keys:
            a, m = layers.get(k, (None, None))
            if a is None:
                attn.append(float("nan"))
                mlp.append(float("nan"))
                continue
            lo = len(a) * num // den
            attn.append(sum(a[lo:]))
            mlp.append(sum(m[lo:]))
        dd = d.assign(attn_late=attn, mlp_late=mlp)
        res["windows"][name] = {
            "plain": error_effects(dd, measures=("attn_late", "mlp_late")),
            "equal_confidence": error_effects(dd, adjust_confidence=True,
                                              measures=("attn_late", "mlp_late")),
        }
    return res


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m rg5.study.window")
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = refit(a.tokens, a.replay)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    for w, r in res["windows"].items():
        for kind, rows in r.items():
            for x in rows:
                if x.get("measure") == "mlp_late" and "effect" in x:
                    print(w, kind, x["outcome"], x["names"], round(x["effect"], 2),
                          round(x["se"], 2), f"q={x['q']:.2g}")


if __name__ == "__main__":
    main()
