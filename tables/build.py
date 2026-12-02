"""Rebuild the numbers of each table in the TOSEM paper from the released result files.

Each builder reads files under RESULTS (the replication package's results/ folder, which
mirrors the study's runs/ layout) and returns the table's body rows as lists of cells,
formatted as in the paper. `check.py` compares them with the .tex sources.

    python tables/build.py --results results                # print every table
    python tables/build.py --results results --table rq1:mlp
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b", "starcoder2-7b"]
SHORT = {"qwen25-coder-7b": "Qwen", "deepseek-coder-6.7b": "DeepSeek", "codellama-7b": "CodeLlama",
         "llama31-8b": "Llama", "starcoder2-7b": "StarCoder2"}
BUILDERS = {}


def table(label):
    def deco(f):
        BUILDERS[label] = f
        return f
    return deco


def num(x: float, nd: int = 2, sign: bool = False) -> str:
    s = f"{abs(x):.{nd}f}"
    if x < 0 or (sign and s.strip("0.") == "" and x <= 0):
        return f"$-{s}$"
    return f"$+{s}$" if sign else s


def ci(est, lo, hi, nd=2):
    return f"{num(est, nd, True)} [{num(lo, nd, True)}, {num(hi, nd, True)}]"


def load(results: Path, rel: str):
    p = results / rel
    if p.suffix == ".json":
        return json.loads(p.read_text())
    import pandas as pd

    return pd.read_csv(p)


# ----------------------------------------------------------------------------- RQ1
@table("rq1:outcomes")
def rq1_outcomes(results: Path):
    import pandas as pd

    d = load(results, "rq1/test/outcomes.csv")
    share = pd.crosstab(d.group, d.model, normalize="columns") * 100
    cols = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b", "starcoder2-7b"]
    rows = [("Pass", "pass"), ("Wrong behaviour (assertion)", "wrong behaviour"),
            ("Crash in generated code", "crash in generated code"),
            ("Interface mismatch (crash outside generated code)", "interface mismatch"),
            ("Syntax error", "syntax"), ("Degenerate (repetition loop, truncated)", "degenerate"),
            ("No code (prose, no target)", "no code"), ("Timeout", "timeout")]
    return [[name] + [f"{share.loc[g, m]:.1f}" if g in share.index else "0.0" for m in cols]
            for name, g in rows]


@table("rq1:source")
def rq1_source(results: Path):
    t = load(results, "rq1/class_contrasts.json")
    names = {"copy_wrong": "In prompt, attention writes it (copy)",
             "recall_over_ctx": "In prompt, MLPs write it (recall over context)",
             "recall_absent": "Not in prompt, MLPs write it (recall)",
             "compose_absent": "Not in prompt, attention writes it (compose)"}
    dev = {r["class"]: r for r in t["dev"]}
    out = []
    for r in t["test"]:
        lo, hi = r["or_ci95"]
        q = lambda v: "$<$.001" if v < 0.001 else f"{v:.3f}".lstrip("0").rstrip("0").rstrip(".")
        out.append([names[r["class"]], f"{100 * r['share_error']:.0f}", f"{100 * r['share_control']:.0f}",
                    f"{r['or']:.2f} [{lo:.2f}, {hi:.2f}]", q(r["q"]), q(dev[r["class"]]["q"])])
    return out


@table("rq1:mlp")
def rq1_mlp(results: Path):
    rows = [("runtime:raised_in_generated", "not_in_prompt"), ("runtime:raised_in_generated", "in_prompt"),
            ("runtime:deeper_via_generated", "in_prompt"), ("runtime:outside_generated", "not_in_prompt")]
    cells = []
    for split in ("test", "dev"):
        m = load(results, f"rq1/{split}/mech_attn/mechanism.json")["all"]
        for kind in ("effects", "effects_conf_adjusted"):
            col = {}
            for r in m[kind]:
                if r.get("measure") == "mlp_late" and "effect" in r:
                    col[(r["outcome"], r["names"])] = r
            cells.append(col)
    labels = {("runtime:raised_in_generated", "not_in_prompt"): "Raised in generated code ({}) & no",
              ("runtime:raised_in_generated", "in_prompt"): "Raised in generated code & yes",
              ("runtime:deeper_via_generated", "in_prompt"): "Deeper, via generated code ({}) & yes",
              ("runtime:outside_generated", "not_in_prompt"): "Outside generated code ({}) & no"}
    out = []
    for key in rows:
        n = [cells[0].get(key, {}).get("n_cases"), cells[2].get(key, {}).get("n_cases")]
        row = [labels[key].format(f"{n[0]:,} / {n[1]:,}")]
        for col in cells:
            r = col.get(key)
            row.append("---" if r is None or r["q"] >= 0.05
                       else f"{num(r['effect'])} $\\pm$ {1.96 * r['se']:.2f}")
        out.append(row)
    return out


# ----------------------------------------------------------------------------- RQ2
@table("rq2:knockout")
def rq2_knockout(results: Path):
    d = load(results, "rq2/test/attention_summary.json")
    out = []
    for m in ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b"]:
        k = d[m]["knockout"]
        row = [SHORT[m]]
        for w in ("early@0", "mid@0", "late@0", "all@0"):
            x = k[w]["delta_minus_random"]
            row.append(ci(x["mean"], *x["ci95"]))
        row.append(f"{round(100 * k['all@0']['top1_good'])}\\%")
        out.append(row)
    return out


# ----------------------------------------------------------------------------- RQ3
@table("rq3:gap")
def rq3_gap(results: Path):
    d = load(results, "rq3/test/sametoken_summary.json")["ref"]
    conds = ["rag", "cag", "kag", "kag+cag+rag", "oracle", "noise3"]
    out = []
    for m in ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b"]:
        row = [SHORT[m]] + [f"{d[m]['error:' + c]['delta_vs_none']['mean']:.2f}" for c in conds]
        fixed = [100 * d[m][c]["fixed"]["mean"] for c in d[m] if c.startswith("error:")
                 and "noise" not in c]
        row.append(f"{min(fixed):.1f}--{max(fixed):.1f}\\%")
        out.append(row)
    return out


# ----------------------------------------------------------------------------- RQ4
@table("rq4:lora")
def rq4_lora(results: Path):
    d = load(results, "rq4/report/lora_test.json")
    out = []
    for name, key in (("Targeted band", "rq4_lora_targeted"), ("All layers", "rq4_lora_all"),
                      ("Random band", "rq4_lora_random")):
        per = d["vs_base"][key]
        fixes = sum(v["fixes"] for k, v in per.items() if k != "pooled")
        breaks = sum(v["breaks"] for k, v in per.items() if k != "pooled")
        pooled = per.get("pooled") or {}
        row = [name, ci(100 * pooled["diff"]["mean"], *(100 * x for x in pooled["diff"]["ci95"]), nd=1)
               if pooled else "?", f"{fixes} / {breaks}", (fixes, breaks)]
        out.append(row)
    # exact McNemar, Holm over the three variants
    from scipy.stats import binomtest
    from statsmodels.stats.multitest import multipletests

    ps = [binomtest(f, f + b, 0.5).pvalue for *_, (f, b) in out]
    adj = multipletests(ps, method="holm")[1]
    gen = load(results, "rq4/report/general.json") if (results / "rq4/report/general.json").exists() else None
    for row, q, key in zip(out, adj, ("rq4_lora_targeted", "rq4_lora_all", "rq4_lora_random")):
        row[3] = "$<$.001" if q < 0.001 else f"{q:.3f}".lstrip("0").rstrip("0") if q < 0.01 else f"{q:.2f}".lstrip("0")
        if gen is not None:
            variant = key.rsplit("_", 1)[1]  # targeted / all / random
            diffs = [100 * gen[m][variant]["both"]["diff"] for m in gen if m in SHORT]
            row.append(f"{num(min(diffs), 1, True)} to {num(max(diffs), 1, True)}")
    return out


def d3(x, sign=True):
    """.091-style number (paper's three-decimal format, no leading zero)."""
    s = f"{abs(x):.3f}".lstrip("0") or "0"
    if x < 0:
        return f"$-${s}"
    return f"+{s}" if sign else s


def ci3(est, lo, hi):
    return f"{d3(est)} [{d3(lo, False) if lo >= 0 else d3(lo)}, {d3(hi, False) if hi >= 0 else d3(hi)}]"


def pfmt(q):
    if q < 0.001:
        return "$<$.001"
    if q >= 0.995:
        return "1.0"
    return (f"{q:.3f}" if q < 0.01 else f"{q:.2f}").lstrip("0")


ORDER = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b"]
NLAYERS = {"qwen25-coder-7b": 28}


@table("rq2:lens")
def rq2_lens(results: Path):
    d = load(results, "rq2/lens/test_summary.json")
    out = []
    for m in ORDER:
        a = d[m]["all"]
        cells = [f"{SHORT[m]} ({a['n']})"]
        for lens, meas in (("tuned", "stable_top1"), ("logit", "stable_top1"), ("tuned", "first_top1"),
                           ("tuned", "first_p50")):
            x = a[lens][meas]["error_minus_control"]
            cells.append(ci3(x["mean"], *x["ci95"]))
        out.append(cells)
    return out


@table("rq2:patching")
def rq2_patching(results: Path):
    t = load(results, "rq2/test/patching_summary.json")
    v = load(results, "rq2/dev/patching_summary.json")
    out = []
    for m in ORDER:
        a, b = t[m], v[m]
        k = a["hint_knockout_remaining"]
        out.append([SHORT[m], str(a["n_layers"]), f"{a['helps']} / {b['helps']}",
                    f"L{a['resid_crosses_half_at']} / L{b['resid_crosses_half_at']}",
                    f"{a['head_mean_max']:.2f}",
                    " / ".join(f"{k[w]['mean']:.2f}" for w in ("early", "mid", "late", "all"))])
    return out


@table("rq2:permodel")
def rq2_permodel(results: Path):
    d = load(results, "rq2/permodel/test/permodel.json")["all"]["breakdown"]
    get = {(r["model"], r["measure"]): r for r in d if r.get("subset") == "all"}
    out = []
    for m in ORDER:
        mlp, att, lp = get[(m, "mlp_late")], get[(m, "attn_late")], get[(m, "final_logprob")]
        star = lambda r: "*" if r["q"] < 0.05 else ""  # noqa: E731
        out.append([f"{SHORT[m]} ({mlp['n']})", ci(mlp["mean"], *mlp["ci95"]) + star(mlp),
                    ci(att["mean"], *att["ci95"]) + star(att), num(lp["mean"], 2, True) + star(lp)])
    return out


def layer_runs(layers, nl):
    u = sorted(set(layers))
    runs, cur = [], [u[0]]
    for x in u[1:]:
        if x - cur[-1] <= 4:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    txt = ", ".join(f"{r[0]}--{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs)
    return f"{txt} / {nl}"


@table("rq2:attrprobe")
def rq2_attrprobe(results: Path):
    out = []
    for m in ["starcoder2-7b", "deepseek-coder-6.7b", "llama31-8b", "codellama-7b", "qwen25-coder-7b"]:
        d = load(results, f"rq2/rq2c_v2/attrprobe_v2/{m}_attr_probe.json")
        a, b = d["probe_vs_logprob"], d["probe_vs_metadata"]
        out.append([SHORT[m], f"{d['n']:,}", f"{d['n_missing']} ({d['n_repos_with_missing']})",
                    d3(d["logprob_auroc"], False), d3(d["probe_auroc_nested"], False),
                    ci3(a["diff"], *a["ci95"]), ci3(b["diff"], *b["ci95"]),
                    layer_runs(d["layers_chosen"], NLAYERS.get(m, 32))])
    return out


RQ3_CONDS = ["rag", "cag", "kag", "cag+rag", "kag+rag", "kag+cag", "kag+cag+rag", "oracle", "noise3"]


@table("rq3:pass")
def rq3_pass(results: Path):
    fg = load(results, "rq3/sensitivity.json")["test"]["free_generation"]
    out = []
    for m in ["deepseek-coder-6.7b", "starcoder2-7b", "codellama-7b", "qwen25-coder-7b", "llama31-8b"]:
        out.append([SHORT[m]] + [num(100 * fg[f"{m}|{c}"]["pass_change"]["full"], 1, True) for c in RQ3_CONDS])
    return out


@table("rq3:fixbreak")
def rq3_fixbreak(results: Path):
    fg = load(results, "rq3/sensitivity.json")["test"]["free_generation"]
    names = {"rag": "RAG", "cag": "CAG", "kag": "KAG", "cag+rag": "CAG+RAG", "kag+rag": "KAG+RAG",
             "kag+cag": "KAG+CAG", "kag+cag+rag": "KAG+CAG+RAG", "oracle": "Oracle", "noise3": "Noise (3)"}
    rows = []
    for c in RQ3_CONDS:
        per = [v for k, v in fg.items() if k.endswith(f"|{c}") and not k.startswith("pooled|")]
        f = sum(round(v["fix"]["full"] * v["fix"]["n"]) for v in per)
        b = sum(round(v["break"]["full"] * v["break"]["n"]) for v in per)
        rows.append((f / b, [names[c], str(f), str(b), f"{f / b:.2f}"]))
    return [r for _, r in sorted(rows, key=lambda x: -x[0])]


@table("rq3:fixattr")
def rq3_fixattr(results: Path):
    p = load(results, "rq3/test/fixattr_summary.json")["pooled"]
    g = ("fix", "break", "neutral")
    pc = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731
    return [None,  # C0 margin < 1 logit: not in the summary file (see SOURCES.md)
            ["Matched noise alone makes the same switch"] + [pc(p[k]["flip_under_noise"]["mean"]) for k in g],
            ["Knocking out the context undoes the switch"] + [pc(p[k]["knockout_back"]["mean"]) for k in g],
            ["New line copied verbatim from a segment"] + [f"{100 * p[k]['copied']['mean']:.1f}\\%" for k in g],
            ["Gap change under the condition (logits)"] + [f"{p[k]['gap_change_C']['mean']:.2f}" for k in g],
            ["Layer at which patching recovers half"] + [f"{p[k]['patch_half_layer_median']:.0f}" for k in g]]


@table("rq4:steer")
def rq4_steer(results: Path):
    from scipy.stats import binomtest
    from statsmodels.stats.multitest import multipletests

    arms = load(results, "rq4/report/test_arms_v2.json")["arms"]
    spec = [("Probe-gated steering", "rq4_gated_v2"), ("Random direction, same gate", "rq4_randomdir_v2"),
            ("Random gate, matched rate", "rq4_randomgate_v2"),
            ("Log-probability gate, matched rate", "rq4_logprobgate_v2"), ("Ungated push", "rq4_ungated_v2"),
            ("Guidance on trigger", "rq4_hint_v2"), ("Static member constraint", "rq4_static"),
            ("Directional ablation", "rq4_abliterate_v2")]
    rows, ps = [], []
    for name, key in spec:
        p = arms[key]["pooled"]
        f, b = p["fixes"], p["breaks"]
        ps.append(binomtest(f, f + b, 0.5).pvalue if f + b else 1.0)
        x = p["diff"]
        changed = "all positions" if key == "rq4_abliterate_v2" else None if key == "rq4_static" else (
            f"{p['changed']} hints" if key == "rq4_hint_v2" else f"{p['changed']:,}")
        rows.append([name, ci(100 * x["mean"], *(100 * y for y in x["ci95"]), nd=1), f"{f} / {b}", None, changed])
    for row, q in zip(rows, multipletests(ps, method="holm")[1]):
        row[3] = pfmt(q)
    return rows


@table("rq4:trigger")
def rq4_trigger(results: Path):
    d = load(results, "rq4/report/trigger_v2.json")
    out = []
    for name, key in (("KAG", "confirm:kag"), ("KAG+CAG+RAG", "confirm:kag+cag+rag")):
        v = d[key]["v2"]
        p = v["p_one_sided"]
        out.append([name, f"$+{v['net']}$ ({v['fixes']} / {v['breaks']})",
                    f"{p:.4f}".lstrip("0") if p < 0.001 else f"{p:.3f}".lstrip("0"),
                    None])  # every-target fixes/breaks: from the permutation file, not released yet
    return out


@table("rq5:library")
def rq5_library(results: Path):
    a = load(results, "rq5/caseA_test_all_lens.json")["models"]
    w = load(results, "rq5/where_p/caseA_test_all_lens_where_p.json")["models"]
    out = []
    for m in ORDER:
        x, y = a[m], w[m]["where"]
        cells = [SHORT[m], f"{x['n_pos']} / {x['n'] - x['n_pos']}", f"{x['probe_auroc_nested']:.2f}",
                 f"{x['logprob_auroc']:.2f}"]
        for meas, nd in (("attn_late", 1), ("mlp_late", 1), ("commit_depth_tuned", 2)):
            r = y[meas]
            lo, hi = r["ci95"]
            f = lambda v: num(v, nd, False) if v >= 0 else f"$-{abs(v):.{nd}f}$"  # noqa: E731
            cells.append(f"{num(r['diff'], nd, True)} [{f(lo)}, {f(hi)}]")
        out.append(cells)
    return out


@table("rq5:detect")
def rq5_detect(results: Path):
    d = load(results, "rq5/caseC_test.json")
    cols = ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "starcoder2-7b", "llama31-8b"]
    out = []
    for r in ["qwen25-coder-7b", "deepseek-coder-6.7b", "codellama-7b", "llama31-8b"]:
        row = [SHORT[r]]
        for c in cols:
            v = d[r][c]
            cell = f"{v['probe_auroc_nested']:.2f} / {v['logprob_auroc']:.2f}"
            row.append(f"\\textit{{{cell}}}" if v["self"] else cell)
        out.append(row)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--table")
    a = p.parse_args(argv)
    for label, f in BUILDERS.items():
        if a.table and label != a.table:
            continue
        print(f"% {label}")
        try:
            for row in f(a.results):
                print("% (not rebuilt)" if row is None else " & ".join("?" if c is None else c for c in row) + " \\\\")
        except FileNotFoundError as e:
            print(f"% missing input: {e.filename}")
        print()


if __name__ == "__main__":
    main()
