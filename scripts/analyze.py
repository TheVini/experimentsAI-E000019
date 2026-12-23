"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/nrmse.png.
Per task: log(test nRMSE), Welch treatment vs mlp, Cohen's d (pooled SD on log), TOST margin ln 1.10. Holm within each family of 6 task comparisons."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA = 0.05
MARGIN = math.log(1.10)
TASKS = ["california", "diabetes", "gauss", "relmom", "coulomb", "planck"]
FAMILIES = {"primary: log-domain first layer": ("logmul", "mlp"), "secondary: mixed dense + log-domain first layer": ("logmix", "mlp")}


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(a, b):
    la, lb = np.log(a), np.log(b)
    na, nb = len(la), len(lb)
    va, vb = la.var(ddof=1), lb.var(ddof=1)
    diff = la.mean() - lb.mean()
    se = math.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_tost = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp,
            "p_raw": p, "p_tost": p_tost, "equivalent": bool(p_tost < ALPHA), "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    out = {"margin_ratio": 1.10, "families": {}, "arms": {}}
    lines = []
    for fam, (tr, ba) in FAMILIES.items():
        rows = []
        for t in TASKS:
            if not list((RES / "final").glob(f"{t}_{tr}_seed*.json")):
                continue
            a, b = load(t, tr), load(t, ba)
            r = compare(a, b)
            r.update({"task": t, "median_treatment": float(np.median(a)), "median_baseline": float(np.median(b)),
                      "params_treatment": int(load(t, tr, "params")[0]), "params_baseline": int(load(t, ba, "params")[0]),
                      "sec_treatment": float(load(t, tr, "train_seconds").mean()), "sec_baseline": float(load(t, ba, "train_seconds").mean()),
                      "diverged": int(load(t, tr, "diverged").sum() + load(t, ba, "diverged").sum())})
            rows.append(r)
        for r, ph in zip(rows, holm(np.array([r["p_raw"] for r in rows]))):
            r["p_holm"] = float(ph)
        out["families"][fam] = rows
        lines += ["", f"### {fam}: `{tr}` vs `{ba}` (test nRMSE, lower is better; ratio = geometric, Holm over {len(rows)}; TOST margin ±10%)", "",
                  "| Task | median nRMSE (treat / mlp) | params (treat / mlp) | ratio treat/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (treat / mlp) |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            verdict = ("treatment better" if r["ratio"] < 1 else "mlp better") if (r["p_holm"] < ALPHA and r["beyond_margin"]) else ("equivalent" if r["equivalent"] else "inconclusive")
            r["verdict"] = verdict
            lines.append(f"| {r['task']} | {r['median_treatment']:.4f} / {r['median_baseline']:.4f} | {r['params_treatment']} / {r['params_baseline']} | "
                         f"{r['ratio']:.2f} [{r['ratio_ci95'][0]:.2f}, {r['ratio_ci95'][1]:.2f}] | {r['cohens_d']:+.2f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {verdict} | "
                         f"{r['sec_treatment']:.1f} / {r['sec_baseline']:.1f} |")
    tune = {}
    for p in (RES / "tune").glob("*_trial*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        tune.setdefault(f"{j['task']}_{j['arm']}", []).append(j["val_nrmse"])
    out["tuning"] = {k: {"best_val": min(v), "median_val": float(np.median(v)), "trials": len(v)} for k, v in sorted(tune.items())}
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.5))
    rows = out["families"][list(FAMILIES)[0]]
    ax.bar([r["task"] for r in rows], [r["ratio"] for r in rows]); ax.axhline(1, color="k", lw=0.8); ax.set_yscale("log")
    ax.set_ylabel("test nRMSE ratio, logmul / mlp")
    fig.tight_layout(); fig.savefig(RES / "ratio.png", dpi=150)


if __name__ == "__main__":
    main()
