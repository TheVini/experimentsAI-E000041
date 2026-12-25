"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Per task, log(test nRMSE) of gru_muon minus gru_adamw (ratio = Muon / AdamW; < 1 = Muon better), Welch two-sided, Cohen's d (pooled SD on log), TOST margin ln 1.10.
Confirmatory family: narma10 and lorenz, Holm over 2. Rule: Holm-significant and |ln ratio| >= ln 1.10 -> difference; TOST significant -> equivalent; else inconclusive.
Exploratory (uncorrected): mackey_glass; medians, diverged runs (scored 1.0), seconds per run, tuning summary."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ALPHA = 0.05
MARGIN = math.log(1.10)
CONF = ["narma10", "lorenz"]
EXPL = ["mackey_glass"]
TR, BA = "gru_muon", "gru_adamw"


def load(task, arm, key="test_nrmse"):
    return np.array([json.loads(p.read_text(encoding="utf-8"))[key] for p in sorted((RES / "final").glob(f"{task}_{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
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
    pt = max(stats.t.sf((diff + MARGIN) / se, df), stats.t.cdf((diff - MARGIN) / se, df))
    return {"ratio": math.exp(diff), "ratio_ci95": [math.exp(diff - tc * se), math.exp(diff + tc * se)], "cohens_d": diff / sp, "p_raw": p, "p_tost": pt, "beyond_margin": bool(abs(diff) >= MARGIN)}


def main():
    out = {"cells": {}, "confirmatory": {}, "exploratory": {}, "tuning": {}}
    lines = ["| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Train s / run | Tuning: best val / median val (12 trials), trials with a diverged seed |", "|---|---|---|---|---|---|---|---|"]
    for t in CONF + EXPL:
        for a in (BA, TR):
            x = load(t, a); dv = int(load(t, a, "diverged").sum()); secs = load(t, a, "train_seconds").mean()
            tr = [json.loads(p.read_text(encoding="utf-8")) for p in (RES / "tune").glob(f"{t}_{a}_trial*.json")]
            tu = {"best_val": min(v["val_nrmse"] for v in tr), "median_val": float(np.median([v["val_nrmse"] for v in tr])), "diverged_trials": int(sum(v["diverged"] for v in tr))}
            out["cells"][f"{t}_{a}"] = {"n": len(x), "median": float(np.median(x)), "gmean": float(np.exp(np.log(x).mean())), "diverged": dv, "seconds": float(secs)}
            out["tuning"][f"{t}_{a}"] = tu
            lines.append(f"| {t} | {a} | {len(x)} | {np.median(x):.4f} [{x.min():.4f}, {x.max():.4f}] | {np.exp(np.log(x).mean()):.4f} | {dv} | {secs:.0f} | {tu['best_val']:.4f} / {tu['median_val']:.4f}, {tu['diverged_trials']} |")
    res = {t: compare(load(t, TR), load(t, BA)) for t in CONF + EXPL}
    adj = holm(np.array([res[t]["p_raw"] for t in CONF]))
    lines += ["", f"Muon / AdamW ratio of test nRMSE (geometric mean; < 1 = Muon better; Welch on log nRMSE; Holm over {len(CONF)}; TOST margin ±10%)", "",
              "| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |", "|---|---|---|---|---|---|---|"]
    for t in CONF + EXPL:
        r = res[t]
        if t in CONF:
            r["p_holm"] = float(adj[CONF.index(t)])
            r["verdict"] = "difference" if (r["p_holm"] < ALPHA and r["beyond_margin"]) else ("equivalent" if r["p_tost"] < ALPHA else "inconclusive")
            out["confirmatory"][t] = r
        else:
            out["exploratory"][t] = r
        lines.append(f"| {t}{'' if t in CONF else ' (exploratory)'} | {r['ratio']:.3f} [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}] | {r['cohens_d']:+.2f} | {r['p_raw']:.4f} | "
                     + (f"{r['p_holm']:.4f}" if t in CONF else "-") + f" | {r['p_tost']:.4f} | " + (r["verdict"] if t in CONF else "-") + " |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    (RES / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
