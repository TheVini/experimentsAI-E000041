"""POST HOC (written after seeing the result; not pre-registered). Final seed 7 of NARMA-10 uses data seed 107, whose generated sequence overflows
(non-finite targets), so both arms get the 'diverged' score 1.0 for a data reason, not a training one. This script (a) verifies that, (b) repeats the
confirmatory comparison of narma10 without seed 7 (n = 9 per arm; same Welch/TOST rules, no Holm correction because it is a sensitivity check)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import tasks
from analyze import compare, load, TR, BA, RES

bad = []
for s in range(10):
    u, y = tasks.TASKS["narma10"](seed=100 + s)
    if not np.isfinite(y).all() or not np.isfinite(u).all():
        bad.append(s)
lines = [f"Final seeds of narma10 whose generated sequence is non-finite: {bad}"]
keep = [s for s in range(10) if s not in bad]
a = np.array([json.loads((RES / "final" / f"narma10_{TR}_seed{s}.json").read_text(encoding="utf-8"))["test_nrmse"] for s in keep])
b = np.array([json.loads((RES / "final" / f"narma10_{BA}_seed{s}.json").read_text(encoding="utf-8"))["test_nrmse"] for s in keep])
r = compare(a, b)
lines.append(f"narma10 without seeds {bad} (n = {len(keep)} per arm): Muon / AdamW ratio {r['ratio']:.3f} (95% CI [{r['ratio_ci95'][0]:.3f}, {r['ratio_ci95'][1]:.3f}]), "
             f"d {r['cohens_d']:+.2f}, p {r['p_raw']:.4f}, TOST p {r['p_tost']:.4f}, beyond margin: {r['beyond_margin']}")
lines.append(f"medians without those seeds: Muon {np.median(a):.4f}, AdamW {np.median(b):.4f}; max {a.max():.3f} / {b.max():.3f}")
(RES / "sensitivity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
