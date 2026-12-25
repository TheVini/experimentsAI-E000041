| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Train s / run | Tuning: best val / median val (12 trials), trials with a diverged seed |
|---|---|---|---|---|---|---|---|
| narma10 | gru_adamw | 10 | 0.0727 [0.0522, 1.0000] | 0.1028 | 1 | 6 | 0.0786 / 0.2949, 0 |
| narma10 | gru_muon | 10 | 0.0559 [0.0397, 1.0000] | 0.0755 | 1 | 10 | 0.0513 / 0.2813, 0 |
| lorenz | gru_adamw | 10 | 0.1497 [0.0405, 0.2189] | 0.1280 | 0 | 6 | 0.1572 / 0.1822, 0 |
| lorenz | gru_muon | 10 | 0.1250 [0.0353, 0.1737] | 0.1028 | 0 | 10 | 0.1576 / 0.1681, 0 |
| mackey_glass | gru_adamw | 10 | 0.0087 [0.0077, 0.0108] | 0.0088 | 0 | 6 | 0.0087 / 0.0190, 0 |
| mackey_glass | gru_muon | 10 | 0.0027 [0.0022, 0.0033] | 0.0027 | 0 | 10 | 0.0025 / 0.0040, 0 |

Muon / AdamW ratio of test nRMSE (geometric mean; < 1 = Muon better; Welch on log nRMSE; Holm over 2; TOST margin ±10%)

| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| narma10 | 0.734 [0.302, 1.784] | -0.33 | 0.4743 | 0.7255 | 0.6902 | inconclusive |
| lorenz | 0.803 [0.490, 1.316] | -0.42 | 0.3628 | 0.7255 | 0.6981 | inconclusive |
| mackey_glass (exploratory) | 0.309 [0.277, 0.344] | -10.18 | 0.0000 | - | 1.0000 | - |
