# E000041 — Muon against AdamW for a GRU on NARMA-10 and Lorenz sequence prediction

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000041 |
| Techniques | Muon optimizer, AdamW, GRU, NARMA-10, Lorenz-63, independent tuning draws, equivalence testing (TOST) |
| References | [1], [2], [3], [4] |
| Pros / cons | + Pre-registered, equal-budget comparison (12 independent trials of 3 tuning seeds per arm and task, 10 final seeds each on a newly generated sequence): on the exploratory Mackey-Glass task Muon gives a 3.2 times lower test nRMSE (ratio 0.309, CI [0.277, 0.344]; medians 0.0027 against 0.0087), every Muon seed better than every AdamW seed; On both confirmatory tasks the point estimates and the medians favour Muon (NARMA-10 median 0.0559 against 0.0727; Lorenz 0.1250 against 0.1497), and the tuned Muon configurations reach lower best validation nRMSE on NARMA-10 (0.0513 against 0.0786) and Mackey-Glass; The experiment exposes that the NARMA-10 final seed 7 sequence overflows (non-finite targets), a flaw that affects every experiment using this generator with data seeds 100 to 109 (the post hoc script `scripts/sensitivity_data_artifact.py` shows it) / − Both confirmatory comparisons are inconclusive: the intervals [0.302, 1.784] and [0.490, 1.316] are wide, so a Muon effect of +-10% to +-30% cannot be excluded or confirmed with 10 seeds; The NARMA-10 results contain one run per arm scored 1.0 because the generated sequence is non-finite, which widens the intervals; the sensitivity analysis without that seed (post hoc) is still inconclusive (ratio 0.710, CI [0.457, 1.101]); Muon has one more tuned hyperparameter (`lr_muon`) than AdamW, which favours Muon, and the AdamW best learning rates on Lorenz (0.021) and Mackey-Glass (0.029) are near the top of the range (0.03); one 64-unit GRU, three synthetic tasks, no real data, no LSTM |
| Potential benefits | Gives a first measurement of Muon on GRU gate matrices: no demonstrated advantage on NARMA-10 or Lorenz at this scale, a large one on Mackey-Glass, and a data-generation bug to avoid in future NARMA experiments |
| Processing time | 00:41:14 |
| Conclusion | H1 is not supported: both confirmatory comparisons are inconclusive. The Muon / AdamW ratio of test nRMSE is 0.734 on NARMA-10 (95% CI [0.302, 1.784], Cohen's d -0.33, Holm p = 0.73) and 0.803 on Lorenz-63 (CI [0.490, 1.316], d -0.42, Holm p = 0.73): the point estimates favour Muon but the intervals include 1 and the TOST equivalence test is not met (p = 0.69 and 0.70). One of the 10 NARMA-10 final runs per arm is scored 1.0 (non-finite): the sequence generated for final seed 7 overflows, so it is a data artefact, not a training divergence; without it the NARMA-10 ratio is 0.710 (CI [0.457, 1.101], p = 0.11, post hoc), still inconclusive. Exploratory (uncorrected): on Mackey-Glass Muon cuts the test nRMSE to 0.309 of AdamW's (CI [0.277, 0.344], d -10.2; medians 0.0027 against 0.0087). All numbers are for one 64-unit GRU on three synthetic tasks with 10 seeds, each on its own generated sequence. |
| Concluded on | 2026-12-25 |
| Fields that may benefit | optimization, recurrent networks |
| Relevance at conclusion | 2.15 |
| Relevance at last commit | 2.15 |
| DOI (Zenodo) | [10.5281/zenodo.25643970](https://doi.org/10.5281/zenodo.25643970) (all versions); v1.0.0: [10.5281/zenodo.25643971](https://doi.org/10.5281/zenodo.25643971) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000041](https://huggingface.co/datasets/Vigomba/experimentsAI-E000041) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.15 · ERS at last commit: 2.15 · Total processing time: 00:41:14 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; three groups ran in parallel, so the wall time was about 14 min) · New experiment (queue of 2026-12-25) · Plan pre-registered by commit `4c484a9` (pushed to `origin/exp/E000041` before the first tuning run).

## 1. Intention and hypothesis

Muon orthogonalizes the update of 2-D weight matrices and has been studied for transformers and LLMs; the 2026 literature we searched reports no consistent advantage over a tuned AdamW (2602.04669, 2509.02046) and no study on gated recurrent networks. A GRU stores its input and recurrent weights as two stacked matrices (three gates each), and orthogonal recurrent weights are a long-standing idea for stability (Neumann-Cayley orthogonal GRU, 2208.06496), so an orthogonalizing optimizer is plausibly useful here. E000018-r2 provides the benchmark (GRU against reservoirs on synthetic tasks) and E000011 and E000031 provide the Muon setup.

- **Arms (2):** `gru_adamw` (GRU with 64 hidden units, linear head, AdamW on all parameters; baseline) and `gru_muon` (same GRU; Muon on `weight_ih_l0` (192 × d_in) and `weight_hh_l0` (192 × 64), each as one matrix with the three gate blocks stacked; AdamW on biases and head; treatment).
- **Tasks:** `narma10` and `lorenz` (confirmatory, as in the queue) and `mackey_glass` (exploratory), generated as in E000018-r2: 10 000 steps, train/validation/test = 5 000 / 2 000 / 3 000, inputs standardized by train statistics.
- **Primary metric:** test nRMSE (RMSE over the standard deviation of the test target) at the end of 1 500 steps; 10 final seeds, each on a **newly generated sequence** (data seed 100 + seed; the GRU seed varies the initialization and the training windows).
- **Confirmatory family (Holm over 2, two-sided Welch on log nRMSE, TOST margin ±10% on the ratio):** `gru_muon` / `gru_adamw` on `narma10` and on `lorenz`. Rule: Holm-significant and |ln ratio| ≥ ln 1.10 → difference; TOST significant → equivalent; otherwise inconclusive.
- **H1:** the Muon / AdamW ratio differs from 1 by at least 10% on at least one task. **H0:** both ratios are equivalent within ±10%. Two-sided; the queue's wording (Muon improves) is the direction we expect, not the hypothesis.
- **Divergence is an outcome (defined before the run):** a run whose validation or test nRMSE is non-finite is "diverged" and scored 1.0 (the nRMSE of predicting the mean), as in E000018-r2; divergences are counted per arm and task, and tuning trials with a diverged seed are counted too.
- **Exploratory (no correction):** `mackey_glass`; medians and ranges; diverged runs; seconds per run; tuning summaries.
- **Expectation written before the run:** Muon matches AdamW (equivalent) on the two tasks, as in E000031 for heads that already train well; a GRU is trained well by AdamW; a gain is possible on NARMA-10, where E000018-r2 found the GRU hard to train (3 of the 120 final runs diverged, one per arm).
- **Source of the question / literature (two real searches, 2026-12-25):** no study of Muon on GRU or LSTM gates or on sequence prediction was found; Muon results are for transformers; a controlled 2026 study finds Muon not consistently better than Adam (2602.04669) and matrix-based optimizers gain about 1.3× after tuning for models below 520 M parameters (2509.02046); orthogonal GRU weights are studied as a parametrization (2208.06496).

## 2. Methodology

### 2.1 Tasks
As in E000018-r2 (synthetic, generated deterministically, no download): `narma10` (10th-order NARMA, input u ~ U[0, 0.5]); `lorenz` (Lorenz-63, RK4 dt 0.01 sampled every 0.05, input x, y, z, target x(t + 16 steps)); `mackey_glass` (τ = 17, target x(t + 40)). Tuning uses the fixed sequence of E000018 (generator seeds 1–4); each final seed uses a newly generated sequence, so the final intervals describe variation over initialization, training windows and sequences of the same process.

### 2.2 Training and tuning (fixed before the first run, `configs/search_space.yaml`)
AdamW on all parameters of `gru_adamw`; for `gru_muon`, Muon (Newton–Schulz, 5 steps, momentum 0.95, Nesterov, decoupled weight decay, the implementation of E000031) on the two stacked-gate matrices and AdamW on biases and the head; cosine schedule on both, 1 500 steps, batch 32 windows of 100 steps (the first 20 not in the loss), gradient clipping applied before both optimizers. **Tuning:** 12 random-search trials per (task, arm) with **independent draws** (own random stream); each trial run with **3 tuning seeds** (1000–1002, initialization) on the tuning sequence, scored by the mean validation nRMSE, as long as the final run; winner = lowest score. `gru_adamw` tunes 3 hyperparameters (lr in [1e-3, 3e-2], weight decay in [1e-6, 0.1], clip norm in [0.1, 10]); `gru_muon` tunes those 3 plus `lr_muon` in [2e-3, 0.1] (4; flagged asymmetry, the same as E000031).

### 2.3 Statistics
Log nRMSE per task, Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 2 confirmatory tasks, TOST margin ±ln 1.10 (as E000018-r2).

### 2.4 Reproduce
```bash
cd experiments/E000041-muon-gru
uv sync --frozen && bash scripts/reproduce.sh
```
No download.

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. Not bit-deterministic. Seconds per run are indicative (parallel groups).

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan. The run was not interrupted. Diverged = non-finite validation or test nRMSE, scored 1.0 as pre-registered; see 3.3 for the one such case per arm on NARMA-10. Seconds per run (three groups shared the GPU) were not an outcome.

### 3.1 Test nRMSE by task and arm

| Task | Arm | n | test nRMSE median [min, max] | geometric mean | Diverged | Train s / run | Tuning: best val / median val (12 trials), trials with a diverged seed |
|---|---|---|---|---|---|---|---|
| narma10 | gru_adamw | 10 | 0.0727 [0.0522, 1.0000] | 0.1028 | 1 | 6 | 0.0786 / 0.2949, 0 |
| narma10 | gru_muon | 10 | 0.0559 [0.0397, 1.0000] | 0.0755 | 1 | 10 | 0.0513 / 0.2813, 0 |
| lorenz | gru_adamw | 10 | 0.1497 [0.0405, 0.2189] | 0.1280 | 0 | 6 | 0.1572 / 0.1822, 0 |
| lorenz | gru_muon | 10 | 0.1250 [0.0353, 0.1737] | 0.1028 | 0 | 10 | 0.1576 / 0.1681, 0 |
| mackey_glass | gru_adamw | 10 | 0.0087 [0.0077, 0.0108] | 0.0088 | 0 | 6 | 0.0087 / 0.0190, 0 |
| mackey_glass | gru_muon | 10 | 0.0027 [0.0022, 0.0033] | 0.0027 | 0 | 10 | 0.0025 / 0.0040, 0 |

### 3.2 Muon against AdamW

Muon / AdamW ratio of test nRMSE (geometric mean; < 1 = Muon better; Welch on log nRMSE; Holm over 2; TOST margin ±10%)

| Task | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|---|
| narma10 | 0.734 [0.302, 1.784] | -0.33 | 0.4743 | 0.7255 | 0.6902 | inconclusive |
| lorenz | 0.803 [0.490, 1.316] | -0.42 | 0.3628 | 0.7255 | 0.6981 | inconclusive |
| mackey_glass (exploratory) | 0.309 [0.277, 0.344] | -10.18 | 0.0000 | - | 1.0000 | - |

**Reading by the pre-registered rule** (Holm-significant and |ln ratio| ≥ ln 1.10: difference; TOST significant: equivalent; otherwise inconclusive): **NARMA-10: inconclusive; Lorenz-63: inconclusive.** H1 is not supported. The expectation written before the run (Muon equivalent to AdamW, with a possible gain on NARMA-10) is not confirmed either way: equivalence is not shown, and the NARMA-10 point estimate (ratio 0.734) is in the expected direction but its interval spans 0.30 to 1.78.

### 3.3 The NARMA-10 "diverged" run is a data artefact (post hoc)

In both arms one NARMA-10 final run (seed 7) has test nRMSE 1.0. The sequence generated for that seed (data seed 107) overflows to non-finite values (an unstable NARMA-10 realization), so both arms are scored 1.0 for the same data reason, not because of training. `scripts/sensitivity_data_artifact.py` (written after seeing this; not pre-registered) verifies it and repeats the NARMA-10 comparison without that seed:

```
Final seeds of narma10 whose generated sequence is non-finite: [7]
narma10 without seeds [7] (n = 9 per arm): Muon / AdamW ratio 0.710 (95% CI [0.457, 1.101]), d -0.81, p 0.1140, TOST p 0.8793, beyond margin: True
medians without those seeds: Muon 0.0537, AdamW 0.0715; max 0.088 / 0.296
```

Without the artefact seed the ratio is 0.710 with an interval that just reaches 1 (upper bound 1.101), the TOST test is not met, and the verdict is again inconclusive. (The version-2 revision of E000018 used the same generator and the same data seeds, so its NARMA-10 "diverged" runs, one per arm, probably have the same cause; that experiment is not changed here.)

#### Exploratory and unexpected findings
- **Mackey-Glass (exploratory, uncorrected):** Muon reaches a test nRMSE of 0.0027 against 0.0087 for AdamW (ratio 0.309, CI [0.277, 0.344], d -10.2); every Muon seed is better than every AdamW seed. Mackey-Glass is the easiest of the three tasks (both arms below 0.011), and Muon was also better at tuning (best validation 0.0025 against 0.0087).
- On Lorenz the Muon median is 0.1250 against 0.1497 and the Muon range [0.035, 0.174] against [0.041, 0.219]; with 10 seeds the interval stays wide (ratio 0.803, CI [0.490, 1.316]).
- The AdamW arm on NARMA-10 has one poor seed (seed 0, nRMSE 0.296, the next worst 0.096); the Muon arm has none (maximum 0.088 outside the artefact seed). This explains part of the wide intervals; it is not a significant difference.
- The best AdamW learning rates on Lorenz (0.021) and Mackey-Glass (0.029) are near the top of the range (0.03), and the best Muon `lr_muon` on Mackey-Glass (0.033) is in the upper half of its range, and the AdamW arm may be under-tuned for these two tasks.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization, the training windows and the generated sequence (a new sequence per seed), so there is no fixed data split; the intervals describe variation over sequences of three synthetic processes, not over real data.
- **Tuning.** 12 trials per (task, arm) with independent draws, each trial scored on 3 tuning seeds, as long as the final run; the Muon arm has one more hyperparameter (`lr_muon`) than the AdamW arm, which favours Muon; a winner at the edge of a range is reported. Tuning uses one fixed sequence per task, so a configuration can overfit that sequence.
- **Compute.** Equal steps and batch; Muon adds an orthogonalization of two matrices per step and is slower per step; no compute matching is claimed.
- **Fixed settings.** GRU size (64), window (100), steps (1 500), the choice of which tensors Muon updates (the two stacked-gate matrices as single matrices), momentum and Newton–Schulz steps are fixed, not tuned; orthogonalizing the three gate blocks separately would be a different treatment.
- **Power.** A 10% margin on nRMSE against a seed-to-seed spread that included diverged runs in E000018-r2 (3 of 120) can make the verdict inconclusive; diverged runs enter at nRMSE 1.0 and widen the intervals.
- **Multiple comparisons.** Holm over the 2 confirmatory tasks; `mackey_glass` is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Three synthetic tasks, one GRU size, one recurrent cell; no LSTM, no real data, no longer sequences.
- **Results-time caveats.** The NARMA-10 comparison includes a run whose sequence overflows (scored 1.0 in both arms) and one outlying AdamW seed; the intervals are too wide to separate effects of 10% to 30%. The Muon arm tunes one more hyperparameter than the AdamW arm, which favours Muon; the AdamW arm's best learning rates on two tasks are near the top of the range.

### 3.5 Findings registered
- **F-143 (null):** both confirmatory comparisons (NARMA-10 ratio 0.734, Lorenz 0.803) are inconclusive.
- **F-144 (positive, exploratory):** on Mackey-Glass Muon gives 0.309 of AdamW's test nRMSE.
- **F-145 (negative):** the NARMA-10 generator overflows for data seed 107; the 'diverged' run is a data artefact.

## 4. Paper draft

**Abstract.** Muon orthogonalizes the update of weight matrices and has been studied for transformers; we found no study on gated recurrent networks. We train a 64-unit GRU with Muon on its two stacked gate matrices (AdamW on the rest) or with AdamW only, on NARMA-10, Lorenz-63 and Mackey-Glass prediction (12 independent tuning trials of 3 seeds per arm and task; 10 final seeds, each on a newly generated sequence). The confirmatory comparisons are inconclusive: the Muon / AdamW ratio of test nRMSE is 0.734 on NARMA-10 (95% CI [0.302, 1.784]) and 0.803 on Lorenz (CI [0.490, 1.316]). On Mackey-Glass (exploratory) Muon reaches 0.309 of AdamW's error (CI [0.277, 0.344]). One NARMA-10 sequence overflows and is scored 1.0 in both arms. The study is limited to one GRU size and three synthetic tasks.

**Discussion.** A GRU stores its input and recurrent weights as stacked gate matrices, and orthogonalizing the update of those two matrices did not give a demonstrable advantage on NARMA-10 or Lorenz-63 at this scale: the point estimates favour Muon by 20 to 27% but the 95% intervals include no effect, and equivalence within 10% is not shown either. The task where Muon clearly wins, Mackey-Glass (error reduced to a third), is exploratory in this plan and is an easier, smoother prediction task, so it should be confirmed before it is relied on. The experiment also shows that a NARMA-10 sequence can overflow and be scored as a divergence for both arms, so the diverged count of this task must be read with the data seed in view. Limits: one GRU size, one window length, three synthetic tasks, one more tuned hyperparameter for Muon, 10 seeds.

**Conclusion.** Muon on GRU gate matrices is not shown better or equivalent to AdamW on NARMA-10 and Lorenz-63; it is much better on Mackey-Glass (exploratory).

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors (N: "combination not found in a documented literature search" = 3, here a small synthetic setting scored 2.5; E: anchor 2 is |d| < 0.2 or p >= 0.05, the confirmatory comparisons are inconclusive, scored 2.0; A: "no measurable practical gain" = 0 and "gain only in a narrow toy setting" = 1, scored 1.0; C: "central topic" for Muon scored 3.0). Hand computation: 0.25·2.5 + 0.25·2.0 + 0.15·3.0 + 0.10·1.25 + 0.15·1.0 + 0.10·3.0 = 0.625 + 0.500 + 0.450 + 0.125 + 0.150 + 0.300 = 2.150. ERS = **2.15** (N 2.5, E 2.0, R 3.0, TRL 3 -> T 1.25, A 1.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | Muon has been studied for transformers and LLMs and a 2026 controlled study finds it not consistently better than Adam (2602.04669), but the two 2026-12-25 searches (snippet-level) found no study of Muon on GRU or LSTM gate matrices or on sequence prediction: a combination not found, in a small synthetic setting. |
| E evidence | 2.0 | 10 seeds per arm, 12 independent tuning trials of 3 seeds per arm and task; both confirmatory comparisons are inconclusive (ratios 0.734 and 0.803, d -0.33 and -0.42, Holm p = 0.73, equivalence not shown), which is the weakest evidence tier; the exploratory Mackey-Glass ratio 0.309 (d -10.2) is not corrected and is not part of the confirmatory family. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first tuning run (commit 4c484a9); one-command script; no download (synthetic data); 0.69 h of summed run time (about 14 min wall) on one consumer GPU, three parallel groups; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on synthetic tasks with a 64-unit GRU; no application. |
| A applicability | 1.0 | Practical gain: not shown on the confirmatory tasks; the exploratory Mackey-Glass gain (3.2 times lower error) is a narrow synthetic setting and is not usable as a recommendation yet. |
| C timeliness | 3.0 | Muon and matrix-aware optimizers are a central topic (many 2025-2026 papers in the searches); recurrent networks are less so. |

Search queries: "Muon optimizer recurrent neural network GRU LSTM orthogonalized update gates sequence prediction"; "GRU NARMA-10 Lorenz prediction optimizer comparison AdamW versus orthogonal optimizers recurrent weight matrices".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000030 | 1.5 | 4.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| E000031 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.5 | 2.45 |
| E000032 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000033 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.50 |
| E000035 | 2.5 | 3.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.40 |
| **E000041 (this)** | 2.5 | 2.0 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |

- WARN: R: sentence identical to E000031: "no clean-clone run and no third-party reproduction...."  [+3 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Delving into Muon and Beyond: Deep Analysis and Extensions (arXiv:2602.04669).
2. Fantastic Pretraining Optimizers and Where to Find Them (arXiv:2509.02046).
3. Orthogonal Gated Recurrent Unit with Neumann-Cayley Transformation (arXiv:2208.06496).
4. E000011, E000018-r2 and E000031 (this repository), parents.
