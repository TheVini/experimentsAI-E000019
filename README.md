# E000019-r2 — Logarithmic-domain multiplicative layers vs dense layers on tabular and scientific regression, revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000019 |
| Techniques | product units, log-domain layers, multiplicative neurons |
| References | [1], [2], [3], [4] |
| Pros / cons | + Replicates v1: a log-domain first layer lowers nRMSE by 22-48% on four closed-form multiplicative tasks (ratios 0.52-0.78, Holm p <= 0.026); The mixed dense + log-domain layer is even better on the formulas (ratios 0.32-0.46); Holds on new data for every seed and independent tuning draws, with +20 parameters only / − No gain on California Housing (ratio 1.00) and 35% worse on the small Diabetes set (1.35; the mixed layer inconclusive, 1.36); About 1.7-2.2 times slower per run in eager PyTorch (17 s vs 8 s on the formulas, GPU shared with other jobs); Formula tasks are favourable to a product unit by construction; the gain does not show a general benefit |
| Potential benefits | Confirms a better inductive bias for scientific regression with multiplicative structure, at the cost of speed and with no benefit on generic tabular data |
| Processing time | 03:17:01 |
| Conclusion | With independent tuning draws, three tuning seeds and new data for every final seed (six regression tasks, networks of about 4.5k parameters, full-batch AdamW, 1 500 steps), version 1 is replicated: 6 of 6 verdicts of the primary family agree. A log-domain first layer (`logmul`) lowers test nRMSE by 22-48% on the four closed-form multiplicative formulas (ratios 0.52-0.78), is equivalent to the MLP on California Housing (1.00) and is 35% worse on Diabetes (1.35); the mixed dense + log-domain layer (`logmix`) is stronger on the formulas (0.32-0.46) |
| Concluded on | 2026-12-23 |
| Fields that may benefit | neural network architecture, scientific regression |
| Relevance at conclusion | 2.13N 1 · E 3 · R 3 · T 1.25 · A 2 · C 2.5 |
| Relevance at last commit | 2.13N 1 · E 3 · R 3 · T 1.25 · A 2 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25579586](https://doi.org/10.5281/zenodo.25579586) (all versions); v1.0.1: [10.5281/zenodo.25701648](https://doi.org/10.5281/zenodo.25701648); v1.0.0: [10.5281/zenodo.25579587](https://doi.org/10.5281/zenodo.25579587) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000019](https://huggingface.co/datasets/Vigomba/experimentsAI-E000019) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000019-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

> **ERS re-scored on 2026-12-27:** ERS at conclusion 2.25 to 2.13 (E 3.5 to 3.0). Results, code and data are unchanged; only the relevance score was revised after a review of identical score vectors (see section 5 and `experiment.yaml`, `rescored_on`). The six components (N novelty, E evidence, R reproducibility, T readiness, A applicability, C timeliness) are shown under each ERS in the tables.

Status: **concluded** · Concluded on: 2026-12-23 · ERS at conclusion: 2.13 · ERS at last commit: 2.13 · Total processing time: 03:17:01 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000019, whose results stay unchanged as version 1 · Plan pre-registered by commit `72b78f2` (pushed to `origin/exp/E000019-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000019) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that three of the four formulas are favorable to a product unit by construction, that there is one data split per task with the 10 seeds varying only the initialization, and that tuning used one seed with draws shared across arms. This revision keeps the question, the six tasks, the three arms and the hypotheses, and changes the protocol: **independent** draws per (task, arm), **3 tuning seeds** per trial (score = mean validation nRMSE) and **new data for every final seed** (new samples of the formulas, a new split of the two real datasets, data seed = 100 + seed). The bias toward multiplicative formulas is unchanged and stated; E000027 tests the structure question on a designed set.

**Replication criterion (decided now):** version 1 is *replicated* if the verdict (difference / equivalent / inconclusive, direction) of the primary family (`logmul` vs `mlp`) agrees with v1 on at least 5 of the 6 tasks (v1: `logmul` 0.38-0.68x nRMSE on the closed-form multiplicative tasks, equivalent on California, worse on Diabetes), and *not replicated* otherwise. The secondary family is reported the same way and does not enter the criterion.

## 1. Intention and hypothesis

A product unit computes Π pᵢ^{wᵢ} = exp(Σ wᵢ log pᵢ): a dense map in the log domain followed by an exponential. It can represent multiplications and powers (Coulomb's law, relativistic momentum) with one unit, but is hard to train and needs positive inputs [1, 2]. We ask whether replacing the first hidden layer of a small MLP by log-domain multiplicative units helps on regression tasks, at equal parameter count and equal tuning budget.

- **H1 (two confirmatory families of 6 tasks each, Holm within a family):** per task, the geometric-mean ratio of test nRMSE between (primary) `logmul` and `mlp`, and (secondary) `logmix` and `mlp`, differs from 1 by at least **10%** (two-sided).
- **H0 (equivalence version):** a ratio outside [0.909, 1.10] is rejected only if TOST at α = 0.05 (margin ±ln 1.10 on the log ratio) shows equivalence; otherwise "inconclusive".
- **Exploratory (not corrected):** seconds per run; tuning medians; selected hyperparameters.
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000019-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Tasks (identical to E000012)
Two real datasets: California Housing (20 640 rows, 8 features; scikit-learn download of about 1.9 MB, reused from E000012's local copy) and Diabetes (442 rows, 10 features; bundled with scikit-learn); and four closed-form physics formulas with 5 000 / 1 000 / 5 000 train / validation / test points: `gauss` (Gaussian density, 2 inputs), `relmom` (relativistic momentum m·v/√(1−v²), 2 inputs), `coulomb` (q₁q₂/r², 3 inputs) and `planck` (ω³/(e^{ω/T}−1), 2 inputs). Physics inputs are scaled to [−1, 1]; tabular features are standardized with train statistics; targets are standardized with train statistics. **Stated bias:** three of the four formula tasks are products or quotients of powers, the natural case for product units; this selection was inherited from E000012, not chosen for this experiment, and its effect is reported with the tabular tasks separated.

### 2.2 Arms (first hidden layer is the only difference)
| Arm | Network | Parameters (d = input size) |
|---|---|---|
| `mlp` | Dense(d,64)+SiLU → Dense(64,64)+SiLU → Linear(64,1) | ≈ 4.4-4.9k |
| `logmul` | LogMul(d,64) → Dense(64,64)+SiLU → Linear(64,1) | `mlp` + 2d (≤ +20) |
| `logmix` | [Dense(d,32)+SiLU ‖ LogMul(d,32)] → Dense(64,64)+SiLU → Linear(64,1) | `mlp` + 2d |

`LogMul(d_in, d_out)`: p_i = softplus(a_i x_i + c_i) + 10⁻³ (learned, strictly positive reparametrization of each input; a_i = 1, c_i = 0 at initialization), h_j = exp(clamp(Σ_i w_ji log p_i + b_j, −6, 6)), then a non-affine BatchNorm1d on the 64 (or 32) outputs. Initialization std of w: init-multiplier/√d_in.

### 2.3 Training and tuning
Full-batch AdamW, 1 500 steps, cosine schedule, fp32. **12 random-search trials per (task, arm) with independent draws** (own random stream per task and arm; v1 shared trial *i* across arms): lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.01], init multiplier log-U[0.1, 3]; each trial trained with 3 tuning seeds (1000, 1001, 1002) on the tuning data and scored by the mean validation nRMSE; selection by that score. Final runs: seeds 0-9 with the best configuration per (task, arm), each final seed on its own newly drawn data (formulas) or train/validation/test split (real datasets), data seed = 100 + seed; tuning data seed 777. Diverged runs are scored at nRMSE 10 and counted.

### 2.4 Metrics
**Primary (one per task):** test nRMSE = RMSE / std of the train-standardized target after the last step. **Secondary:** seconds per run, parameter counts, diverged runs.

### 2.5 Statistics
Analysis on log nRMSE per task: Welch two-sided, 95% CI of the geometric ratio, Cohen's d (pooled SD of the logs), Holm within each family of 6 task comparisons, TOST margin ±ln 1.10. Rule fixed in advance: Holm-significant and |ln ratio| ≥ ln 1.10 → difference; TOST significant → equivalent; neither → inconclusive. Every run is in `logs/runs.jsonl`; no run is discarded.

### 2.6 Reproduce
```bash
cd experiments/E000019-r2-log-domain-layers
uv sync --frozen && bash scripts/reproduce.sh
```
California Housing (about 1.9 MB) is downloaded on first use if `data/` is absent.

### 2.7 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). Test nRMSE (lower is better), 10 seeds per (task, arm), each final seed on its own new data (new samples of the formulas, a new split of the real datasets), 12 independent tuning trials per (task, arm) with 3 tuning seeds; no diverged runs.

### 3.1 Main result

Primary family, `logmul` (log-domain first layer) vs `mlp` (ratio of geometric-mean test nRMSE, Holm over 6, TOST margin +-10%), with the version 1 result:

| Task | median nRMSE (`logmul` / `mlp`) | r2 ratio (95% CI) | d (log) | p (Holm) | p (TOST) | r2 verdict | v1 ratio | v1 verdict | agrees |
|---|---|---|---|---|---|---|---|---|---|
| california | 0.4548 / 0.4591 | 1.00 [0.98, 1.02] | -0.05 | 0.9095 | < 0.0001 | equivalent | 0.99 | equivalent | yes |
| diabetes | 1.6044 / 1.2079 | 1.35 [1.16, 1.57] | +1.95 | 0.0037 | 0.9935 | MLP better | 1.24 | MLP better | yes |
| gauss | 0.0111 / 0.0178 | 0.62 [0.56, 0.69] | -4.20 | < 0.0001 | 1.0000 | `logmul` better | 0.46 | `logmul` better | yes |
| relmom | 0.0064 / 0.0111 | 0.52 [0.42, 0.65] | -2.84 | 0.0001 | 1.0000 | `logmul` better | 0.62 | `logmul` better | yes |
| coulomb | 0.0061 / 0.0082 | 0.78 [0.65, 0.94] | -1.25 | 0.0260 | 0.9465 | `logmul` better | 0.64 | `logmul` better | yes |
| planck | 0.0030 / 0.0046 | 0.63 [0.51, 0.77] | -2.12 | 0.0007 | 0.9993 | `logmul` better | 0.68 | `logmul` better | yes |

Secondary family, `logmix` (half dense, half log-domain) vs `mlp`:

| Task | median nRMSE (`logmix` / `mlp`) | r2 ratio (95% CI) | d (log) | p (Holm) | p (TOST) | r2 verdict | v1 ratio | v1 verdict | agrees |
|---|---|---|---|---|---|---|---|---|---|
| california | 0.4545 / 0.4591 | 1.00 [0.98, 1.02] | +0.06 | 0.8864 | < 0.0001 | equivalent | 1.00 | equivalent | yes |
| diabetes | 1.3725 / 1.2079 | 1.36 [0.99, 1.87] | +0.97 | 0.1124 | 0.9173 | inconclusive | 1.28 | MLP better | no |
| gauss | 0.0089 / 0.0178 | 0.46 [0.38, 0.55] | -4.07 | < 0.0001 | 1.0000 | `logmix` better | 0.42 | `logmix` better | yes |
| relmom | 0.0036 / 0.0111 | 0.32 [0.27, 0.37] | -6.62 | < 0.0001 | 1.0000 | `logmix` better | 0.38 | `logmix` better | yes |
| coulomb | 0.0036 / 0.0082 | 0.45 [0.40, 0.52] | -5.35 | < 0.0001 | 1.0000 | `logmix` better | 0.52 | `logmix` better | yes |
| planck | 0.0022 / 0.0046 | 0.46 [0.39, 0.54] | -4.58 | < 0.0001 | 1.0000 | `logmix` better | 0.61 | `logmix` better | yes |

**Replicated** by the pre-registered criterion (at least 5 of 6 primary verdicts must agree): 6 of 6 agree, and 5 of 6 in the secondary family. The effects keep their direction; the pure log-domain gain on coulomb shrinks from 0.64 to 0.78, and the mixed layer's Diabetes loss is no longer significant after Holm.

### 3.2 Exploratory (uncorrected, labelled as such)
- **Mixed vs pure layer:** under the stricter protocol the mixed layer is clearly the stronger arm on the formulas (0.32-0.46 against 0.52-0.78), a larger gap than in v1.
- **Tuning (validation nRMSE, 12 trials, mean over 3 tuning seeds; best / median):** `logmul` was more fragile than `mlp` on gauss (0.0093 / 0.0591 vs 0.0168 / 0.0296) and equal or better elsewhere (coulomb 0.0073 / 0.0147 vs 0.0095 / 0.0146; planck 0.0035 / 0.0056 vs 0.0055 / 0.0115); `logmix` had the best score on every task.
- **Diabetes:** every arm has median test nRMSE above 1 (MLP 1.21, `logmul` 1.60, `logmix` 1.37), worse than predicting the mean, so the verdict says little beyond "no benefit on a tiny real dataset".
- **Time:** about 17 s per `logmul` run and 14 s per `logmix` run against 8 s for `mlp` on the formulas, on a GPU shared with other jobs (v1: 3.0-3.5 s vs 2.0-2.2 s); the ratio, 1.7-2.2, is what carries over.

### 3.3 Negative and unexpected findings
- The mixed layer's loss on Diabetes in v1 (1.28, Holm significant) is no longer shown (1.36, CI [0.99, 1.87]), although the point estimate barely moved: the interval widened with new splits.
- The coulomb gain of the pure log-domain layer shrank (ratio 0.64 to 0.78) once the data change per seed.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** Each final seed varies the initialization and the data (new samples of the formulas and a new split of the two real datasets), so the intervals reflect both; the formulas are noise-free, closed-form and chosen by the author, so the result does not generalize to noisy or other real tasks. The tuning seeds vary the initialization only, on one tuning dataset (seed 777).
- **Tuning.** 12 independent draws per (task, arm) with 3 tuning seeds each: independent draws mean arms can land at different tuning quality by chance, which adds variance to between-arm ratios; hyperparameters are tuned on the tuning data, not on each final dataset.
- **Scope.** Networks of about 4.5k parameters, full-batch AdamW with a cosine schedule and 1 500 steps; conclusions apply to this setting only, not to larger networks, other optimizers or other tasks.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.

### 3.5 Findings registered
- **F-087 (positive):** the log-domain first layer lowers test nRMSE on four closed-form multiplicative regressions (0.62, 0.52, 0.78, 0.63); replicates F-048.
- **F-088 (null):** equivalent on California Housing (1.00), worse on Diabetes (1.35); the mixed layer's Diabetes loss is inconclusive (1.36, Holm p = 0.11); replicates F-049 with that exception.
- **F-089 (positive):** the mixed dense + log-domain layer is stronger than the pure log-domain layer on the formulas (0.32-0.46 against 0.52-0.78).

## 4. Paper draft

**Abstract.** Version 1 found that a log-domain multiplicative first layer lowers test nRMSE on closed-form multiplicative regressions, with no gain on California Housing and a loss on Diabetes. With independent tuning draws, three tuning seeds and new data for every seed, all six primary verdicts agree: ratios 0.62, 0.52, 0.78 and 0.63 on gauss, relmom, coulomb and planck, 1.00 on California Housing and 1.35 on Diabetes; the mixed layer reaches 0.32-0.46 on the formulas. Version 1 is replicated.

**Discussion.** The advantage tracks the structure of the target: it is large where the target is a product or quotient of powers (or an exponential of a quadratic), absent on a large real dataset and negative on a very small one. The same pattern under a stricter protocol, with new data per seed, rules out that it came from one dataset draw or from lucky tuning. The formulas were chosen as favourable cases, so this confirms an inductive bias, not a general improvement.

**Conclusion.** Use a log-domain (preferably mixed dense + log-domain) first layer when the target is believed to be multiplicative; do not expect a gain on generic tabular regression, and expect about twice the run time in eager PyTorch.

## 5. Relevance score

Both dates: 2026-12-23. ERS = **2.13** (N 1.0, E 3.0, R 3.0, TRL 3 -> T 1.25, A 2.0, C 2.5). Re-scored on 2026-12-27 (was 2.25): E evidence 3.5 to 3.0.

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.0 | Product units and log-domain multiplicative layers are an active line: product-unit residual networks for scientific regression (arXiv:2606.06861) and neural multiplication units (Madsen and Johansen 2020, arXiv:2001.05016) already study multiplicative inductive biases; the searches of 2026-12-23 (snippet-level) found no replication with new data per seed and independent tuning, absence not proven. This is also a revision of our own E000019. |
| E evidence | 3.0 | 10 seeds per arm and task, each on new data, 12 independent trials with 3 tuning seeds, two families of 6 comparisons with Holm and TOST. Four formula tasks show large effects (ratios 0.52-0.78, CIs below 1) and the verdicts match v1 on 6 of 6 tasks, but the formulas are favourable to a product unit by construction, the two real datasets show no gain, and the tasks are small regressions with one architecture. Re-scored on 2026-12-27 from 3.5 to 3.0: the justification states that the formulas are favourable to a product unit and there is no benefit on generic tabular data, so the evidence does not exceed the full-protocol level of 3. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit 72b78f2), formulas generated from seeds, California Housing from scikit-learn, about 3.3 h on one consumer GPU shared with other jobs; not run from a clean clone, not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept. |
| A applicability | 2.0 | Guidance limited to regression problems known to be multiplicative; no benefit on generic tabular data, and the layer is slower. |
| C timeliness | 2.5 | Product-unit networks have a 2026 revival for scientific regression (arXiv:2606.06861), but multiplicative layers remain a niche topic. |

Search queries: "product unit neural network log-domain multiplicative layer regression closed-form formulas versus MLP"; "neural arithmetic logic unit multiplication product units scientific regression benchmark".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-27: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000016 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 1.0 | 3.0 | 2.20 |
| E000017 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 2.0 | 3.0 | 2.35 |
| E000018 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.25 |
| E000018-r2 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.18 |
| E000019 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2.5 | 2.0 | 2.20 |
| **E000019-r2 (this)** | 1.0 | 3.0 | 3.0 | 3 | 1.25 | 2.0 | 2.5 | 2.13 |

- WARN: justification A does not mention direct usability or a practical gain/limit
- WARN: T: justification text identical to E000016  [+3 more previous experiments]
- WARN: T: justification text identical to E000018-r2

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000019.
