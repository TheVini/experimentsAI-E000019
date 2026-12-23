
### primary: log-domain first layer: `logmul` vs `mlp` (test nRMSE, lower is better; ratio = geometric, Holm over 6; TOST margin ±10%)

| Task | median nRMSE (treat / mlp) | params (treat / mlp) | ratio treat/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (treat / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4548 / 0.4591 | 4817 / 4801 | 1.00 [0.98, 1.02] | -0.05 | 0.9095 | 0.0000 | equivalent | 9.3 / 7.8 |
| diabetes | 1.6044 / 1.2079 | 4949 / 4929 | 1.35 [1.16, 1.57] | +1.95 | 0.0037 | 0.9935 | mlp better | 18.9 / 10.5 |
| gauss | 0.0111 / 0.0178 | 4421 / 4417 | 0.62 [0.56, 0.69] | -4.20 | 0.0000 | 1.0000 | treatment better | 17.1 / 8.0 |
| relmom | 0.0064 / 0.0111 | 4421 / 4417 | 0.52 [0.42, 0.65] | -2.84 | 0.0001 | 1.0000 | treatment better | 17.3 / 8.0 |
| coulomb | 0.0061 / 0.0082 | 4487 / 4481 | 0.78 [0.65, 0.94] | -1.25 | 0.0260 | 0.9465 | treatment better | 17.2 / 7.9 |
| planck | 0.0030 / 0.0046 | 4421 / 4417 | 0.63 [0.51, 0.77] | -2.12 | 0.0007 | 0.9993 | treatment better | 16.9 / 8.1 |

### secondary: mixed dense + log-domain first layer: `logmix` vs `mlp` (test nRMSE, lower is better; ratio = geometric, Holm over 6; TOST margin ±10%)

| Task | median nRMSE (treat / mlp) | params (treat / mlp) | ratio treat/mlp (95% CI) | Cohen's d (log) | p (Holm) | p (TOST) | Verdict | s/run (treat / mlp) |
|---|---|---|---|---|---|---|---|---|
| california | 0.4545 / 0.4591 | 4817 / 4801 | 1.00 [0.98, 1.02] | +0.06 | 0.8864 | 0.0000 | equivalent | 14.0 / 7.8 |
| diabetes | 1.3725 / 1.2079 | 4949 / 4929 | 1.36 [0.99, 1.87] | +0.97 | 0.1124 | 0.9173 | inconclusive | 21.5 / 10.5 |
| gauss | 0.0089 / 0.0178 | 4421 / 4417 | 0.46 [0.38, 0.55] | -4.07 | 0.0000 | 1.0000 | treatment better | 13.8 / 8.0 |
| relmom | 0.0036 / 0.0111 | 4421 / 4417 | 0.32 [0.27, 0.37] | -6.62 | 0.0000 | 1.0000 | treatment better | 14.2 / 8.0 |
| coulomb | 0.0036 / 0.0082 | 4487 / 4481 | 0.45 [0.40, 0.52] | -5.35 | 0.0000 | 1.0000 | treatment better | 14.0 / 7.9 |
| planck | 0.0022 / 0.0046 | 4421 / 4417 | 0.46 [0.39, 0.54] | -4.58 | 0.0000 | 1.0000 | treatment better | 13.8 / 8.1 |
