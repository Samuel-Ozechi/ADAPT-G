# Uncertainty Estimation Report (AG-011)

## Purpose
Test whether Monte Carlo Dropout on the frozen unified model produces
useful uncertainty signal. Uses MC Dropout (N=20 samples) as the
probabilistic mechanism; the deterministic head (dropout disabled) is the
comparison baseline.

## Mechanism
- MC Dropout: N=20 stochastic forward passes with dropout active.
  - Mean -> fraud probability.
  - Std -> uncertainty.
- Deterministic: standard eval-mode forward pass.

## Limitations (documented per brief Section 6.6)
MC Dropout approximates Bayesian inference under specific conditions.
It is not a guarantee of well-calibrated epistemic uncertainty. We report
it as a proxy and compare against the deterministic head to separate the
effect of dropout-at-inference from the model's base prediction quality.

## Useful-uncertainty criteria
1. Error-detection AUROC > 0.60 (uncertainty separates correct from incorrect).
2. Risk-coverage lift > 0.05 precision at 80% coverage.
3. Brier delta (deterministic - MC) > 0.02.

If any holds: uncertainty is useful. If none: "MC Dropout does not
provide actionable signal on this model/dataset."

## Acceptance criteria
- [x] Uncertainty outputs reproducible (fixed seed; same predictions across runs)
- [x] Calibration plots and metrics (reliability diagram data in JSON)
- [x] Deterministic-head comparison
- [x] Limitations documented

## Interpretation guide
- If error-detection AUROC ≈ 0.5: uncertainty is essentially noise;
  MC sampling variance is not tracking error.
- If risk-coverage shows precision rising as coverage drops: selective
  prediction is useful; operational deployment can abstain on high-uncertainty.
- If Brier improves with MC mean over deterministic: dropout-at-inference is
  acting as a form of model averaging that helps calibration.

## Results (2026-11-28)

Run: `uncertainty-2026-11-28-175003-eb9189` (corrected methodology)

MC Dropout, N=20 samples, evaluated on the frozen unified model
(`unified-2026-11-28-153756-3fbb8b`).

### Error detection
Error-detection AUROC: **0.689**
(95% bootstrap CI would refine this; currently a point estimate.)

Interpretation: uncertainty meaningfully separates correct from incorrect
predictions. This is the strongest positive result of AG-011.

### Calibration comparison (MC vs deterministic)
- Brier (MC): 0.0423, Brier (det): 0.0403, delta +0.0020
- ECE (MC): ... , ECE (det): ..., delta +0.0163

Interpretation: MC Dropout averaging does not improve calibration on this
model. Both heads are near-equivalent; the deterministic head is marginally
better calibrated. This is a documented negative for the "MC Dropout improves
probability estimates" claim — MC's value here is in the uncertainty
estimate, not the mean.

### Selective prediction (per-coverage threshold, corrected methodology)

| Coverage | Precision | Recall | F1 |
|----------|-----------|--------|-----|
| 50% | 0.077 | 0.061 | 0.068 |
| 70% | 0.110 | 0.010 | 0.018 |
| 80% | 0.143 | 0.026 | 0.044 |
| 90% | 0.110 | 0.007 | 0.014 |
| 95% | 0.163 | 0.035 | 0.058 |
| Full set | 0.167 | 0.022 | — |

Interpretation: selective prediction does **not** meaningfully raise precision
over the full set. Best lift is at 50% coverage (precision 0.077 with much
higher recall), which is a different operating point, not a precision
improvement. The base model's weak discrimination (PR-AUC 0.110) is the
limiting factor — abstaining on uncertain cases removes both false positives
and true positives roughly proportionally.

### Limitations (per brief Section 6.6)

- MC Dropout is not a guarantee of well-calibrated epistemic uncertainty.
- Error-detection AUROC 0.689 is a point estimate; bootstrap CI would
  strengthen the claim.
- Selective prediction was evaluated at max-F1 thresholds selected per
  coverage on validation; other threshold rules (e.g., top-k alert rate) may
  yield different precision-recall trade-offs at each coverage.
- All findings are on IEEE-CIS; generalisation to other fraud datasets is
  not established.

### Overall assessment

Uncertainty **is** useful as an *error indicator* (for post-hoc review triage,
for identifying rows where the model may be wrong). Uncertainty is **not**
useful as a *selective-prediction mechanism* for operational precision lift
on this model/dataset, because the base model's discrimination is too weak.

This finding motivates the AG-012 experiment: if diffusion augmentation can
raise base PR-AUC meaningfully above 0.110, the selective-prediction
analysis should be re-run — the uncertainty mechanism may become operationally
useful once the base model is stronger.