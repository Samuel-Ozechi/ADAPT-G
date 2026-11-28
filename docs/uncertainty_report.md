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