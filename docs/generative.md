# Phase 3: Extrapolation-Aware Generator (W0-trained, W1-validated)

## Purpose
Train diffusion generator on W0 fraud only, evaluate whether its samples
improve detection on W1 (near-future window). This is the first real
test of Option B's extrapolation hypothesis.

## Design
- Generator trained on W0 fraud.
- Detector (LightGBM) trained on W0 real + synthetic, evaluated on W1.
- Comparison: real-only, SMOTE, copula, diffusion.
- W2 (detector-val) and W3 (test) untouched in Phase 3.

## Extrapolation gap
gap = PR-AUC(W1, augmented) − PR-AUC(W1, real only)

Positive gap: generator helps near-future detection.
Negative: generator hurts.

## Decision criteria
- gap > 0.02: GO, proceed to Phase 4
- 0 < gap ≤ 0.02: GO-WITH-CAUTION
- gap ≤ 0: NO-GO, report negative finding

## No leakage
W1 used only for evaluation in Phase 3. Generator hyperparameters are
fixed at Phase 2 defaults — no W1 tuning. W3 untouched.