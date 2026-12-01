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

## Phase 3 Results (2026-12-01)

Run: `generator-extrapolation-2026-12-01-163933-f93ee8`

Diffusion trained on W0 fraud (11,988 examples, 100 epochs, MLP 512×6).
Evaluated on W1 (2,550 frauds, near-future).

### Downstream PR-AUC on W1
- Real-only (W0): 0.5120
- + SMOTE: 0.5254 (gap +0.0134, +2.61%)
- + Copula: 0.5250 (gap +0.0131, +2.55%)
- + Diffusion: 0.5286 (gap +0.0166, +3.24%)

### Quality
- Copula: validity 100%, memorization 0%, diversity 0.994
- Diffusion: validity 100%, memorization 0%, diversity 0.464 (mode collapse persists)

### Interpretation
Diffusion provides the largest extrapolation gap (+0.0166), beating SMOTE
by +0.0032 and copula by +0.0035. Ordering: diffusion > SMOTE ≈ copula >
real-only. This validates the Option B premise for near-future detection:
synthetic augmentation of past fraud improves detection of near-future fraud.

Mode collapse (diversity 0.464) does not prevent utility — the generator
produces a narrow but targeted distribution of samples that help.

Absolute lift is small (+3.24% relative), and this is a GO-WITH-CAUTION
result. Phase 4 will test whether the augmentation generalizes to
far-future (W3) detection.