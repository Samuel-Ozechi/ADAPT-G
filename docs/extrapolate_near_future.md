# Phase 4: Far-Future Generalization Test — Results

## Run
`generator-extrapolation-far-2026-12-01-171539-060328`

## Far-future gaps (W3 vs. W0-trained models)

| Method | W1 gap | W3 gap | Survival |
|--------|--------|--------|----------|
| SMOTE | +0.0134 | -0.0132 | -0.986 |
| Copula | +0.0131 | -0.0196 | -1.498 |
| Diffusion | +0.0166 | **-0.0100** | **-0.605** |

## Interpretation
All augmentation methods show near-future lift and far-future regression.
Diffusion exhibits the mildest far-future regression, indicating that its
superior near-future performance partially transfers to far-future
detection. However, the net effect on far-future PR-AUC remains negative.

**This establishes a temporal horizon for synthetic fraud augmentation:**
past-fraud augmentation helps near-future detection but creates a bias
toward past patterns that hurts far-future detection. The horizon is
approximately 2 months on IEEE-CIS.

## Operational nuance
At the W2-selected threshold, augmented models produce higher-precision,
lower-recall W3 predictions:
- Real-only: precision 0.457, recall 0.442
- Diffusion: precision 0.826, recall 0.213

This is a precision-recall trade-off, not pure degradation. If operational
cost favors precision over recall, augmented models may still be useful
far-future — but the PR-AUC regression indicates the overall discrimination
is worse.

## Decision
No AG-013 (full diffusion) or AG-014 (adversarial loop). The temporal
horizon is a structural property of past-fraud augmentation, not a capacity
limitation. Report the finding.