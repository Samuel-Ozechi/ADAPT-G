# Synthetic Fraud Generator Feasibility Study

## Purpose
Hard go/no-go gate for the diffusion component. Tests whether a conditional
generator produces synthetic fraud that (a) passes validity constraints,
(b) is not memorized training data, and (c) improves downstream utility
versus simpler augmentation.

## Inputs
- Real training-fold fraud rows only (no val/test contamination).
- 12 numeric + 4 categorical features (a compact subset of the most
  predictive IEEE-CIS features from AG-006).

## Generators tested
1. **Copula (Gaussian)** — baseline; simple and fast; no conditioning beyond
   "fraud-only".
2. **Conditional diffusion** — 50 steps, cosine schedule, 4-layer MLP denoiser.

## Baselines for downstream comparison
- Real-only, class-weighted (LightGBM)
- Real-only, unweighted
- Real + SMOTE-style oversampling
- Real + copula
- Real + diffusion

## Go/no-go criteria (declared before running)
| Criterion | Threshold |
|-----------|-----------|
| Validity | ≥ 95% rows pass domain constraints |
| Realism | median per-feature KS p-value > 0.05 |
| Diversity | gen_std / real_std ≥ 0.5 |
| Memorization | < 1% near-duplicates |
| Utility | PR-AUC lift > 0.02 over real-only-weighted |

**All five must pass for GO.** If validity or memorization fails → NO-GO
(generator broken). If only utility fails → GO-WITH-CAUTION (valid
generator, doesn't help this detector).

## Interpretation
- **GO:** build full conditional diffusion (AG-013) and adversarial loop (AG-014).
- **GO-WITH-CAUTION:** generator is usable but doesn't help; still worth
  building AG-013 to see if adversarial objective changes the picture. Report
  the utility result honestly.
- **NO-GO:** stop the diffusion line; report the negative finding and
  attribute the architecture's limits to information starvation of the
  temporal/graph branches. The unified model from AG-010 + uncertainty from
  AG-011 remains the final model.