# Robustness Stress Suite (catalog v1.0)

## Purpose
Test whether frozen models maintain performance under controlled perturbations.
No test-set tuning: perturbations are pre-registered here and applied in one batch.

## Scope boundary
This suite tests **plausible perturbations** (noise, missingness, temporal shift,
relational sparsity) within domain constraints. It does **not** claim formal
adversarial robustness against adaptive attackers (out of scope per brief Section 4).

## Threat-model coverage

| Perturbation | Attacker capability | Label-preserving | Bounded |
|--------------|---------------------|------------------|---------|
| gaussian_noise_amount | measurement noise on amount | yes | ±5% of train std, amount > 0 |
| gaussian_noise_time | jitter in timestamp | yes | ±300s |
| categorical_swap_domain | attacker changes email domain | yes | top-20 domains only |
| random_missing_5pct | 5% feature unavailability | yes | per-row mask ≤5% |
| random_missing_20pct | 20% feature unavailability | yes | per-row mask ≤20% |
| time_shift_forward | global temporal shift | yes | uniform +7 days |
| drop_identity | identity table unavailable | yes | only identity columns |
| sparse_graph | reduced relational context | yes | k=1 hop (vs. 2) |

## Label-preservation justification
Every perturbation in the catalog is label-preserving: the ground-truth
`isFraud` status does not depend on the perturbed feature. This is what
allows us to measure **robustness** (performance drop under perturbation)
rather than **adversarial misclassification** (which requires label
flipping, out of scope).

## Coverage
- **LightGBM baseline:** all 7 perturbations (gaussian noise ×2, categorical, missingness ×2, time shift, drop identity).
- **Unified model:** sparse_graph only (the DataFrame-level perturbations require re-running the sequence builder and are deferred to a later run).

## Method
- Perturbations calibrated using training-fold statistics only (amount std,
  top-20 email domains from W0).
- Threshold selected on W2 (detector-val, max_f1 rule).
- Stressed performance evaluated on W3, at the W2-selected threshold.
- Reported as deltas from clean W3 performance.

## Limitations
- Perturbations are "controlled" (bounded, label-preserving), not adaptive.
- Missingness perturbation simulates random unavailability, not targeted
  attacker-induced missingness.
- Sparse-graph perturbation only tests the unified model; LightGBM has no
  graph branch.
- This is not a formal security analysis. It is an empirical robustness
  profile of the models under realistic stress.