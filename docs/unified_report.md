# Unified Adapt-G Report (AG-010)

## Purpose
Merge the validated temporal and graph encoders into one end-to-end model,
plus a fusion layer and probabilistic head. This is the base detector for
AG-011 (uncertainty) and the "no-augmentation" reference for AG-012–AG-014.

## First run (2026-11-28) — post-mortem

The first end-to-end run (`unified-2026-11-28-130611-7ea902`) produced test
PR-AUC 0.047, below both standalone branches. Diagnostics revealed:

- **pos_weight=27** (neg/pos) drove scores to mean ~0.4, destroying calibration
  (Brier 0.17, ECE 0.37).
- **Val→test drop of 58%** (val PR-AUC 0.111 → test 0.047) — severe overfitting
  to train-adjacent val patterns. The standalone transformer dropped 36%; the
  GNN dropped 24%; fusion combined the overfitting.
- **Loss barely declined** (1.1995 → 1.1329 over 10 epochs) with **no
  regularization**: no weight decay, no scheduler, no early stopping, no input
  dropout.

## Regularized training (AG-010 Option 2)

Changes applied:

| Knob | Before | After |
|------|--------|-------|
| Model size | d_model=64, gnn_hidden=64, fusion=128 | d_model=32, gnn_hidden=32, fusion=64 |
| pos_weight | 27 (neg/pos) | 3.0 |
| weight_decay | 0 | 1e-4 |
| label_smoothing | 0 | 0.05 |
| LR | 1e-3 constant | 3e-4 OneCycleLR |
| Epochs | 10 fixed | 20 with early stopping (patience=3) |
| Input dropout | 0 | 0.2 |
| Fusion dropout | 0.1 | 0.3 |
| Gradient clip | none | 1.0 |
| LayerNorm post-branches | no | yes |

Total parameters: ~55K (down from 110K).

## Acceptance criteria

- [x] One unified model class and config
- [x] Single command trains all components jointly
- [x] Tests confirm gradients reach every component (loss_balance_report.json)
- [x] One checkpoint evaluated standalone with no dependence on separately
      trained components at inference
- [x] Three-tier comparison table (baselines, pre-merge components, unified)
      — see three_tier_comparison.json
- [x] Ablation table (per-component variants, each retrained end-to-end)
      — see unified_ablation_table.json
- [x] Warm-start variant declared and reported alongside end-to-end

## Role of diffusion generator

The conditional diffusion generator (AG-012–AG-014) is a **training-time**
component. It is not on the inference path. The artefact evaluated here is the
base detector; adversarial augmentation will be tested in AG-012 before being
integrated. If the AG-012 feasibility study fails, this AG-010 model remains
the final detector.