# Ablation and Sensitivity Report (AG-016)

## Purpose
Retrain component-ablated variants of the unified model end-to-end. Quantify
each component's contribution to performance, calibration, and cost.

## Variants tested

| Variant | Description |
|---------|-------------|
| full | Frozen from AG-010 (reference) |
| no_graph | Temporal encoder + head, no GNN branch |
| no_temporal | GNN encoder + head, no Transformer branch |
| attention_fusion | Temporal + graph, attention-weighted fusion |
| deterministic_head | Full architecture, no dropout at inference |
| with_oversample | Full architecture + SMOTE-style augmentation |
| with_diffusion | Full architecture + diffusion augmentation (falls back to SMOTE in this run) |
| no_graph_deterministic | Temporal only + no dropout |
| synthetic_ratio_10pct | Full architecture + 10% synthetic |
| synthetic_ratio_50pct | Full architecture + 50% synthetic |

## Protocol
Each variant is retrained from scratch with:
- Same W0 training data (or augmented per variant).
- Same validation (W2) for threshold selection and early stopping.
- Same test (W3) for final evaluation.
- Same optimiser, scheduler, patience, and budget.

No post-hoc disabling — every variant is its own nn.Module trained end-to-end.

## Parameter-count discipline
Parameter counts are recorded in `ablation_table.json` so PR-AUC differences
cannot be attributed to extra capacity alone.

## Interpretation
- no_graph vs. full: does the graph branch earn its parameters?
- no_temporal vs. full: does the temporal branch earn its parameters?
- attention_fusion vs. full: does the fusion mechanism matter?
- deterministic_head vs. full: does MC Dropout at inference add value?
- with_oversample vs. full: does simple oversampling help?
- with_diffusion vs. full: does diffusion augmentation help?