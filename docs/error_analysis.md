# Error Analysis and Reproducibility (AG-017)

## Purpose
Characterize the attention fusion variant's errors on W3 test data, and
verify reproducibility across seeds.

## Model
The attention fusion variant from AG-016 (run `ablations-2026-12-02-133035-ddbf72`,
variant `attention_fusion`). This is the preferred architecture from the
ablation study — full temporal + graph + probabilistic head with learnable
attention fusion.

## Error taxonomy dimensions
- **Transaction amount bucket:** <50, 50-200, 200-1000, 1000-10000, 10000+
- **Time of day:** 00-06, 06-12, 12-18, 18-24
- **Card type:** visa, mastercard, discover, amex, unknown
- **Product code:** W, H, C, S, R
- **Has identity:** 0 / 1
- **Graph snapshot size:** isolated, sparse (<20), dense (≥20)

## Reproducibility protocol
- Attention fusion variant trained from scratch with 3 seeds (0, 1, 2).
- Same training data (W0), same validation (W2), same test (W3).
- Same optimiser, scheduler, patience, budget.
- Report mean ± std for PR-AUC, ROC-AUC, precision, recall, F1.
- If std > 10% of mean, variance is reported prominently as a limitation.

## No test-set tuning
Thresholds are W2-selected. Test is used only for evaluation.