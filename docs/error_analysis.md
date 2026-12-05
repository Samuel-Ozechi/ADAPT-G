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

## Verification: product-code recall failure is real, not a bug

The W3 test set has:
- W: 69,468 rows, 1,293 frauds (42% of all test frauds, 78% of test rows)
- C:  9,388 rows, 1,270 frauds (41% of test frauds)
- R:  4,190 rows,   212 frauds
- S:  2,973 rows,   144 frauds
- H:  2,562 rows,   164 frauds

W fraud scores: min=0.1048, max=0.1783, mean=0.1264.
Classification threshold: 0.179.

**Every W fraud scores below threshold.** Maximum W fraud score (0.1783)
is 0.0007 below the threshold. This is not a rounding artefact — it is a
structural property of the model.

### Why this happens
The model's single decision threshold is calibrated to maximize F1 on
validation, where fraud rate averages ~3.5%. But W has fraud rate 1.86%,
C has 13.53%. A single threshold cannot serve both regimes. The model
correctly learns to flag C-like frauds and correctly learns to *not*
flag W-like frauds, because flagging them would generate too many FPs
given W's low base rate.

### Paper framing
"Recall 0.395" must be reported as "concentrated in product code C;
0.000 on product code W". This is a stronger finding than a weak
overall number, and it is the paper's sharpest limitation.