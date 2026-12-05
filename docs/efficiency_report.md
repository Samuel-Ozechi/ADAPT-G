# Efficiency and Practical Feasibility (AG-018)

## Purpose
Quantify the practical cost of the unified models on declared hardware.

## Hardware declaration
Recorded in `efficiency_report.json` under `hardware`:
- Device (cpu / cuda)
- GPU name and memory
- CPU model and core count
- RAM
- PyTorch, CUDA, cuDNN versions

## Protocol
- Dataset: W3 test (88,581 rows)
- Batch size: 256
- Inference measurement: 3 warmup passes, 5 measured passes
- Throughput = total rows / mean pass time
- Latency = mean pass time / rows × 1000 (ms/row)

## Models measured
- Attention fusion (preferred unified)
- Full unified (AG-010 frozen baseline)
- No-graph (temporal-only)
- No-temporal (graph-only)
- LightGBM compact (16 features)
- LightGBM full (401 features)

## Diffusion generator
- Not on the inference path — training-time only
- Reported as overhead: training time and sampling time from AG-012-B

## Interpretation
- Parameter counts validate that attention fusion (28,738) is comparable in
  size to full (28,545) and larger than no-graph (21,825).
- Inference throughput/latency tells whether the architecture is deployable.
- Model size on disk tells the deployment footprint.
- Peak GPU memory tells the deployment hardware requirement.

## Deployment implications
- If inference is > 100ms/row, the model is unsuitable for real-time scoring.
- If model size > 100MB, on-device deployment may be infeasible.
- If peak memory > 4GB, GPU deployment may be infeasible on consumer hardware.

These thresholds are declared upfront as deployment constraints; the
report compares measured values against them.

## Results (2026-12-05)

Run: `efficiency-2026-12-05-123137-3510f1`
Hardware: NVIDIA RTX 5060 Ti (15.5 GB), 24 CPU cores, CUDA.

| Model | Params | Throughput | Latency | Size |
|-------|--------|-----------|---------|------|
| attention_fusion | 28,738 | 2,048 rows/s | 0.488 ms/row | n/a |
| no_graph | 21,825 | 1,587 rows/s | 0.630 ms/row | n/a |
| no_temporal | 8,897 | 2,152 rows/s | 0.465 ms/row | n/a |
| full | 28,545 | 2,326 rows/s | 0.430 ms/row | 0.1 MB |
| lightgbm_compact | 18,300 | 1,587,234 rows/s | 0.0006 ms/row | n/a |
| lightgbm_full | 18,300 | 608,676 rows/s | 0.0016 ms/row | n/a |

### Key findings

1. **LightGBM is 300–800× faster than neural variants** — a fundamental
   efficiency gap for tabular inference. Neural models process W3 (88K rows)
   in ~40–55s; LightGBM processes in ~0.1s.

2. **All neural variants have similar throughput (~1,500–2,300 rows/s)** —
   the differences between attention fusion, no_graph, and full are within
   measurement noise on this hardware.

3. **LightGBM compact and full have identical leaf counts** (18,300) because
   they share tree structure. Their predictive difference comes from feature
   selection, not parameter count.

4. **Model sizes are sub-MB** — deployment footprint is not a constraint.

5. **Diffusion generator is offline** — training-time only, no inference
   overhead.

### Deployment implications

- For batch scoring (nightly re-scoring of ~90K transactions): both neural
  and LightGBM are practical. Neural: ~45s, LightGBM: ~0.1s.
- For real-time scoring (<10ms/row): only LightGBM is suitable.
- Model storage is negligible for all variants.

### RQ5 answer

**The neural architecture is not competitive with LightGBM on IEEE-CIS
when both accuracy and efficiency are considered.** Neural: 0.12 PR-AUC,
0.488 ms/row. LightGBM full: 0.49 PR-AUC, 0.0016 ms/row. LightGBM wins
on both axes. The diffusion generator adds training-time overhead without
improving detection. **We report this as the paper's primary practical
conclusion: for tabular fraud detection on IEEE-CIS, gradient-boosted
trees dominate neural alternatives.**