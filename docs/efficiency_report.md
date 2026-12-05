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