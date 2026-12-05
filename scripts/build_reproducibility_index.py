"""Build the claim-to-evidence index.

For every claim in the paper, record the source run and file that supports it.
Every paper number must appear here; anything not in this index is not citable.

Usage:
  python scripts/build_reproducibility_index.py \
    --out paper/reproducibility_index.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CLAIM_INDEX = [
    # ---- AG-006: Baselines ----
    {"claim": "LightGBM achieves PR-AUC 0.542 on test",
     "section": "Results → Tabular baselines",
     "source": {"run": "baseline-2026-11-13-104140-4a00ae",
                "file": "baseline_table.json", "model": "lightgbm"},
     "metric_path": "pr_auc"},
    {"claim": "LogReg achieves PR-AUC 0.178 on test",
     "section": "Results → Tabular baselines",
     "source": {"run": "baseline-2026-11-13-104140-4a00ae",
                "file": "baseline_table.json", "model": "logreg"},
     "metric_path": "pr_auc"},

    # ---- AG-007: Temporal ----
    {"claim": "Temporal Transformer achieves PR-AUC 0.106 on validation",
     "section": "Results → Temporal baseline",
     "source": {"run": "transformer-2026-11-13-131620-b6fb3a",
                "file": "evaluation/temporal/evaluation_report.json"},
     "metric_path": "validation.ranking.pr_auc"},

    # ---- AG-009: GNN ----
    {"claim": "GNN-only achieves PR-AUC 0.068 on test",
     "section": "Results → Graph baseline",
     "source": {"run": "gnn-2026-11-19-105931-e3398d",
                "file": "evaluation/gnn/evaluation_report.json"},
     "metric_path": "test.ranking.pr_auc"},

    # ---- AG-010: Unified ----
    {"claim": "Unified full model achieves PR-AUC 0.110 on test",
     "section": "Results → Unified model",
     "source": {"run": "unified-2026-11-28-153756-3fbb8b",
                "file": "evaluation/unified/max_f1/evaluation_report.json"},
     "metric_path": "test.ranking.pr_auc"},

    # ---- AG-011: Uncertainty ----
    {"claim": "MC Dropout error-detection AUROC is 0.689",
     "section": "Results → Uncertainty",
     "source": {"run": "uncertainty-2026-11-28-175003-eb9189",
                "file": "uncertainty_analysis.json"},
     "metric_path": "mc_dropout.error_detection.error_auroc"},
    {"claim": "MC Dropout does not improve Brier over deterministic",
     "section": "Results → Uncertainty",
     "source": {"run": "uncertainty-2026-11-28-175003-eb9189",
                "file": "uncertainty_analysis.json"},
     "metric_path": "comparison.brier_delta"},

    # ---- AG-012-B Phase 3: Near-future extrapolation ----
    {"claim": "Diffusion extrapolation gap on W1 is +0.0166",
     "section": "Results → Extrapolation",
     "source": {                "run": "generator-extrapolation-2026-12-05-130822-2ebe33",
                "file": "near_future_report.json"},
     "metric_path": "extrapolation_gaps.diffusion.gap"},
    {"claim": "SMOTE extrapolation gap on W1 is +0.0134",
     "section": "Results → Extrapolation",
     "source": {                "run": "generator-extrapolation-2026-12-05-130822-2ebe33",
                "file": "near_future_report.json"},
     "metric_path": "extrapolation_gaps.smote.gap"},

    # ---- AG-012-B Phase 4: Far-future ----
    {"claim": "Diffusion extrapolation gap on W3 is -0.0100",
     "section": "Results → Extrapolation",
     "source": {"run": "generator-extrapolation-far-2026-12-01-171539-060328",
                "file": "far_future_report.json"},
     "metric_path": "gaps_W3.diffusion"},
    {"claim": "Diffusion survival ratio is -0.605",
     "section": "Results → Extrapolation",
     "source": {"run": "generator-extrapolation-far-2026-12-01-171539-060328",
                "file": "far_future_report.json"},
     "metric_path": "decay.diffusion.survival_ratio"},

    # ---- AG-015: Robustness ----
    {"claim": "20% feature missingness reduces compact LightGBM PR-AUC by 0.1336",
     "section": "Results → Robustness",
     "source": {"run": "robustness-2026-12-02-103446-57dd10",
                "file": "robustness_report.json"},
     "metric_path": "compact_lgbm.stress.random_missing_20pct.pr_auc_delta"},
    {"claim": "Amount noise causes -0.0016 PR-AUC",
     "section": "Results → Robustness",
     "source": {"run": "robustness-2026-12-02-103446-57dd10",
                "file": "robustness_report.json"},
     "metric_path": "compact_lgbm.stress.gaussian_noise_amount.pr_auc_delta"},

    # ---- AG-016: Ablations ----
    {"claim": "Removing graph improves PR-AUC from 0.110 to 0.121",
     "section": "Results → Ablations",
     "source": {"run": "ablations-2026-12-02-133035-ddbf72",
                "file": "ablation_table.json", "variant": "no_graph"},
     "metric_path": "pr_auc"},
    {"claim": "Attention fusion achieves 0.1216 PR-AUC",
     "section": "Results → Ablations",
     "source": {"run": "ablations-2026-12-02-133035-ddbf72",
                "file": "ablation_table.json", "variant": "attention_fusion"},
     "metric_path": "pr_auc"},
    {"claim": "Attention fusion achieves 0.395 recall",
     "section": "Results → Ablations",
     "source": {"run": "ablations-2026-12-02-133035-ddbf72",
                "file": "ablation_table.json", "variant": "attention_fusion"},
     "metric_path": "recall"},

    # ---- AG-017: Error analysis ----
    {"claim": "Recall on product code W is 0.000 (seed-specific)",
     "section": "Results → Error analysis",
     "source": {"run": "error-analysis-2026-12-03-154224-77da39",
                "file": "error_analysis.json"},
     "metric_path": "partitions.product_code.W.recall"},
    {"claim": "Recall on product code C is 0.887",
     "section": "Results → Error analysis",
     "source": {"run": "error-analysis-2026-12-03-154224-77da39",
                "file": "error_analysis.json"},
     "metric_path": "partitions.product_code.C.recall"},
    {"claim": "Recall is 0.002 without identity and 0.690 with identity",
     "section": "Results → Error analysis",
     "source": {"run": "error-analysis-2026-12-03-154224-77da39",
                "file": "error_analysis.json"},
     "metric_path": "partitions.has_identity.0.recall"},

    # ---- AG-017: Seed variance ----
    {"claim": "PR-AUC mean±std across 3 seeds is 0.1199 ± 0.0014",
     "section": "Results → Reproducibility",
     "source": {"run": "seed-variance-2026-12-05-095016-ddf83c",
                "file": "seed_variance.json"},
     "metric_path": "variance.pr_auc"},
    {"claim": "Recall mean±std across 3 seeds is 0.3678 ± 0.1034",
     "section": "Results → Reproducibility",
     "source": {"run": "seed-variance-2026-12-05-095016-ddf83c",
                "file": "seed_variance.json"},
     "metric_path": "variance.recall"},

    # ---- AG-018: Efficiency ----
    {"claim": "Attention fusion throughput is 2,048 rows/s",
     "section": "Results → Efficiency",
     "source": {"run": "efficiency-2026-12-05-123137-3510f1",
                "file": "efficiency_report.json"},
     "metric_path": "models.attention_fusion.inference.throughput_rows_per_s"},
    {"claim": "LightGBM compact throughput is 1,587,234 rows/s",
     "section": "Results → Efficiency",
     "source": {"run": "efficiency-2026-12-05-123137-3510f1",
                "file": "efficiency_report.json"},
     "metric_path": "models.lightgbm_compact.inference.throughput_rows_per_s"},
]


def _get_by_path(d: dict, path: str):
    """Resolve a dotted path with optional list-index dict resolution."""
    parts = path.split(".")
    cur = d
    for p in parts:
        if cur is None:
            return None
        if isinstance(cur, list):
            # Try int index.
            try:
                idx = int(p)
                cur = cur[idx]
                continue
            except (ValueError, IndexError):
                return None
        if isinstance(cur, dict):
            cur = cur.get(p)
        else:
            return None
    return cur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="paper/reproducibility_index.json")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    index = []
    missing = []

    for claim in CLAIM_INDEX:
        src = claim["source"]
        run_dir = runs_dir / src["run"]
        file_path = run_dir / src["file"]
        entry = {
            "claim": claim["claim"],
            "section": claim["section"],
            "source_run": src["run"],
            "source_file": str(file_path),
            "metric_path": claim["metric_path"],
        }
        if file_path.exists():
            try:
                data = json.loads(file_path.read_text())
                # If model/variant key given, resolve it.
                if "model" in src:
                    data = next((r for r in data if r.get("model") == src["model"]), None)
                elif "variant" in src:
                    data = next((r for r in data if r.get("variant") == src["variant"]), None)
                value = _get_by_path(data, claim["metric_path"])
                entry["resolved_value"] = value
                entry["status"] = "verified" if value is not None else "value_missing"
                if value is None:
                    missing.append(entry)
            except Exception as e:
                entry["status"] = "error"
                entry["error"] = str(e)
                missing.append(entry)
        else:
            entry["status"] = "file_missing"
            missing.append(entry)
        index.append(entry)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"entries": index, "n_claims": len(index),
                                "n_missing": len(missing)}, indent=2))

    print(f"Reproducibility index: {len(index)} claims, "
          f"{len(missing)} unresolved")
    if missing:
        print("\nUnresolved claims:")
        for m in missing:
            print(f"  [{m['status']}] {m['claim']}")
            print(f"    file: {m.get('source_file')}")

    print(f"\nIndex written to {out}")


if __name__ == "__main__":
    main()