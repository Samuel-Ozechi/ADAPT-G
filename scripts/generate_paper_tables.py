"""Generate all paper tables in LaTeX format from logged results.

Each table reads from specific run JSONs, writes .tex file, and fails if any
required run is missing.

Usage:
  python scripts/generate_paper_tables.py \
    --runs-dir runs \
    --out-dir paper/tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


RUNS = {
    "baselines": "baseline-2026-11-13-104140-4a00ae",
    "ablations": "ablations-2026-12-02-133035-ddbf72",
    "extrapolation_near": "generator-extrapolation-2026-12-05-130822-2ebe33",
    "extrapolation_far": "generator-extrapolation-far-2026-12-01-171539-060328",
    "robustness": "robustness-2026-12-02-103446-57dd10",
    "efficiency": "efficiency-2026-12-05-123137-3510f1",
}


def _load(runs_dir: Path, key: str, filename: str) -> dict:
    path = runs_dir / RUNS[key] / filename
    if not path.exists():
        raise FileNotFoundError(f"required file missing: {path}")
    return json.loads(path.read_text())


def _escape_latex(s: str) -> str:
    return (s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
            .replace("#", r"\#"))


# ----------------------------------------------------------------------
# Table 1: Baselines
# ----------------------------------------------------------------------
def tab_baselines(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "baselines", "baseline_table.json")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Tabular baselines on W3 test set.}",
        r"\label{tab:baselines}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model & PR-AUC & ROC-AUC & Precision & Recall & Params \\",
        r"\midrule",
    ]
    for row in data:
        pr = "N/A" if (row["pr_auc"] is None or row["pr_auc"] != row["pr_auc"]) else f"{row['pr_auc']:.4f}"
        roc = "N/A" if (row["roc_auc"] is None or row["roc_auc"] != row["roc_auc"]) else f"{row['roc_auc']:.4f}"
        lines.append(
            f"{_escape_latex(row['model'])} & {pr} & {roc} & "
            f"{row['precision']:.4f} & {row['recall']:.4f} & "
            f"{row['n_parameters']:,} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.write_text("\n".join(lines))


# ----------------------------------------------------------------------
# Table 2: Ablation
# ----------------------------------------------------------------------
def tab_ablation(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "ablations", "ablation_table.json")

    order = ["full", "no_graph", "no_temporal", "attention_fusion", "deterministic_head"]
    row_by_name = {r["variant"]: r for r in data}
    rows = [row_by_name[v] for v in order if v in row_by_name]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study (W3 test set, mean over 3 seeds where available).}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Variant & Params & PR-AUC & ROC-AUC & Precision & Recall & F1 \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{_escape_latex(r['variant'])} & {r['n_parameters']:,} & "
            f"{r['pr_auc']:.4f} & {r['roc_auc']:.4f} & "
            f"{r['precision']:.4f} & {r['recall']:.4f} & "
            f"{r['f1']:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.write_text("\n".join(lines))


# ----------------------------------------------------------------------
# Table 3: Extrapolation
# ----------------------------------------------------------------------
def tab_extrapolation(runs_dir: Path, out_path: Path) -> None:
    near = _load(runs_dir, "extrapolation_near", "near_future_report.json")
    far = _load(runs_dir, "extrapolation_far", "far_future_report.json")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Extrapolation gaps: near-future (W1) and far-future (W3) PR-AUC lift over real-only.}",
        r"\label{tab:extrapolation}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & W1 gap & W3 gap & Survival ratio & Quality (validity / diversity) \\",
        r"\midrule",
    ]
    for m in ("smote", "copula", "diffusion"):
        w1 = near["extrapolation_gaps"][m]["gap"]
        w3 = far["gaps_W3"][m]
        surv = far["decay"][m]["survival_ratio"]
        quality = near.get("quality", {})
        q_str = ""
        if m in quality:
            q_str = f"{quality[m]['validity']:.2f} / {quality[m]['diversity_ratio']:.2f}"
        lines.append(
            f"{_escape_latex(m.capitalize())} & {w1:+.4f} & {w3:+.4f} & "
            f"{surv:+.3f} & {q_str} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.write_text("\n".join(lines))


# ----------------------------------------------------------------------
# Table 4: Robustness
# ----------------------------------------------------------------------
def tab_robustness(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "robustness", "robustness_report.json")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Robustness: PR-AUC under controlled perturbations.}",
        r"\label{tab:robustness}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Perturbation & Clean PR-AUC & Δ PR-AUC \\",
        r"\midrule",
    ]

    for model_key, model_label in [
        ("compact_lgbm", "Compact LightGBM"),
        ("full_lgbm", "Full LightGBM"),
        ("unified", "Unified model"),
    ]:
        if model_key not in data:
            continue
        clean = data[model_key]["clean"]["pr_auc"]
        lines.append(rf"\multicolumn{{3}}{{l}}{{\textit{{{model_label}}}}} \\")
        for pert_name, m in data[model_key]["stress"].items():
            delta = m["pr_auc_delta"]
            lines.append(f"  {_escape_latex(pert_name)} & {clean:.4f} & "
                         f"{delta:+.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.write_text("\n".join(lines))


# ----------------------------------------------------------------------
# Table 5: Efficiency
# ----------------------------------------------------------------------
def tab_efficiency(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "efficiency", "efficiency_report.json")
    models = data["models"]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Efficiency: throughput, latency, and size on RTX 5060 Ti.}",
        r"\label{tab:efficiency}",
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Model & Params & Throughput (rows/s) & Latency (ms/row) \\",
        r"\midrule",
    ]
    for name, r in models.items():
        inf = r["inference"]
        tp = inf["throughput_rows_per_s"]
        lat = inf["per_row_ms"]
        lines.append(
            f"{_escape_latex(name)} & {r['params']:,} & "
            f"{tp:,.0f} & {lat:.4f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path.write_text("\n".join(lines))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="paper/tables")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating tables...")
    tab_baselines(runs_dir, out_dir / "tab_baselines.tex")
    print("  ✓ tab_baselines")

    tab_ablation(runs_dir, out_dir / "tab_ablation.tex")
    print("  ✓ tab_ablation")

    tab_extrapolation(runs_dir, out_dir / "tab_extrapolation.tex")
    print("  ✓ tab_extrapolation")

    tab_robustness(runs_dir, out_dir / "tab_robustness.tex")
    print("  ✓ tab_robustness")

    tab_efficiency(runs_dir, out_dir / "tab_efficiency.tex")
    print("  ✓ tab_efficiency")

    print(f"\nAll tables written to {out_dir}")


if __name__ == "__main__":
    main()