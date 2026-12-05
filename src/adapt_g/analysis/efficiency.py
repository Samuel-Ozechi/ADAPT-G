"""Efficiency measurement utilities.

Measures training cost, inference latency, throughput, memory footprint,
and model size. All measurements are declared with hardware, batch size,
and protocol.
"""
from __future__ import annotations

import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class HardwareInfo:
    device: str
    gpu_name: str | None
    gpu_memory_gb: float | None
    cpu_model: str
    cpu_count: int
    ram_gb: float | None
    torch_version: str
    cuda_version: str | None
    cudnn_version: int | None


def get_hardware_info() -> HardwareInfo:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name, gpu_mem = None, None
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        gpu_mem = props.total_memory / (1024 ** 3)
    ram_gb = None
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        pass
    return HardwareInfo(
        device=device,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_mem,
        cpu_model=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count() or 0,
        ram_gb=ram_gb,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda if hasattr(torch.version, "cuda") else None,
        cudnn_version=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    )


def measure_inference(
    model,
    loader,
    device: str,
    n_warmup: int = 3,
    n_measure: int = 5,
) -> dict:
    """Measure mean latency, std, and throughput over n_measure full passes."""
    model.eval()
    times = []
    total_rows = 0

    with torch.no_grad():
        # Warmup.
        for _ in range(n_warmup):
            for batch in loader:
                model(
                    batch["seq"].to(device), batch["mask"].to(device),
                    batch["cur"].to(device), batch["gnn_X"].to(device),
                    batch["gnn_adj"].to(device), batch["gnn_root"].to(device),
                )
                break  # just one batch per warmup pass
        # Measurement.
        for _ in range(n_measure):
            t0 = time.perf_counter()
            rows = 0
            for batch in loader:
                model(
                    batch["seq"].to(device), batch["mask"].to(device),
                    batch["cur"].to(device), batch["gnn_X"].to(device),
                    batch["gnn_adj"].to(device), batch["gnn_root"].to(device),
                )
                rows += len(batch["y"])
            times.append(time.perf_counter() - t0)
            total_rows = rows

    import numpy as np
    mean_s = float(np.mean(times))
    std_s = float(np.std(times))
    rows_per_s = total_rows / mean_s if mean_s > 0 else None
    return {
        "n_rows": total_rows,
        "mean_s": mean_s,
        "std_s": std_s,
        "throughput_rows_per_s": rows_per_s,
        "per_row_ms": (mean_s / total_rows * 1000) if total_rows > 0 else None,
        "n_warmup": n_warmup,
        "n_measure": n_measure,
        "device": device,
    }


def measure_training_time(times_s: list[float]) -> dict:
    """Summarise per-epoch training times."""
    import numpy as np
    if not times_s:
        return {}
    return {
        "n_epochs": len(times_s),
        "mean_epoch_s": float(np.mean(times_s)),
        "std_epoch_s": float(np.std(times_s)),
        "total_s": float(np.sum(times_s)),
        "min_epoch_s": float(np.min(times_s)),
        "max_epoch_s": float(np.max(times_s)),
    }


def measure_model_size(checkpoint_path: Path) -> dict:
    """Report checkpoint size on disk."""
    if not checkpoint_path.exists():
        return {"error": "checkpoint not found", "path": str(checkpoint_path)}
    size_bytes = checkpoint_path.stat().st_size
    return {
        "path": str(checkpoint_path),
        "size_bytes": size_bytes,
        "size_mb": size_bytes / (1024 ** 2),
    }


def measure_peak_gpu_memory(device: str) -> float | None:
    if device != "cuda":
        return None
    return torch.cuda.max_memory_allocated() / (1024 ** 3)


def reset_gpu_peak(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def lightgbm_inference_latency(model, cat_cols, df, feat_cols,
                               n_repeats: int = 5) -> dict:
    """Measure LightGBM inference latency."""
    import numpy as np
    X = df[feat_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        model.predict_proba(X)
        times.append(time.perf_counter() - t0)
    mean_s = float(np.mean(times))
    return {
        "n_rows": len(X),
        "mean_s": mean_s,
        "std_s": float(np.std(times)),
        "throughput_rows_per_s": len(X) / mean_s if mean_s > 0 else None,
        "per_row_ms": (mean_s / len(X) * 1000) if len(X) > 0 else None,
        "n_repeats": n_repeats,
    }