"""Versioned catalog of perturbations for the robustness suite.

Each entry declares:
- name, description, category
- label_preservation: "yes" with justification, or "conditional"
- domain_constraints: bounds/rules the transformation respects
- threat_model_coverage: which attacker capability is probed
- applies_to: "both" | "lightgbm" | "unified"
"""
from __future__ import annotations

from dataclasses import dataclass


CATALOG_VERSION = "1.0"


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    description: str
    category: str
    label_preservation: str
    domain_constraints: str
    threat_model_coverage: str
    applies_to: str = "both"
    params: dict = None


PERTURBATION_CATALOG: dict[str, PerturbationSpec] = {
    "gaussian_noise_amount": PerturbationSpec(
        name="gaussian_noise_amount",
        description="Add Gaussian noise to TransactionAmt with std = 5% of train std.",
        category="feature_noise",
        label_preservation="yes — true amount is invariant to measurement noise",
        domain_constraints="Noise clipped so perturbed amount stays > 0.",
        threat_model_coverage="mutable feature perturbation within plausible bounds",
        applies_to="both",
        params={"noise_frac_of_std": 0.05},
    ),
    "gaussian_noise_time": PerturbationSpec(
        name="gaussian_noise_time",
        description="Add Gaussian jitter to TransactionDT with std = 1% of inter-arrival median.",
        category="feature_noise",
        label_preservation="yes — true time is invariant to jitter",
        domain_constraints="Jitter bounded to ±5 minutes; no future time leakage.",
        threat_model_coverage="mutable feature perturbation within plausible bounds",
        applies_to="both",
        params={"jitter_seconds": 300},
    ),
    "categorical_swap_domain": PerturbationSpec(
        name="categorical_swap_domain",
        description="Swap P_emaildomain to a random different domain from the top-20.",
        category="feature_noise",
        label_preservation="yes — fraud status is independent of email domain",
        domain_constraints="Only swaps within top-20 domains; no __OTHER__ swaps.",
        threat_model_coverage="attacker changes email channel",
        applies_to="both",
    ),
    "random_missing_5pct": PerturbationSpec(
        name="random_missing_5pct",
        description="Randomly mask 5% of numeric features to NaN.",
        category="missingness",
        label_preservation="yes — missingness does not change fraud status",
        domain_constraints="Per-row mask fraction ≤ 5%; imputer handles at eval time.",
        threat_model_coverage="partial feature unavailability",
        applies_to="both",
        params={"pct": 0.05},
    ),
    "random_missing_20pct": PerturbationSpec(
        name="random_missing_20pct",
        description="Randomly mask 20% of numeric features to NaN.",
        category="missingness",
        label_preservation="yes — missingness does not change fraud status",
        domain_constraints="Per-row mask fraction ≤ 20%; imputer handles at eval time.",
        threat_model_coverage="substantial feature unavailability",
        applies_to="both",
        params={"pct": 0.20},
    ),
    "time_shift_forward": PerturbationSpec(
        name="time_shift_forward",
        description="Shift all test TransactionDT forward by 7 days (in seconds).",
        category="temporal",
        label_preservation="yes — fraud status depends on history, not absolute time",
        domain_constraints="Shift is uniform; relative ordering preserved.",
        threat_model_coverage="temporal distribution shift",
        applies_to="both",
        params={"shift_seconds": 7 * 86400},
    ),
    "drop_identity": PerturbationSpec(
        name="drop_identity",
        description="Set identity columns to NaN (simulates missing identity table).",
        category="relational",
        label_preservation="yes — fraud status independent of identity presence",
        domain_constraints="Only identity_ columns affected; transaction columns untouched.",
        threat_model_coverage="partial context unavailability",
        applies_to="both",
    ),
    "sparse_graph": PerturbationSpec(
        name="sparse_graph",
        description="Truncate graph snapshots to k=1 hop (reduces neighbourhood size).",
        category="relational",
        label_preservation="yes — semantics preserved, less context",
        domain_constraints="Only applies to unified model graph branch.",
        threat_model_coverage="relational context stress",
        applies_to="unified",
    ),
}


def get_perturbation(name: str) -> PerturbationSpec:
    if name not in PERTURBATION_CATALOG:
        raise KeyError(f"unknown perturbation: {name}")
    return PERTURBATION_CATALOG[name]


def get_by_category(category: str) -> list[PerturbationSpec]:
    return [s for s in PERTURBATION_CATALOG.values() if s.category == category]