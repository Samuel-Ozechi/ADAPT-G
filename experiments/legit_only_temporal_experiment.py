#!/usr/bin/env python3
"""
Legitimate-only temporal anomaly-detection feasibility harness.

The target label is used ONLY for final evaluation. Training, preprocessing,
feature fitting, and threshold calibration use legitimate transactions only.

Datasets:
  --dataset aml
  --dataset ieee_cis
  --dataset handbook

This is a first feasibility implementation, not the final proposed architecture:
  * behavioural model: MLP reconstruction autoencoder
  * graph/relationship model: causal entity-history features + Isolation Forest
  * proposed unsupervised score: mean of calibration-percentile behavioural
    and graph anomaly scores
  * baselines: Isolation Forest on all features, behavioural autoencoder,
    graph Isolation Forest

No fraud classifier is trained.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import OneClassSVM

LOG = logging.getLogger("legit_only_experiment")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Legitimate-only temporal fraud anomaly experiment")
    p.add_argument("--dataset", required=True, choices=["aml", "ieee_cis", "handbook", "all"])
    p.add_argument("--data-root", type=Path, default=Path("experiments/data"))
    p.add_argument("--handbook-file", type=Path, default=None,
                   help="Optional concatenated Handbook CSV. Otherwise reads daily .pkl files.")
    p.add_argument("--output-dir", type=Path, default=Path("experiments/results/legit_only"))
    p.add_argument("--train-frac", type=float, default=0.60)
    p.add_argument("--cal-frac", type=float, default=0.20)
    p.add_argument("--target-fpr", type=float, default=0.001,
                   help="Calibration target FPR; default 0.1%%.")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--max-train", type=int, default=250_000,
                   help="Cap normal training rows for the first feasibility run; 0 means no cap.")
    p.add_argument("--max-test", type=int, default=0,
                   help="Optional cap on test rows (0 means no cap; avoid for final results).")
    p.add_argument("--run-ocsvm", action="store_true",
                   help="Run additional One-Class SVM baseline; can be slow.")
    p.add_argument("--ocsvm-max-train", type=int, default=20_000)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def _require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset path not found: {path}")


def _safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def load_aml(root: Path) -> pd.DataFrame:
    folder = root / "aml"
    trans = folder / "HI-Small_Trans.csv"
    _require(trans)
    df = pd.read_csv(trans, low_memory=False)
    required = ["Timestamp", "From Bank", "Account", "To Bank", "Account.1",
                "Amount Received", "Amount Paid", "Payment Format", "Is Laundering"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"AML file missing columns {missing}. Actual columns: {list(df.columns)}")

    df["event_time"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["label"] = pd.to_numeric(df["Is Laundering"], errors="coerce").fillna(0).astype(int)
    df["amount"] = _safe_num(df["Amount Paid"]).fillna(_safe_num(df["Amount Received"]))
    df["sender"] = df["From Bank"].astype(str) + "::" + df["Account"].astype(str)
    df["receiver"] = df["To Bank"].astype(str) + "::" + df["Account.1"].astype(str)
    df["cat_payment_format"] = df["Payment Format"].astype("string")
    df["cat_currency_paid"] = df.get("Payment Currency", pd.Series("NA", index=df.index)).astype("string")
    df["cat_currency_received"] = df.get("Receiving Currency", pd.Series("NA", index=df.index)).astype("string")
    df["num_amount_received"] = _safe_num(df["Amount Received"])
    df["num_amount_paid"] = _safe_num(df["Amount Paid"])
    # Bank identifiers are categorical, not continuous quantities.
    df["cat_from_bank"] = df["From Bank"].astype("string")
    df["cat_to_bank"] = df["To Bank"].astype("string")
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    return df[["row_id", "event_time", "label", "amount", "sender", "receiver",
               "cat_payment_format", "cat_currency_paid", "cat_currency_received",
               "cat_from_bank", "cat_to_bank", "num_amount_received", "num_amount_paid"]]


def load_ieee(root: Path) -> pd.DataFrame:
    folder = root / "ieee_cis"
    tx_path, id_path = folder / "train_transaction.csv", folder / "train_identity.csv"
    _require(tx_path)
    tx = pd.read_csv(tx_path, low_memory=False)
    if "isFraud" not in tx or "TransactionDT" not in tx:
        raise ValueError("IEEE transaction file must contain TransactionDT and isFraud.")
    if id_path.exists():
        identity = pd.read_csv(id_path, low_memory=False)
        tx = tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    # Merging the wide transaction and identity tables can leave many small
    # pandas blocks. Copy once to consolidate them before adding derived fields.
    tx = tx.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True).copy()
    tx["event_time"] = pd.to_numeric(tx["TransactionDT"], errors="coerce")
    tx["label"] = pd.to_numeric(tx["isFraud"], errors="coerce").fillna(0).astype(int)
    tx["row_id"] = tx["TransactionID"].astype("int64")
    tx["amount"] = _safe_num(tx.get("TransactionAmt", pd.Series(np.nan, index=tx.index)))
    # Preserve a compact, interpretable feature set for the initial pilot.
    num_cols = [c for c in ["TransactionAmt", "dist1", "dist2", "C1", "C2", "C3", "C5",
                            "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
                            "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9"] if c in tx]
    cat_cols = [c for c in ["ProductCD", "card1", "card2", "card3", "card4", "card5",
                            "card6", "addr1", "addr2", "P_emaildomain", "R_emaildomain",
                            "DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"] if c in tx]
    out = tx[["row_id", "event_time", "label", "amount"]].copy()
    for c in num_cols:
        out[f"num_{c}"] = _safe_num(tx[c])
    for c in cat_cols:
        out[f"cat_{c}"] = tx[c].astype("string")
    # Use selected shared keys to construct causal proxy-entity histories.
    for c in ["card1", "card2", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo"]:
        if c in tx:
            out[f"entity_{c}"] = tx[c].astype("string")
    return out


def load_handbook(root: Path, csv_path: Path | None) -> pd.DataFrame:
    if csv_path:
        _require(csv_path)
        raw = pd.read_csv(csv_path, low_memory=False)
    else:
        folder = root / "handbook"
        _require(folder)
        files = sorted(folder.rglob("*.pkl"))
        if not files:
            raise FileNotFoundError(
                f"No Handbook daily .pkl files in {folder}. Download/generate the official "
                "simulated-data-raw repository or pass --handbook-file."
            )
        parts = [pd.read_pickle(f) for f in files]
        raw = pd.concat(parts, ignore_index=True)
    required = ["TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_FRAUD"]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError(f"Handbook data missing columns {missing}. Actual columns: {list(raw.columns)}")
    raw = raw.sort_values(["TX_DATETIME"], kind="mergesort").reset_index(drop=True)
    out = pd.DataFrame({
        "row_id": raw["TRANSACTION_ID"] if "TRANSACTION_ID" in raw else np.arange(len(raw)),
        "event_time": pd.to_datetime(raw["TX_DATETIME"], errors="coerce"),
        "label": pd.to_numeric(raw["TX_FRAUD"], errors="coerce").fillna(0).astype(int),
        "amount": _safe_num(raw["TX_AMOUNT"]),
        "num_amount": _safe_num(raw["TX_AMOUNT"]),
        "entity_customer": raw["CUSTOMER_ID"].astype("string"),
        "entity_terminal": raw["TERMINAL_ID"].astype("string"),
    })
    # TX_FRAUD_SCENARIO is deliberately excluded from features.
    return out


def add_causal_entity_history(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create prior-only frequency/amount history for entity keys."""
    out = df.copy()
    entity_cols = [c for c in out.columns if c.startswith(("entity_",))] + [
        c for c in ["sender", "receiver"] if c in out.columns
    ]
    graph_cols: list[str] = []
    amount = _safe_num(out["amount"]).fillna(0.0)
    for col in entity_cols:
        key = out[col].astype("string").fillna("__MISSING__")
        # Groupby cumcount/cumsum are causal after chronological sorting:
        # shift by one so current transaction is not included in its own history.
        prior_count = key.groupby(key, sort=False).cumcount().astype("float32")
        cumulative = amount.groupby(key, sort=False).cumsum()
        prior_sum = cumulative - amount
        prior_mean = prior_sum / prior_count.replace(0, np.nan)
        count_name = f"graph_prior_count_{col}"
        mean_name = f"graph_prior_mean_amount_{col}"
        out[count_name] = prior_count
        out[mean_name] = prior_mean.astype("float32")
        graph_cols.extend([count_name, mean_name])
    # Directed transfer relationship features for AML.
    if "sender" in out and "receiver" in out:
        pair = out["sender"].astype("string") + "=>" + out["receiver"].astype("string")
        out["graph_prior_pair_count"] = pair.groupby(pair, sort=False).cumcount().astype("float32")
        graph_cols.append("graph_prior_pair_count")
    return out, graph_cols


def chronological_split(df: pd.DataFrame, train_frac: float, cal_frac: float):
    if not 0 < train_frac < 1 or not 0 < cal_frac < 1 or train_frac + cal_frac >= 1:
        raise ValueError("Require train-frac > 0, cal-frac > 0 and train-frac + cal-frac < 1.")
    df = df.sort_values("event_time", kind="mergesort").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + cal_frac))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


def make_preprocessor(frame: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    numeric = [c for c in feature_cols if c.startswith(("num_", "graph_")) or c == "amount"]
    categorical = [c for c in feature_cols if c.startswith("cat_")]
    transformers = []
    if numeric:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", RobustScaler(quantile_range=(5, 95))),
        ])
        transformers.append(("num", num_pipe, numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(missing_values=pd.NA, strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25, max_categories=40,
                                     sparse_output=True)),
        ])
        transformers.append(("cat", cat_pipe, categorical))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)


def cap_indices(indices: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if limit and len(indices) > limit:
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(indices, size=limit, replace=False))
    return indices


def fit_autoencoder_score(x_train, x_eval, seed: int):
    # MLPRegressor used as a compact reconstruction autoencoder for feasibility.
    model = MLPRegressor(
        hidden_layer_sizes=(64, 24, 64), activation="relu", solver="adam",
        alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
        max_iter=40, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=6, random_state=seed, verbose=False,
    )
    model.fit(x_train, x_train)
    pred = model.predict(x_eval)
    return np.mean(np.square(np.asarray(x_eval) - pred), axis=1)


def fit_iforest_score(x_train, x_eval, seed: int, n_estimators: int):
    model = IsolationForest(
        n_estimators=n_estimators, max_samples="auto", contamination="auto",
        n_jobs=-1, random_state=seed,
    )
    model.fit(x_train)
    return -model.score_samples(x_eval)


def fit_ocsvm_score(x_train, x_eval, seed: int):
    # RobustScaler is already applied. Subsample before fitting for tractability.
    model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
    model.fit(x_train)
    return -model.decision_function(x_eval).ravel()


def percentile_scores(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    ref = np.sort(np.asarray(reference, dtype=float))
    return np.searchsorted(ref, values, side="right") / max(1, len(ref))


def threshold_at_fpr(cal_scores: np.ndarray, target_fpr: float) -> float:
    if not 0 < target_fpr < 1:
        raise ValueError("--target-fpr must be between 0 and 1.")
    # 'higher' avoids selecting a threshold below the empirical upper tail.
    try:
        return float(np.quantile(cal_scores, 1 - target_fpr, method="higher"))
    except TypeError:  # NumPy < 1.22
        return float(np.quantile(cal_scores, 1 - target_fpr, interpolation="higher"))


def evaluate(name: str, y: np.ndarray, scores: np.ndarray, cal_scores: np.ndarray,
             target_fpr: float) -> dict:
    threshold = threshold_at_fpr(cal_scores, target_fpr)
    pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "model": name,
        "n_test": int(len(y)),
        "fraud_count": int(y.sum()),
        "test_prevalence": float(y.mean()),
        "threshold_calibrated_on_legitimate_only": threshold,
        "target_fpr": target_fpr,
        "test_fpr": float(fp / max(1, fp + tn)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auprc": float(average_precision_score(y, scores)) if len(np.unique(y)) > 1 else None,
        "auroc": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else None,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }
    return result


def run_one(dataset: str, args: argparse.Namespace) -> list[dict]:
    LOG.info("Loading %s", dataset)
    if dataset == "aml":
        df = load_aml(args.data_root)
    elif dataset == "ieee_cis":
        df = load_ieee(args.data_root)
    elif dataset == "handbook":
        df = load_handbook(args.data_root, args.handbook_file)
    else:
        raise ValueError(dataset)

    df = df.dropna(subset=["event_time"]).copy()
    df["label"] = df["label"].astype(int)
    df, graph_cols = add_causal_entity_history(df)
    train, cal, test = chronological_split(df, args.train_frac, args.cal_frac)

    # Labels are used here only to select legitimate rows for fitting/calibration.
    train_normal = train.index[train["label"].to_numpy() == 0].to_numpy()
    cal_normal = cal.index[cal["label"].to_numpy() == 0].to_numpy()
    if len(train_normal) < 100 or len(cal_normal) < 100:
        raise ValueError("Insufficient legitimate rows in training/calibration partitions.")

    # Keep a global positional index to select rows after split.
    # Reset indices above are not required: use .loc with original split indexes.
    train_normal = cap_indices(train_normal, args.max_train, args.random_state)
    feature_cols = [
        c for c in df.columns
        if c.startswith(("num_", "cat_", "entity_", "graph_"))
        or c in ["amount"]
    ]
    # Raw entity keys are graph identifiers, not one-hot model inputs.
    feature_cols = [c for c in feature_cols if not c.startswith("entity_")]
    behaviour_cols = [c for c in feature_cols if not c.startswith("graph_")]
    graph_feature_cols = [c for c in graph_cols]

    pre_all = make_preprocessor(df, feature_cols)
    pre_beh = make_preprocessor(df, behaviour_cols)
    pre_graph = make_preprocessor(df, graph_feature_cols)

    LOG.info("%s rows: total=%d train=%d calibration=%d test=%d train_legit=%d cal_legit=%d",
             dataset, len(df), len(train), len(cal), len(test), len(train_normal), len(cal_normal))

    # Fit transformations on legitimate training rows only.
    x_train_all = pre_all.fit_transform(df.loc[train_normal, feature_cols])
    x_cal_all = pre_all.transform(cal.loc[cal["label"] == 0, feature_cols])
    x_test_all = pre_all.transform(test[feature_cols])

    x_train_beh = pre_beh.fit_transform(df.loc[train_normal, behaviour_cols])
    x_cal_beh = pre_beh.transform(cal.loc[cal["label"] == 0, behaviour_cols])
    x_test_beh = pre_beh.transform(test[behaviour_cols])

    x_train_graph = pre_graph.fit_transform(df.loc[train_normal, graph_feature_cols])
    x_cal_graph = pre_graph.transform(cal.loc[cal["label"] == 0, graph_feature_cols])
    x_test_graph = pre_graph.transform(test[graph_feature_cols])

    # MLP reconstruction requires dense matrices. Limit dimensions and rows to keep
    # this first pass tractable; graph and one-hot matrices are capped in width.
    def dense(x):
        if hasattr(x, "toarray"):
            x = x.toarray()
        return np.asarray(x, dtype=np.float32)

    x_train_beh_d, x_cal_beh_d, x_test_beh_d = map(dense, (x_train_beh, x_cal_beh, x_test_beh))
    if x_train_beh_d.shape[1] > 600:
        x_train_beh_d = x_train_beh_d[:, :600]
        x_cal_beh_d = x_cal_beh_d[:, :600]
        x_test_beh_d = x_test_beh_d[:, :600]

    LOG.info("Fitting Isolation Forest on all features")
    if_all_cal = fit_iforest_score(x_train_all, x_cal_all, args.random_state, args.n_estimators)
    if_all_test = fit_iforest_score(x_train_all, x_test_all, args.random_state, args.n_estimators)

    LOG.info("Fitting behavioural autoencoder")
    ae_cal = fit_autoencoder_score(x_train_beh_d, x_cal_beh_d, args.random_state)
    ae_test = fit_autoencoder_score(x_train_beh_d, x_test_beh_d, args.random_state)

    LOG.info("Fitting graph-feature Isolation Forest")
    graph_cal = fit_iforest_score(x_train_graph, x_cal_graph, args.random_state, args.n_estimators)
    graph_test = fit_iforest_score(x_train_graph, x_test_graph, args.random_state, args.n_estimators)

    # Proposed unsupervised score: equal-weight fusion of normal-reference
    # percentile ranks. This does NOT fuse supervised fraud probabilities.
    ae_cal_pct = percentile_scores(ae_cal, ae_cal)
    ae_test_pct = percentile_scores(ae_cal, ae_test)
    graph_cal_pct = percentile_scores(graph_cal, graph_cal)
    graph_test_pct = percentile_scores(graph_cal, graph_test)
    proposed_cal = 0.5 * ae_cal_pct + 0.5 * graph_cal_pct
    proposed_test = 0.5 * ae_test_pct + 0.5 * graph_test_pct

    y_test = test["label"].to_numpy(dtype=int)
    if args.max_test and len(test) > args.max_test:
        # Deterministic contiguous prefix preserves temporal order.
        test = test.iloc[:args.max_test].copy()
        y_test = test["label"].to_numpy(dtype=int)
        x_test_all = x_test_all[:len(test)]
        x_test_beh_d = x_test_beh_d[:len(test)]
        x_test_graph = x_test_graph[:len(test)]
        ae_test = ae_test[:len(test)]
        graph_test = graph_test[:len(test)]
        if_all_test = if_all_test[:len(test)]
        ae_test_pct = ae_test_pct[:len(test)]
        graph_test_pct = graph_test_pct[:len(test)]
        proposed_test = proposed_test[:len(test)]

    rows = []
    rows.append(evaluate("isolation_forest_all_features", y_test, if_all_test, if_all_cal, args.target_fpr))
    rows.append(evaluate("behavioural_autoencoder", y_test, ae_test, ae_cal, args.target_fpr))
    rows.append(evaluate("graph_history_isolation_forest", y_test, graph_test, graph_cal, args.target_fpr))
    rows.append(evaluate("proposed_behaviour_graph_novelty", y_test, proposed_test, proposed_cal, args.target_fpr))

    if args.run_ocsvm:
        LOG.info("Fitting One-Class SVM (may take time)")
        limit = min(args.ocsvm_max_train, x_train_all.shape[0])
        rng = np.random.default_rng(args.random_state)
        idx = np.sort(rng.choice(x_train_all.shape[0], limit, replace=False))
        oc_cal = fit_ocsvm_score(x_train_all[idx], x_cal_all, args.random_state)
        oc_test = fit_ocsvm_score(x_train_all[idx], x_test_all[:len(y_test)], args.random_state)
        rows.append(evaluate("one_class_svm_all_features", y_test, oc_test, oc_cal, args.target_fpr))

    for row in rows:
        row["dataset"] = dataset
        row["train_rows"] = int(len(train))
        row["train_legitimate_rows_used"] = int(len(train_normal))
        row["calibration_rows"] = int(len(cal))
        row["calibration_legitimate_rows"] = int((cal["label"] == 0).sum())
        row["test_start"] = str(test["event_time"].min())
        row["test_end"] = str(test["event_time"].max())
    return rows


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = ["aml", "handbook", "ieee_cis"] if args.dataset == "all" else [args.dataset]
    all_results: list[dict] = []
    for dataset in datasets:
        try:
            results = run_one(dataset, args)
            all_results.extend(results)
            out = args.output_dir / f"{dataset}_results.csv"
            pd.DataFrame(results).to_csv(out, index=False)
            LOG.info("Saved %s", out)
        except Exception:
            LOG.exception("Dataset %s failed", dataset)
            if args.dataset != "all":
                raise
    if all_results:
        combined = args.output_dir / "combined_results.csv"
        pd.DataFrame(all_results).to_csv(combined, index=False)
        (args.output_dir / "combined_results.json").write_text(
            json.dumps(all_results, indent=2), encoding="utf-8"
        )
        LOG.info("Saved combined results to %s", combined)


if __name__ == "__main__":
    main()
