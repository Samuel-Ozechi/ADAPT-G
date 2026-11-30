"""Feature preprocessing for generative models.

Restricts to a compact set of features known to be predictive (from AG-006
LightGBM), so the feasibility study is tractable and conservative.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


GEN_NUM_COLS = (
    "TransactionAmt", "card1", "card2",
    "addr1", "addr2",
    "D1", "D2", "D10", "D15",
    "C1", "C13", "C14",
)
GEN_CAT_COLS = (
    "ProductCD", "card4", "card6", "P_emaildomain_top",
)


@dataclass
class GeneratorPreprocessor:
    num_cols: tuple[str, ...] = GEN_NUM_COLS
    cat_cols: tuple[str, ...] = GEN_CAT_COLS
    top_email_domains: list[str] = field(default_factory=list)
    cat_vocabs: dict[str, list[str]] = field(default_factory=dict)
    num_means: dict[str, float] = field(default_factory=dict)
    num_stds: dict[str, float] = field(default_factory=dict)
    num_medians: dict[str, float] = field(default_factory=dict)

    def fit(self, real_fraud: pd.DataFrame) -> "GeneratorPreprocessor":
        df = real_fraud.copy()
        # Collapse email to top-K + OTHER (deterministic ordering).
        top = df["P_emaildomain"].fillna("__MISSING__").value_counts().head(20).index.tolist()
        self.top_email_domains = top
        df["P_emaildomain_top"] = df["P_emaildomain"].fillna("__MISSING__")
        df.loc[~df["P_emaildomain_top"].isin(top), "P_emaildomain_top"] = "__OTHER__"

        for c in self.num_cols:
            s = pd.to_numeric(df[c], errors="coerce")
            m = float(s.median()) if not s.dropna().empty else 0.0
            self.num_medians[c] = m
            filled = s.fillna(m)
            self.num_means[c] = float(filled.mean())
            std = float(filled.std(ddof=0))
            self.num_stds[c] = std if std > 1e-9 else 1.0

        for c in self.cat_cols:
            vals = df[c].astype("string").fillna("__MISSING__").value_counts().index.tolist()
            self.cat_vocabs[c] = list(vals)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return float32 array (n, n_num + sum(cat_cardinalities)), all in [0,1] or
        standardized numeric. The first self.num_cols columns are standardized numerics.
        """
        out_parts = []
        for c in self.num_cols:
            s = pd.to_numeric(df[c], errors="coerce").fillna(self.num_medians[c])
            out_parts.append(((s - self.num_means[c]) / self.num_stds[c]).to_numpy(np.float32))
        num_mat = np.stack(out_parts, axis=1)

        cat_mats = []
        df2 = df.copy()
        if "P_emaildomain" in df2.columns:
            df2["P_emaildomain_top"] = df2["P_emaildomain"].fillna("__MISSING__")
            df2.loc[~df2["P_emaildomain_top"].isin(self.top_email_domains), "P_emaildomain_top"] = "__OTHER__"
        for c in self.cat_cols:
            vocab = self.cat_vocabs[c]
            s = df2[c].astype("string").fillna("__MISSING__") if c in df2.columns else pd.Series(["__MISSING__"] * len(df2))
            idx = s.map({v: i for i, v in enumerate(vocab)}).fillna(0).astype(int).to_numpy()
            onehot = np.zeros((len(df2), len(vocab)), dtype=np.float32)
            onehot[np.arange(len(df2)), idx] = 1.0
            cat_mats.append(onehot)

        return np.concatenate([num_mat] + cat_mats, axis=1)

    def inverse_transform(self, X: np.ndarray) -> pd.DataFrame:
        """Convert a float array back to a DataFrame with real-valued columns.

        Numerics: reverse standardization.
        Categoricals: argmax over the block, mapped to the trained vocab.
        """
        n = X.shape[0]
        num_mat = X[:, : len(self.num_cols)]
        cols = {}
        for i, c in enumerate(self.num_cols):
            cols[c] = num_mat[:, i] * self.num_stds[c] + self.num_means[c]

        offset = len(self.num_cols)
        for c in self.cat_cols:
            k = len(self.cat_vocabs[c])
            block = X[:, offset:offset + k]
            idx = block.argmax(axis=1)
            vocab = self.cat_vocabs[c]
            cols[c] = [vocab[i] for i in idx]
            offset += k

        df = pd.DataFrame(cols)
        # Restore P_emaildomain from top version.
        if "P_emaildomain_top" in df.columns:
            df["P_emaildomain"] = df["P_emaildomain_top"]
        return df