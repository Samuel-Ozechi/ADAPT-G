"""
BAF Suitability Check (script 09)

Question: is BAF a valid testbed for "learn the direction of fraud evolution and
use it to improve detection of future fraud" (target: +0.02 PR-AUC)?

For BAF to be suitable, BOTH must hold:
  (1) COST    - a model trained on older data is measurably worse on newer data
                (otherwise there is nothing for an evolution-aware method to recover).
  (2) DIRECTION - the drift is FRAUD-SPECIFIC (not just global covariate drift that
                hits legit rows too) and CONSISTENT across time (so it can be extrapolated).

Sections (run any subset with --sections):
  rolling : A. Rolling-origin staleness curve. Train on month s, test on month t > s,
               size-matched to an in-month ceiling. Cost vs gap, with bootstrap CIs.
  domain  : B1. Domain classifiers (window a vs window b), separately for fraud rows
               and legit rows, sample-size matched. Fraud AUC >> legit AUC means
               fraud-specific drift; similar AUCs means global drift.
            B2. Per-feature difference-in-differences: (fraud shift) - (legit shift),
               standardised, with z-scores.
            B3. Consistency of the monthly fraud-specific drift vector (cosine between
               successive deltas) against a label-permutation null.
  oracle  : C. Corrected headroom check on W0/W1/W2 (same windows as script 08), adding
               size-matched W1, the expanding window (W0+W1), a negatives-only oracle and a
               matched "more positives" control. The fraud-only oracle is kept but flagged
               CONFOUNDED (see note in output).

Methodological notes
  - No statistic used by the models is fit on test data. Hyperparameters are tuned on the
    first three months only (train months 0-1, validate month 2); rolling-origin test months
    start after that, and oracle test set T lies in W2 (months 5-7).
  - Missing values: columns listed in MISSING_NEG_COLS have negative values mapped to NaN
    (my recollection of the BAF datasheet - the script prints an audit of every numeric
    column that contains negatives so you can verify). NaN is passed to LightGBM natively,
    never median-imputed, so missingness stays visible to the model.
  - Categorical columns are used (script 05-07 silently dropped them).
  - Scores of a model are averaged over --n-seeds bagged LightGBM fits (row/col subsampling
    makes seeds matter, unlike script 08 where seeds were near-identical).
  - Uncertainty is a paired bootstrap over the TEST rows (the dominant noise source),
    not the seed spread.
  - The drift matrix used in B2/B3 is standardised globally. It is descriptive only and is
    never fed to a model.

Usage:
  python 09_baf_suitability_check.py --data data/baf/Base.csv
  python 09_baf_suitability_check.py --data data/baf/Base.csv --n-seeds 1 --n-boot 30 --no-tune   # quick pass
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_LGB = False

DATA_DIR = Path(__file__).parent / "data" / "baf"
LABEL = "fraud_bool"
MONTH = "month"

# Columns where BAF encodes "missing" as a negative value (verify with the audit printout).
MISSING_NEG_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
    "intended_balcon_amount",
]


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def ensure_baf(path):
    if Path(path).exists():
        print(f"Found BAF at {path}")
        return Path(path)
    print("=" * 70)
    print("BAF dataset not found.")
    print("Download from: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022")
    print("Place Base.csv in: experiments/data/baf/")
    print("=" * 70)
    sys.exit(1)


def load_and_prepare(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns; months {df[MONTH].min()}..{df[MONTH].max()}; "
          f"fraud rate {df[LABEL].mean()*100:.2f}%")

    feat = [c for c in df.columns if c not in (LABEL, MONTH)]
    cat_cols = [c for c in feat if not pd.api.types.is_numeric_dtype(df[c])]
    num_cols = [c for c in feat if c not in cat_cols]

    # Audit: which numeric columns contain negatives, and do we treat them as missing?
    print("\nNegative-value audit (numeric columns):")
    any_neg = False
    for c in num_cols:
        share = float((df[c] < 0).mean())
        if share > 0:
            any_neg = True
            flag = "-> treated as MISSING" if c in MISSING_NEG_COLS else "-> left as numeric (check!)"
            print(f"  {c:<34s} {share*100:6.2f}% negative  {flag}")
    if not any_neg:
        print("  (none)")
    for c in MISSING_NEG_COLS:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan

    const = [c for c in feat if df[c].nunique(dropna=False) <= 1]
    if const:
        print(f"Dropping constant columns: {const}")
    feat = [c for c in feat if c not in const]
    cat_cols = [c for c in cat_cols if c not in const]
    num_cols = [c for c in num_cols if c not in const]

    for c in cat_cols:
        df[c] = df[c].astype("category")

    drift_X, drift_names = build_drift_matrix(df, num_cols, cat_cols)

    if not HAVE_LGB:  # fallback: integer codes for categoricals
        for c in cat_cols:
            codes = df[c].cat.codes.astype("float32")
            codes[codes < 0] = np.nan
            df[c] = codes

    print(f"Model features: {len(feat)} ({len(cat_cols)} categorical); drift-matrix columns: {len(drift_names)}")
    return df, feat, drift_X, drift_names


def build_drift_matrix(df, num_cols, cat_cols):
    """Dense, globally standardised matrix for DESCRIPTIVE drift analysis only."""
    parts, names = [], []
    for c in num_cols:
        v = df[c].to_numpy(dtype=np.float32)
        nanm = np.isnan(v)
        if nanm.mean() > 0.01:
            parts.append(nanm.astype(np.float32))
            names.append(c + "__isnan")
        v = np.where(nanm, np.nanmedian(v), v)
        parts.append(v.astype(np.float32))
        names.append(c)
    for c in cat_cols:
        codes = df[c].cat.codes.to_numpy()
        for k, cat in enumerate(df[c].cat.categories):
            parts.append((codes == k).astype(np.float32))
            names.append(f"{c}={cat}")
    X = np.column_stack(parts).astype(np.float32)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-8] = 1.0
    return (X - mu) / sd, names


# --------------------------------------------------------------------------------------
# Models and metrics
# --------------------------------------------------------------------------------------
def fit_score(train, test, feat, params, n_seeds):
    """Seed-averaged predicted fraud scores for `test`."""
    scores = np.zeros(len(test), dtype=np.float64)
    ytr = train[LABEL].to_numpy()
    for sd in range(n_seeds):
        if HAVE_LGB:
            m = lgb.LGBMClassifier(
                n_estimators=params["n_estimators"], learning_rate=0.05,
                num_leaves=params["num_leaves"], min_child_samples=params["min_child_samples"],
                scale_pos_weight=params["pos_weight"], subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=sd, n_jobs=-1, verbose=-1,
            )
            m.fit(train[feat], ytr)
            scores += m.predict_proba(test[feat])[:, 1]
        else:  # pragma: no cover
            m = HistGradientBoostingClassifier(
                max_iter=params["n_estimators"], learning_rate=0.05,
                max_leaf_nodes=params["num_leaves"], min_samples_leaf=params["min_child_samples"],
                random_state=sd,
            )
            m.fit(train[feat], ytr, sample_weight=np.where(ytr == 1, params["pos_weight"], 1.0))
            scores += m.predict_proba(test[feat])[:, 1]
    return scores / n_seeds


def ap(y, s, w=None):
    return float(average_precision_score(y, s, sample_weight=w))


def tpr_at_fpr(y, s, target=0.05):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(target, fpr, tpr))


def ci(vals, lo=2.5, hi=97.5):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, lo)), float(np.percentile(vals, hi)))


def tune(by_month, months, feat, args):
    """Tune on months[0:2] -> validate months[2]. Never touches later months."""
    base = dict(n_estimators=args.n_estimators, num_leaves=31, min_child_samples=50, pos_weight=args.pos_weight)
    if args.no_tune:
        print(f"Skipping tuning; using {base}")
        return base
    train = pd.concat([by_month[m] for m in months[:2]])
    val = by_month[months[2]]
    yv = val[LABEL].to_numpy()
    best, best_ap = None, -1
    print(f"Tuning on months {months[:2]} -> validate month {months[2]} (8 configs)...")
    for nl in (15, 63):
        for mc in (20, 100):
            for pw in (1, 10):
                p = dict(n_estimators=args.n_estimators, num_leaves=nl, min_child_samples=mc, pos_weight=pw)
                a = ap(yv, fit_score(train, val, feat, p, 1))
                print(f"  leaves={nl:<3d} min_child={mc:<4d} pos_weight={pw:<3d} val PR-AUC={a:.4f}")
                if a > best_ap:
                    best, best_ap = p, a
    print(f"Chosen: {best} (val PR-AUC {best_ap:.4f})")
    return best


# --------------------------------------------------------------------------------------
# A. Rolling-origin staleness curve
# --------------------------------------------------------------------------------------
def rolling_origin(by_month, months, feat, params, args):
    first_test = args.first_test_month if args.first_test_month is not None else months[3]
    test_months = [m for m in months if m >= first_test]
    print(f"\nTest months: {test_months}; training months s < t; each stale model is subsampled to the")
    print("size of the in-month ceiling training set (half of month t), stratified.")
    res = {}
    for t in test_months:
        t0 = time.time()
        mt = by_month[t]
        B, A = train_test_split(mt, test_size=0.5, stratify=mt[LABEL], random_state=42 + int(t))
        entry = {"y": A[LABEL].to_numpy(), "scores": {}, "n_match": len(B)}
        entry["scores"]["ceiling"] = fit_score(B, A, feat, params, args.n_seeds)
        for s in months:
            if s >= t:
                continue
            ms = by_month[s]
            if len(ms) > len(B):
                ms, _ = train_test_split(ms, train_size=len(B), stratify=ms[LABEL], random_state=7 + int(s))
            entry["scores"][("stale", s)] = fit_score(ms, A, feat, params, args.n_seeds)
        if args.rolling_expanding:
            prior = pd.concat([by_month[s] for s in months if s < t])
            entry["scores"]["expanding"] = fit_score(prior, A, feat, params, args.n_seeds)
        res[t] = entry
        print(f"  month {t}: done in {time.time()-t0:.0f}s (test frauds: {int(entry['y'].sum())})")
    return res


def rolling_costs(res, weights=None, long_gap=3):
    """gap -> mean cost (ceiling AP - stale AP); per-pair table; ceilings; pooled cost over gaps >= long_gap."""
    by_gap, pairs = {}, {}
    for t, e in res.items():
        w = None if weights is None else weights[t]
        ap_c = ap(e["y"], e["scores"]["ceiling"], w)
        for key, sc in e["scores"].items():
            if isinstance(key, tuple):
                gap = t - key[1]
                cost = ap_c - ap(e["y"], sc, w)
                by_gap.setdefault(gap, []).append(cost)
                pairs[(key[1], t)] = (ap(e["y"], sc, w), cost)
    long_vals = [c for g, v in by_gap.items() if g >= long_gap for c in v]
    long_cost = float(np.mean(long_vals)) if long_vals else float("nan")
    return ({g: float(np.mean(v)) for g, v in by_gap.items()}, pairs,
            {t: ap(res[t]["y"], res[t]["scores"]["ceiling"], None) for t in res}, long_cost)


def rolling_report(res, args):
    point, pairs, ceilings, long_pt = rolling_costs(res, None, args.long_gap)
    rng = np.random.default_rng(args.seed)
    boots, long_boots = [], []
    print(f"\nBootstrapping rolling-origin costs ({args.n_boot} replicates)...")
    for _ in range(args.n_boot):
        weights = {t: np.bincount(rng.integers(0, len(e["y"]), len(e["y"])), minlength=len(e["y"]))
                   for t, e in res.items()}
        r = rolling_costs(res, weights, args.long_gap)
        boots.append(r[0])
        long_boots.append(r[3])
    gaps = sorted(point)

    print("\nA. Rolling-origin staleness cost = PR-AUC(in-month ceiling) - PR-AUC(stale, size-matched)")
    print("   Per pair (train month -> test month): stale PR-AUC [cost]")
    for t in sorted(res):
        row = "   test month {}: ceiling {:.4f} | ".format(t, ceilings[t])
        row += "  ".join(f"s={s}:{pairs[(s, t)][0]:.4f}[{pairs[(s, t)][1]:+.4f}]" for s in sorted(k[1] for k in res[t]["scores"] if isinstance(k, tuple)))
        print(row)
    print("\n   Mean cost by gap (months between training month and test month), 95% bootstrap CI:")
    out = {}
    for g in gaps:
        lo, hi = ci([b[g] for b in boots if g in b])
        out[g] = {"cost": point[g], "ci": [lo, hi]}
        print(f"   gap {g}: {point[g]:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    slopes = []
    for b in boots:
        gs = sorted(b)
        if len(gs) >= 2:
            slopes.append(np.polyfit(gs, [b[g] for g in gs], 1)[0])
    slope_pt = float(np.polyfit(gaps, [point[g] for g in gaps], 1)[0]) if len(gaps) >= 2 else float("nan")
    slo, shi = ci(slopes)
    print(f"   Slope of cost vs gap: {slope_pt:+.5f} per month  [{slo:+.5f}, {shi:+.5f}]")
    llo, lhi = ci(long_boots)
    print(f"   Pooled cost over gaps >= {args.long_gap} months (all such pairs): {long_pt:+.4f}  [{llo:+.4f}, {lhi:+.4f}]")
    print("   (Large gaps have few pairs, so single-gap CIs are wide; the pooled value is used in the verdict.)")
    return {"by_gap": out, "slope": {"point": slope_pt, "ci": [slo, shi]},
            "long_gap": {"min_gap": args.long_gap, "cost": long_pt, "ci": [llo, lhi]}, "ceilings": ceilings}


# --------------------------------------------------------------------------------------
# B. Fraud-specific drift
# --------------------------------------------------------------------------------------
def domain_models():
    if HAVE_LGB:
        return lambda seed: lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=15,
                                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                                               colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1)
    return lambda seed: HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=15, random_state=seed)


def domain_section(df, feat, windows, args):
    print("\nB1. Domain classifiers: can a model tell window a from window b?")
    print("    Fraud rows and legit rows are modelled separately, with the SAME number of rows per class,")
    print(f"    {args.domain_draws} random draws, 5-fold out-of-fold AUC. 0.5 = no drift; 1.0 = fully separable.")
    make = domain_models()
    results = {}
    for a, b in [("W0", "W1"), ("W1", "W2"), ("W0", "W2")]:
        da, db = df[windows[a]], df[windows[b]]
        n = int(min(da[LABEL].sum(), db[LABEL].sum(), args.domain_n))
        out = {}
        for cls, name in ((1, "fraud"), (0, "legit")):
            aucs, last_imp = [], None
            for r in range(args.domain_draws):
                sa = da[da[LABEL] == cls].sample(n, random_state=r)
                sb = db[db[LABEL] == cls].sample(n, random_state=1000 + r)
                X = pd.concat([sa[feat], sb[feat]])
                y = np.r_[np.zeros(n), np.ones(n)]
                clf = make(r)
                cv = StratifiedKFold(5, shuffle=True, random_state=r)
                p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
                aucs.append(roc_auc_score(y, p))
                if r == args.domain_draws - 1 and HAVE_LGB:
                    clf.fit(X, y)
                    imp = clf.booster_.feature_importance("gain")
                    last_imp = sorted(zip(feat, imp / max(imp.sum(), 1e-9)), key=lambda z: -z[1])[:5]
            out[name] = {"auc": float(np.mean(aucs)), "sd": float(np.std(aucs)), "top": last_imp}
        diff = out["fraud"]["auc"] - out["legit"]["auc"]
        out["fraud_minus_legit"] = float(diff)
        results[f"{a}->{b}"] = out
        print(f"    {a} vs {b} (n={n}/class): fraud AUC {out['fraud']['auc']:.3f}±{out['fraud']['sd']:.3f} | "
              f"legit AUC {out['legit']['auc']:.3f}±{out['legit']['sd']:.3f} | fraud-legit {diff:+.3f}")
        if out["fraud"]["top"]:
            print("      top drifting features (fraud): " + ", ".join(f"{k} ({v:.0%})" for k, v in out["fraud"]["top"]))
    return results


def did_section(drift_X, names, df, windows, args):
    print("\nB2. Per-feature difference-in-differences (standardised units):")
    print("    DiD = (fraud mean shift) - (legit mean shift); z = DiD / SE. Large |z| = fraud-specific drift.")
    y = df[LABEL].to_numpy() == 1
    results = {}
    for a, b in [("W0", "W1"), ("W1", "W2"), ("W0", "W2")]:
        stats = {}
        for cls, mask_cls in (("f", y), ("l", ~y)):
            for tag, w in (("a", windows[a].to_numpy()), ("b", windows[b].to_numpy())):
                X = drift_X[w & mask_cls]
                stats[cls + tag] = (X.mean(0), X.var(0, ddof=1) / len(X))
        d_f = stats["fb"][0] - stats["fa"][0]
        d_l = stats["lb"][0] - stats["la"][0]
        did = d_f - d_l
        se = np.sqrt(stats["fa"][1] + stats["fb"][1] + stats["la"][1] + stats["lb"][1])
        z = did / np.maximum(se, 1e-9)
        cos = float(d_f @ d_l / (np.linalg.norm(d_f) * np.linalg.norm(d_l) + 1e-12))
        n_sig = int((np.abs(z) > args.z_thr).sum())
        order = np.argsort(-np.abs(z))[:6]
        results[f"{a}->{b}"] = {
            "cos_fraud_vs_legit_shift": cos, "norm_fraud_shift": float(np.linalg.norm(d_f)),
            "norm_legit_shift": float(np.linalg.norm(d_l)), "norm_did": float(np.linalg.norm(did)),
            "n_sig": n_sig, "n_features": len(names),
            "top": [(names[i], float(d_f[i]), float(d_l[i]), float(z[i])) for i in order],
        }
        print(f"    {a}->{b}: cos(fraud shift, legit shift)={cos:+.2f} | ||fraud||={np.linalg.norm(d_f):.2f} "
              f"||legit||={np.linalg.norm(d_l):.2f} ||DiD||={np.linalg.norm(did):.2f} | "
              f"{n_sig}/{len(names)} features with |z|>{args.z_thr}")
        for i in order:
            print(f"       {names[i]:<40s} fraud {d_f[i]:+.3f}  legit {d_l[i]:+.3f}  z={z[i]:+.1f}")
    return results


def monthly_consistency(drift_X, df, months, args):
    print("\nB3. Is the monthly fraud-specific drift direction CONSISTENT over time?")
    print("    delta_m = DiD between month m and m+1. Statistic = mean cosine between delta_m and delta_{m+lag}.")
    print("    Null: shuffle fraud labels within each month (destroys fraud-specificity, keeps counts).")
    rng = np.random.default_rng(args.seed)
    month_arr = df[MONTH].to_numpy()
    y = df[LABEL].to_numpy() == 1
    idx = {m: np.where(month_arr == m)[0] for m in months}
    tot = {m: drift_X[idx[m]].sum(0) for m in months}
    nf = {m: int(y[idx[m]].sum()) for m in months}

    def month_means(fraud_idx_by_m):
        ff, ll = {}, {}
        for m in months:
            fi = fraud_idx_by_m[m]
            sf = drift_X[fi].sum(0)
            ff[m] = sf / len(fi)
            ll[m] = (tot[m] - sf) / (len(idx[m]) - len(fi))
        return ff, ll

    def stat(ff, ll, lag):
        deltas = [(ff[months[i + 1]] - ff[months[i]]) - (ll[months[i + 1]] - ll[months[i]])
                  for i in range(len(months) - 1)]
        cs = []
        for i in range(len(deltas) - lag):
            u, v = deltas[i], deltas[i + lag]
            cs.append(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)))
        return float(np.mean(cs)), cs

    obs_ff, obs_ll = month_means({m: idx[m][y[idx[m]]] for m in months})
    results = {}
    nulls = {1: [], 2: []}
    for _ in range(args.n_perm):
        perm = {m: rng.choice(idx[m], nf[m], replace=False) for m in months}
        ff, ll = month_means(perm)
        for lag in (1, 2):
            nulls[lag].append(stat(ff, ll, lag)[0])
    for lag in (1, 2):
        obs, per = stat(obs_ff, obs_ll, lag)
        nl = np.array(nulls[lag])
        p = float((1 + (nl >= obs).sum()) / (len(nl) + 1))
        results[f"lag{lag}"] = {"observed": obs, "null_mean": float(nl.mean()), "null_sd": float(nl.std()), "p": p, "per_pair": per}
        note = " (successive deltas share a month, so the null is negative-biased; compare to the null, not to 0)" if lag == 1 else ""
        print(f"    lag {lag}: observed {obs:+.3f} | null {nl.mean():+.3f}±{nl.std():.3f} | one-sided p={p:.3f}{note}")
    return results


# --------------------------------------------------------------------------------------
# C. Corrected oracle / headroom check
# --------------------------------------------------------------------------------------
def oracle_section(df, feat, params, windows, args):
    print("\nC. Corrected headroom check (test set T = stratified half of W2, months 5-7)")
    w0, w1, w2 = df[windows["W0"]], df[windows["W1"]], df[windows["W2"]]
    w2_train, T = train_test_split(w2, test_size=0.5, stratify=w2[LABEL], random_state=42)
    yT = T[LABEL].to_numpy()
    print(f"   W0 {len(w0)} rows / {int(w0[LABEL].sum())} fraud | W1 {len(w1)} / {int(w1[LABEL].sum())} | "
          f"W2_train {len(w2_train)} / {int(w2_train[LABEL].sum())} | T {len(T)} / {int(yT.sum())}")

    w1_matched, _ = train_test_split(w1, train_size=len(w2_train), stratify=w1[LABEL], random_state=11)
    n_pos = int(w2_train[LABEL].sum())
    w1_fraud = w1[w1[LABEL] == 1]
    boot_fraud = w1_fraud.iloc[np.random.default_rng(42).choice(len(w1_fraud), n_pos, replace=True)]
    setups = {
        "W0 -> T": w0,
        "W1 -> T": w1,
        "W0+W1 (expanding) -> T": pd.concat([w0, w1]),
        "W1 size-matched to W2_train -> T": w1_matched,
        "W2_train (in-window ceiling) -> T": w2_train,
        "W1 + W2_train (full oracle) -> T": pd.concat([w1, w2_train]),
        "W1 + W2_train negatives only -> T": pd.concat([w1, w2_train[w2_train[LABEL] == 0]]),
        "W1 + W2_train fraud only -> T [CONFOUNDED]": pd.concat([w1, w2_train[w2_train[LABEL] == 1]]),
        "W1 + bootstrapped W1 fraud (control) -> T": pd.concat([w1, boot_fraud]),
    }
    scores, table = {}, {}
    for name, tr in setups.items():
        t0 = time.time()
        scores[name] = fit_score(tr, T, feat, params, args.n_seeds)
        table[name] = {"ap": ap(yT, scores[name]), "tpr5": tpr_at_fpr(yT, scores[name]),
                       "n_train": len(tr), "n_fraud": int(tr[LABEL].sum())}
        print(f"   {name:<46s} PR-AUC {table[name]['ap']:.4f} | TPR@5%FPR {table[name]['tpr5']:.3f} | "
              f"train {len(tr)} rows, {table[name]['n_fraud']} fraud ({table[name]['n_fraud']/len(tr)*100:.2f}%)  [{time.time()-t0:.0f}s]")

    base = "W1 -> T"
    comparisons = {k: (k, base) for k in scores if k != base}
    comparisons["STALENESS COST (matched size): ceiling - W1 matched"] = ("W2_train (in-window ceiling) -> T", "W1 size-matched to W2_train -> T")
    rng = np.random.default_rng(args.seed)
    diffs = {k: [] for k in comparisons}
    print(f"\n   Paired bootstrap over T ({args.n_boot} replicates)...")
    for _ in range(args.n_boot):
        w = np.bincount(rng.integers(0, len(yT), len(yT)), minlength=len(yT))
        cache = {k: ap(yT, v, w) for k, v in scores.items()}
        for k, (a, b) in comparisons.items():
            diffs[k].append(cache[a] - cache[b])
    print("   Differences in PR-AUC on T (95% bootstrap CI). All lines are vs 'W1 -> T' except the STALENESS COST line:")
    out = {}
    for k, (a, b) in comparisons.items():
        pt = table[a]["ap"] - table[b]["ap"]
        lo, hi = ci(diffs[k])
        out[k] = {"diff": pt, "ci": [lo, hi]}
        print(f"     {k:<58s} {pt:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    full = out["W1 + W2_train (full oracle) -> T"]["diff"]
    neg = out["W1 + W2_train negatives only -> T"]["diff"]
    fr = out["W1 + W2_train fraud only -> T [CONFOUNDED]"]["diff"]
    print("\n   Decomposition of the full-oracle gain (vs W1 -> T):")
    print(f"     full real labels:  {full:+.4f}")
    print(f"     negatives only:    {neg:+.4f}")
    print(f"     fraud only:        {fr:+.4f}  <- CONFOUNDED: every added row is W2-era AND fraud, so the model can learn")
    print("                                       'W2-era signature = fraud'. A fraud-only generator whose output is shifted")
    print("                                       toward W2 while negatives stay at W1 faces the same shortcut.")
    return {"table": table, "diffs": out}


# --------------------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------------------
def verdict(results, args):
    tgt = args.target
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    cost_lines, cost_status = [], None

    cost_hi = cost_lo = cost_pt = None
    if "oracle" in results:
        d = results["oracle"]["diffs"]["STALENESS COST (matched size): ceiling - W1 matched"]
        cost_pt, (cost_lo, cost_hi) = d["diff"], d["ci"]
        cost_lines.append(f"size-matched staleness cost (W1 vs in-window): {cost_pt:+.4f} [{cost_lo:+.4f}, {cost_hi:+.4f}]")
    roll_hi = roll_lo = roll_pt = None
    if "rolling" in results:
        lg = results["rolling"]["long_gap"]
        roll_pt, (roll_lo, roll_hi) = lg["cost"], lg["ci"]
        cost_lines.append(f"rolling-origin cost pooled over gaps >= {lg['min_gap']} months: {roll_pt:+.4f} [{roll_lo:+.4f}, {roll_hi:+.4f}]")

    his = [x for x in (cost_hi, roll_hi) if x is not None]
    los = [x for x in (cost_lo, roll_lo) if x is not None]
    pts = [x for x in (cost_pt, roll_pt) if x is not None]
    if his:
        if max(his) < tgt:
            cost_status = "NO"
        elif min(los) >= tgt and min(pts) >= 2.5 * tgt:
            cost_status = "YES"
        else:
            cost_status = "MARGINAL"
    for l in cost_lines:
        print(f"  COST evidence: {l}")
    print(f"  Target gain = {tgt:.3f} PR-AUC. A method cannot recover more than the staleness cost.")
    print(f"  COST criterion (is there room?): {cost_status or 'not evaluated'}")

    dir_status = None
    if "domain" in results or "consistency" in results:
        specific = False
        if "did" in results:
            specific |= results["did"]["W1->W2"]["n_sig"] >= 3
        if "domain" in results:
            specific |= any(v["fraud_minus_legit"] >= 0.05 for v in results["domain"].values())
        consistent = False
        if "consistency" in results:
            consistent = results["consistency"]["lag2"]["p"] < 0.05
        print(f"  DIRECTION evidence: fraud-specific drift detected = {specific}; consistent over time (lag-2 p<0.05) = {consistent}")
        dir_status = "YES" if (specific and consistent) else ("PARTIAL" if (specific or consistent) else "NO")
        print(f"  DIRECTION criterion (can it be extrapolated?): {dir_status}")

    print()
    if cost_status == "NO":
        print("=> BAF (Base) is UNSUITABLE as the primary testbed: staleness costs less than the target gain,")
        print("   so even a perfect evolution-aware method could not reach +%.2f. Move to LAMDA / BODMAS, and keep" % tgt)
        print("   BAF as a documented negative case (drift present in features, but it barely hurts a strong detector).")
    elif cost_status == "YES" and dir_status == "YES":
        print("=> BAF is a VALID testbed. Next: delta-shift augmentation using the FRAUD-SPECIFIC delta (DiD), with")
        print("   negatives shifted consistently, compared against the matched controls in section C.")
    elif cost_status in ("YES", "MARGINAL"):
        print("=> BAF is MARGINAL/INCONCLUSIVE: there may be room, but fraud-specific consistent direction is not established.")
        print("   Try the delta-shift test only as a cheap check; do not invest in a diffusion generator on this evidence.")
    else:
        print("=> Not enough sections were run to reach a verdict; run with --sections rolling,domain,oracle.")


# --------------------------------------------------------------------------------------
def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--data", default=str(DATA_DIR / "Base.csv"))
    ap_.add_argument("--out", default="results_09_baf_suitability.json")
    ap_.add_argument("--sections", default="rolling,domain,oracle", help="comma list of: rolling,domain,oracle")
    ap_.add_argument("--n-seeds", type=int, default=2)
    ap_.add_argument("--n-boot", type=int, default=100)
    ap_.add_argument("--n-estimators", type=int, default=300)
    ap_.add_argument("--pos-weight", type=float, default=10.0, help="used only with --no-tune")
    ap_.add_argument("--no-tune", action="store_true")
    ap_.add_argument("--target", type=float, default=0.02, help="PR-AUC gain required (default 0.02)")
    ap_.add_argument("--first-test-month", type=int, default=None, help="default: 4th month (after tuning months)")
    ap_.add_argument("--long-gap", type=int, default=3, help="gaps >= this are pooled for the verdict")
    ap_.add_argument("--rolling-expanding", action="store_true", help="also fit all-prior-months models (slow)")
    ap_.add_argument("--w0-end", type=int, default=2)
    ap_.add_argument("--w1-end", type=int, default=4)
    ap_.add_argument("--domain-n", type=int, default=1500)
    ap_.add_argument("--domain-draws", type=int, default=5)
    ap_.add_argument("--n-perm", type=int, default=200)
    ap_.add_argument("--z-thr", type=float, default=3.5)
    ap_.add_argument("--seed", type=int, default=0)
    args = ap_.parse_args()
    sections = {s.strip() for s in args.sections.split(",")}

    path = ensure_baf(args.data)
    df, feat, drift_X, drift_names = load_and_prepare(path)
    months = [int(m) for m in sorted(df[MONTH].unique())]
    if len(months) < 5:
        print("Need at least 5 distinct months."); sys.exit(1)
    by_month = {m: df[df[MONTH] == m] for m in months}
    windows = {
        "W0": df[MONTH] <= args.w0_end,
        "W1": (df[MONTH] > args.w0_end) & (df[MONTH] <= args.w1_end),
        "W2": df[MONTH] > args.w1_end,
    }
    print("\nFraud rate by month: " + ", ".join(f"{m}:{by_month[m][LABEL].mean()*100:.2f}%" for m in months))
    print("Rows by month:       " + ", ".join(f"{m}:{len(by_month[m])}" for m in months))
    print("Fraud count by month: " + ", ".join(f"{m}:{int(by_month[m][LABEL].sum())}" for m in months))

    params = tune(by_month, months, feat, args) if ({"rolling", "oracle"} & sections) else None
    results = {"config": vars(args), "params": params}

    if "rolling" in sections:
        print("\n" + "=" * 78 + "\nSECTION A: ROLLING-ORIGIN STALENESS\n" + "=" * 78)
        res = rolling_origin(by_month, months, feat, params, args)
        results["rolling"] = rolling_report(res, args)
    if "domain" in sections:
        print("\n" + "=" * 78 + "\nSECTION B: IS THE DRIFT FRAUD-SPECIFIC AND CONSISTENT?\n" + "=" * 78)
        results["domain"] = domain_section(df, feat, windows, args)
        results["did"] = did_section(drift_X, drift_names, df, windows, args)
        results["consistency"] = monthly_consistency(drift_X, df, months, args)
    if "oracle" in sections:
        print("\n" + "=" * 78 + "\nSECTION C: CORRECTED ORACLES\n" + "=" * 78)
        results["oracle"] = oracle_section(df, feat, params, windows, args)

    verdict(results, args)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    with open(args.out, "w") as f:
        json.dump(clean(results), f, indent=2)
    print(f"\nFull numbers written to {args.out}")


if __name__ == "__main__":
    main()