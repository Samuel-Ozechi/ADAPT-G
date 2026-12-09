"""
Adaptation test on AMLworld unclassified laundering (script 14)

Context: a LightGBM trained on the 8 known laundering typologies catches ~99% of them but only ~26% of the 1,968
"unclassified" laundering transactions (at a 1% false-positive cutoff). Generated unknown-like fraud did not help
(script 13). This script asks: is the gap about LABELS or about FEATURES, and can a few labels or automatic
pseudo-labels close it?

Setup (per seed; random re-splits):
  Train (known): benign_train + 70% of the attempts of each of the 8 known typologies.
  Unlabelled "new window" pool: 20% of benign + 50% of the unclassified laundering. Analysts may label a few of
  these samples; the model may also label them itself (pseudo-labels).
  Test: the OTHER 50% of the unclassified laundering (never touched), 25% of benign, and 30% of known attempts
  (sanity: forgetting).  Validation: 15% of benign, used only to set the alarm cutoff.
  1% false positives: the cutoff is the 99th percentile of each model's scores on validation benign transactions;
  detection = share of test unclassified-laundering transactions above it (test FPR is reported, ~1%).

ARMS
  base        trained on known typologies + benign only (the 25% starting point)
  ceiling     base + ALL of the pool labelled (how far labels could go; tells labels vs features)
  few-shot    B in --budgets labelled pool samples, chosen by:
                random    random pool samples
                top       highest base-model score (what an AML alert-review queue looks like)
                unc       closest to the decision boundary (uncertainty)
                div       uncertain AND spread out (k-means diversity)
              labelled samples get weight --lab-weight and are added to the training data.
  pseudo      NO analyst: the model labels confident pool samples itself (score above the 99.9th percentile of
              validation-benign scores -> fraud; below their median -> normal), retrains, --rounds times.
  combo_B     B labels (strategy --combo-strategy) + pseudo-labels on the rest of the pool.

DECISION RULES (fixed in advance; paired 95% CI over seeds)
  FEATURE-LIMITED  ceiling detection < 0.70 -> labels cannot fix it; improve features / graph model first
  Few-shot verdict (needs ceiling >= 0.70):
    STRONG    some strategy with <= 50 labels closes >= 50% of the (ceiling - base) gap, CI of gain > 0
    MODERATE  some strategy with <= 200 labels closes >= 25% of the gap, CI > 0
    WEAK      otherwise (labels need volume) -> stop this direction
  Pseudo-label verdict: PASS if pseudo beats base by >= 0.05 detection (CI > 0) and known-typology detection
    does not drop by more than 0.02.

DATA: same files as script 13 (HI-Small_Trans.csv and HI-Small_Patterns.txt in --data-dir).
RUN
  pip install numpy pandas scikit-learn lightgbm scipy
  python 14_aml_adaptation_test.py --data-dir data/aml --fast     # ~10 min smoke run
  python 14_aml_adaptation_test.py --data-dir data/aml            # full run (roughly 30-60 min, 5 seeds)
"""
import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm is required: pip install lightgbm")
    sys.exit(1)

COLS = ["Timestamp", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv",
        "amt_paid", "cur_paid", "fmt", "y"]


# ======================================================================================
# Loading, typology labelling, features (same logic as script 13)
# ======================================================================================
def find_file(root, name):
    for p in Path(root).rglob("*"):
        if p.is_file() and p.name.lower() == name.lower():
            return p
    return None


def load_trans(path, max_rows):
    return pd.read_csv(path, header=0, names=COLS, nrows=max_rows or None,
                       dtype={"Timestamp": str, "from_bank": np.int32, "to_bank": np.int32, "from_acct": str,
                              "to_acct": str, "amt_recv": np.float64, "amt_paid": np.float64,
                              "cur_recv": "category", "cur_paid": "category", "fmt": "category", "y": np.int8})


def norm_typ(raw):
    s = re.sub(r"[^A-Z\- ]", "", raw.upper()).strip(" -")
    return re.sub(r"\s+", "-", s).lower()


def parse_patterns(path):
    rows, cur, attempt = [], None, -1
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            up = s.upper()
            if up.startswith("BEGIN LAUNDERING ATTEMPT"):
                m = re.search(r"ATTEMPT\s*-\s*([A-Z][A-Z \-]*)", up)
                cur = norm_typ(m.group(1)) if m else "unknown"
                attempt += 1
            elif up.startswith("END LAUNDERING ATTEMPT"):
                cur = None
            elif cur is not None:
                parts = s.split(",")
                if len(parts) >= 10:
                    rows.append((cur, attempt, parts))
    return rows


def tkey(ts, fb, fa, tb, ta, amt):
    return (str(ts).strip(), int(fb), str(fa).strip(), int(tb), str(ta).strip(), round(float(amt), 2))


def label_typologies(df, pat_rows):
    n = len(df)
    typ = np.full(n, "", dtype=object)
    att = np.full(n, -1, dtype=np.int64)
    lm = np.where(df["y"].values == 1)[0]
    index = {}
    sub = df.iloc[lm]
    for i, k in zip(lm, zip(sub["Timestamp"], sub["from_bank"], sub["from_acct"], sub["to_bank"],
                            sub["to_acct"], sub["amt_recv"])):
        index.setdefault(tkey(*k), []).append(i)
    matched = 0
    for name, a, p in pat_rows:
        try:
            lst = index.get(tkey(p[0], p[1], p[2], p[3], p[4], p[5]))
        except Exception:
            continue
        if lst:
            i = lst.pop()
            typ[i], att[i] = name, a
            matched += 1
    unc = lm[typ[lm] == ""]
    typ[unc] = "unclassified"
    att[unc] = 10 ** 9 + unc
    return typ, att, matched, len(pat_rows)


def build_features(df):
    n = len(df)
    ts = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")
    ts = ts.fillna(ts.min())
    tns = ts.astype("int64").values
    fk = df["from_bank"].astype(str) + "_" + df["from_acct"]
    tk = df["to_bank"].astype(str) + "_" + df["to_acct"]
    codes, _ = pd.factorize(pd.concat([fk, tk], ignore_index=True))
    u, v = codes[:n].astype(np.int64), codes[n:].astype(np.int64)
    N = int(codes.max()) + 1
    amt = df["amt_recv"].values
    out_cnt, in_cnt = np.bincount(u, minlength=N), np.bincount(v, minlength=N)
    out_sum = np.bincount(u, weights=amt, minlength=N)
    in_sum = np.bincount(v, weights=amt, minlength=N)
    pairs = pd.DataFrame({"u": u, "v": v}).drop_duplicates()
    out_nu, in_nu = np.bincount(pairs["u"].values, minlength=N), np.bincount(pairs["v"].values, minlength=N)
    key, rev = u * N + v, v * N + u
    recip = pd.Series(rev).map(pd.Series(key).value_counts()).fillna(0).values
    day = (tns // (86400 * 10 ** 9)).astype(np.int64)
    day -= day.min()
    ku, kv = u * 100000 + day, v * 100000 + day
    day_u = pd.Series(ku).map(pd.Series(ku).value_counts()).values
    day_v = pd.Series(kv).map(pd.Series(kv).value_counts()).values
    order = np.lexsort((tns, u))
    us, tsrt = u[order], tns[order]
    gap_s = np.diff(tsrt, prepend=tsrt[0]) / 1e9
    gap_s = np.where(np.r_[False, us[1:] == us[:-1]], gap_s, 30 * 86400.0)
    gap = np.empty(n)
    gap[order] = gap_s
    L = np.log1p
    F = {
        "out_cnt_u": L(out_cnt[u]), "in_cnt_u": L(in_cnt[u]), "out_nu_u": L(out_nu[u]), "in_nu_u": L(in_nu[u]),
        "out_sum_u": L(out_sum[u]), "in_sum_u": L(in_sum[u]),
        "out_cnt_v": L(out_cnt[v]), "in_cnt_v": L(in_cnt[v]), "out_nu_v": L(out_nu[v]), "in_nu_v": L(in_nu[v]),
        "out_sum_v": L(out_sum[v]), "in_sum_v": L(in_sum[v]),
        "recip": L(recip), "day_u": L(day_u), "day_v": L(day_v), "gap_u": L(gap),
        "amt_recv": L(amt), "amt_paid": L(df["amt_paid"].values),
        "amt_ratio": df["amt_paid"].values / np.maximum(amt, 1e-6),
        "amt_vs_out_u": amt / np.maximum(out_sum[u] / np.maximum(out_cnt[u], 1), 1e-6),
        "amt_vs_in_v": amt / np.maximum(in_sum[v] / np.maximum(in_cnt[v], 1), 1e-6),
        "same_bank": (df["from_bank"].values == df["to_bank"].values).astype(float),
        "same_cur": (df["cur_recv"].astype(str).values == df["cur_paid"].astype(str).values).astype(float),
        "hour": ts.dt.hour.values.astype(float), "wday": ts.dt.weekday.values.astype(float),
    }
    for c, col in pd.get_dummies(df["fmt"].astype(str)).items():
        F["fmt_" + str(c)] = col.values.astype(float)
    X = pd.DataFrame(F).replace([np.inf, -np.inf], 0).fillna(0)
    X["amt_ratio"] = X["amt_ratio"].clip(0, 50)
    X["amt_vs_out_u"] = X["amt_vs_out_u"].clip(0, 1e3)
    X["amt_vs_in_v"] = X["amt_vs_in_v"].clip(0, 1e3)
    return X.values.astype(np.float32), list(X.columns)


# ======================================================================================
# Model helpers
# ======================================================================================
def fit(X, y, w, seed, args):
    m = lgb.LGBMClassifier(n_estimators=args.n_estimators, learning_rate=0.05, num_leaves=31, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=args.pos_weight,
                           random_state=seed, n_jobs=-1, verbose=-1)
    m.fit(X, y, sample_weight=w)
    return m


def evaluate(model, S):
    """S: dict of feature matrices. Cutoff = 99th percentile of validation-benign scores."""
    sc = {k: model.predict_proba(v)[:, 1] for k, v in S.items()}
    thr = np.quantile(sc["b_va"], 0.99)
    return dict(unseen=float((sc["u_te"] > thr).mean()), known=float((sc["p_te"] > thr).mean()),
                fpr=float((sc["b_te"] > thr).mean()),
                auc=float(roc_auc_score(np.r_[np.zeros(len(sc["b_te"])), np.ones(len(sc["u_te"]))],
                                        np.r_[sc["b_te"], sc["u_te"]]))), sc


def select(strategy, B, s_pool, Zpool, rng):
    B = min(B, len(s_pool))
    if strategy == "random":
        return rng.choice(len(s_pool), B, replace=False)
    if strategy == "top":
        return np.argsort(-s_pool)[:B]
    unc = np.argsort(np.abs(s_pool - 0.5))
    if strategy == "unc":
        return unc[:B]
    m = min(len(s_pool), 5 * B)                       # div: uncertain candidates, then k-means spread
    cand = unc[:m]
    if m <= B:
        return cand
    km = MiniBatchKMeans(B, n_init=3, batch_size=1024, random_state=int(rng.integers(1 << 30))).fit(Zpool[cand])
    pick = np.unique(np.argmin(km.transform(Zpool[cand]), axis=0))
    if len(pick) < B:
        rest = [i for i in range(m) if i not in set(pick)]
        pick = np.concatenate([pick, np.array(rest[:B - len(pick)], dtype=int)])
    return cand[pick[:B]]


def pseudo_rounds(Xtr, ytr, wtr, Xu, base_model, S, seed, args, extra=None):
    """Self-training on the unlabelled rows Xu. Returns the final model."""
    model = base_model
    for r in range(args.rounds):
        s_val = model.predict_proba(S["b_va"])[:, 1]
        hi, lo = np.quantile(s_val, 0.999), np.quantile(s_val, 0.5)
        s_u = model.predict_proba(Xu)[:, 1]
        pos, neg = s_u > hi, s_u < lo
        X2 = np.vstack([Xtr, Xu[pos], Xu[neg]])
        y2 = np.r_[ytr, np.ones(pos.sum()), np.zeros(neg.sum())]
        w2 = np.r_[wtr, np.full(pos.sum(), args.pseudo_weight), np.ones(neg.sum())]
        model = fit(X2, y2, w2, seed + 7 * (r + 1), args)
    return model, int(pos.sum())


# ======================================================================================
# One seed
# ======================================================================================
def run_seed(seed, D, args):
    rng = np.random.default_rng(seed)
    X, typ, att = D["X"], D["typ"], D["att"]
    ben = rng.permutation(D["ben_idx"])
    n = len(ben)
    b_tr, b_pool = ben[:int(.4 * n)], ben[int(.4 * n):int(.6 * n)]
    b_va, b_te = ben[int(.6 * n):int(.75 * n)], ben[int(.75 * n):]
    p_tr, p_te = [], []
    for k in D["known"]:
        rows = np.where(typ == k)[0]
        a = rng.permutation(np.unique(att[rows]))
        cut = max(1, int(.7 * len(a)))
        p_tr.append(rows[np.isin(att[rows], a[:cut])])
        p_te.append(rows[np.isin(att[rows], a[cut:])])
    p_tr, p_te = np.concatenate(p_tr), np.concatenate(p_te)
    u = rng.permutation(np.where(typ == "unclassified")[0])
    u_pool, u_te = u[:len(u) // 2], u[len(u) // 2:]

    tr_rows = np.r_[b_tr, p_tr]
    mu, sd = X[tr_rows].mean(0), X[tr_rows].std(0) + 1e-6
    Z = lambda idx: ((X[idx] - mu) / sd).astype(np.float32)   # standardised only for k-means diversity
    Xtr = X[tr_rows]
    ytr = np.r_[np.zeros(len(b_tr)), np.ones(len(p_tr))]
    wtr = np.ones(len(ytr))
    S = {"b_va": X[b_va], "b_te": X[b_te], "p_te": X[p_te], "u_te": X[u_te]}
    pool_idx = np.r_[b_pool, u_pool]
    Xpool, ypool = X[pool_idx], np.r_[np.zeros(len(b_pool)), np.ones(len(u_pool))]
    Zpool = Z(pool_idx)

    res, t0 = {}, time.time()
    base = fit(Xtr, ytr, wtr, seed, args)
    res["base"], _ = evaluate(base, S)
    s_pool = base.predict_proba(Xpool)[:, 1]
    # ceiling: whole pool labelled
    m = fit(np.vstack([Xtr, Xpool]), np.r_[ytr, ypool], np.r_[wtr, np.full(len(ypool), args.lab_weight)], seed, args)
    res["ceiling"], _ = evaluate(m, S)

    def with_labels(sel):
        Xl, yl = Xpool[sel], ypool[sel]
        return (np.vstack([Xtr, Xl]), np.r_[ytr, yl], np.r_[wtr, np.full(len(yl), args.lab_weight)], sel)

    info = {}
    for B in args.budget_list:
        for st in ("random", "top", "unc", "div"):
            sel = select(st, B, s_pool, Zpool, rng)
            X2, y2, w2, _ = with_labels(sel)
            m = fit(X2, y2, w2, seed + B, args)
            res[f"{st}_{B}"], _ = evaluate(m, S)
            info[f"{st}_{B}"] = int(ypool[sel].sum())          # how many of the B labels were real fraud

    m, npos = pseudo_rounds(Xtr, ytr, wtr, Xpool, base, S, seed, args)
    res["pseudo"], _ = evaluate(m, S)
    info["pseudo"] = npos
    for B in args.combo_list:
        sel = select(args.combo_strategy, B, s_pool, Zpool, rng)
        X2, y2, w2, _ = with_labels(sel)
        mlab = fit(X2, y2, w2, seed + 3 * B, args)
        rest = np.setdiff1d(np.arange(len(ypool)), sel)
        mc, npos = pseudo_rounds(X2, y2, w2, Xpool[rest], mlab, S, seed + B, args)
        res[f"combo_{B}"], _ = evaluate(mc, S)
    res["_info"] = dict(info=info, n_u_pool=len(u_pool), n_u_te=len(u_te), pool_prev=float(ypool.mean()),
                        secs=time.time() - t0)
    return res


# ======================================================================================
# Reporting
# ======================================================================================
def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 2:
        return float(d.mean()), float("nan"), float("nan")
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(0.975, len(d) - 1)
    return float(d.mean()), float(d.mean() - t * se), float(d.mean() + t * se)


def report(runs, args):
    arms = [a for a in runs[0] if a != "_info"]
    U = {a: np.array([r[a]["unseen"] for r in runs]) for a in arms}
    K = {a: np.array([r[a]["known"] for r in runs]) for a in arms}
    F = {a: np.array([r[a]["fpr"] for r in runs]) for a in arms}
    base, ceil = U["base"].mean(), U["ceiling"].mean()
    gap = ceil - base
    print("\n" + "=" * 112)
    print(f"DETECTION OF UNCLASSIFIED LAUNDERING at the validation 1% false-positive cutoff ({len(runs)} seeds)")
    print("=" * 112)
    print(f"{'arm':<14s}{'detection':>10s}{'  +/-sd':>8s}{'gain vs base [95% CI]':>30s}{'% of gap':>10s}{'known det':>11s}{'test FPR':>10s}")
    out = {}
    for a in arms:
        g = paired(U[a], U["base"]) if a != "base" else (0.0, 0.0, 0.0)
        pct = g[0] / gap if gap > 0.01 else float("nan")
        out[a] = dict(det=float(U[a].mean()), sd=float(U[a].std()), gain=g[0], lo=g[1], hi=g[2], pct=float(pct),
                      known=float(K[a].mean()), fpr=float(F[a].mean()))
        gs = "(reference)" if a == "base" else f"{g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]"
        print(f"{a:<14s}{U[a].mean():>10.3f}{U[a].std():>8.3f}{gs:>30s}{pct*100:>9.0f}%{K[a].mean():>11.3f}{F[a].mean():>10.4f}")
    inf = runs[0]["_info"]
    print(f"\nPool: {inf['n_u_pool']} unclassified-fraud rows among benign (prevalence {inf['pool_prev']*100:.1f}%); "
          f"test: {inf['n_u_te']} unclassified-fraud rows.")
    print("Real fraud among the labels each strategy picked (seed 0): " +
          ", ".join(f"{k}={v}" for k, v in inf["info"].items() if k != "pseudo" and k.endswith(str(args.budget_list[0]))))
    print(f"Pseudo-labelled fraud rows in the last round (seed 0): {inf['info']['pseudo']}")

    print("\n" + "=" * 112)
    print("VERDICT")
    print("=" * 112)
    verdict = {}
    if ceil < 0.70:
        verdict["labels"] = "FEATURE-LIMITED"
        print(f"  FEATURE-LIMITED: even with the whole pool labelled, detection is only {ceil*100:.0f}% (< 70%).")
        print("  The current features cannot see this behaviour; labels will not fix it. Improve features (2-hop neighbours,")
        print("  account history) or try a graph model, then re-check.")
    else:
        strong = [a for a in arms if re.match(r"^(random|top|unc|div)_\d+$", a) and int(a.split("_")[1]) <= 50
                  and out[a]["pct"] >= 0.5 and out[a]["lo"] > 0]
        moder = [a for a in arms if re.match(r"^(random|top|unc|div)_\d+$", a) and int(a.split("_")[1]) <= 200
                 and out[a]["pct"] >= 0.25 and out[a]["lo"] > 0]
        verdict["labels"] = "STRONG" if strong else ("MODERATE" if moder else "WEAK")
        print(f"  Ceiling {ceil*100:.0f}% (base {base*100:.0f}%): the signal is learnable; labels are the missing piece.")
        if strong:
            print(f"  FEW-SHOT: STRONG - {strong} close >= 50% of the gap with <= 50 labels. Build the label-efficient detector.")
        elif moder:
            print(f"  FEW-SHOT: MODERATE - {moder} close >= 25% of the gap with <= 200 labels.")
        else:
            print("  FEW-SHOT: WEAK - labels need volume; this direction is not worth building.")
    ps = out["pseudo"]
    ok = ps["gain"] >= 0.05 and ps["lo"] > 0 and (out["base"]["known"] - ps["known"]) <= 0.02
    verdict["pseudo"] = "PASS" if ok else "FAIL"
    print(f"  PSEUDO-LABELS (no analyst): {'PASS' if ok else 'FAIL'} (gain {ps['gain']:+.3f} [{ps['lo']:+.3f},{ps['hi']:+.3f}])")
    for B in args.combo_list:
        c = out[f"combo_{B}"]
        s = out.get(f"{args.combo_strategy}_{B}", {"gain": float("nan")})
        print(f"  Combo {B} labels + pseudo: gain {c['gain']:+.3f} vs {args.combo_strategy}_{B} labels alone {s['gain']:+.3f}")
    return out, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--size", default="HI-Small")
    ap.add_argument("--out", default="results_14_aml_adaptation.json")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--benign-cap", type=int, default=200000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", default="10,50,200")
    ap.add_argument("--combo-budgets", default="50,200")
    ap.add_argument("--combo-strategy", default="unc", choices=["random", "top", "unc", "div"])
    ap.add_argument("--lab-weight", type=float, default=20.0)
    ap.add_argument("--pseudo-weight", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.fast:
        args.seeds, args.benign_cap, args.n_estimators, args.rounds = 2, 60000, 100, 1
    args.budget_list = [int(b) for b in args.budgets.split(",")]
    args.combo_list = [int(b) for b in args.combo_budgets.split(",")]
    t0 = time.time()

    tp, pp = find_file(args.data_dir, f"{args.size}_Trans.csv"), find_file(args.data_dir, f"{args.size}_Patterns.txt")
    if tp is None or pp is None:
        print(f"Could not find {args.size}_Trans.csv and {args.size}_Patterns.txt under {args.data_dir}.")
        sys.exit(1)
    print(f"Reading {tp.name} ...")
    df = load_trans(tp, args.max_rows)
    typ, att, matched, tot = label_typologies(df, parse_patterns(pp))
    lm = df["y"].values == 1
    print(f"  {len(df)} transactions, {int(lm.sum())} laundering; {matched}/{tot} pattern rows matched; "
          f"{int((typ == 'unclassified').sum())} unclassified")
    print("Building features on the full graph ...")
    Xall, names = build_features(df)
    rng = np.random.default_rng(args.seed)
    ben = rng.choice(np.where(~lm)[0], min(args.benign_cap, int((~lm).sum())), replace=False)
    pos = np.where(lm)[0]
    idx = np.r_[ben, pos]
    D = {"X": Xall[idx], "typ": np.r_[np.full(len(ben), "benign", dtype=object), typ[pos]],
         "att": np.r_[np.full(len(ben), -1), att[pos]], "ben_idx": np.arange(len(ben))}
    del Xall
    D["known"] = sorted(k for k in set(typ[pos]) if k not in ("unclassified", "") and
                        len(np.unique(att[pos][typ[pos] == k])) >= 3)
    if (D["typ"] == "unclassified").sum() < 40 or len(D["known"]) < 3:
        print("Too few unclassified rows or known typologies; check that the patterns file parsed (script 13 --inspect).")
        sys.exit(1)
    print(f"  {len(names)} features; known typologies: {D['known']}; benign pool {len(ben)}; seeds {args.seeds}")

    runs = []
    for s in range(args.seeds):
        r = run_seed(s, D, args)
        runs.append(r)
        print(f"  seed {s}: base {r['base']['unseen']:.3f} | ceiling {r['ceiling']['unseen']:.3f} | "
              + " | ".join(f"unc_{b} {r[f'unc_{b}']['unseen']:.3f}" for b in args.budget_list)
              + f" | pseudo {r['pseudo']['unseen']:.3f}  ({r['_info']['secs']:.0f}s)")
    out, verdict = report(runs, args)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(clean({"config": vars(args), "summary": out, "verdict": verdict, "per_seed": runs}),
              open(args.out, "w"), indent=2)
    print(f"\nResults written to {args.out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()