"""
Final decision test on AMLworld unclassified laundering (script 15)

Script 14 left two open questions: (1) was the 56% ceiling understated by a heavy label weight (known-typology
detection fell to 90%)?  (2) are the 32 features the limit?  This script answers both and prints a FINAL DECISION.

Everything runs for TWO feature sets on identical splits:
  v1  the 32 features used so far (degrees, amounts, same-day activity, ...)
  v2  v1 + graph context: counterparty/2-hop degree aggregates, account age and activity span, in/out balance,
      bank diversity, amount z-scores against the account's own history, hourly bursts, time to the account's next
      transaction, position in its sequence, time since the sender's last INCOMING transaction and amount relative
      to it (layering / pass-through signal). All label-free, computed on the full transaction graph.

Split per seed: benign 40% train / 20% unlabelled pool / 15% validation / 25% test; known-typology attempts 70/30;
unclassified laundering 45% pool / 10% validation / 45% test. 1% false positives: the cutoff is the 99th percentile
of each model's scores on validation-benign transactions; detection = share of TEST unclassified laundering above it.

ARMS (per feature set)
  base                known typologies + benign only
  ceiling_w{1,5,20}   whole pool labelled, with label weight 1 / 5 / 20; 'ceiling' = the weight with the best
                      detection on the VALIDATION unclassified rows (no test peeking)
  top|unc|div _B      B in {50,200,500} labels chosen by top score (alert queue) / uncertainty / uncertain+diverse
  random_200          reference
  div_200_w5/_w20     label-weight sensitivity (info only; the main arms use --lab-weight, default 10)
  pseudo              no analyst: confident model guesses become labels, --rounds rounds
  combo_200           200 diverse labels + pseudo-labels on the rest

FINAL DECISION (fixed in advance; paired 95% CI over seeds; uses the feature set with the higher validated ceiling)
  STOP     ceiling < 0.70 on both feature sets -> the behaviour is not learnable with these inputs even with full
           labels; stop the AMLworld direction (write up what we learned or pivot)
  BUILD    ceiling >= 0.70 AND some arm with <= 200 labels reaches detection >= 0.50 with gain over base >= 0.15
           (CI > 0) -> build the analyst-in-the-loop adaptive detector
  PARTIAL  ceiling >= 0.70 but no <=200-label arm meets that bar -> real but modest; keep as a secondary result
  Pseudo-labels (no analyst) are reported separately: PASS if gain >= 0.05 (CI > 0) with known detection down <= 0.02.

DATA: HI-Small_Trans.csv and HI-Small_Patterns.txt in --data-dir (same as scripts 13/14).
RUN
  pip install numpy pandas scikit-learn lightgbm scipy
  python 15_aml_final_decision.py --data-dir data/aml --fast     # quick pass (~10 min)
  python 15_aml_final_decision.py --data-dir data/aml            # full run (roughly 30-60 min, 5 seeds)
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
CEIL_W = (1, 5, 20)
STRATS = ("top", "unc", "div")


# ======================================================================================
# Loading and typology labelling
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


# ======================================================================================
# Features for the selected rows (graph aggregates use the full graph)
# ======================================================================================
def compute_features(df, idx):
    n = len(df)
    L = np.log1p
    ts = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")
    ts = ts.fillna(ts.min())
    tns = ts.astype("int64").values
    fk = df["from_bank"].astype(str) + "_" + df["from_acct"]
    tk = df["to_bank"].astype(str) + "_" + df["to_acct"]
    codes, _ = pd.factorize(pd.concat([fk, tk], ignore_index=True))
    del fk, tk
    u, v = codes[:n].astype(np.int64), codes[n:].astype(np.int64)
    N = int(codes.max()) + 1
    amt = df["amt_recv"].values
    F = {}

    def put(name, arr, lo=None, hi=None):
        a = np.asarray(arr, dtype=np.float64)[idx]
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if lo is not None:
            a = np.clip(a, lo, hi)
        F[name] = a.astype(np.float32)

    out_cnt, in_cnt = np.bincount(u, minlength=N), np.bincount(v, minlength=N)
    out_sum, in_sum = np.bincount(u, weights=amt, minlength=N), np.bincount(v, weights=amt, minlength=N)
    pairs = pd.DataFrame({"u": u, "v": v}).drop_duplicates()
    pu, pv = pairs["u"].values, pairs["v"].values
    out_nu, in_nu = np.bincount(pu, minlength=N), np.bincount(pv, minlength=N)
    key, rev = u * N + v, v * N + u
    recip = pd.Series(rev).map(pd.Series(key).value_counts()).fillna(0).values
    day = (tns // (86400 * 10 ** 9)).astype(np.int64)
    day -= day.min()
    ku, kv = u * 100000 + day, v * 100000 + day
    day_u = pd.Series(ku).map(pd.Series(ku).value_counts()).values
    day_v = pd.Series(kv).map(pd.Series(kv).value_counts()).values
    order = np.lexsort((tns, u))
    us, tsrt = u[order], tns[order]
    same_prev = np.r_[False, us[1:] == us[:-1]]
    gap_s = np.where(same_prev, np.diff(tsrt, prepend=tsrt[0]) / 1e9, 30 * 86400.0)
    gap = np.empty(n)
    gap[order] = gap_s

    # ---- v1 (the original 32 features)
    for nm, a in (("out_cnt_u", L(out_cnt[u])), ("in_cnt_u", L(in_cnt[u])), ("out_nu_u", L(out_nu[u])),
                  ("in_nu_u", L(in_nu[u])), ("out_sum_u", L(out_sum[u])), ("in_sum_u", L(in_sum[u])),
                  ("out_cnt_v", L(out_cnt[v])), ("in_cnt_v", L(in_cnt[v])), ("out_nu_v", L(out_nu[v])),
                  ("in_nu_v", L(in_nu[v])), ("out_sum_v", L(out_sum[v])), ("in_sum_v", L(in_sum[v])),
                  ("recip", L(recip)), ("day_u", L(day_u)), ("day_v", L(day_v)), ("gap_u", L(gap)),
                  ("amt_recv", L(amt)), ("amt_paid", L(df["amt_paid"].values))):
        put(nm, a)
    put("amt_ratio", df["amt_paid"].values / np.maximum(amt, 1e-6), 0, 50)
    put("amt_vs_out_u", amt / np.maximum(out_sum[u] / np.maximum(out_cnt[u], 1), 1e-6), 0, 1e3)
    put("amt_vs_in_v", amt / np.maximum(in_sum[v] / np.maximum(in_cnt[v], 1), 1e-6), 0, 1e3)
    put("same_bank", (df["from_bank"].values == df["to_bank"].values).astype(float))
    put("same_cur", (df["cur_recv"].astype(str).values == df["cur_paid"].astype(str).values).astype(float))
    put("hour", ts.dt.hour.values.astype(float))
    put("wday", ts.dt.weekday.values.astype(float))
    for c, col in pd.get_dummies(df["fmt"].astype(str)).items():
        put("fmt_" + str(c), col.values.astype(float))
    v1_names = list(F)

    # ---- v2 extras: graph context
    put("u_nbr_outdeg", (np.bincount(pu, weights=out_nu[pv], minlength=N) / np.maximum(out_nu, 1))[u])
    put("u_nbr_indeg", (np.bincount(pu, weights=in_nu[pv], minlength=N) / np.maximum(out_nu, 1))[u])
    put("v_nbr_outdeg", (np.bincount(pv, weights=out_nu[pu], minlength=N) / np.maximum(in_nu, 1))[v])
    put("v_nbr_indeg", (np.bincount(pv, weights=in_nu[pu], minlength=N) / np.maximum(in_nu, 1))[v])
    ac = pd.DataFrame({"a": np.r_[u, v], "t": np.r_[tns, tns]}).groupby("a")["t"].agg(["min", "max"])
    first_t, last_t = np.zeros(N, np.int64), np.zeros(N, np.int64)
    first_t[ac.index.values], last_t[ac.index.values] = ac["min"].values, ac["max"].values
    del ac
    put("age_u", L((tns - first_t[u]) / 1e9))
    put("age_v", L((tns - first_t[v]) / 1e9))
    put("span_u", L((last_t[u] - first_t[u]) / 1e9))
    put("span_v", L((last_t[v] - first_t[v]) / 1e9))
    outfrac = out_cnt / np.maximum(out_cnt + in_cnt, 1)
    put("outfrac_u", outfrac[u])
    put("outfrac_v", outfrac[v])
    tb = pd.DataFrame({"u": u, "b": df["to_bank"].values}).drop_duplicates()
    fb = pd.DataFrame({"v": v, "b": df["from_bank"].values}).drop_duplicates()
    put("u_n_to_banks", L(np.bincount(tb["u"].values, minlength=N))[u])
    put("v_n_from_banks", L(np.bincount(fb["v"].values, minlength=N))[v])
    del tb, fb
    out_sq, in_sq = np.bincount(u, weights=amt ** 2, minlength=N), np.bincount(v, weights=amt ** 2, minlength=N)
    om, im = out_sum / np.maximum(out_cnt, 1), in_sum / np.maximum(in_cnt, 1)
    ostd = np.sqrt(np.maximum(out_sq / np.maximum(out_cnt, 1) - om ** 2, 0))
    istd = np.sqrt(np.maximum(in_sq / np.maximum(in_cnt, 1) - im ** 2, 0))
    put("z_out_u", (amt - om[u]) / (ostd[u] + 1), -50, 50)
    put("z_in_v", (amt - im[v]) / (istd[v] + 1), -50, 50)
    put("flow_u", np.log1p(in_sum[u]) - np.log1p(out_sum[u]))
    put("flow_v", np.log1p(in_sum[v]) - np.log1p(out_sum[v]))
    hr = (tns // (3600 * 10 ** 9)).astype(np.int64)
    hr -= hr.min()
    khu, khv = u * 1000000 + hr, v * 1000000 + hr
    put("hr_u", L(pd.Series(khu).map(pd.Series(khu).value_counts()).values))
    put("hr_v", L(pd.Series(khv).map(pd.Series(khv).value_counts()).values))
    gn = np.where(np.r_[us[1:] == us[:-1], False], np.r_[np.diff(tsrt), 0] / 1e9, 30 * 86400.0)
    gap_next = np.empty(n)
    gap_next[order] = gn
    put("gap_next_u", L(gap_next))
    start = np.r_[True, ~same_prev[1:]]
    grp = np.cumsum(start) - 1
    rank_s = np.arange(n) - np.flatnonzero(start)[grp]
    rank = np.empty(n)
    rank[order] = rank_s
    put("rank_frac_u", rank / np.maximum(out_cnt[u], 1))
    ov = np.lexsort((tns, v))
    vs, tv = v[ov], tns[ov]
    gv = np.where(np.r_[False, vs[1:] == vs[:-1]], np.diff(tv, prepend=tv[0]) / 1e9, 30 * 86400.0)
    gap_v = np.empty(n)
    gap_v[ov] = gv
    put("gap_in_v", L(gap_v))
    # time since the sender's last INCOMING transaction, and amount relative to it (pass-through / layering)
    inc = pd.DataFrame({"acct": v, "t": tns, "tin": tns, "ain": amt}).sort_values("t")
    outd = pd.DataFrame({"acct": u[idx], "t": tns[idx], "row": np.arange(len(idx))}).sort_values("t")
    m = pd.merge_asof(outd, inc, on="t", by="acct", direction="backward", allow_exact_matches=False).sort_values("row")
    lat = np.where(m["tin"].isna(), 30 * 86400.0, (m["t"] - m["tin"]) / 1e9)
    ratio = np.where(m["ain"].isna(), 0.0, amt[idx] / np.maximum(m["ain"].fillna(1).values, 1e-6))
    F["lat_in_out_u"] = np.log1p(np.maximum(lat, 0)).astype(np.float32)
    F["amt_vs_last_in"] = np.clip(np.nan_to_num(ratio), 0, 50).astype(np.float32)
    names = list(F)
    X = np.column_stack([F[k] for k in names]).astype(np.float32)
    return X, names, v1_names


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
    sc = {k: model.predict_proba(v)[:, 1] for k, v in S.items()}
    thr = np.quantile(sc["b_va"], 0.99)
    return dict(unseen=float((sc["u_te"] > thr).mean()), val_u=float((sc["u_va"] > thr).mean()),
                known=float((sc["p_te"] > thr).mean()), fpr=float((sc["b_te"] > thr).mean()),
                auc=float(roc_auc_score(np.r_[np.zeros(len(sc["b_te"])), np.ones(len(sc["u_te"]))],
                                        np.r_[sc["b_te"], sc["u_te"]])))


def select(strategy, B, s_pool, Zpool, rng):
    B = min(B, len(s_pool))
    if strategy == "random":
        return rng.choice(len(s_pool), B, replace=False)
    if strategy == "top":
        return np.argsort(-s_pool)[:B]
    unc = np.argsort(np.abs(s_pool - 0.5))
    if strategy == "unc":
        return unc[:B]
    m = min(len(s_pool), 5 * B)
    cand = unc[:m]
    if m <= B:
        return cand
    km = MiniBatchKMeans(B, n_init=3, batch_size=1024, random_state=int(rng.integers(1 << 30))).fit(Zpool[cand])
    pick = np.unique(np.argmin(km.transform(Zpool[cand]), axis=0))
    if len(pick) < B:
        rest = [i for i in range(m) if i not in set(pick)]
        pick = np.concatenate([pick, np.array(rest[:B - len(pick)], dtype=int)])
    return cand[pick[:B]]


def pseudo_rounds(Xtr, ytr, wtr, Xu, base_model, S, seed, args):
    model = base_model
    for r in range(args.rounds):
        s_val = model.predict_proba(S["b_va"])[:, 1]
        hi, lo = np.quantile(s_val, 0.999), np.quantile(s_val, 0.5)
        s_u = model.predict_proba(Xu)[:, 1]
        pos, neg = s_u > hi, s_u < lo
        model = fit(np.vstack([Xtr, Xu[pos], Xu[neg]]), np.r_[ytr, np.ones(pos.sum()), np.zeros(neg.sum())],
                    np.r_[wtr, np.full(pos.sum(), args.pseudo_weight), np.ones(neg.sum())], seed + 7 * (r + 1), args)
    return model


# ======================================================================================
# One seed, one feature set
# ======================================================================================
def run_fs(seed, X, sp, args):
    """X: feature matrix over all rows; sp: dict of index arrays (shared across feature sets)."""
    typ_rows = sp
    tr_rows = np.r_[sp["b_tr"], sp["p_tr"]]
    mu, sd = X[tr_rows].mean(0), X[tr_rows].std(0) + 1e-6
    Xtr = X[tr_rows]
    ytr = np.r_[np.zeros(len(sp["b_tr"])), np.ones(len(sp["p_tr"]))]
    wtr = np.ones(len(ytr))
    S = {"b_va": X[sp["b_va"]], "b_te": X[sp["b_te"]], "p_te": X[sp["p_te"]], "u_te": X[sp["u_te"]],
         "u_va": X[sp["u_va"]]}
    pool_idx = np.r_[sp["b_pool"], sp["u_pool"]]
    Xpool = X[pool_idx]
    ypool = np.r_[np.zeros(len(sp["b_pool"])), np.ones(len(sp["u_pool"]))]
    Zpool = ((Xpool - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(seed * 31 + 5)
    res = {}
    base = fit(Xtr, ytr, wtr, seed, args)
    res["base"] = evaluate(base, S)
    s_pool = base.predict_proba(Xpool)[:, 1]

    best_w, best_val = None, -1
    for w in CEIL_W:                                          # fair ceiling; weight chosen on VALIDATION unclassified rows
        m = fit(np.vstack([Xtr, Xpool]), np.r_[ytr, ypool], np.r_[wtr, np.full(len(ypool), float(w))], seed, args)
        res[f"ceiling_w{w}"] = evaluate(m, S)
        if res[f"ceiling_w{w}"]["val_u"] > best_val:
            best_w, best_val = w, res[f"ceiling_w{w}"]["val_u"]
    res["ceiling"] = dict(res[f"ceiling_w{best_w}"])
    res["_ceiling_w"] = best_w

    def labelled(sel, w):
        Xl, yl = Xpool[sel], ypool[sel]
        return np.vstack([Xtr, Xl]), np.r_[ytr, yl], np.r_[wtr, np.full(len(yl), float(w))]

    info = {}
    for B in args.budget_list:
        for st in STRATS:
            sel = select(st, B, s_pool, Zpool, rng)
            m = fit(*labelled(sel, args.lab_weight), seed + B, args)
            res[f"{st}_{B}"] = evaluate(m, S)
            info[f"{st}_{B}"] = int(ypool[sel].sum())
    sel = select("random", 200, s_pool, Zpool, rng)
    res["random_200"] = evaluate(fit(*labelled(sel, args.lab_weight), seed + 200, args), S)
    info["random_200"] = int(ypool[sel].sum())
    sel_div = select("div", 200, s_pool, Zpool, rng)
    for w in (5, 20):
        res[f"div_200_w{w}"] = evaluate(fit(*labelled(sel_div, w), seed + 200 + w, args), S)
    pm = pseudo_rounds(Xtr, ytr, wtr, Xpool, base, S, seed, args)
    res["pseudo"] = evaluate(pm, S)
    X2, y2, w2 = labelled(sel_div, args.lab_weight)
    mlab = fit(X2, y2, w2, seed + 211, args)
    rest = np.setdiff1d(np.arange(len(ypool)), sel_div)
    res["combo_200"] = evaluate(pseudo_rounds(X2, y2, w2, Xpool[rest], mlab, S, seed + 211, args), S)
    res["_info"] = info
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


def report_fs(fs, runs, args):
    arms = [a for a in runs[0] if not a.startswith("_")]
    U = {a: np.array([r[a]["unseen"] for r in runs]) for a in arms}
    K = {a: np.array([r[a]["known"] for r in runs]) for a in arms}
    F = {a: np.array([r[a]["fpr"] for r in runs]) for a in arms}
    base, ceil = U["base"].mean(), U["ceiling"].mean()
    gap = ceil - base
    ws = [r["_ceiling_w"] for r in runs]
    print("\n" + "=" * 110)
    print(f"FEATURE SET {fs}: detection of unclassified laundering at the validation 1% FPR cutoff ({len(runs)} seeds)")
    print("=" * 110)
    print(f"{'arm':<15s}{'detection':>10s}{'  +/-sd':>8s}{'gain vs base [95% CI]':>30s}{'% of gap':>10s}{'known det':>11s}{'test FPR':>10s}")
    out = {}
    for a in arms:
        g = paired(U[a], U["base"]) if a != "base" else (0.0, 0.0, 0.0)
        pct = g[0] / gap if gap > 0.01 else float("nan")
        out[a] = dict(det=float(U[a].mean()), sd=float(U[a].std()), gain=g[0], lo=g[1], hi=g[2], pct=float(pct),
                      known=float(K[a].mean()), fpr=float(F[a].mean()))
        gs = "(reference)" if a == "base" else f"{g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]"
        print(f"{a:<15s}{U[a].mean():>10.3f}{U[a].std():>8.3f}{gs:>30s}{pct*100:>9.0f}%{K[a].mean():>11.3f}{F[a].mean():>10.4f}")
    print(f"Ceiling label weight chosen on validation (per seed): {ws}")
    inf = runs[0]["_info"]
    print("Real fraud among the labels each strategy picked (seed 0): " +
          ", ".join(f"{k}={v}" for k, v in inf.items() if k.endswith("_200") or k.endswith("_50")))
    return out, U, K


def final_decision(out_by_fs, U_by_fs, args):
    print("\n" + "=" * 110)
    print("FEATURE EFFECT (v2 minus v1, paired over seeds)")
    print("=" * 110)
    fx = {}
    if "v1" in U_by_fs and "v2" in U_by_fs:
        for a in ("base", "ceiling", "div_200", "unc_200"):
            g = paired(U_by_fs["v2"][a], U_by_fs["v1"][a])
            fx[a] = g
            print(f"  {a:<10s} {U_by_fs['v1'][a].mean():.3f} -> {U_by_fs['v2'][a].mean():.3f}   {g[0]:+.3f} [{g[1]:+.3f},{g[2]:+.3f}]")
    best_fs = max(out_by_fs, key=lambda f: out_by_fs[f]["ceiling"]["det"])
    o = out_by_fs[best_fs]
    ceil = o["ceiling"]["det"]
    print("\n" + "=" * 110)
    print("FINAL DECISION")
    print("=" * 110)
    for f in out_by_fs:
        print(f"  {f}: base {out_by_fs[f]['base']['det']*100:.1f}% | validated ceiling {out_by_fs[f]['ceiling']['det']*100:.1f}%")
    print(f"  Using feature set {best_fs}.")
    cand = [a for a in o if re.match(r"^(top|unc|div)_(50|200)$", a)]
    best = max(cand, key=lambda a: o[a]["det"]) if cand else None
    decision = "STOP"
    if ceil < 0.70:
        print(f"\n  DECISION: STOP. Even with the whole pool labelled, detection is {ceil*100:.0f}% (< 70%) on both feature sets.")
        print("  The unclassified laundering is not learnable enough from these inputs. Stop the AMLworld direction: write up the")
        print("  negative/partial results (drift extrapolation, zero-shot novelty and generated unknowns fail; labels help modestly),")
        print("  or pivot (cybersecurity leave-one-attack-out, or a fraud dataset with real analyst feedback).")
    elif best and o[best]["det"] >= 0.50 and o[best]["gain"] >= 0.15 and o[best]["lo"] > 0:
        decision = "BUILD"
        print(f"\n  DECISION: BUILD. Ceiling {ceil*100:.0f}%; {best} reaches {o[best]['det']*100:.0f}% (gain {o[best]['gain']:+.3f}, CI above 0)")
        print("  with <= 200 labels. Build the analyst-in-the-loop adaptive detector (label ~200 diverse/uncertain alerts, retrain).")
    else:
        decision = "PARTIAL"
        print(f"\n  DECISION: PARTIAL. Ceiling {ceil*100:.0f}% (learnable), but the best <=200-label arm ({best}) reaches only "
              f"{o[best]['det']*100:.0f}% (gain {o[best]['gain']:+.3f}).")
        print("  Real but modest: keep it as a secondary result rather than the headline.")
    ps = o["pseudo"]
    ok = ps["gain"] >= 0.05 and ps["lo"] > 0 and (o["base"]["known"] - ps["known"]) <= 0.02
    print(f"  Pseudo-labels (no analyst): {'PASS' if ok else 'FAIL'} (gain {ps['gain']:+.3f} [{ps['lo']:+.3f},{ps['hi']:+.3f}]); "
          f"combo_200 gain {o['combo_200']['gain']:+.3f} vs div_200 alone {o['div_200']['gain']:+.3f}")
    return decision, best_fs, fx


# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--size", default="HI-Small")
    ap.add_argument("--out", default="results_15_aml_final.json")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--benign-cap", type=int, default=200000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--budgets", default="50,200,500")
    ap.add_argument("--lab-weight", type=float, default=10.0)
    ap.add_argument("--pseudo-weight", type=float, default=5.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--feature-sets", default="v1,v2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.fast:
        args.seeds, args.benign_cap, args.n_estimators, args.rounds, args.budgets = 2, 60000, 100, 1, "50,200"
    args.budget_list = [int(b) for b in args.budgets.split(",")]
    if 200 not in args.budget_list:
        args.budget_list.append(200)
    fsets = [f.strip() for f in args.feature_sets.split(",")]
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
    rng = np.random.default_rng(args.seed)
    ben_rows = rng.choice(np.where(~lm)[0], min(args.benign_cap, int((~lm).sum())), replace=False)
    pos_rows = np.where(lm)[0]
    idx = np.r_[ben_rows, pos_rows]
    print("Building features (v1 + v2) on the full graph ...")
    Xall, names, v1_names = compute_features(df, idx)
    cols = {"v1": [names.index(c) for c in v1_names], "v2": list(range(len(names)))}
    print(f"  v1: {len(cols['v1'])} features, v2: {len(cols['v2'])} features ({time.time()-t0:.0f}s)")
    T = np.r_[np.full(len(ben_rows), "benign", dtype=object), typ[pos_rows]]
    A = np.r_[np.full(len(ben_rows), -1), att[pos_rows]]
    del df
    ben_idx = np.arange(len(ben_rows))
    known = sorted(k for k in set(typ[pos_rows]) if k not in ("unclassified", "") and
                   len(np.unique(att[pos_rows][typ[pos_rows] == k])) >= 3)
    u_all = np.where(T == "unclassified")[0]
    if len(u_all) < 100 or len(known) < 3:
        print("Too few unclassified rows or known typologies; check the patterns file parsed (script 13 --inspect).")
        sys.exit(1)
    print(f"  known typologies: {known}; unclassified rows: {len(u_all)}; benign pool {len(ben_idx)}; seeds {args.seeds}")

    runs = {f: [] for f in fsets}
    for s in range(args.seeds):
        r2 = np.random.default_rng(1000 + s)
        ben = r2.permutation(ben_idx)
        n = len(ben)
        sp = {"b_tr": ben[:int(.4 * n)], "b_pool": ben[int(.4 * n):int(.6 * n)],
              "b_va": ben[int(.6 * n):int(.75 * n)], "b_te": ben[int(.75 * n):]}
        ptr, pte = [], []
        for k in known:
            rows = np.where(T == k)[0]
            a = r2.permutation(np.unique(A[rows]))
            cut = max(1, int(.7 * len(a)))
            ptr.append(rows[np.isin(A[rows], a[:cut])])
            pte.append(rows[np.isin(A[rows], a[cut:])])
        sp["p_tr"], sp["p_te"] = np.concatenate(ptr), np.concatenate(pte)
        u = r2.permutation(u_all)
        nu = len(u)
        sp["u_pool"], sp["u_va"], sp["u_te"] = u[:int(.45 * nu)], u[int(.45 * nu):int(.55 * nu)], u[int(.55 * nu):]
        t1 = time.time()
        line = f"  seed {s}:"
        for f in fsets:
            r = run_fs(s, Xall[:, cols[f]], sp, args)
            runs[f].append(r)
            line += f" [{f}] base {r['base']['unseen']:.3f} ceil {r['ceiling']['unseen']:.3f} div_200 {r['div_200']['unseen']:.3f} |"
        print(line + f" ({time.time()-t1:.0f}s)")

    out_by_fs, U_by_fs = {}, {}
    for f in fsets:
        out_by_fs[f], U_by_fs[f], _ = report_fs(f, runs[f], args)
    decision, best_fs, fx = final_decision(out_by_fs, U_by_fs, args)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(clean({"config": vars(args), "decision": decision, "best_feature_set": best_fs,
                     "feature_effect": fx, "summary": out_by_fs, "per_seed": runs}), open(args.out, "w"), indent=2)
    print(f"\nResults written to {args.out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()