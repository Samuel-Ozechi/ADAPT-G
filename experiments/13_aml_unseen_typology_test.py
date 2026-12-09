"""
Unseen-typology fraud test on IBM AMLworld (script 13)

Question: if a money-laundering TYPOLOGY is hidden from training, does training with GENERATED unknown-like
fraud help the detector catch it, beyond simple mixed-up fraud?

Protocol: leave-one-typology-out. For each of the 8 AMLworld typologies (fan-out, fan-in, gather-scatter,
scatter-gather, cycle, random, bipartite, stack) in turn, hide it from training and validation, train on the other
7, and measure how many transactions of the hidden typology the model flags.
Alternative: --unclassified holdout trains on all eligible classified typologies and evaluates unmatched laundering
transactions as one unseen cohort. They are never used as training positives; this single-cohort result does not
support typology-cluster bootstrap comparisons.
  - 1% false positives: the alarm cutoff is the 99th percentile of the model's scores on VALIDATION benign
    transactions; the same cutoff is then applied to the test set. We report detection of the hidden typology at
    that cutoff, and the test false-positive rate actually obtained (should be ~1%).
  - Settings are chosen on validation only (known typologies + benign); the hidden typology is never used for
    any choice. Several seeds re-split the data.

Arms (all LightGBM on the same features; each synthetic arm adds syn_mult x (#known fraud) synthetic positives):
  plain       known fraud vs benign only.
  mixup       + mixed-up fraud: convex mixes of known-fraud pairs and 'halo' extrapolations away from normal.
  diff_known  + conditional diffusion samples of the KNOWN typologies (control: plain generative augmentation).
  diff_mix    + conditional diffusion samples under MIXED typology conditions (our idea: synthesise plausible
              in-between / unknown typologies).
  iforest     reference: Isolation Forest trained on benign only.
The diffusion model is a compact DDPM (100 steps) whose noise predictor is a small scikit-learn MLP, conditioned on
a one-hot typology vector; it is a lightweight stand-in for a full tabular diffusion model (e.g. TabDDPM).

DECISION RULE (fixed in advance; bootstrap over typologies):
  PROCEED      diff_mix beats mixup by >= 0.05 detection rate (mean over typologies, 95% CI > 0) AND beats plain (CI > 0)
  INCONCLUSIVE point gain over mixup >= 0.05 but a CI includes 0 -> add seeds / data
  STOP         otherwise
  Control: if diff_mix does not beat diff_known, the gain is not due to mixing typology conditions.

Features (computed label-free on the full transaction graph): per-account degree, unique counterparties, in/out
amounts for sender and receiver, reciprocity, same-day activity, time since previous transaction, amounts, payment
format, currency/bank flags, hour and weekday.

---------------------------------------------------------------------------------------------------------
DATA (IBM AMLworld, Kaggle):  https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
  Download HI-Small_Trans.csv and HI-Small_Patterns.txt (the small HI files are enough), put both in one folder,
  e.g. data/aml/.  (Mirror: https://ibm.box.com/v/AML-Anti-Money-Laundering-Data)
RUN
  pip install numpy pandas scikit-learn lightgbm
  python 13_aml_unseen_typology_test.py --data-dir data/aml --inspect      # check the files parse (fast)
  python 13_aml_unseen_typology_test.py --data-dir data/aml --fast         # ~10 min smoke run
  python 13_aml_unseen_typology_test.py --data-dir data/aml                # full run (roughly 30-60 min)
  If --inspect shows few or no typologies, paste its output to me; the Patterns.txt parser is defensive but I
  could not inspect the real file.
RAM: about 6-8 GB for HI-Small (5M rows). Use --max-rows 2000000 if memory is tight.
---------------------------------------------------------------------------------------------------------
"""
import argparse
import json
import re
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm is required: pip install lightgbm")
    sys.exit(1)

COLS = ["Timestamp", "from_bank", "from_acct", "to_bank", "to_acct", "amt_recv", "cur_recv",
        "amt_paid", "cur_paid", "fmt", "y"]
ARMS = ["plain", "mixup", "diff_known", "diff_mix", "iforest"]


# ======================================================================================
# Loading and parsing
# ======================================================================================
def find_file(root, name):
    root = Path(root)
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() == name.lower():
            return p
    return None


def load_trans(path, max_rows):
    df = pd.read_csv(path, header=0, names=COLS, nrows=max_rows or None,
                     dtype={"Timestamp": str, "from_bank": np.int32, "to_bank": np.int32, "from_acct": str,
                            "to_acct": str, "amt_recv": np.float64, "amt_paid": np.float64,
                            "cur_recv": "category", "cur_paid": "category", "fmt": "category", "y": np.int8})
    return df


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
    for i, (ts, fb, fa, tb, ta, amt) in zip(lm, zip(sub["Timestamp"], sub["from_bank"], sub["from_acct"],
                                                    sub["to_bank"], sub["to_acct"], sub["amt_recv"])):
        index.setdefault(tkey(ts, fb, fa, tb, ta, amt), []).append(i)
    matched = bad = 0
    for name, a, p in pat_rows:
        try:
            k = tkey(p[0], p[1], p[2], p[3], p[4], p[5])
        except Exception:
            bad += 1
            continue
        lst = index.get(k)
        if lst:
            i = lst.pop()
            typ[i], att[i] = name, a
            matched += 1
    unclassified = lm[typ[lm] == ""]
    typ[unclassified] = "unclassified"
    att[unclassified] = 10 ** 9 + unclassified
    return typ, att, matched, bad, len(pat_rows)


# ======================================================================================
# Features (label-free, full graph)
# ======================================================================================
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
    out_nu = np.bincount(pairs["u"].values, minlength=N)
    in_nu = np.bincount(pairs["v"].values, minlength=N)
    key, rev = u * N + v, v * N + u
    pc = pd.Series(key).value_counts()
    recip = pd.Series(rev).map(pc).fillna(0).values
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
# Synthetic-positive generators
# ======================================================================================
def mixup_synth(Zp, n, rng, lo, hi):
    """Half: convex mixes of two known-fraud rows. Half: 'halo' extrapolation away from the benign centre (0)."""
    h = n // 2
    a, b = Zp[rng.integers(0, len(Zp), h)], Zp[rng.integers(0, len(Zp), h)]
    lam = rng.uniform(0.2, 0.8, (h, 1))
    mixed = lam * a + (1 - lam) * b
    c = Zp[rng.integers(0, len(Zp), n - h)]
    halo = c * rng.uniform(1.2, 2.0, (n - h, 1))
    return np.clip(np.vstack([mixed, halo]), lo, hi)


class TabDDPM:
    """Compact conditional DDPM: epsilon-prediction MLP (scikit-learn), one-hot class condition."""

    def __init__(self, d, n_cls, T=100, hidden=(192, 192, 192), seed=0):
        self.d, self.K, self.T = d, n_cls, T
        self.betas = np.linspace(1e-4, 0.08, T)
        self.alphas = 1 - self.betas
        self.ab = np.cumprod(self.alphas)
        self.freqs = np.exp(np.linspace(0, np.log(50), 8))
        self.net = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                                learning_rate_init=1e-3, batch_size=512, max_iter=1, shuffle=False,
                                random_state=seed)

    def _inp(self, x, t, c):
        ang = (t[:, None] / self.T) * self.freqs[None, :] * np.pi
        return np.hstack([x, np.sin(ang), np.cos(ang), c])

    def fit(self, Z, cls, steps, rng, benign_share=0.2, batch=512):
        w = np.where(cls == 0, 0.0, 1.0)
        for k in range(1, self.K):
            m = cls == k
            if m.any():
                w[m] = 1.0 / m.sum()
        w = w / w.sum() * (1 - benign_share)
        mb = cls == 0
        w[mb] = benign_share / max(mb.sum(), 1)
        w = w / w.sum()
        eye = np.eye(self.K)
        for _ in range(steps):
            idx = rng.choice(len(Z), batch, p=w)
            x0, c = Z[idx], eye[cls[idx]]
            t = rng.integers(0, self.T, batch)
            eps = rng.standard_normal(x0.shape)
            xt = np.sqrt(self.ab[t])[:, None] * x0 + np.sqrt(1 - self.ab[t])[:, None] * eps
            self.net.partial_fit(self._inp(xt, t, c), eps)
        return self

    def sample(self, cvec, rng):
        n = len(cvec)
        x = rng.standard_normal((n, self.d))
        for t in reversed(range(self.T)):
            tt = np.full(n, t)
            eps_hat = self.net.predict(self._inp(x, tt, cvec))
            mean = (x - self.betas[t] / np.sqrt(1 - self.ab[t]) * eps_hat) / np.sqrt(self.alphas[t])
            x = mean + (np.sqrt(self.betas[t]) * rng.standard_normal(x.shape) if t > 0 else 0.0)
        return x


# ======================================================================================
# One (held-out typology, seed) experiment
# ======================================================================================
def split_attempts(att_ids, rng, f_tr=0.6, f_va=0.2):
    a = rng.permutation(np.unique(att_ids))
    if len(a) < 3:
        return a, a[:0], a[:0]
    n_tr, n_va = max(1, int(f_tr * len(a))), max(1, int(f_va * len(a)))
    return a[:n_tr], a[n_tr:n_tr + n_va], a[n_tr + n_va:]


def detect(s_ben_val, scores_list):
    thr = np.quantile(s_ben_val, 0.99)
    return [float((s > thr).mean()) if len(s) else float("nan") for s in scores_list]


def select_typologies(typ, att, laundering_mask, min_attempts, unclassified_mode, holdout_arg):
    """Return positive rows, training typologies, and requested holdout typologies."""
    include_unclassified = unclassified_mode in ("keep", "holdout")
    pos = np.where(laundering_mask & ((typ != "unclassified") | include_unclassified))[0]
    classified = sorted(k for k in set(typ[pos]) if k not in ("", "benign", "unclassified") and
                        len(np.unique(att[pos][typ[pos] == k])) >= min_attempts)

    # In holdout mode the unclassified samples are evaluation-only; in keep mode
    # they remain a training typology, preserving the previous behavior.
    train_typs = classified + (["unclassified"] if unclassified_mode == "keep" else [])
    available_holdouts = classified + (["unclassified"] if unclassified_mode == "holdout" else [])
    requested = [h.strip() for h in holdout_arg.split(",") if h.strip()]
    if requested:
        holdouts = [h for h in requested if h in available_holdouts]
    elif unclassified_mode == "holdout":
        holdouts = ["unclassified"]
    else:
        holdouts = classified
    return pos, train_typs, holdouts


def run_one(T, seed, D, args):
    rng = np.random.default_rng(seed * 1000 + zlib.crc32(T.encode()) % 997)
    X, typ, att, ben = D["X"], D["typ"], D["att"], D["ben_idx"]
    perm = rng.permutation(ben)
    n_tr, n_va = int(0.5 * len(perm)), int(0.2 * len(perm))
    b_tr, b_va, b_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    known = [k for k in D["typs"] if k != T]
    p_tr, p_va, p_te, c_tr = [], [], [], []
    for ci, k in enumerate(known, start=1):
        rows = np.where(typ == k)[0]
        a_tr, a_va, a_te = split_attempts(att[rows], rng)
        for sel, bucket in ((a_tr, p_tr), (a_va, p_va), (a_te, p_te)):
            r = rows[np.isin(att[rows], sel)]
            bucket.append(r)
            if bucket is p_tr:
                c_tr.append(np.full(len(r), ci))
    p_tr, p_va, p_te = (np.concatenate(p) for p in (p_tr, p_va, p_te))
    c_tr = np.concatenate(c_tr)
    unseen = np.where(typ == T)[0]

    tr_rows = np.r_[b_tr, p_tr]
    mu, sd = X[tr_rows].mean(0), X[tr_rows].std(0) + 1e-6
    Z = lambda idx: ((X[idx] - mu) / sd).astype(np.float64)
    Zb_tr, Zp_tr = Z(b_tr), Z(p_tr)
    rng_lo, rng_hi = np.vstack([Zb_tr, Zp_tr]).min(0), np.vstack([Zb_tr, Zp_tr]).max(0)
    margin = 0.1 * (rng_hi - rng_lo)
    lo, hi = rng_lo - margin, rng_hi + margin
    Zb_va, Zp_va, Zb_te, Zp_te, Zu = Z(b_va), Z(p_va), Z(b_te), Z(p_te), Z(unseen)
    n_syn = int(args.syn_mult * len(Zp_tr))

    synth = {"plain": None, "mixup": mixup_synth(Zp_tr, n_syn, rng, lo, hi)}
    if not args.no_diffusion:
        K = len(known) + 1
        nb = min(len(Zb_tr), args.diff_benign)
        bsel = rng.choice(len(Zb_tr), nb, replace=False)
        Zd = np.vstack([Zb_tr[bsel], Zp_tr])
        cls = np.r_[np.zeros(nb, int), c_tr]
        ddpm = TabDDPM(Zd.shape[1], K, seed=seed).fit(Zd, cls, args.diff_steps, rng)
        eye = np.eye(K)
        ck = rng.integers(1, K, n_syn)
        synth["diff_known"] = np.clip(ddpm.sample(eye[ck], rng), lo, hi)
        a = rng.integers(1, K, n_syn)
        b = (a - 1 + rng.integers(1, K - 1, n_syn)) % (K - 1) + 1
        lam = rng.uniform(args.mix_lo, args.mix_hi, (n_syn, 1))
        synth["diff_mix"] = np.clip(ddpm.sample(lam * eye[a] + (1 - lam) * eye[b], rng), lo, hi)

    res = {}
    for arm, Zs in synth.items():
        Xtr = np.vstack([Zb_tr, Zp_tr] + ([Zs] if Zs is not None else []))
        ytr = np.r_[np.zeros(len(Zb_tr)), np.ones(len(Zp_tr) + (len(Zs) if Zs is not None else 0))]
        best = None
        for nl in (15, 63):
            m = lgb.LGBMClassifier(n_estimators=args.n_estimators, learning_rate=0.05, num_leaves=nl,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   scale_pos_weight=args.pos_weight, random_state=seed, n_jobs=-1, verbose=-1)
            m.fit(Xtr, ytr)
            sc = [m.predict_proba(A)[:, 1] for A in (Zb_va, Zp_va, Zb_te, Zp_te, Zu)]
            seen_val = detect(sc[0], [sc[1]])[0]
            if best is None or seen_val > best[0]:
                best = (seen_val, sc)
        sc = best[1]
        det_known_val, det_known, det_unseen, fpr = detect(sc[0], [sc[1], sc[3], sc[4], sc[2]])
        res[arm] = dict(unseen=det_unseen, known=det_known, fpr=fpr, seen_val=det_known_val,
                        auc=float(roc_auc_score(np.r_[np.zeros(len(sc[2])), np.ones(len(sc[4]))],
                                                np.r_[sc[2], sc[4]])))
    iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1).fit(Zb_tr[:100000])
    s = [-iso.score_samples(A) for A in (Zb_va, Zp_va, Zb_te, Zp_te, Zu)]
    det_known_val, det_known, det_unseen, fpr = detect(s[0], [s[1], s[3], s[4], s[2]])
    res["iforest"] = dict(unseen=det_unseen, known=det_known, fpr=fpr, seen_val=det_known_val,
                          auc=float(roc_auc_score(np.r_[np.zeros(len(s[2])), np.ones(len(s[4]))], np.r_[s[2], s[4]])))
    res["_n"] = dict(unseen=len(unseen), known_train=len(p_tr), syn=n_syn)
    return res


# ======================================================================================
# Reporting
# ======================================================================================
def boot_diff(M, a, b, typs, n_boot, rng):
    """M[arm] -> array [n_typ, n_seed] of detection rates. Cluster bootstrap over typologies."""
    per = {k: np.nanmean(M[k], axis=1) for k in (a, b)}
    d = per[a] - per[b]
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def report(results, typs, seeds, args):
    arms = [a for a in ARMS if a in next(iter(results.values()))[0]]
    M = {a: np.array([[results[T][s][a]["unseen"] for s in range(seeds)] for T in typs]) for a in arms}
    K = {a: np.array([[results[T][s][a]["known"] for s in range(seeds)] for T in typs]) for a in arms}
    F = {a: np.array([[results[T][s][a]["fpr"] for s in range(seeds)] for T in typs]) for a in arms}
    A = {a: np.array([[results[T][s][a]["auc"] for s in range(seeds)] for T in typs]) for a in arms}
    print("\n" + "=" * 100)
    print(f"DETECTION OF THE HIDDEN TYPOLOGY at the validation-set 1% false-positive cutoff (mean over {seeds} seeds)")
    print("=" * 100)
    print(f"{'hidden typology':<18s}" + "".join(f"{a:>12s}" for a in arms) + f"{'#tx hidden':>12s}")
    for i, T in enumerate(typs):
        print(f"{T:<18s}" + "".join(f"{np.nanmean(M[a][i]):>12.3f}" for a in arms) + f"{results[T][0]['_n']['unseen']:>12d}")
    print(f"{'MEAN':<18s}" + "".join(f"{np.nanmean(M[a]):>12.3f}" for a in arms))
    print(f"{'(known-typology det.)':<18s}" + "".join(f"{np.nanmean(K[a]):>12.3f}" for a in arms))
    print(f"{'(test FPR obtained)':<18s}" + "".join(f"{np.nanmean(F[a]):>12.4f}" for a in arms))
    print(f"{'(AUROC hidden/benign)':<18s}" + "".join(f"{np.nanmean(A[a]):>12.3f}" for a in arms))

    rng = np.random.default_rng(args.seed)
    out = {"mean": {a: float(np.nanmean(M[a])) for a in arms}, "diffs": {}}
    verdict = None
    if typs == ["unclassified"]:
        print("\nUnclassified is a single evaluation cohort; typology-cluster bootstrap comparisons and the original verdict rule do not apply.")
        return out, "NOT_APPLICABLE", M
    if "diff_mix" in arms:
        print("\n" + "-" * 100)
        print("Paired differences in detection rate (mean over typologies, 95% bootstrap CI)")
        print("-" * 100)
        for a, b, label in (("mixup", "plain", "mixed-up fraud vs plain (does the existing approach help?)"),
                            ("diff_known", "plain", "generic diffusion augmentation vs plain"),
                            ("diff_mix", "plain", "OUR IDEA vs plain"),
                            ("diff_mix", "mixup", "OUR IDEA vs mixed-up fraud   <- decision comparison"),
                            ("diff_mix", "diff_known", "mixing conditions vs generic diffusion (control)")):
            d = boot_diff(M, a, b, typs, args.n_boot, rng)
            out["diffs"][f"{a}-{b}"] = d
            print(f"  {label:<62s} {d[0]:+.3f}  [{d[1]:+.3f}, {d[2]:+.3f}]")
        d_mu, d_pl = out["diffs"]["diff_mix-mixup"], out["diffs"]["diff_mix-plain"]
        d_ctl = out["diffs"]["diff_mix-diff_known"]
        print("\n" + "=" * 100)
        print("VERDICT")
        print("=" * 100)
        if d_mu[0] >= 0.05 and d_mu[1] > 0 and d_pl[1] > 0:
            verdict = "PROCEED"
            print("  PROCEED: generated unknown-like fraud beats mixed-up fraud by >= 0.05 and beats plain, with CI above 0.")
            if d_ctl[1] <= 0:
                print("  Note: it does NOT clearly beat generic diffusion augmentation, so mixing typology conditions is not the cause;")
                print("  a plain generative augmenter may be enough.")
        elif d_mu[0] >= 0.05:
            verdict = "INCONCLUSIVE"
            print("  INCONCLUSIVE: the point gain over mixed-up fraud is >= 0.05 but a CI includes 0. Add seeds (--seeds 5) or data.")
        else:
            verdict = "STOP"
            print("  STOP: generated unknown-like fraud does not beat mixed-up fraud by the required margin.")
    return out, verdict, M


# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--size", default="HI-Small")
    ap.add_argument("--out", default="results_13_aml.json")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--benign-cap", type=int, default=200000)
    ap.add_argument("--holdout", default="", help="comma list of typologies to hold out (default: all eligible typologies; with --unclassified holdout, defaults to unclassified only)")
    ap.add_argument("--min-attempts", type=int, default=8)
    ap.add_argument("--unclassified", choices=["drop", "keep", "holdout"], default="drop",
                    help="drop unmatched laundering rows, include them as a training typology, or evaluate them only as the unseen holdout")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--syn-mult", type=float, default=1.0)
    ap.add_argument("--diff-steps", type=int, default=3000)
    ap.add_argument("--diff-benign", type=int, default=10000)
    ap.add_argument("--mix-lo", type=float, default=0.1)
    ap.add_argument("--mix-hi", type=float, default=0.9)
    ap.add_argument("--no-diffusion", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=300)
    ap.add_argument("--pos-weight", type=float, default=10.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.fast:
        args.seeds, args.benign_cap, args.diff_steps, args.n_estimators = 1, 60000, 800, 100
    t0 = time.time()

    tp, pp = find_file(args.data_dir, f"{args.size}_Trans.csv"), find_file(args.data_dir, f"{args.size}_Patterns.txt")
    if tp is None or pp is None:
        print(f"Could not find {args.size}_Trans.csv and {args.size}_Patterns.txt under {args.data_dir}.")
        print("Download them from https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml")
        sys.exit(1)
    print(f"Reading {tp.name} ...")
    df = load_trans(tp, args.max_rows)
    print(f"  {len(df)} transactions, {int(df['y'].sum())} laundering ({df['y'].mean()*100:.3f}%)")
    pat = parse_patterns(pp)
    typ, att, matched, bad, tot = label_typologies(df, pat)
    print(f"Patterns file: {tot} pattern rows parsed, {matched} matched to transactions, {bad} unreadable")
    if tot and matched / max(tot, 1) < 0.8 and args.max_rows == 0:
        print("  WARNING: <80% of pattern rows matched; the file format may differ from what the parser expects.")
    lm = df["y"].values == 1
    cnt = pd.Series(typ[lm]).value_counts()
    nat = pd.Series(att[lm & (typ != "unclassified")]).groupby(typ[lm & (typ != "unclassified")]).nunique()
    print("\nLaundering transactions by typology (attempts in brackets):")
    for k, c in cnt.items():
        print(f"  {k:<18s}{c:>7d}" + (f"  ({int(nat.get(k, 0))})" if k != "unclassified" else "  (not in any pattern)"))
    if args.inspect:
        print("\nFirst lines of the patterns file:")
        with open(pp, encoding="utf-8", errors="ignore") as f:
            for _, line in zip(range(8), f):
                print("  " + line.rstrip()[:130])
        return

    print("\nBuilding features on the full graph ...")
    Xall, names = build_features(df)
    print(f"  {len(names)} features ({time.time()-t0:.0f}s)")
    rng = np.random.default_rng(args.seed)
    benign = np.where(~lm)[0]
    ben = rng.choice(benign, min(args.benign_cap, len(benign)), replace=False)
    pos, training_typs, holdouts = select_typologies(
        typ, att, lm, args.min_attempts, args.unclassified, args.holdout)
    idx = np.r_[ben, pos]
    D = {"X": Xall[idx], "typ": np.r_[np.full(len(ben), "benign", dtype=object), typ[pos]],
         "att": np.r_[np.full(len(ben), -1), att[pos]], "ben_idx": np.arange(len(ben))}
    del Xall
    D["typs"] = training_typs
    typs_all = sorted(k for k in set(typ[pos]) if k not in ("", "benign", "unclassified") and
                      len(np.unique(att[pos][typ[pos] == k])) >= args.min_attempts)
    if len(typs_all) < 3 or not holdouts:
        print(f"Too few eligible training typologies or no valid holdout: {typs_all}; requested {holdouts}.")
        sys.exit(1)
    print(f"Training typologies: {training_typs}; holding out: {holdouts}; seeds: {args.seeds}; benign pool {len(ben)}")

    results = {}
    for T in holdouts:
        results[T] = []
        for s in range(args.seeds):
            t1 = time.time()
            r = run_one(T, s, D, args)
            results[T].append(r)
            print(f"  hold out {T:<16s} seed {s}: plain {r['plain']['unseen']:.3f} | mixup {r['mixup']['unseen']:.3f}"
                  + (f" | diff_known {r['diff_known']['unseen']:.3f} | diff_mix {r['diff_mix']['unseen']:.3f}" if 'diff_mix' in r else "")
                  + f" | iforest {r['iforest']['unseen']:.3f}  ({time.time()-t1:.0f}s)")
    out, verdict, M = report(results, holdouts, args.seeds, args)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    json.dump(clean({"config": vars(args), "typologies": holdouts, "summary": out, "verdict": verdict,
                     "per_run": results}), open(args.out, "w"), indent=2)
    print(f"\nResults written to {args.out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()