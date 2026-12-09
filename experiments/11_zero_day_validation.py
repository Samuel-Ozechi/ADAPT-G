"""
Zero-day family validation (script 11)  -  follow-up to script 10.

Script 10 showed the real gap is NEW FAMILIES (LAMDA novel-family PR-AUC ~0.31 vs ~0.53 oracle) and that
mean-drift extrapolation / mimicry augmentation do not close it. This script tests approaches that target
that gap directly, against the same baseline (tuned LightGBM on a capped expanding window).

Needs 10_evolving_malware_validation.py in the same folder (loaders + windowing are reused).
Datasets: --dataset lamda | apigraph | bodmas   (BODMAS is saturated; LAMDA and APIGraph are the real tests)

ZERO-DAY definition: a malware sample is "zero-day" for window k if its (known, non-singleton) family does
NOT appear anywhere in the model's training history. Metric 'novel' = PR-AUC of zero-day malware vs ALL
benign in the test half T_k; 'clean' = all malware vs benign. Windows with < 30 zero-day positives are
skipped for the novel metric.

ARMS
  Reference       expanding   tuned LightGBM, capped expanding window (temporal-split tuning)
  Upper bound     oracle      history + the real other half of window k (sees the new families)
  A. Novelty (zero-shot; benign-only models, no malware labels needed)
     nov_resid    distance from the benign linear subspace (SVD reconstruction residual)   [stand-alone]
     nov_cdist    distance to the nearest benign cluster centre in that subspace            [stand-alone]
     fuse         0.7*rank(classifier) + w*rank(novelty), w=--fuse-weight (default 0.3)
     nov_feat     LightGBM with the two novelty scores as extra features (benign rows are cross-fitted
                  so a benign row is never scored by a model that was fitted on it)
  B. Family-aware training (zero-shot)
     fam_weight   malware weighted by 1/sqrt(family size) so large families do not dominate
     lfo          hyper-parameters chosen by LEAVE-FAMILY-OUT cross-validation on the first 3 windows,
                  instead of the temporal-split protocol used for 'expanding' (same grid for both)
  C. Few-shot adaptation (needs labels; a RESPONSE-SPEED question, not zero-shot)
     shot_{rand,unc,nov}_{B}   analysts label B samples from the new window's unlabelled pool, chosen at
                  random / by classifier uncertainty / by highest novelty; these are added to the
                  history with weight --shot-weight and the model is retrained.
Gates (per dataset; --target default 0.02):
  HEADROOM : oracle - expanding >= 0.04 on novel AP
  an arm PASSES if novel-AP gain >= target with 95% CI > 0 AND clean-AP change >= -0.01.
  Arms are reported as a % of the headroom they close.
Cross-dataset decision:  python 11_zero_day_validation.py --summarize results_11_lamda.json results_11_apigraph.json

Hygiene: tuning uses only the first three usable windows; novelty models are fitted on benign HISTORY only;
rank-fusion normalises ranks within the test set (label-free, transductive); oracle uses real window-k labels
and is only an upper bound.

Run:
  python 11_zero_day_validation.py --dataset lamda    --data-dir data/lamda
  python 11_zero_day_validation.py --dataset apigraph --data-dir data/apigraph
  (add --fast for a quick pass, --test-stride 2 to evaluate every second window)
"""
import argparse
import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import MaxAbsScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm is required: pip install lightgbm")
    sys.exit(1)

_p = Path(__file__).parent / "10_evolving_malware_validation.py"
if not _p.exists():
    print(f"Missing {_p.name} next to this script (its loaders are reused).")
    sys.exit(1)
_spec = importlib.util.spec_from_file_location("evo10", _p)
evo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evo)
UNK, BEN = evo.UNK, evo.BEN

GRID = [dict(num_leaves=nl, min_child_samples=mc, colsample=cs, pos_weight=1.0)
        for nl in (15, 63) for mc in (20, 200) for cs in (0.1, 0.4)]
ZERO_SHOT = ["fuse", "nov_feat", "fam_weight", "lfo"]


# ======================================================================================
# Model helpers
# ======================================================================================
def fit_predict(Xtr, ytr, Xtests, params, args, sw=None):
    outs = [np.zeros(X.shape[0]) for X in Xtests]
    for sd in range(args.n_seeds):
        m = lgb.LGBMClassifier(
            n_estimators=args.n_estimators, learning_rate=0.05, num_leaves=params["num_leaves"],
            min_child_samples=params["min_child_samples"], scale_pos_weight=params["pos_weight"],
            subsample=0.8, subsample_freq=1, colsample_bytree=params["colsample"], reg_lambda=1.0,
            random_state=sd, n_jobs=-1, verbose=-1, force_col_wise=True)
        m.fit(Xtr, ytr, sample_weight=sw)
        for i, X in enumerate(Xtests):
            outs[i] += m.predict_proba(X)[:, 1]
    return [o / args.n_seeds for o in outs]


def append_cols(X, F):
    F = np.asarray(F, dtype=np.float32)
    return sp.hstack([X, sp.csr_matrix(F)]).tocsr() if sp.issparse(X) else np.hstack([X, F])


def rank01(x):
    return rankdata(x) / len(x)


def tune_temporal(D, ok, args):
    if args.no_tune or len(ok) < 3:
        return GRID[4]
    tr = np.concatenate([ok[0]["idx"], ok[1]["idx"]])
    va = ok[2]["idx"]
    best, best_ap = None, -1
    print("Tuning (temporal split: windows 0-1 -> 2), 8 configs...")
    for p in GRID:
        a = evo.ap(D["y"][va], fit_predict(D["X"][tr], D["y"][tr], [D["X"][va]], p, args)[0])
        if a > best_ap:
            best, best_ap = p, a
    print(f"  chosen {best}  (val AP {best_ap:.4f})")
    return best


def tune_lfo(D, ok, args, rng):
    if args.no_tune or len(ok) < 3:
        return GRID[4]
    idx = np.concatenate([w["idx"] for w in ok[:3]])
    idx = idx[evo.stratified_cap(D["y"][idx], args.lfo_cap, rng)]
    X, y, fam = D["X"][idx], D["y"][idx], D["family"][idx]
    groups = np.array([(f if (yy == 1 and f != UNK) else f"R{rng.integers(0, 60)}") for f, yy in zip(fam, y)])
    best, best_ap = None, -1
    print("Tuning (leave-family-out CV on windows 0-2, 3 folds), 8 configs...")
    for p in GRID:
        aps = []
        for tr, te in GroupKFold(n_splits=3).split(X, y, groups):
            if y[te].sum() < 20 or y[tr].sum() < 20:
                continue
            aps.append(evo.ap(y[te], fit_predict(X[tr], y[tr], [X[te]], p, args)[0]))
        a = float(np.mean(aps)) if aps else -1
        if a > best_ap:
            best, best_ap = p, a
    print(f"  chosen {best}  (leave-family-out AP {best_ap:.4f})")
    return best


# ======================================================================================
# Novelty (benign-only)
# ======================================================================================
class Novelty:
    def __init__(self, n_comp, n_clusters, seed):
        self.n_comp, self.n_clusters, self.seed = n_comp, n_clusters, seed

    def fit(self, Xb):
        self.sc = MaxAbsScaler().fit(Xb)
        Xs = self.sc.transform(Xb)
        k = max(2, min(self.n_comp, Xs.shape[1] - 1, Xs.shape[0] - 1))
        self.svd = TruncatedSVD(k, random_state=self.seed).fit(Xs)
        P = self.svd.transform(Xs)
        self.km = MiniBatchKMeans(self.n_clusters, random_state=self.seed, n_init=3, batch_size=2048).fit(P)
        return self

    def score(self, X):
        Xs = self.sc.transform(X)
        P = self.svd.transform(Xs)
        sq = np.asarray(Xs.multiply(Xs).sum(1)).ravel() if sp.issparse(Xs) else (Xs ** 2).sum(1)
        resid = np.sqrt(np.maximum(sq - (P ** 2).sum(1), 0.0))
        cdist = self.km.transform(P).min(1)
        return np.column_stack([resid, cdist])


class CrossNovelty:
    """Two novelty models fitted on disjoint benign halves; benign history rows are scored by the model that
    did NOT see them. Anything else (malware, test, pool) is scored by the average of both."""

    def __init__(self, args, rng):
        self.args, self.rng = args, rng

    def fit(self, Xh, yh):
        ben = self.rng.permutation(np.where(yh == 0)[0])
        half = len(ben) // 2
        A, B = ben[:half][:self.args.nov_ref], ben[half:][:self.args.nov_ref]
        seed = int(self.rng.integers(1 << 30))
        self.mA = Novelty(self.args.nov_comp, self.args.nov_clusters, seed).fit(Xh[A])
        self.mB = Novelty(self.args.nov_comp, self.args.nov_clusters, seed + 1).fit(Xh[B])
        sA, sB = self.mA.score(Xh), self.mB.score(Xh)
        F = (sA + sB) / 2
        F[B] = sA[B]
        F[A] = sB[A]
        return F

    def score(self, X):
        return (self.mA.score(X) + self.mB.score(X)) / 2


def novelty_rank(F):
    return (rank01(F[:, 0]) + rank01(F[:, 1])) / 2


def family_weights(yh, famh):
    w = np.ones(len(yh), dtype=np.float32)
    mal = np.where(yh == 1)[0]
    if len(mal) == 0:
        return w
    names, counts = np.unique(famh[mal], return_counts=True)
    size = dict(zip(names, counts))
    med = float(np.median(counts[[n != UNK for n in names]])) if (names != UNK).any() else 1.0
    c = np.array([med if famh[i] == UNK else size[famh[i]] for i in mal], dtype=np.float64)
    ww = 1.0 / np.sqrt(c)
    w[mal] = (ww / ww.mean()).astype(np.float32)
    return w


def recall_at_fpr(y, s, pos_mask, fpr=0.01):
    ben = s[y == 0]
    if pos_mask.sum() == 0 or len(ben) == 0:
        return float("nan")
    return float((s[pos_mask] > np.quantile(ben, 1 - fpr)).mean())


# ======================================================================================
# One test window
# ======================================================================================
def method_names(args):
    ms = ["expanding", "oracle", "nov_resid", "nov_cdist", "fuse", "nov_feat", "fam_weight", "lfo"]
    for B in args.shot_list:
        for st in ("rand", "unc", "nov"):
            ms.append(f"shot_{st}_{B}")
    return ms


def run_window(D, ok, k, params_t, params_l, args, rng):
    X, y, fam = D["X"], D["y"], D["family"]
    pos = {w["w"]: i for i, w in enumerate(ok)}
    i = pos[k]
    Wk = ok[i]
    hist_idx = np.concatenate([w["idx"] for w in ok[max(0, i - args.max_hist_windows):i]])
    Xh, yh, famh = X[hist_idx], y[hist_idx], fam[hist_idx]

    tr_i, te_i = train_test_split(np.arange(Wk["n"]), test_size=0.5, stratify=y[Wk["idx"]], random_state=2000 + k)
    Wtr, Wte = Wk["idx"][tr_i], Wk["idx"][te_i]
    XT, yT, famT = X[Wte], y[Wte], fam[Wte]
    XP, yP = X[Wtr], y[Wtr]
    seen = set(famh[yh == 1]) - {UNK}
    novT = (yT == 1) & (famT != UNK) & np.array([f not in seen for f in famT])

    scores = {}
    s_exp, s_exp_pool = fit_predict(Xh, yh, [XT, XP], params_t, args)
    scores["expanding"] = s_exp
    scores["oracle"] = fit_predict(evo.vstack([Xh, XP]), np.concatenate([yh, yP]), [XT], params_t, args)[0]

    # A. novelty
    nov = CrossNovelty(args, rng)
    Fh = nov.fit(Xh, yh)
    FT, FP = nov.score(XT), nov.score(XP)
    scores["nov_resid"], scores["nov_cdist"] = FT[:, 0], FT[:, 1]
    scores["fuse"] = (1 - args.fuse_weight) * rank01(s_exp) + args.fuse_weight * novelty_rank(FT)
    scores["nov_feat"] = fit_predict(append_cols(Xh, Fh), yh, [append_cols(XT, FT)], params_t, args)[0]

    # B. family-aware
    scores["fam_weight"] = fit_predict(Xh, yh, [XT], params_t, args, sw=family_weights(yh, famh))[0]
    scores["lfo"] = fit_predict(Xh, yh, [XT], params_l, args)[0] if params_l != params_t else s_exp

    # C. few-shot
    nov_pool = novelty_rank(FP)
    for B in args.shot_list:
        B = min(B, len(yP))
        sel = {"rand": rng.choice(len(yP), B, replace=False),
               "unc": np.argsort(np.abs(s_exp_pool - 0.5))[:B],
               "nov": np.argsort(-nov_pool)[:B]}
        for st, ix in sel.items():
            Xtr = evo.vstack([Xh, XP[ix]])
            ytr = np.concatenate([yh, yP[ix]])
            sw = np.concatenate([np.ones(len(yh)), np.full(len(ix), args.shot_weight)])
            scores[f"shot_{st}_{B}"] = fit_predict(Xtr, ytr, [XT], params_t, args, sw=sw)[0]

    recall = {m: recall_at_fpr(yT, s, novT) for m, s in scores.items()} if novT.sum() >= 30 else {}
    return {"y": yT, "novel": novT, "scores": scores, "recall": recall,
            "info": dict(k=k, test_rows=len(yT), test_mal=int(yT.sum()), zero_day=int(novT.sum()),
                         hist_rows=len(yh), period=f"{evo.pname(Wk['p_lo'])}..{evo.pname(Wk['p_hi'])}",
                         hist_families=len(seen))}


# ======================================================================================
# Aggregation / verdict
# ======================================================================================
def aggregate(results, methods, args):
    rng = np.random.default_rng(args.seed)
    keys = sorted(results)
    views = ["clean", "novel"]

    def compute(weights):
        out = np.full((2, len(methods), len(keys)), np.nan)
        for wi, k in enumerate(keys):
            r = results[k]
            w = weights[k]
            w_nov = w * ((r["y"] == 0) | r["novel"])
            for mi, m in enumerate(methods):
                out[0, mi, wi] = evo.ap(r["y"], r["scores"][m], w)
                if r["novel"].sum() >= 30:
                    out[1, mi, wi] = evo.ap(r["y"], r["scores"][m], w_nov)
        return out

    point = compute({k: np.ones(len(results[k]["y"])) for k in keys})
    boots = []
    print(f"\nBootstrapping ({args.n_boot} replicates over test rows)...")
    for _ in range(args.n_boot):
        weights = {k: np.bincount(rng.integers(0, len(results[k]["y"]), len(results[k]["y"])),
                                  minlength=len(results[k]["y"])).astype(float) for k in keys}
        boots.append(compute(weights))
    return point, np.array(boots), views, keys


def summarize(point, boots, methods, results, keys, args):
    mi = {m: i for i, m in enumerate(methods)}

    def diff(v, a, b):
        vi = 0 if v == "clean" else 1
        pt = np.nanmean(point[vi, mi[a], :] - point[vi, mi[b], :])
        bs = np.nanmean(boots[:, vi, mi[a], :] - boots[:, vi, mi[b], :], axis=-1)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return float(pt), float(lo), float(hi)

    n_nov = int(np.sum(~np.isnan(point[1, 0, :])))
    hr = float(np.nanmean(point[1, mi["oracle"], :] - point[1, mi["expanding"], :]))
    hr_clean = float(np.nanmean(point[0, mi["oracle"], :] - point[0, mi["expanding"], :]))
    rec_mean = {}
    for m in methods:
        v = [results[k]["recall"].get(m, np.nan) for k in keys if results[k]["recall"]]
        rec_mean[m] = float(np.nanmean(v)) if v else float("nan")

    print("\n" + "=" * 116)
    print(f"RESULTS: {len(keys)} test windows ({n_nov} with >= 30 zero-day positives). Mean PR-AUC; d = difference vs 'expanding' (95% CI)")
    print("=" * 116)
    print(f"{'method':<16s}| {'clean AP':>8s} {'d [95% CI]':>24s} | {'novel AP':>8s} {'d [95% CI]':>24s} | {'%headroom':>9s} | {'zero-day recall@1%FPR':>21s}")
    table = {}
    for m in methods:
        row = f"{m:<16s}|"
        rec = {}
        for v in ("clean", "novel"):
            vi = 0 if v == "clean" else 1
            mean = float(np.nanmean(point[vi, mi[m], :]))
            if m == "expanding":
                rec[v] = {"ap": mean, "d": 0.0, "lo": 0.0, "hi": 0.0}
                row += f" {mean:8.4f} {'(reference)':>24s} |"
            else:
                d = diff(v, m, "expanding")
                rec[v] = {"ap": mean, "d": d[0], "lo": d[1], "hi": d[2]}
                row += f" {mean:8.4f} {d[0]:+8.4f} [{d[1]:+.4f},{d[2]:+.4f}] |"
        frac = rec["novel"]["d"] / hr if hr > 0 else float("nan")
        rec["pct_headroom"] = frac
        rec["recall"] = rec_mean[m]
        row += f" {frac*100:8.1f}% | {rec_mean[m]:21.3f}"
        print(row)
        table[m] = rec

    print(f"\nHeadroom (oracle - expanding): novel {hr:+.4f} | clean {hr_clean:+.4f}   (need novel >= 0.04)")
    gates = {"headroom": {"novel": hr, "clean": hr_clean, "pass": bool(hr >= 0.04)}, "arms": {}}
    for m in methods:
        if m in ("expanding", "oracle", "nov_resid", "nov_cdist"):
            continue
        t = table[m]
        gates["arms"][m] = bool(t["novel"]["d"] >= args.target and t["novel"]["lo"] > 0 and t["clean"]["d"] >= -0.01)

    print("\n" + "=" * 116)
    print(f"VERDICT (target = {args.target:.3f} novel-AP gain, 95% CI > 0, clean AP not worse by > 0.01)")
    print("=" * 116)
    print(f"  HEADROOM gate: {'PASS' if gates['headroom']['pass'] else 'FAIL'}")
    zs = [m for m in ZERO_SHOT if gates["arms"].get(m)]
    fs = [m for m in gates["arms"] if m.startswith("shot_") and gates["arms"][m]]
    print(f"  Zero-shot arms passing : {zs if zs else 'none'}")
    print(f"  Few-shot arms passing  : {fs if fs else 'none'}")
    best_shot = max((m for m in table if m.startswith("shot_")), key=lambda m: table[m]["novel"]["d"], default=None)
    if best_shot:
        print(f"  Best few-shot arm: {best_shot} closes {table[best_shot]['pct_headroom']*100:.1f}% of the zero-day headroom")
    if not gates["headroom"]["pass"]:
        print("  => Little zero-day headroom on this dataset; it cannot discriminate between approaches.")
    elif zs:
        print("  => A ZERO-SHOT approach beats the baseline with CI support here: candidate for the core method.")
    elif fs:
        print("  => No zero-shot approach helps, but label-efficient ADAPTATION does: reframe around rapid adaptation.")
    else:
        print("  => Headroom exists but none of the tested arms captured it.")
    return table, gates


def combine(paths):
    js = [json.load(open(p)) for p in paths]
    arms = list(js[0]["gates"]["arms"].keys())
    print("=" * 100)
    print("CROSS-DATASET SUMMARY  (novel-family AP gain over 'expanding'; * = passes gate)")
    print("=" * 100)
    print(f"{'arm':<16s}" + "".join(f"{j['dataset']:>22s}" for j in js) + f"{'#pass':>8s}")
    print(f"{'headroom (novel)':<16s}" + "".join(f"{j['gates']['headroom']['novel']:>+22.4f}" for j in js))
    npass = {}
    for a in arms:
        row, c = f"{a:<16s}", 0
        for j in js:
            d = j["table"][a]["novel"]["d"]
            ps = j["gates"]["arms"].get(a, False)
            c += ps
            row += f"{d:>+21.4f}{'*' if ps else ' '}"
        npass[a] = c
        print(row + f"{c:>8d}")
    print()
    zs = [a for a in ZERO_SHOT if npass.get(a, 0) >= 2]
    fs = [a for a in npass if a.startswith("shot_") and npass[a] >= 2]
    if zs:
        print(f"  Zero-shot arms passing on >= 2 datasets: {zs} -> build the paper around the best of these.")
    elif fs:
        print(f"  No zero-shot arm replicates, but few-shot arms pass on >= 2 datasets: {fs}")
        print("  -> reframe: rapid, label-efficient adaptation to new families (e.g. amplify the few labelled samples with a generator).")
    elif any(v == 1 for v in npass.values()):
        print("  Only single-dataset passes: promising but not established; replicate before committing.")
    else:
        print("  No arm passes on any dataset: the zero-day gap is real but these approaches do not close it.")


# ======================================================================================
def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--dataset", choices=["bodmas", "apigraph", "lamda"])
    ap_.add_argument("--data-dir")
    ap_.add_argument("--out", default=None)
    ap_.add_argument("--summarize", nargs="+", metavar="JSON")
    ap_.add_argument("--window-months", type=int, default=None)
    ap_.add_argument("--max-rows-per-window", type=int, default=20000)
    ap_.add_argument("--first-test-window", type=int, default=4)
    ap_.add_argument("--max-hist-windows", type=int, default=4)
    ap_.add_argument("--test-stride", type=int, default=1, help="evaluate every n-th test window")
    ap_.add_argument("--shots", default="50,200")
    ap_.add_argument("--shot-weight", type=float, default=5.0)
    ap_.add_argument("--fuse-weight", type=float, default=0.3)
    ap_.add_argument("--nov-ref", type=int, default=20000, help="benign rows per novelty model")
    ap_.add_argument("--nov-comp", type=int, default=64)
    ap_.add_argument("--nov-clusters", type=int, default=48)
    ap_.add_argument("--lfo-cap", type=int, default=30000)
    ap_.add_argument("--n-estimators", type=int, default=200)
    ap_.add_argument("--n-seeds", type=int, default=1)
    ap_.add_argument("--n-boot", type=int, default=100)
    ap_.add_argument("--target", type=float, default=0.02)
    ap_.add_argument("--no-tune", action="store_true")
    ap_.add_argument("--fast", action="store_true")
    ap_.add_argument("--seed", type=int, default=0)
    args = ap_.parse_args()

    if args.summarize:
        combine(args.summarize)
        return
    if not args.dataset or not args.data_dir:
        ap_.error("--dataset and --data-dir are required")
    if args.fast:
        args.n_estimators, args.max_rows_per_window, args.n_boot = 100, 8000, 30
        args.max_hist_windows, args.no_tune, args.nov_ref = 3, True, 5000
    args.shot_list = [int(s) for s in args.shots.split(",")]
    wm = args.window_months or evo.DEFAULT_WINDOW_MONTHS[args.dataset]
    cap_month = int(math.ceil(args.max_rows_per_window / wm))
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    print(f"Loading {args.dataset} from {args.data_dir} (cap {cap_month} rows/month, window = {wm} month(s))...")
    loader = {"bodmas": evo.load_bodmas, "apigraph": evo.load_apigraph, "lamda": evo.load_lamda}[args.dataset]
    D = loader(args.data_dir, cap_month, rng)
    W, _ = evo.build_windows(D, wm)
    ok = [w for w in W if w["ok"]]
    print(f"Loaded {D['X'].shape[0]} rows x {D['X'].shape[1]} features; {len(ok)} usable windows "
          f"({evo.pname(ok[0]['p_lo'])}..{evo.pname(ok[-1]['p_hi'])}); {len(D['first'])} known families; {time.time()-t0:.0f}s")
    if len(ok) < args.first_test_window + 2:
        print("Too few usable windows; lower --first-test-window or --window-months.")
        sys.exit(1)

    params_t = tune_temporal(D, ok, args)
    params_l = tune_lfo(D, ok, args, rng)
    methods = method_names(args)
    test_ids = [w["w"] for w in ok[args.first_test_window::args.test_stride]]
    print(f"\nTest windows: {test_ids}; arms: {len(methods)}")
    results = {}
    for k in test_ids:
        t1 = time.time()
        r = run_window(D, ok, k, params_t, params_l, args, rng)
        results[k] = r
        i = r["info"]
        print(f"  window {k} ({i['period']}): test {i['test_rows']} rows ({i['test_mal']} malware, {i['zero_day']} zero-day; "
              f"{i['hist_families']} families in history), {time.time()-t1:.0f}s")

    point, boots, views, keys = aggregate(results, methods, args)
    table, gates = summarize(point, boots, methods, results, keys, args)
    out = args.out or f"results_11_{args.dataset}.json"

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    json.dump(clean({"dataset": args.dataset, "config": {k: v for k, v in vars(args).items()},
                     "params_temporal": params_t, "params_lfo": params_l, "windows_tested": keys,
                     "table": table, "gates": gates}), open(out, "w"), indent=2)
    print(f"\nResults written to {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()