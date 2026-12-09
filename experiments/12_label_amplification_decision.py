"""
Label-amplification and decision test (script 12)  -  the run that should settle the research direction.

Script 11 showed: zero-shot approaches fail, but a few labelled samples from the new window close 20-60% of the
zero-day gap. Three questions decide what to build, and this script answers all of them:

  Q1  Does a GENERATOR add value, or do cheap uses of the same labels capture the gain?
  Q2  Does the adaptation gain survive LABEL DELAY (labels from early in the window, test on later samples)?
  Q3  How many labels are needed (label-efficiency curve)?  Does diversity-aware selection beat uncertainty?

Needs 10_evolving_malware_validation.py and 11_zero_day_validation.py in the same folder.

PROTOCOLS
  concurrent : T_k = random half of window k; label pool = the other half (as in script 11).
  delayed    : label pool = earliest ~40% of window k by month; test = latest ~30% (a ~30% gap = labelling delay).
               Skipped automatically when a window spans < 3 distinct months (e.g. 1-month BODMAS windows).
ARMS (budget B labels chosen from the pool by classifier uncertainty, retrained with history; zero-day definition
and metrics identical to script 11)
  expanding        no labels (reference)               oracle   real labels of the whole pool (upper bound)
  lab5_B / lab25_B the B labelled samples with weight 5 / 25                     (cheap: up-weighting)
  jit_B            lab5 + amp_mult*B jittered copies (bit drop/add)               (cheap: noise oversampling)
  xov_B            lab5 + amp_mult*B uniform-crossover children                    (cheap: SMOTE-like)
  bmix_B           lab5 + amp_mult*B samples from a cluster-conditional Bernoulli/Gaussian mixture   (generator)
  ext_B            lab5 + samples from YOUR generator (--external-generator), e.g. a conditional diffusion model
  div_B            like lab5 but the B labels are chosen by uncertainty + k-means diversity
  Synthetic samples get weight --syn-weight (default 1).
EXTERNAL GENERATOR PLUGIN (optional): a .py file defining
      generate(X_labelled: np.ndarray[B,d] float32, y_labelled: np.ndarray[B], n_total: int, seed: int)
          -> (X_gen: np.ndarray[n_total,d], y_gen: np.ndarray[n_total])
  so a diffusion model can be dropped into exactly this test later.

DECISION RULES (fixed before the run; target = --target, default 0.02 novel-AP; 95% CI must exclude 0)
  ADAPT  : some arm with labels beats 'expanding' by >= target on novel AP.
  GEN    : the generator arm (bmix or ext) beats the BEST cheap arm (lab5, lab25, jit, xov) at the same budget by
           >= 0.01 with CI > 0.   (comparing against the best-in-hindsight cheap arm is deliberately conservative)
  DELAY  : in the delayed protocol, the best of lab5/lab25 beats d_expanding by >= 0.01 with CI > 0.
  Final recommendation (needs the 2 datasets):  python 12_label_amplification_decision.py --summarize a.json b.json
    A  BUILD the generator-centred few-shot adaptation model  : GEN on >=2 datasets and DELAY holds
    B  REFRAME as an active-learning / rapid-adaptation study  : ADAPT on >=2 datasets, GEN fails (diffusion not justified)
    C  STOP and write up the negative results                  : ADAPT fails, or DELAY fails and nothing else holds

Run:
  python 12_label_amplification_decision.py --dataset lamda    --data-dir data/lamda
  python 12_label_amplification_decision.py --dataset apigraph --data-dir data/apigraph
  (default --test-stride 2; use --test-stride 1 for every window, --fast for a quick pass)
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
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent


def _load(name, fname):
    p = HERE / fname
    if not p.exists():
        print(f"Missing {fname} next to this script.")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


zd = _load("zd11", "11_zero_day_validation.py")
evo = zd.evo
UNK = evo.UNK
CHEAP = ["lab5", "lab25", "jit", "xov", "div"]


# ======================================================================================
# Generators (operate on dense labelled samples)
# ======================================================================================
def gen_jitter(Xl, yl, n, rng, bin_cols, p_drop=0.05):
    idx = rng.integers(0, len(Xl), n)
    base = Xl[idx].copy()
    if bin_cols.any():
        B = base[:, bin_cols]
        dens = float(Xl[:, bin_cols].mean())
        p_add = p_drop * dens / max(1 - dens, 1e-6)
        drop = (B == 1) & (rng.random(B.shape) < p_drop)
        add = (B == 0) & (rng.random(B.shape) < p_add)
        base[:, bin_cols] = np.where(drop, 0.0, np.where(add, 1.0, B))
    cont = ~bin_cols
    if cont.any():
        base[:, cont] = base[:, cont] * np.exp(rng.normal(0, 0.05, (n, int(cont.sum())))).astype(np.float32)
    return base, yl[idx]


def gen_crossover(Xl, yl, n, rng):
    outX, outy = [], []
    for c in (0, 1):
        ic = np.where(yl == c)[0]
        if len(ic) < 2:
            continue
        nc = int(round(n * len(ic) / len(yl)))
        a, b = ic[rng.integers(0, len(ic), nc)], ic[rng.integers(0, len(ic), nc)]
        mask = rng.random((nc, Xl.shape[1])) < 0.5
        outX.append(np.where(mask, Xl[a], Xl[b]))
        outy.append(np.full(nc, c))
    return (np.vstack(outX), np.concatenate(outy)) if outX else (None, None)


def gen_mixture(Xl, yl, n, rng, bin_cols, n_comp=6):
    outX, outy = [], []
    cont = ~bin_cols
    for c in (0, 1):
        ic = np.where(yl == c)[0]
        if len(ic) < 4:
            continue
        Xc = Xl[ic]
        nc = int(round(n * len(ic) / len(yl)))
        k = max(1, min(n_comp, len(ic) // 8))
        lab = KMeans(k, n_init=3, random_state=int(rng.integers(1 << 30))).fit_predict(Xc) if k > 1 else np.zeros(len(ic), int)
        sizes = np.bincount(lab, minlength=k).astype(float)
        comp = rng.choice(k, nc, p=sizes / sizes.sum())
        out = np.zeros((nc, Xl.shape[1]), dtype=np.float32)
        for j in range(k):
            sel = np.where(comp == j)[0]
            if len(sel) == 0:
                continue
            Xj = Xc[lab == j]
            if bin_cols.any():
                p = (Xj[:, bin_cols].sum(0) + 0.5) / (len(Xj) + 1.0)
                out[np.ix_(sel, np.where(bin_cols)[0])] = (rng.random((len(sel), int(bin_cols.sum()))) < p).astype(np.float32)
            if cont.any():
                mu, sd = Xj[:, cont].mean(0), Xj[:, cont].std(0) + 1e-6
                v = rng.normal(mu, sd, (len(sel), int(cont.sum())))
                out[np.ix_(sel, np.where(cont)[0])] = np.clip(v, Xj[:, cont].min(0), Xj[:, cont].max(0))
        outX.append(out)
        outy.append(np.full(nc, c))
    return (np.vstack(outX), np.concatenate(outy)) if outX else (None, None)


def load_external(path):
    p = Path(path)
    if not p.exists():
        print(f"External generator not found: {p}")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("ext_gen", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate


# ======================================================================================
# Selection and training-set assembly
# ======================================================================================
def select_unc(s_pool, B):
    return np.argsort(np.abs(s_pool - 0.5))[:B]


def select_div(XP, s_pool, B, rng):
    m = min(len(s_pool), 5 * B)
    cand = np.argsort(np.abs(s_pool - 0.5))[:m]
    if m <= B:
        return cand
    Z = TruncatedSVD(max(2, min(32, XP.shape[1] - 1)), random_state=0).fit_transform(XP[cand])
    km = MiniBatchKMeans(B, n_init=3, batch_size=1024, random_state=int(rng.integers(1 << 30))).fit(Z)
    pick = np.unique(np.argmin(km.transform(Z), axis=0))
    if len(pick) < B:
        rest = [i for i in range(m) if i not in set(pick)]
        pick = np.concatenate([pick, np.array(rest[:B - len(pick)], dtype=int)])
    return cand[pick[:B]]


def build_train(Xh, yh, Xlab, ylab, w_lab, Xsyn=None, ysyn=None, w_syn=1.0):
    Xs, ys, sw = [Xh, Xlab], [yh, ylab], [np.ones(len(yh)), np.full(len(ylab), w_lab)]
    if Xsyn is not None and len(ysyn):
        Xs.append(sp.csr_matrix(Xsyn.astype(np.float32)) if sp.issparse(Xh) else Xsyn.astype(np.float32))
        ys.append(ysyn)
        sw.append(np.full(len(ysyn), w_syn))
    return evo.vstack(Xs), np.concatenate(ys), np.concatenate(sw)


# ======================================================================================
# One window, one protocol
# ======================================================================================
def run_protocol(D, ok, k, params, args, rng, bin_cols, ext_gen, protocol):
    X, y, fam = D["X"], D["y"], D["family"]
    pos = {w["w"]: i for i, w in enumerate(ok)}
    i = pos[k]
    Wk = ok[i]
    hist_idx = np.concatenate([w["idx"] for w in ok[max(0, i - args.max_hist_windows):i]])
    Xh, yh, famh = X[hist_idx], y[hist_idx], fam[hist_idx]

    if protocol == "concurrent":
        tr_i, te_i = train_test_split(np.arange(Wk["n"]), test_size=0.5, stratify=y[Wk["idx"]], random_state=3000 + k)
        Wtr, Wte = Wk["idx"][tr_i], Wk["idx"][te_i]
        budgets, prefix = args.budget_list, ""
    else:
        per = D["period"][Wk["idx"]]
        if len(np.unique(per)) < 3:
            return None
        q40, q70 = np.quantile(per, [0.4, 0.7])
        Wtr, Wte = Wk["idx"][per <= q40], Wk["idx"][per >= q70]
        if len(Wtr) < 200 or len(Wte) < 200 or y[Wte].sum() < 30 or (y[Wte] == 0).sum() < 30:
            return None
        budgets, prefix = args.delay_budget_list, "d_"
    XT, yT, famT = X[Wte], y[Wte], fam[Wte]
    XP, yP = X[Wtr], y[Wtr]
    seen = set(famh[yh == 1]) - {UNK}
    novT = (yT == 1) & (famT != UNK) & np.array([f not in seen for f in famT])

    scores = {}
    s_exp, s_pool = zd.fit_predict(Xh, yh, [XT, XP], params, args)
    scores[prefix + "expanding"] = s_exp
    scores[prefix + "oracle"] = zd.fit_predict(evo.vstack([Xh, XP]), np.concatenate([yh, yP]), [XT], params, args)[0]

    def fit(Xtr, ytr, sw):
        return zd.fit_predict(Xtr, ytr, [XT], params, args, sw=sw)[0]

    for B in budgets:
        B = min(B, len(yP))
        ix = select_unc(s_pool, B)
        Xlab, ylab = XP[ix], yP[ix]
        for name, w in (("lab5", args.lab_weight), ("lab25", args.high_weight)):
            Xtr, ytr, sw = build_train(Xh, yh, Xlab, ylab, w)
            scores[f"{prefix}{name}_{B}"] = fit(Xtr, ytr, sw)
        n_syn = args.amp_mult * B
        Xd = evo.as_dense(Xlab)
        gens = {"jit": lambda: gen_jitter(Xd, ylab, n_syn, rng, bin_cols),
                "xov": lambda: gen_crossover(Xd, ylab, n_syn, rng),
                "bmix": lambda: gen_mixture(Xd, ylab, n_syn, rng, bin_cols)}
        if ext_gen is not None:
            gens["ext"] = lambda: ext_gen(Xd, ylab, n_syn, int(rng.integers(1 << 30)))
        for name, g in gens.items():
            if protocol == "delayed" and name == "xov":
                continue
            Xg, yg = g()
            if Xg is None:
                continue
            Xtr, ytr, sw = build_train(Xh, yh, Xlab, ylab, args.lab_weight, Xg, np.asarray(yg), args.syn_weight)
            scores[f"{prefix}{name}_{B}"] = fit(Xtr, ytr, sw)
        if protocol == "concurrent":
            iv = select_div(XP, s_pool, B, rng)
            Xtr, ytr, sw = build_train(Xh, yh, XP[iv], yP[iv], args.lab_weight)
            scores[f"div_{B}"] = fit(Xtr, ytr, sw)

    return {"y": yT, "novel": novT, "scores": scores,
            "info": dict(k=k, test_rows=len(yT), test_mal=int(yT.sum()), zero_day=int(novT.sum()), pool=len(yP))}


# ======================================================================================
# Reporting and decision
# ======================================================================================
def report(results, args, title, ref):
    methods = sorted({m for r in results.values() for m in r["scores"]}, key=lambda m: (m != ref, "oracle" not in m, m))
    results = {k: r for k, r in results.items() if all(m in r["scores"] for m in methods)}
    point, boots, views, keys = zd.aggregate(results, methods, args)
    mi = {m: i for i, m in enumerate(methods)}

    def diff(v, a, b):
        vi = 0 if v == "clean" else 1
        pt = np.nanmean(point[vi, mi[a], :] - point[vi, mi[b], :])
        bs = np.nanmean(boots[:, vi, mi[a], :] - boots[:, vi, mi[b], :], axis=-1)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        return float(pt), float(lo), float(hi)

    oracle = [m for m in methods if m.endswith("oracle")][0]
    hr = float(np.nanmean(point[1, mi[oracle], :] - point[1, mi[ref], :]))
    n_nov = int(np.sum(~np.isnan(point[1, 0, :])))
    print("\n" + "=" * 112)
    print(f"{title}: {len(keys)} windows ({n_nov} with >= 30 zero-day positives); headroom (oracle - {ref}) novel {hr:+.4f}")
    print("=" * 112)
    print(f"{'arm':<14s}| {'clean AP':>8s} {'d vs ref [95% CI]':>26s} | {'novel AP':>8s} {'d vs ref [95% CI]':>26s} | {'%headroom':>9s}")
    table = {}
    for m in methods:
        rec = {}
        row = f"{m:<14s}|"
        for v in ("clean", "novel"):
            vi = 0 if v == "clean" else 1
            mean = float(np.nanmean(point[vi, mi[m], :]))
            d = (0.0, 0.0, 0.0) if m == ref else diff(v, m, ref)
            rec[v] = {"ap": mean, "d": d[0], "lo": d[1], "hi": d[2]}
            row += f" {mean:8.4f} " + (f"{'(reference)':>26s} |" if m == ref else f"{d[0]:+8.4f} [{d[1]:+.4f},{d[2]:+.4f}] |")
        rec["pct"] = rec["novel"]["d"] / hr if hr > 0 else float("nan")
        row += f" {rec['pct']*100:8.1f}%"
        print(row)
        table[m] = rec
    return table, diff, methods, hr


def decide(table_c, diff_c, methods_c, hr_c, table_d, diff_d, args):
    g = {"headroom": hr_c, "budgets": {}, "adapt": False, "gen": False, "delay": None, "labels_for_50pct": None}
    print("\n" + "-" * 112)
    print("Q1  Does a generator beat the best CHEAP use of the same labels?  (generator arm minus best cheap arm; need >= +0.010, CI > 0)")
    print("-" * 112)
    for B in args.budget_list:
        cheap = [f"{c}_{B}" for c in CHEAP if f"{c}_{B}" in table_c]
        gen = [f"{x}_{B}" for x in ("bmix", "ext") if f"{x}_{B}" in table_c]
        best_cheap = max(cheap, key=lambda m: table_c[m]["novel"]["ap"])
        best_any = max(cheap + gen, key=lambda m: table_c[m]["novel"]["ap"])
        gains = {m: table_c[m]["novel"] for m in cheap + gen}
        adapt = table_c[best_any]["novel"]["d"] >= args.target and table_c[best_any]["novel"]["lo"] > 0
        row = {"best_cheap": best_cheap, "best_cheap_gain": table_c[best_cheap]["novel"]["d"],
               "best_cheap_pct": table_c[best_cheap]["pct"], "adapt": bool(adapt), "gen": {}}
        line = f"  B={B:<5d} best cheap = {best_cheap:<9s} gain {table_c[best_cheap]['novel']['d']:+.4f} ({table_c[best_cheap]['pct']*100:4.0f}% of headroom)"
        for m in gen:
            d = diff_c("novel", m, best_cheap)
            ok = d[0] >= 0.01 and d[1] > 0
            row["gen"][m] = {"d_vs_best_cheap": d[0], "lo": d[1], "hi": d[2], "pass": bool(ok)}
            line += f" | {m} - best cheap = {d[0]:+.4f} [{d[1]:+.4f},{d[2]:+.4f}] {'PASS' if ok else 'fail'}"
            g["gen"] |= bool(ok)
        g["adapt"] |= bool(adapt)
        g["budgets"][B] = row
        print(line)
    print("\nQ3  Label-efficiency (best arm per budget, % of zero-day headroom closed) and selection:")
    for B in args.budget_list:
        arms = [m for m in table_c if m.endswith(f"_{B}")]
        best = max(arms, key=lambda m: table_c[m]["novel"]["ap"])
        pct = table_c[best]["pct"]
        if g["labels_for_50pct"] is None and pct >= 0.5:
            g["labels_for_50pct"] = B
        unc = table_c.get(f"lab5_{B}")
        div = table_c.get(f"div_{B}")
        dv = diff_c("novel", f"div_{B}", f"lab5_{B}") if (unc and div) else None
        print(f"  B={B:<5d} best = {best:<9s} {pct*100:5.1f}% of headroom"
              + (f" | diversity vs uncertainty selection: {dv[0]:+.4f} [{dv[1]:+.4f},{dv[2]:+.4f}]" if dv else ""))
    print(f"  Labels needed to close >= 50% of headroom: {g['labels_for_50pct'] if g['labels_for_50pct'] else '> ' + str(max(args.budget_list))}")

    if table_d:
        print("\nQ2  Does it survive LABEL DELAY?  (labels from the first ~40% of the window, test on the last ~30%)")
        hr_d = None
        for B in args.delay_budget_list:
            arms = [m for m in (f"d_lab5_{B}", f"d_lab25_{B}") if m in table_d]
            if not arms:
                continue
            best = max(arms, key=lambda m: table_d[m]["novel"]["ap"])
            t = table_d[best]["novel"]
            ok = t["d"] >= 0.01 and t["lo"] > 0
            g["delay"] = bool(ok) if g["delay"] is None else (g["delay"] or ok)
            print(f"  B={B:<5d} {best}: gain {t['d']:+.4f} [{t['lo']:+.4f},{t['hi']:+.4f}]  -> {'SURVIVES' if ok else 'does NOT survive'}")
    else:
        print("\nQ2  Delayed protocol not available for this dataset/window setup (needs windows with >= 3 distinct months).")

    print("\n" + "=" * 112)
    print("DATASET-LEVEL SUMMARY")
    print("=" * 112)
    print(f"  ADAPT (labels beat expanding by >= {args.target}, CI>0): {g['adapt']}")
    print(f"  GEN   (generator beats best cheap arm):              {g['gen']}")
    print(f"  DELAY (gain survives label delay):                   {g['delay']}")
    return g


def combine(paths):
    js = [json.load(open(p)) for p in paths]
    print("=" * 100)
    print("CROSS-DATASET DECISION")
    print("=" * 100)
    print(f"{'dataset':<10s}{'headroom':>10s}{'ADAPT':>8s}{'GEN':>8s}{'DELAY':>8s}{'labels for 50%':>16s}")
    for j in js:
        g = j["gates"]
        print(f"{j['dataset']:<10s}{g['headroom']:>+10.4f}{str(g['adapt']):>8s}{str(g['gen']):>8s}{str(g['delay']):>8s}{str(g['labels_for_50pct'] or '>max'):>16s}")
    n_adapt = sum(j["gates"]["adapt"] for j in js)
    n_gen = sum(j["gates"]["gen"] for j in js)
    delay_ok = all(j["gates"]["delay"] in (True, None) for j in js) and any(j["gates"]["delay"] for j in js)
    delay_fail = any(j["gates"]["delay"] is False for j in js)
    print()
    if n_gen >= 2 and not delay_fail:
        print("  DECISION A: BUILD the generator-centred few-shot adaptation model.")
        print("   A generator beats cheap label-amplification on >= 2 datasets and the gain survives label delay.")
        print("   Next: replace the simple mixture with the conditional diffusion model via --external-generator and re-run.")
    elif n_adapt >= 2 and n_gen < 2:
        print("  DECISION B: REFRAME as a label-efficient rapid-adaptation / active-learning study. Do NOT build the diffusion model.")
        print("   Labels help on >= 2 datasets but a generator adds nothing beyond cheap alternatives.")
        if delay_fail:
            print("   WARNING: the gain does not survive label delay on at least one dataset; scope the claim to prompt labelling.")
    elif n_adapt >= 2 and n_gen >= 2 and delay_fail:
        print("  DECISION B': a generator helps but the gain disappears under label delay -> scope it to prompt-labelling settings;")
        print("   do not build the full model until a delay-robust variant is shown.")
    else:
        print("  DECISION C: STOP and write up the negative/partial results (drift extrapolation, zero-shot novelty and adaptation did not")
        print("   clear the gates), or choose a new problem. Not enough evidence to justify building the proposed model.")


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
    ap_.add_argument("--test-stride", type=int, default=2)
    ap_.add_argument("--budgets", default="50,200,500")
    ap_.add_argument("--delay-budgets", default="200")
    ap_.add_argument("--amp-mult", type=int, default=10)
    ap_.add_argument("--lab-weight", type=float, default=5.0)
    ap_.add_argument("--high-weight", type=float, default=25.0)
    ap_.add_argument("--syn-weight", type=float, default=1.0)
    ap_.add_argument("--external-generator", default=None)
    ap_.add_argument("--no-delay", action="store_true")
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
        args.max_hist_windows, args.no_tune, args.budgets = 3, True, "50,200"
    args.budget_list = [int(b) for b in args.budgets.split(",")]
    args.delay_budget_list = [int(b) for b in args.delay_budgets.split(",")]
    wm = args.window_months or evo.DEFAULT_WINDOW_MONTHS[args.dataset]
    cap_month = int(math.ceil(args.max_rows_per_window / wm))
    rng = np.random.default_rng(args.seed)
    ext_gen = load_external(args.external_generator) if args.external_generator else None

    t0 = time.time()
    print(f"Loading {args.dataset} from {args.data_dir} (cap {cap_month} rows/month, window = {wm} month(s))...")
    D = {"bodmas": evo.load_bodmas, "apigraph": evo.load_apigraph, "lamda": evo.load_lamda}[args.dataset](args.data_dir, cap_month, rng)
    W, _ = evo.build_windows(D, wm)
    ok = [w for w in W if w["ok"]]
    print(f"Loaded {D['X'].shape[0]} rows x {D['X'].shape[1]} features; {len(ok)} usable windows; {time.time()-t0:.0f}s")
    if len(ok) < args.first_test_window + 2:
        print("Too few usable windows; lower --first-test-window or --window-months.")
        sys.exit(1)
    bin_cols = evo.detect_binary_cols(D["X"], rng)
    params = zd.tune_temporal(D, ok, args)
    test_ids = [w["w"] for w in ok[args.first_test_window::args.test_stride]]
    print(f"\nTest windows: {test_ids}; budgets {args.budget_list}; delayed budgets {args.delay_budget_list}")

    res_c, res_d = {}, {}
    for k in test_ids:
        t1 = time.time()
        r = run_protocol(D, ok, k, params, args, rng, bin_cols, ext_gen, "concurrent")
        res_c[k] = r
        msg = f"  window {k}: concurrent {len(r['scores'])} models, {r['info']['zero_day']} zero-day pos"
        if not args.no_delay:
            rd = run_protocol(D, ok, k, params, args, rng, bin_cols, ext_gen, "delayed")
            if rd is not None:
                res_d[k] = rd
                msg += f"; delayed {len(rd['scores'])} models, {rd['info']['zero_day']} zero-day pos"
        print(msg + f"  ({time.time()-t1:.0f}s)")

    table_c, diff_c, methods_c, hr_c = report(res_c, args, "CONCURRENT PROTOCOL", "expanding")
    table_d, diff_d = None, None
    if res_d:
        table_d, diff_d, _, _ = report(res_d, args, "DELAYED PROTOCOL", "d_expanding")
    gates = decide(table_c, diff_c, methods_c, hr_c, table_d, diff_d, args)

    out = args.out or f"results_12_{args.dataset}.json"

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        return o
    json.dump(clean({"dataset": args.dataset, "config": {k: v for k, v in vars(args).items()},
                     "table_concurrent": table_c, "table_delayed": table_d, "gates": gates}), open(out, "w"), indent=2)
    print(f"\nResults written to {out}  (total {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()