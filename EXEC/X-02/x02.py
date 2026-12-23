"""X-02: do interaction pairs selected inside training folds add to the additive logit plus trees?

Self-contained Kaggle CPU script. Shared parts are copied unchanged from EXEC/X-01/x01.py and rank_pairs.py.
Arms, all with the X-01 outer folds, inner split and LightGBM settings:
  res    additive logit + trees (same construction as X-01 lgb_res, C fixed)
  pairs  the same, with the K best-ranked pairs added to the logit
  rand   placebo: K pairs drawn uniformly from all eligible pairs, blind to the ranking
PRIMARY test: pairs - res. It must also beat the placebo: pairs - rand with lower95 > 0.
Selection sees inner training rows only, through cross-fitted additive residuals. The selected list is
reused inside the later cross-fit, so the trees' starting logit is slightly optimistic in training. Outer
labels are never involved. K comes from inner validation: smallest K within one paired SE of the best log-loss,
because every useless pair table adds about 0.04-0.05 logit of noise.
"""
import argparse, glob, hashlib, json, os, time, warnings
import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")  # harmless scipy/sklearn version notice
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
SEED = 1001
LGB = dict(objective="binary", metric="auc", learning_rate=0.03, num_leaves=15, max_depth=4,
           bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=5.0,
           seed=SEED, verbose=-1)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def rank01(s):
    return rankdata(s) / len(s)


def split_digest(ids, fold, y):
    o = np.argsort(ids, kind="stable")
    rows = "".join(f"{i},{f},{t}\n" for i, f, t in zip(ids[o].tolist(), fold[o].tolist(), y[o].tolist()))
    return hashlib.sha256(rows.encode()).hexdigest()


def placements(y, s):
    """DeLong components: P(score beats a random opposite-class row), ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    """Paired AUC(a) - AUC(b) with a DeLong 95% interval and the fixed decision rule.

    The interval covers row sampling only, not training variance. mean_fold_delta ignores
    score offsets between folds; distrust a PASS when it disagrees with delta.
    """
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi, fold_deltas=folds, folds_up=up, verdict=verdict)


class Design:
    """Sparse additive design. Levels, bins and scales are learned from the fitted rows only."""

    def __init__(self, num, min_count=20, bins=16):
        self.num, self.min_count, self.bins = num, min_count, bins

    def fit(self, X):
        self.levels, self.edges, self.scale = [], {}, {}
        for j in range(X.shape[1]):
            v, c = np.unique(X[:, j], return_counts=True)
            self.levels.append(v[c >= self.min_count])
            if j in self.num:
                self.edges[j] = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.bins + 1)[1:-1]))
                self.scale[j] = (X[:, j].mean(), X[:, j].std() + 1e-9)
        return self

    def transform(self, X):
        n, cols, vals, off = len(X), [], [], 0
        for j, lv in enumerate(self.levels):
            if len(lv):
                p = np.minimum(np.searchsorted(lv, X[:, j]), len(lv) - 1)
                cols.append(p + off); vals.append((lv[p] == X[:, j]).astype(np.float32))
                off += len(lv)
            if j in self.num:
                cols.append(np.searchsorted(self.edges[j], X[:, j], side="right") + off)
                vals.append(np.ones(n, np.float32)); off += len(self.edges[j]) + 1
                mu, sd = self.scale[j]
                cols.append(np.full(n, off)); vals.append(((X[:, j] - mu) / sd).astype(np.float32)); off += 1
        k = len(cols)
        m = sp.csr_matrix((np.stack(vals, 1).ravel(), np.stack(cols, 1).astype(np.int32).ravel(),
                           np.arange(0, n * k + 1, k)), shape=(n, off))
        m.eliminate_zeros()
        return m


def fit_glm(X, y, num, C):
    d = Design(num).fit(X)
    m = LogisticRegression(C=C, max_iter=200, tol=1e-4).fit(d.transform(X), y)
    return lambda Z: m.decision_function(d.transform(Z)).astype(np.float64)


def crossfit_glm(X, y, num, C, seed):
    out = np.empty(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        out[b] = fit_glm(X[a], y[a], num, C)(X[b])
    return out


def te_fit(x, y, prior, m=20.0):
    v, inv = np.unique(x, return_inverse=True)
    n, s = np.bincount(inv), np.bincount(inv, weights=y)
    p = (s + m * prior) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(prior / (1 - prior))

    def apply(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)
    return apply


def te_all(X, y, others, seed):
    """Fitted rows get cross-fitted encodings. All other rows use the full fitted table."""
    tr = np.empty(X.shape, np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        for j in range(X.shape[1]):
            tr[b, j] = te_fit(X[a, j], y[a], y[a].mean())(X[b, j])
    outs = [np.empty(Z.shape, np.float32) for Z in others]
    for j in range(X.shape[1]):
        f = te_fit(X[:, j], y, y.mean())
        for Z, o in zip(others, outs):
            o[:, j] = f(Z[:, j])
    return tr, outs


def fit_lgb(Xi, yi, Xv, yv, cat, init=(None, None), rounds=2000):
    dtr = lgb.Dataset(Xi, yi, categorical_feature=cat, init_score=init[0], free_raw_data=True)
    dva = lgb.Dataset(Xv, yv, reference=dtr, init_score=init[1])
    return lgb.train(LGB, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


def rank_pairs(codes, y, p, top, max_cells=10000):
    codes = np.asarray(codes)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n, d = codes.shape

    g_rows = y - p
    h_rows = p * (1.0 - p)

    # Codes are small non-negative integers; possible cell count is capped.
    cards = [int(codes[:, j].max()) + 1 for j in range(d)]
    out = []

    for i in range(d):
        ni = cards[i]
        if ni <= 1:
            continue
        ci = codes[:, i].astype(np.int64, copy=False)

        for j in range(i + 1, d):
            nj = cards[j]
            if nj <= 1:
                continue
            if ni * nj > max_cells:
                continue

            cj = codes[:, j].astype(np.int64, copy=False)
            idx = ci * nj + cj

            # g and h per cell
            G = np.bincount(idx, weights=g_rows, minlength=ni * nj).reshape(ni, nj)
            H = np.bincount(idx, weights=h_rows, minlength=ni * nj).reshape(ni, nj)

            # Cells with zero binomial information cannot enter the score.
            active = H > 1e-12
            m_obs = int(active.sum())
            if m_obs == 0:
                continue

            G = np.where(active, G, 0.0)
            H = np.where(active, H, 0.0)

            # Rank of the row+column nuisance design on the observed support.
            rr, cc = np.nonzero(active)
            nr = np.unique(rr).size
            nc = np.unique(cc).size

            parent = np.arange(ni + nj, dtype=np.int64)

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            comps = nr + nc
            for r0, c0 in zip(rr.tolist(), cc.tolist()):
                a = find(r0)
                b = find(ni + c0)
                if a != b:
                    parent[b] = a
                    comps -= 1

            df = m_obs - nr - nc + comps
            if df <= 0:
                continue

            # Weighted fit of G_c = H_c * (alpha_row + beta_col), i.e.
            # least squares in the score metric sum (G-H(alpha+beta))^2/H.
            den_r = H.sum(axis=1)
            den_c = H.sum(axis=0)
            alpha = np.zeros(ni, dtype=np.float64)
            beta = np.zeros(nj, dtype=np.float64)

            for _ in range(50):
                old_a = alpha.copy()
                old_b = beta.copy()

                num_r = G.sum(axis=1) - H.dot(beta)
                alpha = np.zeros_like(alpha)
                np.divide(num_r, den_r, out=alpha, where=den_r > 0)

                num_c = G.sum(axis=0) - H.T.dot(alpha)
                beta = np.zeros_like(beta)
                np.divide(num_c, den_c, out=beta, where=den_c > 0)

                scale = 1.0 + max(
                    np.max(np.abs(alpha)) if ni else 0.0,
                    np.max(np.abs(beta)) if nj else 0.0,
                )
                change = max(
                    np.max(np.abs(alpha - old_a)) if ni else 0.0,
                    np.max(np.abs(beta - old_b)) if nj else 0.0,
                )
                if change <= 1e-12 * scale:
                    break

            fitted = H * (alpha[:, None] + beta[None, :])
            resid = np.where(active, G - fitted, 0.0)
            S = float(np.sum(np.where(active, resid * resid / np.where(active, H, 1.0), 0.0)))

            # Chi-square score statistic standardized to a comparable z scale.
            z = (S - df) / np.sqrt(2.0 * df)
            out.append((i, j, float(z)))

    out.sort(key=lambda t: t[2], reverse=True)
    return out[:top]



ARMS = ["res", "pairs", "rand"]
KS, BINS, C = (5, 10, 20), 16, 0.03


class Bins:
    """Quantile bins for numeric columns, seen levels for categorical ones. Learned from fitted rows."""

    def fit(self, X, num):
        self.num = set(num)
        self.e = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, BINS + 1)[1:-1])) if j in self.num
                  else np.unique(X[:, j]) for j in range(X.shape[1])]
        return self

    def transform(self, X):
        out = np.empty(X.shape, np.int64)
        for j, e in enumerate(self.e):
            if j in self.num:
                out[:, j] = np.searchsorted(e, X[:, j], side="right")
            else:  # code 0 is reserved for unseen levels
                p = np.minimum(np.searchsorted(e, X[:, j]), len(e) - 1)
                out[:, j] = np.where(e[p] == X[:, j], p + 1, 0)
        return out


def pair_columns(B, pairs, cards):
    """One integer level per row and pair, used as extra categorical columns by Design."""
    return np.stack([B[:, i] * cards[j] + B[:, j] for i, j in pairs], 1).astype(float)


def choose_k(Xi, yi, Xv, yv, Bi, Bv, ranked, cards, num):
    loss = {}
    for K in KS:
        pl = [t[:2] for t in ranked[:K]]
        z = fit_glm(np.hstack([Xi, pair_columns(Bi, pl, cards)]), yi, num, C)(np.hstack([Xv, pair_columns(Bv, pl, cards)]))
        loss[K] = np.logaddexp(0, z) - yv * z
    best = min(KS, key=lambda K: loss[K].mean())
    for K in KS:
        d = loss[K] - loss[best]
        if d.mean() <= d.std() / np.sqrt(len(d)):
            return K, {k: float(v.mean()) for k, v in loss.items()}


def arm(Xi, yi, Xv, yv, Xa, Xt, P, num, cat, seed):
    """Fit logit on columns plus pair levels, then trees on the raw columns from its cross-fitted logit."""
    H = lambda X, p: X if p is None else np.hstack([X, p])
    Zi, Zv, Za, Zt = [H(X, p) for X, p in zip((Xi, Xv, Xa, Xt), P)]
    g = fit_glm(Zi, yi, num, C)
    m = fit_lgb(Xi, yi, Xv, yv, cat, init=(crossfit_glm(Zi, yi, num, C, seed), g(Zv)))
    out = [sigmoid(g(Z) + m.predict(X, raw_score=True)) for Z, X in ((Za, Xa), (Zt, Xt))]
    return out[0], out[1], g(Za), m.best_iteration


def run(X, y, Xt, num, cat, fold, names, log=print, fold_list=range(5)):
    oof = {a: np.full(len(y), np.nan) for a in ARMS}
    test = {a: np.zeros(len(Xt)) for a in ARMS}
    info = []
    for f in fold_list:
        t0 = time.time()
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr]))
        i, v = tr[i], tr[v]
        Xi, Xv, Xa, yi, yv = X[i], X[v], X[va], y[i], y[v]
        b = Bins().fit(Xi, num)
        B = [b.transform(Z) for Z in (Xi, Xv, Xa, Xt)]
        cards = [int(max(Q[:, j].max() for Q in B)) + 1 for j in range(X.shape[1])]
        p = np.clip(sigmoid(crossfit_glm(Xi, yi, num, C, 3000 + f)), 1e-6, 1 - 1e-6)
        ranked = rank_pairs(B[0], yi, p, X.shape[1] ** 2)
        K, losses = choose_k(Xi, yi, Xv, yv, B[0], B[1], ranked, cards, num)
        top = ranked[:K]
        rand = [ranked[q] for q in np.random.default_rng(5000 + f).choice(len(ranked), K, replace=False)]
        lists = dict(res=None, pairs=[t[:2] for t in top], rand=[t[:2] for t in rand])
        row = dict(fold=int(f), K=K, inner_logloss=losses, rounds={}, auc={}, glm_auc={})
        for a, pl in lists.items():
            P = [None] * 4 if pl is None else [pair_columns(Q, pl, cards) for Q in B]
            pva, pte, gva, row["rounds"][a] = arm(Xi, yi, Xv, yv, Xa, Xt, P, num, cat, 3000 + f)
            oof[a][va] = pva
            test[a] += pte / len(fold_list)
            row["auc"][a], row["glm_auc"][a] = round(auc(y[va], pva), 6), round(auc(y[va], gva), 6)
        row["top_pairs"] = [[names[q[0]], names[q[1]], round(q[2], 1)] for q in top]
        row["sec"] = round(time.time() - t0, 1)
        info.append(row)
        log(json.dumps(row), flush=True)
    return oof, test, info


def summarize(y, fold, oof, info):
    comp = {f"{a}-{b}": compare(y, fold, oof[a], oof[b]) for a, b in (("pairs", "res"), ("pairs", "rand"), ("rand", "res"))}
    seen = {}
    for r in info:
        for a, b, _ in r["top_pairs"]:
            seen[f"{a} x {b}"] = seen.get(f"{a} x {b}", 0) + 1
    ok = comp["pairs-res"]["verdict"] == "PASS" and comp["pairs-rand"]["lower95"] > 0
    return dict(primary="pairs-res", adopt_pairs=bool(ok), oof_auc={a: auc(y, s) for a, s in oof.items()}, comparisons=comp,
                pairs_in_all_folds=sorted(k for k, n in seen.items() if n == len(info)))


def encode(train, test):
    """Label-free integer codes. Real columns keep their exact values."""
    feats = [c for c in train.columns if c not in ("id", "attrition")]
    X, Xt, num, cat = np.empty((len(train), len(feats))), np.empty((len(test), len(feats))), [], []
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            X[:, j], Xt[:, j] = train[c], test[c]
            num.append(j)
        else:
            lv = {v: k for k, v in enumerate(sorted(train[c].astype(str).unique()))}
            X[:, j] = train[c].astype(str).map(lv)
            Xt[:, j] = test[c].astype(str).map(lv).fillna(-1)
            cat.append(j)
    assert np.isfinite(X).all() and np.isfinite(Xt).all(), "missing values are not expected"
    return X, Xt, num, cat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--out", default=".")
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    ap.add_argument("--one-fold", action="store_true", help="timing only: fold 0, no result files")
    a = ap.parse_args()
    t0 = time.time()
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy()
    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(ids, fold, y)
    assert a.any_data or digest == DIGEST, f"split differs from the A-series: {digest}"
    X, Xt, num, cat = encode(train, test)
    oof, tst, info = run(X, y, Xt, num, cat, fold, [c for c in train.columns if c not in ("id", "attrition")],
                         fold_list=[0] if a.one_fold else range(5))
    if a.one_fold:
        return
    res = summarize(y, fold, oof, info)
    res = dict(experiment="X-02", split_digest=digest, **res, folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    for k in oof:  # private files: keep them on Kaggle, never in Git
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=oof[k])).to_csv(f"{a.out}/x02_oof_{k}.csv", index=False)
        pd.DataFrame(dict(id=test.id, attrition=tst[k])).to_csv(f"{a.out}/x02_test_{k}.csv", index=False)
    with open(f"{a.out}/x02_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("X02_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
