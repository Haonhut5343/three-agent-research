"""X-01: does an exact-value additive model, corrected by shallow trees, beat raw trees?

Arms (same outer folds, same inner 90/10 split, same LightGBM settings):
  lgb_raw  control: shallow LightGBM on raw columns (A-004 lgbm_shallow settings)
  glm      ridge logistic on exact values + coarse bins + linear terms
  lgb_te   control settings, plus nested target encoding of every exact value
  lgb_res  control settings, started from the cross-fitted glm logit
  blend    fixed equal-weight rank mean of lgb_raw, lgb_te, lgb_res (glm is already inside lgb_res)
PRIMARY test: lgb_res - lgb_raw. PASS needs delta >= 1e-4, lower95 > 0, >= 4/5 folds up.
Outer validation rows are used for scoring only. CPU only, no internet, no submission.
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
ARMS = ["lgb_raw", "glm", "lgb_te", "lgb_res"]
BLEND = ["lgb_raw", "lgb_te", "lgb_res"]
C_GRID = [0.03, 0.3]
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


def run(X, y, Xt, num, cat, fold, log=print, fold_list=range(5)):
    oof = {a: np.full(len(y), np.nan) for a in ARMS}
    test = {a: np.zeros(len(Xt)) for a in ARMS}
    info = []
    for f in fold_list:
        t0 = time.time()
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr]))
        i, v = tr[i], tr[v]
        Xi, Xv, Xa, yi, yv = X[i], X[v], X[va], y[i], y[v]

        def store(arm, pva, pte):
            oof[arm][va] = pva
            test[arm] += pte / len(fold_list)

        m = fit_lgb(Xi, yi, Xv, yv, cat)
        store("lgb_raw", m.predict(Xa), m.predict(Xt))
        rounds = dict(raw=m.best_iteration)

        inner = {}
        for C in C_GRID:
            g = fit_glm(Xi, yi, num, C)
            inner[C] = (auc(yv, g(Xv)), g)
        C = max(inner, key=lambda c: inner[c][0])
        g = inner[C][1]
        gv, ga, gt = g(Xv), g(Xa), g(Xt)
        store("glm", sigmoid(ga), sigmoid(gt))

        gi = crossfit_glm(Xi, yi, num, C, 3000 + f)
        m = fit_lgb(Xi, yi, Xv, yv, cat, init=(gi, gv))
        store("lgb_res", sigmoid(ga + m.predict(Xa, raw_score=True)), sigmoid(gt + m.predict(Xt, raw_score=True)))
        rounds["res"] = m.best_iteration

        ti, (tv, ta, tt) = te_all(Xi, yi, [Xv, Xa, Xt], 4000 + f)
        m = fit_lgb(np.hstack([Xi, ti]), yi, np.hstack([Xv, tv]), yv, cat)
        store("lgb_te", m.predict(np.hstack([Xa, ta])), m.predict(np.hstack([Xt, tt])))
        rounds["te"] = m.best_iteration

        row = dict(fold=int(f), C=C, rounds=rounds, sec=round(time.time() - t0, 1),
                   auc={a: round(auc(y[va], oof[a][va]), 6) for a in ARMS})
        info.append(row)
        log(json.dumps(row), flush=True)
    return oof, test, info


def summarize(y, fold, oof, test):
    """AUCs of probabilities per arm; the blend uses global ranks."""
    oof = dict(oof, blend=np.mean([rank01(oof[a]) for a in BLEND], 0))
    test = dict(test, blend=np.mean([rank01(test[a]) for a in BLEND], 0))
    pairs = [("lgb_res", "lgb_raw"), ("lgb_te", "lgb_raw"), ("glm", "lgb_raw"), ("blend", "lgb_raw"), ("blend", "lgb_res")]
    comp = {f"{a}-{b}": compare(y, fold, oof[a], oof[b]) for a, b in pairs}
    return oof, test, dict(primary="lgb_res-lgb_raw", oof_auc={a: auc(y, s) for a, s in oof.items()}, comparisons=comp)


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
    oof, tst, info = run(X, y, Xt, num, cat, fold, fold_list=[0] if a.one_fold else range(5))
    if a.one_fold:
        return
    oof, tst, res = summarize(y, fold, oof, tst)
    res = dict(experiment="X-01", split_digest=digest, **res, folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    for k in oof:  # private files: keep them on Kaggle, never in Git
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=oof[k])).to_csv(f"{a.out}/x01_oof_{k}.csv", index=False)
        pd.DataFrame(dict(id=test.id, attrition=tst[k])).to_csv(f"{a.out}/x01_test_{k}.csv", index=False)
    with open(f"{a.out}/x01_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("X01_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
