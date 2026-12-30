"""Cross-fitted logistic stack over saved OOF files, against a fixed equal-weight rank blend.

python EXEC/stack.py --id V-06 --models <oof.csv> ... --ref <oof.csv> ... --out <folder>
Same file conventions as compare_blends.py. Inputs are logits, standardised on the stack's training folds.
For each outer fold the stack is fitted on the other 4 folds only. The ridge strength is chosen inside them by
leave-one-fold-out log-loss. Two variants, both fixed in advance:
  ridge   free signs, shrunk towards the equal-weight mean logit (PRIMARY)
  nonneg  weights >= 0, same shrinkage
Limit: base models of other folds have seen labels of the scored fold, the usual mild optimism of stacking.
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from combine import align_oof, align_test, auc, compare, rank01
from compare_blends import test_path

LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(Z, y, lam, nonneg):
    """Minimise mean log-loss + lam * k * |w - s/k|^2, where s is the free total weight. Returns weights and intercept."""
    k = Z.shape[1]

    def obj(t):
        w, b, s = t[:k], t[k], t[k + 1]
        z = Z @ w + b
        q = 1 / (1 + np.exp(-z)) - y
        d = w - s / k
        g = np.r_[Z.T @ q / len(y) + 2 * lam * k * d, q.mean(), -2 * lam * d.sum()]
        return np.mean(np.logaddexp(0, z) - y * z) + lam * k * d @ d, g

    bounds = [(0 if nonneg else None, None)] * k + [(None, None)] * 2
    r = minimize(obj, np.r_[np.ones(k) / k, logit(y.mean()), 1.0], jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500, ftol=1e-13, gtol=1e-8))
    return r.x[:k], r.x[k]


def cross(Z, y, fold, folds, lam, nonneg):
    """Mean held-out log-loss when each of `folds` is left out once."""
    out = []
    for f in folds:
        tr, va = np.isin(fold, [g for g in folds if g != f]), fold == f
        mu, sd = Z[tr].mean(0), Z[tr].std(0)
        w, b = fit((Z[tr] - mu) / sd, y[tr], lam, nonneg)
        z = (Z[va] - mu) / sd @ w + b
        out.append(np.mean(np.logaddexp(0, z) - y[va] * z))
    return float(np.mean(out))


def pick(Z, y, fold, folds, nonneg):
    return min(LAMS, key=lambda l: cross(Z, y, fold, folds, l, nonneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--ref", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = pd.read_csv(a.models[0]); ids, fold, y = base.id.to_numpy(), base.fold.to_numpy(), base.y.to_numpy()
    assert base.id.is_unique
    load = lambda p: align_oof(p, ids, fold, y)
    Z = np.stack([logit(load(p)) for p in a.models], 1)
    ref = np.round(np.mean([rank01(load(p)) for p in a.ref], 0), 10)
    tids = pd.read_csv(test_path(a.models[0])).id.to_numpy()
    T = np.stack([logit(align_test(test_path(p), tids)) for p in a.models], 1)
    names = [os.path.basename(p).replace("_oof.csv", "").replace("x01_oof_", "x01_").replace(".csv", "") for p in a.models]
    allf, res = list(range(5)), dict(experiment=a.id, primary="ridge-ref", models=names, auc_ref=auc(y, ref), variants={}, submitted=False)
    out = f"{a.out}/{a.id.lower().replace('-', '')}"
    for v, nonneg in (("ridge", False), ("nonneg", True)):
        p, lams, W = np.empty(len(y)), [], []
        for f in allf:
            rest = [g for g in allf if g != f]
            lam = pick(Z, y, fold, rest, nonneg); tr = fold != f
            mu, sd = Z[tr].mean(0), Z[tr].std(0)
            w, b = fit((Z[tr] - mu) / sd, y[tr], lam, nonneg)
            p[~tr] = (Z[~tr] - mu) / sd @ w + b
            lams.append(lam); W.append(w)
        lam = pick(Z, y, fold, allf, nonneg); mu, sd = Z.mean(0), Z.std(0)
        w, b = fit((Z - mu) / sd, y, lam, nonneg)
        t = 1 / (1 + np.exp(-((T - mu) / sd @ w + b)))
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(f"{out}{v}_oof.csv", index=False)
        pd.DataFrame(dict(id=tids, attrition=t)).to_csv(f"{out}{v}_test.csv", index=False)
        res["variants"][v] = dict(auc=auc(y, p), against_ref=compare(y, fold, p, ref), lambdas=lams, final_lambda=lam,
                                  weights={n: round(float(q), 4) for n, q in zip(names, w)}, weight_sd_over_folds={n: round(float(q), 4) for n, q in zip(names, np.std(W, 0))},
                                  test_sha256=hashlib.sha256(open(f"{out}{v}_test.csv", "rb").read()).hexdigest())
    with open(f"{out}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("STACK_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
