"""P-02: nested ridge logistic stack over the public bank plus our own models. Track P.

python EXEC/public/stack_bank.py --id P-02 --bank bank.npz --own <oof.csv> ... --ref <oof.csv> ... --out <private folder>
Each official fold is scored by weights fitted on the other four, with the ridge strength chosen inside them by leave-one-fold-out AUC.
Variants: own (our models only), public (bank only), all. Limit: public OOF files use unknown fold splits, so the usual optimism of stacking is a little larger.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from combine import align_oof, align_test, auc, compare, rank01
from compare_blends import test_path
from bank import normal_scores

LAMS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def fit(Z, y, lam, w=None):
    """Newton steps for mean log-loss + lam/2 |w|^2, intercept free."""
    n, k = Z.shape
    w = np.zeros(k + 1) if w is None else w.copy()
    if not w.any():
        w[k] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(12):
        p = 1 / (1 + np.exp(-(Z @ w[:k] + w[k]))); r, s = (p - y), p * (1 - p)
        g = np.r_[Z.T @ r / n + lam * w[:k], r.mean()]
        S = Z * np.sqrt(s)[:, None].astype(np.float32)
        H = np.empty((k + 1, k + 1)); H[:k, :k] = (S.T @ S).astype(float) / n + lam * np.eye(k); H[:k, k] = H[k, :k] = Z.T @ s / n; H[k, k] = s.mean()
        d = np.linalg.solve(H + 1e-9 * np.eye(k + 1), g); w -= d
        if np.abs(d).max() < 1e-5:
            break
    return w


def nested(Z, y, fold):
    p, lams, k, W = np.empty(len(y)), [], Z.shape[1], []
    held = {}
    def score(tr_folds, f, lam):  # weights on tr_folds, AUC on fold f, each fit is used once per pair
        key = (tuple(tr_folds), f, lam)
        if key not in held:
            t = np.isin(fold, tr_folds); w = fit(Z[t], y[t], lam)
            held[key] = auc(y[fold == f], Z[fold == f] @ w[:k] + w[k])
        return held[key]
    pick = lambda fs: max(LAMS, key=lambda l: np.mean([score([g for g in fs if g != f], f, l) for f in fs]))
    for f in range(5):
        rest = [g for g in range(5) if g != f]; lam = pick(rest); t = fold != f
        w = fit(Z[t], y[t], lam); p[~t] = Z[~t] @ w[:k] + w[k]; lams.append(lam); W.append(w[:k])
    lam = pick(list(range(5)))
    return p, lams, fit(Z, y, lam), lam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--bank", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--own", nargs="+", required=True); ap.add_argument("--ref", nargs="+", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    b = np.load(a.bank); ids, y, fold, tids = b["ids"], b["y"], b["fold"], b["test_ids"]
    A = np.stack([normal_scores(align_oof(q, ids, fold, y)) for q in a.own], 1); At = np.stack([normal_scores(align_test(test_path(q), tids)) for q in a.own], 1)
    own = [os.path.basename(q).replace("_oof.csv", "") for q in a.own]; pub = b["names"].tolist()
    ref = np.round(np.mean([rank01(align_oof(q, ids, fold, y)) for q in a.ref], 0), 10)
    out = f"{a.out}/{a.id.lower().replace('-', '')}"; res = dict(experiment=a.id, auc_ref=auc(y, ref), n_public=len(pub), variants={}, submitted=False)
    keep = {}
    for v, Z, T, n in (("own", A, At, own), ("public", b["oof"], b["test"], pub), ("all", np.hstack([A, b["oof"]]), np.hstack([At, b["test"]]), own + pub)):
        p, lams, w, lam = nested(Z, y, fold); keep[v] = p
        t = 1 / (1 + np.exp(-(T @ w[:-1] + w[-1])))
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(f"{out}{v}_oof.csv", index=False)
        pd.DataFrame(dict(id=tids, attrition=t)).to_csv(f"{out}{v}_test.csv", index=False)
        top = np.argsort(-np.abs(w[:-1]))[:25]
        res["variants"][v] = dict(models=len(n), auc=auc(y, p), against_ref=compare(y, fold, p, ref), lambdas=lams, final_lambda=lam, sum_abs_weights=float(np.abs(w[:-1]).sum()),
                                  top_weights={n[i]: round(float(w[i]), 4) for i in top}, test_sha256=hashlib.sha256(open(f"{out}{v}_test.csv", "rb").read()).hexdigest())
        print(v, json.dumps(res["variants"][v]), flush=True)
    res["all_minus_public"] = compare(y, fold, keep["all"], keep["public"])
    json.dump(res, open(f"{out}_result.json", "w"), indent=1); print("STACK_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
