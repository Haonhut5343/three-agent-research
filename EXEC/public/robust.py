"""P-04: is the gain of the public stack real on test rows? Ridge path, spread check and one-source-at-a-time stacks. Track P.

python EXEC/public/robust.py --id P-04 --bank bank.npz --own <oof.csv> ... --out <folder>
A leak or a fold artefact in public OOF files shows as (1) a gain that vanishes with a slightly stronger ridge and (2) a correction
(stack minus own mean) whose spread on test rows differs clearly from its spread on OOF rows. ratio = sd on test / sd on OOF, near 1 is healthy.
"""
import argparse, collections, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from combine import align_oof, align_test, auc
from compare_blends import test_path
from bank import normal_scores
from stack_bank import fit

PATH = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]


def run(Z, T, y, fold, lams, base, baset):
    """Cross-fitted AUC for every fixed ridge strength, full-data weights on test, spread ratios."""
    k, P, W = Z.shape[1], {l: np.empty(len(y)) for l in lams}, {}
    for f in list(range(5)) + [None]:
        t, w = (fold != f) if f is not None else np.ones(len(y), bool), None
        for l in lams:  # strong to weak, warm start
            w = fit(Z[t], y[t], l, w)
            if f is None:
                W[l] = w
            else:
                P[l][~t] = Z[~t] @ w[:k] + w[k]
    out = []
    for l in lams:
        w = W[l]; a, b = Z @ w[:k], T @ w[:k]
        s = float(a @ base / (base @ base)); da, db = a - s * base, b - s * baset
        out.append(dict(lam=l, auc=round(auc(y, P[l]), 6), folds=[round(auc(y[fold == f], P[l][fold == f]), 5) for f in range(5)], sum_abs=round(float(np.abs(w[:k]).sum()), 2),
                        ratio_total=round(float(b.std() / a.std()), 4), ratio_correction=round(float(db.std() / da.std()), 4), sd_correction=round(float(da.std()), 4)))
    return out, P, W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--bank", required=True); ap.add_argument("--out", required=True); ap.add_argument("--own", nargs="+", required=True)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0], help="factor on the public columns, below 1 means a stronger ridge on them")
    ap.add_argument("--path", type=float, nargs="+", default=PATH); ap.add_argument("--skip-sources", action="store_true")
    ap.add_argument("--drop", default="", help="regular expression: public members to leave out (other folds, label information)")
    ap.add_argument("--fold-norm", action="store_true", help="normal scores inside every fold instead of over all out-of-fold rows")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    b = np.load(a.bank); ids, y, fold, tids = b["ids"], b["y"], b["fold"], b["test_ids"]; names = b["names"].tolist(); O, Ot = b["oof"], b["test"]
    keep = [j for j, n in enumerate(names) if not (a.drop and re.search(a.drop, n))]; dropped = sorted(set(names) - {names[j] for j in keep})
    names, O, Ot = [names[j] for j in keep], O[:, keep], Ot[:, keep]
    A = np.stack([normal_scores(align_oof(q, ids, fold, y)) for q in a.own], 1); At = np.stack([normal_scores(align_test(test_path(q), tids)) for q in a.own], 1)
    base, baset = A.mean(1), At.mean(1)
    res = dict(experiment=a.id, own_mean_auc=round(auc(y, base), 6), submitted=False, public_models=len(names), dropped=dropped, own_auc={os.path.basename(q)[:-8]: round(auc(y, A[:, j]), 6) for j, q in enumerate(a.own)})
    res["public_strong"] = {n: round(auc(y, O[:, j]), 6) for j, n in enumerate(names) if auc(y, O[:, j]) > 0.8368}
    if a.fold_norm:
        res["own_global_scale"], _, _ = run(A, At, y, fold, [1e-3, 1e-4], base, baset)
        A, O = A.copy(), O.copy()
        for f in range(5):
            i = np.flatnonzero(fold == f)
            for M in (A, O):
                for j in range(M.shape[1]):
                    M[i, j] = normal_scores(M[i, j])
        base = A.mean(1)
    res["files"] = {}

    def save(tag, p, t):
        f = f"{a.out}/{a.id.lower().replace('-', '')}_{tag}"
        pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(f + "_oof.csv", index=False)
        pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-t)))).to_csv(f + "_test.csv", index=False)
        res["files"][tag] = hashlib.sha256(open(f + "_test.csv", "rb").read()).hexdigest()

    res["own"], P, W = run(A, At, y, fold, [1e-2, 1e-3, 1e-4, 1e-5], base, baset); print("own", json.dumps(res["own"]), flush=True)
    for l in (1e-3, 1e-4):
        save(f"own_{l:g}", P[l], At @ W[l][:-1] + W[l][-1])
    src = [n.split("_")[0] for n in names]; res["sources"] = {}
    for s, c in ([] if a.skip_sources else collections.Counter(src).most_common()):
        i = [j for j, q in enumerate(src) if q == s]
        r, _, _ = run(np.hstack([A, O[:, i]]), np.hstack([At, Ot[:, i]]), y, fold, [1e-3, 1e-5], base, baset)
        res["sources"][s] = dict(models=c, best_single=round(max(auc(y, O[:, j]) for j in i), 6), path=r); print(s, json.dumps(res["sources"][s]), flush=True)
    k = A.shape[1] + O.shape[1]
    for c in a.scales:
        key, T = "all" if c == 1 else f"all_x{c:g}", np.hstack([At, Ot * np.float32(c)])
        res[key], P, W = run(np.hstack([A, O * np.float32(c)]), T, y, fold, a.path, base, baset); print(key, json.dumps(res[key]), flush=True)
        for l in a.path:
            save(f"{l:g}" if c == 1 else f"x{c:g}_{l:g}", P[l], T @ W[l][:k] + W[l][k])
    json.dump(res, open(f"{a.out}/{a.id.lower().replace('-', '')}_result.json", "w"), indent=1)


if __name__ == "__main__":
    main()
