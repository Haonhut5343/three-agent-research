"""Choose a set of submissions that maximises the chance that the BEST of them lands high on the private part (D-023).

python EXEC/portfolio.py --id Q-01 --family trees=<oof.csv>,<oof.csv> --family generative=... --file V-13=<oof.csv> --n 10 --out <folder>
Candidates: every --file as it is, and equal-weight normal-score blends inside each family, mixed over all family shares in steps of --step.
Only the difference to the leading candidate matters, because sampling noise that hits every strong file also hits the competitors.
For candidate i: D_i ~ N(OOF difference, C / private size + C / OOF size), C = joint DeLong covariance on the OOF. The first part is the luck of the
private rows, the second our uncertainty about the OOF difference. Greedy choice of the set with the largest P(max D_i >= target).
Not covered: training variance, a private part that differs from the training rows (C-007 found no shift), and what competitors do.
"""
import argparse, hashlib, itertools, json, os
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from combine import align_oof, align_test, auc, placements
from compare_blends import test_path


def ns(a):
    return ndtri((rankdata(a) - 0.5) / len(a))


def shares(k, step):
    m = round(1 / step)
    return [np.array(c) / m for c in itertools.product(range(m + 1), repeat=k) if sum(c) == m]


def joint(P, y, frac):
    """AUCs and covariance of the paired noise relative to the best candidate, for a private part of frac * len(y) rows."""
    V = [placements(y, p) for p in P.T]; A = np.array([v[0].mean() for v in V]); b = int(A.argmax())
    p, n = np.stack([v[0] for v in V]) - V[b][0], np.stack([v[1] for v in V]) - V[b][1]
    C = np.atleast_2d(np.cov(p)) / p.shape[1] + np.atleast_2d(np.cov(n)) / n.shape[1]
    return A, b, C * (1 / frac), C


def choose(mean, cov, target, n, draws, rng):
    """Greedy set for P(max >= target). Ties and empty gains fall back to the expected maximum."""
    L = np.linalg.cholesky(cov + 1e-16 * np.eye(len(mean)) + 1e-9 * np.trace(cov) / len(mean) * np.eye(len(mean)))
    D = mean + rng.randn(draws, len(mean)) @ L.T
    pick, best, path = [], np.full(draws, -np.inf), []
    for _ in range(min(n, len(mean))):
        M = np.maximum(best[:, None], D)
        gain = (M >= target).mean(0) + 1e-3 * M.mean(0) / max(D.std(), 1e-12) * 1e-2
        gain[pick] = -np.inf
        i = int(gain.argmax()); pick.append(i); best = M[:, i]
        path.append((float((best >= target).mean()), float(best.mean())))
    return pick, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--family", action="append", default=[]); ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--step", type=float, default=0.125)
    ap.add_argument("--private-rows", type=float, default=240000); ap.add_argument("--targets", type=float, nargs="+", default=[5e-5, 1e-4, 2e-4])
    ap.add_argument("--main-target", type=float, default=1e-4)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    fam = [(s.split("=", 1)[0], s.split("=", 1)[1].split(",")) for s in a.family]; files = [s.split("=", 1) for s in a.file]
    first = (fam[0][1] if fam else [files[0][1]])[0]
    base = pd.read_csv(first); ids, fold, y = base.id.to_numpy(), base.fold.to_numpy(), base.y.to_numpy()
    tids = pd.read_csv(test_path(first)).id.to_numpy()
    load, loadt = (lambda p: ns(align_oof(p, ids, fold, y))), (lambda p: ns(align_test(test_path(p), tids)))
    F = [np.mean([load(p) for p in ps], 0) for _, ps in fam]; Ft = [np.mean([loadt(p) for p in ps], 0) for _, ps in fam]
    F, Ft = [f / f.std() for f in F], [f / f.std() for f in Ft]
    names, P, T = [], [], []
    for n, p in files:
        names.append(n); P.append(load(p)); T.append(loadt(p))
    for w in shares(len(fam), a.step) if fam else []:
        names.append("+".join(f"{n}:{x:g}" for (n, _), x in zip(fam, w) if x)); P.append(sum(x * f for x, f in zip(w, F))); T.append(sum(x * f for x, f in zip(w, Ft)))
    P = np.stack(P, 1); A, b, Cp, Co = joint(P, y, a.private_rows / len(y)); mean = A - A[b]
    sd = np.sqrt(np.diag(Cp + Co)); rng = np.random.RandomState(0)
    res = dict(experiment=a.id, candidates=len(names), leader=names[b], leader_auc=float(A[b]), private_rows=a.private_rows, targets={}, submitted=False)
    for t in a.targets:
        pick, path = choose(mean, Cp + Co, t, a.n, 40000, rng)
        res["targets"][f"{t:g}"] = dict(order=[dict(name=names[i], auc=round(float(A[i]), 6), below_leader=round(float(mean[i]), 6), sd=round(float(sd[i]), 6), p_reach=round(q, 4), expected_best=round(e, 6)) for i, (q, e) in zip(pick, path)])
        if t == a.main_target:
            for k, i in enumerate(pick):
                f = f"{a.out}/{a.id.lower().replace('-', '')}_{k + 1:02d}_test.csv"
                pd.DataFrame(dict(id=tids, attrition=rankdata(T[i]) / len(tids))).to_csv(f, index=False)
                res["targets"][f"{t:g}"]["order"][k]["test_file"] = os.path.basename(f); res["targets"][f"{t:g}"]["order"][k]["sha256"] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    res["all"] = [dict(name=names[i], auc=round(float(A[i]), 6), sd=round(float(sd[i]), 6)) for i in np.argsort(-A)[:60]]
    json.dump(res, open(f"{a.out}/{a.id.lower().replace('-', '')}_result.json", "w"), indent=1); print("PORTFOLIO_RESULT=" + json.dumps({k: v for k, v in res.items() if k != "all"}), flush=True)


if __name__ == "__main__":
    main()
