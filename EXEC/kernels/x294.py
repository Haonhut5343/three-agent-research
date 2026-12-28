"""X-294 (lane B): X-292 and X-293 against X-270, paired, and is department a function of job_role? CPU, no upload."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"


def one(p):
    h = sorted(glob.glob(f"{ROOT}/**/{p}", recursive=True)); assert h, p
    return h[0]


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg); r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    (pa, na), (pb, nb) = placements(y, a), placements(y, b); d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    fd = [round(auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]), 6) for f in range(5)]; up = sum(x > 0 for x in fd)
    return dict(delta=round(d, 6), lower95=round(d - 1.96 * se, 6), upper95=round(d + 1.96 * se, 6), folds=fd, up=up, verdict="PASS" if d >= 1e-4 and d - 1.96 * se > 0 and up >= 4 else "no")


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def foldz(p, fold):
    o = np.empty(len(p))
    for f in range(5):
        o[fold == f] = z(p[fold == f])
    return o


b = pd.read_csv(one("x270_bayes_pairs_oof.csv")); y, fold, base = b.y.to_numpy(), b.fold.to_numpy(), b.p_yes.to_numpy(); res = dict(experiment="X-294", submitted=False, base=round(auc(y, base), 6), against_x270={})
p10 = foldz(pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[b.id].p_yes.to_numpy(), fold); x63 = foldz(pd.read_csv(one("x63_gentf_split_oof.csv")).set_index("id").loc[b.id].p_yes.to_numpy(), fold)
for n in ("x292_bayes_drop6", "x293_bayes_drop5"):
    h = glob.glob(f"{ROOT}/**/{n}_oof.csv", recursive=True)
    if h:
        s = pd.read_csv(h[0]).set_index("id").loc[b.id].p_yes.to_numpy(); res["against_x270"][n] = dict(auc=round(auc(y, s), 6), **compare(y, fold, s, base)); res[n + " on x63 at 0.3"] = [compare(y, fold, 0.7 * x63 + 0.3 * foldz(q, fold), x63)["delta"] for q in (s, base)]
tr = pd.read_csv(one("playground-series-s6e12/train.csv")); t = pd.crosstab(tr.job_role, tr.department); res["department_given_role"] = dict(share_of_the_commonest=round(float(t.max(1).sum() / t.to_numpy().sum()), 4), share_without_role=round(float(t.sum(0).max() / t.to_numpy().sum()), 4), table=t.to_dict())
json.dump(res, open(f"{OUT}/x294_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
