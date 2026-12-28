"""X-295 (lane B): finished folds of X-280 against X-270, paired inside the fold, and the gain on X-63 and P-10 own. CPU, no upload."""
import glob, json, sys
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


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def pair(y, a, b):
    (pa, na), (pb, nb) = placements(y, a), placements(y, b); d = float(pa.mean() - pb.mean()); se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na))); return dict(delta=round(d, 6), lower95=round(d - 1.96 * se, 6), upper95=round(d + 1.96 * se, 6))


tr = pd.read_csv(one("playground-series-s6e12/train.csv")); o = {k: pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[tr.id] for k, n in dict(x270="x270_bayes_pairs", x63="x63_gentf_split", p10="p10_own_0.0001").items()}
y, fold = (tr.attrition == "Yes").to_numpy(int), o["x270"].fold.to_numpy(); assert (o["x270"].y.to_numpy() == y).all(); res = dict(experiment="X-295", submitted=False, folds={})
for p in sorted(glob.glob(f"{ROOT}/**/x280_bayes_multiscale_s*_fold*_bag0.npz", recursive=True)):
    f = int(p.split("_fold")[1][0]); q = np.load(p); v = fold == f; s = q["pva"]; assert len(s) == v.sum(); row = json.loads(str(q["row"])); b = {k: d.p_yes.to_numpy()[v] for k, d in o.items()}
    r = dict(auc=round(auc(y[v], s), 6), auc_in_file=row["auc"], minutes=round(row["sec"] / 60, 1), x270=round(auc(y[v], b["x270"]), 6), against_x270=pair(y[v], s, b["x270"]), corr_x270=round(float(np.corrcoef(z(s), z(b["x270"]))[0, 1]), 5), info=row["info"])
    for k in ("x63", "p10"):
        r["on_" + k] = {str(w): dict(x280=round(auc(y[v], (1 - w) * z(b[k]) + w * z(s)) - auc(y[v], b[k]), 6), x270=round(auc(y[v], (1 - w) * z(b[k]) + w * z(b["x270"])) - auc(y[v], b[k]), 6)) for w in (0.05, 0.1, 0.2, 0.3)}
    res["folds"][str(f)] = r; print(f, json.dumps(r), flush=True)
assert res["folds"]; json.dump(res, open(f"{OUT}/x295_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
