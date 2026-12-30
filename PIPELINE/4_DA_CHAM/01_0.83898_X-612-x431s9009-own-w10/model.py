"""X-612: what do finished folds of a new reader add? Works with any number of folds. The new reader is mixed at fixed weights into P-11 own and P-513-u6, the gain is measured on the finished folds only.

Reads <NAME>_s<seed>_fold<f>_bag0.npz (pva, pte) of all attached kernels and data sets, p11 and p513_u6 (OOF and test files). No fitting. CPU, minutes, no internet."""
import collections, glob, hashlib, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
RUN_ID, WEIGHTS = "X-612", (0.1, 0.2)


def z(p):
    return ndtri((rankdata(p) - 0.5) / len(p))


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg); r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def one(name):
    h = glob.glob(f"{ROOT}/**/{name}", recursive=True); assert h, f"missing {name}"
    return sorted(h, key=len)[0]


D = collections.defaultdict(dict)
for h in glob.glob(f"{ROOT}/**/*_fold[0-4]_bag0.npz", recursive=True):
    n, f = re.fullmatch(r"(.+)_fold(\d)_bag0\.npz", os.path.basename(h)).groups(); n.endswith("_s1001") or D[n].__setitem__(int(f), np.load(h))  # order 1001 is X-71 itself, only a check of the trainer
assert D, "no folds"; res = dict(experiment=RUN_ID, submitted=False, hypothesis=__doc__.split("\n")[0], files=[]); print({n: sorted(d) for n, d in D.items()}, flush=True)
for b, stem in (("own", "p11_own_0.0001"), ("u6", "p513_u6")):
    o = pd.read_csv(one(stem + "_oof.csv")).sort_values("id"); t = pd.read_csv(one(stem + "_test.csv")).sort_values("id"); fold, y, tz = o.fold.to_numpy(), o.y.to_numpy(), z(t.attrition.to_numpy(float))
    for n, d in D.items():
        new = z(np.mean([z(q["pte"]) for q in d.values()], 0)); assert len(new) == len(tz)
        for w in WEIGHTS:
            g, var, alone = [], [], []
            for f, q in sorted(d.items()):
                i = fold == f; yy, s0, s1 = y[i], z(o.p_yes.to_numpy(float)[i]), z(q["pva"]); assert len(s1) == i.sum(); mix = (1 - w) * s0 + w * s1
                a, c = placements(yy, mix); a0, c0 = placements(yy, s0); g.append(float(a.mean() - a0.mean())); var.append(np.var(a - a0, ddof=1) / len(a) + np.var(c - c0, ddof=1) / len(c)); alone.append(round(auc(yy, s1), 6))
            m, se = float(np.mean(g)), float(np.sqrt(np.sum(var)) / len(g)); tag = f"{n.split('_')[0]}{n.split('_')[-1]}_{b}_w{int(100 * w)}"; name = f"x612_{tag}_test.csv"; s = (1 - w) * tz + w * new
            pd.DataFrame(dict(id=t.id.to_numpy(), attrition=1 / (1 + np.exp(-s / s.std())))).to_csv(f"{OUT}/{name}", index=False)
            res["files"].append(dict(tag=tag, test=name, oof_auc=None, base=b, comparison=dict(delta=round(m, 6), lower95=round(m - 1.96 * se, 6), upper95=round(m + 1.96 * se, 6), folds_up=sum(x > 0 for x in g), folds=[round(x, 6) for x in g]),
                                     note=f"{1 - w:.1f} base + {w} {n}, folds {sorted(d)}, alone {alone}", sha256=hashlib.sha256(open(f"{OUT}/{name}", "rb").read()).hexdigest())); print("FILE", json.dumps(res["files"][-1]), flush=True)
json.dump(res, open(f"{OUT}/x612_result.json", "w"), indent=1)
