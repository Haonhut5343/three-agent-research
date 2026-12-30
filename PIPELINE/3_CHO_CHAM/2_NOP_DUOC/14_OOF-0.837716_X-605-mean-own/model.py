"""X-605. Every way of stacking (ridge, smooth AUC, greedy selection, gates, bags) makes its own small errors. The plain mean of the best file of each way should be at least as good as the best of them and safer on the private part.

Reads the finished files of X-601 to X-606, P-513-u6 and P-11 own (kernel outputs). No fitting except one choice by OOF AUC per kernel, made on the four other folds. CPU, minutes, no internet."""
import glob, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
RUN_ID, LIMIT = "X-605", 0.00003  # a kernel whose best file is more than LIMIT below the base file is left out


def z(p):
    return ndtri((rankdata(p) - 0.5) / len(p))


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg); r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    pa, na = placements(y, a); pb, nb = placements(y, b); d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    f = [auc(y[fold == k], a[fold == k]) - auc(y[fold == k], b[fold == k]) for k in range(5)]
    return dict(delta=round(d, 6), lower95=round(d - 1.96 * se, 6), upper95=round(d + 1.96 * se, 6), folds_up=sum(x > 0 for x in f), folds=[round(x, 6) for x in f])


def one(name):
    h = glob.glob(f"{ROOT}/**/{name}", recursive=True); assert h, f"missing {name}"
    return sorted(h, key=len)[0]


def load(stem):
    d = pd.read_csv(one(stem + "_oof.csv")).sort_values("id"); t = pd.read_csv(one(stem + "_test.csv")).sort_values("id"); f = d.fold.to_numpy(); s = np.zeros(len(d))
    for k in range(5):
        s[f == k] = z(d.p_yes.to_numpy(float)[f == k])
    return d.id.to_numpy(), f, d.y.to_numpy(), s, t.id.to_numpy(), z(t.attrition.to_numpy(float))


base = dict(u6=load("p513_u6"), own=load("p11_own_0.0001")); ids, fold, y, _, tids, _ = base["u6"]
res = dict(experiment=RUN_ID, submitted=False, hypothesis=__doc__.split("\n")[0], files=[])
for b, title in (("u6", "public"), ("own", "own")):
    S, St = base[b][3], base[b][5]; a0 = auc(y, S); parts, used = [(S, St)], ["base"]
    for r in sorted(glob.glob(f"{ROOT}/**/x60[0-9]_result.json", recursive=True)):
        F = [f for f in json.load(open(r))["files"] if f["base"] == b]; D = {f["tag"]: load(f["oof"][:-8]) for f in F if f["comparison"]["delta"] > -LIMIT}
        if not D:
            continue
        so = np.zeros(len(y))
        for k in range(5):  # the choice of the file for fold k does not see fold k
            best = max(D, key=lambda t: np.mean([auc(y[fold == q], D[t][3][fold == q]) for q in range(5) if q != k])); so[fold == k] = D[best][3][fold == k]
        best = max(D, key=lambda t: np.mean([auc(y[fold == q], D[t][3][fold == q]) for q in range(5)])); parts.append((so, D[best][5])); used.append(os.path.basename(r)[:4] + " " + best)
    print(title, used, flush=True)
    so, st = sum(p[0] for p in parts), sum(p[1] for p in parts); n = f"x605_mean_{title}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-so / so.std())))).to_csv(f"{OUT}/{n}_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st / st.std())))).to_csv(f"{OUT}/{n}_test.csv", index=False)
    res["files"].append(dict(tag=f"mean_{title}", test=f"{n}_test.csv", oof=f"{n}_oof.csv", oof_auc=round(auc(y, so), 6), base=b, comparison=compare(y, fold, so, S), corr_test_base=round(float(np.corrcoef(st, St)[0, 1]), 6), note="equal mean of " + ", ".join(used),
                             sha256=hashlib.sha256(open(f"{OUT}/{n}_test.csv", "rb").read()).hexdigest())); print("FILE", json.dumps(res["files"][-1]), flush=True)
    json.dump(res, open(f"{OUT}/x605_result.json", "w"), indent=1)
