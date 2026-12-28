"""X-548: first look at every new reader that is attached (npz of any fold), and the test that lane A fixed on 29 Dec 00:00 ICT. CPU, 5 minutes, nothing is fitted.

For every reader and fold: AUC, gain at fixed weights on P-09 own (no GPT-2 reader inside) and P-11 own (X-71 and X-72 inside), next to X-71, X-72 and the two public
GPT-2 readers on the same fold. A healthy new order gives on P-09 own at 0.2 about as much as X-71, and on P-11 own at 0.1 about as much as the public readers.
Reading for a new order: below 70 percent of X-71 on P-09 own at 0.2 AND below the smaller public reader on P-11 own at 0.1 is a warning for lane A.
Test of lane A: mean of the X-366 orders 1001 and 7007 against mean of X-71 and X-72 on fold 0, gain on P-09 own at 0.2. 85 percent or more: the short orders go on.
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"; OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"; WS = (0.05, 0.1, 0.2, 0.3)
z = lambda p: ndtri((rankdata(p) - 0.5) / len(p))


def auc(y, s):
    r = rankdata(s); m = y.sum(); return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m)))


def one(n):
    h = sorted(glob.glob(f"{ROOT}/**/{n}", recursive=True)); assert h, n; return h[0]


F = {k: pd.read_csv(one(v + "_oof.csv")).sort_values("id") for k, v in dict(p09="p09_own_0.0001", p11="p11_own_0.0001", x71="x71_gpt2_fixed_order", x72="x71_gpt2_fixed_order_s2002").items()}
first = F["p09"]; ids, fold, yy = first.id.to_numpy(), first.fold.to_numpy(), first.y.to_numpy()
assert all((d.id.to_numpy() == ids).all() and (d.fold.to_numpy() == fold).all() for d in F.values())
P = {k: d.p_yes.to_numpy() for k, d in F.items()}; P["pub_next2060"] = pd.read_csv(one("gpt2_own_oof.csv")).set_index("id").loc[ids].gpt2_llr.to_numpy(); P["pub_vedant"] = pd.read_parquet(one("gpt2_oof.parquet")).gpt2_llr.to_numpy()
new = {}
for h in sorted(glob.glob(f"{ROOT}/**/*_fold*_bag0.npz", recursive=True)):
    m = re.fullmatch(r"(x(?:36|4\d)\d_.+_s\d+)_fold(\d)_bag0\.npz", os.path.basename(h))
    if m:
        new.setdefault(int(m[2]), {})[m[1]] = np.load(h)["pva"]
res = dict(experiment="X-548", submitted=False, folds={})
for f, readers in sorted(new.items()):
    i = np.flatnonzero(fold == f); y = yy[i]; S = {k: z(v[i]) for k, v in P.items()}
    for k, v in readers.items():
        assert len(v) == len(i) and np.isfinite(v).all(), k; S[k] = z(v)
    r = res["folds"][f] = dict(auc={k: round(auc(y, v), 6) for k, v in S.items()}, gain={}, corr_x71={k: round(float(np.corrcoef(v, S["x71"])[0, 1]), 5) for k, v in S.items() if k not in F}, warning={})
    g = lambda b, s: {str(w): round(auc(y, (1 - w) * S[b] + w * s) - r["auc"][b], 6) for w in WS}
    for k in [k for k in S if k not in ("p09", "p11")]:
        r["gain"][k] = dict(p09=g("p09", S[k]), p11=g("p11", S[k]))
    for k in readers:
        r["warning"][k] = bool(r["gain"][k]["p09"]["0.2"] < 0.7 * r["gain"]["x71"]["p09"]["0.2"] and r["gain"][k]["p11"]["0.1"] < min(r["gain"][q]["p11"]["0.1"] for q in ("pub_next2060", "pub_vedant")))
    short = [k for k in readers if k.startswith("x366_")]
    if len(short) >= 2 and f == 0:
        a, b = g("p09", z(S["x71"] + S["x72"]))["0.2"], g("p09", z(sum(S[k] for k in short[:2])))["0.2"]; r["test_of_lane_A"] = dict(readers=short[:2], long_pair=a, short_pair=b, share=round(b / a, 3), short_orders_go_on=bool(b >= 0.85 * a))
    print(f, json.dumps(r), flush=True)
json.dump(res, open(f"{OUT}/x548_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
