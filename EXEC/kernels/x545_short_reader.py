"""X-545: X-365 (short fast GPT-2 text, five columns left out) has only 0.835519 on fold 0, X-71 with the same order 0.836770. What is it worth, and which columns lost? CPU, 5 minutes.

Fair comparison on fold 0: P-09 own holds no GPT-2 reader, so X-71 and X-365 can both be added to it. P-11 own holds X-71 and X-72, there the two public GPT-2 readers
(not in P-11 own) are the measure of a new reader. Fixed weights, nothing is fitted. Then the evidence per column of both readers.
Reading fixed before the run: X-365 keeps its place when its gain on P-09 own at 0.2 is at least 70 percent of that of X-71, or its gain on P-11 own at 0.1 is not below
the smaller one of the two public readers. Otherwise the advice to lane A is to stop the seeds in this form.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"; OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
z = lambda p: ndtri((rankdata(p) - 0.5) / len(p))


def auc(y, s):
    r = rankdata(s); m = y.sum(); return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m)))


def one(n):
    h = sorted(glob.glob(f"{ROOT}/**/{n}", recursive=True)); assert h, n; return h[0]


F = {k: pd.read_csv(one(v + "_oof.csv")).sort_values("id") for k, v in dict(p09="p09_own_0.0001", p10="p10_own_0.0001", p11="p11_own_0.0001", x63="x63_gentf_split", x71="x71_gpt2_fixed_order", x72="x71_gpt2_fixed_order_s2002").items()}
first = F["p09"]; fold, yy = first.fold.to_numpy(), first.y.to_numpy(); i = np.flatnonzero(fold == 0); y = yy[i]
assert all((d.id.to_numpy() == first.id.to_numpy()).all() and (d.fold.to_numpy() == fold).all() for d in F.values())
S = {k: z(d.p_yes.to_numpy()[i]) for k, d in F.items()}; ids = first.id.to_numpy()
g3 = pd.read_csv(one("gpt2_own_oof.csv")).set_index("id").loc[ids]; S["public_next2060"] = z(g3.gpt2_llr.to_numpy()[i])
S["public_vedant"] = z(pd.read_parquet(one("gpt2_oof.parquet")).gpt2_llr.to_numpy()[i])
N = np.load(one("x365_gpt2_fewer_fast_s1001_fold0_bag0.npz")); assert len(N["pva"]) == len(i); S["x365"] = z(N["pva"])
res = dict(experiment="X-545", submitted=False, auc={k: round(auc(y, v), 6) for k, v in S.items()}, row=str(N["row"])[:600], gain={}, corr={})
for b in ("p09", "p11", "x63"):
    a = auc(y, S[b])
    for n in ("x71", "x72", "public_next2060", "public_vedant", "x365"):
        res["gain"][f"{n} on {b}"] = {str(w): round(auc(y, (1 - w) * S[b] + w * S[n]) - a, 6) for w in (0.05, 0.1, 0.2, 0.3)}
for n in ("x72", "public_next2060", "public_vedant", "x365"):
    res["corr"][n + " with x71"] = round(float(np.corrcoef(S[n], S["x71"])[0, 1]), 5)
q = {n: res["gain"][f"{n} on p09"]["0.2"] for n in ("x71", "x365")}; w = {n: res["gain"][f"{n} on p11"]["0.1"] for n in ("x365", "public_next2060", "public_vedant")}
res["keeps_its_place"] = bool(q["x365"] >= 0.7 * q["x71"] or w["x365"] >= min(w["public_next2060"], w["public_vedant"])); print(json.dumps(res), flush=True)
E = np.load(one("x71_gpt2_fixed_order_fields.npz"))["oof"][i]; res["shape"] = [list(E.shape), list(N["fva"].shape) if "fva" in N else None]
if "fva" in N:  # X-71 has one more column, the end of the row
    names = [c for c in pd.read_csv(one("train.csv"), nrows=5).columns if c not in ("id", "attrition")]; V = N["fva"]; res["columns"] = {}; out = [j for j in range(V.shape[1]) if V[:, j].std() == 0]; a71, a365 = auc(y, E.sum(1)), auc(y, V.sum(1)); C = E.copy(); C[:, out] = 0; H = V.copy(); H[:, out] = E[:, out]
    res["sums"] = dict(x71=round(a71, 6), x365=round(a365, 6), x71_without_the_left_out=round(auc(y, C.sum(1)), 6), x71_without_end=round(auc(y, E[:, :27].sum(1)), 6), x365_plus_left_out_of_x71=round(auc(y, H.sum(1)), 6), left_out=[names[j] for j in out])
    for j in range(V.shape[1]):
        nm = names[j]; T = E.copy(); T[:, j] = V[:, j]
        res["columns"][nm] = dict(sd=[round(float(E[:, j].std()), 4), round(float(V[:, j].std()), 4)], corr=round(float(np.corrcoef(E[:, j], V[:, j])[0, 1]), 4) if V[:, j].std() > 0 else None,
                                  auc_column=[round(auc(y, E[:, j]), 5), round(auc(y, V[:, j]), 5)], x71_with_this_column_of_x365=round(auc(y, T.sum(1)) - auc(y, E.sum(1)), 6))
json.dump(res, open(f"{OUT}/x545_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
