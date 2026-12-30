"""Test files with fixed weights that were chosen before any score, for upload slots that would stay empty. CPU, no fitting.

A GPT-2 seed whose folds are only partly finished joins with the mean of its finished folds. OOF check: on the finished folds only.
m1 = 0.8 P-10 own + 0.2 GPT-2 seed 2002. m2 = 0.9 P-10 all + 0.1 GPT-2 seed 2002.
m3 = generative models only: 0.6 mean(X-63, X-64) + 0.4 mean(GPT-2 seeds 1001, 2002). Far from the stacks, no trees, no public files.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as auc

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
NEW = "x71_gpt2_fixed_order_s2002"
BASES = dict(own="p10_own_0.0001", all="p10_0.001", x63="x63_gentf_split", x64="x63_gentf_split_s2002", g1="x71_gpt2_fixed_order")
MIX = dict(m1_own08_gpt02=dict(own=0.8, g2=0.2), m2_all09_gpt01=dict(all=0.9, g2=0.1), m3_generative=dict(x63=0.3, x64=0.3, g1=0.2, g2=0.2))


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def one(name):
    hits = sorted(glob.glob(f"{ROOT}/**/{name}", recursive=True)); assert hits, name
    return hits[0]


oof = {k: pd.read_csv(one(v + "_oof.csv")).sort_values("id").reset_index(drop=True) for k, v in BASES.items()}
test = {k: pd.read_csv(one(v + "_test.csv")).sort_values("id").reset_index(drop=True) for k, v in BASES.items()}
first, ids = oof["own"], test["own"].id.to_numpy()
assert all((d.id == first.id).all() and (d.fold == first.fold).all() for d in oof.values()) and all((d.id == ids).all() for d in test.values())
folds = {int(h.split("_fold")[-1].split("_")[0]): np.load(h) for h in sorted(glob.glob(f"{ROOT}/**/{NEW}_fold*_bag0.npz", recursive=True))}
assert folds
T = {k: z(d.attrition.to_numpy()) for k, d in test.items()}; T["g2"] = z(np.mean([z(f["pte"]) for f in folds.values()], 0))
res = dict(experiment="fixed_mix", folds_of_seed_2002=sorted(folds), submitted=False, files={})
for name, w in MIX.items():
    rows = []
    for f, d in sorted(folds.items()):
        i = np.flatnonzero(first.fold.to_numpy() == f); y = first.y.to_numpy()[i]; assert len(d["pva"]) == len(i)
        S = {k: z(v.p_yes.to_numpy()[i]) for k, v in oof.items()}; S["g2"] = z(d["pva"])
        rows.append([auc(y, sum(u * S[k] for k, u in w.items())), auc(y, S["own"]), auc(y, S["all"])])
    a = np.mean(rows, 0); s = sum(u * T[k] for k, u in w.items()); p = norm.cdf(s / s.std())
    pd.DataFrame(dict(id=ids, attrition=p)).to_csv(f"{OUT}/{name}_test.csv", index=False)
    res["files"][name] = dict(weights=w, mean_auc=round(a[0], 6), minus_p10_own=round(a[0] - a[1], 6), minus_p10_all=round(a[0] - a[2], 6), corr_with_p10_all=round(float(np.corrcoef(s, T["all"])[0, 1]), 5), rows=len(ids))
json.dump(res, open(f"{OUT}/fixed_mix_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
