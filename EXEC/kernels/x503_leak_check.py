"""P-512: does the GPT-2 file of vedant26s carry label information? jinusun's copy check flags it (z 9.1) and he keeps it. CPU, 5 minutes.

Every generative member is predicted by ridge regression from the other members, once on the out-of-fold rows and once on the test rows. No label is used for this.
A file with label information in its OOF part has something on OOF rows that the others cannot explain and that does not exist on test rows:
(1) residual sd on test over residual sd on OOF clearly below the ratio of the clean members (all are means of five fold models on test, so all are a little below 1),
(2) the copy learned on TEST rows, applied to OOF rows, leaves a rest that moves with the label much more than for our own clean GPT-2 X-71, measured as AUC gain of member over copy.
Control: X-71 and gpt2_own of next2060 go through the same test. Rule fixed before the run: vedant26s is dropped when its sd ratio is more than 0.02 below
the lowest of the two controls, or its gain over the copy is more than twice the larger gain of the two controls.
Also written: the mix GEN5 = GEN6 without vedant26s, as a file without this question.
"""
import glob, hashlib, json, os, sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
OWN = dict(p10own="p10_own_0.0001", p10all="p10_0.001", x63="x63_gentf_split", x64="x63_gentf_split_s2002", g1="x71_gpt2_fixed_order")
PUBLIC = dict(  # name: (folder part, OOF file, OOF column, test file, test column, AUC reported by the author)
    nb=("oof-judge", "base_oof.csv", "gentf_fixed_bag4", "base_test.csv", "gentf_fixed_bag4", 0.83735),
    g3=("oof-judge", "gpt2_own_oof.csv", "gpt2_llr", "gpt2_own_test.csv", "gpt2_llr", 0.836913),
    g4=("gpt2-fixed-order-oof", "gpt2_oof.parquet", "gpt2_llr", "gpt2_test.parquet", "gpt2_llr", 0.837029),
    b21=("series-artifacts", "gtf_big_s21_oof.npy", None, "gtf_big_s21_test.npy", None, 0.836936),
    b22=("series-artifacts", "gtf_big_s22_oof.npy", None, "gtf_big_s22_test.npy", None, 0.83694),
    e11=("series-artifacts", "gtf_e20_s11_oof.npy", None, "gtf_e20_s11_test.npy", None, 0.836833),
    e12=("series-artifacts", "gtf_e20_s12_oof.npy", None, "gtf_e20_s12_test.npy", None, 0.836854),
    e13=("series-artifacts", "gtf_e20_s13_oof.npy", None, "gtf_e20_s13_test.npy", None, 0.836834),
    e14=("series-artifacts", "gtf_e20_s14_oof.npy", None, "gtf_e20_s14_test.npy", None, 0.836864),
    hal=("", "oof_narwhal.csv", "halnet", "test_members.csv", "halnet", 0.83672),
    halg=("", "oof_narwhal.csv", "halnet_g", "test_members.csv", "halnet_g", 0.83703))
OPTIONAL = {"hal", "halg"}  # the output of a public notebook, may be missing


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


def norm(a):  # normal scores inside every fold
    q = np.empty(len(a))
    for i in IDX:
        q[i] = z(a[i])
    return q


def one(name, part=""):
    hits = sorted(h for h in glob.glob(f"{ROOT}/**/{name}", recursive=True) if part in h); assert hits, f"input missing: {part} {name}"
    return hits[0]


def column(path, col, ids):
    if path.endswith(".npy"):
        a = np.load(path, allow_pickle=False); a = a if a.ndim == 1 else a.reshape(len(a), -1)[:, 0]; assert len(a) == len(ids), path
    else:
        d = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        if "id" in d.columns:
            assert d.id.is_unique, path; d = d.set_index("id").loc[ids]
        assert len(d) == len(ids), path; a = d[col].to_numpy()
    a = np.asarray(a, float); assert np.isfinite(a).all(), path
    return a


first = pd.read_csv(one(OWN["p10own"] + "_oof.csv")).sort_values("id"); ids, fold, y = first.id.to_numpy(), first.fold.to_numpy(), first.y.to_numpy()
tids = np.sort(pd.read_csv(one(OWN["p10own"] + "_test.csv"), usecols=["id"]).id.to_numpy())
IDX = [np.flatnonzero(fold == f) for f in range(5)]
O, T, _ = {}, {}, 0
for k, n in OWN.items():
    d = pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids]; assert (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), n
    O[k], T[k] = norm(d.p_yes.to_numpy(float)), z(column(one(n + "_test.csv"), "attrition", tids))
for k, (part, fo, co, ft, ct, said) in PUBLIC.items():
    if k in OPTIONAL:
        continue
    a, b = column(one(fo, part), co, ids), column(one(ft, part), ct, tids)
    O[k], T[k] = norm(a), z(b)
GROUP = ["x63", "x64", "nb", "g1", "g3", "g4", "b21", "b22", "e11", "e12", "e13", "e14"]; res = dict(experiment="P-512", submitted=False, copy={}, mixes={})


def ridge(A, t, lam=1e-3):
    k = A.shape[1]; return np.linalg.solve(A.T @ A / len(A) + lam * np.eye(k), A.T @ t / len(A))


for k in GROUP:
    rest = [q for q in GROUP if q != k]; A, At = np.stack([O[q] for q in rest], 1), np.stack([T[q] for q in rest], 1)
    w, wt = ridge(A, O[k]), ridge(At, T[k]); r, rt, copy = O[k] - A @ w, T[k] - At @ wt, A @ wt; left = O[k] - copy
    base = sum(O[q] for q in rest) / len(rest); ab = [auc(y[fold == f], base[fold == f]) for f in range(5)]
    yes = y == 1; q = np.digitize(base, np.quantile(base, np.linspace(0, 1, 51)[1:-1]))  # rest against label at equal risk
    num = sum(left[(q == j) & yes].mean() * yes[q == j].mean() * (q == j).sum() - left[q == j].mean() * yes[q == j].sum() for j in range(50)); var = sum(left[q == j].var() * yes[q == j].mean() * (1 - yes[q == j].mean()) * (q == j).sum() for j in range(50))
    row = dict(resid_sd_oof=round(float(r.std()), 5), resid_sd_test=round(float(rt.std()), 5), ratio=round(float(rt.std() / r.std()), 4), copy_from_test_rest_sd=round(float(left.std()), 5),
               z_rest_with_label=round(float(num / np.sqrt(var)), 2), auc=round(auc(y, O[k]), 6), auc_copy=round(auc(y, copy), 6), gain_over_copy=round(auc(y, O[k]) - auc(y, copy), 6),
               gain_in_mean_02={n: round(float(np.mean([auc(y[fold == f], (0.8 * base / base.std() + 0.2 * v)[fold == f]) - ab[f] for f in range(5)])), 6) for n, v in (("member", O[k]), ("copy", copy / copy.std()))})
    res["copy"][k] = row; print(k, json.dumps(row), flush=True)
GEN5 = dict(x63=0.2, x64=0.2, nb=0.2, g1=0.2, g3=0.2)
for tag, w in dict(gen5=GEN5, own50_gen5={"p10own": 0.5, **{k: 0.5 * v for k, v in GEN5.items()}}).items():
    so, st = sum(v * O[k] for k, v in w.items()), sum(v * T[k] for k, v in w.items()); so, st = so / so.std(), st / st.std()
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-so)))).to_csv(f"{OUT}/p512_{tag}_oof.csv", index=False)
    pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st)))).to_csv(f"{OUT}/p512_{tag}_test.csv", index=False)
    res["mixes"][tag] = dict(auc=round(auc(y, so), 6), minus_p10own=compare(y, fold, so, O["p10own"]), minus_p10all=compare(y, fold, so, O["p10all"])); print(tag, json.dumps(res["mixes"][tag]), flush=True)
json.dump(res, open(f"{OUT}/p512_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
