"""P-501 and P-510: new public generative models (track P). Full check of every member, fixed mixes, one small ridge stack. CPU, about 10 minutes.

New since the bank of 25 Dec: next2060/s6e12-oof-judge gentf_fixed_bag4 and gpt2_own (Apache 2.0), goodpjw2008/s6e12-attrition-series-artifacts gtf_big_s21, s22
and gtf_e20_s11 to s14 (CC0), HALNet and HALNet-G of omralinovtllama's NARWHAL notebook (Kaggle notebook default Apache 2.0, choices made on fold 0).
vedant26s GPT-2 (CC BY 4.0) is already in the bank and used here as a third GPT-2 order. All: official 5 folds, no fit to public scores.
Rules fixed before the run. Member check: fold AUC equals the author's, sd(test)/sd(OOF) of the raw score between 0.95 and 1.02, no jump of one fold against X-63.
Fixed mixes on normal scores inside the fold, weights below, never tuned. A mix counts when compare() against P-10 all says delta > 0, lower95 > 0 and 4 of 5 folds up.
Health of a file: spread of its correction to the base on test over the spread on OOF, 0.85 to 1.05 (P-04: 0.90 is normal).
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
S16 = dict(x63=0.3, x64=0.3, g1=0.4)  # recipe of S-16 while X-72 is not finished
GPT, FIX = {k: 0.4 / 3 for k in ("g1", "g3", "g4")}, {k: 0.2 for k in ("x63", "x64", "nb")}
RND = {k: 1 / 6 for k in ("b21", "b22", "e11", "e12", "e13", "e14")}


def scaled(w, a):
    return {k: a * v for k, v in w.items()}


GEN6 = {**FIX, **GPT}  # 0.6 fixed-order transformers + 0.4 GPT-2, three of each
MIXES = {
    "s16_own": S16, "gen6": GEN6, "gen12": {**scaled(GEN6, 0.8), **scaled(RND, 0.2)},
    "own50_gen6": {"p10own": 0.5, **scaled(GEN6, 0.5)}, "all50_gen6": {"p10all": 0.5, **scaled(GEN6, 0.5)}, "all70_gen6": {"p10all": 0.7, **scaled(GEN6, 0.3)},
    "all80_gpt": {"p10all": 0.8, "g1": 0.05, "g3": 0.1, "g4": 0.05}, "own70_gpt": {"p10own": 0.7, "g1": 0.1, "g3": 0.1, "g4": 0.1}}
STACK = ["p10own", "x63", "x64", "g1", "nb", "g3", "g4", "b21", "b22", "e11", "e12", "e13", "e14"]
LAMS = [1e-2, 1e-3, 1e-4]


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


def fit(Z, y, lam):  # ridge logistic, Newton, intercept free, as EXEC/public/stack_bank.py
    n, k = Z.shape; w = np.zeros(k + 1); w[k] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(12):
        p = 1 / (1 + np.exp(-(Z @ w[:k] + w[k]))); r, s = p - y, p * (1 - p); g = np.r_[Z.T @ r / n + lam * w[:k], r.mean()]
        H = np.empty((k + 1, k + 1)); H[:k, :k] = (Z * s[:, None]).T @ Z / n + lam * np.eye(k); H[:k, k] = H[k, :k] = Z.T @ s / n; H[k, k] = s.mean()
        d = np.linalg.solve(H + 1e-9 * np.eye(k + 1), g); w -= d
        if np.abs(d).max() < 1e-6:
            break
    return w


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
O, T, res = {}, {}, dict(experiment="P-501", submitted=False, members={}, skipped=[])
for k, n in OWN.items():
    d = pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids]; assert (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), n
    O[k], T[k] = norm(d.p_yes.to_numpy(float)), z(column(one(n + "_test.csv"), "attrition", tids))
bf = [auc(y[fold == f], O["x63"][fold == f]) for f in range(5)]
for k, (part, fo, co, ft, ct, said) in PUBLIC.items():
    try:
        a, b = column(one(fo, part), co, ids), column(one(ft, part), ct, tids)
    except AssertionError as e:
        if k not in OPTIONAL:
            raise
        res["skipped"].append(f"{k}: {e}"[:200]); continue
    fa = [auc(y[fold == f], a[fold == f]) for f in range(5)]; O[k], T[k] = norm(a), z(b)
    logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))) if min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) <= 1 else p
    row = dict(auc=round(auc(y, a), 6), said=said, folds=[round(q, 5) for q in fa], minus_x63=[round(q - w, 6) for q, w in zip(fa, bf)],
               sd_ratio=round(float(np.std(logit(b)) / np.mean([np.std(logit(a[fold == f])) for f in range(5)])), 4),
               corr={q: round(float(np.corrcoef(O[k], O[q])[0, 1]), 5) for q in ("p10own", "x63", "g1")}, gain={})
    for base in ("p10own", "p10all"):
        ab = [auc(y[fold == f], O[base][fold == f]) for f in range(5)]
        for w in (0.05, 0.1, 0.2, 0.3):
            g = [auc(y[fold == f], ((1 - w) * O[base] + w * O[k])[fold == f]) - ab[f] for f in range(5)]; row["gain"][f"{base}_{w}"] = [round(float(np.mean(g)), 6), sum(q > 0 for q in g)]
    res["members"][k] = row; print(k, json.dumps(row), flush=True)


def health(so, st, base):
    bo, bt = O[base], T[base]; s = float(so @ bo / (bo @ bo)); return round(float((st - s * bt).std() / (so - s * bo).std()), 4)


def save(tag, so, st):
    so, st = so / so.std(), st / st.std(); path = f"{OUT}/p501_{tag}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-so)))).to_csv(path + "_oof.csv", index=False)
    pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st)))).to_csv(path + "_test.csv", index=False)
    return hashlib.sha256(open(path + "_test.csv", "rb").read()).hexdigest()


res["base"] = {k: round(auc(y, O[k]), 6) for k in OWN}; res["mixes"], res["stack"] = {}, {}
for tag, w in MIXES.items():
    assert abs(sum(w.values()) - 1) < 1e-9, tag
    so, st = sum(v * O[k] for k, v in w.items()), sum(v * T[k] for k, v in w.items())
    r = dict(auc=round(auc(y, so), 6), minus_p10own=compare(y, fold, so, O["p10own"]), minus_p10all=compare(y, fold, so, O["p10all"]), ratio=health(so, st, "x63"),
             corr_p10all_test=round(float(np.corrcoef(st, T["p10all"])[0, 1]), 5), sha256=save(tag, so, st))
    res["mixes"][tag] = r; print(tag, json.dumps(r), flush=True)
Z, Zt = np.stack([O[k] for k in STACK], 1), np.stack([T[k] for k in STACK], 1)
for lam in LAMS:
    p = np.empty(len(y))
    for f in range(5):
        w = fit(Z[fold != f], y[fold != f], lam); p[fold == f] = z(Z[fold == f] @ w[:-1])
    w = fit(Z, y, lam); st = Zt @ w[:-1]
    r = dict(auc=round(auc(y, p), 6), minus_p10own=compare(y, fold, p, O["p10own"]), minus_p10all=compare(y, fold, p, O["p10all"]), sum_abs=round(float(np.abs(w[:-1]).sum()), 3),
             weights={k: round(float(v), 3) for k, v in zip(STACK, w)}, ratio=health(Z @ w[:-1], st, "p10own"), sha256=save(f"stack13_{lam:g}", p, st))
    res["stack"][f"{lam:g}"] = r; print("stack", lam, json.dumps(r), flush=True)
json.dump(res, open(f"{OUT}/p501_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
