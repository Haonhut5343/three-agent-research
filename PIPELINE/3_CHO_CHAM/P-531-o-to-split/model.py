"""P-531: more really different files for the last uploads. P-530 gave only 7 files with test correlation below 0.99995. CPU, about 10 minutes, no stack is fitted.

From a base file (P-513-u6 for kind P, P-11 own for kind own) we walk towards one family of models with a growing fixed weight and stop where the OOF AUC has
lost 0.00003. Reason for this number: along one direction the loss grows with the square of the weight and the spread of the private difference with the weight,
so the chance to beat the base by t is largest where the loss equals t. Weight from the grid 0.02 to 0.98. Only one number per file is read from the OOF.
Healthy: spread ratio 0.75 to 1.05 as for the mixes of P-530. Eligible: at most 0.00006 below the best healthy file of the kind (P 0.837900, own 0.837723).
List: the 7 files of P-530, then these by OOF with test correlation below 0.9999 to all listed and uploaded files, second pass 0.99995 up to 19 files.
"""
import collections, glob, hashlib, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
OWN = ["lgb_raw_b5", "lgb_te_b5", "lgb_res_b5", "xgb_hist_te_b5", "cb_x10_te_b5", "X12_LinTE_b5", "x18_cat_from_glm_b5", "x23_glmstart_nocounts_b5f10", "x24_xgb_counts_b5", "x25_glmstart_12pairs_b5f10", "x26_cat_from_start_b5f10", "x27_linear_from_start_b5f10", "x28_mlp_from_start_b5f10", "x33_hierarchical_b5", "x35_tokens_from_start_b5", "x36_aode_glmstart_b5", "x38_tabm_ple", "x30_gentf", "x31_gentf_ft", "x34_gentf_order8", "x40_gentf_regularised", "x46_gentf_random", "x55_gentf_4seeds", "x50_field_evidence", "x51_mlp_evidence", "x53_evidence_poly2", "x56_mlp_evidence4_b5", "x57_gentf_delta", "x60_mlp_evidence2_b5", "x61_gentf_fixed_orders", "x63_gentf_split", "x67_mlp_evidence_split_b5", "x68_evidence_poly2_split", "x69_trees_evidence_split_b5", "x63_gentf_split_s2002", "x71_gpt2_fixed_order"]
DROP = r"^amanatar|^subodhdahal|^next2060judge|fo10|fieldllr|10f|hierboost|hierglm"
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
GEN6 = dict(x63=0.2, x64=0.2, nb=0.2, g1=0.4 / 3, g3=0.4 / 3, g4=0.4 / 3)
GEN7 = dict(x63=0.2, x64=0.2, nb=0.2, g1=0.1, g2=0.1, g3=0.1, g4=0.1)
X72, X270 = "x71_gpt2_fixed_order_s2002", "x270_bayes_pairs"
GEN4 = dict(x63=0.3, x64=0.3, g1=0.2, g2=0.2)
SHORT = dict(x63="x63_gentf_split", x64="x63_gentf_split_s2002", g1="x71_gpt2_fixed_order")
STRONG = set(SHORT.values()) | {"nb", "g3", "g2", "vedant26s_gpt2_fixed_order_llr"}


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


def fit(Z, y, lam, free=0, balanced=False, w=None):
    """Ridge logistic by Newton steps in float32 products. The last `free` columns and the intercept have no penalty."""
    n, k = Z.shape; pen = np.full(k, lam); pen[k - free:] = 0; w = np.zeros(k + 1) if w is None else w.copy(); m = y.mean()
    c = np.where(y == 1, 0.5 / m, 0.5 / (1 - m)) if balanced else np.ones(n)
    if not w.any() and not balanced:
        w[k] = np.log(m / (1 - m))
    for _ in range(15):
        p = 1 / (1 + np.exp(-(Z @ w[:k].astype(np.float32) + w[k]).astype(float))); r, s = c * (p - y), c * p * (1 - p)
        g = np.r_[Z.T @ r.astype(np.float32) / n + pen * w[:k], r.mean()]; S = Z * np.sqrt(s)[:, None].astype(np.float32)
        H = np.empty((k + 1, k + 1)); H[:k, :k] = (S.T @ S).astype(float) / n + np.diag(pen); H[:k, k] = H[k, :k] = Z.T @ s.astype(np.float32) / n; H[k, k] = s.mean()
        d = np.linalg.solve(H + 1e-9 * np.eye(k + 1), g); w -= d
        if np.abs(d).max() < 1e-4:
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


b = np.load(one("bank.npz")); order = np.argsort(b["ids"]); ids, fold, y = b["ids"][order], b["fold"][order], b["y"][order]; torder = np.argsort(b["test_ids"]); tids = b["test_ids"][torder]
IDX = [np.flatnonzero(fold == f) for f in range(5)]
names = b["names"].tolist(); keep = [j for j, n in enumerate(names) if not re.search(DROP, n)]; cols, O, T = [], [], []


def add(name, a, t):
    cols.append(name); O.append(norm(a).astype(np.float32)); T.append(z(t).astype(np.float32))


for n in OWN:
    d = pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids]; assert (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), n
    add(n, d.p_yes.to_numpy(float), column(one(n + "_test.csv"), "attrition", tids))
Bo, Bt = b["oof"][order], b["test"][torder]
for j in keep:
    add(names[j], Bo[:, j], Bt[:, j])
del Bo, Bt
base_k = len(cols)
for k, (part, fo, co, ft, ct, said) in PUBLIC.items():
    if k != "g4":  # already in the bank
        add(k, column(one(fo, part), co, ids), column(one(ft, part), ct, tids))
old_k = len(cols)
d = pd.read_csv(one(X72 + "_oof.csv")).set_index("id").loc[ids]; assert (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), X72
add("g2", d.p_yes.to_numpy(float), column(one(X72 + "_test.csv"), "attrition", tids))
d = pd.read_csv(one(X270 + "_oof.csv")).set_index("id").loc[ids]; assert (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), X270
add("x270", d.p_yes.to_numpy(float), column(one(X270 + "_test.csv"), "attrition", tids))
O, T = np.stack(O, 1), np.stack(T, 1); at = {n: j for j, n in enumerate(cols)}; at.update({k: at[v] for k, v in SHORT.items()}); at["g4"] = at["vedant26s_gpt2_fixed_order_llr"]
print("columns", len(cols), "of these from P-10", base_k, flush=True)
old = {}
for tag, name in dict(S14="p10_0.001", S15="p10_own_0.0001", S19="p11_own_0.0001", S20="p11_0.001", u6="p513_u6").items():
    d = pd.read_csv(one(name + "_oof.csv")).set_index("id").loc[ids]; old[tag] = (norm(d.p_yes.to_numpy(float)), z(column(one(name + "_test.csv"), "attrition", tids)))
for tag, name in dict(S16="m3_generative", S17="m2_all09_gpt01").items():
    old[tag] = (None, z(column(one(name + "_test.csv"), "attrition", tids)))
first = json.load(open(one("p530_result.json"))); listed = []
for c in first["chosen"]:
    d = pd.read_csv(one(c["test"].replace("_test", "_oof"))).set_index("id").loc[ids]; path = one(c["test"])
    listed.append(dict(tag=c["tag"], kind=c["kind"], auc=c["auc"], kernel="x530-s6e12", test=c["test"], sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), st=z(column(path, "attrition", tids)))); assert listed[-1]["sha256"] == c["sha256"]
nown = len(OWN); A0, T0 = O[:, :nown].mean(1), T[:, :nown].mean(1)
SECOND = [j for j in range(nown) if re.search("evidence", cols[j])]; EARLY = [j for j in range(nown) if re.search("gentf", cols[j]) and "split" not in cols[j]]; TREES = [j for j in range(nown) if j not in SECOND and not re.search("gentf|gpt2|mlp|tabm|tokens", cols[j])]
NETS = [j for j in range(nown) if re.search("mlp_from|tabm|tokens", cols[j])]; src = [c.split("_")[0] for c in cols]; bank = [j for j in range(nown, base_k)]
G = lambda *k: [at[q] for q in k]
WAY = {"P": dict(gpt4=G("g1", "g2", "g3", "g4"), split=G("x63", "x64", "nb"), gtfbig=G("b21", "b22", "e11", "e12", "e13", "e14"), halnet=G("hal", "halg"), trees=TREES, second=SECOND, x270=G("x270"), nets=NETS, early=EARLY,
                 sofiya=[j for j in bank if src[j] == "superduperspacezebra"], georgy=[j for j in bank if src[j] == "georgymamarin"], monya=[j for j in bank if src[j] == "monya1"], qiuqiuh=[j for j in bank if src[j] == "qiuqiuh"]),
       "own": dict(gpt2=G("g1", "g2"), order1=G("g1"), order2=G("g2"), split=G("x63", "x64"), trees=TREES, second=SECOND, x270=G("x270"), nets=NETS, early=EARLY)}
BASE = {"P": "u6", "own": "S19"}; cand = {}; res = dict(experiment="P-531", submitted=False, candidates={}); BEST = dict(P=0.8379, own=0.837723); LOSS = 3e-5


def ratio(so, st):
    s = float(so @ A0 / (A0 @ A0)); return float((st - s * T0).std() / (so - s * A0).std())


for kind, ways in WAY.items():
    bo, bt = old[BASE[kind]]; a0 = auc(y, bo)
    for name, idx in ways.items():
        assert idx, name
        m, mt = norm(O[:, idx].mean(1)), z(T[:, idx].mean(1)); lo, hi = 1, 49  # weight = 0.02 * step, bisection for the last step inside the loss
        f = lambda k: auc(y, (1 - 0.02 * k) * bo + 0.02 * k * m) - a0
        if f(1) < -LOSS:
            print(name, "leaves the band at once"); continue
        while lo < hi:
            k = (lo + hi + 1) // 2; lo, hi = (k, hi) if f(k) >= -LOSS else (lo, k - 1)
        w = 0.02 * lo; so, st = norm((1 - w) * bo + w * m), z((1 - w) * bt + w * mt); tag = f"{'p' if kind == 'P' else 'o'}_to_{name}"; q = compare(y, fold, so, bo); cand[tag] = (kind, so, st)
        res["candidates"][tag] = dict(kind=kind, weight=round(w, 2), members=len(idx), auc_family=round(auc(y, m), 6), auc=round(auc(y, so), 6), minus_base=q, ratio=round(ratio((1 - w) * bo + w * m, (1 - w) * bt + w * mt), 4), corr_base_test=round(float(np.corrcoef(st, bt)[0, 1]), 6))
        print(tag, json.dumps(res["candidates"][tag]), flush=True)
done = {k: v[1] for k, v in old.items() if k[0] == "S"}; corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
for limit in (0.9999, 0.99995):
    for tag in sorted(cand, key=lambda t: -res["candidates"][t]["auc"]):
        r = res["candidates"][tag]; kind, so, st = cand[tag]
        if tag in [c["tag"] for c in listed] or not 0.75 <= r["ratio"] <= 1.05 or r["auc"] < BEST[kind] - 0.00006 or (limit > 0.9999 and len(listed) >= 19):
            continue
        if max([corr(st, v) for v in done.values()] + [corr(st, c["st"]) for c in listed]) < limit:
            f = f"{OUT}/p531_{tag}"; pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-so)))).to_csv(f + "_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st)))).to_csv(f + "_test.csv", index=False)
            listed.append(dict(tag=tag, kind=kind, auc=r["auc"], kernel="x531-s6e12", test=os.path.basename(f) + "_test.csv", sha256=hashlib.sha256(open(f + "_test.csv", "rb").read()).hexdigest(), st=st, pass_limit=limit))
listed.sort(key=lambda c: -c["auc"]); M = np.corrcoef(np.stack([c.pop("st") for c in listed])); names = [c["tag"] for c in listed]
for n, c in enumerate(listed):
    v = M[n].copy(); v[n] = -1; c.update(rank=n + 1, nearest_listed=names[int(v.argmax())], corr_nearest_listed=round(float(v.max()), 6))
u = M[np.triu_indices(len(M), 1)]; res.update(chosen=listed, corr_min_median_max=[round(float(q), 6) for q in (u.min(), np.median(u), u.max())])
json.dump(res, open(f"{OUT}/p531_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
