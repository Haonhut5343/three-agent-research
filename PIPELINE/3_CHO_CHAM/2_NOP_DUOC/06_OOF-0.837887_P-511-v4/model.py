"""P-511: does the track P stack gain from the new members of P-501 or from another penalty? CPU, about 40 minutes.

Control v0 = recipe of P-10 all (own models + clean bank, ridge 0.001, normal scores in every fold), must give 0.837861.
v1 = v0 + ten new public members. v2, v3 = v1 with the strong generative columns times 2 and 4 (weaker ridge on them).
v4 = v1 + one unpenalised column, the fixed mix GEN6 of P-501 (ridge then shrinks to this mix, not to zero), ridge 0.001, 0.003, 0.01.
v5 = v4 at 0.003 with class-balanced rows. v6 = mean of the normal scores of v1, v2, v4 at 0.003.
Rule fixed before the run: a file counts when compare() against v0 says delta > 0, lower95 > 0 and 4 of 5 folds up, ratio 0.85 to 1.05, sum of weights below 8.
Seven looks at the same rows: a winner by less than 0.00002 is chance, then v6 is the file to keep.
"""
import glob, hashlib, json, os, re, sys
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
SHORT = dict(x63="x63_gentf_split", x64="x63_gentf_split_s2002", g1="x71_gpt2_fixed_order")
STRONG = set(SHORT.values()) | {"nb", "g3", "vedant26s_gpt2_fixed_order_llr"}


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
O, T = np.stack(O, 1), np.stack(T, 1); at = {n: j for j, n in enumerate(cols)}; at.update({k: at[v] for k, v in SHORT.items()}); at["g4"] = at["vedant26s_gpt2_fixed_order_llr"]
print("columns", len(cols), "of these from P-10", base_k, flush=True)
own = O[:, :len(OWN)].mean(1); ownt = T[:, :len(OWN)].mean(1); mix = sum(v * O[:, at[k]] for k, v in GEN6.items()); mixt = sum(v * T[:, at[k]] for k, v in GEN6.items())
res, keepz = dict(experiment="P-511", submitted=False, columns=len(cols), base_columns=base_k, variants={}), {}


def variant(tag, k, scale=1.0, lam=1e-3, free=False, balanced=False):
    sc = np.array([scale if n in STRONG else 1.0 for n in cols[:k]], np.float32); Z, Zt = O[:, :k] * sc, T[:, :k] * sc
    if free:
        Z, Zt = np.c_[Z, mix].astype(np.float32), np.c_[Zt, mixt].astype(np.float32)
    full = fit(Z, y, lam, int(free), balanced); p = np.empty(len(y))
    for i in IDX:
        t = np.ones(len(y), bool); t[i] = False; w = fit(Z[t], y[t], lam, int(free), balanced, full * 0 if balanced else None); p[i] = z(Z[i] @ w[:-1])
    finish(tag, p, Z @ full[:-1], Zt @ full[:-1], full[:-1] * np.r_[sc, [1.0] * int(free)])


def finish(tag, p, so, st, w=None):
    s = float(so @ own / (own @ own)); keepz[tag] = (p, z(st)); ref = keepz["v0"][0]
    r = dict(auc=round(auc(y, p), 6), minus_v0=compare(y, fold, p, ref), ratio=round(float((st - s * ownt).std() / (so - s * own).std()), 4), corr_test_v0=round(float(np.corrcoef(z(st), keepz["v0"][1])[0, 1]), 6))
    if w is not None:
        r.update(sum_abs=round(float(np.abs(w).sum()), 2), strong={n: round(float(w[at[n]]), 3) for n in ("x63", "x64", "g1", "g4", "nb", "g3", "halg") if at[n] < len(w)}, free=round(float(w[-1]), 3) if len(w) > len(cols) else None)
    path = f"{OUT}/p511_{tag}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(path + "_oof.csv", index=False)
    pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-z(st))))).to_csv(path + "_test.csv", index=False)
    r["sha256"] = hashlib.sha256(open(path + "_test.csv", "rb").read()).hexdigest(); res["variants"][tag] = r; print(tag, json.dumps(r), flush=True)
    json.dump(res, open(f"{OUT}/p511_result.json", "w"), indent=1)


K = len(cols)
variant("v0", base_k); variant("v1", K); variant("v2", K, 2.0); variant("v3", K, 4.0)
for l in (1e-3, 3e-3, 1e-2):
    variant(f"v4_{l:g}", K, lam=l, free=True)
variant("v5", K, lam=3e-3, free=True, balanced=True)
m = ["v1", "v2", "v4_0.003"]; p, st = sum(keepz[t][0] for t in m) / 3, sum(keepz[t][1] for t in m) / 3
finish("v6", p, p, st)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
