"""Harvest of lane E: joins every new reader that has all five folds and builds the next stacks. CPU, 30 to 40 minutes. Slug x54n-s6e12, prefix RUN.

Sources: the private data sets s6e12-<kernel>-s<seed>-fold<f> (npz: pva, pte, key, perhaps fva, fte), the members of P-513, x270, x504, p11.
1. Folds are grouped by model name and seed. Five folds with the same code hash, split digest and test length: joined, test = mean of the five. Fewer: only their gain is reported.
2. Check of a joined reader: raw score spread test/OOF 0.95 to 1.03, otherwise it stays out of the stacks and this is printed.
3. Kind own: h_own = P-11 own plus the new readers, ridge 0.0001. h_core = X-63, X-64, X-71, X-72, X-270, X-23, X-26, X-28 plus the new readers, ridge 0.0001.
   h_gen = no fit: 0.6 mean of X-63 and X-64, 0.4 mean of all own GPT readers.
   Kind P: h_u2 = all columns of P-513 plus the new readers, readers and transformers times 2. h_u4 = the same with one free column (0.2 each X-63, X-64, gentf_fixed_bag4, 0.4 shared by all GPT readers).
   h_u6 = mean of h_u2 and h_u4.
Rule fixed before any run: h_own is the new best own file when compare() against P-11 own says delta > 0, lower95 > 0, 4 of 5 folds up, h_u6 the new best track P file by the same rule against P-513-u6.
Spread ratio 0.85 to 1.05 (0.75 for h_gen), sum of absolute weights below 8. From the second harvest on the comparison is with the best file so far (BEST below).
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
RUN = "p540"  # EXEC/kernels/x540_make.py writes p541, p542 ... here
READERS = r"^x(36|4\d)\d_"  # families trained on Colab, saved fold by fold: x360 to x369, x400 to x499, not the old x40 and x46
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"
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


def join_folds():
    groups, rep, new = {}, {}, []
    for h in sorted(glob.glob(f"{ROOT}/**/*_fold*_bag0.npz", recursive=True)):
        m = re.fullmatch(r"(.+)_s(\d+)_fold(\d)_bag0\.npz", os.path.basename(h))
        if m and re.search(READERS, m[1]):
            groups.setdefault((m[1], int(m[2])), {})[int(m[3])] = h
    base = {k: norm(pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float)) for k, n in BEST.items()}
    for (name, seed), hs in groups.items():
        Z = {f: np.load(h) for f, h in hs.items()}; keys = {str(q["key"]) for q in Z.values()}; tag = f"{name}_s{seed}"
        assert len(keys) == 1 and (list(keys)[0].startswith(DIGEST) or "TOY" in os.environ), (tag, keys)
        assert all(len(q["pva"]) == len(IDX[f]) and len(q["pte"]) == len(tids) and np.isfinite(q["pva"]).all() and np.isfinite(q["pte"]).all() for f, q in Z.items()), tag
        r = dict(folds={f: round(auc(y[IDX[f]], q["pva"]), 6) for f, q in sorted(Z.items())}, gain={})
        for k, v in base.items():
            for w in (0.05, 0.1, 0.2, 0.3):
                g = [auc(y[IDX[f]], (1 - w) * v[IDX[f]] + w * z(q["pva"])) - auc(y[IDX[f]], v[IDX[f]]) for f, q in Z.items()]; r["gain"][f"{k}_{w}"] = [round(float(np.mean(g)), 6), sum(x > 0 for x in g)]
        rep[tag] = r
        if len(Z) == 5:
            o, t = np.empty(len(y)), np.mean([q["pte"] for q in Z.values()], 0)
            for f, q in Z.items():
                o[IDX[f]] = q["pva"]
            lg = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))); r["auc"] = round(auc(y, o), 6)
            r["sd_ratio"] = round(float(lg(t).std() / np.mean([lg(o[i]).std() for i in IDX])), 4); r["used"] = bool(0.95 <= r["sd_ratio"] <= 1.03)
            pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=o)).to_csv(f"{OUT}/{tag}_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=t)).to_csv(f"{OUT}/{tag}_test.csv", index=False)
            if all("fva" in q for q in Z.values()):  # evidence per column for lane B
                E = np.empty((len(y), Z[0]["fva"].shape[1]), np.float32)
                for f, q in Z.items():
                    E[IDX[f]] = q["fva"]
                np.savez(f"{OUT}/{tag}_fields.npz", oof=E, test=np.mean([q["fte"] for q in Z.values()], 0).astype(np.float32), digest=DIGEST)
            if r["used"]:
                add(tag, o, t); new.append(tag)
        print(tag, json.dumps(r), flush=True)
    return new, dict(experiment=RUN, submitted=False, readers=rep, new=new)


BEST = dict(own="p11_own_0.0001", P="p513_u6")  # best files so far, update after every harvest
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
NEW, res = join_folds()
O, T = np.stack(O, 1), np.stack(T, 1); at = {n: j for j, n in enumerate(cols)}; at.update({k: at[v] for k, v in SHORT.items()}); at["g4"] = at["vedant26s_gpt2_fixed_order_llr"]
print("columns", len(cols), "of these from P-10", base_k, flush=True)
nown, x270 = len(OWN), at["x270"]; g2 = at["g2"]; new = [at[n] for n in NEW]; own_gpt = [at["g1"], g2] + new; gpt = own_gpt + [at["g3"], at["g4"]]
res["corr_new"] = {n: {k: round(float(np.corrcoef(O[:, at[n]], O[:, at[k]])[0, 1]), 5) for k in ["x63", "g1", "g2", "g4"] + NEW if k != n} for n in NEW}
own, ownt = O[:, :nown].mean(1), T[:, :nown].mean(1); t0 = time.time(); keepz = {}; res["files"] = {}
for k, n in BEST.items():
    keepz[k] = (norm(pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float)), z(column(one(n + "_test.csv"), "attrition", tids)))
CORE = [at[k] for k in ("x63", "x64", "g1", "g2", "x270", "x23_glmstart_nocounts_b5f10", "x26_cat_from_start_b5f10", "x28_mlp_from_start_b5f10")]
STR = [at[k] for k in ("x63", "x64", "nb")] + gpt; P0 = [j for j in range(len(cols)) if j != x270]
free = (0.2 * O[:, [at["x63"], at["x64"], at["nb"]]].sum(1) + 0.4 * O[:, gpt].mean(1), 0.2 * T[:, [at["x63"], at["x64"], at["nb"]]].sum(1) + 0.4 * T[:, gpt].mean(1))


def put(tag, kind, p, st, so, weights=None):
    s = float(so @ own / (own @ own)); p, st1 = norm(p), z(st); keepz[tag] = (p, st1)
    r = dict(kind=kind, auc=round(auc(y, p), 6), minus_best=compare(y, fold, p, keepz[kind][0]), ratio=round(float((st - s * ownt).std() / (so - s * own).std()), 4), corr_best_test=round(float(np.corrcoef(st1, keepz[kind][1])[0, 1]), 6), sum_abs=None if weights is None else round(float(sum(abs(v) for v in weights.values())), 2))
    low = 0.75 if weights is None and tag == "h_gen" else 0.85; q = r["minus_best"]
    r["healthy"] = bool(low <= r["ratio"] <= 1.05 and (r["sum_abs"] or 0) < 8); r["passed"] = bool(r["healthy"] and q["delta"] > 0 and q["lower95"] > 0 and q["folds_up"] >= 4)
    if weights is not None:
        r["reader_weights"] = {cols[j]: round(weights[j], 3) for j in STR if j in weights}
    path = f"{OUT}/{RUN}_{tag}"; pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(path + "_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st1)))).to_csv(path + "_test.csv", index=False)
    r["sha256"] = hashlib.sha256(open(path + "_test.csv", "rb").read()).hexdigest(); res["files"][tag] = r; print(tag, round(time.time() - t0), json.dumps(r), flush=True)
    json.dump(res, open(f"{OUT}/{RUN}_result.json", "w"), indent=1)


def stack(tag, kind, idx, lam, scale=1.0, col=None):
    idx = sorted(set(idx)); sc = np.array([scale if j in STR else 1.0 for j in idx], np.float32); Z, Zt = O[:, idx] * sc, T[:, idx] * sc; n = int(col is not None)
    if n:
        Z, Zt = np.c_[Z, col[0]].astype(np.float32), np.c_[Zt, col[1]].astype(np.float32)
    w = fit(Z, y, lam, n); p = np.empty(len(y)); ww = {j: float(v) for j, v in zip(idx, w[:len(idx)] * sc)}
    if n:
        ww["free"] = float(w[len(idx)])
    for i in IDX:
        t = np.ones(len(y), bool); t[i] = False; q = fit(Z[t], y[t], lam, n); p[i] = z(Z[i] @ q[:-1])
    put(tag, kind, p, Zt @ w[:-1], Z @ w[:-1], ww)


json.dump(res, open(f"{OUT}/{RUN}_result.json", "w"), indent=1)
if NEW:
    g = lambda M: 0.3 * M[:, at["x63"]] + 0.3 * M[:, at["x64"]] + 0.4 * M[:, own_gpt].mean(1)
    put("h_gen", "own", g(O), g(T), g(O))
    stack("h_own", "own", list(range(nown)) + [g2] + new, 1e-4); stack("h_core", "own", CORE + new, 1e-4)
    stack("h_u2", "P", P0, 1e-3, 2.0); stack("h_u4", "P", P0, 1e-3, 1.0, free)
    p, st = keepz["h_u2"][0] + keepz["h_u4"][0], keepz["h_u2"][1] + keepz["h_u4"][1]; put("h_u6", "P", p, st, p)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
