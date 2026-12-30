"""P-530: at least 15 different healthy files for the last 19 uploads (order of lane A, 28 Dec 14:20 ICT). CPU, about 60 minutes.

Many stacks and mixes from the same honest OOF columns: halves of the public bank by author, random halves of the members, other penalties, own models
without trees, without second-level models, a core of eight, mixes. Every stack is cross-fitted over the official folds, mixes have fixed weights.
Rules fixed before the run. Kind P uses public members, kind own does not. A file is healthy when its spread ratio is 0.85 to 1.05 and its sum of absolute weights is below 8.
Mixes with fixed weights have nothing to overfit and healthy members, their lower limit is 0.75 (the generative mixes of P-501 had 0.78 to 0.83).
It is eligible when its OOF AUC is at most 0.00006 below the best of its kind. Choice: by OOF, a file enters when its test correlation is below 0.9999
to every chosen file and to every uploaded file S-14 to S-20 that is at hand. When this gives fewer than 15, a second pass takes the limit 0.99995 and marks these.
The best of so many candidates is partly luck, so the order inside 0.00002 means nothing.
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
old = {}  # finished files, uploaded or in the store
for tag, name in dict(S14="p10_0.001", S15="p10_own_0.0001", S19="p11_own_0.0001", S20="p11_0.001", u2="p513_u2", u4="p513_u4", u6="p513_u6", x290="x290_g85_l15").items():
    d = pd.read_csv(one(name + "_oof.csv")).set_index("id").loc[ids]; old[tag] = (norm(d.p_yes.to_numpy(float)), z(column(one(name + "_test.csv"), "attrition", tids)))
for tag, name in dict(S16="m3_generative", S17="m2_all09_gpt01").items():  # no full OOF, only for the correlation
    old[tag] = (None, z(column(one(name + "_test.csv"), "attrition", tids)))
nown = len(OWN); PUB = list(range(nown, old_k)); OWNI = list(range(nown)) + [at["g2"], at["x270"]]; STR = [at[k] for k in ("x63", "x64", "g1", "g2", "g3", "g4", "nb")]; ALL = list(range(len(cols)))
SECOND = {j for j in OWNI if re.search("evidence", cols[j])}; GENER = [j for j in OWNI if re.search("gentf|gpt2|evidence", cols[j])]
CORE = [at[k] for k in ("x63", "x64", "g1", "g2", "x270", "x23_glmstart_nocounts_b5f10", "x26_cat_from_start_b5f10", "x28_mlp_from_start_b5f10")]
MIX = {q: (sum(v * O[:, at[k]] for k, v in g.items()), sum(v * T[:, at[k]] for k, v in g.items())) for q, g in dict(gen4=GEN4, gen7=GEN7).items()}
base = {"own": (O[:, OWNI].mean(1), T[:, OWNI].mean(1))}; base["P"] = base["own"]
cand = {}; res = dict(experiment="P-530", submitted=False, columns=len(cols), candidates={}, chosen=[]); t0 = time.time()


def ratio(so, st):
    a, at_ = base["own"]; s = float(so @ a / (a @ a)); return float((st - s * at_).std() / (so - s * a).std())


def put(tag, kind, p, st, rat, sum_abs=None):
    p, st = norm(p), z(st); cand[tag] = (kind, p, st)
    res["candidates"][tag] = dict(kind=kind, auc=round(auc(y, p), 6), folds=[round(auc(y[i], p[i]), 6) for i in IDX], ratio=round(rat, 4), sum_abs=sum_abs); print(tag, round(time.time() - t0), json.dumps(res["candidates"][tag]), flush=True)


def stack(idx, lam, scale=1.0, free=""):
    """Cross-fitted stack: OOF normal scores, test logit, in-sample logit, weights."""
    idx = sorted(set(idx)); sc = np.array([scale if j in STR else 1.0 for j in idx], np.float32); Z, Zt = O[:, idx] * sc, T[:, idx] * sc
    if free:
        Z, Zt = np.c_[Z, MIX[free][0]].astype(np.float32), np.c_[Zt, MIX[free][1]].astype(np.float32)
    n = int(bool(free)); w = fit(Z, y, lam, n); p = np.empty(len(y))
    for i in IDX:
        t = np.ones(len(y), bool); t[i] = False; q = fit(Z[t], y[t], lam, n); p[i] = z(Z[i] @ q[:-1])
    return p, Zt @ w[:-1], Z @ w[:-1], float(np.abs(w[:-1] * np.r_[sc, [1.0] * n]).sum())


def one_stack(tag, kind, idx, lam, scale=1.0, free=""):
    p, st, so, s = stack(idx, lam, scale, free); put(tag, kind, p, st, ratio(so, st), round(s, 2))


def subspace(tag, kind, pool, always, lam, free, n=8):
    """Mean of n stacks, each with a random half of the pool."""
    P, S, R, A = 0, 0, 0, []
    for q in range(n):
        half = np.random.RandomState(530 + q).permutation(pool)[:len(pool) // 2].tolist(); p, st, so, s = stack(half + always, lam, 1.0, free); k = so.std(); P, S, R = P + p, S + st / k, R + so / k; A.append(s)
        if q < 2:
            put(f"{tag}_{q}", kind, p, st, ratio(so, st), round(s, 2))
    put(tag, kind, P, S, ratio(R, S), round(max(A), 2))


def mix(tag, kind, parts):
    put(tag, kind, sum(v * a[0] for v, a in parts), sum(v * a[1] for v, a in parts), ratio(sum(v * a[0] for v, a in parts), sum(v * a[1] for v, a in parts)))


one_stack("o_x270", "own", OWNI, 1e-4); one_stack("o_free3", "own", OWNI, 1e-3, free="gen4"); one_stack("o_r3e4", "own", OWNI, 3e-4, 2.0)
one_stack("o_gen", "own", GENER, 1e-4); one_stack("o_gen_free", "own", GENER + [at["x270"]], 1e-3, free="gen4"); one_stack("o_nosecond", "own", [j for j in OWNI if j not in SECOND], 1e-4)
one_stack("o_core", "own", CORE, 1e-4); subspace("o_sub", "own", [j for j in OWNI if j not in CORE], CORE[:5], 1e-4, "")
C = lambda t: cand[t][1:]
g4 = (norm(MIX["gen4"][0]), z(MIX["gen4"][1])); g7 = (norm(MIX["gen7"][0]), z(MIX["gen7"][1]))
mix("o_mix_s14", "own", [(0.7, old["S19"]), (0.3, g4)]); mix("o_mix_half", "own", [(0.5, C("o_x270")), (0.5, old["x290"])]); mix("o_mix_sub", "own", [(0.5, C("o_sub")), (0.5, C("o_gen_free"))]); mix("o_mix_core", "own", [(0.5, C("o_core")), (0.5, old["S19"])])
put("X-290", "own", old["x290"][0], old["x290"][1], ratio(*old["x290"]))
for t in ("u2", "u4", "u6"):
    put("P-513-" + t, "P", old[t][0], old[t][1], ratio(*old[t]))
src = [cols[j].split("_")[0] for j in PUB if j < base_k]; order = [s for s, _ in collections.Counter(src).most_common()]; side = {s: (k % 4 in (1, 2)) for k, s in enumerate(order)}
bank = [j for j in PUB if j < base_k]; new = [j for j in PUB if j >= base_k]
for tag, v in (("t_authorsA", False), ("t_authorsB", True)):
    one_stack(tag, "P", OWNI + new + STR + [j for j, s in zip(bank, src) if side[s] == v], 1e-3, free="gen7")
subspace("t_sub", "P", [j for j in ALL if j not in STR], STR, 1e-3, "gen7", 6)
one_stack("t_r5e4", "P", ALL, 5e-4, free="gen7"); one_stack("t_x270", "P", ALL, 1e-3, 3.0); one_stack("t_bankonly", "P", bank + new + STR, 1e-3, free="gen7")
mix("t_mix_own", "P", [(0.75, old["u6"]), (0.25, C("o_x270"))]); mix("t_mix_gen", "P", [(0.8, old["u6"]), (0.2, g7)]); mix("t_mix_sub", "P", [(0.5, old["u6"]), (0.5, C("t_sub"))])
mix("t_mix_AB", "P", [(0.5, C("t_authorsA")), (0.5, C("t_authorsB"))]); mix("t_mix_gpt", "P", [(0.8, old["u6"]), (0.1, (O[:, at["g1"]], T[:, at["g1"]])), (0.1, (O[:, at["g2"]], T[:, at["g2"]]))]); mix("t_mix_bank_own", "P", [(0.7, C("t_bankonly")), (0.3, C("o_free3"))])
best = {k: max(r["auc"] for r in res["candidates"].values() if r["kind"] == k) for k in ("P", "own")}; res["best"] = best
for r in res["candidates"].values():
    r["healthy"] = bool((0.85 if r["sum_abs"] else 0.75) <= r["ratio"] <= 1.05 and (r["sum_abs"] or 0) < 8); r["eligible"] = bool(r["healthy"] and r["auc"] >= best[r["kind"]] - 0.00006)
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]); done = {k: v[1] for k, v in old.items() if k[0] == "S"}; chosen = []
for limit in (0.9999, 0.99995):
    for tag in sorted(cand, key=lambda t: -res["candidates"][t]["auc"]):
        if tag in [c["tag"] for c in chosen] or not res["candidates"][tag]["eligible"] or (limit > 0.9999 and len(chosen) >= 15):
            continue
        near = {**{k: corr(cand[tag][2], v) for k, v in done.items()}, **{c["tag"]: corr(cand[tag][2], cand[c["tag"]][2]) for c in chosen}}; q = max(near, key=near.get)
        if near[q] < limit:
            chosen.append(dict(tag=tag, limit=limit, nearest=q, corr_nearest=round(near[q], 6)))
chosen.sort(key=lambda c: -res["candidates"][c["tag"]]["auc"])
for n, c in enumerate(chosen, 1):
    kind, p, st = cand[c["tag"]]; f = f"{OUT}/p530_{c['tag'].replace('-', '')}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-p)))).to_csv(f + "_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st)))).to_csv(f + "_test.csv", index=False)
    c.update(rank=n, kind=kind, auc=res["candidates"][c["tag"]]["auc"], test=os.path.basename(f) + "_test.csv", sha256=hashlib.sha256(open(f + "_test.csv", "rb").read()).hexdigest(), corr_best_P=round(corr(st, cand["P-513-u6"][2]), 6), corr_S19=round(corr(st, done["S19"]), 6))
res["chosen"] = chosen; M = np.corrcoef(np.stack([cand[c["tag"]][2] for c in chosen])); res["chosen_corr_min_median_max"] = [round(float(v), 6) for v in (M.min(), np.median(M[np.triu_indices(len(M), 1)]), M[np.triu_indices(len(M), 1)].max())]
json.dump(res, open(f"{OUT}/p530_result.json", "w"), indent=1)
print("MODEL_RESULT=" + json.dumps(res), flush=True)
