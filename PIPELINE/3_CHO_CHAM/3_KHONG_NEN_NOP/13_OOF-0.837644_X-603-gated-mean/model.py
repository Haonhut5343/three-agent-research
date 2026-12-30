"""X-603. The best mix of model families is not the same everywhere. A second step keeps the best stack as a fixed base and learns, with a strong penalty, in which groups of employees (job, work mode, age, income, ...) one family deserves more or less weight.

All members of the best public stack (P-513-u6), cross-fitted over the official folds, compared with that stack. CPU, no GPU, no internet."""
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

RUN_ID = "X-603"; HYPOTHESIS = "The best mix of model families is not the same everywhere. A second step keeps the best stack as a fixed base and learns, with a strong penalty, in which groups of employees (job, work mode, age, income, ...) one family deserves more or less weight."

# ---- common part of X-601 to X-604: base file = P-513-u6 (S), every new file is measured against it on all five folds ----
import concurrent.futures as cf
t00 = time.time()
base = pd.read_csv(one("p513_u6_oof.csv")).set_index("id").loc[ids]; S = norm(base.p_yes.to_numpy(float)); St = z(column(one("p513_u6_test.csv"), "attrition", tids))
own11 = pd.read_csv(one("p11_own_0.0001_oof.csv")).set_index("id").loc[ids]; W = norm(own11.p_yes.to_numpy(float)); Wt = z(column(one("p11_own_0.0001_test.csv"), "attrition", tids))
nown = len(OWN); res = dict(experiment=RUN_ID, submitted=False, hypothesis=HYPOTHESIS, base=dict(u6=round(auc(y, S), 6), own=round(auc(y, W), 6)), files=[]); saved = {}


def save(tag, so, st, b="u6", note=""):
    """so, st = normal scores of a finished file. Written with OOF, test file and an honest comparison."""
    ref = S if b == "u6" else W; so, st = norm(so), z(st); c = compare(y, fold, so, ref); n = f"{RUN_ID.lower().replace('-', '')}_{tag}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=1 / (1 + np.exp(-so)))).to_csv(f"{OUT}/{n}_oof.csv", index=False); pd.DataFrame(dict(id=tids, attrition=1 / (1 + np.exp(-st)))).to_csv(f"{OUT}/{n}_test.csv", index=False)
    r = dict(tag=tag, test=f"{n}_test.csv", oof=f"{n}_oof.csv", oof_auc=round(auc(y, so), 6), base=b, comparison=c, corr_test_u6=round(float(np.corrcoef(st, St)[0, 1]), 6), corr_test_own=round(float(np.corrcoef(st, Wt)[0, 1]), 6), note=note,
             sha256=hashlib.sha256(open(f"{OUT}/{n}_test.csv", "rb").read()).hexdigest())
    res["files"].append(r); saved[tag] = (so, st); json.dump(res, open(f"{OUT}/{RUN_ID.lower().replace('-', '')}_result.json", "w"), indent=1); print("FILE", json.dumps(r), round((time.time() - t00) / 60, 1), "min", flush=True)


OUTER = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(5)]

import lightgbm as lgb
FAM = dict(gpt=[at[k] for k in ("g1", "g2", "g3", "g4")], split=[at[k] for k in ("x63", "x64", "nb")], gtfbig=[at[k] for k in ("b21", "b22", "e11", "e12", "e13", "e14")],
           trees=[j for j in range(nown) if not re.search("gentf|gpt2|mlp|tabm|tokens|evidence", cols[j])], nets=[j for j in range(nown) if re.search("mlp_from|tabm|tokens", cols[j])], bayes=[at["x270"]], public=list(range(nown, base_k)))
folder = os.path.dirname(one("train.csv", "playground-series-s6e12")); raw = pd.read_csv(folder + "/train.csv").set_index("id").loc[ids]; rawt = pd.read_csv(folder + "/test.csv").set_index("id").loc[tids]
feats = [c for c in raw.columns if c != "attrition"]; assert ((raw.attrition == "Yes").to_numpy(int) == y).all()
D = np.stack([norm(O[:, v].mean(1)) - S for v in FAM.values()], 1); Dt = np.stack([z(T[:, v].mean(1)) - St for v in FAM.values()], 1); sd = D.std(0); D, Dt = (D / sd).astype(np.float32), (Dt / sd).astype(np.float32); print("families", list(FAM), "sd of the difference", sd.round(3), flush=True)


def groups():
    """One column per group: every category, numbers in up to eight equal parts, the base score in ten parts."""
    G, Gt, names = [], [], []
    for c in feats:
        a, b = raw[c], rawt[c]
        if a.dtype.kind in "if" and a.nunique() > 8:
            e = np.unique(np.quantile(a, np.linspace(0, 1, 9)[1:-1])); a, b = np.searchsorted(e, a), np.searchsorted(e, b)
        a, b = pd.Series(np.asarray(a)).astype(str).to_numpy(), pd.Series(np.asarray(b)).astype(str).to_numpy()
        for v in np.unique(a):
            G.append(a == v); Gt.append(b == v); names.append(f"{c}={v}")
    e = ndtri(np.linspace(0, 1, 11)[1:-1])
    for q in range(10):
        G.append(np.searchsorted(e, S) == q); Gt.append(np.searchsorted(e, St) == q); names.append(f"score part {q}")
    return np.stack(G, 1).astype(np.float32), np.stack(Gt, 1).astype(np.float32), names


def offset_fit(Z, lab, off, lam):
    """Logistic model with a fixed offset a + b * base, ridge on all other columns. Newton steps."""
    n, k = Z.shape; A = np.hstack([Z, off[:, None].astype(np.float32), np.ones((n, 1), np.float32)]); pen = np.full(k + 2, lam); pen[k:] = 0; w = np.zeros(k + 2); w[k] = 1.3; w[k + 1] = np.log(lab.mean() / (1 - lab.mean()))
    for _ in range(8):
        p = 1 / (1 + np.exp(-(A @ w.astype(np.float32)).astype(float))); s = p * (1 - p); B = A * np.sqrt(s)[:, None].astype(np.float32)
        d = np.linalg.solve((B.T @ B).astype(float) / n + np.diag(pen + 1e-9), (A.T @ (p - lab).astype(np.float32)).astype(float) / n + pen * w); w -= d
        if np.abs(d).max() < 1e-4:
            break
    return w


G, Gt, gname = groups(); q = G.mean(0); Gc, Gtc = G - q, Gt - q
X1 = np.hstack([D] + [Gc * D[:, [j]] for j in range(D.shape[1])]); X1t = np.hstack([Dt] + [Gtc * Dt[:, [j]] for j in range(D.shape[1])]); label = list(FAM) + [f"{f} | {g}" for f in FAM for g in gname]
print("columns", X1.shape, round((time.time() - t00) / 60, 1), "min", flush=True); fold_auc = {}
for lam in (0.03, 0.01, 0.003, 0.001):
    so = np.zeros(len(y))
    for tr, va in OUTER:
        w = offset_fit(X1[tr], y[tr].astype(float), S[tr], lam); so[va] = X1[va] @ w[:-2] + w[-2] * S[va]
    w = offset_fit(X1, y.astype(float), S, lam); top = np.argsort(-np.abs(w[:-2]))[:12]
    save(f"gated_l{lam}", so, X1t @ w[:-2] + w[-2] * St, "u6", "largest shifts: " + ", ".join(f"{label[j]} {w[j]:+.3f}" for j in top))
save("gated_mean", sum(norm(saved[f"gated_l{l}"][0]) for l in (0.03, 0.01, 0.003, 0.001)), sum(saved[f"gated_l{l}"][1] for l in (0.03, 0.01, 0.003, 0.001)), "u6", "mean of the four penalties")
