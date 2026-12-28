"""X-297 (lane B, order of lane A 28 December 16:50): what is the next GPU hour worth? CPU, no upload, nothing here is a candidate file.

GPT-2 readers: g1 = X-71, g2 = X-72 (same recipe, other order and seed), g4 = vedant26s, g3 = next2060 (public, other recipes, used only as an outside check).
law       mean AUC of averages of m equal readers, own GPT-2 (m 1, 2) and the four single small transformers of goodpjw2008 (m 1 to 4). Theory: A(m) = A(1) + c (1 - 1/m).
stack     own stack of P-11 (ridge, nested over the folds) WITHOUT GPT-2, then with every subset of g1 to g4. Theory for the best weights: gain(m) = B m / (m + rho).
          B and rho come from m = 1 and 2 of our own readers, then the gain of order 3, 4, 5 on m = 2 with 300 row bootstraps inside the folds. The public readers show whether
          the law holds at m = 3 and 4.
fold0     how well does the gain of one fold at weight 0.1 tell the gain of five folds?
order     residuals of a GPT-2 reader per column (main effect) and per pair, against the place of the columns in its text. A dependence would tell which order is better.
          The single networks of X-61, X-63, X-64 were never saved, only sums, so their orders cannot be compared.
"""
import glob, itertools, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
T0 = time.time()
OWN = ["lgb_raw_b5", "lgb_te_b5", "lgb_res_b5", "xgb_hist_te_b5", "cb_x10_te_b5", "X12_LinTE_b5", "x18_cat_from_glm_b5", "x23_glmstart_nocounts_b5f10", "x24_xgb_counts_b5", "x25_glmstart_12pairs_b5f10", "x26_cat_from_start_b5f10", "x27_linear_from_start_b5f10", "x28_mlp_from_start_b5f10", "x33_hierarchical_b5", "x35_tokens_from_start_b5", "x36_aode_glmstart_b5", "x38_tabm_ple", "x30_gentf", "x31_gentf_ft", "x34_gentf_order8", "x40_gentf_regularised", "x46_gentf_random", "x55_gentf_4seeds", "x50_field_evidence", "x51_mlp_evidence", "x53_evidence_poly2", "x56_mlp_evidence4_b5", "x57_gentf_delta", "x60_mlp_evidence2_b5", "x61_gentf_fixed_orders", "x63_gentf_split", "x67_mlp_evidence_split_b5", "x68_evidence_poly2_split", "x69_trees_evidence_split_b5", "x63_gentf_split_s2002", "x71_gpt2_fixed_order"]


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]; m, n = len(pos), len(neg); r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    (pa, na), (pb, nb) = placements(y, a), placements(y, b); d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    fd = [round(auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]), 6) for f in range(5)]; up = sum(x > 0 for x in fd)
    return dict(delta=round(d, 6), lower95=round(d - 1.96 * se, 6), upper95=round(d + 1.96 * se, 6), folds=fd, up=up, verdict="PASS" if d >= 1e-4 and d - 1.96 * se > 0 and up >= 4 else "no")


def z(p):
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def foldz(p, fold):
    o = np.empty(len(p))
    for f in range(5):
        o[fold == f] = z(p[fold == f])
    return o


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


def one(name, part=""):
    hits = sorted(h for h in glob.glob(f"{ROOT}/**/{name}", recursive=True) if part in h); assert hits, f"input missing: {part} {name}"
    return hits[0]


first = pd.read_csv(one("x63_gentf_split_oof.csv")).sort_values("id"); ids, y, fold = first.id.to_numpy(), first.y.to_numpy(), first.fold.to_numpy(); IDX = [np.flatnonzero(fold == f) for f in range(5)]
own = [n for n in OWN if "gpt2" not in n]; M = [foldz(pd.read_csv(one(n + "_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float), fold) for n in own]
g = dict(g1=pd.read_csv(one("x71_gpt2_fixed_order_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float), g2=pd.read_csv(one("x71_gpt2_fixed_order_s2002_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float),
         g3=column(one("gpt2_own_oof.csv", "oof-judge"), "gpt2_llr", ids), g4=column(one("gpt2_oof.parquet", "gpt2-fixed-order-oof"), "gpt2_llr", ids)); g = {k: foldz(v, fold) for k, v in g.items()}
e = {f"e{q}": foldz(column(one(f"gtf_e20_s{q}_oof.npy", "series-artifacts"), None, ids), fold) for q in (11, 12, 13, 14)}
A = lambda s: np.array([auc(y[i], s[i]) for i in IDX]); micro = lambda v: np.round(1e6 * np.asarray(v), 1).tolist()
res = dict(experiment="X-297", submitted=False, own_members_without_gpt2=len(own), single={k: [round(x, 6) for x in A(v)] + [round(float(A(v).mean()), 6)] for k, v in {**g, **e}.items()}); print(json.dumps(res), flush=True)

# law of averages
law = {}
for tag, D in dict(own_gpt2={k: g[k] for k in ("g1", "g2")}, four_gpt2=g, small_transformers=e).items():
    q = {m: np.mean([A(sum(D[k] for k in c)) for c in itertools.combinations(D, m)], 0) for m in range(1, len(D) + 1)}; c = 2 * (q[2] - q[1])
    law[tag] = dict(corr=round(float(np.mean([np.corrcoef(D[a], D[b])[0, 1] for a, b in itertools.combinations(D, 2)])), 5), auc={m: round(float(v.mean()), 6) for m, v in q.items()}, gain_1_to_2_by_fold=micro(q[2] - q[1]), c=round(1e6 * float(c.mean()), 1), law={m: round(1e6 * float(c.mean()) * (1 - 1 / m), 1) for m in range(1, 7)}, seen={m: round(1e6 * float((v - q[1]).mean()), 1) for m, v in q.items()}, limit=round(float((q[1] + c).mean()), 6))
res["law"] = law; print("law", json.dumps(law), round(time.time() - T0), flush=True)

# refitted own stack with every subset of readers
def stack(keys, lam=1e-4):
    Z = np.stack(M + [g[k] for k in keys], 1).astype(np.float32); s = np.empty(len(y)); w0 = None; W = []
    for f in range(5):
        t = fold != f; w0 = fit(Z[t], y[t].astype(float), lam, w=w0); s[~t] = Z[~t] @ w0[:-1] + w0[-1]; W.append(w0[len(M):-1] / w0[:-1].sum())
    return foldz(s, fold), np.mean(W, 0).round(3).tolist()


S, share = {}, {}
for m in range(5):
    for c in itertools.combinations(sorted(g), m):
        S["+".join(c) or "none"], share["+".join(c) or "none"] = stack(c)
base = A(S["none"]); p11 = foldz(pd.read_csv(one("p11_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(float), fold)
res["stack"] = {k: dict(auc=round(auc(y, v), 6), gain=round(1e6 * float((A(v) - base).mean()), 1), folds=micro(A(v) - base), share=share[k]) for k, v in S.items()}; res["stack_check"] = dict(p11_own=round(auc(y, p11), 6), corr=round(float(np.corrcoef(p11, S["g1+g2"])[0, 1]), 6)); print("stack", json.dumps(res["stack"]), json.dumps(res["stack_check"]), round(time.time() - T0), flush=True)


def waucs(preds, n):
    """Mean fold AUC of every prediction for n Poisson bootstraps of the rows, the same rows for all predictions. First row: all rows once."""
    out = np.zeros((n + 1, len(preds)))
    for f, i in enumerate(IDX):
        rng = np.random.RandomState(f); P = rng.poisson(1.0, (n + 1, len(i))).astype(np.float32); P[0] = 1; yy = y[i]
        for j, s in enumerate(preds):
            o = np.argsort(s[i], kind="stable"); yo = yy[o]
            for b in range(n + 1):
                w = P[b][o].astype(np.float64); neg = np.cumsum(w * (1 - yo)); pos = w * yo; out[b, j] += (pos * neg).sum() / (pos.sum() * neg[-1]) / 5
    return out


def predict(g1, g2):
    """B m / (m + rho) through the gains of one and two readers. Gain of order m on top of two."""
    q = g2 / g1; q = min(max(q, 1.0001), 1.9999); rho = 2 * (q - 1) / (2 - q); B = g1 * (1 + rho); G = lambda m: B * m / (m + rho); return dict(rho=rho, limit=B - G(2), **{f"order{m}": G(m) - G(m - 1) for m in (3, 4, 5)}, **{f"total{m}": G(m) - G(2) for m in (3, 4, 5)})


names = ["none", "g1", "g2", "g1+g2", "g1+g2+g3", "g1+g2+g4", "g1+g2+g3+g4"]; boot = waucs([S[n] for n in names], 300); d = boot - boot[:, :1]; pr = [predict(max((x[1] + x[2]) / 2, 1e-7), x[3]) for x in d]
res["prediction"] = {k: dict(value=round(1e6 * pr[0][k], 1) if k != "rho" else round(pr[0][k], 2), low10=round(1e6 * float(np.quantile([q[k] for q in pr[1:]], 0.1)), 1) if k != "rho" else None, high90=round(1e6 * float(np.quantile([q[k] for q in pr[1:]], 0.9)), 1) if k != "rho" else None) for k in pr[0]}
res["prediction_by_fold"] = [{k: round(v * (1 if k == "rho" else 1e6), 2) for k, v in predict(max(float((A(S["g1"]) + A(S["g2"]))[f] / 2 - base[f]), 1e-7), float(A(S["g1+g2"])[f] - base[f])).items()} for f in range(5)]
sd = lambda v: [round(1e6 * float(v[0]), 1), round(1e6 * float(np.quantile(v[1:], 0.1)), 1), round(1e6 * float(np.quantile(v[1:], 0.9)), 1)]
res["public_as_order3"] = dict(g3=sd(boot[:, 4] - boot[:, 3]), g4=sd(boot[:, 5] - boot[:, 3]), both=sd(boot[:, 6] - boot[:, 3])); res["order2_after_order1"] = dict(g2=sd(boot[:, 3] - boot[:, 1]), g1=sd(boot[:, 3] - boot[:, 2])); print("prediction", json.dumps(res["prediction"]), json.dumps(res["public_as_order3"]), json.dumps(res["order2_after_order1"]), round(time.time() - T0), flush=True)

# one fold as a sign for five
tab = []
for k in g:
    for rest in ([], [x for x in ("g1", "g2") if x != k]):
        b = S["+".join(rest) or "none"]; full = S["+".join(sorted(rest + [k]))]; row = dict(reader=k, on="+".join(rest) or "none", refit=round(1e6 * float((A(full) - A(b)).mean()), 1))
        for w in (0.1, 0.2):
            q = 1e6 * (A((1 - w) * b + w * g[k]) - A(b)); row[f"fixed{w}"] = q.round(1).tolist(); row[f"mean{w}"] = round(float(q.mean()), 1); row[f"sd_of_a_fold{w}"] = round(float(q.std(ddof=1)), 1)
        tab.append(row)
res["fold0"] = tab; print("fold0", json.dumps(tab), round(time.time() - T0), flush=True)

# order of the columns
comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr = pd.read_csv(comp + "/train.csv").set_index("id").loc[ids]; feats = [c for c in tr.columns if c != "attrition"]; k = len(feats); place = {}
res["place_check"] = {}
for r_, sd_, f_ in (("g1", 1, "x71_gpt2_fixed_order"), ("g2", 2, "x71_gpt2_fixed_order_s2002")):  # the trainer uses seed // 1000, version 1 of this kernel used the whole seed and had wrong places
    place[r_] = np.argsort(np.random.RandomState(100 + sd_).permutation(k)); E_ = np.load(one(f_ + "_fields.npz"))["oof"]; o_ = pd.read_csv(one(f_ + "_oof.csv")).id.to_numpy(); E_ = E_[np.argsort(o_)][fold == 0]; ins = []
    for j, c in enumerate(feats):  # the first column of the text is read without context: its evidence is a function of its value alone
        v_ = pd.Series(E_[:, j].astype(float)).groupby(tr[c].to_numpy()[fold == 0]); ins.append(float((E_[:, j] - v_.transform("mean").to_numpy()).std() / max(E_[:, j].std(), 1e-9)))
    first_ = int(np.argmin(ins)); res["place_check"][r_] = dict(first_by_seed=feats[int(np.argmin(place[r_]))], first_by_evidence=feats[first_], spread_inside_value=round(ins[first_], 5), second_smallest=round(sorted(ins)[1], 5)); print("place", json.dumps(res["place_check"][r_]), flush=True); assert place[r_][first_] == 0, "places do not fit the evidence"
hits = glob.glob(f"{ROOT}/**/gpt2_oof_by_field.parquet", recursive=True); res["vedant_files"] = [os.path.basename(p) for p in glob.glob(os.path.dirname(hits[0]) + "/*")] if hits else []
if hits:
    F = pd.read_parquet(hits[0]); res["vedant_field_columns"] = [str(c) for c in F.columns]; c = [str(q) for q in F.columns if str(q) in feats]
    if len(c) == k and c != feats:
        place["g4"] = np.array([c.index(q) for q in feats])
code = {}
for c in feats:
    x = tr[c]; x = np.floor(x.to_numpy(float) + 1e-6) if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x) else pd.factorize(x.astype(str), sort=True)[0]; u, i = np.unique(x, return_inverse=True)
    code[c] = i if len(u) <= 40 else np.searchsorted(np.quantile(x, np.linspace(0, 1, 21)[1:-1]), x, side="right")
C6 = {c: (code[c] * 6 // (code[c].max() + 1)) if code[c].max() > 7 else code[c] for c in feats}


def pooled(gr, r, v):
    a, b = np.bincount(gr, r), np.bincount(gr, v); o = b > 5; return float(((a[o] ** 2 / b[o]).sum() - o.sum()) / np.sqrt(2 * o.sum()))


rows, prs = [], []
for kk, pl in place.items():
    s, eta = g[kk], np.empty(len(y))
    for f in range(5):
        t = fold != f; sp = SplineTransformer(n_knots=12, degree=3, knots="quantile").fit(s[t][:, None]); m = LogisticRegression(C=100, max_iter=500).fit(sp.transform(s[t][:, None]), y[t]); eta[~t] = m.decision_function(sp.transform(s[~t][:, None]))
    p = 1 / (1 + np.exp(-eta)); r, v = y - p, p * (1 - p); rows += [(kk, c, int(pl[j]), pooled(code[c], r, v)) for j, c in enumerate(feats)]
    prs += [(kk, feats[a], feats[b], int(min(pl[a], pl[b])), int(max(pl[a], pl[b])), pooled(C6[feats[a]] * 32 + C6[feats[b]], r, v)) for a, b in itertools.combinations(range(k), 2)]
R = pd.DataFrame(rows, columns=["reader", "column", "place", "z"]); R["rel"] = R.z - R.groupby("column").z.transform("mean"); Q = pd.DataFrame(prs, columns=["reader", "a", "b", "early", "late", "z"]); Q["rel"] = Q.z - Q.groupby(["a", "b"]).z.transform("mean"); Q["gap"] = Q.late - Q.early
rho = lambda a, b: [round(float(x), 4) for x in spearmanr(a, b)]
res["order"] = dict(readers=list(place), main_effect_missed_against_place=rho(R.place, R.rel), strong_columns_only=rho(*[R[R.column.isin(["burnout_score", "overtime_hours_per_week", "manager_support_score", "engagement_score", "work_life_balance_score", "salary_hike_pct", "work_mode", "years_since_promotion", "performance_rating", "perceived_ai_job_risk"])][c] for c in ("place", "rel")]),
                    pairs_missed_against=dict(early=rho(Q.early, Q.rel), late=rho(Q.late, Q.rel), gap=rho(Q.gap, Q.rel)), mean_z={kk: [round(float(R[R.reader == kk].z.mean()), 2), round(float(Q[Q.reader == kk].z.mean()), 2)] for kk in place},
                    worst_main=R.sort_values("z", ascending=False).head(14)[["reader", "column", "place", "z"]].round(2).values.tolist(), worst_pairs=Q.sort_values("z", ascending=False).head(14)[["reader", "a", "b", "early", "late", "z"]].round(2).values.tolist(), g1_against_g2=compare(y, fold, g["g1"], g["g2"]))
res["minutes"] = round((time.time() - T0) / 60, 1); json.dump(res, open(f"{OUT}/x297_result.json", "w"), indent=1); print("order", json.dumps(res["order"]), "DONE", res["minutes"], flush=True)
