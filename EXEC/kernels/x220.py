"""X-220 (lane B, B2 and B3): what does P-10 own still miss, and what do the 5000 original rows say? CPU, aggregates only, no model for upload.

1. Original table: columns, class rate, logistic model, what a model of it says about the competition rows.
2. Residual scan: r = y - p of P-10 own out-of-fold. For a grouping of the rows, chi2 = sum over groups (sum r)^2 / sum p (1 - p), z = (chi2 - df) / sqrt(2 df).
   Under a complete model z is near 0. (chi2 - df) / 2 is about the log-likelihood that a free offset per group would add on new rows. All groupings are label-free.
3. Traces of the generator: values absent from the original, matches with the nearest original rows, repeated rows, order of the ids.
"""
import glob, itertools, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
T0 = time.time(); RES = dict(experiment="X-220", submitted=False)


def one(p):
    h = sorted(glob.glob(f"{ROOT}/**/{p}", recursive=True)); assert h, p
    return h[0]


def auc(y, s):
    r = rankdata(s); m = y.sum(); return float((r[y == 1].sum() - m * (m + 1) / 2) / m / (len(y) - m))


def say(k, v):
    RES[k] = v; print(k, json.dumps(v), round(time.time() - T0), flush=True)


comp = os.path.dirname(one("playground-series-s6e12/train.csv"))
tr, te, og = pd.read_csv(comp + "/train.csv"), pd.read_csv(comp + "/test.csv"), pd.read_csv(one("employee_attrition_hr_2026.csv"))
feats = [c for c in tr.columns if c not in ("id", "attrition")]
p = pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[tr.id]; y, p, fold = p.y.to_numpy(), np.clip(p.p_yes.to_numpy(), 1e-6, 1 - 1e-6), p.fold.to_numpy()
assert (y == (tr.attrition == "Yes")).all()
yo = og.attrition.astype(str).isin(["Yes", "1", "True"]).to_numpy(int)
say("original", dict(rows=len(og), yes=round(float(yo.mean()), 4), extra_columns=[c for c in og.columns if c not in feats and c != "attrition"], missing=[c for c in feats if c not in og.columns], nan=int(og.isna().sum().sum())))
r, v = y - p, p * (1 - p)
say("p10_own", dict(auc=round(auc(y, p), 6), logloss=round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 6), mean_residual=round(float(r.mean()), 6)))


def scan(g, need=200):
    """Groups with fewer than need expected units of variance are joined."""
    u, g = np.unique(g, return_inverse=True); a, b = np.bincount(g, r), np.bincount(g, v); small = b < need * 0.1
    if small.any():
        a, b = np.r_[a[~small], a[small].sum()], np.r_[b[~small], b[small].sum()]
    ok = b > 0; c, d = float((a[ok] ** 2 / b[ok]).sum()), int(ok.sum()) - 1
    return dict(z=round((c - d) / max(1, 2 * d) ** 0.5, 2), chi2=round(c, 1), df=d, gain=round((c - d) / 2, 1))


A, O, T, num = {}, {}, {}, []
for c in feats:
    if pd.api.types.is_numeric_dtype(tr[c]) and not pd.api.types.is_bool_dtype(tr[c]):
        num.append(c); A[c], T[c], O[c] = tr[c].to_numpy(float), te[c].to_numpy(float), pd.to_numeric(og[c], errors="coerce").to_numpy(float)
    else:
        lv = {q: i for i, q in enumerate(sorted(tr[c].astype(str).unique()))}; A[c], T[c], O[c] = tr[c].astype(str).map(lv).to_numpy(float), te[c].astype(str).map(lv).fillna(-1).to_numpy(float), og[c].astype(str).map(lv).fillna(-1).to_numpy(float)
info = {}
for c in feats:
    seen = np.isin(np.round(A[c], 4), np.round(O[c], 4)); uo = np.unique(O[c]); s = np.unique(A[c])
    info[c] = dict(kind="num" if c in num else "cat", levels=len(s), levels_orig=len(uo), min_max=[float(s[0]), float(s[-1])], min_max_orig=[float(np.nanmin(O[c])), float(np.nanmax(O[c]))], absent=round(float(1 - seen.mean()), 4), rate_absent=round(float(y[~seen].mean()), 4) if (~seen).any() else None,
                   decimals_orig=int(max((len(q.split(".")[1]) if "." in q else 0) for q in og[c].astype(str))) if c in num else 0, mean=round(float(A[c].mean()), 3), mean_orig=round(float(np.nanmean(O[c])), 3), sd=round(float(A[c].std()), 3), sd_orig=round(float(np.nanstd(O[c])), 3), auc=round(auc(y, A[c]), 4), auc_orig=round(auc(yo, np.nan_to_num(O[c])), 4))
    print("COLUMN", c, json.dumps(info[c]), flush=True)
RES["columns"] = info

# --- original label: is it a written formula?
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
cat = [c for c in feats if c not in num]
def design(D, mu, sd):
    return np.hstack([np.stack([(np.nan_to_num(D[c]) - mu[c]) / sd[c] for c in num], 1)] + [np.stack([(D[c] == q).astype(float) for q in range(int(max(A[c].max(), 1)) + 1)], 1) for c in cat])
mu, sd = {c: np.nanmean(O[c]) for c in num}, {c: np.nanstd(O[c]) + 1e-9 for c in num}
Xo, Xc = design(O, mu, sd), design(A, mu, sd); names = num + [f"{c}={q}" for c in cat for q in range(int(max(A[c].max(), 1)) + 1)]
cv = StratifiedKFold(10, shuffle=True, random_state=1); out = {}
for C in (0.01, 0.1, 1.0):
    out[f"logit C={C}"] = round(auc(yo, cross_val_predict(LogisticRegression(C=C, max_iter=2000), Xo, yo, cv=cv, method="predict_proba")[:, 1]), 4)
Ro = np.stack([np.nan_to_num(O[c]) for c in feats], 1); Rc = np.stack([A[c] for c in feats], 1)
gb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.04, max_leaf_nodes=6, l2_regularization=5, random_state=0)
out["boosting"] = round(auc(yo, cross_val_predict(gb, Ro, yo, cv=cv, method="predict_proba")[:, 1]), 4)
lm = LogisticRegression(C=0.1, max_iter=2000).fit(Xo, yo); so, sg = lm.decision_function(Xc), gb.fit(Ro, yo).decision_function(Rc)
out["logit_on_competition"] = round(auc(y, so), 5); out["boosting_on_competition"] = round(auc(y, sg), 5); say("original_models_cv", out)
lc = LogisticRegression(C=1.0, max_iter=500).fit(Xc[::5], y[::5])
say("coefficients_orig_vs_competition", {n: [round(float(a), 3), round(float(b), 3)] for n, a, b in zip(names, lm.coef_[0], lc.coef_[0])})

# --- residual scan
def q20(x, k=20):
    u = np.unique(x); return np.searchsorted(u, x) if len(u) <= k else np.searchsorted(np.unique(np.quantile(x, np.linspace(0, 1, k + 1)[1:-1])), x, side="right")
S = {}
S["fold"] = scan(fold); S["score_100"] = scan(q20(p, 100)); S["score_100 x fold"] = scan(q20(p, 100) * 5 + fold)
for c in feats:
    S["exact " + c] = scan(np.searchsorted(np.unique(A[c]), A[c]))
    if c in num:
        a10 = np.round(A[c] * 10).astype(np.int64)
        if (a10 % 10).any():
            S["decimal " + c] = scan(a10 % 10); S["integer " + c] = scan(a10 // 10)
        elif len(np.unique(A[c])) > 1000:
            for m in (10, 100, 1000):
                S[f"mod{m} " + c] = scan(a10 // 10 % m)
S["original logit"] = scan(q20(so, 50)); S["original boosting"] = scan(q20(sg, 50))
S["original logit x score"] = scan(q20(so, 20) * 20 + q20(p, 20)); S["original boosting x score"] = scan(q20(sg, 20) * 20 + q20(p, 20))
ids = tr.id.to_numpy(); S["id block 1000"] = scan(ids // 1000); S["id block 100"] = scan(ids // 100); S["id block 10"] = scan(ids // 10)
for m in (2, 3, 5, 7, 10, 16, 32, 64, 100, 128, 256, 1000, 1024):
    S[f"id mod {m}"] = scan(ids % m)
lagz = {k: round(float((r[k:] * r[:-k]).sum() / np.sqrt((v[k:] * v[:-k]).sum())), 2) for k in (1, 2, 3, 4, 5, 8, 10, 16, 32, 64, 100)}; say("residual_autocorrelation_z", lagz)
absent = {c: ~np.isin(np.round(A[c], 4), np.round(O[c], 4)) for c in num}; na = sum(absent.values()); S["number of values absent from original"] = scan(na)
for c in num:
    if absent[c].any() and not absent[c].all():
        S["absent " + c] = scan(absent[c].astype(int))
    u, n = np.unique(np.r_[A[c], T[c]], return_counts=True); S["count " + c] = scan(q20(n[np.searchsorted(u, A[c])], 30))
    u, n = np.unique(O[c], return_counts=True); i = np.clip(np.searchsorted(u, A[c]), 0, len(u) - 1); S["count in original " + c] = scan(np.where(u[i] == A[c], np.minimum(n[i], 30), 0))
print("SINGLE", json.dumps(dict(sorted(S.items(), key=lambda q: -q[1]["z"]))), round(time.time() - T0), flush=True)
RES["single_top"] = dict(sorted(S.items(), key=lambda q: -q[1]["z"])[:40]); RES["single_z_mean"] = round(float(np.mean([q["z"] for q in S.values()])), 2)
Q = {c: q20(A[c], 20) for c in feats}; P2 = {}
for a, b in itertools.combinations(feats, 2):
    P2[f"{a} x {b}"] = scan(Q[a] * 64 + Q[b])
zs = np.array([q["z"] for q in P2.values()]); say("pairs", dict(count=len(zs), mean_z=round(float(zs.mean()), 3), sd_z=round(float(zs.std()), 3), top=dict(sorted(P2.items(), key=lambda q: -q[1]["z"])[:25])))
K = {c: q20(A[c], 6) for c in feats}; P3 = {}
for a, b, c in itertools.combinations(feats, 3):
    P3[f"{a} x {b} x {c}"] = scan(K[a] * 64 + K[b] * 8 + K[c])
zs = np.array([q["z"] for q in P3.values()]); say("triples", dict(count=len(zs), mean_z=round(float(zs.mean()), 3), sd_z=round(float(zs.std()), 3), top=dict(sorted(P3.items(), key=lambda q: -q[1]["z"])[:25])))

# --- exact relations between columns: differences, equalities, order
N = {}
for a, b in itertools.combinations(num, 2):
    s = np.sign(A[a] - A[b]).astype(int) + 1
    if min(np.bincount(s, minlength=3)[[0, 2]]) > 500:
        N[f"sign {a} - {b}"] = scan(s); N[f"floor {a} - {b}"] = scan(np.clip(np.floor(A[a]) - np.floor(A[b]), -25, 25)); N[f"equal {a} {b}"] = scan((A[a] == A[b]).astype(int))
say("relations_top", dict(sorted(N.items(), key=lambda q: -q[1]["z"])[:25]))

# --- repeated rows and neighbours among the original rows
R = np.stack([np.searchsorted(np.unique(np.r_[A[c], T[c], O[c]]), A[c]) for c in feats], 1).astype(np.int32); RO = np.stack([np.searchsorted(np.unique(np.r_[A[c], T[c], O[c]]), O[c]) for c in feats], 1).astype(np.int32)
u = np.unique(R, axis=0); say("exact_repeats_in_train", int(len(R) - len(u)))
rs = np.random.RandomState(0); m = min(40000, len(R)); i = np.sort(rs.choice(len(R), m, replace=False)); X = R[i]; W = np.stack([rs.permutation(X[:, j]) for j in range(X.shape[1])], 1)
def matches(X):
    """Best number of equal columns with one original row, class rate of the best rows."""
    n, lab = np.empty(len(X)), np.empty(len(X))
    for s in range(0, len(X), 500):
        q = np.zeros((min(500, len(X) - s), len(RO)), np.int8)
        for j in range(X.shape[1]):
            q += X[s:s + 500, j, None] == RO[None, :, j]
        b = q.max(1); n[s:s + 500] = b; h = q == b[:, None]; lab[s:s + 500] = (h * yo).sum(1) / h.sum(1)
    return n, lab
n1, l1 = matches(X); n0, _ = matches(W); r0, v0 = r[i], v[i]
zz = lambda x: round(float((r0 * (x - (x * v0).sum() / v0.sum())).sum() / np.sqrt((v0 * (x - (x * v0).sum() / v0.sum()) ** 2).sum())), 2)
say("nearest_original", dict(rows=m, best_matches=np.bincount(n1.astype(int)).tolist(), best_matches_shuffled=np.bincount(n0.astype(int)).tolist(), auc_label_of_nearest=round(auc(y[i], l1), 4), residual_z_label=zz(l1), residual_z_matches=zz(n1)))
Zs = {c: (np.nanstd(O[c]) + 1e-9) for c in num}; F = lambda D, ix: np.stack([np.nan_to_num(D[c][ix]) / Zs[c] for c in num] + [2.0 * (D[c][ix] == q) for c in cat for q in range(int(A[c].max()) + 1)], 1).astype(np.float32)
Go, Gc = F(O, slice(None)), F(A, i); nd, nl = [], []
for s in range(0, m, 2000):
    d = (Gc[s:s + 2000] ** 2).sum(1)[:, None] + (Go ** 2).sum(1)[None] - 2 * Gc[s:s + 2000] @ Go.T; k = np.argpartition(d, 25, 1)[:, :25]; nd.append(d.min(1)); nl.append(yo[k].mean(1))
nd, nl = np.concatenate(nd), np.concatenate(nl); say("distance_to_original", dict(auc_knn25_label=round(auc(y[i], nl), 4), residual_z_knn=zz(nl), residual_z_distance=zz(nd), distance_quantiles=np.round(np.quantile(nd, [0.01, 0.1, 0.5, 0.9]), 2).tolist()))
RES["minutes"] = round((time.time() - T0) / 60, 1)
json.dump(RES, open(f"{OUT}/x220_result.json", "w"), indent=1); print("DONE", RES["minutes"], flush=True)
