"""X-291 (lane B, order of lane A of 28 December): which columns does the GPT-2 reader need? CPU, no upload.

Evidence per column of X-71 (order seed 1001) and X-72 (2002). A column is left out by setting its evidence to zero.
single   AUC change per fold when one column (or the end token) is left out, both readers, its spread, its refitted weight (1 = right size, 0 = only noise), its place in the
         text of each reader and its GPT-2 tokens (name token + value pieces)
nested   for every fold f: columns are removed one after the other, always the one that costs the least mean AUC of both readers on the OTHER four folds; the path stops at
         limits on that loss. The loss on fold f is the honest number
final    the same choice on all five folds: the list for lane C. Its OOF number is optimistic, the nested one is not
use      what the shorter readers still give in the generative mix and on P-10 own
LIMIT OF THIS TEST: the network has read the removed columns, they are still the context of the later ones. It says what the evidence of a column is worth, not what a network
trained without the column would score.
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
LAMS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
R = dict(a="x63_gentf_split", b="x63_gentf_split_s2002", g="x71_gpt2_fixed_order", h="x71_gpt2_fixed_order_s2002")
STOPS = [0.0, 1e-5, 3e-5, 6e-5, 1e-4, 2e-4]
T0 = time.time()


def one(p):
    h = sorted(glob.glob(f"{ROOT}/**/{p}", recursive=True)); assert h, p
    return h[0]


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


def newton(X, y, lams, free):
    """Logistic model, ridge lam / 2 * |w|^2 on standardised columns, the first `free` columns and the intercept without ridge. One row of weights per lam."""
    n, k = X.shape; w = np.zeros(k + 1); w[k] = np.log(y.mean() / (1 - y.mean())); out = []
    for lam in lams:
        pen = np.full(k + 1, lam); pen[:free] = 0; pen[k] = 0
        for it in range(12):
            g, H = np.zeros(k + 1), np.zeros((k + 1, k + 1))
            for s in range(0, n, 60000):
                x = X[s:s + 60000]; p = 1 / (1 + np.exp(-(x @ w[:k].astype(np.float32) + w[k]))); r = (p - y[s:s + 60000]).astype(np.float32); v = np.sqrt(p * (1 - p)).astype(np.float32)[:, None]
                xv = x * v; H[:k, :k] += xv.T @ xv; c = (xv * v).sum(0); H[:k, k] += c; H[k, :k] += c; H[k, k] += float((v * v).sum())
                g[:k] += x.T @ r; g[k] += float(r.sum())
            d = np.linalg.solve(H / n + np.diag(pen) + 1e-10 * np.eye(k + 1), g / n + pen * w); w = w - d
            if np.abs(d).max() < 1e-4:
                break
        out.append(w.copy())
    return out


def logloss(y, s):
    return float(np.mean(np.logaddexp(0, s) - y * s))


def ridge(F, Ft, y, fold, free, lams=LAMS):
    """Nested logits on OOF rows, logits on test rows, AUC of every fixed lam."""
    mu, sd = F.mean(0), F.std(0) + 1e-9; X, Xt = np.clip((F - mu) / sd, -6, 6).astype(np.float32), np.clip((Ft - mu) / sd, -6, 6).astype(np.float32)  # label-free scaling
    hold, k = {}, X.shape[1]
    for f in range(5):
        for g in range(f, 5):
            t = (fold != f) & (fold != g)
            for l, w in zip(lams, newton(X[t], y[t], lams, free)):
                for h in {f, g}:
                    v = fold == h; hold[(f, g, h, l)] = X[v] @ w[:k] + w[k]
    path = {l: np.empty(len(y)) for l in lams}; o, picked = np.empty(len(y)), []
    for f in range(5):
        v = fold == f
        for l in lams:
            path[l][v] = hold[(f, f, f, l)]
        rest = [g for g in range(5) if g != f]
        best = min(lams, key=lambda l: np.mean([logloss(y[fold == g], hold[(min(f, g), max(f, g), g, l)]) for g in rest]))
        o[v] = path[best][v]; picked.append(best)
    final = min(lams, key=lambda l: np.mean([logloss(y[fold == g], path[l][fold == g]) for g in range(5)]))
    w = newton(X, y, lams[: lams.index(final) + 1], free)[-1]
    return o, Xt @ w[:k] + w[k], dict(picked=picked, final=final, auc_by_lam={str(l): round(auc(y, path[l]), 6) for l in lams}, columns=k), w


def fast(y, s):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); m = y.sum(); return (r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m))


def tokens(tr, feats):
    hits = [os.path.dirname(p) for p in glob.glob(f"{ROOT}/**/model.safetensors", recursive=True) if "gpt2" in p]
    if not hits:
        return None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hits[0]); out = {}
    for c in feats:
        v = tr[c].astype(str).value_counts(); out[c] = 1 + float(sum(len(tok(" " + w, add_special_tokens=False).input_ids) * n for w, n in v.items()) / v.sum())
    return out


def main():
    d = {k: pd.read_csv(one(v + "_oof.csv")) for k, v in R.items()}; first = d["a"]
    assert all((q.id == first.id).all() and (q.fold == first.fold).all() for q in d.values())
    y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy(); comp = os.path.dirname(one("playground-series-s6e12/train.csv")); tr = pd.read_csv(comp + "/train.csv", dtype=str, keep_default_na=False).set_index("id").loc[ids.astype(str)]; feats = [c for c in tr.columns if c != "attrition"]
    E = {k: np.load(one(R[k] + "_fields.npz"))["oof"].astype(np.float64) for k in "gh"}; K = E["g"].shape[1]; assert K == len(feats) + 1, (K, len(feats)); names = feats + ["END"]
    place = {k: np.argsort(np.random.RandomState(100 + s).permutation(len(feats))).tolist() + [len(feats)] for k, s in (("g", 1001), ("h", 2002))}
    tk = tokens(tr, feats); cost = [tk[c] if tk else None for c in feats] + [1.0]; total = (sum(cost) + 2.0) if tk else None  # class: name token and one piece
    idx = [np.flatnonzero(fold == f) for f in range(5)]; Y = [y[i] for i in idx]; V = {k: [E[k][i] for i in idx] for k in "gh"}; full = {k: [fast(Y[f], V[k][f].sum(1)) for f in range(5)] for k in "gh"}
    print("full", {k: np.round(q, 6).tolist() for k, q in full.items()}, "tokens per row", total, flush=True)
    res = dict(experiment="X-291", submitted=False, full={k: float(np.mean(q)) for k, q in full.items()}, tokens_per_row=total, single={})
    wt = {k: newton(((E[k] - E[k].mean(0)) / E[k].std(0)).astype(np.float32), y, [1e-7], 0)[0][:-1] / E[k].std(0) for k in "gh"}
    for j, c in enumerate(names):
        q = {k: [fast(Y[f], V[k][f].sum(1) - V[k][f][:, j]) - full[k][f] for f in range(5)] for k in "gh"}
        res["single"][c] = dict(g=round(1e6 * float(np.mean(q["g"])), 1), h=round(1e6 * float(np.mean(q["h"])), 1), folds_down=int(sum(x < 0 for k in "gh" for x in q[k])), sd=[round(float(E[k][:, j].std()), 3) for k in "gh"], weight=[round(float(wt[k][j]), 2) for k in "gh"], place=[place[k][j] for k in "gh"], tokens=None if cost[j] is None else round(cost[j], 2))
        print("single", c, json.dumps(res["single"][c]), flush=True)
    # greedy paths

    def path(train):
        S = {k: [V[k][f].sum(1) for f in range(5)] for k in "gh"}; left, out, steps = list(range(K - 1)), [], []  # the end token costs one token and stays
        while len(left) > 6:
            best = max(left, key=lambda j: np.mean([fast(Y[f], S[k][f] - V[k][f][:, j]) for k in "gh" for f in train])); left.remove(best); out.append(best)
            for k in "gh":
                for f in range(5):
                    S[k][f] = S[k][f] - V[k][f][:, best]
            dl = {k: [fast(Y[f], S[k][f]) - full[k][f] for f in range(5)] for k in "gh"}; loss = -float(np.mean([dl[k][f] for k in "gh" for f in train])); steps.append((loss, dl))
            if loss > max(STOPS) * 1.5:
                break
        return out, steps

    P = {f: path([g for g in range(5) if g != f]) for f in range(5)}; P["all"] = path(list(range(5))); print("paths done", round(time.time() - T0), flush=True)
    res["path_all"] = [dict(out=names[j], loss=round(1e6 * l, 1), g=round(1e6 * float(np.mean(q["g"])), 1), h=round(1e6 * float(np.mean(q["h"])), 1)) for j, (l, q) in zip(P["all"][0], P["all"][1])]; print("path", json.dumps(res["path_all"]), flush=True)

    def cut_at(f, s):  # the longest prefix whose loss on the choosing folds is within the limit
        ok = [i + 1 for i, (l, _) in enumerate(P[f][1]) if l <= s]; return max(ok) if ok else 0
    G0 = {k: foldz(d[k].p_yes.to_numpy(), fold) for k in R}; p10 = foldz(pd.read_csv(one("p10_own_0.0001_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(), fold); g0 = 0.5 * sum(foldz(E[k].sum(1), fold) for k in "gh"); mix = lambda a: 0.3 * G0["a"] + 0.3 * G0["b"] + 0.4 * a; base = {str(w): compare(y, fold, (1 - w) * p10 + w * foldz(g0, fold), p10)["delta"] for w in (0.1, 0.2)}
    res["stops"] = {}
    for s in STOPS:
        n = {f: cut_at(f, s) for f in P}; sets = {f: P[f][0][: n[f]] for f in P}; nest = [[(P[f][1][n[f] - 1][1][k][f] if n[f] else 0.0) for f in range(5)] for k in "gh"]
        q = {k: np.empty(len(y)) for k in "gh"}
        for f in range(5):
            keep = [j for j in range(K) if j not in sets[f]]
            for k in "gh":
                q[k][idx[f]] = V[k][f][:, keep].sum(1)
        a = 0.5 * (foldz(q["g"], fold) + foldz(q["h"], fold)); every = sorted(set.intersection(*[set(v) for v in sets.values()]))
        res["stops"][f"{s:g}"] = dict(nested_change_g=np.round(1e6 * np.array(nest[0]), 1).tolist(), nested_change_h=np.round(1e6 * np.array(nest[1]), 1).tolist(), nested_change_mean=round(1e6 * float(np.mean(nest)), 1), sizes=[n[f] for f in range(5)], in_every_fold=[names[j] for j in every], list_all=[names[j] for j in sets["all"]], optimistic_all=round(-1e6 * P["all"][1][n["all"] - 1][0], 1) if n["all"] else 0.0,
                                         token_share_all=round(sum(cost[j] for j in sets["all"]) / total, 3) if tk else None, mix=compare(y, fold, mix(a), mix(g0)), on_p10={str(w): compare(y, fold, (1 - w) * p10 + w * foldz(a, fold), p10)["delta"] for w in (0.1, 0.2)}, on_p10_full=base)
        print("stop", s, json.dumps(res["stops"][f"{s:g}"]), flush=True)
    res["minutes"] = round((time.time() - T0) / 60, 1); json.dump(res, open(f"{OUT}/x291_result.json", "w"), indent=1); print("DONE", res["minutes"], flush=True)


main()
