"""X-290 (lane B): four generative files plus the Bayesian logit X-270 with fixed weights. CPU, no fit, no upload.
Main file, chosen before the run: 0.85 x (0.3 X-63 + 0.3 X-64 + 0.2 X-71 + 0.2 X-72) + 0.15 X-270, all as normal scores inside the fold. No trees, no public files.
The other weights are printed only to see whether the main one sits on a flat top. Compared with the generative mix G, P-10 own and P-11 own."""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"
F = dict(a="x63_gentf_split", b="x63_gentf_split_s2002", g="x71_gpt2_fixed_order", h="x71_gpt2_fixed_order_s2002", l="x270_bayes_pairs", p10="p10_own_0.0001", p11="p11_own_0.0001")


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


first = pd.read_csv(one(F["a"] + "_oof.csv")); y, fold, ids = first.y.to_numpy(), first.fold.to_numpy(), first.id.to_numpy(); tid = pd.read_csv(one(F["a"] + "_test.csv")).id.to_numpy()
Z = {k: foldz(pd.read_csv(one(v + "_oof.csv")).set_index("id").loc[ids].p_yes.to_numpy(), fold) for k, v in F.items()}; T = {k: z(pd.read_csv(one(v + "_test.csv")).set_index("id").loc[tid].attrition.to_numpy()) for k, v in F.items()}
mix = lambda D: 0.3 * D["a"] + 0.3 * D["b"] + 0.2 * D["g"] + 0.2 * D["h"]
G, Gt = mix(Z), mix(T); res = dict(experiment="X-290", submitted=False, single={k: round(auc(y, v), 6) for k, v in Z.items()}, G=dict(auc=round(auc(y, G), 6), against_p10=compare(y, fold, G, Z["p10"]), against_p11=compare(y, fold, G, Z["p11"])), weights={})
for w in (0.05, 0.1, 0.15, 0.2, 0.3):
    s = (1 - w) * G + w * Z["l"]; res["weights"][str(w)] = dict(auc=round(auc(y, s), 6), against_G=compare(y, fold, s, G), against_p10=compare(y, fold, s, Z["p10"]), against_p11=compare(y, fold, s, Z["p11"]))
M, Mt = 0.85 * G + 0.15 * Z["l"], 0.85 * Gt + 0.15 * T["l"]
res["on_p11"] = {str(w): compare(y, fold, (1 - w) * Z["p11"] + w * foldz(M, fold), Z["p11"]) for w in (0.1, 0.2, 0.3, 0.5)}; res["x270_on_p11"] = {str(w): compare(y, fold, (1 - w) * Z["p11"] + w * Z["l"], Z["p11"]) for w in (0.05, 0.1)}
res["corr_p11"] = round(float(np.corrcoef(M, Z["p11"])[0, 1]), 5); res["corr_p11_test"] = round(float(np.corrcoef(Mt, T["p11"])[0, 1]), 5); res["sd_test_over_oof"] = round(float(Mt.std() / M.std()), 4)
pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=norm.cdf(M / M.std()))).to_csv(f"{OUT}/x290_g85_l15_oof.csv", index=False); pd.DataFrame(dict(id=tid, attrition=norm.cdf(Mt / Mt.std()))).to_csv(f"{OUT}/x290_g85_l15_test.csv", index=False)
json.dump(res, open(f"{OUT}/x290_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)
