"""X-353: is the weak X-350 (masked, 0.7938 on fold 0) badly added up, or empty? CPU, rows of fold 0 only.

A sum of log P(column | other columns) counts shared signal more than once. Here a ridge logit gives every evidence column its own weight, cross-fitted
over 10 parts of the fold 0 rows. Two questions: how good is the reweighted evidence alone, and what does it add to P-11 own fitted the same way.
Controls with the same treatment: X-335, X-342, X-343. Rule fixed before the run: X-350 goes on only if it adds 0.00003 or more to P-11 own at the same
ridge strength in the mean over 5 random cuts AND more than every control. One look, two ridge strengths, both reported.
"""
import glob, json
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold


def one(p):
    h = sorted(glob.glob(f"/kaggle/input/**/{p}", recursive=True)); assert h, p
    return h[0]


z = lambda p: norm.ppf((rankdata(p) - 0.5) / len(p))
b = pd.read_csv(one("p11_own_0.0001_oof.csv")).sort_values("id"); b = b[b.fold == 0]; y = b.y.to_numpy(); s = z(b.p_yes.to_numpy())[:, None]


def cross(X, C, cut):
    p = np.zeros(len(y))
    for a, v in StratifiedKFold(10, shuffle=True, random_state=cut).split(X, y):
        m, d = X[a].mean(0), X[a].std(0) + 1e-9
        p[v] = LogisticRegression(C=C, max_iter=500).fit((X[a] - m) / d, y[a]).decision_function((X[v] - m) / d)
    return auc(y, p)


res = dict(experiment="x353", rows=len(y), base=round(auc(y, s[:, 0]), 6), models={}); F = {}
for n in ("x335_original_ordinal6", "x342_digits_original_n2", "x343_recurrent_n2", "x350_masked"):
    q = np.load(one(n + "_s*_fold0_bag0.npz")); F[n] = q["fva"].astype(float); assert len(F[n]) == len(y)
ref = F["x335_original_ordinal6"]
for n, f in F.items():
    r = res["models"][n] = dict(sum_auc=round(auc(y, f.sum(1)), 6), sum_sd=round(float(f.sum(1).std()), 3))
    if f.shape == ref.shape:
        r["sd_ratio_to_x335"] = [round(float(a), 2) for a in f.std(0) / ref.std(0)]; r["corr_to_x335"] = [round(float(np.corrcoef(f[:, k], ref[:, k])[0, 1]), 2) for k in range(f.shape[1])]
    for C in (1e-4, 1e-2):
        alone = [cross(f, C, c) for c in range(5)]; gain = [cross(np.hstack([s, f]), C, c) - cross(s, C, c) for c in range(5)]
        r[f"C{C}"] = dict(alone=round(float(np.mean(alone)), 6), gain_p11=round(float(np.mean(gain)), 6), gains=[round(g, 6) for g in gain])
    print(n, json.dumps(r), flush=True)
json.dump(res, open("/kaggle/working/x353_result.json", "w"), indent=1)
