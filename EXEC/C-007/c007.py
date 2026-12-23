"""C-007: can a fixed classifier tell train rows from test rows? Follows GPT/research/005-domain-shift.json.

Private Kaggle CPU script. Never uses attrition. Writes aggregate numbers only. No submission.
"""
import argparse, glob, json, os, platform, time
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def auc_from_ranks(r, s):
    n1 = s.sum(); n0 = len(s) - n1
    return float((r[s == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auc(s, p):
    return auc_from_ranks(rankdata(p), s)


def diagnose(train, test, n, perms=499, boots=1000):
    train = train.drop(columns=["attrition", "id"]); test = test.drop(columns=["id"])
    assert list(train.columns) == list(test.columns) and train.shape[1] == 27
    assert (train.dtypes == test.dtypes).all(), "dtype mismatch would leak the source"
    assert not train.isna().any().any() and not test.isna().any().any()
    r = np.random.default_rng(707)
    a = train.iloc[r.choice(len(train), n, replace=False)]
    b = test.iloc[r.choice(len(test), n, replace=False)]
    X = pd.concat([a, b], ignore_index=True); s = np.repeat([0, 1], n)
    o = r.permutation(2 * n); X, s = X.iloc[o].reset_index(drop=True), s[o]
    cat = [c for c in X if X[c].dtype == bool or not pd.api.types.is_numeric_dtype(X[c])]
    X[cat] = X[cat].astype(str)
    dup = pd.util.hash_pandas_object(X, index=False).duplicated(keep=False).mean()
    Xf, Xh, sf, sh = train_test_split(X, s, test_size=0.3, stratify=s, random_state=708)
    m = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)], remainder="passthrough"),
        HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15, learning_rate=0.08, early_stopping=False, random_state=709))
    p = m.fit(Xf, sf).predict_proba(Xh)[:, 1]
    ranks = rankdata(p); obs = auc_from_ranks(ranks, sh)
    r = np.random.default_rng(710)
    null = np.array([auc_from_ranks(ranks, r.permutation(sh)) for _ in range(perms)])
    r = np.random.default_rng(711); i0, i1 = np.flatnonzero(sh == 0), np.flatnonzero(sh == 1)
    bs = []
    for _ in range(boots):
        k = np.r_[r.choice(i0, len(i0)), r.choice(i1, len(i1))]
        bs.append(auc(sh[k], p[k]))
    lo, hi = np.quantile(bs, [0.025, 0.975]); pv = (1 + int((null >= obs).sum())) / (perms + 1)
    flag = obs >= 0.51 and lo > 0.5 and pv <= 0.05
    drops = None
    if flag:
        r = np.random.default_rng(712); drops = {}
        for c in X.columns:
            Z = Xh.copy(); Z[c] = Z[c].to_numpy()[r.permutation(len(Z))]
            drops[c] = obs - auc(sh, m.predict_proba(Z)[:, 1])
        drops = dict(sorted(drops.items(), key=lambda t: -t[1])[:5])
    return dict(auc=obs, lower95=float(lo), upper95=float(hi), permutation_p=pv, null_mean=float(null.mean()),
                null_p95=float(np.quantile(null, 0.95)),
                decision="FLAG_AUDIT_FIRST" if flag else "TARGET_SHIFT_RULED_OUT" if hi < 0.51 else "INCONCLUSIVE",
                top5_auc_drops=drops, leakage_checks=dict(id_and_target_dropped=True, columns_and_dtypes_match=True,
                missing=0, categorical=cat, duplicate_profile_share=float(dup)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out", default=".")
    a = ap.parse_args(); t0 = time.time()
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert (len(train), len(test)) == (699689, 299867)
    res = dict(experiment="C-007", **diagnose(train, test, 100000), split_digest=None,
               seeds=dict(sample=707, split=708, model=709, permutation=710, bootstrap=711, columns=712),
               environment=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__),
               runtime_seconds=round(time.time() - t0, 1), submitted=False)
    with open(f"{a.out}/c007_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("C007_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
