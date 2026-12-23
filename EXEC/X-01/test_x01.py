"""python test_x01.py  - synthetic checks only; says nothing about real AUC."""
import os, subprocess, sys, tempfile
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import x01


def synth(n, nt, seed=0, signal=True):
    """27 columns shaped like the C-001 audit: spikes at whole numbers, 7 categoricals."""
    r = np.random.default_rng(seed); N = n + nt; d = {"id": np.arange(N)}; z = np.zeros(N)
    for c, k in dict(age=44, job_level=5, stock=4, prior=9, commute=72, travel=39, training=50, rating=4).items():
        d[c] = r.integers(0, k, N); z += r.normal(0, .12, k)[d[c]]
    d["income"] = (r.lognormal(8.6, .4, N) // 10 * 10).astype(int); z -= .3 * (np.log(d["income"]) - 8.6)
    for q in range(11):
        v = np.round(r.uniform(0, 9 + 2 * q, N), 1); w = r.random(N) < .2; v[w] = np.round(v[w])
        d[f"dec{q}"] = v; z += .04 * (v - v.mean()) / v.std() + .25 * (v == np.round(v)) * r.choice([-1, 1])
    for q, k in enumerate([4, 3, 4, 8, 25, 3]):
        i = r.integers(0, k, N); d[f"cat{q}"] = np.array([f"v{t}" for t in range(k)])[i]; z += r.normal(0, .15, k)[i]
    d["ai"] = r.random(N) < .5; z += .3 * d["ai"] * (d["dec0"] > 5)
    df = pd.DataFrame(d); p = x01.sigmoid(-1.7 + (z - z.mean()) * 1.3) if signal else np.full(N, .18)
    df["attrition"] = np.where(r.random(N) < p, "Yes", "No")
    return df.iloc[:n].reset_index(drop=True), df.iloc[n:].drop(columns="attrition").reset_index(drop=True)


def prep(n, seed=0, signal=True):
    tr, te = synth(n, 2000, seed, signal); y = (tr.attrition == "Yes").to_numpy(int)
    fold = np.empty(n, int)
    for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)): fold[v] = f
    return (*x01.encode(tr, te), y, fold)


def test_auc_and_delong():
    r = np.random.default_rng(1); y = r.integers(0, 2, 4000); s = np.round(r.normal(size=4000) + y, 1); t = s + r.normal(size=4000)
    assert abs(x01.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    c = x01.compare(y, np.arange(4000) % 5, s, t); boot = []
    P, N = np.flatnonzero(y), np.flatnonzero(y == 0)
    for _ in range(600):
        k = np.r_[r.choice(P, len(P)), r.choice(N, len(N))]; boot.append(x01.auc(y[k], s[k]) - x01.auc(y[k], t[k]))
    assert abs((c["upper95"] - c["lower95"]) / 3.92 / np.std(boot) - 1) < .12


def test_no_leak_when_labels_are_noise():
    X, Xt, num, cat, y, fold = prep(30000, 3, signal=False)
    oof, _, _ = x01.run(X, y, Xt, num, cat, fold, log=lambda *a, **k: None)
    for a, s in oof.items():
        assert abs(x01.auc(y, s) - .5) < .015, (a, x01.auc(y, s))


def test_outer_labels_never_used():
    X, Xt, num, cat, y, fold = prep(12000)
    q = lambda *a, **k: None
    a = x01.run(X, y, Xt, num, cat, fold, log=q, fold_list=[0])[0]
    y2 = y.copy(); y2[fold == 0] = np.random.default_rng(0).permutation(y[fold == 0])
    b = x01.run(X, y2, Xt, num, cat, fold, log=q, fold_list=[0])[0]
    for k in a: assert np.array_equal(a[k][fold == 0], b[k][fold == 0]), k


def test_unseen_values_and_design():
    X = np.array([[1., 0], [1, 1], [2, 1], [2, 0]] * 30); d = x01.Design([0]).fit(X); m = d.transform(np.array([[99., 7]]))
    assert np.isfinite(m.toarray()).all() and m.shape[1] == d.transform(X).shape[1]
    assert x01.te_fit(X[:, 0], np.r_[np.ones(60), np.zeros(60)], .5)(np.array([99.]))[0] == 0


def test_end_to_end_cli():
    with tempfile.TemporaryDirectory() as t:
        tr, te = synth(12000, 2000); tr.to_csv(f"{t}/train.csv", index=False); te.to_csv(f"{t}/test.csv", index=False)
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "x01.py"), "--data", t, "--out", t]
        bad = subprocess.run(cmd, capture_output=True, text=True); assert bad.returncode and "split differs" in bad.stderr
        ok = subprocess.run(cmd + ["--any-data"], capture_output=True, text=True); assert "X01_RESULT=" in ok.stdout, ok.stderr
        o = pd.read_csv(f"{t}/x01_oof_blend.csv"); assert len(o) == 12000 and o.p_yes.between(0, 1).all()
        assert len(pd.read_csv(f"{t}/x01_test_lgb_res.csv")) == 2000


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k, flush=True)
