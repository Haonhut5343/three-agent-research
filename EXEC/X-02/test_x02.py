"""python test_x02.py  - synthetic checks only; needs EXEC/X-01/test_x01.py for the generator."""
import os, subprocess, sys, tempfile
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "X-01")]
import x02
from test_x01 import prep, synth
Q = lambda *a, **k: None


def names(X): return [str(j) for j in range(X.shape[1])]


def test_finds_planted_pairs_and_beats_placebo():
    X, Xt, num, cat, _, _ = prep(60000, 5)
    r = np.random.default_rng(1); hi = [(X[:, j] > np.median(X[:, j])) for j in range(27)]
    z = -1.7 + .3 * hi[3] + .45 * np.where(hi[8] ^ hi[9], 1, -1) + .35 * np.where(hi[10] ^ hi[4], 1, -1)
    y = (r.random(len(z)) < x02.sigmoid(z)).astype(int); fold = r.integers(0, 5, len(y))
    oof, _, info = x02.run(X, y, Xt, num, cat, fold, names(X), log=Q)
    s = x02.summarize(y, fold, oof, info)
    assert {"8 x 9", "4 x 10"} <= set(s["pairs_in_all_folds"]), s["pairs_in_all_folds"]
    assert all(r["glm_auc"]["pairs"] > r["glm_auc"]["rand"] + .02 for r in info), info
    print({k: round(v, 5) for k, v in s["oof_auc"].items()}, {k: v["verdict"] for k, v in s["comparisons"].items()})


def test_noise_and_outer_labels():
    X, Xt, num, cat, y, fold = prep(20000, 3, signal=False)
    a = x02.run(X, y, Xt, num, cat, fold, names(X), log=Q)[0]
    for k, s in a.items(): assert abs(x02.auc(y, s) - .5) < .02, k
    y2 = y.copy(); y2[fold == 0] = 1 - y[fold == 0]
    b = x02.run(X, y2, Xt, num, cat, fold, names(X), log=Q, fold_list=[0])[0]
    for k in a: assert np.array_equal(a[k][fold == 0], b[k][fold == 0]), k


def test_res_arm_matches_x01_construction():
    import x01
    for f in ("fit_glm", "crossfit_glm", "fit_lgb", "compare", "placements", "encode", "split_digest"):
        import inspect; assert inspect.getsource(getattr(x01, f)) == inspect.getsource(getattr(x02, f)), f


def test_cli():
    with tempfile.TemporaryDirectory() as t:
        tr, te = synth(12000, 2000); tr.to_csv(f"{t}/train.csv", index=False); te.to_csv(f"{t}/test.csv", index=False)
        r = subprocess.run([sys.executable, f"{H}/x02.py", "--data", t, "--out", t, "--any-data"], capture_output=True, text=True)
        assert "X02_RESULT=" in r.stdout and os.path.exists(f"{t}/x02_test_pairs.csv"), r.stderr


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k, flush=True)
