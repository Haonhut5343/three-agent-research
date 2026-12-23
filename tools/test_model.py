"""python tools/test_model.py x05 [rows]  - synthetic acceptance test for a model file: runs, uses no outer labels, finds no signal in noise."""
import importlib.util, json, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path[:0] = [os.path.join(R, "EXEC", "X-01"), os.path.dirname(os.path.abspath(__file__))]
sys.dont_write_bytecode = True
from build_kernel import build
from test_x01 import prep, synth

name, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 15000
path = build(name); s = importlib.util.spec_from_file_location("k", path); k = importlib.util.module_from_spec(s); s.loader.exec_module(k)
with tempfile.TemporaryDirectory() as t:
    X, Xt, num, cat, y, fold = prep(n, 3, signal=False)
    p, _, _ = k.run(X, y, Xt, num, cat, fold, 1, t, "noise"); a = k.auc(y, p); print("noise auc", round(a, 4)); assert abs(a - .5) < 2.5 / np.sqrt(n * .18) + .005
    q = k.run(X, y, Xt, num, cat, fold, 1, t, "a", [0])[0]; y2 = y.copy(); y2[fold == 0] = 1 - y[fold == 0]
    r = k.run(X, y2, Xt, num, cat, fold, 1, t, "b", [0])[0]; assert np.allclose(q[fold == 0], r[fold == 0], atol=1e-6), "outer labels leak"
    # rows of the scored matrix must not influence each other
    tr = np.flatnonzero(fold != 0); i, v = tr[:-500], tr[-500:]; va = np.flatnonzero(fold == 0)
    f = lambda O: k.fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [O.copy()], num, cat, 1)[0][0]
    assert np.allclose(f(X[va])[:50], f(X[va][:50]), atol=1e-5), "query rows influence each other"
    d, e = synth(n, 2000); d.to_csv(f"{t}/train.csv", index=False); e.to_csv(f"{t}/test.csv", index=False); t0 = time.time()
    c = subprocess.run([sys.executable, "-B", str(path), "--data", t, "--out", t, "--any-data"], capture_output=True, text=True)
    assert "MODEL_RESULT=" in c.stdout, c.stderr[-2000:]
    z = json.loads(c.stdout.split("MODEL_RESULT=")[1]); print("signal auc", {m: round(u, 4) for m, u in z["oof_auc"].items()}, "sec", round(time.time() - t0)); assert min(z["oof_auc"].values()) > .57
print("ok", name)
