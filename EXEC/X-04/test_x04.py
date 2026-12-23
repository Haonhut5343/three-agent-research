"""python test_x04.py  - synthetic end-to-end check."""
import json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.join(H, "..", "X-01")]
import x04
from test_x01 import synth
from sklearn.model_selection import StratifiedKFold

with tempfile.TemporaryDirectory() as t:
    tr, te = synth(12000, 2000); tr.to_csv(f"{t}/train.csv", index=False); te.to_csv(f"{t}/test.csv", index=False)
    y = (tr.attrition == "Yes").to_numpy(int); fold = np.empty(len(y), int); r = np.random.default_rng(0)
    for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)): fold[v] = f
    for k in x04.KEEP + ["B"]:
        o = pd.DataFrame(dict(id=tr.id, fold=fold, y=y, p_yes=r.random(len(y))))
        o.sample(frac=1, random_state=1).to_csv(f"{t}/a004_oof_{k}.csv", index=False)  # order must not matter
        pd.DataFrame(dict(id=te.id, attrition=r.random(len(te)))).to_csv(f"{t}/a004_test_{k}.csv", index=False)
    cmd = [sys.executable, "-B", f"{H}/x04.py", "--data", t, "--a004", t, "--out", t, "--any-data"]
    p = subprocess.run(cmd, capture_output=True, text=True); assert "X04_RESULT=" in p.stdout, p.stderr
    s = json.load(open(f"{t}/x04_result.json")); print({k: round(v, 4) for k, v in s["oof_auc"].items()}, s["spearman"])
    assert min(s["oof_auc"][a] for a in x04.ARMS) > .57 and abs(s["oof_auc"]["B"] - .5) < .03
    assert len(pd.read_csv(f"{t}/x04_test_B5.csv")) == 2000
    o["fold"] = (o.fold + 1) % 5; o.to_csv(f"{t}/a004_oof_B.csv", index=False)
    assert subprocess.run(cmd, capture_output=True).returncode, "mismatched folds must stop the run"
print("ok")
