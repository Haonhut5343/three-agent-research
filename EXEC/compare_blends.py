"""Compare two fixed equal-weight rank blends A and B. A is the challenger.

python EXEC/compare_blends.py --id V-03 --a <oof.csv> ... --b <oof.csv> ... --out <folder>
OOF files have columns id, fold, y, p_yes. The test file of each member of A sits beside it: <NAME>_test.csv for
<NAME>_oof.csv, x01_test_<arm>.csv for x01_oof_<arm>.csv. Writes the OOF, the test CSV of A and one aggregate JSON. No weights are fitted.
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd
from combine import align_oof, align_test, auc, compare, rank01


def test_path(p):
    d, f = os.path.split(p)
    return os.path.join(d, f.replace("x01_oof_", "x01_test_") if f.startswith("x01_oof_") else f.replace("_oof.csv", "_test.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--a", nargs="+", required=True); ap.add_argument("--b", nargs="+", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = pd.read_csv(a.a[0]); ids, fold, y = base.id.to_numpy(), base.fold.to_numpy(), base.y.to_numpy()
    assert base.id.is_unique
    P = {p: align_oof(p, ids, fold, y) for p in dict.fromkeys(a.a + a.b)}
    blend = lambda ps: np.round(np.mean([rank01(P[p]) for p in ps], 0), 10)
    A, B = blend(a.a), blend(a.b)
    tids = pd.read_csv(test_path(a.a[0])).id.to_numpy()
    T = np.mean([rank01(align_test(test_path(p), tids)) for p in a.a], 0)
    name = lambda p: os.path.basename(p).replace("_oof.csv", "").replace("x01_oof_", "x01_").replace(".csv", "")
    out = f"{a.out}/{a.id.lower().replace('-', '')}"
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=A)).to_csv(f"{out}_oof.csv", index=False)
    pd.DataFrame(dict(id=tids, attrition=T)).to_csv(f"{out}_test.csv", index=False)
    se = compare(y, fold, A, np.full(len(y), 0.5))
    res = dict(experiment=a.id, a=[name(p) for p in a.a], b=[name(p) for p in a.b], auc_a=auc(y, A), auc_b=auc(y, B),
               lower90_one_sided_a=auc(y, A) - 1.2816 * (se["upper95"] - se["lower95"]) / 3.92,
               a_minus_b=compare(y, fold, A, B), members={name(p): auc(y, s) for p, s in P.items()},
               spearman_a_b=float(np.corrcoef(A, B)[0, 1]),
               test_sha256=hashlib.sha256(open(f"{out}_test.csv", "rb").read()).hexdigest(), submitted=False)
    with open(f"{out}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("BLEND_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
