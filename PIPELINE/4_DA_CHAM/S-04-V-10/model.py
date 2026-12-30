"""V-02: test every finished model against REF, then form one equal blend of the X-01 arms and all passing models. By D2-112, reviewed by Claude.

python EXEC/combine.py --ref <X-01 output folder> --models <folder per model> ... --out <folder>
"""
import argparse, glob, hashlib, json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def rank01(s):
    return rankdata(s) / len(s)


def placements(y, s):
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi,
                fold_deltas=folds, folds_up=up, verdict=verdict)


def align_oof(path, ids, fold, y):
    d = pd.read_csv(path)
    assert d.id.is_unique and len(d) == len(ids), path
    d = d.set_index("id").reindex(ids)
    assert np.isfinite(d.p_yes).all(), path
    assert np.array_equal(d.fold.to_numpy(), fold), path
    assert np.array_equal(d.y.to_numpy(), y), path
    return d.p_yes.to_numpy(float)


def align_test(path, ids):
    d = pd.read_csv(path)
    assert d.id.is_unique and len(d) == len(ids), path
    d = d.set_index("id").reindex(ids)
    assert np.isfinite(d.attrition).all(), path
    return d.attrition.to_numpy(float)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    base = pd.read_csv(os.path.join(a.ref, "x01_oof_blend.csv"))
    assert base.id.is_unique and np.isfinite(base.p_yes).all()
    ids, fold, y = base.id.to_numpy(), base.fold.to_numpy(), base.y.to_numpy()
    ref = base.p_yes.to_numpy(float)

    arms = ("lgb_raw", "lgb_te", "lgb_res")
    ro = {k: align_oof(os.path.join(a.ref, f"x01_oof_{k}.csv"), ids, fold, y) for k in arms}

    tb = pd.read_csv(os.path.join(a.ref, "x01_test_blend.csv"))
    assert tb.id.is_unique and np.isfinite(tb.attrition).all()
    tids = tb.id.to_numpy()
    rt = {k: align_test(os.path.join(a.ref, f"x01_test_{k}.csv"), tids) for k in arms}

    oof_sum = rank01(ro["lgb_raw"]) + rank01(ro["lgb_te"]) + rank01(ro["lgb_res"])
    test_sum = rank01(rt["lgb_raw"]) + rank01(rt["lgb_te"]) + rank01(rt["lgb_res"])
    count = 3
    records = []

    for folder in a.models:
        hits = glob.glob(os.path.join(folder, "*_oof.csv"))
        assert len(hits) == 1, folder
        opath = hits[0]
        name = os.path.basename(opath)[:-8]
        tpath = os.path.join(folder, name + "_test.csv")
        rpath = os.path.join(folder, name + "_result.json")
        assert os.path.exists(tpath) and os.path.exists(rpath), folder

        p = align_oof(opath, ids, fold, y)
        scored = 0.75 * ref + 0.25 * rank01(p)
        c = compare(y, fold, scored, ref)
        width = c["upper95"] - c["lower95"]
        z = c["delta"] / (width / 3.92) if width > 0 else None
        passed = bool(c["verdict"] == "PASS" and z is not None and z >= 2.58)
        records.append(dict(name=name, comparison=c, z=z, passed=passed))

        if passed:
            oof_sum = oof_sum + rank01(p)
            pt = align_test(tpath, tids)
            test_sum = test_sum + rank01(pt)
            count += 1

    final_oof = oof_sum / count
    final_test = test_sum / count
    final_cmp = compare(y, fold, final_oof, ref)

    oof_path = os.path.join(a.out, "combined_oof.csv")
    test_path = os.path.join(a.out, "combined_test.csv")
    json_path = os.path.join(a.out, "combined_result.json")

    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=final_oof)).to_csv(oof_path, index=False)
    pd.DataFrame(dict(id=tids, attrition=final_test)).to_csv(test_path, index=False)

    agg = dict(
        components=["lgb_raw", "lgb_te", "lgb_res"] + [r["name"] for r in records if r["passed"]],
        models=records,
        final_vs_ref=final_cmp,
        test_sha256=sha256(test_path),
        oof_file=os.path.basename(oof_path),
        test_file=os.path.basename(test_path),
    )
    with open(json_path, "w") as fh:
        json.dump(agg, fh, indent=1)
    print("COMBINE_RESULT=" + json.dumps(agg), flush=True)


if __name__ == "__main__":
    main()
