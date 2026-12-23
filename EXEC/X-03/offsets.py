"""X-03 CPU offsets: cross-fitted X-01 additive logits for each official fold."""
import argparse, glob, os
import numpy as np
import pandas as pd
import x01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--any-data", action="store_true")
    a = ap.parse_args()

    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])

    train = pd.read_csv(f"{a.data}/train.csv")
    test = pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y = (train.attrition == "Yes").to_numpy(int)
    ids = train.id.to_numpy()

    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(x01.StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f

    digest = x01.split_digest(ids, fold, y)
    assert a.any_data or digest == x01.DIGEST, f"split differs from the A-series: {digest}"
    X, Xt, num, cat = x01.encode(train, test)
    os.makedirs(a.out, exist_ok=True)

    for f in range(5):
        tr = np.flatnonzero(fold != f)
        va = np.flatnonzero(fold == f)
        ii, vv = next(
            x01.StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f)
            .split(tr, y[tr])
        )
        itr, iva = tr[ii], tr[vv]

        all_idx = np.concatenate([itr, iva, va])
        assert len(all_idx) == len(y)
        assert np.array_equal(np.sort(all_idx), np.arange(len(y)))

        path = os.path.join(a.out, f"x03_offsets_fold_{f}.npz")
        if os.path.exists(path):
            try:
                with np.load(path) as z:
                    if str(z["split_digest"].item()) == digest:
                        print(f"skip fold {f}: digest matches", flush=True)
                        continue
            except Exception:
                pass

        Xi, yi = X[itr], y[itr]
        Xv, yv = X[iva], y[iva]

        inner = {}
        for C in x01.C_GRID:
            g = x01.fit_glm(Xi, yi, num, C)
            inner[C] = (x01.auc(yv, g(Xv)), g)
        C = max(inner, key=lambda c: inner[c][0])
        g = inner[C][1]

        gi = x01.crossfit_glm(Xi, yi, num, C, 3000 + f)
        gv = g(Xv)
        ga = g(X[va])
        gt = g(Xt)

        np.savez_compressed(
            path,
            off_itr=gi.astype(np.float32),
            off_iva=gv.astype(np.float32),
            off_va=ga.astype(np.float32),
            off_te=gt.astype(np.float32),
            itr=itr.astype(np.int64),
            iva=iva.astype(np.int64),
            va=va.astype(np.int64),
            C=np.float64(C),
            split_digest=np.array(digest),
        )
        print(f"wrote fold {f}: C={C} n={len(itr)}/{len(iva)}/{len(va)}", flush=True)


if __name__ == "__main__":
    main()
