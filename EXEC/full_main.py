"""Main part for a run on ALL labelled rows, used by tools/build_kernel.py <model>@<seed>!full. No out-of-fold score exists for such a run:
it only makes a test file (and test evidence) of a design that was already scored on the official folds."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--out", default="."); ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true"); ap.add_argument("--ref"); ap.add_argument("--teacher")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    y = (train.attrition == "Yes").to_numpy(int); X, Xt, num, cat = encode(train, test)
    i, v = next(StratifiedShuffleSplit(1, test_size=0.02, random_state=a.seed).split(X, y))  # the model joins both parts again
    (pt,), extra = fit_predict(X[i], y[i], X[v], y[v], [Xt.copy()], list(num), list(cat), a.seed)
    assert len(pt) == len(test) and np.isfinite(pt).all()
    fields = extra.pop("fields", None)
    if fields is not None:
        np.savez(f"{a.out}/{NAME}_testfields.npz", test=fields[0].astype(np.float32))
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    res = dict(experiment=NAME, seed=a.seed, full_data=True, train_rows=int(extra.get("rows", len(y))), mean_test=round(float(np.mean(pt)), 5), info={k: str(u)[:80] for k, u in extra.items()}, submitted=False, minutes=round((time.time() - t0) / 60, 1))
    json.dump(res, open(f"{a.out}/{NAME}_result.json", "w"), indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


