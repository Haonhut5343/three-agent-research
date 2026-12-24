"""P-01: collect public OOF and test predictions of SINGLE models into one checked bank. Track P only, never mixed into the independent track.

python EXEC/public/bank.py --data <folder with train.csv, test.csv> --manifest manifest.json --out <private folder>
manifest.json: a list of {"name", "oof", "oof_col", "test", "test_col", "source", "licence"}. Paths to csv, parquet or npy. *_col is null for
one-column npy. Rows are matched by id when an id column exists, otherwise the file must have the row order of train.csv or test.csv.
Writes bank.npz (private, never committed) and bank_report.json (aggregate numbers only, commit this one).
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold


def auc(y, s):
    r = rankdata(s); m = y.sum()
    return float((r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m)))


def read(path, col, ids):
    """Values in the order of ids. Raises ValueError with the reason when the file cannot be matched."""
    if path.endswith(".npy"):
        a = np.load(path, allow_pickle=False)
        a = a[:, 1] if a.ndim == 2 and a.shape[1] == 2 and col is None else a if a.ndim == 1 else a.reshape(len(a), -1)[:, int(col or 0)]
    else:
        d = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
        if col not in d.columns:
            raise ValueError(f"no column {col}")
        if "id" in d.columns:
            if not d.id.is_unique or not np.isin(ids, d.id.to_numpy()).all():
                raise ValueError("ids do not match")
            d = d.set_index("id").loc[ids]
        a = d[col].to_numpy()
    a = np.asarray(a, float)
    if len(a) != len(ids):
        raise ValueError(f"{len(a)} rows instead of {len(ids)}")
    if not np.isfinite(a).all():
        raise ValueError("missing or infinite values")
    return a


def normal_scores(a):
    """Rank to standard normal. Public files mix probabilities, logits and ranks, so only the order is used."""
    from scipy.special import ndtri
    return ndtri((rankdata(a) - 0.5) / len(a)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "manifest", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--max-auc", type=float, default=0.8374, help="a single model above this is suspicious (leak, or a hidden blend)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tr = pd.read_csv(f"{a.data}/train.csv", usecols=["id", "attrition"]); te = pd.read_csv(f"{a.data}/test.csv", usecols=["id"]).id.to_numpy()
    ids, y = tr.id.to_numpy(), (tr.attrition == "Yes").to_numpy(int)
    fold = np.empty(len(y), int)
    for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[v] = f
    O, T, names, rep = [], [], [], []
    for m in json.load(open(a.manifest)):
        row = {k: m.get(k) for k in ("name", "source", "licence")}
        try:
            o, t = read(m["oof"], m.get("oof_col"), ids), read(m["test"], m.get("test_col"), te)
            s = auc(y, o)
            row.update(auc=round(s, 6), fold_auc=[round(auc(y[fold == f], o[fold == f]), 5) for f in range(5)], oof_quantiles=np.quantile(o, [.1, .5, .9]).round(4).tolist(), test_quantiles=np.quantile(t, [.1, .5, .9]).round(4).tolist())
            if not 0.80 < s <= a.max_auc:
                raise ValueError("AUC outside the accepted range")
            z = normal_scores(o)
            dup = [n for n, q in zip(names, O) if float(np.mean(z * q)) > 0.99995]
            if dup:
                raise ValueError(f"duplicate of {dup[0]}")
            O.append(z); T.append(normal_scores(t)); names.append(m["name"]); row["status"] = "accepted"
        except (ValueError, OSError, KeyError) as e:
            row.update(status="rejected", reason=f"{type(e).__name__}: {e}"[:160])
        rep.append(row); print(json.dumps(row), flush=True)
    assert len(set(names)) == len(names), "names must be unique"
    np.savez(f"{a.out}/bank.npz", oof=np.stack(O, 1), test=np.stack(T, 1), names=np.array(names), ids=ids, y=y, fold=fold, test_ids=te)
    json.dump(dict(experiment="P-01", accepted=len(names), rejected=len(rep) - len(names), models=rep), open(f"{a.out}/bank_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
