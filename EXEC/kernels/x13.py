"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "4e858abf4040"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
REFS = ["blend", "lgb_raw", "lgb_te", "lgb_res"]


def rank01(s):
    return rankdata(s) / len(s)


def split_digest(ids, fold, y):
    o = np.argsort(ids, kind="stable")
    rows = "".join(f"{i},{f},{t}\n" for i, f, t in zip(ids[o].tolist(), fold[o].tolist(), y[o].tolist()))
    return hashlib.sha256(rows.encode()).hexdigest()


def placements(y, s):
    """DeLong components: P(score beats a random opposite-class row), ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    """Paired AUC(a) - AUC(b) with a DeLong 95% interval and the fixed decision rule.

    The interval covers row sampling only, not training variance. mean_fold_delta ignores
    score offsets between folds; distrust a PASS when it disagrees with delta.
    """
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi, fold_deltas=folds, folds_up=up, verdict=verdict)


def encode(train, test):
    """Label-free integer codes. Real columns keep their exact values."""
    feats = [c for c in train.columns if c not in ("id", "attrition")]
    X, Xt, num, cat = np.empty((len(train), len(feats))), np.empty((len(test), len(feats))), [], []
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            X[:, j], Xt[:, j] = train[c], test[c]
            num.append(j)
        else:
            lv = {v: k for k, v in enumerate(sorted(train[c].astype(str).unique()))}
            X[:, j] = train[c].astype(str).map(lv)
            Xt[:, j] = test[c].astype(str).map(lv).fillna(-1)
            cat.append(j)
    assert np.isfinite(X).all() and np.isfinite(Xt).all(), "missing values are not expected"
    return X, Xt, num, cat


def load_ref(folder, ids, fold, y):
    """Private X-01 OOF, accepted only when ids, folds and labels match this run."""
    if folder is None:
        folder = os.path.dirname(glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True)[0])
    out = {}
    for k in REFS:
        d = pd.read_csv(f"{folder}/x01_oof_{k}.csv").set_index("id").loc[ids]
        assert len(d) == len(ids) and (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), k
        out[k] = d.p_yes.to_numpy()
    return out


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5)):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr]))
        i, v = tr[i], tr[v]
        path, key = f"{out}/{NAME}_s{seed}_fold{f}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
        if os.path.exists(path) and str(np.load(path)["key"]) == key:
            z = np.load(path)
            pva, pte, row = z["pva"], z["pte"], json.loads(str(z["row"]))
        else:
            t0 = time.time()
            (pva, pte), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f)
            assert len(pva) == len(va) and len(pte) == len(Xt) and np.isfinite(pva).all() and np.isfinite(pte).all()
            row = dict(fold=int(f), auc=round(auc(y[va], pva), 6), sec=round(time.time() - t0, 1),
                       info={k: (v if isinstance(v, (int, float, str)) else str(v)[:80]) for k, v in extra.items()})
            np.savez_compressed(path, pva=pva, pte=pte, row=json.dumps(row), key=key)
        oof[va] = pva
        test += pte / len(fold_list)
        info.append(row)
        print(json.dumps(row), flush=True)
    return oof, test, info


def summarize(y, fold, p, old):
    res = dict(oof_auc={NAME: auc(y, p)})
    if old:
        ref = old["blend"]
        res["oof_auc"].update({"x01_" + k: auc(y, v) for k, v in old.items()})
        s = 0.75 * ref + 0.25 * rank01(p)
        res["oof_auc"]["ref_plus_model"] = auc(y, s)
        res["comparisons"] = {"ref_plus_model-ref": compare(y, fold, s, ref), f"{NAME}-lgb_te": compare(y, fold, p, old["lgb_te"])}
        res["spearman_with_ref"] = float(np.corrcoef(rank01(p), rank01(ref))[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--ref", help="folder with x01_oof_*.csv"); ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy()
    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(ids, fold, y)
    assert a.any_data or digest == DIGEST, f"split differs from the A-series: {digest}"
    old = {}
    if a.ref or glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True):
        old = load_ref(a.ref, ids, fold, y)
    X, Xt, num, cat = encode(train, test)
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x13 ----
import numpy as np
import torch
from torch import nn

NAME = "fm8token"
PIP = []


def _rules(X, cols, cats):
    cs = set(cats)
    specs = []
    for j in cols:
        v = np.asarray(X[:, j], dtype=np.float64)
        if j in cs:
            key = np.unique(v[v != -1.0])
            specs.append((0, key, True))
        else:
            key = np.unique(np.round(v, 8))
            if len(key) <= 400:
                specs.append((0, key, False))
            else:
                qs = np.linspace(0.0, 1.0, 201)[1:-1]
                edges = np.unique(np.quantile(v, qs))
                specs.append((1, edges, False))
    return specs


def _encode(X, specs, cols):
    X = np.asarray(X, dtype=np.float64)
    n, f = X.shape[0], len(cols)
    out = np.zeros((n, f), dtype=np.int64)
    off = 0
    for k, j in enumerate(cols):
        sp = specs[k]
        if sp[0] == 0:
            key, iscat = sp[1], sp[2]
            val = np.round(X[:, j], 8)
            if len(key) > 0:
                idx = np.searchsorted(key, val)
                safe = np.minimum(idx, len(key) - 1)
                ok = (idx < len(key)) & (key[safe] == val)
            else:
                idx = np.zeros(n, dtype=np.int64)
                ok = np.zeros(n, dtype=bool)
            if iscat:
                ok &= val != -1.0
            loc = np.where(ok, idx + 1, 0)
            K = len(key)
        else:
            edges = sp[1]
            loc = np.searchsorted(edges, X[:, j], side="right") + 1
            K = len(edges) + 1
        out[:, k] = off + loc.astype(np.int64)
        off += K + 1
    return out, off


class _FM(nn.Module):
    def __init__(self, total_tokens, dim, bias0):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(bias0)))
        self.linear = nn.Embedding(total_tokens, 1)
        self.factor = nn.Embedding(total_tokens, dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.factor.weight, 0.0, 0.01)

    def forward(self, x):
        lin = self.linear(x).sum(1).view(-1)
        e = self.factor(x)
        s = e.sum(1)
        quad = 0.5 * ((s * s).sum(1) - (e * e).sum(1).sum(1))
        return self.bias + lin + quad


def _prob(model, tokens, device, bs=32768):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, tokens.shape[0], bs):
            z = model(tokens[i:i + bs])
            out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    cols = list(num) + list(cat)
    specs = _rules(Xi, cols, cat)
    ti, total = _encode(Xi, specs, cols)
    tv, _ = _encode(Xv, specs, cols)

    xt = torch.as_tensor(ti, dtype=torch.long, device=device)
    vt = torch.as_tensor(tv, dtype=torch.long, device=device)
    yt = torch.as_tensor(np.asarray(yi, dtype=np.float32), dtype=torch.float32, device=device)

    p = float(np.clip(np.mean(yi), 1e-4, 1.0 - 1e-4))
    model = _FM(total, 8, np.log(p / (1.0 - p))).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": [model.bias], "weight_decay": 0.0},
            {"params": [model.linear.weight, model.factor.weight], "weight_decay": 2e-3},
        ],
        lr=3e-3,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_ep, bad, best_state = -1.0, 0, 0, None
    n, bs = xt.shape[0], 8192

    for epoch in range(10):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        va_pred = _prob(model, vt, device)
        va = auc(np.asarray(yv), va_pred)
        if va > best_auc + 1e-7:
            best_auc = va
            best_ep = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 2:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mats = [others] if isinstance(others, np.ndarray) else list(others)
    result = []
    for M in mats:
        codes, _ = _encode(np.asarray(M, dtype=np.float64), specs, cols)
        tt = torch.as_tensor(codes, dtype=torch.long, device=device)
        result.append(_prob(model, tt, device))

    info = {
        "best_iteration": int(best_ep + 1),
        "best_val_auc": float(best_auc),
        "n_tokens": int(total),
    }
    return result, info


if __name__ == "__main__":
    main()
