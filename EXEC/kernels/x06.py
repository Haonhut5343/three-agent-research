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
CODE = "47071491e250"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x06 ----
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

NAME = "x06_valueemb_mlp"
PIP = []

def _fit_tables(X, num, cat):
    nm, ce = [], []
    for j in num:
        x = np.asarray(X[:, j], dtype=np.float64)
        xf = x[np.isfinite(x)]
        m = float(xf.mean()) if xf.size else 0.0
        s = float(xf.std()) if xf.size else 1.0
        if not np.isfinite(s) or s < 1e-8: s = 1.0
        u, c = np.unique(xf, return_counts=True)
        nm.append((m, s, u[c >= 30]))
    for j in cat:
        x = np.asarray(X[:, j], dtype=np.int64)
        ce.append(np.unique(x[x >= 0]))
    return nm, ce

def _transform(M, num, cat, T):
    nm, ce = T
    n, p, q = len(M), len(num), len(cat)
    cont = np.zeros((n, 4 * p), dtype=np.float32)
    nidx = np.zeros((n, p), dtype=np.int64)
    cidx = np.zeros((n, q), dtype=np.int64)
    for k, j in enumerate(num):
        x = np.asarray(M[:, j], dtype=np.float64)
        ok = np.isfinite(x)
        if ok.any():
            xf = x[ok]; m, s, e = nm[k]
            cont[ok, 4*k] = np.clip((xf - m) / s, -8.0, 8.0)
            cont[ok, 4*k+1] = (np.abs(xf - np.round(xf)) < 1e-6)
            ph = 2.0 * np.pi * (xf - np.floor(xf))
            cont[ok, 4*k+2] = np.sin(ph)
            cont[ok, 4*k+3] = np.cos(ph)
            if e.size:
                pos = np.searchsorted(e, xf)
                v = pos < e.size
                v[v] = (e[pos[v]] == xf[v])
                ids = np.zeros(xf.size, dtype=np.int64)
                ids[v] = pos[v] + 1
                nidx[ok, k] = ids
    for k, j in enumerate(cat):
        x = np.asarray(M[:, j], dtype=np.int64)
        ok = x >= 0; e = ce[k]
        if ok.any() and e.size:
            xo = x[ok]
            pos = np.searchsorted(e, xo)
            v = pos < e.size
            v[v] = (e[pos[v]] == xo[v])
            ids = np.zeros(xo.size, dtype=np.int64)
            ids[v] = pos[v] + 1
            cidx[ok, k] = ids
    return nidx, cont, cidx

class Net(nn.Module):
    def __init__(self, ncards, ccards, nd, cd, p):
        super().__init__()
        self.ne = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(ncards, nd)])
        self.ce = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(ccards, cd)])
        self.drop = nn.Dropout(0.10)
        self.add = nn.ModuleList([nn.Linear(d, 1, bias=False) for d in nd])
        inp = 4 * p + sum(nd) + sum(cd)
        self.mlp = nn.Sequential(
            nn.Linear(inp, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(64, 1))
        for e in list(self.ne) + list(self.ce):
            nn.init.normal_(e.weight, 0.0, 0.01)
        for l in self.add:
            nn.init.normal_(l.weight, 0.0, 0.02)

    def forward(self, ni, xc, ci):
        en = [self.drop(e(ni[:, k])) for k, e in enumerate(self.ne)]
        ec = [self.drop(e(ci[:, k])) for k, e in enumerate(self.ce)]
        out = self.mlp(torch.cat([xc] + en + ec, dim=1))
        for k, l in enumerate(self.add):
            out = out + l(en[k])
        return out

def _dim(k):
    return int(min(8, max(2, np.ceil(np.log2(max(2, k))))))

def _infer(model, ni, xc, ci, dev, bs=32768):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(ni), bs):
            with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                z = model(ni[s:s+bs], xc[s:s+bs], ci[s:s+bs])
            out.append(torch.sigmoid(z.float().squeeze(1)).cpu().numpy())
    if not out: return np.empty(0, dtype=np.float64)
    return np.concatenate(out).astype(np.float64)

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = dev.type == "cuda"
    T = _fit_tables(Xi, num, cat)
    ni, xc, ci = _transform(Xi, num, cat, T)
    vni, vxc, vci = _transform(Xv, num, cat, T)
    ni = torch.from_numpy(ni).to(dev); xc = torch.from_numpy(xc).to(dev)
    ci = torch.from_numpy(ci).to(dev); vni = torch.from_numpy(vni).to(dev)
    vxc = torch.from_numpy(vxc).to(dev); vci = torch.from_numpy(vci).to(dev)
    yt = torch.as_tensor(np.asarray(yi, dtype=np.float32).reshape(-1), device=dev)
    yv1 = np.asarray(yv).reshape(-1)

    ncards = [len(e) + 1 for _, _, e in T[0]]
    ccards = [len(e) + 1 for e in T[1]]
    nd = [_dim(k) for k in ncards]; cd = [_dim(k) for k in ccards]
    model = Net(ncards, ccards, nd, cd, len(num)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=gpu)
    bs, best_auc, best_ep, bad, best_state = 4096, -1.0, 0, 0, None

    for ep in range(15):
        model.train()
        perm = torch.randperm(len(ni), device=dev)
        for s in range(0, len(ni), bs):
            b = perm[s:s+bs]
            if len(b) < 2: continue
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=gpu):
                logits = model(ni[b], xc[b], ci[b]).squeeze(1)
                loss = lossf(logits, yt[b])
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
        pv = _infer(model, vni, vxc, vci, dev)
        try:
            auc = float(roc_auc_score(yv1, pv))
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-6:
            best_auc, best_ep, bad = auc, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= 3: break

    if best_state is not None: model.load_state_dict(best_state)
    outs = []
    for M in others:
        oni, oxc, oci = _transform(M, num, cat, T)
        oni = torch.from_numpy(oni).to(dev)
        oxc = torch.from_numpy(oxc).to(dev)
        oci = torch.from_numpy(oci).to(dev)
        outs.append(_infer(model, oni, oxc, oci, dev))
    return outs, {"best_iteration": best_ep, "best_epoch": best_ep, "val_auc": best_auc}


if __name__ == "__main__":
    main()
