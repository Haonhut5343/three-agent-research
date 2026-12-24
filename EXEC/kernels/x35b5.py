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
CODE = "917a87b8048d"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 5  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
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


def load_teacher(folder, f, n, digest):
    """Fold-strict soft labels for the test rows: mean test prediction of bagged models that never saw fold f."""
    ps = []
    for name in TEACHER:
        hits = sorted(glob.glob(f"{folder}/**/{name}_s*_fold{f}_bag*.npz", recursive=True))
        assert len(hits) == 5, f"teacher {name}, fold {f}: expected 5 files, found {len(hits)}"
        for h in hits:
            z = np.load(h)
            assert str(z["key"]).startswith(digest) and len(z["pte"]) == n, h
            ps.append(z["pte"])
    return np.mean(ps, 0)


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_fold{f}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f + 100 * b, **kw)
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key)
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        test += pte / len(fold_list)
        info.append(row)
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
    ap.add_argument("--teacher", default="/kaggle/input", help="folder searched for teacher npz files")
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
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x35 ----
"""X-35: X-32 against overfitting. The token network now corrects the additive X-23 start and also sees the X-23 encodings.

X-32 (exact-value tokens only) scored 0.834754 and was best after 2 to 3 of 5 epochs: it memorised rare values. Changes: start
offset with a zero head, encodings as inputs, token vectors of at most 6 numbers with strong decay, and token dropout.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression

NAME = "x35_tokens_from_start"
PIP = []
TRANSDUCTIVE = True  # keys are built for all rows together, never with labels
M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]  # engagement x performance, manager x performance, hike x engagement, overtime x balance


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(pr / (1 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)
    return f


def _keys(X, num, cat, ref):
    """Label-free discrete keys: exact values, integer part, tenths digit, income digits, a few pairs. ref fixes which columns are decimal."""
    K = [X[:, j] for j in range(X.shape[1])]
    names = [f"v{j}" for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
            names += [f"int{j}", f"dig{j}"]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    K += [q // 100 % 10, q % 100, q // 10 ** np.maximum(np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0)]
    names += ["inc_hundreds", "inc_last2", "inc_lead3"]
    for a, b in ref["pairs"]:
        K.append(ref["bin"](a, X[:, a]) * 1000 + ref["bin"](b, X[:, b]))
        names.append(f"p{a}x{b}")
    return np.stack([k.astype(np.float64) for k in K], 1), names


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw columns, nested target encodings of all keys, and value counts over all rows (counts use no labels)."""
    M = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(Z) for Z in M])
    A = np.vstack(M)
    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    e = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 21)[1:-1])) for j in num}
    ref = dict(decimal={j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6)) for j in num}, income=max(nlev, key=nlev.get), pairs=PAIRS,
               bin=lambda j, z: np.searchsorted(e[j], z, side="right") if nlev.get(j, 0) > 20 else np.round(z).astype(np.int64) + 1)
    K, names = _keys(A, num, cat, ref)
    cnt = []
    for j in num:
        _, inv, c = np.unique(A[:, j], return_inverse=True, return_counts=True)
        cnt.append(np.log(c[inv]))
    whole = np.stack([A[:, j] == np.round(A[:, j]) for j in num if ref["decimal"][j]], 1).sum(1) if any(ref["decimal"].values()) else np.zeros(len(A))
    ni = len(Xi)
    T = np.empty(K.shape, np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 4000).split(Xi, yi):
        for j in range(K.shape[1]):
            T[b, j] = _te_fit(K[a, j], yi[a], M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _te_fit(K[:ni, j], yi, M_TE)(K[ni:, j])
    C = np.column_stack(cnt + [whole]).astype(np.float32)
    cut = lambda Z: [Z[lens[i]:lens[i + 1]] for i in range(len(M))]
    return cut(T), cut(C), names


def _start(T, yi, seed):
    """Additive logit: ridge logistic on the encodings. Cross-fitted for the fitted rows, full fit for the rest."""
    mu, sd = T[0].mean(0), T[0].std(0) + 1e-6
    Z = [((t - mu) / sd).astype(np.float64) for t in T]
    mk = lambda: LogisticRegression(C=0.05, max_iter=500)
    b0 = np.empty(len(yi))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 3000).split(Z[0], yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])
    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


NETS = 4
EPOCHS = 5
FAST = os.environ.get("GENTF_FAST") == "1"  # tests only
BATCH = 256 if FAST else 1024
HIDDEN = 64 if FAST else 384
NUM_FREQS = 6
LR_MAX = 2.0e-3
LR_MIN = 2.0e-5
WEIGHT_DECAY = 0.02
TOKEN_DECAY = 1.0
TOKEN_DROP = 0.2
DROP_START = 0.25
DROP_END = 0.15
EVAL_CHUNK = 8192


def _x32_emb_dim(v):
    return int(np.clip(round(1.2 * np.log2(max(int(v), 2)) + 1.0), 2, 6))


def _x32_token_values(X, kind, j):
    v = X[:, j]
    if kind == "exact":
        return v
    if kind == "int":
        q = np.rint(v * 10.0) / 10.0
        return np.floor(q + 1e-6).astype(np.int64)
    q = np.rint(v * 10.0).astype(np.int64)
    return q % 10


def _x32_map_nearest(vals, levels):
    vals = np.asarray(vals)
    nlev = len(levels)
    if nlev == 1:
        return np.zeros(len(vals), dtype=np.int32)
    pos = np.searchsorted(levels, vals)
    right = np.clip(pos, 0, nlev - 1)
    left = np.clip(pos - 1, 0, nlev - 1)
    dr = np.abs(vals - levels[right])
    dl = np.abs(vals - levels[left])
    take_left = dl < dr
    return np.where(take_left, left, right).astype(np.int32)


def _x32_make_tokens(X, specs, vocabs):
    tok = np.empty((len(X), len(specs)), dtype=np.int32)
    for t, (kind, j) in enumerate(specs):
        vals = _x32_token_values(X, kind, j)
        tok[:, t] = _x32_map_nearest(vals, vocabs[t])
    return tok


def _x32_transform(X, specs, vocabs, med, scl, num):
    tok = _x32_make_tokens(X, specs, vocabs)
    xx = X[:, num].astype(np.float64)
    z = np.clip((xx - med) / scl, -8.0, 8.0).astype(np.float32)
    return tok, z


class _X32Linear(nn.Module):
    def __init__(self, e, din, dout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(e, dout, din))
        self.bias = nn.Parameter(torch.zeros(e, dout))
        nn.init.normal_(self.weight, 0.0, math.sqrt(2.0 / max(1, din)))

    def forward(self, x):
        return torch.bmm(x, self.weight.transpose(1, 2)) + self.bias.unsqueeze(1)


class _X32LayerNorm(nn.Module):
    def __init__(self, e, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(e, d))
        self.bias = nn.Parameter(torch.zeros(e, d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        mu = xf.mean(-1, keepdim=True)
        var = (xf - mu).pow(2).mean(-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + self.eps)
        return y * self.weight[:, None, :] + self.bias[:, None, :]


class _X32PReLU(nn.Module):
    def __init__(self, e, d):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((e, 1, d), 0.25))

    def forward(self, x):
        xf = x.float()
        return torch.where(xf >= 0, xf, self.alpha * xf)


class _X32Embedding(nn.Module):
    def __init__(self, e, v, d):
        super().__init__()
        self.e = e
        self.weight = nn.Parameter(torch.empty(e, v, d))
        nn.init.normal_(self.weight, 0.0, 0.02)

    def forward(self, idx):
        idx = idx.unsqueeze(0).expand(self.e, -1)
        idx = idx.unsqueeze(-1).expand(-1, -1, self.weight.shape[-1])
        return torch.gather(self.weight, 1, idx)


class _X32RealMLP(nn.Module):
    def __init__(self, cards, dims, n_num, n_enc, e=NETS, hidden=HIDDEN):
        super().__init__()
        self.e = e
        self.n_num = n_num
        self.embs = nn.ModuleList(
            [_X32Embedding(e, int(v), int(d)) for v, d in zip(cards, dims)]
        )
        self.num_scale = nn.Parameter(torch.ones(e, n_num))
        freqs = torch.exp(torch.linspace(math.log(0.25), math.log(8.0), NUM_FREQS))
        self.register_buffer("freqs", freqs, persistent=False)

        plr_dim = n_num * (1 + 2 * NUM_FREQS)
        din = int(np.sum(dims)) + plr_dim + n_enc

        self.l1 = _X32Linear(e, din, hidden)
        self.n1 = _X32LayerNorm(e, hidden)
        self.a1 = _X32PReLU(e, hidden)

        self.l2 = _X32Linear(e, hidden, hidden)
        self.n2 = _X32LayerNorm(e, hidden)
        self.a2 = _X32PReLU(e, hidden)

        self.l3 = _X32Linear(e, hidden, hidden)
        self.n3 = _X32LayerNorm(e, hidden)
        self.a3 = _X32PReLU(e, hidden)

        self.head = _X32Linear(e, hidden, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _plr(self, z):
        ang = (2.0 * math.pi) * z.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        s = torch.sin(ang)
        c = torch.cos(ang)
        return torch.cat([z.unsqueeze(-1), s, c], dim=-1)

    def forward(self, tok, z, drop_p):
        b = z.shape[0]
        z, enc, start = z[:, :self.n_num], z[:, self.n_num:-1], z[:, -1]  # raw numbers, encodings, additive logit
        outs = [emb(tok[t]) for t, emb in enumerate(self.embs)]
        if self.training:  # drop whole tokens, a different draw per network and row
            outs = [o * (torch.rand(self.e, b, 1, device=o.device) > TOKEN_DROP) / (1 - TOKEN_DROP) for o in outs]
        p = self._plr(z)
        p = p.unsqueeze(0) * self.num_scale[:, None, :, None]
        p = p.reshape(self.e, b, -1)
        x = torch.cat(outs + [p, enc.unsqueeze(0).expand(self.e, -1, -1)], dim=-1)

        x = self.l1(x)
        x = F.dropout(self.a1(self.n1(x)), p=drop_p, training=self.training)

        x = self.l2(x)
        x = F.dropout(self.a2(self.n2(x)), p=drop_p, training=self.training)

        x = self.l3(x)
        x = F.dropout(self.a3(self.n3(x)), p=drop_p, training=self.training)

        return self.head(x).squeeze(-1).float() + start


def _x32_predict(model, packed, dev, amp):
    tok, z = packed
    n = len(tok)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, n, EVAL_CHUNK):
            e = min(s + EVAL_CHUNK, n)
            tb = torch.from_numpy(tok[s:e]).t().contiguous().to(
                device=dev, dtype=torch.long
            )
            zb = torch.from_numpy(z[s:e]).to(dev)
            with torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(tb, zb, 0.0)
            p = torch.sigmoid(logits.float()).mean(0).cpu().numpy()
            out.append(p.astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _x32_lr_at(step, total, warm):
    if warm > 0 and step < warm:
        return LR_MAX * float(step + 1) / float(warm)
    den = max(1, total - warm - 1)
    t = min(max(float(step - warm) / float(den), 0.0), 1.0)
    return LR_MIN * ((LR_MAX / LR_MIN) ** (0.5 * (1.0 + math.cos(math.pi * t))))


def _x32_val_auc(yv, pred):
    if yv is None or len(yv) == 0:
        return 0.0
    yy = np.asarray(yv)
    if np.unique(yy).size < 2:
        return 0.0
    return float(auc(yy, pred))


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    seed = int(seed)
    others = list(others)
    num = list(num)
    cat = list(cat)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ncol = Xi.shape[1]
    dec_cols = [
        j for j in num
        if np.any(np.abs(Xi[:, j] - np.rint(Xi[:, j])) > 1e-6)
    ]

    specs = [("exact", j) for j in range(ncol)]
    for j in dec_cols:
        specs.append(("int", j))
        specs.append(("tenth", j))

    vocabs = [
        np.unique(_x32_token_values(Xi, kind, j))
        for kind, j in specs
    ]
    cards = [len(v) for v in vocabs]
    dims = [_x32_emb_dim(v) for v in cards]

    A = Xi[:, num].astype(np.float64)
    med = np.median(A, axis=0)
    q1 = np.quantile(A, 0.25, axis=0)
    q3 = np.quantile(A, 0.75, axis=0)
    iqr_scale = (q3 - q1) / 1.349
    std = A.std(axis=0)
    scl = np.where(iqr_scale > 1e-8, iqr_scale, std)
    scl = np.where(scl > 1e-8, scl, 1.0)

    T, _, _ = features(Xi, yi, Xv, others, num, cat, seed)
    start = _start(T, yi, seed)
    mu, sd = T[0].mean(0), T[0].std(0) + 1e-6

    def pack(X, t, b):
        tok, z = _x32_transform(X, specs, vocabs, med, scl, num)
        return tok, np.hstack([z, np.clip((t - mu) / sd, -6, 6), b[:, None]]).astype(np.float32)

    pack_i, pack_v, *pack_o = [pack(X, t, b) for X, t, b in zip([Xi, Xv] + others, T, start)]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    model = _X32RealMLP(cards, dims, len(num), T[0].shape[1]).to(dev)
    avg_model = _X32RealMLP(cards, dims, len(num), T[0].shape[1]).to(dev)

    opt = torch.optim.AdamW(
        [dict(params=model.embs.parameters(), weight_decay=TOKEN_DECAY),
         dict(params=[p for n, p in model.named_parameters() if not n.startswith("embs")], weight_decay=WEIGHT_DECAY)],
        lr=LR_MAX,
        betas=(0.9, 0.98),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tok_i, z_i = (torch.from_numpy(u).to(dev) for u in pack_i)
    y_all = torch.from_numpy(np.asarray(yi, dtype=np.float32)).to(dev)
    n = len(tok_i)
    batches = (n + BATCH - 1) // BATCH
    total_steps = EPOCHS * batches
    warm = max(1, int(0.05 * total_steps))

    rng = np.random.RandomState(seed + 9101)
    step = 0
    avg_state = None
    best_state = None
    best_auc = -1e9
    best_ep = 0
    val_aucs = []

    for ep in range(EPOCHS):
        drop_p = DROP_START + (DROP_END - DROP_START) * ep / max(1, EPOCHS - 1)
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(dev)

        for s in range(0, n, BATCH):
            bidx = perm[s:s + BATCH]
            tok_b = tok_i[bidx]
            z_b = z_i[bidx]
            y_b = y_all[bidx]

            tb, zb, yb = tok_b.t().long(), z_b, y_b

            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(tb, zb, drop_p)
                target = yb.unsqueeze(0).expand(NETS, -1)
                loss = F.binary_cross_entropy_with_logits(logits, target)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            lr = _x32_lr_at(step, total_steps, warm)
            for g in opt.param_groups:
                g["lr"] = lr

            scaler.step(opt)
            scaler.update()
            step += 1

        sd = model.state_dict()
        if avg_state is None:
            avg_state = {k: v.detach().clone() for k, v in sd.items()}
        else:
            w = 1.0 / float(ep + 1)
            for k, v in sd.items():
                src = v.detach()
                if torch.is_floating_point(avg_state[k]):
                    avg_state[k].mul_(1.0 - w).add_(src, alpha=w)
                else:
                    avg_state[k].copy_(src)

        avg_model.load_state_dict(avg_state)
        vp = _x32_predict(avg_model, pack_v, dev, amp)
        va = _x32_val_auc(yv, vp)
        val_aucs.append(round(va, 6))

        if va > best_auc:
            best_auc = va
            best_ep = ep + 1
            best_state = {k: v.detach().clone() for k, v in avg_state.items()}

    if best_state is not None:
        avg_model.load_state_dict(best_state)

    probs = [
        _x32_predict(avg_model, pk, dev, amp)
        for pk in pack_o
    ]

    info = dict(
        best_epoch=int(best_ep),
        start_auc_inner=round(auc(yv, start[1]), 6),
        best_inner_auc=round(float(best_auc), 6),
        val_aucs=val_aucs,
        n_token_streams=int(len(specs)),
        n_decimal_cols=int(len(dec_cols)),
        device=str(dev),
    )
    return probs, info


NAME += "_b5"


if __name__ == "__main__":
    main()
