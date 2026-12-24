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
CODE = "ed0ba2b13abc"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
HALVES = 1  # build_kernel.py sets 2 for "f10" kernels: each outer fold is scored in two halves, each by models that also train on the other half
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


def add_fields(folder, X, Xt, digest):
    """Second level: appends the OOF per-column evidence of FIELDS_FROM as extra columns behind the raw ones. num and cat do not list them."""
    for name in FIELDS_FROM:
        hits = sorted(glob.glob(f"{folder}/**/{name}_fields.npz", recursive=True))
        assert len(hits) == 1, f"{len(hits)} files {name}_fields.npz, expected one"
        z = np.load(hits[0]); assert str(z["digest"]) == digest and len(z["oof"]) == len(X) and len(z["test"]) == len(Xt), hits[0]
        # test evidence is a mean over fold networks: a spread clearly below 1 means it is smoother than what the second level learned on
        a, b = z["oof"].sum(1, dtype=float), z["test"].sum(1, dtype=float); ratio = z["test"].std(0) / (z["oof"].std(0) + 1e-9)
        print("FIELDS_CHECK=" + json.dumps(dict(name=name, logit_sd_oof=round(float(a.std()), 4), logit_sd_test=round(float(b.std()), 4), logit_mean_shift=round(float(b.mean() - a.mean()), 4),
                                                column_sd_ratio_min_median=[round(float(q), 4) for q in (ratio.min(), np.median(ratio))])), flush=True)
        X, Xt = np.hstack([X, z["oof"]]), np.hstack([Xt, z["test"]])
    return X, Xt


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    Fo = Ft = None  # per-column evidence of generative models, saved for a second level
    for f, h in [(f, h) for f in fold_list for h in range(HALVES)]:
        va = np.flatnonzero(fold == f)
        if HALVES > 1:  # 90 percent of the rows for training instead of 80, the official folds stay the reporting unit
            va = va[np.array_split(np.random.RandomState(7000 + f).permutation(len(va)), HALVES)[h]]
            va.sort()
        tr = np.setdiff1d(np.arange(len(y)), va)
        tag, sf = f"fold{f}" + (f"h{h}" if HALVES > 1 else ""), f + 10 * h
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes, fv, ft = [], [], [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + sf + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_{tag}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row, fields = z["pva"], z["pte"], json.loads(str(z["row"])), [z["fva"], z["fte"]] if "fva" in z else None
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + sf + 100 * b, **kw)
                fields = extra.pop("fields", None)  # [rows x columns] for va and test, their row sum plus a constant is the logit
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key, **({} if fields is None else dict(fva=fields[0].astype(np.float32), fte=fields[1].astype(np.float32))))
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
            if fields is not None:
                fv.append(fields[0]); ft.append(fields[1])
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        if fv:
            if Fo is None:
                Fo, Ft = np.zeros((len(y), fv[0].shape[1]), np.float32), np.zeros((len(Xt), fv[0].shape[1]), np.float32)
            Fo[va] = np.mean(fv, 0)
            Ft += np.mean(ft, 0).astype(np.float32) / len(fold_list) / HALVES
        test += pte / len(fold_list) / HALVES
        info.append(row)
    if Fo is not None:
        np.savez(f"{out}/{NAME}_fields.npz", oof=Fo, test=Ft, digest=digest)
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
    if "FIELDS_FROM" in globals() and not a.any_data:
        X, Xt = add_fields("/kaggle/input", X, Xt, digest)
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x54 ----
"""X-54: X-38 TabM with the per-column generative evidence split off as in X-50.

Evidence columns and their row sum enter the additive start and the TabM scalar
inputs through the same piecewise-linear encoding. Without evidence columns the
module behaves as X-38.

Draft by D5 (round 123), reviewed by Claude, unchanged.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

NAME = "x54_tabm_evidence"
FIELDS_FROM = ["x46_gentf_random"]
PIP = []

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


FAST = os.environ.get("GENTF_FAST") == "1"  # tests only
MEMBERS = 4 if FAST else 32
WIDTH = 64 if FAST else 384
DEPTH = 3
DROPOUT = 0.2
TRAIN_BATCH = 2048
EVAL_BATCH = 4096
EPOCHS = 12
NBINS = 16
LR = 1.5e-3
WEIGHT_DECAY = 0.02
PATIENCE = 4


def _make_edges(S0, nbins=NBINS):
    q = np.linspace(0.0, 1.0, nbins + 1)
    e = np.empty((S0.shape[1], nbins + 1), np.float32)
    for j in range(S0.shape[1]):
        e[j] = np.quantile(S0[:, j], q)
    return e


def _ple(x, edges, nbins=NBINS):
    """Piecewise-linear encoding. Each scalar becomes nbins entries computed from Xi quantile edges."""
    B, D = x.shape
    b = (x.unsqueeze(-1) >= edges[:, 1:].unsqueeze(0)).sum(-1).clamp_(0, nbins - 1).long()
    di = torch.arange(D, device=x.device).unsqueeze(0)
    lo = edges[di, b]
    hi = edges[di, b + 1]
    delta = hi - lo
    safe = torch.where(delta.abs() > 1e-7, delta, torch.ones_like(delta))
    frac = torch.where(delta.abs() > 1e-7, (x - lo) / safe, torch.zeros_like(x)).clamp(0.0, 1.0)
    k = torch.arange(nbins, device=x.device).view(1, 1, nbins)
    b3 = b.unsqueeze(-1)
    f3 = frac.unsqueeze(-1)
    out = (k < b3).to(x.dtype) + (k == b3).to(x.dtype) * f3
    return out.reshape(B, D * nbins)


class _BELinear(nn.Module):
    """BatchEnsemble linear layer: shared matrix plus member-wise input/output multiplicative adapters."""

    def __init__(self, din, dout, members):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout, din))
        self.bias = nn.Parameter(torch.zeros(dout))
        self.r = nn.Parameter(torch.empty(members, din))
        self.s = nn.Parameter(torch.empty(members, dout))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(max(1, din))
        nn.init.uniform_(self.r, 1.0 - bound, 1.0 + bound)
        nn.init.uniform_(self.s, 1.0 - bound, 1.0 + bound)

    def forward(self, x):
        y = F.linear(x * self.r.unsqueeze(1).to(x.dtype), self.weight, None)
        y = y * self.s.unsqueeze(1).to(y.dtype)
        return y + self.bias.to(y.dtype)


class _TabM(nn.Module):
    def __init__(self, d_in, cards, members=MEMBERS, width=WIDTH, depth=DEPTH, p=DROPOUT):
        super().__init__()
        self.members = members
        self.p = p
        self.embs = nn.ModuleList([nn.Embedding(c, min(8, c)) for c in cards])
        dims = [d_in + sum(e.embedding_dim for e in self.embs)] + [width] * depth
        self.body = nn.ModuleList([_BELinear(dims[i], dims[i + 1], members) for i in range(depth)])
        with torch.no_grad():  # random signs make the members different from the first step
            self.body[0].r.copy_(torch.randint(0, 2, self.body[0].r.shape).float() * 2 - 1)
        self.head = _BELinear(width, 1, members)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_cont, c):
        parts = [x_cont] + [e(c[:, k]) for k, e in enumerate(self.embs)]
        x = torch.cat(parts, 1)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.half()
        x = x.unsqueeze(0)
        for layer in self.body:
            x = layer(x)
            x = F.silu(x)
            x = F.dropout(x, p=self.p, training=self.training)
        return self.head(x).squeeze(-1)  # [members, batch]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # Split off evidence columns behind the raw columns, exactly as in X-50.
    raw_d = max(num + cat) + 1
    E = [X[:, raw_d:] for X in [Xi, Xv] + list(others)]
    E = [np.hstack([e, e.sum(1, keepdims=True)]) if e.shape[1] else e for e in E]
    evidence_columns = int(E[0].shape[1]) if E else 0
    Xi, Xv, others = Xi[:, :raw_d], Xv[:, :raw_d], [X[:, :raw_d] for X in others]

    Xs = [Xi, Xv] + list(others)
    T, Ccnt, _names = features(Xi, yi, Xv, others, num, cat, seed)

    # Evidence plus its row sum joins the encodings, so it enters both the
    # additive start and the TabM scalar inputs (then encoded by _ple).
    T = [np.hstack([t, e]).astype(np.float32) for t, e in zip(T, E)]
    del E

    s = _start(T, yi, seed)
    start_auc = auc(yv, sigmoid(s[1]))

    S = [np.ascontiguousarray(np.hstack([t, X[:, num]]), dtype=np.float32) for t, X in zip(T, Xs)]
    del T, Ccnt

    edges_np = _make_edges(S[0], NBINS)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"

    edges = torch.tensor(edges_np, dtype=torch.float32, device=dev)
    ST = [torch.tensor(a, dtype=torch.float32, device=dev) for a in S]
    del S

    cards = [int(Xi[:, j].max()) + 2 for j in cat]
    CT = [torch.tensor(np.stack([np.clip(X[:, j] + 1, 0, k - 1) for j, k in zip(cat, cards)], axis=1),
                       dtype=torch.long, device=dev) for X in Xs]
    BT = [torch.tensor(b, dtype=torch.float32, device=dev) for b in s]
    del s

    Y = torch.tensor(yi, dtype=torch.float32, device=dev)
    d_in = int(ST[0].shape[1]) * NBINS

    torch.manual_seed(int(seed))
    if is_cuda:
        torch.cuda.manual_seed_all(int(seed))

    model = _TabM(d_in, cards).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    def score_avg(k, bs=EVAL_BATCH):
        model.eval()
        res = []
        nk = ST[k].shape[0]
        with torch.no_grad():
            for a in range(0, nk, bs):
                xb = _ple(ST[k][a:a + bs], edges, NBINS)
                cb = CT[k][a:a + bs]
                sb = BT[k][a:a + bs]
                with torch.autocast(dev.type, torch.float16 if is_cuda else torch.bfloat16, enabled=is_cuda):
                    z = model(xb, cb)
                    p = torch.sigmoid(z + sb.unsqueeze(0)).mean(0)
                res.append(p.detach().float().cpu().numpy())
        return np.concatenate(res) if res else np.zeros(0, dtype=np.float32)

    best = float(start_auc)
    best_ep = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad = 0
    ep = 0
    n = len(Y)

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=dev)
        for a in range(0, n, TRAIN_BATCH):
            idx = perm[a:a + TRAIN_BATCH]
            xb = _ple(ST[0][idx], edges, NBINS)
            cb = CT[0][idx]
            sb = BT[0][idx]
            yb = Y[idx]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, torch.float16 if is_cuda else torch.bfloat16, enabled=is_cuda):
                z = model(xb, cb)
                logits = z + sb.unsqueeze(0)
                loss = F.binary_cross_entropy_with_logits(logits, yb.unsqueeze(0).expand_as(logits))

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        v = float(auc(yv, score_avg(1)))
        if v > best:
            best, best_ep, bad = v, ep + 1, 0
            best_state = {k: u.detach().clone() for k, u in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    preds = [score_avg(k + 2) for k in range(len(others))]
    info = dict(best_epoch=best_ep, best_auc_inner=round(best, 6),
                start_auc_inner=round(float(start_auc), 6), epochs_run=ep + 1,
                device=str(dev), members=MEMBERS, scalar_dims=int(ST[0].shape[1]),
                ple_dims=int(d_in), evidence_columns=evidence_columns)
    return preds, info


if __name__ == "__main__":
    main()
