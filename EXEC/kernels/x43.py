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
CODE = "9e54ad15ba2a"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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
        assert hits, f"missing {name}_fields.npz"
        z = np.load(hits[0]); assert str(z["digest"]) == digest and len(z["oof"]) == len(X) and len(z["test"]) == len(Xt), hits[0]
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


# ---- model x43 ----
"""X-43: bidirectional masked pseudo-likelihood transformer.

Hides arbitrary columns per row during training and conditions every prediction on
the class label. Scoring masks the seven column groups of four partitions and then
fits a two-parameter logistic calibration on Xv. Discriminative fine-tuning scores
one random partition per batch.

Draft by D4 (round 120), reviewed by Claude. Changed: dropout 0.1 and weight decay 0.05, because X-40 showed that more is too much, 14 epochs.
"""
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x43_masked_pseudolikelihood"
PIP = []

FAST = os.environ.get("X43_FAST") == "1" or os.environ.get("GENTF_FAST") == "1"

if FAST:
    DIM, LAYERS, HEADS, DROP = 24, 1, 2, 0.1
    EPOCHS, BATCH, LR = 2, 128, 3e-3
    SMOOTH_H, INFER_BATCH, EMA_DECAY = 8, 256, 0.99
    CHECK_START, CHECK_EVERY, CHECK_N = 1, 1, 2000
    FT_EPOCHS, FT_LR, FT_CHECKS, FT_GEN = 1, 3e-4, 1, 0.01
else:
    DIM, LAYERS, HEADS, DROP = 160, 3, 4, 0.1
    EPOCHS, BATCH, LR = 14, 1024, 1.2e-3
    SMOOTH_H, INFER_BATCH, EMA_DECAY = 16, 4096, 0.999
    CHECK_START, CHECK_EVERY, CHECK_N = 2, 2, 50000
    FT_EPOCHS, FT_LR, FT_CHECKS, FT_GEN = 4, 1.0e-4, 1, 0.01


class Tokens:
    """Exact-value tokens; high-cardinality columns are split into high and low parts."""

    def fit(self, X, num):
        self.num = set(int(j) for j in num)
        self.cols = []
        for j in range(X.shape[1]):
            v = np.unique(X[:, j])
            if len(v) > 1000:
                self.cols.append((j, "hi", np.unique(np.floor(X[:, j] / 100.0))))
                self.cols.append((j, "lo", np.arange(100.0)))
            else:
                self.cols.append((j, "all", v))
        self.sizes = [int(len(c[2])) for c in self.cols]
        self.mu, self.sd = {}, {}
        for j in self.num:
            z = X[:, j].astype(np.float64, copy=False)
            self.mu[j] = float(z.mean())
            sd = float(z.std())
            self.sd[j] = sd if sd > 1e-9 else 1.0
        self.numeric_idx = [
            q for q, (j, _, _) in enumerate(self.cols) if j in self.num
        ]
        return self

    def transform(self, X):
        n, k = len(X), len(self.cols)
        out = np.empty((n, k), np.int64)
        smooth = np.zeros((n, k), np.float32)
        for q, (j, part, v) in enumerate(self.cols):
            xj = X[:, j]
            if part == "hi":
                z = np.floor(xj / 100.0)
            elif part == "lo":
                z = np.floor(xj % 100.0)
            else:
                z = xj
            i = np.searchsorted(v, z)
            i = np.clip(i, 0, len(v) - 1)
            lo = np.maximum(i - 1, 0)
            out[:, q] = np.where(np.abs(v[lo] - z) < np.abs(v[i] - z), lo, i)
            if j in self.num:
                if part == "hi":
                    sc = (z * 100.0 - self.mu[j]) / self.sd[j]
                elif part == "lo":
                    sc = z / 50.0 - 1.0
                else:
                    sc = (z - self.mu[j]) / self.sd[j]
                smooth[:, q] = np.clip(sc, -10.0, 10.0).astype(np.float32)
        return out, smooth


def _make_group_partitions(k, n_parts=4, group_size=4):
    rng = np.random.RandomState(4307)
    parts = []
    for _ in range(n_parts):
        p = rng.permutation(k).tolist()
        parts.append([p[i:i + group_size] for i in range(0, k, group_size)])
    return parts


def _make_pattern(groups, k, dev):
    g = len(groups)
    pat = torch.zeros(2 * g, k, dtype=torch.bool, device=dev)
    for i, cols in enumerate(groups):
        pat[i, cols] = True
        pat[g + i, cols] = True
    return pat


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.proj = nn.Linear(DIM, DIM)
        self.ff = nn.Sequential(
            nn.Linear(DIM, 4 * DIM),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(4 * DIM, DIM),
        )
        self.drop = nn.Dropout(DROP)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (
            self.qkv(self.n1(x))
            .view(b, t, 3, HEADS, DIM // HEADS)
            .permute(2, 0, 3, 1, 4)
        )
        a = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=False,
            dropout_p=DROP if self.training else 0.0,
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, DIM)))
        return x + self.drop(self.ff(self.n2(x)))


class GenTF(nn.Module):
    def __init__(self, sizes, freqs, numeric_idx):
        super().__init__()
        self.sizes = [int(v) for v in sizes]
        self.k = len(self.sizes)
        self.numeric_idx = [int(v) for v in numeric_idx]

        off = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.off = [int(v) for v in off.tolist()]
        total = int(off[-1])

        self.emb = nn.Embedding(total, DIM)
        self.col_emb = nn.Embedding(self.k, DIM)
        self.y_emb = nn.Embedding(2, DIM)
        self.mask_vec = nn.Parameter(torch.zeros(DIM))

        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(DIM)
        self.out = nn.Embedding(total, DIM)
        self.bias = nn.Parameter(
            torch.tensor(np.concatenate(freqs), dtype=torch.float32)
        )

        num_set = set(self.numeric_idx)
        mlps = []
        for q in range(self.k):
            if q in num_set:
                m = nn.Sequential(
                    nn.Linear(1, SMOOTH_H),
                    nn.GELU(),
                    nn.Linear(SMOOTH_H, DIM),
                )
                nn.init.normal_(m[-1].weight, 0.0, 0.02)
                nn.init.zeros_(m[-1].bias)
            else:
                m = nn.Identity()
            mlps.append(m)
        self.mlps = nn.ModuleList(mlps)

        self.register_buffer(
            "shift_buf", torch.tensor(self.off[:-1], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "num_buf", torch.tensor(self.numeric_idx, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "col_buf", torch.arange(self.k, dtype=torch.long),
            persistent=False,
        )

        for e in (self.emb, self.col_emb, self.y_emb):
            nn.init.normal_(e.weight, 0.0, 0.02)
        nn.init.normal_(self.mask_vec, 0.0, 0.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, y, smooth, hidden):
        b = x.shape[0]

        # Hidden values are replaced before the value embedding is formed.
        idx = (x + self.shift_buf).masked_fill(hidden, 0)
        e = self.emb(idx)

        if self.numeric_idx:
            vals = torch.stack(
                [self.mlps[j](smooth[:, j:j + 1]) for j in self.numeric_idx],
                dim=1,
            )
            vis_num = (~hidden.index_select(1, self.num_buf)).unsqueeze(-1)
            vals = vals * vis_num.to(vals.dtype)
            e = e.index_add(1, self.num_buf, vals.to(e.dtype))

        col = self.col_emb(self.col_buf).unsqueeze(0)
        e_vis = e + col
        e_hid = self.mask_vec.view(1, 1, -1) + col
        e = torch.where(hidden.unsqueeze(-1), e_hid, e_vis)
        e = e + self.y_emb(y).unsqueeze(1)

        h = e
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        ll = torch.zeros(b, device=x.device, dtype=torch.float32)
        for q in range(self.k):
            a, z = self.off[q], self.off[q + 1]
            logits = (
                h[:, q] @ self.out.weight[a:z].T + self.bias[a:z]
            ).float()
            lp = -F.cross_entropy(logits, x[:, q], reduction="none")
            ll = ll + torch.where(hidden[:, q], lp, torch.zeros_like(lp))
        return ll


def _run_partition_rows(net, Xb, Sb, pattern, dev):
    """Evaluate both class labels for all groups of one partition on a row batch."""
    b, k = Xb.shape
    g = pattern.shape[0] // 2
    reps = 2 * g

    xrep = Xb.unsqueeze(0).expand(reps, b, k).reshape(reps * b, k)
    srep = Sb.unsqueeze(0).expand(reps, b, k).reshape(reps * b, k)
    mask = pattern.unsqueeze(1).expand(reps, b, k).reshape(reps * b, k)
    yy = torch.cat([
        torch.ones(g * b, dtype=torch.long, device=dev),
        torch.zeros(g * b, dtype=torch.long, device=dev),
    ])

    ll = net(xrep, yy, srep, mask).view(reps, b)
    return ll[:g].sum(0), ll[g:].sum(0)


def _score_raw(net, X, S, dev, partitions):
    """Average the summed grouped LLR over the supplied fixed partitions."""
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    net.eval()
    amp = dev.type == "cuda"
    dtype = torch.float16 if amp else torch.bfloat16
    total = torch.zeros(n, device=dev, dtype=torch.float32)

    with torch.no_grad():
        with torch.autocast(dev.type, dtype=dtype, enabled=amp):
            for groups in partitions:
                pat = _make_pattern(groups, X.shape[1], dev)
                g = len(groups)
                chunk = max(1, INFER_BATCH // max(1, 2 * g))
                for a in range(0, n, chunk):
                    b = min(a + chunk, n)
                    a1, a0 = _run_partition_rows(
                        net, X[a:b], S[a:b], pat, dev
                    )
                    total[a:b] += (a1 - a0).float()

    out = total.detach().cpu().numpy().astype(np.float64)
    return out / float(len(partitions))


def _train(
    X, Y, S, Xc, yc, Sc, sizes, freqs, numeric_idx,
    partitions, prior, seed, dev
):
    torch.manual_seed(seed)
    net = GenTF(sizes, freqs, numeric_idx).to(dev)
    eval_net = GenTF(sizes, freqs, numeric_idx).to(dev)

    batch = min(BATCH, max(1, len(X)))
    steps_per_epoch = max(1, len(X) // batch)
    total_steps = max(2, EPOCHS * steps_per_epoch)

    amp = dev.type == "cuda"
    amp_dtype = torch.float16 if amp else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    decay_params = [p for _, p in net.named_parameters() if p.ndim > 1]
    no_decay_params = [p for _, p in net.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.05},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=LR,
        betas=(0.9, 0.98),
    )
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=total_steps, pct_start=0.1
    )

    ema = {name: p.detach().clone() for name, p in net.named_parameters()}
    rng = np.random.RandomState((int(seed) * 19 + 4307) % (2**31 - 1))
    yc_np = np.asarray(yc).ravel()
    has_two = len(np.unique(yc_np)) > 1

    best = -1.0
    best_state = None
    log = []

    def check(tag):
        nonlocal best, best_state
        eval_net.load_state_dict(ema, strict=True)
        raw = _score_raw(eval_net, Xc, Sc, dev, [partitions[0]])
        v = float(auc(yc_np, raw)) if has_two else 0.0
        log.append(f"{tag}:{v:.5f}")
        if v > best:
            best = v
            best_state = {k: p.detach().clone() for k, p in ema.items()}

    step = 0
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(X), device=dev)
        for s in range(steps_per_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            if len(idx) == 0:
                continue

            yb = Y[idx]
            p_hide = 0.15 + 0.70 * torch.rand(len(idx), device=dev)
            hidden = torch.rand(len(idx), len(sizes), device=dev) < p_hide[:, None]

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                ll = net(X[idx], yb, S[idx], hidden)
                denom = hidden.sum().clamp(min=1)
                loss = -ll.sum() / denom.float()

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()

            step += 1
            d = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for name, p in net.named_parameters():
                    ema[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

        ep1 = ep + 1
        if ep1 >= CHECK_START and (
            (ep1 - CHECK_START) % CHECK_EVERY == 0 or ep1 == EPOCHS
        ):
            check(f"e{ep1}")

    # Discriminative fine-tuning: one random partition per optimizer step.
    net.load_state_dict(best_state or ema, strict=True)
    ema = {name: p.detach().clone() for name, p in net.named_parameters()}
    for g, wd in zip(opt.param_groups, (0.05, 0.0)):
        g.update(weight_decay=wd)
    opt.state.clear()

    ft_steps = max(1, FT_EPOCHS * steps_per_epoch)
    g_ref = max(1, len(partitions[0]))
    rows_per_step = max(1, batch // max(1, 2 * g_ref))
    check_every = max(1, ft_steps // max(1, FT_EPOCHS * FT_CHECKS))

    patterns = [
        _make_pattern(groups, len(sizes), dev) for groups in partitions
    ]

    for st in range(ft_steps):
        for g in opt.param_groups:
            g["lr"] = (
                FT_LR
                * min(1.0, (st + 1) / (0.05 * ft_steps + 1.0))
                * (1.0 - st / float(ft_steps))
            )

        net.train()
        opt.zero_grad(set_to_none=True)
        pidx = int(rng.randint(len(partitions)))
        idx = torch.randint(0, len(X), (rows_per_step,), device=dev)

        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            a1, a0 = _run_partition_rows(
                net, X[idx], S[idx], patterns[pidx], dev
            )
            yb = Y[idx].float()
            loss = (
                F.binary_cross_entropy_with_logits(a1 - a0 + prior, yb)
                - FT_GEN * torch.where(Y[idx] == 1, a1, a0).mean()
            )

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            d = min(0.998, (1.0 + st) / (10.0 + st))
            for name, p in net.named_parameters():
                ema[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

        if (st + 1) % check_every == 0 or st + 1 == ft_steps:
            check(f"d{(st + 1) / float(steps_per_epoch):.2f}")

    if best_state is None:
        best_state = {k: p.detach().clone() for k, p in ema.items()}

    eval_net.load_state_dict(best_state, strict=True)
    eval_net.eval()
    return eval_net, float(best), " ".join(log[-28:])


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _fit_calibration(raw, y):
    """Two-parameter logistic regression: sigmoid(temp * raw + intercept)."""
    raw = np.asarray(raw, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(raw) == 0 or len(np.unique(y)) < 2:
        return 1.0, 0.0

    mu = float(raw.mean())
    sd = float(raw.std())
    if not np.isfinite(sd) or sd < 1e-9:
        return 1.0, 0.0

    u = (raw - mu) / sd
    a, b = 1.0, 0.0  # coefficients on standardized u and intercept

    for _ in range(60):
        eta = np.clip(a * u + b, -30.0, 30.0)
        p = _sigmoid(eta)
        w = np.maximum(p * (1.0 - p), 1e-9)

        ga = float(np.dot(p - y, u))
        gb = float(np.sum(p - y))
        haa = float(np.dot(w, u * u)) + 1e-8
        hab = float(np.dot(w, u))
        hbb = float(np.sum(w)) + 1e-8
        det = haa * hbb - hab * hab
        if not np.isfinite(det) or abs(det) < 1e-12:
            break

        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-7:
            break

    if not (np.isfinite(a) and np.isfinite(b)):
        return 1.0, 0.0

    temp = float(a / sd)
    intercept = float(b - a * mu / sd)
    if not (np.isfinite(temp) and np.isfinite(intercept)):
        return 1.0, 0.0
    return temp, intercept


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xi = np.asarray(Xi)
    Xv = np.asarray(Xv)
    others = [np.asarray(z) for z in others]
    yi_np = np.asarray(yi).ravel()
    yv_np = np.asarray(yv).ravel()

    tok = Tokens().fit(Xi, num)
    data = [tok.transform(Z) for Z in [Xi, Xv] + others]

    t0 = data[0][0]
    n0 = len(t0)
    freqs = []
    for c, sz in enumerate(tok.sizes):
        counts = np.bincount(t0[:, c], minlength=sz)
        freqs.append(np.log((counts + 0.5) / (n0 + 0.5 * float(sz))))

    T = [torch.from_numpy(d[0]).to(dev) for d in data]
    S = [torch.from_numpy(d[1]).to(dev) for d in data]
    Y = torch.tensor(yi_np.astype(np.int64), device=dev)

    p = float(np.mean(yi_np))
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    prior = float(np.log(p / (1.0 - p)))

    partitions = _make_group_partitions(len(tok.sizes), n_parts=4, group_size=4)

    # Checkpoint selection uses a deterministic subset of Xv and one partition.
    nv = len(Xv)
    if nv > 0:
        take = min(nv, CHECK_N)
        rng = np.random.RandomState((int(seed) * 23 + 4307) % (2**31 - 1))
        idx_np = rng.permutation(nv)[:take]
        idx_t = torch.from_numpy(idx_np).to(dev)
        Xc, Sc = T[1][idx_t], S[1][idx_t]
        yc = yv_np[idx_np]
    else:
        Xc, Sc, yc = T[0][:min(len(Xi), CHECK_N)], S[0][:min(len(Xi), CHECK_N)], yi_np[:min(len(Xi), CHECK_N)]

    net, best, log = _train(
        T[0], Y, S[0],
        Xc, yc, Sc,
        tok.sizes, freqs, tok.numeric_idx,
        partitions, prior, int(seed), dev,
    )

    raw_v = _score_raw(net, T[1], S[1], dev, partitions)
    temp, intercept = _fit_calibration(raw_v, yv_np)

    probs = []
    for z, s in zip(T[2:], S[2:]):
        raw = _score_raw(net, z, s, dev, partitions)
        probs.append(_sigmoid(temp * raw + intercept))

    xv_auc = float(auc(yv_np, raw_v)) if len(np.unique(yv_np)) > 1 else 0.0

    info = {
        "inner_auc": round(best, 6),
        "xv_auc": round(xv_auc, 6),
        "temperature": round(temp, 6),
        "intercept": round(intercept, 6),
        "tokens": len(tok.sizes),
        "vocab": int(sum(tok.sizes)),
        "partitions": len(partitions),
        "device": str(dev),
        "log": log,
    }
    return probs, info


if __name__ == "__main__":
    main()
