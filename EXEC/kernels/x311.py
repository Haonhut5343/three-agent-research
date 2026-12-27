"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "b6aa83e6124a"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
FOLDS = ""  # build_kernel.py x71#0+1 sets this: folds to train in this run, see --folds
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
    if Fo is not None and len(list(fold_list)) == 5:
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
    ap.add_argument("--folds", default=FOLDS, help="'0,1' trains these folds only and stops, '0+1' starts one process per card, 'merge' takes finished folds from the inputs")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if "+" in a.folds:
        same = ["--out", a.out, "--seed", str(a.seed)] + (["--data", a.data] if a.data else []) + (["--ref", a.ref] if a.ref else []) + (["--any-data"] if a.any_data else [])
        ps = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), *same, "--folds", part], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g, part in enumerate(a.folds.split("+"))]
        codes = [p.wait() for p in ps]
        print("PARTS", a.folds, "exit codes", codes, flush=True)
        assert not any(codes), "a part failed"
        return
    if a.folds == "merge":
        for p in glob.glob(f"/kaggle/input/**/{NAME}_s{a.seed}_fold*_bag*.npz", recursive=True):
            shutil.copy(p, a.out)
        got = glob.glob(f"{a.out}/{NAME}_s{a.seed}_fold*_bag*.npz")
        assert len(got) == 5 * BAGS * HALVES, f"{len(got)} finished folds found"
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
    if a.folds and a.folds != "merge":
        run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, [int(f) for f in a.folds.split(",")])
        print("FOLDS DONE", a.folds, round((time.time() - t0) / 60, 1), "minutes", flush=True)
        return
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x311 ----
"""X-311: X-300 plus a fixed class ratio of the second token of a number given its first token, so exact values keep their own signal.

X-320 and X-230 (lane B) agree: exact values carry real class signal, most of all exact incomes, and the split tokens lose a part of it. X-300
starts from the marginal class ratio of every token. Here the decimal digit and the rest of a long number get log p(token | first, Yes) -
log p(token | first, No), counted in the training rows and shrunk towards the marginal ratio by the variance beyond counting noise (one variance
per column). Everything else is X-300.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x311_exact_ratio"
PIP = []
SEEDS = 4
FAST = os.environ.get("GENTF_FAST") == "1"
if FAST:
    SEEDS, DIM, LAYERS, HEADS, DROP, EPOCHS, BATCH, LR, INFER, EMA = 2, 24, 1, 2, 0.1, 3, 128, 3e-3, 1024, 0.99
else:
    DIM, LAYERS, HEADS, DROP, EPOCHS, BATCH, LR, INFER, EMA = 192, 4, 6, 0.1, 20, 1024, 2e-3, 4096, 0.999


class Tokens:
    """Columns to small integer codes. Levels come from the training rows, unseen values take the nearest level."""

    def fit(self, X, num):
        self.kind, self.levels, self.field = [], [], []
        levels = {j: len(np.unique(X[:, j])) for j in num}
        for j in range(X.shape[1]):
            decimal = j in levels and bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6))
            self.kind.append("decimal" if decimal else "long" if levels.get(j, 0) > 1000 else "plain")
        for j in range(X.shape[1]):
            for p in self.parts(X[:, j], self.kind[j]):
                self.levels.append(np.unique(p)); self.field.append(j)
        self.sizes = [len(v) for v in self.levels]
        return self

    @staticmethod
    def parts(x, kind):
        if kind == "decimal":
            v = np.round(x * 10).astype(np.int64)
            return [v // 10, v % 10]
        if kind == "long":  # leading three digits and the rest, with the number of digits kept apart
            v = np.maximum(np.round(x).astype(np.int64), 0)
            ten = 10 ** np.maximum(np.floor(np.log10(np.maximum(v, 1))).astype(np.int64) - 2, 0)
            return [v // ten + 10000 * ten, v % ten + 10000 * ten]
        return [np.round(x).astype(np.int64)]

    def transform(self, X):
        P = [p for j in range(X.shape[1]) for p in self.parts(X[:, j], self.kind[j])]
        out = np.empty((len(X), len(P)), np.int64)
        for q, (p, v) in enumerate(zip(P, self.levels)):
            i = np.clip(np.searchsorted(v, p), 0, len(v) - 1); lo = np.maximum(i - 1, 0)
            out[:, q] = np.where(np.abs(v[lo] - p) < np.abs(v[i] - p), lo, i)
        return out


def _orders(field, strength, q, seed=0):
    """Four column orders for network q. Tokens of one column stay together, integer part first."""
    k = max(field) + 1
    strong = np.argsort(-strength, kind="stable").tolist()
    rng = np.random.RandomState(8800 + q + 10 * int(seed))
    if q == 0:
        cols = [list(range(k)), list(range(k))[::-1], strong, strong[::-1]]
    else:
        cols = [list(range(k))[::-1]] + [rng.permutation(k).tolist() for _ in range(3)]
    return np.array([[t for c in o for t, f in enumerate(field) if f == c] for o in cols])


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv, self.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.ff = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Dropout(DROP), nn.Linear(4 * DIM, DIM))
        self.drop = nn.Dropout(DROP)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=DROP if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, DIM)))
        return x + self.drop(self.ff(self.n2(x)))


class Net(nn.Module):
    def __init__(self, sizes, orders, ratios, mean, pairs):
        super().__init__()
        k, off = len(sizes), np.concatenate([[2], 2 + np.cumsum(sizes)])  # ids 0 and 1 are the class
        V = int(off[-1])
        self.tok, self.slot, self.pos, self.ord = nn.Embedding(V, DIM), nn.Embedding(k, DIM), nn.Embedding(k, DIM), nn.Embedding(len(orders), DIM)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm, self.head = nn.LayerNorm(DIM), nn.Linear(DIM, V)
        mask = torch.full((k, V), -1e4)
        for c in range(k):
            mask[c, off[c]:off[c + 1]] = 0
        self.register_buffer("mask", mask, persistent=False)
        self.start, self.mean, self.dproj = nn.Parameter(torch.zeros(DIM)), float(mean), nn.Linear(DIM, DIM, bias=False)
        nn.init.zeros_(self.dproj.weight)
        self.register_buffer("dbias", torch.tensor(np.concatenate([[0.0, 0.0]] + ratios), dtype=torch.float32), persistent=False)
        G, par = np.zeros((V, V), np.float32), np.full(k, -1)  # row: first token, columns: levels of the second token
        for c, table in pairs.items():
            G[off[c - 1]:off[c], off[c]:off[c + 1]] = table; par[c] = c - 1
        self.register_buffer("G", torch.tensor(G), persistent=False)
        self.register_buffer("par", torch.tensor(par, dtype=torch.long), persistent=False)
        self.register_buffer("off", torch.tensor(off[:-1], dtype=torch.long), persistent=False)
        self.register_buffer("orders", torch.tensor(orders, dtype=torch.long), persistent=False)

    def forward(self, x, y, m):
        """x: codes, y: class, m: order of every row. Log-likelihood of every token, without y the log-likelihood ratio, in the order of the columns."""
        o = self.orders[m]
        t = torch.gather(x + self.off, 1, o)
        h = torch.cat([self.start.expand(len(t), 1, -1), self.tok(t[:, :-1])], 1) + self.slot(o) + self.pos.weight + self.ord(m)[:, None]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h); z = self.head(h).float() + self.mask[o]
        d = F.linear(self.dproj(h), self.head.weight).float() + self.dbias
        p = self.par[o]; d = d + self.G[torch.where(p >= 0, torch.gather(x + self.off, 1, p.clamp(min=0)), 0)]  # row 0 (a class id) is zero
        nll = lambda u: F.cross_entropy(u.flatten(0, 1), t.flatten(), reduction="none").view(t.shape)
        ll = nll(z - self.mean * d) - nll(z + (1.0 - self.mean) * d) if y is None else -nll(z + (y.float() - self.mean)[:, None, None] * d)
        return torch.zeros_like(ll).scatter(1, o, ll)


def _amp(dev):
    return torch.autocast(dev.type, torch.float16 if dev.type == "cuda" else torch.bfloat16, enabled=dev.type == "cuda")


def _train(X, Y, sizes, orders, ratios, mean, pairs, seed, dev):
    with _LOCK:  # networks of one card start one after another, so every seed gives the same start
        torch.manual_seed(seed)
        net = Net(sizes, orders, ratios, mean, pairs).to(dev)
    g = torch.Generator(device=dev).manual_seed(seed + 1)
    batch = min(BATCH, len(X)); per = len(X) // batch
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * per + 1, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ps = list(net.parameters()); ema = [p.detach().clone() for p in ps]; step = 0
    for ep in range(EPOCHS):
        perm, tot = torch.randperm(len(X), device=dev, generator=g), 0.0
        for s in range(per):
            i = perm[s * batch:(s + 1) * batch]
            with _amp(dev):
                loss = -net(X[i], Y[i], torch.randint(0, len(orders), (batch,), device=dev, generator=g)).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(ps, 1.0)
            scaler.step(opt); scaler.update(); sch.step(); step += 1
            d = min(EMA, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in ps], 1.0 - d)
        if ep in (0, EPOCHS // 2, EPOCHS - 1):
            print(f"  seed {seed} epoch {ep + 1} loss {loss.item():.5f}", flush=True)
    with torch.no_grad():
        for p, e in zip(ps, ema):
            p.copy_(e)
    return net.eval()


def _evidence(net, X, dev):
    """Rows x tokens: log-likelihood ratio, averaged over the orders of this network."""
    out = []
    with torch.no_grad(), _amp(dev):
        for a in range(0, len(X), INFER):
            z = X[a:a + INFER]; one = torch.ones(len(z), dtype=torch.long, device=dev); acc = 0
            for m in range(len(net.orders)):
                acc = acc + net(z, None, m * one)
            out.append((acc / len(net.orders)).cpu().numpy())
    return np.concatenate(out)


def _ratio(v, y, n, ordered):
    """log P(value | 1) - log P(value | 0): a kernel curve for ordered values, plus the share of the rest that exceeds counting noise."""
    n1 = np.bincount(v[y == 1], minlength=n).astype(np.float64)
    n0 = np.bincount(v[y == 0], minlength=n).astype(np.float64)
    gap = np.log(n1.sum()) - np.log(n0.sum())
    curve = np.zeros(n)
    if ordered and n > 5:
        i = np.arange(n)
        K = np.exp(-0.5 * ((i[:, None] - i[None, :]) / max(1.0, n / 50.0)) ** 2)
        curve = np.log(K @ n1 + 0.5) - np.log(K @ n0 + 0.5) - gap
    raw, var = np.log(n1 + 0.5) - np.log(n0 + 0.5) - gap, 1.0 / (n1 + 0.5) + 1.0 / (n0 + 0.5)
    rest, w = raw - curve, 1.0 / var
    tau2 = max(0.0, float((w * (rest ** 2 - var)).sum() / w.sum()))
    return curve + rest * tau2 / (tau2 + var)


def _pair_ratio(u, v, y, nu, nv, ratio):
    """First token u, second token v: what log P(v | u, 1) - log P(v | u, 0) adds to the marginal ratio of v, shrunk. nu x nv."""
    n1, n0 = np.bincount((u * nv + v)[y == 1], minlength=nu * nv).reshape(nu, nv) + 0.0, np.bincount((u * nv + v)[y == 0], minlength=nu * nv).reshape(nu, nv) + 0.0
    m1, m0 = n1.sum(1, keepdims=True), n0.sum(1, keepdims=True); q = np.exp(ratio)
    f0 = (n0 + n1 / np.maximum(q, 1e-3) + 0.5) / (m0 + m1 + 0.5 * nv)  # smooth guess of the shares without own class signal
    base = ratio - np.log((f0 * q).sum(1, keepdims=True) / f0.sum(1, keepdims=True))
    e1, e0 = m1 * f0 * np.exp(base), m0 * f0  # expected counts when only the marginal ratio holds
    var = 1.0 / np.maximum(e1, 0.5) + 1.0 / np.maximum(e0, 0.5)
    raw = np.log((n1 + 0.5) / (e1 + 0.5)) - np.log((n0 + 0.5) / (e0 + 0.5)); use = (n1 + n0 >= 20) & (e1 >= 3); w = 1.0 / var
    tau2 = max(0.0, float((w * (raw ** 2 - var))[use].sum() / max(1e-9, w[use].sum())))
    return np.where(n1 + n0 > 0, raw * tau2 / (tau2 + var), 0.0), tau2


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


import threading
_LOCK = threading.Lock()


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.int64)  # fixed length, no holdout
    others = [np.asarray(z) for z in others]
    tok = Tokens().fit(X, num); C = tok.transform(X)
    strength = np.zeros(X.shape[1])  # spread of the class log ratio over the levels, training rows only
    for q, j in enumerate(tok.field):
        n1, n0 = np.bincount(C[y == 1, q], minlength=tok.sizes[q]) + 0.5, np.bincount(C[y == 0, q], minlength=tok.sizes[q]) + 0.5
        r, w = np.log(n1 / n1.sum()) - np.log(n0 / n0.sum()), (n1 + n0) / (n1 + n0).sum()
        strength[j] += (w * (r - (w * r).sum()) ** 2).sum()
    first = [q == 0 or tok.field[q] != tok.field[q - 1] for q in range(len(tok.field))]  # decimals and the rest of long numbers are not ordered
    ratios = [_ratio(C[:, q], y, tok.sizes[q], j in num and first[q]) for q, j in enumerate(tok.field)]
    pairs, tau = {}, {}
    for q in range(1, len(tok.field)):
        if not first[q]:
            pairs[q], t2 = _pair_ratio(C[:, q - 1], C[:, q], y, tok.sizes[q - 1], tok.sizes[q], ratios[q]); tau[int(tok.field[q])] = round(t2 ** 0.5, 3)
    print("  sd of the exact-value ratios by column", tau, flush=True)
    prior = float(np.log(y.mean() / (1 - y.mean())))
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    if len(devs) == 1 and devs[0].type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9:
        devs = devs * 2  # one large card trains two networks side by side

    def work(g):
        dev, acc = devs[g], None
        T, Y = [torch.from_numpy(tok.transform(z)).to(dev) for z in [X] + others], torch.from_numpy(y).to(dev)
        for q in range(g, SEEDS, len(devs)):
            net = _train(T[0], Y, tok.sizes, _orders(tok.field, strength, q, seed), ratios, float(y.mean()), pairs, int(seed) * 100 + q, dev)
            f = [_evidence(net, z, dev) for z in T[1:]]
            acc = f if acc is None else [a + b for a, b in zip(acc, f)]
        return acc

    with ThreadPoolExecutor(len(devs)) as pool:
        parts = [p for p in pool.map(work, range(len(devs))) if p is not None]
    fields = [sum(p[i] for p in parts) / SEEDS for i in range(len(others))]
    info = dict(fields=fields, tokens=len(tok.sizes), levels=int(sum(tok.sizes)), seeds=SEEDS, workers=len(devs), rows=len(X))
    return [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields], info


if __name__ == "__main__":
    main()
