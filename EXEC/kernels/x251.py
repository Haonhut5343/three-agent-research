"""X-251 (lane B): screen of X-250 on fold 0, one network per core, four shapes side by side. CPU, no upload. Built by EXEC/kernels/x251_make.py.
What counts: gain on P-10 own and X-63 at fixed weights on fold 0, as in EXEC/partial.py. Bar: +0.00003 on P-10 own."""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "dev"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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



from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x250_set_generator"
PIP = []
SEEDS = 4
FAST = os.environ.get("GENTF_FAST") == "1"
FILM = False
DIM, WIDE, BLOCKS, DROP, EPOCHS, BATCH, LR, INFER, EMA, ORDERS = (32, 64, 1, 0.0, 6, 256, 5e-3, 2048, 0.98, 4) if FAST else (128, 256, 2, 0.0, 12, 1024, 3e-3, 1024, 0.999, 8)


class Tokens:
    """Columns to small integer codes. Levels come from the training rows, unseen values take the nearest level. Same code as X-63."""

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
        if kind == "long":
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


def _orders(field, q, seed):
    """Random column orders of network q, each followed by its reverse, so every pair of columns is read in both directions. Tokens of one column stay together."""
    k = max(field) + 1; rng = np.random.RandomState(9100 + q + 10 * int(seed)); cols = []
    for _ in range(ORDERS // 2):
        o = rng.permutation(k).tolist(); cols += [o, o[::-1]]
    return np.array([[t for c in o for t, f in enumerate(field) if f == c] for o in cols])


class Block(nn.Module):
    def __init__(self, dim, wide, film):
        super().__init__()
        self.norm, self.up, self.down, self.drop = nn.LayerNorm(dim), nn.Linear(dim, wide), nn.Linear(wide, dim), nn.Dropout(DROP)
        self.film = nn.Parameter(torch.zeros(2, wide)) if film else None  # the class may switch hidden units on and off

    def forward(self, x, y):
        u = F.gelu(self.up(self.norm(x)))
        if self.film is not None:
            u = u * (1.0 + self.film[y][:, None])
        return x + self.down(self.drop(u) if DROP else u)


class Net(nn.Module):
    def __init__(self, sizes, orders, dim=None, wide=None, blocks=None, film=None):
        super().__init__()
        DIM_, wide, blocks, film = dim or DIM, wide or WIDE, blocks or BLOCKS, FILM if film is None else film
        k, off = len(sizes), np.concatenate([[0], np.cumsum(sizes)]); V = int(off[-1])
        self.sizes, self.at = [int(s) for s in sizes], [int(o) for o in off]
        self.tok, self.cls, self.slot, self.gate = nn.Embedding(V, DIM_), nn.Embedding(2, DIM_), nn.Embedding(k, DIM_), nn.Embedding(k, DIM_)
        nn.init.normal_(self.tok.weight, std=0.3); nn.init.normal_(self.cls.weight, std=0.3); nn.init.normal_(self.slot.weight, std=0.3); nn.init.zeros_(self.gate.weight)
        self.blocks = nn.ModuleList([Block(DIM_, wide, film) for _ in range(blocks)]); self.norm = nn.LayerNorm(DIM_)
        self.W, self.b = nn.Parameter(torch.randn(V, DIM_) * 0.02), nn.Parameter(torch.zeros(V))
        self.register_buffer("off", torch.tensor(off[:-1], dtype=torch.long), persistent=False)
        o = torch.tensor(orders, dtype=torch.long); self.register_buffer("before", (o.argsort(1)[:, None, :] < o.argsort(1)[:, :, None]).float(), persistent=False)  # order x token x token in its prefix

    def forward(self, x, y, m):
        """x: codes, y: class, m: ONE order for the batch. Log-likelihood of every token, in the order of the columns."""
        e = self.tok(x + self.off)
        h = torch.matmul(self.before[m], e) + self.cls(y)[:, None]  # sum over the prefix
        h = h / self.before[m].sum(1).add(1.0).sqrt()[None, :, None]
        h = h * (1.0 + self.gate.weight) + self.slot.weight
        for b in self.blocks:
            h = b(h, y)
        h = self.norm(h)
        return torch.stack([-F.cross_entropy(F.linear(h[:, q], self.W[a:a + s], self.b[a:a + s]), x[:, q], reduction="none") for q, (a, s) in enumerate(zip(self.at, self.sizes))], 1)


def _train(X, Y, sizes, orders, seed, dev, epochs=None, **shape):
    epochs = epochs or EPOCHS
    with _LOCK:
        torch.manual_seed(seed); net = Net(sizes, orders, **shape).to(dev)
    g = torch.Generator(device=dev).manual_seed(seed + 1)
    batch = min(BATCH, len(X)); per = len(X) // batch
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=epochs * per + 1, pct_start=0.05)
    ps = list(net.parameters()); ema = [p.detach().clone() for p in ps]; step, t0 = 0, time.time()
    for ep in range(epochs):
        perm, tot = torch.randperm(len(X), device=dev, generator=g), 0.0
        for s in range(per):
            i = perm[s * batch:(s + 1) * batch]; loss = 0
            for part in i.chunk(4):  # four orders in one step
                loss = loss - net(X[part], Y[part], int(torch.randint(0, len(orders), (1,), generator=g, device=dev))).sum() / (len(i) * X.shape[1])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sch.step(); step += 1; tot += loss.item()
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in ps], 1.0 - min(EMA, (1.0 + step) / (10.0 + step)))
        print(f"  seed {seed} epoch {ep + 1} loss {tot / per:.5f} {time.time() - t0:.0f} s", flush=True)
    with torch.no_grad():
        for p, e in zip(ps, ema):
            p.copy_(e)
    return net.eval()


def _evidence(net, X, dev, orders):
    out = []
    with torch.no_grad():
        for a in range(0, len(X), INFER):
            z = X[a:a + INFER]; one = torch.ones(len(z), dtype=torch.long, device=dev); acc = 0
            for m in range(orders):
                acc = acc + net(z, one, m) - net(z, 0 * one, m)
            out.append((acc / orders).cpu().numpy())
    return np.concatenate(out)


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


import threading
_LOCK = threading.Lock()


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.int64)  # fixed length, no holdout
    others = [np.asarray(z) for z in others]; tok = Tokens().fit(X, num); C = tok.transform(X)
    prior = float(np.log(y.mean() / (1 - y.mean())))
    cards = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]; workers = cards * 2 or [torch.device("cpu")] * max(1, os.cpu_count() or 1)
    if not cards:
        torch.set_num_threads(1)

    def work(q):
        dev = workers[q % len(workers)]
        if not cards:
            torch.set_num_threads(1); torch.set_flush_denormal(True)
        T, Y = [torch.from_numpy(z).to(dev) for z in [C] + coded], torch.from_numpy(y).to(dev)
        net = _train(T[0], Y, tok.sizes, _orders(tok.field, q, seed), int(seed) * 100 + q, dev)
        return [_evidence(net, z, dev, ORDERS) for z in T[1:]]

    coded = [tok.transform(z) for z in others]
    with ThreadPoolExecutor(len(workers)) as pool:
        parts = list(pool.map(work, range(SEEDS)))
    fields = [sum(p[i] for p in parts) / SEEDS for i in range(len(others))]
    singles = [round(auc(LABELS, p[0].sum(1, dtype=np.float64)), 6) for p in parts] if LABELS is not None and len(LABELS) == len(others[0]) else []
    info = dict(fields=fields, tokens=len(tok.sizes), levels=int(sum(tok.sizes)), seeds=SEEDS, workers=len(workers), rows=len(X), single_auc=str(singles)[:78])
    return [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields], info


LABELS = None  # a screen script may set the labels of the scored fold here, only for printing the AUC of single networks

SHAPES = [dict(tag="base", epochs=12), dict(tag="film", epochs=12, film=True), dict(tag="wide", epochs=12, dim=160, wide=320, blocks=2), dict(tag="deep", epochs=12, blocks=4)]


def zs(p):
    from scipy.stats import norm
    return norm.ppf((rankdata(p) - 0.5) / len(p))


def screen():
    root, out = os.environ.get("SCREEN_IN", "/kaggle/input"), os.environ.get("SCREEN_OUT", "/kaggle/working"); t0 = time.time()
    data = os.path.dirname(glob.glob(root + "/**/playground-series-s6e12/train.csv", recursive=True)[0]); train = pd.read_csv(data + "/train.csv"); test = pd.read_csv(data + "/test.csv", nrows=1000)
    y = (train.attrition == "Yes").to_numpy(int); fold = np.empty(len(y), int)
    for f, (_, v) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[v] = f
    X, _, num, cat = encode(train, test); tr, va = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0); tok = Tokens().fit(X[tr], num); C, V = tok.transform(X[tr]), tok.transform(X[va]); yv = y[va]
    one = lambda n: sorted(glob.glob(root + "/**/" + n + "_oof.csv", recursive=True))[0]; base = {n: zs(pd.read_csv(one(n)).set_index("id").loc[train.id.to_numpy()[va]].p_yes.to_numpy()) for n in ("x63_gentf_split", "p10_own_0.0001")}
    torch.set_num_threads(1); print("cores", os.cpu_count(), "tokens", len(tok.sizes), "levels", sum(tok.sizes), "rows", len(C), flush=True); dev = torch.device("cpu"); res = dict(experiment="X-251", submitted=False, fold=0, shapes={})

    def gains(s):
        q = zs(s); r = dict(auc=round(auc(yv, s), 6))
        for n, b in base.items():
            a = auc(yv, b); r[n] = dict(auc=round(a, 6), corr=round(float(np.corrcoef(q, b)[0, 1]), 4), gain={str(w): round(auc(yv, (1 - w) * b + w * q) - a, 6) for w in (0.05, 0.1, 0.2, 0.3)})
        return r

    def work(q):
        torch.set_num_threads(1); torch.set_flush_denormal(True); s = dict(SHAPES[q]); tag, ep = s.pop("tag"), s.pop("epochs"); t = time.time()
        net = _train(torch.from_numpy(C), torch.from_numpy(y[tr]), tok.sizes, _orders(tok.field, q, 1001), 100100 + q, dev, epochs=1 if FAST else ep, **s); e = _evidence(net, torch.from_numpy(V), dev, ORDERS)
        res["shapes"][tag] = dict(gains(e.sum(1, dtype=float)), minutes=round((time.time() - t) / 60, 1)); print(tag, json.dumps(res["shapes"][tag]), flush=True); np.savez_compressed(f"{out}/x251_{tag}_fold0.npz", fva=e); json.dump(res, open(f"{out}/x251_result.json", "w"), indent=1); return e

    with ThreadPoolExecutor(4) as pool:
        E = list(pool.map(work, range(len(SHAPES))))
    res["mean_of_all"] = gains(sum(E).sum(1, dtype=float)); res["minutes"] = round((time.time() - t0) / 60, 1); json.dump(res, open(f"{out}/x251_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


screen()
