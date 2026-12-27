"""X-300: the tokens, orders and recipe of X-63 with the head of X-57: one body for both classes and a class-difference term.

X-63 runs the network once per class and subtracts. Here the body never sees the class. It gives shared logits of the next token plus
(class - mean) times a difference term: a fixed marginal log ratio of every level (kernel curve over ordered levels plus the share of the rest
that exceeds counting noise) and a learned part that reuses the output vectors of the levels. On the old tokens this was the most different
strong member (X-57, X-61, Spearman 0.987 with REF). Only the head and the start token differ from X-63
(scoring in batches of 4096, because two logit tables must fit on a T4).
"""
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x300_split_delta"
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
    def __init__(self, sizes, orders, ratios, mean):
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
        nll = lambda u: F.cross_entropy(u.flatten(0, 1), t.flatten(), reduction="none").view(t.shape)
        ll = nll(z - self.mean * d) - nll(z + (1.0 - self.mean) * d) if y is None else -nll(z + (y.float() - self.mean)[:, None, None] * d)
        return torch.zeros_like(ll).scatter(1, o, ll)


def _amp(dev):
    return torch.autocast(dev.type, torch.float16 if dev.type == "cuda" else torch.bfloat16, enabled=dev.type == "cuda")


def _train(X, Y, sizes, orders, ratios, mean, seed, dev):
    with _LOCK:  # networks of one card start one after another, so every seed gives the same start
        torch.manual_seed(seed)
        net = Net(sizes, orders, ratios, mean).to(dev)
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
    prior = float(np.log(y.mean() / (1 - y.mean())))
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    if len(devs) == 1 and devs[0].type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9:
        devs = devs * 2  # one large card trains two networks side by side

    def work(g):
        dev, acc = devs[g], None
        T, Y = [torch.from_numpy(tok.transform(z)).to(dev) for z in [X] + others], torch.from_numpy(y).to(dev)
        for q in range(g, SEEDS, len(devs)):
            net = _train(T[0], Y, tok.sizes, _orders(tok.field, strength, q, seed), ratios, float(y.mean()), int(seed) * 100 + q, dev)
            f = [_evidence(net, z, dev) for z in T[1:]]
            acc = f if acc is None else [a + b for a, b in zip(acc, f)]
        return acc

    with ThreadPoolExecutor(len(devs)) as pool:
        parts = [p for p in pool.map(work, range(len(devs))) if p is not None]
    fields = [sum(p[i] for p in parts) / SEEDS for i in range(len(others))]
    info = dict(fields=fields, tokens=len(tok.sizes), levels=int(sum(tok.sizes)), seeds=SEEDS, workers=len(devs), rows=len(X))
    return [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields], info
