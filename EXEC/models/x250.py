"""X-250: generative set network on the tokens of X-63, no attention. Cheap enough for a CPU.

Every token is one vector. The prefix of a token is the SUM of the vectors of the class and of all tokens before it, so the network sees a set and the order of the
prefix does not matter. A small residual network per position (shared, told by a slot vector which token comes next) gives the distribution of the next token.
Score = prior + sum over tokens of log p(token | prefix, class 1) - log p(token | prefix, class 0), averaged over orders and networks, as in X-63.
Tokens and orders are those of X-63. Every row draws one of the orders of its network. One worker process thread per core, one network each.
"""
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
