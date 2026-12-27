"""X-510: masked feed-forward autoregressive network (MADE) with class first, on the split tokens of X-63. Trains on CPU.

Same question as X-63 (which class makes this row more likely, token by token), another body: no attention. Every conditional is a table over
all pairs of tokens (log-linear, one part shared, one part of the class) plus a masked network with two hidden layers. One network has one column order.
Score = prior + sum over tokens of log p(token | prefix, class 1) - log p(token | prefix, class 0), averaged over networks.
"""
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x510_made_split"
PIP = []
SEEDS = 4
FAST = os.environ.get("GENTF_FAST") == "1"
if FAST:
    SEEDS, EMB, HID, DROP, EPOCHS, BATCH, LR, INFER, EMA = 2, 4, 64, 0.1, 6, 128, 5e-3, 1024, 0.99
else:
    EMB, HID, DROP, EPOCHS, BATCH, LR, INFER, EMA = 24, 1024, 0.1, 12, 1024, 2e-3, 8192, 0.999
WD_PAIR = 0.02  # decay of the pair tables, the rest has 0.01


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


class Net(nn.Module):
    """order: token positions in reading order. All masks follow from the rank of a token in this order, the class is always visible."""

    def __init__(self, sizes, order):
        super().__init__()
        k = len(sizes); off = np.concatenate([[0], np.cumsum(sizes)]); V = int(off[-1])
        rank = np.empty(k, np.int64); rank[np.asarray(order)] = np.arange(k)
        slot = np.repeat(np.arange(k), sizes); rv = torch.tensor(rank[slot])                   # reading rank of every vocabulary entry
        self.off = torch.tensor(off[:-1], dtype=torch.long); self.slot = torch.tensor(slot, dtype=torch.long); self.k = k
        self.pair, self.pair_y = nn.Parameter(torch.zeros(V, V)), nn.Parameter(torch.zeros(V, V))
        self.uni, self.uni_y = nn.Parameter(torch.zeros(V)), nn.Parameter(torch.zeros(V))
        self.pmask = (rv[:, None] < rv[None, :]).float()
        self.emb = nn.Parameter(torch.randn(V, EMB) * 0.3)
        re, deg = torch.tensor(rank).repeat_interleave(EMB), torch.arange(HID) % max(k - 1, 1)  # a hidden unit of degree d sees tokens of rank <= d
        self.l1, self.l2, self.l3 = nn.Linear(k * EMB, HID), nn.Linear(HID, HID), nn.Linear(HID, V, bias=False)
        self.m1, self.m2, self.m3 = (re[None, :] <= deg[:, None]).float(), (deg[None, :] <= deg[:, None]).float(), (deg[None, :] < rv[:, None]).float()
        self.y1, self.y2 = nn.Parameter(torch.zeros(HID)), nn.Parameter(torch.zeros(HID))
        self.gate = nn.Parameter(torch.zeros(HID))
        nn.init.normal_(self.l3.weight, std=0.01)

    def forward(self, x, s):
        """x: codes, s: class as -0.5 or 0.5. Log-likelihood of every token, columns in the order of x."""
        t = x + self.off
        z = self.uni + s[:, None] * self.uni_y + F.embedding_bag(t, self.pair * self.pmask, mode="sum") + s[:, None] * F.embedding_bag(t, self.pair_y * self.pmask, mode="sum")
        h = F.gelu(F.linear(self.emb[t].flatten(1), self.l1.weight * self.m1, self.l1.bias) + s[:, None] * self.y1)
        h = F.dropout(h, DROP, self.training)
        h = h + F.gelu(F.linear(h, self.l2.weight * self.m2, self.l2.bias) + s[:, None] * self.y2)
        h = F.dropout(h, DROP, self.training) * (1 + s[:, None] * self.gate)
        z = z + F.linear(h, self.l3.weight * self.m3)
        top = torch.full((len(x), self.k), -1e30).scatter_reduce(1, self.slot.expand(len(x), -1), z.detach(), "amax")
        lse = torch.zeros(len(x), self.k).index_add(1, self.slot, torch.exp(z - top[:, self.slot])).log() + top  # softmax inside every token slot
        return torch.gather(z, 1, t) - lse


def _train(X, Y, sizes, order, seed):
    torch.manual_seed(seed); net = Net(sizes, order); g = torch.Generator().manual_seed(seed + 1)
    batch = min(BATCH, len(X)); per = len(X) // batch; S = Y.float() - 0.5
    pairs = [net.pair, net.pair_y]; rest = [p for p in net.parameters() if all(p is not q for q in pairs)]
    opt = torch.optim.AdamW([dict(params=pairs, weight_decay=WD_PAIR), dict(params=rest, weight_decay=0.01)], lr=LR, betas=(0.9, 0.98))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * per + 1, pct_start=0.05)
    ps = list(net.parameters()); ema = [p.detach().clone() for p in ps]; step, t0 = 0, time.time()
    for ep in range(EPOCHS):
        perm, tot = torch.randperm(len(X), generator=g), 0.0
        for a in range(per):
            i = perm[a * batch:(a + 1) * batch]
            loss = -net(X[i], S[i]).mean(); opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sch.step(); step += 1; tot += loss.item()
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in ps], 1.0 - min(EMA, (1.0 + step) / (10.0 + step)))
        print(f"  seed {seed} epoch {ep + 1} mean loss {tot / per:.5f} sec {time.time() - t0:.0f}", flush=True)
    with torch.no_grad():
        for p, e in zip(ps, ema):
            p.copy_(e)
    return net.eval()


def _evidence(net, X):
    out = []
    with torch.no_grad():
        for a in range(0, len(X), INFER):
            x = X[a:a + INFER]; one = torch.full((len(x),), 0.5); out.append((net(x, one) - net(x, -one)).numpy())
    return np.concatenate(out)


def _order(field, strength, q, seed):
    """Tokens of one column stay together, integer part first. Networks: file order, strongest first, two random orders."""
    k = max(field) + 1
    cols = list(range(k)) if q == 0 else np.argsort(-strength, kind="stable").tolist() if q == 1 else np.random.RandomState(9900 + q + 10 * int(seed)).permutation(k).tolist()
    return [t for c in cols for t, f in enumerate(field) if f == c]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.int64)  # fixed length, no holdout
    tok = Tokens().fit(X, num); C = tok.transform(X); strength = np.zeros(X.shape[1])
    for q, j in enumerate(tok.field):
        n1, n0 = np.bincount(C[y == 1, q], minlength=tok.sizes[q]) + 0.5, np.bincount(C[y == 0, q], minlength=tok.sizes[q]) + 0.5
        r, w = np.log(n1 / n1.sum()) - np.log(n0 / n0.sum()), (n1 + n0) / (n1 + n0).sum()
        strength[j] += (w * (r - (w * r).sum()) ** 2).sum()
    prior = float(np.log(y.mean() / (1 - y.mean()))); T, Y = torch.from_numpy(C), torch.from_numpy(y); Q = [torch.from_numpy(tok.transform(np.asarray(z))) for z in others]
    acc = None
    for q in range(SEEDS):
        net = _train(T, Y, tok.sizes, _order(tok.field, strength, q, seed), int(seed) * 100 + q); f = [_evidence(net, z) for z in Q]
        acc = f if acc is None else [a + b for a, b in zip(acc, f)]
    fields = [a / SEEDS for a in acc]
    info = dict(fields=fields, tokens=len(tok.sizes), levels=int(sum(tok.sizes)), seeds=SEEDS, rows=len(X))
    return [1 / (1 + np.exp(-(f.sum(1, dtype=np.float64) + prior))) for f in fields], info
