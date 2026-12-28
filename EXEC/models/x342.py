"""X-342: numbers digit by digit (X-312) with the recipe of GPT-2 (X-330): original rows first, then one fixed column order per network.

Six networks of X-335 end at the function of X-63 (correlation 0.998), so more small transformers on the same tokens add little. GPT-2 adds because
it reads another way. This network reads digits, most significant first, with one digit vector shared by all columns, and has the recipe of
GPT-2 without its pretrained weights. Needs the original csv as data set or in the data folder.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x342_digits_original"
PIP = []
SEEDS = 4
FAST = os.environ.get("GENTF_FAST") == "1"
if FAST:
    SEEDS, DIM, LAYERS, HEADS, DROP, EPOCHS, BATCH, LR, INFER, EMA = 2, 24, 1, 2, 0.1, 3, 128, 3e-3, 1024, 0.99
    EP_ORIG, LR_ORIG, BS_ORIG = 2, 3e-3, 64
else:
    DIM, LAYERS, HEADS, DROP, EPOCHS, BATCH, LR, INFER, EMA = 192, 4, 6, 0.1, 9, 1024, 1.5e-3, 8192, 0.999
    EP_ORIG, LR_ORIG, BS_ORIG = 60, 1e-3, 64


ORIG_CSV = "employee_attrition_hr_2026.csv"


def _original(k, num, cat):
    """The original rows in the codes of the harness, or None. Labels of competition rows are not read."""
    a = sys.argv; here = [a[a.index("--data") + 1]] if "--data" in a else [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)]
    hits = [p for r in [*here, "/kaggle/input"] for p in glob.glob(f"{r}/**/{ORIG_CSV}", recursive=True)]
    if not hits or not here:
        assert FAST, f"{ORIG_CSV} not found"
        return None
    head = pd.read_csv(os.path.join(here[0], "train.csv")).drop(columns=["id", "attrition"]); d = pd.read_csv(hits[0])
    assert head.shape[1] == k and set(head.columns) <= set(d.columns), "columns differ"
    X = np.empty((len(d), k))
    for j, c in enumerate(head.columns):
        if j in cat:
            lv = {v: i for i, v in enumerate(sorted(head[c].astype(str).unique()))}; X[:, j] = d[c].astype(str).map(lv).fillna(0)
        else:
            X[:, j] = pd.to_numeric(d[c], errors="coerce").fillna(head[c].median())
    y = d["attrition"].astype(str).map({"Yes": 1, "No": 0, "1": 1, "0": 0})
    assert y.notna().all()
    return X, np.array(y, np.int64)


class Tokens:
    """Columns to small integer codes. Levels come from the training rows, unseen values take the nearest level."""

    def fit(self, X, num):
        self.kind, self.levels, self.field, self.digit = [], [], [], []
        for j in range(X.shape[1]):
            decimal = j in num and bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6))
            top = int(np.round(X[:, j].max() * (10 if decimal else 1)))
            self.kind.append((decimal, len(str(max(top, 0))) if j in num and top >= 10 and X[:, j].min() >= 0 else 0))
        for j in range(X.shape[1]):
            for p in self.parts(X[:, j], self.kind[j]):
                self.levels.append(np.unique(p)); self.field.append(j); self.digit.append(self.kind[j][1] > 0)
        self.sizes = [len(v) for v in self.levels]
        return self

    @staticmethod
    def parts(x, kind):
        decimal, n = kind
        v = np.round(x * (10 if decimal else 1)).astype(np.int64)
        if not n:
            return [v]
        v = np.clip(v, 0, 10 ** n - 1)
        return [v // 10 ** (n - 1 - q) % 10 for q in range(n)]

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
    def __init__(self, sizes, orders, digits):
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
        self.register_buffer("digits", torch.tensor(digits, dtype=torch.long), persistent=False)  # level -> shared digit, 10 = none
        self.shared = nn.Embedding(11, DIM)
        self.register_buffer("off", torch.tensor(off[:-1], dtype=torch.long), persistent=False)
        self.register_buffer("orders", torch.tensor(orders, dtype=torch.long), persistent=False)

    def forward(self, x, y, m, o=None):
        """x: codes, y: class, m: order of every row. Log-likelihood of every token, in the order of the columns."""
        own = o is None; o = self.orders[m] if own else o
        t = torch.gather(x + self.off, 1, o)
        p = torch.cat([y[:, None], t[:, :-1]], 1)
        h = self.tok(p) + self.shared(self.digits[p]) + self.slot(o) + self.pos.weight + (self.ord(m)[:, None] if own else 0)
        for blk in self.blocks:
            h = blk(h)
        z = self.head(self.norm(h)).float() + self.mask[o]
        ll = -F.cross_entropy(z.flatten(0, 1), t.flatten(), reduction="none").view(t.shape)
        return torch.zeros_like(ll).scatter(1, o, ll)


def _amp(dev):
    return torch.autocast(dev.type, torch.float16 if dev.type == "cuda" else torch.bfloat16, enabled=dev.type == "cuda")


def _first(net, X, Y, field, seed, dev):
    """Step 1. Columns in a new order for every row, tokens of one column stay together."""
    g = torch.Generator(device=dev).manual_seed(seed + 5); F_ = torch.tensor(field, device=dev); per = len(X) // BS_ORIG
    opt = torch.optim.AdamW(net.parameters(), lr=LR_ORIG, weight_decay=0.01, betas=(0.9, 0.98)); scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR_ORIG, total_steps=EP_ORIG * per + 1, pct_start=0.1)
    inside = torch.arange(len(field), device=dev) / (10.0 * len(field))
    for ep in range(EP_ORIG):
        perm = torch.randperm(len(X), device=dev, generator=g)
        for s in range(per):
            i = perm[s * BS_ORIG:(s + 1) * BS_ORIG]
            o = (torch.rand(len(i), max(field) + 1, device=dev, generator=g).argsort(1).argsort(1)[:, F_] + inside).argsort(1)
            with _amp(dev):
                loss = -net(X[i], Y[i], 0 * i, o).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
    print(f"  seed {seed} original rows done, loss {loss.item():.5f}", flush=True)


def _train(X, Y, sizes, orders, digits, seed, dev, orig=None, field=None):
    with _LOCK:  # networks of one card start one after another, so every seed gives the same start
        torch.manual_seed(seed)
        net = Net(sizes, orders, digits).to(dev)
    if orig is not None:
        _first(net, *orig, field, seed, dev)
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
                acc = acc + net(z, one, m * one) - net(z, 0 * one, m * one)
            out.append((acc / len(net.orders)).cpu().numpy())
    return np.concatenate(out)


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
    orig = _original(X.shape[1], set(num), set(cat))
    digits = np.concatenate([[10, 10]] + [v if d else np.full(len(v), 10) for v, d in zip(tok.levels, tok.digit)])
    prior = float(np.log(y.mean() / (1 - y.mean())))
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    if len(devs) == 1 and devs[0].type == "cuda" and torch.cuda.get_device_properties(0).total_memory > 30e9:
        devs = devs * 2  # one large card trains two networks side by side

    def work(g):
        dev, acc = devs[g], None
        O = None if orig is None else (torch.from_numpy(tok.transform(orig[0])).to(dev), torch.from_numpy(orig[1]).to(dev))
        T, Y = [torch.from_numpy(tok.transform(z)).to(dev) for z in [X] + others], torch.from_numpy(y).to(dev)
        for q in range(g, SEEDS, len(devs)):
            net = _train(T[0], Y, tok.sizes, _orders(tok.field, strength, q // 4, seed)[[q % 4]], digits, int(seed) * 100 + q, dev, O, tok.field)
            f = [_evidence(net, z, dev) for z in T[1:]]
            acc = f if acc is None else [a + b for a, b in zip(acc, f)]
        return acc

    with ThreadPoolExecutor(len(devs)) as pool:
        parts = [p for p in pool.map(work, range(len(devs))) if p is not None]
    fields = [sum(p[i] for p in parts) / SEEDS for i in range(len(others))]
    info = dict(fields=fields, tokens=len(tok.sizes), levels=int(sum(tok.sizes)), original_rows=0 if orig is None else len(orig[0]), seeds=SEEDS, workers=len(devs), rows=len(X))
    return [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields], info
