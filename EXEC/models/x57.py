"""X-57: X-55 with one shared network for both classes and a separate class-difference head.

X-55 runs the network twice, once per class, and subtracts two large log-likelihoods, so the noise of both passes lands in the score. Here
the body never sees the class. It gives shared logits of the next column plus (class - mean) times a difference term. The difference term is a
fixed marginal log ratio of every value (kernel curve over the value order plus an empirical-Bayes share of the rest) and a learned part that
reuses the output vectors of the values, so rare values cannot get free class weights.
Everything else (rows, seeds, epochs, orders, size) equals X-55, so the comparison isolates this change.
"""
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x57_gentf_delta"
PIP = []

FAST = os.environ.get("X34_FAST") == "1" or os.environ.get("GENTF_FAST") == "1"

if FAST:
    DIM, LAYERS, HEADS, DROP = 24, 1, 2, 0.1
    EPOCHS, BATCH, LR = 2, 128, 3e-3
    SMOOTH_H, INFER_BATCH, EMA_DECAY = 8, 256, 0.99
else:
    DIM, LAYERS, HEADS, DROP = 192, 4, 6, 0.1
    EPOCHS, BATCH, LR = 20, 1024, 1.2e-3
    SMOOTH_H, INFER_BATCH, EMA_DECAY = 16, 4096, 0.999

CHECK_START = 1 if FAST else max(1, EPOCHS // 3)
CHECK_EVERY = 1 if FAST else 2


class Tokens:
    """Exact-value tokens; high-cardinality columns are split into floor(x/100) and floor(x%100)."""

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
                sc = (z * 100.0 - self.mu[j]) / self.sd[j] if part == "hi" else z / 50.0 - 1.0 if part == "lo" else (z - self.mu[j]) / self.sd[j]
                smooth[:, q] = np.clip(sc, -10.0, 10.0).astype(np.float32)
        return out, smooth


N_ORDERS, SEEDS = (4, 2) if FAST else (32, 4)


def _make_orders(k):
    orders = []

    def add(p):
        p = [int(x) for x in p]
        if p not in orders:
            orders.append(p)

    add(range(k))
    add(range(k - 1, -1, -1))
    add(list(range(0, k, 2)) + list(range(1, k, 2)))
    add(list(range(1, k, 2)) + list(range(0, k, 2)))
    rng = np.random.RandomState(3408)
    tries = 0
    while len(orders) < N_ORDERS and tries < 1000:
        add(rng.permutation(k).tolist())
        tries += 1
    return orders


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
            q,
            k,
            v,
            is_causal=True,
            dropout_p=DROP if self.training else 0.0,
        )
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, t, DIM)))
        return x + self.drop(self.ff(self.n2(x)))


class GenTF(nn.Module):
    def __init__(self, sizes, orders, freqs, ratios, mean, numeric_idx):
        super().__init__()
        self.sizes = [int(v) for v in sizes]
        self.k = len(self.sizes)
        self.orders = [list(map(int, o)) for o in orders]
        self.numeric_idx = [int(v) for v in numeric_idx]

        off = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.off = [int(v) for v in off.tolist()]
        total = int(off[-1])

        self.emb = nn.Embedding(total, DIM)
        self.next_col = nn.Embedding(self.k, DIM)
        self.start = nn.Embedding(1, DIM)
        self.mean = float(mean)
        self.dproj = nn.Linear(DIM, DIM)
        self.register_buffer("dbias", torch.tensor(np.concatenate(ratios), dtype=torch.float32), persistent=False)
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
            "shift_buf",
            torch.tensor(self.off[:-1], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "order_buf",
            torch.tensor(self.orders, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "num_buf",
            torch.tensor(self.numeric_idx, dtype=torch.long),
            persistent=False,
        )

        for e in (self.emb, self.next_col, self.start):
            nn.init.normal_(e.weight, 0.0, 0.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, y, smooth, order_id):
        """With y: log-likelihood given the class. Without y: log-likelihood ratio of every column."""
        b = x.shape[0]
        e = self.emb(x + self.shift_buf)

        if self.numeric_idx:
            vals = torch.stack(
                [self.mlps[j](smooth[:, j:j + 1]) for j in self.numeric_idx],
                dim=1,
            )
            e = e.index_add(1, self.num_buf, vals.to(e.dtype))

        fixed = isinstance(order_id, int)
        o_list = self.orders[order_id] if fixed else order_id
        o_t = self.order_buf[order_id] if fixed else torch.tensor(order_id, device=x.device)
        e = e.index_select(1, o_t)

        prev = torch.cat([self.start.weight[None].expand(b, 1, -1).to(e.dtype), e[:, :-1, :]], dim=1)
        h = prev + self.next_col(o_t)[None, :, :]

        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        d = self.dproj(h)
        ll = torch.zeros((b, self.k) if y is None else b, device=x.device, dtype=torch.float32)
        for t, c in enumerate(o_list):
            a, z = self.off[c], self.off[c + 1]
            base = (h[:, t] @ self.out.weight[a:z].T + self.bias[a:z]).float()
            diff = (d[:, t] @ self.out.weight[a:z].T + self.dbias[a:z]).float()
            if y is None:
                one = F.cross_entropy(base + (1.0 - self.mean) * diff, x[:, c], reduction="none")
                zero = F.cross_entropy(base - self.mean * diff, x[:, c], reduction="none")
                ll[:, c] = zero - one
            else:
                w = (y.float() - self.mean)[:, None]
                ll = ll - F.cross_entropy(base + w * diff, x[:, c], reduction="none")
        return ll


def _score_fields(net, X, S, dev):
    """Log-likelihood ratio of every column, averaged over all orders. Rows x columns."""
    net.eval()
    amp, out = dev.type == "cuda", []
    with torch.no_grad(), torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
        for a in range(0, len(X), INFER_BATCH):
            z, s = X[a:a + INFER_BATCH], S[a:a + INFER_BATCH]
            acc = 0
            for oi in range(len(net.orders)):
                acc = acc + net(z, None, s, oi)
            out.append((acc / len(net.orders)).cpu().numpy())
    return np.concatenate(out)


def _train(
    X, Y, S, sizes, orders, freqs, ratios, mean,
    numeric_idx, seed, dev
):
    torch.manual_seed(seed)
    net = GenTF(sizes, orders, freqs, ratios, mean, numeric_idx).to(dev)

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

    ema = {
        name: p.detach().clone()
        for name, p in net.named_parameters()
    }

    ord_rng = np.random.RandomState((int(seed) * 17 + 3408) % (2**31 - 1))
    step = 0
    for ep in range(EPOCHS):
        net.train()
        perm = torch.randperm(len(X), device=dev)

        for s in range(steps_per_epoch):
            idx = perm[s * batch:(s + 1) * batch]
            if len(idx) == 0:
                continue

            oi = ord_rng.permutation(len(sizes)).tolist()
            yb = Y[idx]

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                ll = net(X[idx], yb, S[idx], oi)
                loss = -ll.mean() / float(len(sizes))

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

    net.load_state_dict(ema, strict=True)
    net.eval()
    return net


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


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    devs = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()])  # no early stopping, so no holdout
    others = [np.asarray(z) for z in others]
    tok = Tokens().fit(X, num)
    data = [tok.transform(z) for z in [X] + others]
    freqs = [np.log((np.bincount(data[0][0][:, c], minlength=n) + 0.5) / (len(X) + 0.5 * float(n))) for c, n in enumerate(tok.sizes)]
    ratios = [_ratio(data[0][0][:, c], y, n, c in tok.numeric_idx) for c, n in enumerate(tok.sizes)]
    prior = float(np.log(y.mean() / (1.0 - y.mean())))
    orders = _make_orders(len(tok.sizes))

    def work(g):
        """All seeds of one card. Returns the sum of the per-column evidence of every scored set."""
        dev, acc = devs[g], None
        T, S = [torch.from_numpy(d[0]).to(dev) for d in data], [torch.from_numpy(d[1]).to(dev) for d in data]
        Y = torch.tensor(y.astype(np.int64), device=dev)
        for q in range(g, SEEDS, len(devs)):
            net = _train(T[0], Y, S[0], tok.sizes, orders, freqs, ratios, float(y.mean()), tok.numeric_idx, int(seed) * 10 + q, dev)
            f = [_score_fields(net, z, s, dev) for z, s in zip(T[1:], S[1:])]
            acc = f if acc is None else [a + b for a, b in zip(acc, f)]
            one = [_sigmoid(b.sum(1, dtype=np.float64) + prior) for b in f]
            print("SEED", q, str(dev), "mean probability", [round(float(p.mean()), 4) for p in one], flush=True)
        return acc

    with ThreadPoolExecutor(len(devs)) as pool:
        parts = [p for p in pool.map(work, range(len(devs))) if p is not None]
    fields = [sum(p[i] for p in parts) / SEEDS for i in range(len(others))]
    return [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields], dict(fields=fields, tokens=len(tok.sizes), orders=len(orders), seeds=SEEDS, devices=len(devs), rows=len(X))
