"""X-45: X-44 that also learns from rows without labels, and from a new random column order in every batch.

The network already knows a third label "unknown". The rows to be scored (outer validation and test) join the generative phase
under that label, about 78 percent more rows for the shared part. Their labels are never seen. Scoring averages 32 random orders, the inner checks 8.
Names in the public bank ("gentf_d192_l4_e20_random_k32", OOF about 0.8370) say that random orders and 32 scoring orders work.

Base text of X-34:
X-34: order-agnostic generative transformer classifier.

Each batch uses one of 8 fixed column orders. A target-column embedding tells each
position which column is being predicted next. The label is null-dropped during
generative training, numeric tokens receive a smooth-value MLP contribution, and
EMA weights are selected by inner validation AUC. Scoring averages the LLR over
all 8 orders.

Draft by D2 (round 115), reviewed by Claude. Fixed: the smooth value of a split column (income) exposed the other half of the
value, which removed its signal from the likelihood ratio. Each half now carries only its own value.
"""
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x45_gentf_semi"
TRANSDUCTIVE = True  # uses the features of the scored rows, never their labels
FT_EPOCHS, FT_LR, FT_CHECKS, FT_GEN = 4, 1.0e-4, 2, 0.01  # half batches, so 4 passes of this loop see the data twice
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


N_ORDERS, CHECK_ORDERS = (4, 4) if FAST else (32, 8)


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
    def __init__(self, sizes, orders, freqs, numeric_idx):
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
        self.y0 = nn.Embedding(3, DIM)  # 0, 1, and null=2
        self.y = nn.Embedding(3, DIM)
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

        for e in (self.emb, self.next_col, self.y0, self.y):
            nn.init.normal_(e.weight, 0.0, 0.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, y, smooth, order_id, fields=False):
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

        prev = torch.cat([self.y0(y)[:, None, :], e[:, :-1, :]], dim=1)
        h = prev + self.y(y)[:, None, :] + self.next_col(o_t)[None, :, :]

        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)

        ll = torch.zeros((b, self.k) if fields else b, device=x.device, dtype=torch.float32)
        for t, c in enumerate(o_list):
            a, z = self.off[c], self.off[c + 1]
            logits = (
                h[:, t] @ self.out.weight[a:z].T + self.bias[a:z]
            ).float()
            ce = F.cross_entropy(logits, x[:, c], reduction="none")
            if fields:
                ll[:, c] = -ce
            else:
                ll = ll - ce
        return ll


def _score_logits(net, X, S, prior, dev, k=None):
    """Average log-likelihood ratio over all fixed orders, plus prior log-odds."""
    net.eval()
    n = len(X)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    out = np.zeros(n, dtype=np.float64)
    amp = dev.type == "cuda"
    dtype = torch.float16 if amp else torch.bfloat16

    with torch.no_grad():
        for a in range(0, n, INFER_BATCH):
            b = min(a + INFER_BATCH, n)
            z = X[a:b]
            s = S[a:b]
            m = len(z)

            one = torch.ones(m, dtype=torch.long, device=dev)
            zero = torch.zeros(m, dtype=torch.long, device=dev)

            zz = torch.cat([z, z], dim=0)
            ss = torch.cat([s, s], dim=0)
            yy = torch.cat([one, zero], dim=0)

            acc = np.zeros(m, dtype=np.float64)
            with torch.autocast(dev.type, dtype=dtype, enabled=amp):
                for oi in range(k or len(net.orders)):
                    ll = net(zz, yy, ss, oi)
                    diff = (ll[:m] - ll[m:]).float().cpu().numpy()
                    acc += diff.astype(np.float64)

            out[a:b] = acc / float(k or len(net.orders)) + prior

    return out


def _score_fields(net, X, S, dev):
    """Log-likelihood ratio of every column, averaged over all orders. Rows x columns."""
    net.eval()
    amp, out = dev.type == "cuda", []
    with torch.no_grad(), torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
        for a in range(0, len(X), INFER_BATCH):
            z, s = X[a:a + INFER_BATCH], S[a:a + INFER_BATCH]
            one = torch.ones(len(z), dtype=torch.long, device=dev)
            acc = 0
            for oi in range(len(net.orders)):
                ll = net(torch.cat([z, z]), torch.cat([one, 0 * one]), torch.cat([s, s]), oi, True)
                acc = acc + (ll[:len(z)] - ll[len(z):])
            out.append((acc / len(net.orders)).cpu().numpy())
    return np.concatenate(out)


def _train(
    X, Y, S, XU, SU, Xv, Sv, yv, sizes, orders, freqs, numeric_idx,
    prior, seed, dev
):
    torch.manual_seed(seed)
    net = GenTF(sizes, orders, freqs, numeric_idx).to(dev)
    eval_net = GenTF(sizes, orders, freqs, numeric_idx).to(dev)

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
    yv_np = np.asarray(yv).ravel()
    has_two_classes = len(np.unique(yv_np)) > 1

    best = -1.0
    best_state = None
    log = []

    def check(tag):
        nonlocal best, best_state
        eval_net.load_state_dict(ema, strict=True)
        logits = _score_logits(eval_net, Xv, Sv, prior, dev, CHECK_ORDERS)
        v = float(auc(yv_np, logits)) if has_two_classes else 0.0
        log.append(f"{tag}:{v:.5f}")
        if v > best:
            best = v
            best_state = {
                k: p.detach().clone()
                for k, p in ema.items()
            }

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
            drop = torch.rand(yb.shape[0], device=dev) < 0.1
            yin = torch.where(drop, torch.full_like(yb, 2), yb)

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                iu = torch.randint(0, len(XU), (batch // 2,), device=dev)  # rows without labels
                ll = net(torch.cat([X[idx], XU[iu]]), torch.cat([yin, torch.full((len(iu),), 2, device=dev)]), torch.cat([S[idx], SU[iu]]), oi)
                loss = -ll.sum() / float(len(sizes) * batch * 1.5)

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

    # discriminative phase: cross-entropy on the log-likelihood ratio of one random order per batch
    net.load_state_dict(best_state or ema, strict=True)
    ema = {name: p.detach().clone() for name, p in net.named_parameters()}
    for g, wd in zip(opt.param_groups, (0.05, 0.0)):
        g.update(weight_decay=wd)
    opt.state.clear()
    ft_steps, half = FT_EPOCHS * steps_per_epoch, batch // 2 or 1
    for st in range(ft_steps):
        for g in opt.param_groups:
            g["lr"] = FT_LR * min(1.0, (st + 1) / (0.05 * ft_steps + 1)) * (1.0 - st / ft_steps)
        net.train()
        opt.zero_grad(set_to_none=True)
        oi = ord_rng.permutation(len(sizes)).tolist()
        idx = torch.randint(0, len(X), (half,), device=dev)
        yb, one = Y[idx], torch.ones(half, dtype=torch.long, device=dev)
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            ll = net(torch.cat([X[idx], X[idx]]), torch.cat([one, 0 * one]), torch.cat([S[idx], S[idx]]), oi)
            a1, a0 = ll[:half], ll[half:]
            loss = F.binary_cross_entropy_with_logits(a1 - a0 + prior, yb.float()) - FT_GEN * torch.where(yb == 1, a1, a0).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            d = min(0.998, (1.0 + st) / (10.0 + st))
            for name, p in net.named_parameters():
                ema[name].mul_(d).add_(p.detach(), alpha=1.0 - d)
        if (st + 1) % max(1, ft_steps // (FT_EPOCHS * FT_CHECKS)) == 0:
            check(f"d{(st + 1) / steps_per_epoch:.2f}")

    if best_state is None:
        best_state = {
            k: p.detach().clone()
            for k, p in ema.items()
        }

    eval_net.load_state_dict(best_state, strict=True)
    eval_net.eval()
    return eval_net, float(best), " ".join(log[-200:])


def _sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    e = np.exp(x[~pos])
    out[~pos] = e / (1.0 + e)
    return out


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
        freqs.append(
            np.log((counts + 0.5) / (n0 + 0.5 * float(sz)))
        )

    T = [torch.from_numpy(d[0]).to(dev) for d in data]
    S = [torch.from_numpy(d[1]).to(dev) for d in data]
    Y = torch.tensor(yi_np.astype(np.int64), device=dev)

    p = float(np.mean(yi_np))
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    prior = float(np.log(p / (1.0 - p)))

    orders = _make_orders(len(tok.sizes))
    net, best, log = _train(
        T[0], Y, S[0],
        torch.cat(T[2:]), torch.cat(S[2:]),
        T[1], S[1], yv_np,
        tok.sizes, orders, freqs, tok.numeric_idx,
        prior, int(seed), dev,
    )

    fields = [_score_fields(net, z, s, dev) for z, s in zip(T[2:], S[2:])]
    probs = [_sigmoid(f.sum(1, dtype=np.float64) + prior) for f in fields]

    info = {
        "fields": fields,
        "inner_auc": round(best, 6),
        "tokens": len(tok.sizes),
        "vocab": int(sum(tok.sizes)),
        "orders": len(orders),
        "device": str(dev),
        "log": log,
    }
    return probs, info
