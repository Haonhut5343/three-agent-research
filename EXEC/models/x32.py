"""X-32: RealMLP-style network on exact-value tokens, digit tokens and periodic numeric features. Four networks in parallel.

Draft by D2 (round 114), reviewed by Claude: 4 times more update steps, wider layers, data kept on the device.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

NAME = "x32_realmlp_tokens"
PIP = []

NETS = 4
EPOCHS = 5
FAST = os.environ.get("GENTF_FAST") == "1"  # tests only
BATCH = 256 if FAST else 1024
HIDDEN = 64 if FAST else 384
NUM_FREQS = 6
LR_MAX = 3.0e-3
LR_MIN = 2.0e-5
WEIGHT_DECAY = 0.01
DROP_START = 0.20
DROP_END = 0.05
EVAL_CHUNK = 8192


def _x32_emb_dim(v):
    return int(np.clip(round(1.2 * np.log2(max(int(v), 2)) + 1.0), 2, 16))


def _x32_token_values(X, kind, j):
    v = X[:, j]
    if kind == "exact":
        return v
    if kind == "int":
        q = np.rint(v * 10.0) / 10.0
        return np.floor(q + 1e-6).astype(np.int64)
    q = np.rint(v * 10.0).astype(np.int64)
    return q % 10


def _x32_map_nearest(vals, levels):
    vals = np.asarray(vals)
    nlev = len(levels)
    if nlev == 1:
        return np.zeros(len(vals), dtype=np.int32)
    pos = np.searchsorted(levels, vals)
    right = np.clip(pos, 0, nlev - 1)
    left = np.clip(pos - 1, 0, nlev - 1)
    dr = np.abs(vals - levels[right])
    dl = np.abs(vals - levels[left])
    take_left = dl < dr
    return np.where(take_left, left, right).astype(np.int32)


def _x32_make_tokens(X, specs, vocabs):
    tok = np.empty((len(X), len(specs)), dtype=np.int32)
    for t, (kind, j) in enumerate(specs):
        vals = _x32_token_values(X, kind, j)
        tok[:, t] = _x32_map_nearest(vals, vocabs[t])
    return tok


def _x32_transform(X, specs, vocabs, med, scl, num):
    tok = _x32_make_tokens(X, specs, vocabs)
    xx = X[:, num].astype(np.float64)
    z = np.clip((xx - med) / scl, -8.0, 8.0).astype(np.float32)
    return tok, z


class _X32Linear(nn.Module):
    def __init__(self, e, din, dout):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(e, dout, din))
        self.bias = nn.Parameter(torch.zeros(e, dout))
        nn.init.normal_(self.weight, 0.0, math.sqrt(2.0 / max(1, din)))

    def forward(self, x):
        return torch.bmm(x, self.weight.transpose(1, 2)) + self.bias.unsqueeze(1)


class _X32LayerNorm(nn.Module):
    def __init__(self, e, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(e, d))
        self.bias = nn.Parameter(torch.zeros(e, d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        mu = xf.mean(-1, keepdim=True)
        var = (xf - mu).pow(2).mean(-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + self.eps)
        return y * self.weight[:, None, :] + self.bias[:, None, :]


class _X32PReLU(nn.Module):
    def __init__(self, e, d):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((e, 1, d), 0.25))

    def forward(self, x):
        xf = x.float()
        return torch.where(xf >= 0, xf, self.alpha * xf)


class _X32Embedding(nn.Module):
    def __init__(self, e, v, d):
        super().__init__()
        self.e = e
        self.weight = nn.Parameter(torch.empty(e, v, d))
        nn.init.normal_(self.weight, 0.0, 0.02)

    def forward(self, idx):
        idx = idx.unsqueeze(0).expand(self.e, -1)
        idx = idx.unsqueeze(-1).expand(-1, -1, self.weight.shape[-1])
        return torch.gather(self.weight, 1, idx)


class _X32RealMLP(nn.Module):
    def __init__(self, cards, dims, n_num, e=NETS, hidden=HIDDEN):
        super().__init__()
        self.e = e
        self.n_num = n_num
        self.embs = nn.ModuleList(
            [_X32Embedding(e, int(v), int(d)) for v, d in zip(cards, dims)]
        )
        self.num_scale = nn.Parameter(torch.ones(e, n_num))
        freqs = torch.exp(torch.linspace(math.log(0.25), math.log(8.0), NUM_FREQS))
        self.register_buffer("freqs", freqs, persistent=False)

        plr_dim = n_num * (1 + 2 * NUM_FREQS)
        din = int(np.sum(dims)) + plr_dim

        self.l1 = _X32Linear(e, din, hidden)
        self.n1 = _X32LayerNorm(e, hidden)
        self.a1 = _X32PReLU(e, hidden)

        self.l2 = _X32Linear(e, hidden, hidden)
        self.n2 = _X32LayerNorm(e, hidden)
        self.a2 = _X32PReLU(e, hidden)

        self.l3 = _X32Linear(e, hidden, hidden)
        self.n3 = _X32LayerNorm(e, hidden)
        self.a3 = _X32PReLU(e, hidden)

        self.head = _X32Linear(e, hidden, 1)
        nn.init.normal_(self.head.weight, 0.0, 0.01)
        nn.init.zeros_(self.head.bias)

    def _plr(self, z):
        ang = (2.0 * math.pi) * z.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        s = torch.sin(ang)
        c = torch.cos(ang)
        return torch.cat([z.unsqueeze(-1), s, c], dim=-1)

    def forward(self, tok, z, drop_p):
        b = z.shape[0]
        outs = [emb(tok[t]) for t, emb in enumerate(self.embs)]
        p = self._plr(z)
        p = p.unsqueeze(0) * self.num_scale[:, None, :, None]
        p = p.reshape(self.e, b, -1)
        x = torch.cat(outs + [p], dim=-1)

        x = self.l1(x)
        x = F.dropout(self.a1(self.n1(x)), p=drop_p, training=self.training)

        x = self.l2(x)
        x = F.dropout(self.a2(self.n2(x)), p=drop_p, training=self.training)

        x = self.l3(x)
        x = F.dropout(self.a3(self.n3(x)), p=drop_p, training=self.training)

        return self.head(x).squeeze(-1)


def _x32_predict(model, packed, dev, amp):
    tok, z = packed
    n = len(tok)
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, n, EVAL_CHUNK):
            e = min(s + EVAL_CHUNK, n)
            tb = torch.from_numpy(tok[s:e]).t().contiguous().to(
                device=dev, dtype=torch.long
            )
            zb = torch.from_numpy(z[s:e]).to(dev)
            with torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(tb, zb, 0.0)
            p = torch.sigmoid(logits.float()).mean(0).cpu().numpy()
            out.append(p.astype(np.float32))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _x32_lr_at(step, total, warm):
    if warm > 0 and step < warm:
        return LR_MAX * float(step + 1) / float(warm)
    den = max(1, total - warm - 1)
    t = min(max(float(step - warm) / float(den), 0.0), 1.0)
    return LR_MIN * ((LR_MAX / LR_MIN) ** (0.5 * (1.0 + math.cos(math.pi * t))))


def _x32_val_auc(yv, pred):
    if yv is None or len(yv) == 0:
        return 0.0
    yy = np.asarray(yv)
    if np.unique(yy).size < 2:
        return 0.0
    return float(auc(yy, pred))


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    seed = int(seed)
    others = list(others)
    num = list(num)
    cat = list(cat)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ncol = Xi.shape[1]
    dec_cols = [
        j for j in num
        if np.any(np.abs(Xi[:, j] - np.rint(Xi[:, j])) > 1e-6)
    ]

    specs = [("exact", j) for j in range(ncol)]
    for j in dec_cols:
        specs.append(("int", j))
        specs.append(("tenth", j))

    vocabs = [
        np.unique(_x32_token_values(Xi, kind, j))
        for kind, j in specs
    ]
    cards = [len(v) for v in vocabs]
    dims = [_x32_emb_dim(v) for v in cards]

    A = Xi[:, num].astype(np.float64)
    med = np.median(A, axis=0)
    q1 = np.quantile(A, 0.25, axis=0)
    q3 = np.quantile(A, 0.75, axis=0)
    iqr_scale = (q3 - q1) / 1.349
    std = A.std(axis=0)
    scl = np.where(iqr_scale > 1e-8, iqr_scale, std)
    scl = np.where(scl > 1e-8, scl, 1.0)

    pack_i = _x32_transform(Xi, specs, vocabs, med, scl, num)
    pack_v = _x32_transform(Xv, specs, vocabs, med, scl, num)
    pack_o = [
        _x32_transform(X, specs, vocabs, med, scl, num)
        for X in others
    ]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    model = _X32RealMLP(cards, dims, len(num)).to(dev)
    avg_model = _X32RealMLP(cards, dims, len(num)).to(dev)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR_MAX,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.98),
        eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tok_i, z_i = (torch.from_numpy(u).to(dev) for u in pack_i)
    y_all = torch.from_numpy(np.asarray(yi, dtype=np.float32)).to(dev)
    n = len(tok_i)
    batches = (n + BATCH - 1) // BATCH
    total_steps = EPOCHS * batches
    warm = max(1, int(0.05 * total_steps))

    rng = np.random.RandomState(seed + 9101)
    step = 0
    avg_state = None
    best_state = None
    best_auc = -1e9
    best_ep = 0
    val_aucs = []

    for ep in range(EPOCHS):
        drop_p = DROP_START + (DROP_END - DROP_START) * ep / max(1, EPOCHS - 1)
        model.train()
        perm = torch.from_numpy(rng.permutation(n)).to(dev)

        for s in range(0, n, BATCH):
            bidx = perm[s:s + BATCH]
            tok_b = tok_i[bidx]
            z_b = z_i[bidx]
            y_b = y_all[bidx]

            tb, zb, yb = tok_b.t().long(), z_b, y_b

            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
                logits = model(tb, zb, drop_p)
                target = yb.unsqueeze(0).expand(NETS, -1)
                loss = F.binary_cross_entropy_with_logits(logits, target)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            lr = _x32_lr_at(step, total_steps, warm)
            for g in opt.param_groups:
                g["lr"] = lr

            scaler.step(opt)
            scaler.update()
            step += 1

        sd = model.state_dict()
        if avg_state is None:
            avg_state = {k: v.detach().clone() for k, v in sd.items()}
        else:
            w = 1.0 / float(ep + 1)
            for k, v in sd.items():
                src = v.detach()
                if torch.is_floating_point(avg_state[k]):
                    avg_state[k].mul_(1.0 - w).add_(src, alpha=w)
                else:
                    avg_state[k].copy_(src)

        avg_model.load_state_dict(avg_state)
        vp = _x32_predict(avg_model, pack_v, dev, amp)
        va = _x32_val_auc(yv, vp)
        val_aucs.append(round(va, 6))

        if va > best_auc:
            best_auc = va
            best_ep = ep + 1
            best_state = {k: v.detach().clone() for k, v in avg_state.items()}

    if best_state is not None:
        avg_model.load_state_dict(best_state)

    probs = [
        _x32_predict(avg_model, pk, dev, amp)
        for pk in pack_o
    ]

    info = dict(
        best_epoch=int(best_ep),
        best_inner_auc=round(float(best_auc), 6),
        val_aucs=val_aucs,
        n_token_streams=int(len(specs)),
        n_decimal_cols=int(len(dec_cols)),
        device=str(dev),
    )
    return probs, info
