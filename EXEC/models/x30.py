"""X-30: generative classifier. Class-conditional autoregressive transformer, purely generative training.

A causal transformer reads a row as a sequence of value tokens and learns p(value of column j | earlier columns, label).
Score = log p(x | Yes) - log p(x | No) + log prior odds. Two networks per fit: normal and reversed column order.
Public repositories report that such a model ("GenTF") adds more to a blend than any discriminative model, without
publishing the design. This implementation is our own.
"""
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x30_gentf"
PIP = []
FAST = os.environ.get("GENTF_FAST") == "1"  # tests only
DIM, LAYERS, HEADS, DROP = (32, 1, 2, 0.1) if FAST else (192, 4, 6, 0.1)
EPOCHS, BATCH, LR = (4, 512, 3e-3) if FAST else (20, 1024, 1.2e-3)
FT_EPOCHS, FT_LR = 0, 1.5e-4  # discriminative fine-tuning on the log-odds after the generative phase


class Tokens:
    """Exact values become tokens. Columns with more than 1000 levels are split into value // 100 and value % 100."""

    def fit(self, X, num):
        self.num, self.cols = set(num), []
        for j in range(X.shape[1]):
            v = np.unique(X[:, j])
            self.cols += [(j, "hi", np.unique(np.floor(X[:, j] / 100))), (j, "lo", np.arange(100.0))] if len(v) > 1000 else [(j, "all", v)]
        self.sizes = [len(c[2]) for c in self.cols]
        return self

    def transform(self, X):
        out = np.empty((len(X), len(self.cols)), np.int64)
        for k, (j, part, v) in enumerate(self.cols):
            x = np.floor(X[:, j] / 100) if part == "hi" else np.floor(X[:, j] % 100) if part == "lo" else X[:, j]
            i = np.clip(np.searchsorted(v, x), 0, len(v) - 1)
            lo = np.maximum(i - 1, 0)
            out[:, k] = np.where(np.abs(v[lo] - x) < np.abs(v[i] - x), lo, i)  # unseen values use the nearest seen level
        return out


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


class GenTF(nn.Module):
    def __init__(self, sizes, order, freqs):
        super().__init__()
        self.sizes, self.order = sizes, order
        self.off = np.cumsum([0] + sizes)
        self.emb = nn.Embedding(self.off[-1], DIM)
        self.pos = nn.Parameter(torch.zeros(len(sizes), DIM))
        self.y0, self.y = nn.Embedding(2, DIM), nn.Embedding(2, DIM)  # label as first token and added everywhere
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(DIM)
        self.out = nn.Embedding(self.off[-1], DIM)
        self.bias = nn.Parameter(torch.tensor(np.concatenate(freqs), dtype=torch.float32))  # start at the marginal frequencies
        for e in (self.emb, self.y0, self.y):
            nn.init.normal_(e.weight, 0, 0.02)
        nn.init.zeros_(self.out.weight)

    def forward(self, x, y):
        """Log-likelihood of each row given label y."""
        o = self.order
        shift = torch.as_tensor(self.off[:-1], device=x.device)
        e = self.emb(x + shift)[:, o]
        h = torch.cat([self.y0(y)[:, None], e[:, :-1]], 1) + self.pos[None] + self.y(y)[:, None]
        for b in self.blocks:
            h = b(h)
        h = self.norm(h)
        ll = 0
        for t, c in enumerate(o):
            a, z = self.off[c], self.off[c + 1]
            ll = ll - F.cross_entropy((h[:, t] @ self.out.weight[a:z].T + self.bias[a:z]).float(), x[:, c], reduction="none")
        return ll


def _train(X, y, Xv, yv, sizes, order, freqs, prior, seed, dev):
    torch.manual_seed(seed)
    net = GenTF(sizes, order, freqs).to(dev)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    decay = [p for n, p in net.named_parameters() if p.ndim > 1]
    rest = [p for n, p in net.named_parameters() if p.ndim <= 1]

    def odds(Z):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
            for a in range(0, len(Z), 8192):
                z = Z[a:a + 8192]
                one = torch.ones(len(z), dtype=torch.long, device=dev)
                out.append((net(z, one) - net(z, 0 * one)).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64) + prior

    best, state, log = -1.0, None, []

    def check(tag):
        nonlocal best, state
        v = auc(yv, odds(Xv))
        log.append(f"{tag}:{v:.5f}")
        if v > best:
            best, state = v, {k: u.detach().clone() for k, u in net.state_dict().items()}

    def phase(epochs, lr, wd, discriminative):
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=wd), dict(params=rest, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98))
        steps = epochs * (len(X) // BATCH)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 2), pct_start=0.1)
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(X), device=dev)
            for s in range(len(X) // BATCH):
                i = perm[s * BATCH:(s + 1) * BATCH]
                with torch.autocast(dev.type, torch.float16 if amp else torch.bfloat16, enabled=amp):
                    if discriminative:
                        one = torch.ones(len(i), dtype=torch.long, device=dev)
                        a, b = net(X[i], one), net(X[i], 0 * one)
                        gen = torch.where(y[i] == 1, a, b)
                        loss = F.binary_cross_entropy_with_logits(a - b + prior, y[i].float()) - 0.01 * gen.mean()
                    else:
                        loss = -net(X[i], y[i]).mean() / len(sizes)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()
            if discriminative or ep >= epochs // 3:
                check(("d" if discriminative else "g") + str(ep + 1))

    phase(EPOCHS, LR, 0.05, False)
    if FT_EPOCHS:
        net.load_state_dict(state)
        phase(FT_EPOCHS, FT_LR, 0.05, True)
    net.load_state_dict(state)
    return odds, best, " ".join(log)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokens().fit(Xi, num)
    T = [tok.transform(Z) for Z in [Xi, Xv] + others]
    freqs = [np.log((np.bincount(T[0][:, c], minlength=n) + 0.5) / (len(Xi) + 0.5 * n)) for c, n in enumerate(tok.sizes)]
    T = [torch.tensor(t, device=dev) for t in T]
    Y = torch.tensor(yi.astype(np.int64), device=dev)
    prior = float(np.log(yi.mean() / (1 - yi.mean())))
    k = len(tok.sizes)
    outs, info = [np.zeros(len(Z)) for Z in others], {}
    for q, order in enumerate((list(range(k)), list(range(k))[::-1])):
        odds, best, log = _train(T[0], Y, T[1], yv, tok.sizes, order, freqs, prior, seed * 10 + q, dev)
        info[f"net{q}_inner"], info[f"net{q}_log"] = round(best, 6), log[-78:]
        for o, z in zip(outs, T[2:]):
            o += odds(z) / 2
    return [1 / (1 + np.exp(-o)) for o in outs], dict(info, tokens=k, device=str(dev))
