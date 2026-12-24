"""X-54: X-38 TabM with the per-column generative evidence split off as in X-50.

Evidence columns and their row sum enter the additive start and the TabM scalar
inputs through the same piecewise-linear encoding. Without evidence columns the
module behaves as X-38.

Draft by D5 (round 123), reviewed by Claude, unchanged.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

NAME = "x54_tabm_evidence"
FIELDS_FROM = ["x46_gentf_random"]
PIP = []

M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]  # engagement x performance, manager x performance, hike x engagement, overtime x balance


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _te_fit(x, y, m):
    v, inv = np.unique(x, return_inverse=True)
    n, s, pr = np.bincount(inv), np.bincount(inv, weights=y), y.mean()
    p = (s + m * pr) / (n + m)
    lo, base = np.log(p / (1 - p)), np.log(pr / (1 - pr))

    def f(z):
        i = np.minimum(np.searchsorted(v, z), len(v) - 1)
        return np.where(v[i] == z, lo[i], base)
    return f


def _keys(X, num, cat, ref):
    """Label-free discrete keys: exact values, integer part, tenths digit, income digits, a few pairs. ref fixes which columns are decimal."""
    K = [X[:, j] for j in range(X.shape[1])]
    names = [f"v{j}" for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
            names += [f"int{j}", f"dig{j}"]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    K += [q // 100 % 10, q % 100, q // 10 ** np.maximum(np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0)]
    names += ["inc_hundreds", "inc_last2", "inc_lead3"]
    for a, b in ref["pairs"]:
        K.append(ref["bin"](a, X[:, a]) * 1000 + ref["bin"](b, X[:, b]))
        names.append(f"p{a}x{b}")
    return np.stack([k.astype(np.float64) for k in K], 1), names


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw columns, nested target encodings of all keys, and value counts over all rows (counts use no labels)."""
    M = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(Z) for Z in M])
    A = np.vstack(M)
    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    e = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 21)[1:-1])) for j in num}
    ref = dict(decimal={j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6)) for j in num}, income=max(nlev, key=nlev.get), pairs=PAIRS,
               bin=lambda j, z: np.searchsorted(e[j], z, side="right") if nlev.get(j, 0) > 20 else np.round(z).astype(np.int64) + 1)
    K, names = _keys(A, num, cat, ref)
    cnt = []
    for j in num:
        _, inv, c = np.unique(A[:, j], return_inverse=True, return_counts=True)
        cnt.append(np.log(c[inv]))
    whole = np.stack([A[:, j] == np.round(A[:, j]) for j in num if ref["decimal"][j]], 1).sum(1) if any(ref["decimal"].values()) else np.zeros(len(A))
    ni = len(Xi)
    T = np.empty(K.shape, np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 4000).split(Xi, yi):
        for j in range(K.shape[1]):
            T[b, j] = _te_fit(K[a, j], yi[a], M_TE)(K[b, j])
    for j in range(K.shape[1]):
        T[ni:, j] = _te_fit(K[:ni, j], yi, M_TE)(K[ni:, j])
    C = np.column_stack(cnt + [whole]).astype(np.float32)
    cut = lambda Z: [Z[lens[i]:lens[i + 1]] for i in range(len(M))]
    return cut(T), cut(C), names


def _start(T, yi, seed):
    """Additive logit: ridge logistic on the encodings. Cross-fitted for the fitted rows, full fit for the rest."""
    mu, sd = T[0].mean(0), T[0].std(0) + 1e-6
    Z = [((t - mu) / sd).astype(np.float64) for t in T]
    mk = lambda: LogisticRegression(C=0.05, max_iter=500)
    b0 = np.empty(len(yi))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 3000).split(Z[0], yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])
    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


FAST = os.environ.get("GENTF_FAST") == "1"  # tests only
MEMBERS = 4 if FAST else 32
WIDTH = 64 if FAST else 384
DEPTH = 3
DROPOUT = 0.2
TRAIN_BATCH = 2048
EVAL_BATCH = 4096
EPOCHS = 12
NBINS = 16
LR = 1.5e-3
WEIGHT_DECAY = 0.02
PATIENCE = 4


def _make_edges(S0, nbins=NBINS):
    q = np.linspace(0.0, 1.0, nbins + 1)
    e = np.empty((S0.shape[1], nbins + 1), np.float32)
    for j in range(S0.shape[1]):
        e[j] = np.quantile(S0[:, j], q)
    return e


def _ple(x, edges, nbins=NBINS):
    """Piecewise-linear encoding. Each scalar becomes nbins entries computed from Xi quantile edges."""
    B, D = x.shape
    b = (x.unsqueeze(-1) >= edges[:, 1:].unsqueeze(0)).sum(-1).clamp_(0, nbins - 1).long()
    di = torch.arange(D, device=x.device).unsqueeze(0)
    lo = edges[di, b]
    hi = edges[di, b + 1]
    delta = hi - lo
    safe = torch.where(delta.abs() > 1e-7, delta, torch.ones_like(delta))
    frac = torch.where(delta.abs() > 1e-7, (x - lo) / safe, torch.zeros_like(x)).clamp(0.0, 1.0)
    k = torch.arange(nbins, device=x.device).view(1, 1, nbins)
    b3 = b.unsqueeze(-1)
    f3 = frac.unsqueeze(-1)
    out = (k < b3).to(x.dtype) + (k == b3).to(x.dtype) * f3
    return out.reshape(B, D * nbins)


class _BELinear(nn.Module):
    """BatchEnsemble linear layer: shared matrix plus member-wise input/output multiplicative adapters."""

    def __init__(self, din, dout, members):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout, din))
        self.bias = nn.Parameter(torch.zeros(dout))
        self.r = nn.Parameter(torch.empty(members, din))
        self.s = nn.Parameter(torch.empty(members, dout))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        bound = 1.0 / math.sqrt(max(1, din))
        nn.init.uniform_(self.r, 1.0 - bound, 1.0 + bound)
        nn.init.uniform_(self.s, 1.0 - bound, 1.0 + bound)

    def forward(self, x):
        y = F.linear(x * self.r.unsqueeze(1).to(x.dtype), self.weight, None)
        y = y * self.s.unsqueeze(1).to(y.dtype)
        return y + self.bias.to(y.dtype)


class _TabM(nn.Module):
    def __init__(self, d_in, cards, members=MEMBERS, width=WIDTH, depth=DEPTH, p=DROPOUT):
        super().__init__()
        self.members = members
        self.p = p
        self.embs = nn.ModuleList([nn.Embedding(c, min(8, c)) for c in cards])
        dims = [d_in + sum(e.embedding_dim for e in self.embs)] + [width] * depth
        self.body = nn.ModuleList([_BELinear(dims[i], dims[i + 1], members) for i in range(depth)])
        with torch.no_grad():  # random signs make the members different from the first step
            self.body[0].r.copy_(torch.randint(0, 2, self.body[0].r.shape).float() * 2 - 1)
        self.head = _BELinear(width, 1, members)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x_cont, c):
        parts = [x_cont] + [e(c[:, k]) for k, e in enumerate(self.embs)]
        x = torch.cat(parts, 1)
        if x.is_cuda and torch.is_autocast_enabled():
            x = x.half()
        x = x.unsqueeze(0)
        for layer in self.body:
            x = layer(x)
            x = F.silu(x)
            x = F.dropout(x, p=self.p, training=self.training)
        return self.head(x).squeeze(-1)  # [members, batch]


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # Split off evidence columns behind the raw columns, exactly as in X-50.
    raw_d = max(num + cat) + 1
    E = [X[:, raw_d:] for X in [Xi, Xv] + list(others)]
    E = [np.hstack([e, e.sum(1, keepdims=True)]) if e.shape[1] else e for e in E]
    evidence_columns = int(E[0].shape[1]) if E else 0
    Xi, Xv, others = Xi[:, :raw_d], Xv[:, :raw_d], [X[:, :raw_d] for X in others]

    Xs = [Xi, Xv] + list(others)
    T, Ccnt, _names = features(Xi, yi, Xv, others, num, cat, seed)

    # Evidence plus its row sum joins the encodings, so it enters both the
    # additive start and the TabM scalar inputs (then encoded by _ple).
    T = [np.hstack([t, e]).astype(np.float32) for t, e in zip(T, E)]
    del E

    s = _start(T, yi, seed)
    start_auc = auc(yv, sigmoid(s[1]))

    S = [np.ascontiguousarray(np.hstack([t, X[:, num]]), dtype=np.float32) for t, X in zip(T, Xs)]
    del T, Ccnt

    edges_np = _make_edges(S[0], NBINS)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = dev.type == "cuda"

    edges = torch.tensor(edges_np, dtype=torch.float32, device=dev)
    ST = [torch.tensor(a, dtype=torch.float32, device=dev) for a in S]
    del S

    cards = [int(Xi[:, j].max()) + 2 for j in cat]
    CT = [torch.tensor(np.stack([np.clip(X[:, j] + 1, 0, k - 1) for j, k in zip(cat, cards)], axis=1),
                       dtype=torch.long, device=dev) for X in Xs]
    BT = [torch.tensor(b, dtype=torch.float32, device=dev) for b in s]
    del s

    Y = torch.tensor(yi, dtype=torch.float32, device=dev)
    d_in = int(ST[0].shape[1]) * NBINS

    torch.manual_seed(int(seed))
    if is_cuda:
        torch.cuda.manual_seed_all(int(seed))

    model = _TabM(d_in, cards).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    def score_avg(k, bs=EVAL_BATCH):
        model.eval()
        res = []
        nk = ST[k].shape[0]
        with torch.no_grad():
            for a in range(0, nk, bs):
                xb = _ple(ST[k][a:a + bs], edges, NBINS)
                cb = CT[k][a:a + bs]
                sb = BT[k][a:a + bs]
                with torch.autocast(dev.type, torch.float16 if is_cuda else torch.bfloat16, enabled=is_cuda):
                    z = model(xb, cb)
                    p = torch.sigmoid(z + sb.unsqueeze(0)).mean(0)
                res.append(p.detach().float().cpu().numpy())
        return np.concatenate(res) if res else np.zeros(0, dtype=np.float32)

    best = float(start_auc)
    best_ep = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    bad = 0
    ep = 0
    n = len(Y)

    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=dev)
        for a in range(0, n, TRAIN_BATCH):
            idx = perm[a:a + TRAIN_BATCH]
            xb = _ple(ST[0][idx], edges, NBINS)
            cb = CT[0][idx]
            sb = BT[0][idx]
            yb = Y[idx]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, torch.float16 if is_cuda else torch.bfloat16, enabled=is_cuda):
                z = model(xb, cb)
                logits = z + sb.unsqueeze(0)
                loss = F.binary_cross_entropy_with_logits(logits, yb.unsqueeze(0).expand_as(logits))

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        v = float(auc(yv, score_avg(1)))
        if v > best:
            best, best_ep, bad = v, ep + 1, 0
            best_state = {k: u.detach().clone() for k, u in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    preds = [score_avg(k + 2) for k in range(len(others))]
    info = dict(best_epoch=best_ep, best_auc_inner=round(best, 6),
                start_auc_inner=round(float(start_auc), 6), epochs_run=ep + 1,
                device=str(dev), members=MEMBERS, scalar_dims=int(ST[0].shape[1]),
                ple_dims=int(d_in), evidence_columns=evidence_columns)
    return preds, info
