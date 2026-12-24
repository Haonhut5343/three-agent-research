"""X-37: attention correction of the additive start, fed with the nested per-column encodings.

Each original column becomes one 64-wide token; three pre-norm transformer blocks
process the column tokens and one class token. The zero-initialized head outputs
a correction added to the additive X-23 logit. Three networks with EMA weights.

Draft by D5 (round 119), reviewed by Claude. Fixed: the encodings reached the network without standardisation.
"""
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

NAME = "x37_attn_from_start"
PIP = []
NETS, EPOCHS, BATCH = (1, 4, 256) if os.environ.get("GENTF_FAST") == "1" else (3, 10, 2048)
SCORE_BATCH = 4096
EMA_DECAY = 0.98 if os.environ.get("GENTF_FAST") == "1" else 0.999
PATIENCE = 4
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


class Net(nn.Module):
    def __init__(self, enc_idx, ncol, cat_pos, cat_cards, d=64, heads=4, layers=3, dropout=0.15, cdim=8):
        super().__init__()
        self.enc_idx = [list(map(int, v)) for v in enc_idx]
        self.cat_pos = dict(cat_pos)
        self.d = d
        self.cembdim = cdim
        self.projs = nn.ModuleList([
            nn.Linear(len(self.enc_idx[j]) + 1 + (cdim if j in self.cat_pos else 0), d)
            for j in range(ncol)
        ])
        self.cemb = nn.ModuleDict({
            str(int(j)): nn.Embedding(int(cat_cards[j]), cdim) for j in self.cat_pos
        })
        self.column_vectors = nn.Parameter(torch.empty(ncol, d))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.column_vectors, mean=0.0, std=0.02)
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=dropout,
                activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        ])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, T, R, C):
        bsz = T.shape[0]
        toks = []
        for j, ij in enumerate(self.enc_idx):
            parts = [T[:, ij], R[:, j:j + 1]]
            if j in self.cat_pos:
                pos = self.cat_pos[j]
                parts.append(self.cemb[str(int(j))](C[:, pos].long()))
            toks.append(self.projs[j](torch.cat(parts, 1)))
        tok = torch.stack(toks, 1) + self.column_vectors.unsqueeze(0)
        cls = self.cls_token.expand(bsz, -1, -1)
        h = torch.cat([cls, tok], 1)
        for blk in self.blocks:
            h = blk(h)
        z = self.norm(h[:, 0])
        return self.head(z).squeeze(1)


def _encoding_indices(names, ncol, income):
    """Attach every target-encoded key to the original column token(s) it describes."""
    idx = [[] for _ in range(ncol)]
    for k, nm in enumerate(names):
        if nm.startswith("v"):
            j = int(nm[1:])
            idx[j].append(k)
        elif nm.startswith("int"):
            j = int(nm[3:])
            idx[j].append(k)
        elif nm.startswith("dig"):
            j = int(nm[3:])
            idx[j].append(k)
        elif nm.startswith("inc_"):
            idx[int(income)].append(k)
        elif nm.startswith("p"):
            a, b = nm[1:].split("x")
            a, b = int(a), int(b)
            idx[a].append(k)
            idx[b].append(k)
    return idx


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    T, _, names = features(Xi, yi, Xv, others, num, cat, seed)
    start = _start(T, yi, seed)

    ncol = Xi.shape[1]
    income = max(num, key=lambda j: len(np.unique(Xi[:, j])))
    enc_idx = _encoding_indices(names, ncol, income)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    all_X = [Xi, Xv] + list(others)

    raw = [np.asarray(X, dtype=np.float32) for X in all_X]
    r_mu = raw[0].mean(0)
    r_sd = raw[0].std(0) + 1e-6
    scaled = [torch.tensor(np.clip((r - r_mu) / r_sd, -6, 6), dtype=torch.float32, device=dev) for r in raw]

    cards = [int(Xi[:, int(j)].max()) + 2 for j in cat]
    cat_pos = {int(j): p for p, j in enumerate(cat)}
    cat_cards = {int(j): int(k) for j, k in zip(cat, cards)}

    def make_codes(X):
        if len(cat) == 0:
            return torch.zeros((len(X), 0), dtype=torch.long, device=dev)
        arr = np.stack([
            np.clip(X[:, int(j)] + 1, 0, k - 1).astype(np.int64)
            for j, k in zip(cat, cards)
        ], 1)
        return torch.tensor(arr, dtype=torch.long, device=dev)

    codes = [make_codes(X) for X in all_X]
    t_mu, t_sd = T[0].mean(0), T[0].std(0) + 1e-6
    Ts = [torch.tensor(np.clip((t - t_mu) / t_sd, -6, 6).astype(np.float32), dtype=torch.float32, device=dev) for t in T]
    Ss = [torch.tensor(b.astype(np.float32), dtype=torch.float32, device=dev) for b in start]
    Y = torch.tensor(yi, dtype=torch.float32, device=dev)

    def predict(model, k):
        model.eval()
        pieces = []
        with torch.no_grad():
            for a in range(0, len(Ts[k]), SCORE_BATCH):
                b = min(a + SCORE_BATCH, len(Ts[k]))
                with torch.autocast(dev.type, torch.float16 if use_amp else torch.bfloat16, enabled=use_amp):
                    z = model(Ts[k][a:b], scaled[k][a:b], codes[k][a:b]) + Ss[k][a:b]
                pieces.append(z.float().cpu().numpy())
        return np.concatenate(pieces) if pieces else np.array([], dtype=np.float32)

    outs = [np.zeros(len(X), dtype=np.float64) for X in others]
    epochs_used = []
    start_auc = auc(yv, start[1])

    batches_per_epoch = (len(Y) + BATCH - 1) // BATCH
    total_steps = EPOCHS * batches_per_epoch

    for q in range(NETS):
        torch.manual_seed(int(seed) * 100 + q)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) * 100 + q)

        net = Net(enc_idx, ncol, cat_pos, cat_cards).to(dev)
        eval_net = Net(enc_idx, ncol, cat_pos, cat_cards).to(dev)

        opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=0.05)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=1.0e-3, total_steps=total_steps, pct_start=0.1
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        ema = {
            k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
            for k, v in net.state_dict().items()
        }
        initial_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        best_state = initial_state
        best = start_auc
        best_ep = 0
        bad = 0

        for ep in range(EPOCHS):
            net.train()
            perm = torch.randperm(len(Y), device=dev)
            for a in range(0, len(Y), BATCH):
                i = perm[a:a + BATCH]
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, torch.float16 if use_amp else torch.bfloat16, enabled=use_amp):
                    correction = net(Ts[0][i], scaled[0][i], codes[0][i])
                    loss = F.binary_cross_entropy_with_logits(correction + Ss[0][i], Y[i])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sch.step()

                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.is_floating_point():
                            ema[k].mul_(EMA_DECAY).add_(v.detach(), alpha=1.0 - EMA_DECAY)
                        else:
                            ema[k].copy_(v.detach())

            eval_net.load_state_dict(ema)
            inner = auc(yv, predict(eval_net, 1))
            if inner > best:
                best = inner
                best_ep = ep + 1
                best_state = {k: v.detach().clone() for k, v in ema.items()}
                bad = 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break

        epochs_used.append(best_ep)
        eval_net.load_state_dict(best_state)
        for k in range(len(others)):
            outs[k] += predict(eval_net, k + 2) / NETS

    return [sigmoid(o) for o in outs], dict(
        best_epochs=str(epochs_used),
        last_auc_inner=round(float(best), 6),
        start_auc_inner=round(float(start_auc), 6),
        device=str(dev)
    )
