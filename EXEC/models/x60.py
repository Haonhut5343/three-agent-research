"""X-60: X-56 with the evidence of two generative transformers side by side, X-55 (two class passes) and X-57 (class-difference head).

X-57 is weaker alone (0.834347) but its errors differ (Spearman with REF 0.987), so the network gets both blocks and the row sum of each
block and learns the weights itself. Everything else equals X-56.
"""
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

NAME = "x60_mlp_evidence2"
FIELDS_FROM = ["x55_gentf_4seeds", "x57_gentf_delta"]
PIP = []
TRANSDUCTIVE = True
NETS, EPOCHS, BATCH = 4, 14, 4096
M_TE = 20.0
PAIRS = [(15, 17), (13, 17), (4, 15), (10, 16)]


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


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
    """Label-free discrete keys built from the raw columns only."""
    K = [X[:, j] for j in range(X.shape[1])]
    names = [f"v{j}" for j in range(X.shape[1])]
    for j in num:
        t = np.round(X[:, j] * 10).astype(np.int64)
        if ref["decimal"][j]:
            K += [t // 10, t % 10]
            names += [f"int{j}", f"dig{j}"]
    q = np.round(X[:, ref["income"]]).astype(np.int64)
    K += [
        q // 100 % 10,
        q % 100,
        q // 10 ** np.maximum(np.floor(np.log10(np.maximum(q, 1))).astype(np.int64) - 2, 0),
    ]
    names += ["inc_hundreds", "inc_last2", "inc_lead3"]
    for a, b in ref["pairs"]:
        K.append(ref["bin"](a, X[:, a]) * 1000 + ref["bin"](b, X[:, b]))
        names.append(f"p{a}x{b}")
    return np.stack([k.astype(np.float64) for k in K], 1), names


def features(Xi, yi, Xv, others, num, cat, seed):
    """Raw columns, nested target encodings of all keys, and label-free value counts."""
    M = [Xi, Xv] + others
    lens = np.cumsum([0] + [len(Z) for Z in M])
    A = np.vstack(M)
    nlev = {j: len(np.unique(Xi[:, j])) for j in num}
    e = {j: np.unique(np.quantile(Xi[:, j], np.linspace(0, 1, 21)[1:-1])) for j in num}
    ref = dict(
        decimal={j: bool(np.any(np.abs(Xi[:, j] - np.round(Xi[:, j])) > 1e-6)) for j in num},
        income=max(nlev, key=nlev.get),
        pairs=PAIRS,
        bin=lambda j, z: (
            np.searchsorted(e[j], z, side="right")
            if nlev.get(j, 0) > 20
            else np.round(z).astype(np.int64) + 1
        ),
    )
    K, names = _keys(A, num, cat, ref)

    cnt = []
    for j in num:
        _, inv, c = np.unique(A[:, j], return_inverse=True, return_counts=True)
        cnt.append(np.log(c[inv]))

    whole = (
        np.stack(
            [A[:, j] == np.round(A[:, j]) for j in num if ref["decimal"][j]], 1
        ).sum(1)
        if any(ref["decimal"].values())
        else np.zeros(len(A))
    )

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
    """Additive logit: ridge logistic on standardised encodings and evidence."""
    mu, sd = T[0].mean(0), T[0].std(0) + 1e-6
    Z = [((t - mu) / sd).astype(np.float64) for t in T]
    mk = lambda: LogisticRegression(C=0.05, max_iter=500)

    b0 = np.empty(len(yi))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed + 3000).split(Z[0], yi):
        b0[b] = mk().fit(Z[0][a], yi[a]).decision_function(Z[0][b])
    g = mk().fit(Z[0], yi)
    return [b0] + [g.decision_function(z) for z in Z[1:]]


class Net(nn.Module):
    def __init__(self, d, cards, h=192, p=0.25):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, min(8, c)) for c in cards])
        w = d + sum(e.embedding_dim for e in self.emb)
        self.body = nn.Sequential(
            nn.Linear(w, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(p),
            nn.Linear(h, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(p),
        )
        self.out = nn.Linear(h, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, c):
        return self.out(
            self.body(torch.cat([x] + [e(c[:, k]) for k, e in enumerate(self.emb)], 1))
        ).squeeze(1)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    # Raw columns are first; any evidence columns sit immediately behind them as in X-50.
    d = max(num + cat) + 1
    all_X = [Xi, Xv] + others
    E = [X[:, d:] for X in all_X]
    assert E[0].shape[1] % len(FIELDS_FROM) == 0
    E = [np.hstack([e, e.reshape(len(e), len(FIELDS_FROM), -1).sum(2)]) if e.shape[1] else e for e in E]
    Xi, Xv = Xi[:, :d], Xv[:, :d]
    others = [X[:, :d] for X in others]

    T, _, names = features(Xi, yi, Xv, others, num, cat, seed)
    T = [np.hstack([t, e]).astype(np.float32) for t, e in zip(T, E)]
    s = _start(T, yi, seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = [
        np.hstack([t, X[:, num]])
        for t, X in zip(T, [Xi, Xv] + others)
    ]
    mu, sd = raw[0].mean(0), raw[0].std(0) + 1e-6
    Z = [
        torch.tensor(np.clip((r - mu) / sd, -6, 6), dtype=torch.float32, device=dev)
        for r in raw
    ]
    cards = [int(Xi[:, j].max()) + 2 for j in cat]
    C = [
        torch.tensor(
            np.stack([np.clip(X[:, j] + 1, 0, k - 1) for j, k in zip(cat, cards)], 1),
            dtype=torch.long,
            device=dev,
        )
        for X in [Xi, Xv] + others
    ]
    S = [torch.tensor(b, dtype=torch.float32, device=dev) for b in s]
    Y = torch.tensor(yi, dtype=torch.float32, device=dev)

    def score(net, k):
        net.eval()
        with torch.no_grad():
            return np.concatenate(
                [
                    (net(Z[k][a:a + 65536], C[k][a:a + 65536]) + S[k][a:a + 65536])
                    .cpu()
                    .numpy()
                    for a in range(0, len(Z[k]), 65536)
                ]
            )

    outs = [np.zeros(len(X)) for X in others]
    epochs = []
    start_inner_auc = auc(yv, s[1])
    steps = EPOCHS * (len(Y) // BATCH + 1)

    for q in range(NETS):
        torch.manual_seed(seed * 10 + q)
        net = Net(Z[0].shape[1], cards).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=0.02)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=1.5e-3, total_steps=steps, pct_start=0.1
        )
        best = start_inner_auc
        state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        bad, ep_best = 0, 0

        for ep in range(EPOCHS):
            net.train()
            perm = torch.randperm(len(Y), device=dev)
            for a in range(0, len(Y), BATCH):
                i = perm[a:a + BATCH]
                logits = net(Z[0][i], C[0][i]) + S[0][i]
                loss = nn.functional.binary_cross_entropy_with_logits(logits, Y[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()

            v = auc(yv, score(net, 1))
            if v > best:
                best = v
                bad = 0
                ep_best = ep + 1
                state = {k: u.detach().clone() for k, u in net.state_dict().items()}
            else:
                bad += 1
                if bad >= 4:
                    break

        net.load_state_dict(state)
        epochs.append(ep_best)
        for k in range(len(others)):
            outs[k] += score(net, k + 2) / NETS

    info = dict(
        evidence_columns=int(E[0].shape[1]),
        best_epochs=str(epochs),
        start_auc_inner=round(start_inner_auc, 6),
        last_auc_inner=round(best, 6),
        device=str(dev),
    )
    return [sigmoid(o) for o in outs], info
