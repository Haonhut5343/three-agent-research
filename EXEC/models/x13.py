import numpy as np
import torch
from torch import nn

NAME = "fm8token"
PIP = []


def _rules(X, cols, cats):
    cs = set(cats)
    specs = []
    for j in cols:
        v = np.asarray(X[:, j], dtype=np.float64)
        if j in cs:
            key = np.unique(v[v != -1.0])
            specs.append((0, key, True))
        else:
            key = np.unique(np.round(v, 8))
            if len(key) <= 400:
                specs.append((0, key, False))
            else:
                qs = np.linspace(0.0, 1.0, 201)[1:-1]
                edges = np.unique(np.quantile(v, qs))
                specs.append((1, edges, False))
    return specs


def _encode(X, specs, cols):
    X = np.asarray(X, dtype=np.float64)
    n, f = X.shape[0], len(cols)
    out = np.zeros((n, f), dtype=np.int64)
    off = 0
    for k, j in enumerate(cols):
        sp = specs[k]
        if sp[0] == 0:
            key, iscat = sp[1], sp[2]
            val = np.round(X[:, j], 8)
            if len(key) > 0:
                idx = np.searchsorted(key, val)
                safe = np.minimum(idx, len(key) - 1)
                ok = (idx < len(key)) & (key[safe] == val)
            else:
                idx = np.zeros(n, dtype=np.int64)
                ok = np.zeros(n, dtype=bool)
            if iscat:
                ok &= val != -1.0
            loc = np.where(ok, idx + 1, 0)
            K = len(key)
        else:
            edges = sp[1]
            loc = np.searchsorted(edges, X[:, j], side="right") + 1
            K = len(edges) + 1
        out[:, k] = off + loc.astype(np.int64)
        off += K + 1
    return out, off


class _FM(nn.Module):
    def __init__(self, total_tokens, dim, bias0):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(float(bias0)))
        self.linear = nn.Embedding(total_tokens, 1)
        self.factor = nn.Embedding(total_tokens, dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.factor.weight, 0.0, 0.01)

    def forward(self, x):
        lin = self.linear(x).sum(1).view(-1)
        e = self.factor(x)
        s = e.sum(1)
        quad = 0.5 * ((s * s).sum(1) - (e * e).sum(1).sum(1))
        return self.bias + lin + quad


def _prob(model, tokens, device, bs=32768):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, tokens.shape[0], bs):
            z = model(tokens[i:i + bs])
            out.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    cols = list(num) + list(cat)
    specs = _rules(Xi, cols, cat)
    ti, total = _encode(Xi, specs, cols)
    tv, _ = _encode(Xv, specs, cols)

    xt = torch.as_tensor(ti, dtype=torch.long, device=device)
    vt = torch.as_tensor(tv, dtype=torch.long, device=device)
    yt = torch.as_tensor(np.asarray(yi, dtype=np.float32), dtype=torch.float32, device=device)

    p = float(np.clip(np.mean(yi), 1e-4, 1.0 - 1e-4))
    model = _FM(total, 8, np.log(p / (1.0 - p))).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": [model.bias], "weight_decay": 0.0},
            {"params": [model.linear.weight, model.factor.weight], "weight_decay": 2e-3},
        ],
        lr=3e-3,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_ep, bad, best_state = -1.0, 0, 0, None
    n, bs = xt.shape[0], 8192

    for epoch in range(10):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        va_pred = _prob(model, vt, device)
        va = auc(np.asarray(yv), va_pred)
        if va > best_auc + 1e-7:
            best_auc = va
            best_ep = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 2:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mats = [others] if isinstance(others, np.ndarray) else list(others)
    result = []
    for M in mats:
        codes, _ = _encode(np.asarray(M, dtype=np.float64), specs, cols)
        tt = torch.as_tensor(codes, dtype=torch.long, device=device)
        result.append(_prob(model, tt, device))

    info = {
        "best_iteration": int(best_ep + 1),
        "best_val_auc": float(best_auc),
        "n_tokens": int(total),
    }
    return result, info
