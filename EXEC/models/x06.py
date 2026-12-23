import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

NAME = "x06_valueemb_mlp"
PIP = []

def _fit_tables(X, num, cat):
    nm, ce = [], []
    for j in num:
        x = np.asarray(X[:, j], dtype=np.float64)
        xf = x[np.isfinite(x)]
        m = float(xf.mean()) if xf.size else 0.0
        s = float(xf.std()) if xf.size else 1.0
        if not np.isfinite(s) or s < 1e-8: s = 1.0
        u, c = np.unique(xf, return_counts=True)
        nm.append((m, s, u[c >= 30]))
    for j in cat:
        x = np.asarray(X[:, j], dtype=np.int64)
        ce.append(np.unique(x[x >= 0]))
    return nm, ce

def _transform(M, num, cat, T):
    nm, ce = T
    n, p, q = len(M), len(num), len(cat)
    cont = np.zeros((n, 4 * p), dtype=np.float32)
    nidx = np.zeros((n, p), dtype=np.int64)
    cidx = np.zeros((n, q), dtype=np.int64)
    for k, j in enumerate(num):
        x = np.asarray(M[:, j], dtype=np.float64)
        ok = np.isfinite(x)
        if ok.any():
            xf = x[ok]; m, s, e = nm[k]
            cont[ok, 4*k] = np.clip((xf - m) / s, -8.0, 8.0)
            cont[ok, 4*k+1] = (np.abs(xf - np.round(xf)) < 1e-6)
            ph = 2.0 * np.pi * (xf - np.floor(xf))
            cont[ok, 4*k+2] = np.sin(ph)
            cont[ok, 4*k+3] = np.cos(ph)
            if e.size:
                pos = np.searchsorted(e, xf)
                v = pos < e.size
                v[v] = (e[pos[v]] == xf[v])
                ids = np.zeros(xf.size, dtype=np.int64)
                ids[v] = pos[v] + 1
                nidx[ok, k] = ids
    for k, j in enumerate(cat):
        x = np.asarray(M[:, j], dtype=np.int64)
        ok = x >= 0; e = ce[k]
        if ok.any() and e.size:
            xo = x[ok]
            pos = np.searchsorted(e, xo)
            v = pos < e.size
            v[v] = (e[pos[v]] == xo[v])
            ids = np.zeros(xo.size, dtype=np.int64)
            ids[v] = pos[v] + 1
            cidx[ok, k] = ids
    return nidx, cont, cidx

class Net(nn.Module):
    def __init__(self, ncards, ccards, nd, cd, p):
        super().__init__()
        self.ne = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(ncards, nd)])
        self.ce = nn.ModuleList([nn.Embedding(c, d) for c, d in zip(ccards, cd)])
        self.drop = nn.Dropout(0.10)
        self.add = nn.ModuleList([nn.Linear(d, 1, bias=False) for d in nd])
        inp = 4 * p + sum(nd) + sum(cd)
        self.mlp = nn.Sequential(
            nn.Linear(inp, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(64, 1))
        for e in list(self.ne) + list(self.ce):
            nn.init.normal_(e.weight, 0.0, 0.01)
        for l in self.add:
            nn.init.normal_(l.weight, 0.0, 0.02)

    def forward(self, ni, xc, ci):
        en = [self.drop(e(ni[:, k])) for k, e in enumerate(self.ne)]
        ec = [self.drop(e(ci[:, k])) for k, e in enumerate(self.ce)]
        out = self.mlp(torch.cat([xc] + en + ec, dim=1))
        for k, l in enumerate(self.add):
            out = out + l(en[k])
        return out

def _dim(k):
    return int(min(8, max(2, np.ceil(np.log2(max(2, k))))))

def _infer(model, ni, xc, ci, dev, bs=32768):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(ni), bs):
            with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                z = model(ni[s:s+bs], xc[s:s+bs], ci[s:s+bs])
            out.append(torch.sigmoid(z.float().squeeze(1)).cpu().numpy())
    if not out: return np.empty(0, dtype=np.float64)
    return np.concatenate(out).astype(np.float64)

def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = dev.type == "cuda"
    T = _fit_tables(Xi, num, cat)
    ni, xc, ci = _transform(Xi, num, cat, T)
    vni, vxc, vci = _transform(Xv, num, cat, T)
    ni = torch.from_numpy(ni).to(dev); xc = torch.from_numpy(xc).to(dev)
    ci = torch.from_numpy(ci).to(dev); vni = torch.from_numpy(vni).to(dev)
    vxc = torch.from_numpy(vxc).to(dev); vci = torch.from_numpy(vci).to(dev)
    yt = torch.as_tensor(np.asarray(yi, dtype=np.float32).reshape(-1), device=dev)
    yv1 = np.asarray(yv).reshape(-1)

    ncards = [len(e) + 1 for _, _, e in T[0]]
    ccards = [len(e) + 1 for e in T[1]]
    nd = [_dim(k) for k in ncards]; cd = [_dim(k) for k in ccards]
    model = Net(ncards, ccards, nd, cd, len(num)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=gpu)
    bs, best_auc, best_ep, bad, best_state = 4096, -1.0, 0, 0, None

    for ep in range(15):
        model.train()
        perm = torch.randperm(len(ni), device=dev)
        for s in range(0, len(ni), bs):
            b = perm[s:s+bs]
            if len(b) < 2: continue
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=gpu):
                logits = model(ni[b], xc[b], ci[b]).squeeze(1)
                loss = lossf(logits, yt[b])
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
        sched.step()
        pv = _infer(model, vni, vxc, vci, dev)
        try:
            auc = float(roc_auc_score(yv1, pv))
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-6:
            best_auc, best_ep, bad = auc, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= 3: break

    if best_state is not None: model.load_state_dict(best_state)
    outs = []
    for M in others:
        oni, oxc, oci = _transform(M, num, cat, T)
        oni = torch.from_numpy(oni).to(dev)
        oxc = torch.from_numpy(oxc).to(dev)
        oci = torch.from_numpy(oci).to(dev)
        outs.append(_infer(model, oni, oxc, oci, dev))
    return outs, {"best_iteration": best_ep, "best_epoch": best_ep, "val_auc": best_auc}
