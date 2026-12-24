"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "903dbc21df28"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
REFS = ["blend", "lgb_raw", "lgb_te", "lgb_res"]


def rank01(s):
    return rankdata(s) / len(s)


def split_digest(ids, fold, y):
    o = np.argsort(ids, kind="stable")
    rows = "".join(f"{i},{f},{t}\n" for i, f, t in zip(ids[o].tolist(), fold[o].tolist(), y[o].tolist()))
    return hashlib.sha256(rows.encode()).hexdigest()


def placements(y, s):
    """DeLong components: P(score beats a random opposite-class row), ties count half."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    r = rankdata(np.r_[pos, neg])
    return (r[:m] - rankdata(pos)) / n, 1 - (r[m:] - rankdata(neg)) / m


def auc(y, s):
    return float(placements(y, s)[0].mean())


def compare(y, fold, a, b):
    """Paired AUC(a) - AUC(b) with a DeLong 95% interval and the fixed decision rule.

    The interval covers row sampling only, not training variance. mean_fold_delta ignores
    score offsets between folds; distrust a PASS when it disagrees with delta.
    """
    pa, na = placements(y, a)
    pb, nb = placements(y, b)
    d = float(pa.mean() - pb.mean())
    se = float(np.sqrt(np.var(pa - pb, ddof=1) / len(pa) + np.var(na - nb, ddof=1) / len(na)))
    folds = [auc(y[fold == f], a[fold == f]) - auc(y[fold == f], b[fold == f]) for f in range(5)]
    lo, hi = d - 1.96 * se, d + 1.96 * se
    up = sum(x > 0 for x in folds)
    verdict = "PASS" if d >= 1e-4 and lo > 0 and up >= 4 else "REJECT" if hi < 1e-4 else "INCONCLUSIVE"
    return dict(delta=d, mean_fold_delta=float(np.mean(folds)), lower95=lo, upper95=hi, fold_deltas=folds, folds_up=up, verdict=verdict)


def encode(train, test):
    """Label-free integer codes. Real columns keep their exact values."""
    feats = [c for c in train.columns if c not in ("id", "attrition")]
    X, Xt, num, cat = np.empty((len(train), len(feats))), np.empty((len(test), len(feats))), [], []
    for j, c in enumerate(feats):
        if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]):
            X[:, j], Xt[:, j] = train[c], test[c]
            num.append(j)
        else:
            lv = {v: k for k, v in enumerate(sorted(train[c].astype(str).unique()))}
            X[:, j] = train[c].astype(str).map(lv)
            Xt[:, j] = test[c].astype(str).map(lv).fillna(-1)
            cat.append(j)
    assert np.isfinite(X).all() and np.isfinite(Xt).all(), "missing values are not expected"
    return X, Xt, num, cat


def load_ref(folder, ids, fold, y):
    """Private X-01 OOF, accepted only when ids, folds and labels match this run."""
    if folder is None:
        folder = os.path.dirname(glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True)[0])
    out = {}
    for k in REFS:
        d = pd.read_csv(f"{folder}/x01_oof_{k}.csv").set_index("id").loc[ids]
        assert len(d) == len(ids) and (d.fold.to_numpy() == fold).all() and (d.y.to_numpy() == y).all(), k
        out[k] = d.p_yes.to_numpy()
    return out


def load_teacher(folder, f, n, digest):
    """Fold-strict soft labels for the test rows: mean test prediction of bagged models that never saw fold f."""
    ps = []
    for name in TEACHER:
        hits = sorted(glob.glob(f"{folder}/**/{name}_s*_fold{f}_bag*.npz", recursive=True))
        assert len(hits) == 5, f"teacher {name}, fold {f}: expected 5 files, found {len(hits)}"
        for h in hits:
            z = np.load(h)
            assert str(z["key"]).startswith(digest) and len(z["pte"]) == n, h
            ps.append(z["pte"])
    return np.mean(ps, 0)


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    for f in fold_list:
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_fold{f}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + f + 100 * b, **kw)
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key)
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        test += pte / len(fold_list)
        info.append(row)
    return oof, test, info


def summarize(y, fold, p, old):
    res = dict(oof_auc={NAME: auc(y, p)})
    if old:
        ref = old["blend"]
        res["oof_auc"].update({"x01_" + k: auc(y, v) for k, v in old.items()})
        s = 0.75 * ref + 0.25 * rank01(p)
        res["oof_auc"]["ref_plus_model"] = auc(y, s)
        res["comparisons"] = {"ref_plus_model-ref": compare(y, fold, s, ref), f"{NAME}-lgb_te": compare(y, fold, p, old["lgb_te"])}
        res["spearman_with_ref"] = float(np.corrcoef(rank01(p), rank01(ref))[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--ref", help="folder with x01_oof_*.csv"); ap.add_argument("--out", default=".")
    ap.add_argument("--teacher", default="/kaggle/input", help="folder searched for teacher npz files")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0])
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    assert set(train.attrition) == {"Yes", "No"}
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy()
    fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(ids, fold, y)
    assert a.any_data or digest == DIGEST, f"split differs from the A-series: {digest}"
    old = {}
    if a.ref or glob.glob("/kaggle/input/**/x01_oof_blend.csv", recursive=True):
        old = load_ref(a.ref, ids, fold, y)
    X, Xt, num, cat = encode(train, test)
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x30 ----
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


if __name__ == "__main__":
    main()
