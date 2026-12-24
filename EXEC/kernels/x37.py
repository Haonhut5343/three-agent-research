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
CODE = "b7dd8fbdf890"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
HALVES = 1  # build_kernel.py sets 2 for "f10" kernels: each outer fold is scored in two halves, each by models that also train on the other half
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
    for f, h in [(f, h) for f in fold_list for h in range(HALVES)]:
        va = np.flatnonzero(fold == f)
        if HALVES > 1:  # 90 percent of the rows for training instead of 80, the official folds stay the reporting unit
            va = va[np.array_split(np.random.RandomState(7000 + f).permutation(len(va)), HALVES)[h]]
            va.sort()
        tr = np.setdiff1d(np.arange(len(y)), va)
        tag, sf = f"fold{f}" + (f"h{h}" if HALVES > 1 else ""), f + 10 * h
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes = [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + sf + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_{tag}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row = z["pva"], z["pte"], json.loads(str(z["row"]))
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + sf + 100 * b, **kw)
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
        test += pte / len(fold_list) / HALVES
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


# ---- model x37 ----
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


if __name__ == "__main__":
    main()
