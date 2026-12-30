"""Shared harness for one model family. tools/build_kernel.py joins it with EXEC/models/<name>.py into one Kaggle script.

The model file defines NAME and fit_predict(Xi, yi, Xv, yv, others, num, cat, seed) -> (list of probabilities, info).
REF = X-01 blend (OOF 0.836531): rank mean of lgb_raw, lgb_te, lgb_res.
PRIMARY test, the same for every family: AUC(0.75 REF + 0.25 R(model)) - AUC(REF). A new fourth member with equal share.
Without the X-01 kernel output attached, only the standalone AUC is reported. No submission.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message=".*iprint.*")
DIGEST = "6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67"  # reported by A-003
CODE = "3ab95952d1f5"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
BAGS = 1  # build_kernel.py sets 5 for bagged kernels: 5 inner splits per outer fold, probabilities averaged
FOLDS = ""  # build_kernel.py x71#0+1 sets this: folds to train in this run, see --folds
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


# ---- model x431 ----
"""X-431: the trainer of X-71 made faster, same mathematics. Used for new column orders (seeds 4004, 5005, ...).

Changes against EXEC/models/x71.py, each one a switch, all off = X-71:
GELU: the tanh form of gelu in one kernel instead of five operations. COMPILE: torch.compile for the training steps, scoring stays as it was.
PAD: rows are padded to a multiple of PAD tokens, so few shapes are compiled. Padding stands behind the end token and is masked, it changes no other token.
SORT: batches of rows with equal length. This changes which rows share a batch, so it is NOT the same mathematics and stays off.
Measured by EXEC/kernels/x430.py. Text, steps, learning rates, seeds and scoring as in X-71, dropout draws other random numbers.
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x431_gpt2_fast"
GELU, COMPILE, PAD, SORT = True, True, 4, False
PIP = []
FAST = os.environ.get("GENTF_FAST") == "1"
EP_ORIG, LR_ORIG, BS_ORIG, EPOCHS, LR, BATCH, WARMUP, INFER = (1, 1e-3, 16, 3, 3e-3, 64, 20, 512) if FAST else (60, 5e-5, 16, 5, 7e-5, 64, 300, 512)
ORIG_CSV = "employee_attrition_hr_2026.csv"
_CACHE = {}


def _data_dir():
    a = sys.argv
    if "--data" in a:
        return a[a.index("--data") + 1]
    hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
    return os.path.dirname(hits[0]) if hits else ""


def _tables(k, cat):
    """Column names, text of the category codes, and the original rows as text. Labels of the competition rows are not read here."""
    path = os.path.join(_data_dir(), "train.csv")
    head = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns=["id", "attrition"]) if os.path.exists(path) else None
    if head is None or head.shape[1] != k:
        return [f"column {j}" for j in range(k)], {j: None for j in cat}, None
    names, levels = list(head.columns), {j: sorted(head.iloc[:, j].unique()) for j in cat}
    hits = [p for r in (os.environ.get("ORIG", ""), _data_dir(), "/kaggle/input") if r for p in glob.glob(f"{r}/**/{ORIG_CSV}", recursive=True)]
    if not hits:
        assert FAST, f"{ORIG_CSV} not found, put it into the data folder"
        return names, levels, None
    return names, levels, pd.read_csv(hits[0], dtype=str, keep_default_na=False)


def _language():
    """encode(text) -> token ids, embedding matrix, end token, function that builds the network for a smaller vocabulary."""
    from transformers import GPT2Config, GPT2LMHeadModel
    if FAST:  # no download: pieces of up to three digits and words get random vectors
        ids = {}
        enc = lambda s: [ids.setdefault(t, len(ids) + 1) for t in re.findall(r" ?\d{1,3}| ?[A-Za-z_]+|[^\w]", s)]
        cfg = GPT2Config(vocab_size=4096, n_positions=256, n_embd=32, n_layer=2, n_head=2, attn_implementation="sdpa")
        torch.manual_seed(1)
        return enc, 0.05 * torch.randn(4096, 32), 0, lambda: GPT2LMHeadModel(cfg)
    from transformers import AutoTokenizer
    local = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model.safetensors", recursive=True) if "gpt2" in p]  # Kaggle: steubk/gpt2-openai
    where = local[0] if local else "gpt2"
    tok = AutoTokenizer.from_pretrained(where)
    make = lambda: GPT2LMHeadModel.from_pretrained(where, attn_implementation="sdpa")
    return (lambda s: tok(s, add_special_tokens=False).input_ids), make().transformer.wte.weight.data.clone(), tok.eos_token_id, make


class Text:
    """Rows as short token sequences. Column 0 is the class. Every column name is one new token, values keep their GPT-2 pieces."""

    def __init__(self, X, num, cat, names, levels, orig, encode, eos):
        self.decimal = {j: bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)) for j in num}
        self.levels, self.encode = levels, encode
        self.head = 1_000_000  # head + column = its name token
        cols = [["No", "Yes"]] + [self.words(X[:, j], j) for j in range(X.shape[1])]
        if orig is not None:
            cols = [sorted(set(c) | set(self.clean(orig[n], j - 1))) for j, (c, n) in enumerate(zip(cols, ["attrition"] + names))]
        digits = {t for v in range(1000) for s in (str(v), f" {v}", f".{v}") for t in encode(s)}
        self.vocab = sorted(digits | {eos} | {self.head + j for j in range(len(cols))} | {t for c in cols for v in set(c) for t in encode(" " + v)})
        self.small = {t: i for i, t in enumerate(self.vocab)}
        self.eos = self.small[eos]
        self.known = [set(c) for c in cols]
        self.piece, self.rows = {}, []  # (column, word) -> row of the table

    def words(self, x, j):
        u = np.unique(x)
        if j in self.levels:
            lv = self.levels[j]
            return [lv[int(v)] if lv is not None and 0 <= int(v) < len(lv) else f"c{int(v)}" for v in u]
        return [f"{v:.1f}" if self.decimal[j] else str(int(round(v))) for v in u]

    def clean(self, s, j):
        """Text of the original csv in the format of the competition rows."""
        if j < 0:
            return [{"1": "Yes", "0": "No"}.get(v, v) for v in s]
        if j in self.levels:
            return list(s)
        v = pd.to_numeric(s, errors="coerce").fillna(0).to_numpy(float)
        return [f"{q:.1f}" if self.decimal[j] else str(int(round(q))) for q in v]

    def index(self, col, words):
        """Table rows of words of one column. A word that never occurred in training and cannot be spelled takes the first known word."""
        out = []
        for w in words:
            key = (col, w)
            if key not in self.piece:
                t = self.encode(" " + w)
                if any(q not in self.small for q in t):
                    t = self.encode(" " + sorted(self.known[col])[0])
                self.piece[key] = len(self.rows)
                self.rows.append([self.small[self.head + col]] + [self.small[q] for q in t])
            out.append(self.piece[key])
        return np.array(out)

    def codes(self, X, y=None):
        C = np.empty((len(X), X.shape[1] + 1), np.int64)
        yes_no = self.index(0, ["No", "Yes"])
        C[:, 0] = yes_no[np.asarray(y, int)] if y is not None else yes_no[0]
        for j in range(X.shape[1]):
            u, inv = np.unique(X[:, j], return_inverse=True)
            C[:, j + 1] = self.index(j + 1, self.words(X[:, j], j))[inv.ravel()]
        return C

    def codes_text(self, orig, names):
        return np.stack([self.index(j, self.clean(orig[n], j - 1)) for j, n in enumerate(["attrition"] + names)], 1)

    def table(self, dev):
        w = max(map(len, self.rows))
        return torch.tensor([r + [-1] * (w - len(r)) for r in self.rows], device=dev)


class Head(nn.Linear):
    """Output layer in float32, also inside autocast. bfloat16 rounds a logit of 10 to 20 to steps of 0.06 to 0.12, too coarse for the score."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float())


def _network(make, emb, text, names, encode, dev):
    net = make()
    rows = [emb[t] if t < text.head else emb[torch.tensor(encode(", " + (["attrition"] + names)[t - text.head].replace("_", " ") + " is"))].mean(0) for t in text.vocab]
    E = torch.stack(rows).clone()
    net.config.vocab_size, net.config.use_cache = len(E), False
    net.transformer.wte = nn.Embedding(*E.shape); net.lm_head = Head(E.shape[1], len(E), bias=False)
    net.transformer.wte.weight.data.copy_(E); net.lm_head.weight = net.transformer.wte.weight
    if GELU:
        for b in net.transformer.h:
            b.mlp.act = nn.GELU(approximate="tanh")
    return net.to(dev)


def _sequence(T, codes, order, eos):
    """codes rows x columns, order rows x columns. Token ids, column of every token (k = end token), mask."""
    t = T[codes.gather(1, order)]
    ok = t >= 0
    n, k, w = t.shape
    at = ok.view(n, -1).long().cumsum(1).view_as(ok) - 1
    ln = ok.view(n, -1).sum(1); L = -(-(int(ln.max()) + 1) // PAD) * PAD
    r, c, p = ok.nonzero(as_tuple=True)
    ids, slot = torch.full((n, L), eos, device=t.device), torch.full((n, L), k, device=t.device)
    ids[r, at[r, c, p]] = t[r, c, p]; slot[r, at[r, c, p]] = order[r, c]
    return ids, slot, torch.arange(L, device=t.device)[None] <= ln[:, None]


def _logp(net, ids, dev, plain=False):
    bf = dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8
    with torch.autocast(dev.type, torch.bfloat16 if bf else torch.float16, enabled=dev.type == "cuda" and (net.training or not bf)):  # cards with bfloat16 score in float32
        z = (net.forward if plain else net)(input_ids=ids).logits[:, :-1]  # forward goes round torch.compile
    return -F.cross_entropy(z.float().reshape(-1, z.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(len(ids), -1)


def _lengths(T, C):
    n = (T >= 0).sum(1); return torch.cat([n[c].sum(1) for c in C.split(100000)])


def _grouped(perm, size, batch, g):
    """Sorts by length inside blocks of 64 batches, then mixes the batches."""
    out = []
    for q in perm[: len(perm) // batch * batch].split(64 * batch):
        b = q[size[q].argsort()].view(-1, batch); out.append(b[torch.randperm(len(b), device=q.device, generator=g)].view(-1))
    return torch.cat(out)


def _step(net, opt, scaler, T, c, o, eos, dev):
    ids, _, ok = _sequence(T, c, o, eos)
    m = ok[:, 1:]
    loss = -(_logp(net, ids, dev) * m).sum() / m.sum()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    return loss


def _fast(net):
    if COMPILE:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.suppress_errors = True  # a part that cannot be compiled runs as before
        net.compile(dynamic=False)


def _fit(net, T, C, eos, order, batch, lr, epochs, seed, dev):
    """order None: a new order of all columns, class included, for every row and step."""
    g = torch.Generator(device=dev).manual_seed(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8)
    per = len(C) // batch; total, step, t0 = per * epochs, 0, time.time()
    net.train(); size = _lengths(T, C) if SORT else None
    for ep in range(epochs):
        perm = torch.randperm(len(C), device=dev, generator=g)
        perm = _grouped(perm, size, batch, g) if SORT else perm
        for s in range(per):
            c = C[perm[s * batch:(s + 1) * batch]]
            o = torch.rand(c.shape, device=dev, generator=g).argsort(1) if order is None else order.expand(len(c), -1)
            for q in opt.param_groups:
                q["lr"] = lr * min((step + 1) / WARMUP, max(0.0, (total - step) / max(1, total - WARMUP)))
            loss = _step(net, opt, scaler, T, c, o, eos, dev); step += 1
            if step in (200, total // 2, total):
                print(f"  step {step} of {total} loss {loss.item():.4f} {len(c) * step / (time.time() - t0):.0f} rows a second", flush=True)
    return net.eval()


def _evidence(net, T, C, eos, order, classes, dev):
    """Rows x (columns + 1): log p(piece | before, Yes) - log p(piece | before, No), summed per column, the end token last."""
    out = []
    with torch.no_grad():
        for a in range(0, len(C), INFER):
            c, z = C[a:a + INFER].clone(), []
            for v in (classes[1], classes[0]):
                c[:, 0] = v
                ids, slot, ok = _sequence(T, c, order.expand(len(c), -1), eos)
                z.append(torch.zeros(len(c), C.shape[1] + 1, device=dev).scatter_add_(1, slot[:, 1:], _logp(net, ids, dev, plain=True) * ok[:, 1:]))
            out.append((z[0] - z[1])[:, 1:].float().cpu().numpy())
    return np.concatenate(out)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    X, y = np.vstack([Xi, Xv]), np.concatenate([np.asarray(yi).ravel(), np.asarray(yv).ravel()]).astype(np.int64)  # fixed length, no holdout
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    if "language" not in _CACHE:
        _CACHE["language"], _CACHE["tables"] = _language(), _tables(X.shape[1], cat)
    (encode, emb, eos, make), (names, levels, orig) = _CACHE["language"], _CACHE["tables"]
    text = Text(X, num, cat, names, levels, orig, encode, eos)
    C = [text.codes(X, y)] + [text.codes(np.asarray(z)) for z in others]
    O = None if orig is None else text.codes_text(orig, names)
    classes = [int(v) for v in text.index(0, ["No", "Yes"])]
    T = text.table(dev); C = [torch.from_numpy(c).to(dev) for c in C]
    base = int(seed) // 1000
    torch.manual_seed(base)
    net = _network(make, emb, text, names, encode, dev)
    _fast(net)
    if O is not None:
        net = _fit(net, T, torch.from_numpy(O).to(dev), text.eos, None, BS_ORIG, LR_ORIG, EP_ORIG, base, dev)
    order = torch.tensor(np.concatenate([[0], 1 + np.random.RandomState(100 + base).permutation(X.shape[1])]), device=dev)[None]
    net = _fit(net, T, C[0], text.eos, order, BATCH, LR, EPOCHS, int(seed), dev)
    fields = [_evidence(net, T, c, text.eos, order, classes, dev) for c in C[1:]]
    prior = float(np.log(y.mean() / (1 - y.mean())))
    info = dict(fields=fields, vocabulary=len(text.vocab), pieces=len(text.rows), original_rows=0 if O is None else len(O), order_seed=base, rows=len(X))
    return [0.5 * (1 + np.tanh(0.5 * (f.sum(1, dtype=np.float64) + prior))) for f in fields], info


# ---- X-470 ----
CKPT_MIN = 0.001 if FAST else 20
FT_SHARE, FT_LR, FT_BATCH, FT_GEN = 0.5, 1.5e-5, 32, 0.01  # half an epoch, two passes (Yes and No) of 32 rows a step, no dropout


def _keep(path, net, extra):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(net={k: v.detach().cpu() for k, v in net.state_dict().items() if k != "lm_head.weight"}, **extra), path + ".tmp"); os.replace(path + ".tmp", path)


def _put(net, state):
    miss, more = net.load_state_dict(state, strict=False); assert set(miss) <= {"lm_head.weight"} and not more, (miss, more)
    net.lm_head.weight = net.transformer.wte.weight


def _fit_ckpt(net, T, C, eos, order, batch, lr, epochs, seed, dev, path, back):
    """The loop of _fit with the same random numbers, plus checkpoints. back = a loaded checkpoint or None."""
    g = torch.Generator(device=dev).manual_seed(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8)
    per = len(C) // batch; total, step, t0, perm = per * epochs, 0, time.time(), None
    if back:
        _put(net, back["net"]); opt.load_state_dict(back["opt"]); scaler.load_state_dict(back["scaler"]); step, perm = back["step"], back["perm"].to(dev)
        g.set_state(back["g"]); torch.set_rng_state(back["cpu"]); dev.type == "cuda" and torch.cuda.set_rng_state(back["cuda"], dev); print("  RESUMED at step", step, "of", total, flush=True)
    net.train(); first, last = step, time.time()
    while step < total:
        s = step % per
        if s == 0:
            perm = torch.randperm(len(C), device=dev, generator=g)
        c = C[perm[s * batch:(s + 1) * batch]]
        for q in opt.param_groups:
            q["lr"] = lr * min((step + 1) / WARMUP, max(0.0, (total - step) / max(1, total - WARMUP)))
        loss = _step(net, opt, scaler, T, c, order.expand(len(c), -1), eos, dev); step += 1
        if step in (first + 200, total // 4, total // 2, 3 * total // 4, total):
            v = batch * (step - first) / (time.time() - t0); print(f"  step {step} of {total} loss {loss.item():.4f} {v:.0f} rows a second, {(total - step) * batch / v / 60:.0f} minutes left", flush=True)
        if time.time() - last > CKPT_MIN * 60 and step < total:
            _keep(path, net, dict(phase="main", step=step, opt=opt.state_dict(), scaler=scaler.state_dict(), perm=perm.cpu(), g=g.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None))
            print(f"  CHECKPOINT step {step} of {total}", flush=True); last = time.time()
    return net.eval()


def _finetune(net, T, C, y, eos, order, classes, prior, seed, dev):
    """Log loss of sum log p(token | Yes) - sum log p(token | No) + prior. No dropout, so both passes see the same network."""
    g = torch.Generator(device=dev).manual_seed(seed + 77); opt = torch.optim.AdamW(net.parameters(), lr=FT_LR, weight_decay=0.0, fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8)
    perm = torch.randperm(len(C), device=dev, generator=g)[:int(FT_SHARE * len(C)) // FT_BATCH * FT_BATCH].view(-1, FT_BATCH); y = torch.as_tensor(y, device=dev).float(); net.eval(); t0 = time.time(); run = 0.0
    for k, i in enumerate(perm):
        c = C[i]; a, b = c.clone(), c.clone(); a[:, 0], b[:, 0] = classes[1], classes[0]
        ids, slot, ok = _sequence(T, torch.cat([a, b]), order.expand(2 * len(c), -1), eos)
        s = (_logp(net, ids, dev) * (ok[:, 1:] & (slot[:, 1:] > 0))).sum(1); u, v = s[:len(c)], s[len(c):]
        loss = F.binary_cross_entropy_with_logits(u - v + prior, y[i]) - FT_GEN * torch.where(y[i] > 0, u, v).mean()
        for q in opt.param_groups:
            q["lr"] = FT_LR * min(1.0, (k + 1) / 200) * (1 - k / len(perm))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); run += (loss.detach() - run) / min(k + 1, 500)
        if (k + 1) % max(1, len(perm) // 5) == 0:
            print(f"  fine-tuning step {k + 1} of {len(perm)} loss {float(run):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
    return net


def _prob(f, prior):
    return 0.5 * (1 + np.tanh(0.5 * (f.sum(1, dtype=np.float64) + prior)))


def predict(a, test):
    """Test file from a saved network."""
    m = torch.load(a.predict, map_location="cpu", weights_only=False); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); train = pd.read_csv(f"{a.data}/train.csv"); _, Xt, num, cat = encode(train, test)
    text = Text.__new__(Text); text.__dict__.update(m["text"]); text.encode = None
    encode_, emb, eos, make = _language(); net = _network(make, emb, text, m["names"], encode_, dev); _put(net, {k: v.float() for k, v in m["net"].items()}); net.eval()
    f = _evidence(net, text.table(dev), torch.from_numpy(text.codes(Xt)).to(dev), text.eos, m["order"].to(dev), m["classes"], dev)
    pd.DataFrame(dict(id=test.id, attrition=_prob(f, m["prior"]))).to_csv(f"{a.out}/predicted_test.csv", index=False); print("PREDICTED", len(f), "rows from", a.predict, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--out", default="."); ap.add_argument("--seed", type=int, default=5005); ap.add_argument("--folds", default="9", help="one number: 0 to 4 or 9 = all rows")
    ap.add_argument("--ft", type=int, default=0); ap.add_argument("--resume", default=""); ap.add_argument("--predict", default=""); ap.add_argument("--any-data", action="store_true")
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); f, seed = int(a.folds), a.seed; assert f in (0, 1, 2, 3, 4, 9)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True); assert len(hits) == 1; a.data = os.path.dirname(hits[0]); sys.argv += ["--data", a.data]
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    if a.predict:
        return predict(a, test)
    y, ids = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy(); fold = np.empty(len(y), int)
    for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = k
    digest = split_digest(ids, fold, y); assert a.any_data or digest == DIGEST; X, Xt, num, cat = encode(train, test); va = np.flatnonzero(fold == f); tr = np.setdiff1d(np.arange(len(y)), va); tag = f"x470_s{seed}_fold{f}"
    i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + f).split(tr, y[tr])); rows = np.r_[tr[i], tr[v]]  # the row order of X-431
    s2 = seed + f; base = s2 // 1000; dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_float32_matmul_precision("high")
    (encode_, emb, eos, make), (names, levels, orig) = _language(), _tables(X.shape[1], list(cat)); text = Text(X[rows], list(num), list(cat), names, levels, orig, encode_, eos)
    C = [text.codes(X[rows], y[rows])] + [text.codes(X[va]) if len(va) else np.empty((0, X.shape[1] + 1), np.int64), text.codes(Xt)]; Oc = None if orig is None else text.codes_text(orig, names)
    classes = [int(q) for q in text.index(0, ["No", "Yes"])]; T = text.table(dev); C = [torch.from_numpy(c).to(dev) for c in C]; torch.manual_seed(base); net = _network(make, emb, text, names, encode_, dev); _fast(net); path = f"{a.out}/ckpt/{tag}.pt"
    back = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None; order = torch.tensor(np.concatenate([[0], 1 + np.random.RandomState(100 + base).permutation(X.shape[1])]), device=dev)[None]
    print("JOB", tag, "rows", len(rows), "fine-tuning", a.ft, "device", torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", flush=True)
    if back is None and Oc is not None:
        net = _fit(net, T, torch.from_numpy(Oc).to(dev), text.eos, None, BS_ORIG, LR_ORIG, EP_ORIG, base, dev)
    if back and back["phase"] == "scored":  # everything but the fine-tuning is done
        _put(net, back["net"]); net.eval()
    else:
        net = _fit_ckpt(net, T, C[0], text.eos, order, BATCH, LR, EPOCHS, s2, dev, path, back)
    prior = float(np.log(y[rows].mean() / (1 - y[rows].mean())))

    def score(stem, key, model):
        fv, ft = (_evidence(net, T, C[1], text.eos, order, classes, dev) if len(va) else np.empty((0, X.shape[1] + 1), np.float32)), _evidence(net, T, C[2], text.eos, order, classes, dev)
        pv, pt = (_prob(fv, prior) if len(va) else np.empty(0)), _prob(ft, prior); q = round(auc(y[va], pv), 6) if len(va) else 0.0; assert np.isfinite(pt).all()
        row = dict(auc=q, sec=round(time.time() - t0, 1), info=dict(order_seed=base, rows=len(rows), kind=stem)); np.savez_compressed(f"{a.out}/{stem}_s{seed}_fold{f}_bag0.npz", pva=pv, pte=pt, row=json.dumps(row), key=key, fva=fv.astype(np.float32), fte=ft.astype(np.float32))
        torch.save(dict(net={k: w.detach().half().cpu() for k, w in net.state_dict().items() if k != "lm_head.weight"}, names=names, order=order.cpu(), classes=classes, prior=prior, seed=seed, fold=f, kind=stem,
                        text={k: w for k, w in text.__dict__.items() if k != "encode"}), f"{a.out}/{model}_model.pt")
        print(json.dumps(dict(fold=f, kind=stem, **row)), flush=True)

    stem = "x431_gpt2_fast" if f < 5 else "x470_gpt2_full"
    if not (back and back["phase"] == "scored"):
        score(stem, f"{digest}-{CODE}-{seed}-{len(Xt)}", tag); a.ft and _keep(path, net, dict(phase="scored", step=0))
    if a.ft:
        net = _finetune(net, T, C[0], y[rows], text.eos, order, classes, prior, s2, dev); score("x470_gpt2_ft", f"{digest}-{CODE}ft-{seed}-{len(Xt)}", tag + "_ft")
    os.path.exists(path) and os.remove(path); print("JOB DONE", tag, round((time.time() - t0) / 60, 1), "min", flush=True)


if __name__ == "__main__":
    main()
