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
CODE = "128a05a49c2c"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x365 ----
"""X-365: X-364 without the five columns that a refit does not miss (lane B, X-293: -0.000018, inside the noise). Department stays.

Changes of speed only: gelu in one kernel, torch.compile for the training steps (scoring stays plain), rows padded to a multiple of 4 tokens so that few
shapes are compiled. Speed table: X-430 of lane D, T4, 57 tokens: 257 rows a second plain, 411 with these changes; long text 184.
Version 2: exact scoring on an A100 or L4. bfloat16 has 8 bits, a logit of 10 to 20 is rounded to steps of 0.06 to 0.12, and the score is a difference of
46 such numbers (simulated loss about 0.002 AUC). So the output layer always works in float32, and on cards with bfloat16 the whole scoring does.
A T4 (float16, 11 bits) scores as before.
Needs internet for the weights (Colab) and the original csv in the data folder or in ORIG.
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x365_gpt2_fewer_fast"
LEAVE_OUT = ["business_travel_days_per_year", "education_level", "marital_status", "uses_ai_tools_at_work", "gender"]
COMPILE, PAD = True, 4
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
    """Rows as short token sequences. Column 0 is the class. Only value pieces, the pieces of one column never form the beginning of another value."""

    def __init__(self, X, num, cat, names, levels, orig, encode, eos):
        self.decimal = {j: bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)) for j in num}
        self.levels, self.encode = levels, encode
        self.end = 1_000_000  # end piece
        cols = [["No", "Yes"]] + [self.words(X[:, j], j) for j in range(X.shape[1])]
        if orig is not None:
            cols = [sorted(set(c) | set(self.clean(orig[n], j - 1))) for j, (c, n) in enumerate(zip(cols, ["attrition"] + names))]
        digits = {t for v in range(1000) for s in (str(v), f" {v}", f".{v}") for t in encode(s)}
        self.vocab = sorted(digits | {eos, self.end} | {t for c in cols for v in set(c) for t in encode(" " + v)} | {t for v in range(10) for t in encode(str(v))})
        self.small = {t: i for i, t in enumerate(self.vocab)}
        self.eos = self.small[eos]
        self.known = [set(c) for c in cols]
        self.begins = [{tuple(t[:q]) for w in set(c) for t in [self.spell(w, j)] for q in range(1, len(t))} for j, c in enumerate(cols)]
        self.piece, self.rows = {}, []  # (column, word) -> row of the table

    def spell(self, w, col):
        """Pieces of a word, for one-decimal numbers without the point."""
        if col and self.decimal.get(col - 1):
            a, d = w.split("."); return list(self.encode(" " + a)) + list(self.encode(d))
        return self.encode(" " + w)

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
                t = self.spell(w, col)
                if any(q not in self.small for q in t):
                    t = self.spell(sorted(self.known[col])[0], col)
                self.piece[key] = len(self.rows)
                self.rows.append([self.small[q] for q in t] + ([self.small[self.end]] if tuple(t) in self.begins[col] else []))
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
    """Output layer in float32, also inside autocast."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight.float())


def _network(make, emb, text, names, encode, dev):
    net = make()
    E = torch.stack([emb[t] if t < text.end else emb[encode(",")[0]] for t in text.vocab]).clone()
    net.config.vocab_size, net.config.use_cache = len(E), False
    net.transformer.wte = nn.Embedding(*E.shape); net.lm_head = Head(E.shape[1], len(E), bias=False)
    net.transformer.wte.weight.data.copy_(E); net.lm_head.weight = net.transformer.wte.weight
    N = torch.stack([emb[torch.tensor(encode(", " + n.replace("_", " ") + " is"))].mean(0) - emb.mean(0) for n in ["attrition"] + names] + [torch.zeros(emb.shape[1])])
    net.own, net.next = nn.Embedding(*N.shape), nn.Embedding(*N.shape)
    net.own.weight.data.copy_(N); net.next.weight.data.copy_(N)
    for q in net.transformer.h:
        q.mlp.act = nn.GELU(approximate="tanh")  # the same function in one kernel
    return net.to(dev)


def _sequence(T, codes, order, pad):
    """codes rows x columns, order rows x columns that are read. Token ids, column of every token (number of columns = padding), mask."""
    t = T[codes.gather(1, order)]
    ok = t >= 0
    n, k = len(t), codes.shape[1]
    at = ok.view(n, -1).long().cumsum(1).view_as(ok) - 1
    ln = ok.view(n, -1).sum(1); L = -(-int(ln.max()) // PAD) * PAD
    r, c, p = ok.nonzero(as_tuple=True)
    ids, slot = torch.full((n, L), pad, device=t.device), torch.full((n, L), k, device=t.device)
    ids[r, at[r, c, p]] = t[r, c, p]; slot[r, at[r, c, p]] = order[r, c]
    return ids, slot, torch.arange(L, device=t.device)[None] < ln[:, None]


def _logp(net, ids, slot, dev, plain=False):
    """log p of token 2, 3, ... given the tokens before it and the column it belongs to."""
    bf = dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8
    with torch.autocast(dev.type, torch.bfloat16 if bf else torch.float16, enabled=dev.type == "cuda" and (net.training or not bf)):
        z = (net.forward if plain else net)(inputs_embeds=net.transformer.wte(ids[:, :-1]) + net.own(slot[:, :-1]) + net.next(slot[:, 1:])).logits
    return -F.cross_entropy(z.float().reshape(-1, z.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(len(ids), -1)


def _fast(net):
    if COMPILE:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.suppress_errors = True  # a part that cannot be compiled runs as before
        net.compile(dynamic=False)


def _fit(net, T, C, eos, order, keep, batch, lr, epochs, seed, dev):
    """order None: a new order of the columns in keep, class included, for every row and step."""
    g = torch.Generator(device=dev).manual_seed(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.0, fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 8)
    per = len(C) // batch; total, step, t0 = per * epochs, 0, time.time()
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(C), device=dev, generator=g)
        for s in range(per):
            c = C[perm[s * batch:(s + 1) * batch]]
            o = keep[torch.rand(len(c), len(keep), device=dev, generator=g).argsort(1)] if order is None else order.expand(len(c), -1)
            ids, slot, ok = _sequence(T, c, o, eos)
            m = ok[:, 1:]
            loss = -(_logp(net, ids, slot, dev) * m).sum() / m.sum()
            for q in opt.param_groups:
                q["lr"] = lr * min((step + 1) / WARMUP, max(0.0, (total - step) / max(1, total - WARMUP)))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); step += 1
            if step in (200, total // 2, total):
                print(f"  step {step} of {total} loss {loss.item():.4f} {len(c) * step / (time.time() - t0):.0f} rows a second", flush=True)
    return net.eval()


def _evidence(net, T, C, eos, order, classes, dev):
    """Rows x columns: log p(piece | before, Yes) - log p(piece | before, No), summed per column."""
    out = []
    with torch.no_grad():
        for a in range(0, len(C), INFER):
            c, z = C[a:a + INFER].clone(), []
            for v in (classes[1], classes[0]):
                c[:, 0] = v
                ids, slot, ok = _sequence(T, c, order.expand(len(c), -1), eos)
                z.append(torch.zeros(len(c), C.shape[1] + 1, device=dev).scatter_add_(1, slot[:, 1:], _logp(net, ids, slot, dev, plain=True) * ok[:, 1:]))
            out.append((z[0] - z[1])[:, 1:-1].float().cpu().numpy())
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
    keep = np.array([0] + [1 + j for j, n in enumerate(names) if n not in LEAVE_OUT]); assert len(keep) == 1 + len(names) - len(LEAVE_OUT) or names[0] == "column 0"
    if O is not None:
        net = _fit(net, T, torch.from_numpy(O).to(dev), text.eos, None, torch.tensor(keep, device=dev), BS_ORIG, LR_ORIG, EP_ORIG, base, dev)
    order = np.concatenate([[0], 1 + np.random.RandomState(100 + base).permutation(X.shape[1])])  # the order of X-71 for this seed
    order = torch.tensor(order[np.isin(order, keep)], device=dev)[None]
    net = _fit(net, T, C[0], text.eos, order, None, BATCH, LR, EPOCHS, int(seed), dev)
    fields = [_evidence(net, T, c, text.eos, order, classes, dev) for c in C[1:]]
    prior = float(np.log(y.mean() / (1 - y.mean())))
    info = dict(fields=fields, vocabulary=len(text.vocab), pieces=len(text.rows), tokens_a_row=round(float((T[C[0][:5000].gather(1, order.expand(min(5000, len(C[0])), -1))] >= 0).sum() / min(5000, len(C[0]))), 2), left_out=len(LEAVE_OUT), original_rows=0 if O is None else len(O), order_seed=base, rows=len(X))
    return [0.5 * (1 + np.tanh(0.5 * (f.sum(1, dtype=np.float64) + prior))) for f in fields], info


# ---- TPU ----
JOBS = "9009.0,9009.1,9009.2,9009.3,9009.4,1001.0,10010.0,10010.1"  # seed.fold
import functools

SHORT = "LEAVE_OUT" in globals()
TRAIN_TYPE = "bfloat16"


def _tokens(table, codes, order, eos, L=None):
    """numpy twin of _sequence: ids, column of every token (k = end token or padding), length without the end token."""
    ids, slots, lens = [], [], []
    for a in range(0, len(codes), 50000):
        c = codes[a:a + 50000]; o = np.broadcast_to(order, (len(c), order.shape[1])) if len(order) == 1 else order[a:a + 50000]
        t = table[np.take_along_axis(c, o, 1)]; (n, _, w), k = t.shape, c.shape[1]
        ok = (t >= 0).reshape(n, -1); at = ok.cumsum(1) - 1; ln = ok.sum(1)
        assert L is not None and ln.max() < L + SHORT
        i, s = np.full((n, L), eos, np.int32), np.full((n, L), k, np.int8)
        r, q = np.nonzero(ok)
        i[r, at[r, q]] = t.reshape(n, -1)[r, q]; s[r, at[r, q]] = np.repeat(o, w, axis=1)[r, q]
        ids.append(i); slots.append(s); lens.append(ln.astype(np.int32))
    return np.concatenate(ids), np.concatenate(slots), np.concatenate(lens)


def _from_torch(net):
    """Weights of the torch network as numpy, blocks stacked along the first axis."""
    s = {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()}
    n = net.config.n_layer
    pair = lambda name: (np.stack([s[f"transformer.h.{i}.{name}.weight"] for i in range(n)]), np.stack([s[f"transformer.h.{i}.{name}.bias"] for i in range(n)]))
    return dict(wte=s["transformer.wte.weight"], wpe=s["transformer.wpe.weight"], **(dict(own=s["own.weight"], next=s["next.weight"]) if SHORT else {}), out=(s["transformer.ln_f.weight"], s["transformer.ln_f.bias"]),
                h={k: pair(v) for k, v in dict(n1="ln_1", qkv="attn.c_attn", o="attn.c_proj", n2="ln_2", up="mlp.c_fc", down="mlp.c_proj").items()})


def _jax_net(heads):
    import jax, jax.numpy as jnp
    F32 = jnp.float32

    def logits(p, ids, slots, key=None, rate=0.0, kind=TRAIN_TYPE):
        """Logits of token 2, 3, ... of every row. kind = number type of the body, the output layer is float32."""
        B = jnp.dtype(kind); exact = "highest" if B == F32 else None

        def norm(x, w, to=B):
            x = x.astype(F32); x = x - x.mean(-1, keepdims=True)
            return (x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w[0] + w[1]).astype(to)

        def dense(x, w):
            return (jnp.matmul(x, w[0].astype(B), precision=exact).astype(F32) + w[1]).astype(B)  # the gradient of a bias is a long sum, it needs float32

        def drop(x, key, rate):
            return x if key is None else jnp.where(jax.random.bernoulli(key, 1 - rate, x.shape), x / (1 - rate), 0).astype(x.dtype)

        L = ids.shape[1] - 1; n = p["h"]["n1"][0].shape[0]
        k = [None, None] if key is None else list(jax.random.split(key))
        e = p["wte"][ids[:, :-1]] + p["wpe"][:L]
        if SHORT:
            e = e + p["own"][slots[:, :-1]] + p["next"][slots[:, 1:]]
        x = drop(e, k[0], rate)  # the running sum stays float32, as under autocast in torch, only the products are rounded
        causal = jnp.tril(jnp.ones((L, L), bool))

        def block(x, q):
            w, key = q
            a = [None] * 3 if k[1] is None else list(jax.random.split(key, 3))
            u = dense(norm(x, w["n1"]), w["qkv"]); u = u.reshape(*u.shape[:2], 3, heads, -1)
            s = jnp.einsum("bihd,bjhd->bhij", u[:, :, 0], u[:, :, 1], precision=exact).astype(F32) / np.sqrt(u.shape[-1])
            s = drop(jax.nn.softmax(jnp.where(causal, s, -1e30), -1).astype(B), a[0], rate)
            x = x + drop(dense(jnp.einsum("bhij,bjhd->bihd", s, u[:, :, 2], precision=exact).reshape(x.shape), w["o"]), a[1], rate).astype(F32)
            return x + drop(dense(jax.nn.gelu(dense(norm(x, w["n2"]), w["up"]), approximate=True), w["down"]), a[2], rate).astype(F32), None

        keys = jnp.zeros((n, 1)) if k[1] is None else jax.random.split(k[1], n)
        x, _ = jax.lax.scan(block, x, (p["h"], keys))
        return jnp.matmul(norm(x, p["out"], F32), p["wte"].astype(F32).T, precision="highest")

    return logits


def _programs(heads, rate, devs):
    """Training and scoring programs. Leading axis = chip, no exchange between chips."""
    import jax, jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    shard_map = getattr(jax, "shard_map", None)
    if shard_map is None:
        from jax.experimental.shard_map import shard_map
    mesh = Mesh(np.array(devs), ("chip",)); place = NamedSharding(mesh, P("chip")); logits = _jax_net(heads); tm = jax.tree_util.tree_map

    def each(f):
        return jax.jit(shard_map(lambda *a: tm(lambda x: x[None], f(*tm(lambda x: x[0], a))), mesh=mesh, in_specs=P("chip"), out_specs=P("chip")), donate_argnums=(0,) if f is train else ())

    def seen(lens, L):
        """Tokens 2, 3, ... that count. The long text has an end token behind lens, it counts."""
        t = jnp.arange(1, L)[None]
        return t < lens[:, None] if SHORT else t <= lens[:, None]

    def picked(z, ids):
        return jnp.take_along_axis(z, ids[:, 1:, None], 2)[..., 0] - jax.nn.logsumexp(z, -1)

    def train(state, ids, slots, lens, key, lr):
        """ids steps x rows x tokens. Plain AdamW without weight decay, gradient norm at most 1."""
        def step(st, q):
            p, m, v, t = st; i, c, n, k, r = q; i, c = i.astype(jnp.int32), c.astype(jnp.int32)
            mask = seen(n, i.shape[1])
            loss, g = jax.value_and_grad(lambda p: -(picked(logits(p, i, c, k, rate), i) * mask).sum() / mask.sum())(p)
            cut = jnp.minimum(1.0, 1.0 / (jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g))) + 1e-6)); t = t + 1
            m = tm(lambda a, b: 0.9 * a + 0.1 * cut * b, m, g); v = tm(lambda a, b: 0.999 * a + 0.001 * (cut * b) ** 2, v, g)
            p = tm(lambda x, a, b: x - r * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), p, m, v)
            return (p, m, v, t), loss
        return jax.lax.scan(step, state, (ids, slots, lens, jax.random.split(key, len(lr)), lr))

    def score(p, ids, slots, lens, yes, no):
        """Rows x (columns + 1): evidence per column. The class is one token, only that token differs. All in float32."""
        i, w = ids.astype(jnp.int32), slots.astype(jnp.int32); mask = seen(lens, i.shape[1]); at = 0 if SHORT else 1
        z = [picked(logits(p, i.at[:, at].set(c), w, kind="float32"), i.at[:, at].set(c)) for c in (yes, no)]
        return jnp.zeros((len(i), COLUMNS + 1)).at[jnp.arange(len(i))[:, None], w[:, 1:]].add((z[0] - z[1]) * mask)

    COLUMNS = _CACHE["columns"]
    return each(train), each(score), lambda x: jax.device_put(x, place)


def main():
    os.environ["USE_TORCH_XLA"] = "0"  # transformers must leave the chips to JAX
    import jax
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--out", default="."); ap.add_argument("--jobs", default=JOBS); ap.add_argument("--any-data", action="store_true"); ap.add_argument("--chunk", type=int, default=250)
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True); say = lambda *q: print(f"[{(time.time() - t0) / 60:6.1f} min]", *q, flush=True)
    jax.config.update("jax_default_prng_impl", "rbg")
    devs = jax.devices(); say(len(devs), devs[0].device_kind, "jax", jax.__version__)
    if a.data is None:
        hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
        assert len(hits) == 1, "Add the competition playground-series-s6e12 as notebook input"
        a.data = os.path.dirname(hits[0]); sys.argv += ["--data", a.data]
    train, test = pd.read_csv(f"{a.data}/train.csv"), pd.read_csv(f"{a.data}/test.csv")
    y, rowid = (train.attrition == "Yes").to_numpy(int), train.id.to_numpy(); fold = np.empty(len(y), int)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        fold[va] = f
    digest = split_digest(rowid, fold, y); assert a.any_data or digest == DIGEST, digest
    X, Xt, num, cat = encode(train, test); n, k = X.shape
    encode_text, emb, eos, make = _language(); names, levels, orig = _tables(k, list(cat))
    text = Text(X, list(num), list(cat), names, levels, orig, encode_text, eos)
    C, Ct = text.codes(X, y), text.codes(Xt); O = None if orig is None else text.codes_text(orig, names)
    word = [text.rows[int(v)] for v in text.index(0, ["Yes", "No"])]; yes, no = (w[-1] for w in word); assert all(len(w) == (1 if SHORT else 2) for w in word)
    keep = np.array([0] + [1 + j for j, q in enumerate(names) if q not in (LEAVE_OUT if SHORT else [])]); assert a.any_data or len(keep) == k + 1 - (len(LEAVE_OUT) if SHORT else 0)
    table = text.table(torch.device("cpu")).numpy(); width = (table >= 0).sum(1); L = int(max(width[c[:, keep]].sum(1).max() for c in (C, Ct) + (() if O is None else (O,)))) + (not SHORT)
    net = _network(make, emb, text, names, encode_text, torch.device("cpu")); start = _from_torch(net); heads, rate = net.config.n_head, float(net.config.resid_pdrop); _CACHE["columns"] = k + 1
    say("rows", n, len(Ct), "vocabulary", len(text.vocab), "longest row", L, "columns read", len(keep) - 1, "original rows", 0 if O is None else len(O), "dropout", rate)
    todo = [tuple(map(int, j.split("."))) for j in a.jobs.split(",")]
    todo = [j for j in todo if not glob.glob(f"{a.out}/{NAME}_s{j[0]}_fold{j[1]}_bag0.npz")]
    tm = jax.tree_util.tree_map; go, score, put = _programs(heads, rate, devs); D = len(devs)

    def learn(state, total, batch, lr, rows, seed, label):
        """rows(first step, number of steps) -> tokens and lengths, chips x steps x batch x tokens."""
        t1 = time.time(); done = 0
        while done < total:
            m = min(a.chunk, total - done); s = np.arange(done, done + m)
            rates = lr * np.minimum((s + 1) / WARMUP, np.maximum(0.0, (total - s) / max(1, total - WARMUP)))
            keys = np.stack([np.asarray(jax.random.key_data(jax.random.key(seed(d) * 100003 + done))) for d in range(D)])
            i, w, q = rows(done, m)
            state, loss = go(state, put(i), put(w), put(q), jax.random.wrap_key_data(put(keys)), put(np.tile(rates.astype(np.float32), (D, 1))))
            done += m
            if done == m or done // a.chunk % 20 == 0 or done == total:
                loss = np.asarray(loss); assert np.isfinite(loss).all(), "loss is not finite"
                say(f"{label} step {done} of {total}, loss {np.round(loss[:, -50:].mean(1), 4).tolist()}, {batch * done / (time.time() - t1):.0f} rows a second and chip")
        return state

    for g in range(0, len(todo), D):
        jobs = todo[g:g + D]; real = len(jobs); jobs = (jobs * D)[:D]; t2 = time.time(); say("JOBS", jobs[:real])
        base = [s // 1000 for s, _ in jobs]; order = {b: np.concatenate([[0], 1 + np.random.RandomState(100 + b).permutation(k)]) for b in set(base)}
        order = {b: o[np.isin(o, keep)][None] for b, o in order.items()}
        zero = lambda: put(tm(lambda x: np.zeros((D,) + x.shape, np.float32), start))
        state = (put(tm(lambda x: np.broadcast_to(x, (D,) + x.shape), start)), zero(), zero(), put(np.zeros(D, np.float32)))
        if O is not None:
            per = len(O) // BS_ORIG; mixed = {}
            for b in set(base):  # every row of every epoch in a new column order
                r = np.random.default_rng(b); pick = np.concatenate([r.permutation(len(O))[:per * BS_ORIG] for _ in range(EP_ORIG)])
                i, w, q = _tokens(table, O[pick], keep[r.random((len(pick), len(keep))).argsort(1)], text.eos, L)
                mixed[b] = i.reshape(-1, BS_ORIG, L), w.reshape(-1, BS_ORIG, L), q.reshape(-1, BS_ORIG)
            state = learn(state, per * EP_ORIG, BS_ORIG, LR_ORIG, lambda s, m: tuple(np.stack([mixed[b][z][s:s + m] for b in base]) for z in (0, 1, 2)), lambda d: base[d], "original")
            state = (state[0], zero(), zero(), put(np.zeros(D, np.float32)))
        T = {b: _tokens(table, np.concatenate([C, Ct]), order[b], text.eos, L) for b in set(base)}; say("tokens ready")
        tr = [np.flatnonzero(fold != f) for _, f in jobs]; per = min(map(len, tr)) // BATCH
        perm = [np.concatenate([np.random.default_rng((s + f, e)).permutation(t)[:per * BATCH] for e in range(EPOCHS)]).reshape(-1, BATCH) for (s, f), t in zip(jobs, tr)]
        state = learn(state, per * EPOCHS, BATCH, LR, lambda s, m: tuple(np.stack([T[b][z][p[s:s + m]] for b, p in zip(base, perm)]) for z in (0, 1, 2)), lambda d: jobs[d][0] + jobs[d][1], "competition")
        where = [np.concatenate([np.flatnonzero(fold == f), np.arange(n, n + len(Ct))]) for _, f in jobs]; big = max(map(len, where)); out = []
        ask = [np.concatenate([w, np.zeros(big - len(w), int)]) for w in where]; both = put(np.full(D, yes, np.int32)), put(np.full(D, no, np.int32))
        for s in range(0, big, INFER):  # the last batch is filled up, so one program is enough
            j = [np.resize(q[s:s + INFER], INFER) for q in ask]
            out.append(score(state[0], *(put(np.stack([T[b][z][q] for b, q in zip(base, j)])) for z in (0, 1, 2)), *both))
            if len(out) % 50 == 0:
                out[-1].block_until_ready()
        F = np.concatenate([np.asarray(o) for o in out], 1)[:, :big, 1:-1 if SHORT else None]; say("scored", F.shape)
        for d, (s, f) in enumerate(jobs[:real]):
            va = np.flatnonzero(fold == f); prior = float(np.log(y[tr[d]].mean() / (1 - y[tr[d]].mean()))); e = F[d, :len(where[d])]
            p = 0.5 * (1 + np.tanh(0.5 * (e.sum(1, dtype=np.float64) + prior))); assert np.isfinite(p).all()
            row = dict(auc=round(auc(y[va], p[:len(va)]), 6), sec=round(time.time() - t2, 1), info=dict(machine=f"{D} x {devs[0].device_kind}", order_seed=base[d], rows=len(tr[d])))
            np.savez_compressed(f"{a.out}/{NAME}_s{s}_fold{f}_bag0.npz", pva=p[:len(va)], pte=p[len(va):], row=json.dumps(row), key=f"{digest}-{CODE}-{s}-{len(Xt)}",
                                fva=e[:len(va)].astype(np.float32), fte=e[len(va):].astype(np.float32))
            say("FOLD_RESULT", json.dumps(dict(seed=s, fold=f, **row)))
    say("ALL DONE")


if __name__ == "__main__":
    main()
