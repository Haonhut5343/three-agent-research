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
CODE = "90a4d31f8066"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


def add_fields(folder, X, Xt, digest):
    """Second level: appends the OOF per-column evidence of FIELDS_FROM as extra columns behind the raw ones. num and cat do not list them."""
    for name in FIELDS_FROM:
        hits = sorted(glob.glob(f"{folder}/**/{name}_fields.npz", recursive=True))
        assert len(hits) == 1, f"{len(hits)} files {name}_fields.npz, expected one"
        z = np.load(hits[0]); assert str(z["digest"]) == digest and len(z["oof"]) == len(X) and len(z["test"]) == len(Xt), hits[0]
        # test evidence is a mean over fold networks: a spread clearly below 1 means it is smoother than what the second level learned on
        a, b = z["oof"].sum(1, dtype=float), z["test"].sum(1, dtype=float); ratio = z["test"].std(0) / (z["oof"].std(0) + 1e-9)
        print("FIELDS_CHECK=" + json.dumps(dict(name=name, logit_sd_oof=round(float(a.std()), 4), logit_sd_test=round(float(b.std()), 4), logit_mean_shift=round(float(b.mean() - a.mean()), 4),
                                                column_sd_ratio_min_median=[round(float(q), 4) for q in (ratio.min(), np.median(ratio))])), flush=True)
        X, Xt = np.hstack([X, z["oof"]]), np.hstack([Xt, z["test"]])
    return X, Xt


def run(X, y, Xt, num, cat, fold, seed, out, digest, fold_list=range(5), teacher=None):
    """Saves every finished fold, so a restarted kernel in the same folder resumes."""
    oof, test, info = np.full(len(y), np.nan), np.zeros(len(Xt)), []
    Fo = Ft = None  # per-column evidence of generative models, saved for a second level
    for f, h in [(f, h) for f in fold_list for h in range(HALVES)]:
        va = np.flatnonzero(fold == f)
        if HALVES > 1:  # 90 percent of the rows for training instead of 80, the official folds stay the reporting unit
            va = va[np.array_split(np.random.RandomState(7000 + f).permutation(len(va)), HALVES)[h]]
            va.sort()
        tr = np.setdiff1d(np.arange(len(y)), va)
        tag, sf = f"fold{f}" + (f"h{h}" if HALVES > 1 else ""), f + 10 * h
        kw = {} if teacher is None else dict(soft=(Xt.copy(), load_teacher(teacher, f, len(Xt), digest)))
        rows, pvas, ptes, fv, ft = [], [], [], [], []
        for b in range(BAGS):
            i, v = next(StratifiedShuffleSplit(1, test_size=0.1, random_state=2000 + sf + 100 * b).split(tr, y[tr]))
            i, v = tr[i], tr[v]
            path, key = f"{out}/{NAME}_s{seed}_{tag}_bag{b}.npz", f"{digest}-{CODE}-{seed}-{len(Xt)}"
            if os.path.exists(path) and str(np.load(path)["key"]) == key:
                z = np.load(path)
                p1, p2, row, fields = z["pva"], z["pte"], json.loads(str(z["row"])), [z["fva"], z["fte"]] if "fva" in z else None
            else:
                t0 = time.time()
                (p1, p2), extra = fit_predict(X[i].copy(), y[i].copy(), X[v].copy(), y[v].copy(), [X[va].copy(), Xt.copy()], list(num), list(cat), seed + sf + 100 * b, **kw)
                fields = extra.pop("fields", None)  # [rows x columns] for va and test, their row sum plus a constant is the logit
                assert len(p1) == len(va) and len(p2) == len(Xt) and np.isfinite(p1).all() and np.isfinite(p2).all()
                row = dict(auc=round(auc(y[va], p1), 6), sec=round(time.time() - t0, 1),
                           info={k: (u if isinstance(u, (int, float, str)) else str(u)[:80]) for k, u in extra.items()})
                np.savez_compressed(path, pva=p1, pte=p2, row=json.dumps(row), key=key, **({} if fields is None else dict(fva=fields[0].astype(np.float32), fte=fields[1].astype(np.float32))))
            print(json.dumps(dict(fold=int(f), bag=b, **row)), flush=True)
            rows.append(row); pvas.append(p1); ptes.append(p2)
            if fields is not None:
                fv.append(fields[0]); ft.append(fields[1])
        pva, pte = np.mean(pvas, 0), np.mean(ptes, 0)
        row = dict(fold=int(f), **rows[0]) if BAGS == 1 else dict(fold=int(f), auc=round(auc(y[va], pva), 6), bag_auc=[q["auc"] for q in rows],
                   sec=round(sum(q["sec"] for q in rows), 1), info=[q["info"] for q in rows])
        oof[va] = pva
        if fv:
            if Fo is None:
                Fo, Ft = np.zeros((len(y), fv[0].shape[1]), np.float32), np.zeros((len(Xt), fv[0].shape[1]), np.float32)
            Fo[va] = np.mean(fv, 0)
            Ft += np.mean(ft, 0).astype(np.float32) / len(fold_list) / HALVES
        test += pte / len(fold_list) / HALVES
        info.append(row)
    if Fo is not None and len(list(fold_list)) == 5:
        np.savez(f"{out}/{NAME}_fields.npz", oof=Fo, test=Ft, digest=digest)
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


def _network(make, emb, text, names, encode, dev):
    net = make()
    rows = [emb[t] if t < text.head else emb[torch.tensor(encode(", " + (["attrition"] + names)[t - text.head].replace("_", " ") + " is"))].mean(0) for t in text.vocab]
    E = torch.stack(rows).clone()
    net.config.vocab_size, net.config.use_cache = len(E), False
    net.transformer.wte = nn.Embedding(*E.shape); net.lm_head = nn.Linear(E.shape[1], len(E), bias=False)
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
    with torch.autocast(dev.type, torch.bfloat16 if bf else torch.float16, enabled=dev.type == "cuda"):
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


# ---- speed test, EXEC/x430_speed.py ----
HARD, LAST, WINDOW = (240, 200, 3) if FAST else (800, 640, 45)
OFF = dict(GELU=False, COMPILE=False, PAD=1, SORT=False)
ON = dict(GELU=True, COMPILE=True, PAD=8, SORT=False)
PLAN = [
    [("base", OFF, 64, "", 1), ("gelu", {**OFF, "GELU": True}, 64, "", 1), ("compile", ON, 64, "", 1), ("compile batch 16", ON, 16, "", .4), ("base batch 16", OFF, 16, "", .4), ("compile batch 128", ON, 128, "", 1)],
    [("base, card 2", OFF, 64, "", .7), ("sorted", {**OFF, "SORT": True}, 64, "", 1), ("short", OFF, 64, "short", 1), ("batch 128", OFF, 128, "", 1), ("infer", OFF, INFER, "infer", .5), ("compile short", ON, 64, "short", 1), ("compile short batch 128", ON, 128, "short", 1)],
]


def one(card, folder, t_start):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_float32_matmul_precision("high")
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    tr = pd.read_csv(f"{folder}/train.csv", nrows=150000); y = (tr.attrition == "Yes").to_numpy(int); X, _, num, cat = encode(tr, tr.head(10))
    enc, emb, eos, make = _language(); names, levels, orig = _tables(X.shape[1], cat)
    text = Text(X, num, cat, names, levels, orig, enc, eos); C = torch.from_numpy(text.codes(X, y)).to(dev); T = text.table(dev)
    short = T.clone(); inside = torch.tensor([r[0] != text.small[text.head] for r in text.rows], device=dev)
    short[inside] = torch.cat([T[inside][:, 1:], torch.full((int(inside.sum()), 1), -1, device=dev)], 1)
    order = torch.tensor(np.concatenate([[0], 1 + np.random.RandomState(104).permutation(X.shape[1])]), device=dev)[None]
    if card == 0:
        for n, t in (("full", T), ("short", short)):
            q = _lengths(t, C).float() + 1; m = q[: len(q) // 64 * 64].view(-1, 64).max(1).values
            print("LENGTH=" + json.dumps(dict(text=n, mean=round(q.mean().item(), 2), least=int(q.min()), most=int(q.max()), mean_of_batch_max=round(m.mean().item(), 2))), flush=True)
        import transformers
        print("VERSIONS", torch.__version__, transformers.__version__, torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", flush=True)
    for name, flags, batch, kind, share in PLAN[card]:
        if time.time() - t_start > LAST - (90 if flags["COMPILE"] and not FAST else 0):
            print("SKIPPED", name, flush=True); continue
        try:
            globals().update(flags); t, begin = (short if kind == "short" else T), time.time()
            torch.manual_seed(4); net = _network(make, emb, text, names, enc, dev); g = torch.Generator(device=dev).manual_seed(4)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if kind == "infer":
                net.eval(); classes = [int(v) for v in text.index(0, ["No", "Yes"])]; _evidence(net, t, C[:batch], text.eos, order, classes, dev); sync(); a, n = time.time(), 0
                while time.time() - a < WINDOW * share:
                    _evidence(net, t, C[n:n + 4 * batch], text.eos, order, classes, dev); n += 4 * batch
                print("SPEED=" + json.dumps(dict(setting=name, rows_a_second=round(n / (time.time() - a), 1))), flush=True); continue
            net.train(); _fast(net); opt = torch.optim.AdamW(net.parameters(), lr=1e-5, weight_decay=0.0, fused=dev.type == "cuda"); scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
            perm = torch.randperm(len(C), device=dev, generator=g); perm = _grouped(perm, _lengths(t, C), batch, g) if SORT else perm
            took, s, warm = [], 0, None
            while True:
                a = time.time(); c = C[perm[s * batch:(s + 1) * batch]]; loss = _step(net, opt, scaler, t, c, order.expand(len(c), -1), text.eos, dev); sync(); took.append(time.time() - a); s += 1
                if warm is None and s >= 12 and max(took[-6:]) < 2 * min(took[-6:]):
                    warm, first = s, time.time()  # compiled and settled
                if warm and time.time() - first > WINDOW * share or time.time() - begin > 170 or (s + 1) * batch > len(C):
                    break
            w = took[warm or 0:]; mid = float(np.median(w))
            print("SPEED=" + json.dumps(dict(setting=name, batch=batch, rows_a_second=round(batch / mid, 1), rows_a_second_mean=round(batch * len(w) / sum(w), 1), steps=len(w), settled=warm is not None,
                                             start_seconds=round(sum(took[: warm or 0]), 1), loss=round(loss.item(), 4), gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0)), flush=True)
        except Exception as e:
            print("FAILED", name, type(e).__name__, str(e)[:300], flush=True)
        net = opt = None; torch.cuda.empty_cache()


def main():
    a = sys.argv; folder = a[a.index("--data") + 1] if "--data" in a else os.path.dirname(glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)[0])
    if "--card" in a:
        return one(int(a[a.index("--card") + 1]), folder, float(a[a.index("--start") + 1]))
    t0 = time.time(); logs = [f"speed{k}.log" for k in range(2)]
    ps = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--data", folder, "--card", str(k), "--start", str(t0)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(k)}, stdout=open(logs[k], "w"), stderr=subprocess.STDOUT) for k in range(2)]
    while any(p.poll() is None for p in ps) and time.time() - t0 < HARD:
        time.sleep(2)
    for p in ps:
        p.poll() is None and p.kill()
    text = [open(l).read() for l in logs]; rows = [json.loads(l[6:]) for t in text for l in t.splitlines() if l.startswith("SPEED=")]
    print("\n".join(t[-2500:] for t in text)); other = [l[:300] for t in text for l in t.splitlines() if l.startswith(("LENGTH=", "SKIPPED", "FAILED", "VERSIONS"))]
    res = dict(experiment="X-430 speed", submitted=False, seconds=round(time.time() - t0), speed=rows, other=other)
    json.dump(res, open("x430_result.json", "w"), indent=1); print("MODEL_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
