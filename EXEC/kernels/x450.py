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
CODE = "8fb09d54889a"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--ref", help="folder with x01_oof_*.csv"); ap.add_argument("--out", default=".")
    ap.add_argument("--teacher", default="/kaggle/input", help="folder searched for teacher npz files")
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--any-data", action="store_true", help="tests only: skip the official split check")
    ap.add_argument("--folds", default=FOLDS, help="'0,1' trains these folds only and stops, '0+1' starts one process per card, 'merge' takes finished folds from the inputs")
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    if "+" in a.folds:
        same = ["--out", a.out, "--seed", str(a.seed)] + (["--data", a.data] if a.data else []) + (["--ref", a.ref] if a.ref else []) + (["--any-data"] if a.any_data else [])
        ps = [subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), *same, "--folds", part], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g, part in enumerate(a.folds.split("+"))]
        codes = [p.wait() for p in ps]
        print("PARTS", a.folds, "exit codes", codes, flush=True)
        assert not any(codes), "a part failed"
        return
    if a.folds == "merge":
        for p in glob.glob(f"/kaggle/input/**/{NAME}_s{a.seed}_fold*_bag*.npz", recursive=True):
            shutil.copy(p, a.out)
        got = glob.glob(f"{a.out}/{NAME}_s{a.seed}_fold*_bag*.npz")
        assert len(got) == 5 * BAGS * HALVES, f"{len(got)} finished folds found"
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
    if "FIELDS_FROM" in globals() and not a.any_data:
        X, Xt = add_fields("/kaggle/input", X, Xt, digest)
    if a.folds and a.folds != "merge":
        run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, [int(f) for f in a.folds.split(",")])
        print("FOLDS DONE", a.folds, round((time.time() - t0) / 60, 1), "minutes", flush=True)
        return
    p, pt, info = run(X, y, Xt, num, cat, fold, a.seed, a.out, digest, teacher=a.teacher if "TEACHER" in globals() else None)
    res = dict(experiment=NAME, seed=a.seed, split_digest=digest, **summarize(y, fold, p, old), folds=info, submitted=False,
               minutes=round((time.time() - t0) / 60, 1))
    pd.DataFrame(dict(id=ids, fold=fold, y=y, p_yes=p)).to_csv(f"{a.out}/{NAME}_oof.csv", index=False)
    pd.DataFrame(dict(id=test.id, attrition=pt)).to_csv(f"{a.out}/{NAME}_test.csv", index=False)
    with open(f"{a.out}/{NAME}_result.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print("MODEL_RESULT=" + json.dumps(res), flush=True)


# ---- model x450 ----
"""X-450: SmolLM2-135M reads the short text of X-365. Its tokenizer cuts every number into single digits, GPT-2 reads whole pieces.

Same text idea and recipe as X-365: one fixed column order, 60 epochs on the original rows with shuffled columns, 5 on the competition rows, input of a
piece = its vector + own[column] + next[column of the next piece], no decimal point, five columns left out, score by Bayes' rule.
What differs from GPT-2: weights, tokenizer and body (rotary positions). Own dropout of 0.1 as in GPT-2 where the family has none (after the embeddings
and behind both parts of every block). A lone space piece in front of a number is dropped, it is the same for all numbers. Learning rates as in X-365.
Scoring and output layer in float32 on cards with bfloat16 (see X-365 version 2). Weights: HuggingFaceTB/SmolLM2-135M, Apache 2.0, 135M parameters.
Needs internet for the weights (Colab) and the original csv in the data folder or in ORIG.
"""
import functools
import re
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x450_smollm2_short"
MODEL, DROP = "HuggingFaceTB/SmolLM2-135M", 0.1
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
    """encode(text) -> token ids, input vectors, end token, function that builds the network, output vectors (None = tied to the input)."""
    if FAST:  # no download: a small random network of the same family, pieces as its tokenizer would cut them
        from transformers import AutoModelForCausalLM, GPTNeoXConfig, LlamaConfig, Qwen2Config
        ids = {}
        enc = lambda t: [ids.setdefault(q, len(ids) + 1) for q in re.findall(r" ?\d{1,3}| ?[A-Za-z_]+|[^\w]" if "pythia" in MODEL else r"\d| ?[A-Za-z_]+|[^\w]", t)]
        size = dict(vocab_size=4096, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=128, max_position_embeddings=256)
        cfg = GPTNeoXConfig(**size, hidden_dropout=DROP, attention_dropout=DROP) if "pythia" in MODEL else (Qwen2Config if "Qwen" in MODEL else LlamaConfig)(**size, num_key_value_heads=2, attention_dropout=DROP)
        torch.manual_seed(1)
        return enc, 0.05 * torch.randn(4096, 32), 0, lambda: AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa"), None
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok, cfg = AutoTokenizer.from_pretrained(MODEL), AutoConfig.from_pretrained(MODEL)
    cfg.attention_dropout = DROP
    if hasattr(cfg, "hidden_dropout"):
        cfg.hidden_dropout = DROP

    def make():
        try:
            net = AutoModelForCausalLM.from_pretrained(MODEL, config=cfg, attn_implementation="sdpa", dtype=torch.float32)
        except TypeError:  # older transformers
            net = AutoModelForCausalLM.from_pretrained(MODEL, config=cfg, attn_implementation="sdpa", torch_dtype=torch.float32)
        return net.float()

    net = make(); a, z = net.get_input_embeddings().weight.data, net.get_output_embeddings().weight.data
    return (lambda t: tok(t, add_special_tokens=False).input_ids), a.clone(), tok.eos_token_id, make, None if torch.equal(a, z) else z.clone()


class Text:
    """Rows as short token sequences. Column 0 is the class. Only value pieces, the pieces of one column never form the beginning of another value."""

    def __init__(self, X, num, cat, names, levels, orig, encode, eos):
        self.decimal = {j: bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)) for j in num}
        space = list(encode(" 5")); self.space = space[0] if len(space) == 2 else None  # tokenizers that cut single digits: " 5" = space, "5"
        self.levels, self.encode = levels, functools.partial(self.pieces, encode)
        encode = self.encode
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

    def pieces(self, encode, t):
        q = list(encode(t))
        return q[1:] if len(q) > 1 and q[0] == self.space else q

    def spell(self, w, col):
        """Pieces of a word, for one-decimal numbers without the point."""
        if col and self.decimal.get(col - 1):
            a, d = w.split("."); return list(self.encode(" " + a)) + list(self.encode(d))
        return list(self.encode(" " + w))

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


def _behind(part, name):
    setattr(part, name, nn.Sequential(getattr(part, name), nn.Dropout(DROP)))


def _network(make, emb, last, text, names, encode, dev):
    net = make()
    pick = lambda W: torch.stack([W[t] if t < text.end else W[encode(",")[0]] for t in text.vocab]).clone()
    E = pick(emb); wte, head = nn.Embedding(*E.shape), Head(E.shape[1], len(E), bias=False)
    wte.weight.data.copy_(E); head.weight = wte.weight if last is None else nn.Parameter(pick(last))
    net.set_input_embeddings(wte); net.set_output_embeddings(head)
    net.config.vocab_size, net.config.use_cache = len(E), False
    N = torch.stack([emb[torch.tensor(encode(", " + n.replace("_", " ") + " is"))].mean(0) - emb.mean(0) for n in ["attrition"] + names] + [torch.zeros(emb.shape[1])])
    net.own, net.next = nn.Embedding(*N.shape), nn.Embedding(*N.shape)
    net.own.weight.data.copy_(N); net.next.weight.data.copy_(N)
    layers = getattr(net.base_model, "layers"); net.drop_in = 0.0
    if hasattr(layers[0], "self_attn"):  # Llama and Qwen have no dropout of their own behind the parts of a block, GPT-NeoX has
        net.drop_in = DROP
        for q in layers:
            _behind(q.self_attn, "o_proj"); _behind(q.mlp, "down_proj")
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
        e = net.get_input_embeddings()(ids[:, :-1]) + net.own(slot[:, :-1]) + net.next(slot[:, 1:])
        z = (net.forward if plain else net)(inputs_embeds=F.dropout(e, net.drop_in, net.training), use_cache=False).logits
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
    (encode, emb, eos, make, last), (names, levels, orig) = _CACHE["language"], _CACHE["tables"]
    text = Text(X, num, cat, names, levels, orig, encode, eos)
    C = [text.codes(X, y)] + [text.codes(np.asarray(z)) for z in others]
    O = None if orig is None else text.codes_text(orig, names)
    classes = [int(v) for v in text.index(0, ["No", "Yes"])]
    T = text.table(dev); C = [torch.from_numpy(c).to(dev) for c in C]
    base = int(seed) // 1000
    torch.manual_seed(base)
    net = _network(make, emb, last, text, names, encode, dev)
    _fast(net)
    keep = np.array([0] + [1 + j for j, n in enumerate(names) if n not in LEAVE_OUT]); assert len(keep) == 1 + len(names) - len(LEAVE_OUT) or names[0] == "column 0"
    if O is not None:
        net = _fit(net, T, torch.from_numpy(O).to(dev), text.eos, None, torch.tensor(keep, device=dev), BS_ORIG, LR_ORIG, EP_ORIG, base, dev)
    order = np.concatenate([[0], 1 + np.random.RandomState(100 + base).permutation(X.shape[1])])  # the order of X-71 for this seed
    order = torch.tensor(order[np.isin(order, keep)], device=dev)[None]
    net = _fit(net, T, C[0], text.eos, order, None, BATCH, LR, EPOCHS, int(seed), dev)
    fields = [_evidence(net, T, c, text.eos, order, classes, dev) for c in C[1:]]
    prior = float(np.log(y.mean() / (1 - y.mean())))
    info = dict(fields=fields, model=MODEL, parameters=sum(q.numel() for q in net.parameters()), vocabulary=len(text.vocab), pieces=len(text.rows), tokens_a_row=round(float((T[C[0][:5000].gather(1, order.expand(min(5000, len(C[0])), -1))] >= 0).sum() / min(5000, len(C[0]))), 2), left_out=len(LEAVE_OUT), original_rows=0 if O is None else len(O), order_seed=base, rows=len(X))
    return [0.5 * (1 + np.tanh(0.5 * (f.sum(1, dtype=np.float64) + prior))) for f in fields], info


if __name__ == "__main__":
    main()
