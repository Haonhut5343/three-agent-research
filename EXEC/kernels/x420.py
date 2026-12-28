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
CODE = "e7deb6658bb3"  # build_kernel.py writes the hash of harness + model here, so edited code never reuses saved folds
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


# ---- model x420 ----
"""X-420: DistilRoBERTa reads the row in both directions and is trained to classify it. The first discriminative pretrained reader here.

Each value is cut by the tokenizer of the model (same pieces as GPT-2: " 35", ".", "4"). A column has no token of its own: the mean embedding of the words of
its name is added to every piece of its value, which keeps the sequence short. Score = linear layer on the mean of the last hidden states.
Training rows: Xi only. Xv chooses the epoch (0.5 steps), the outer fold is never used. Expected: more like the trees than GPT-2 is, so it has to show its gain.
Weights: distilbert/distilroberta-base (Apache 2.0), from Hugging Face on Colab, from a data set with "distilroberta" in its path on Kaggle.
"""
import copy, re
import torch
from torch import nn
import torch.nn.functional as F

NAME = "x420_distilroberta"
PIP = []
FAST = os.environ.get("GENTF_FAST") == "1"
WEIGHTS_HF = "distilbert/distilroberta-base"
EPOCHS, HALF, LR, LR_HEAD, BATCH, WARMUP, INFER, DECAY = (6, 2, 2e-3, 2e-3, 64, 20, 512, 0.01) if FAST else (3, 2, 3e-5, 3e-4, 128, 500, 1024, 0.01)
_CACHE = {}


def _names(k, cat):
    """Column names and text of the category codes. Labels are not read here."""
    a = sys.argv
    hits = glob.glob("/kaggle/input/**/playground-series-s6e12/train.csv", recursive=True)
    path = os.path.join(a[a.index("--data") + 1] if "--data" in a else os.path.dirname(hits[0]) if hits else "", "train.csv")
    head = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns=["id", "attrition"]) if os.path.exists(path) else None
    if head is None or head.shape[1] != k:
        return [f"column {j}" for j in range(k)], {j: None for j in cat}
    return list(head.columns), {j: sorted(head.iloc[:, j].unique()) for j in cat}


def _language():
    """encode(text) -> ids, id of the start token, id of the end token, function that builds the network without its head."""
    from transformers import RobertaConfig, RobertaModel
    if FAST:
        ids = {}
        enc = lambda s: [ids.setdefault(t, len(ids) + 5) for t in re.findall(r" ?\d{1,3}| ?[A-Za-z_]+|[^\w]", s)]
        cfg = RobertaConfig(vocab_size=4096, max_position_embeddings=260, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64)
        return enc, 0, 2, lambda: RobertaModel(cfg, add_pooling_layer=False)
    from transformers import AutoTokenizer
    local = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model.safetensors", recursive=True) if "distilroberta" in p.lower()]
    where = local[0] if local else WEIGHTS_HF
    tok = AutoTokenizer.from_pretrained(where)
    make = lambda: RobertaModel.from_pretrained(where, add_pooling_layer=False).float()
    assert make().config.num_hidden_layers == 6, "wrong weights"
    return (lambda s: tok(s, add_special_tokens=False).input_ids), tok.convert_tokens_to_ids("<s>"), tok.convert_tokens_to_ids("</s>"), make


class Pieces:
    """(column, value) -> token ids. The text depends on the value alone, so rows never influence each other."""

    def __init__(self, X, num, cat, levels, encode):
        self.decimal = {j: bool(np.any(np.abs(X[:, j] - np.round(X[:, j])) > 1e-6)) for j in num}
        self.levels, self.encode, self.at, self.rows = levels, encode, {}, []

    def text(self, j, v):
        if j in self.levels:
            lv = self.levels[j]
            return lv[int(v)] if lv is not None and 0 <= int(v) < len(lv) else f"c{int(v)}"
        return f"{v:.1f}" if self.decimal[j] else str(int(round(v)))

    def codes(self, X):
        C = np.empty(X.shape, np.int64)
        for j in range(X.shape[1]):
            u, inv = np.unique(X[:, j], return_inverse=True); out = []
            for v in u:
                key = (j, self.text(j, v))
                if key not in self.at:
                    self.at[key] = len(self.rows); self.rows.append(self.encode(" " + key[1]))
                out.append(self.at[key])
            C[:, j] = np.array(out)[inv.ravel()]
        return C

    def table(self, dev):
        w = max(map(len, self.rows))
        return torch.tensor([r + [-1] * (w - len(r)) for r in self.rows], device=dev)


class Reader(nn.Module):
    def __init__(self, body, names, encode, start, end):
        super().__init__()
        self.body, self.start, self.end = body, start, end
        E = body.get_input_embeddings().weight.data
        self.column = nn.Parameter(torch.stack([torch.zeros(E.shape[1])] + [E[torch.tensor(encode(" " + n.replace("_", " ")))].mean(0) for n in names]))
        self.out = nn.Linear(E.shape[1], 1)

    def forward(self, T, codes):
        t = T[codes]; ok = t >= 0; n, k, w = t.shape
        at = ok.view(n, -1).long().cumsum(1).view_as(ok)  # position 0 is the start token
        ln = ok.view(n, -1).sum(1) + 1; L = int(ln.max()) + 1
        ids, col = torch.full((n, L), self.end, device=t.device), torch.zeros((n, L), dtype=torch.long, device=t.device)
        r, c, p = ok.nonzero(as_tuple=True)
        ids[:, 0] = self.start; ids[r, at[r, c, p]] = t[r, c, p]; col[r, at[r, c, p]] = c + 1
        mask = torch.arange(L, device=t.device)[None] <= ln[:, None]
        h = self.body(inputs_embeds=self.body.get_input_embeddings()(ids) + self.column[col], attention_mask=mask.long()).last_hidden_state.float()
        return self.out((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)).squeeze(1)


def _amp(dev):
    bf = dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8
    return torch.autocast(dev.type, torch.bfloat16 if bf else torch.float16, enabled=dev.type == "cuda"), dev.type == "cuda" and not bf


def _score(net, T, C, dev):
    out = []; net.eval()
    with torch.no_grad(), torch.autocast(dev.type, torch.float16, enabled=_amp(dev)[1]):  # float32 on cards with bfloat16, 8 bits are too few for a score
        for a in range(0, len(C), INFER):
            out.append(net(T, C[a:a + INFER]).double().cpu().numpy())
    return np.concatenate(out)


def fit_predict(Xi, yi, Xv, yv, others, num, cat, seed):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "language" not in _CACHE:
        _CACHE["language"], _CACHE["names"] = _language(), _names(Xi.shape[1], cat)
    (encode, start, end, make), (names, levels) = _CACHE["language"], _CACHE["names"]
    yi, yv = np.asarray(yi, float).ravel(), np.asarray(yv, int).ravel()
    pieces = Pieces(np.asarray(Xi), num, cat, levels, encode)
    C = [torch.from_numpy(pieces.codes(np.asarray(z))).to(dev) for z in [Xi, Xv, *others]]; T = pieces.table(dev)
    torch.manual_seed(int(seed)); g = torch.Generator(device=dev).manual_seed(int(seed))
    net = Reader(make(), names, encode, start, end).to(dev); y = torch.tensor(yi, dtype=torch.float32, device=dev)
    head = [net.column, *net.out.parameters()]; mine = {id(p) for p in head}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in mine], base=LR), dict(params=head, base=LR_HEAD)], lr=LR, weight_decay=DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=_amp(dev)[1])
    per = len(yi) // BATCH; total, step, t0 = per * EPOCHS, 0, time.time()
    marks, best, keep, curve = {round(per * q / HALF) for q in range(1, EPOCHS * HALF + 1)}, -1.0, None, []
    for _ in range(EPOCHS):
        perm = torch.randperm(len(yi), device=dev, generator=g)
        for s in range(per):
            net.train(); b = perm[s * BATCH:(s + 1) * BATCH]
            with _amp(dev)[0]:
                z = net(T, C[0][b])
            loss = F.binary_cross_entropy_with_logits(z.float(), y[b])
            for q in opt.param_groups:
                q["lr"] = q["base"] * min((step + 1) / WARMUP, max(0.0, (total - step) / max(1, total - WARMUP)))
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); step += 1
            if step == 200:
                print(f"  step {step} of {total} loss {loss.item():.4f} {BATCH * step / (time.time() - t0):.0f} rows a second", flush=True)
            if step in marks:
                a = auc(yv, _score(net, T, C[1], dev)); curve.append(round(a, 5))
                print(f"  step {step} of {total} inner auc {a:.5f} {BATCH * step / (time.time() - t0):.0f} rows a second", flush=True)
                if a > best:
                    best, keep = a, copy.deepcopy(net.state_dict())
    net.load_state_dict(keep)
    return [0.5 * (1 + np.tanh(0.5 * _score(net, T, c, dev))) for c in C[2:]], dict(inner=" ".join(map(str, curve)), pieces=len(pieces.rows))


if __name__ == "__main__":
    main()
