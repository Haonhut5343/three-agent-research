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
