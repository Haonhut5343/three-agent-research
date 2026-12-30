"""Main part of X-470, used by tools/build_kernel.py x431+gpt. The recipe of X-431 (same text, steps, seeds, learning rates), new around it:
1. Checkpoints: every CKPT_MIN minutes the whole state goes to <out>/ckpt/<tag>.pt (weights, optimizer, random states). A dead machine costs minutes, not hours: --resume <file>.
2. All rows: fold 9 trains on ALL labelled rows. One run instead of five gives the test scores of a new column order. No OOF, so only for a recipe that is proven on folds.
3. --ft 1: after the normal scoring a short discriminative fine-tuning, loss = log loss of the log-odds that the score uses. Scored apart, the normal files stay as they are.
4. The trained network is saved (<tag>_model.pt, float16, with vocabulary and column order). --predict <model.pt> makes the test file from it without training.
Files: x431_gpt2_fast_s<seed>_fold<0-4>_bag0.npz (joins with the folds of X-431), x470_gpt2_full_s<seed>_fold9_bag0.npz, x470_gpt2_ft_s<seed>_fold<f>_bag0.npz.
"""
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
