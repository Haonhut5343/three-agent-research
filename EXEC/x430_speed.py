"""X-430: rows a second of the GPT-2 trainer under different settings. Only speed, no score, nothing is saved but the table.
EXEC/x430_make.py joins harness + X-431 + this file into EXEC/kernels/x430.py.
Two cards, one process each. A setting starts only while time is left, the parent stops everything after HARD seconds.
short = the name tokens are left out, the speed that the text form of X-360 can reach. infer = scoring speed, both classes count as one row.
"""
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
