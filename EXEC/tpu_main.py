"""Main part for the Kaggle TPU (v5e-8), used by tools/build_kernel.py x71%<jobs>. Replaces the main of the harness.

Same recipe as EXEC/models/x71.py, written in JAX: every chip trains its own network, so eight (seed, fold) jobs run side by side in one compiled program.
Text, vocabulary, column order, learning rates, epochs, dropout and score come from the model file. Differences: bfloat16 as on newer GPUs, other random
numbers, and the token list is made from all labelled rows (their labels are not used for it).
Saved folds have the name and key of the harness, so the usual merge kernel joins them.
"""
import functools


def _tokens(table, codes, order, eos, L=None):
    """numpy twin of _sequence: ids, column of every token (k = end token or padding), length without the end token."""
    ids, slots, lens = [], [], []
    for a in range(0, len(codes), 50000):
        c = codes[a:a + 50000]; o = np.broadcast_to(order, c.shape) if len(order) == 1 else order[a:a + 50000]
        t = table[np.take_along_axis(c, o, 1)]; n, k, w = t.shape
        ok = (t >= 0).reshape(n, -1); at = ok.cumsum(1) - 1; ln = ok.sum(1)
        assert L is not None and ln.max() < L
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
    return dict(wte=s["transformer.wte.weight"], wpe=s["transformer.wpe.weight"], out=(s["transformer.ln_f.weight"], s["transformer.ln_f.bias"]),
                h={k: pair(v) for k, v in dict(n1="ln_1", qkv="attn.c_attn", o="attn.c_proj", n2="ln_2", up="mlp.c_fc", down="mlp.c_proj").items()})


def _jax_net(heads):
    import jax, jax.numpy as jnp
    B16 = jnp.bfloat16

    def norm(x, w):
        x = x.astype(jnp.float32); x = x - x.mean(-1, keepdims=True)
        return (x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w[0] + w[1]).astype(B16)

    def dense(x, w):
        return x @ w[0].astype(B16) + w[1].astype(B16)

    def drop(x, key, rate):
        return x if key is None else jnp.where(jax.random.bernoulli(key, 1 - rate, x.shape), x / (1 - rate), 0).astype(x.dtype)

    def logits(p, ids, key=None, rate=0.0):
        L = ids.shape[1]; n = p["h"]["n1"][0].shape[0]
        k = [None, None] if key is None else list(jax.random.split(key))
        x = drop((p["wte"][ids] + p["wpe"][:L]).astype(B16), k[0], rate)
        causal = jnp.tril(jnp.ones((L, L), bool))

        def block(x, q):
            w, key = q
            a = [None] * 3 if k[1] is None else list(jax.random.split(key, 3))
            u = dense(norm(x, w["n1"]), w["qkv"]); u = u.reshape(*u.shape[:2], 3, heads, -1)
            s = jnp.einsum("bihd,bjhd->bhij", u[:, :, 0], u[:, :, 1]).astype(jnp.float32) / np.sqrt(u.shape[-1])
            s = drop(jax.nn.softmax(jnp.where(causal, s, -1e30), -1).astype(B16), a[0], rate)
            x = x + drop(dense(jnp.einsum("bhij,bjhd->bihd", s, u[:, :, 2]).reshape(x.shape), w["o"]), a[1], rate)
            return x + drop(dense(jax.nn.gelu(dense(norm(x, w["n2"]), w["up"]), approximate=True), w["down"]), a[2], rate), None

        keys = jnp.zeros((n, 1)) if k[1] is None else jax.random.split(k[1], n)
        x, _ = jax.lax.scan(block, x, (p["h"], keys))
        return (norm(x, p["out"]) @ p["wte"].astype(B16).T).astype(jnp.float32)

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

    def picked(z, ids):
        z = z[:, :-1]
        return jnp.take_along_axis(z, ids[:, 1:, None], 2)[..., 0] - jax.nn.logsumexp(z, -1)

    def train(state, ids, lens, key, lr):
        """ids steps x rows x tokens. Plain AdamW without weight decay, gradient norm at most 1."""
        def step(st, q):
            p, m, v, t = st; i, n, k, r = q; i = i.astype(jnp.int32)
            mask = jnp.arange(1, i.shape[1])[None] <= n[:, None]
            loss, g = jax.value_and_grad(lambda p: -(picked(logits(p, i, k, rate), i) * mask).sum() / mask.sum())(p)
            c = jnp.minimum(1.0, 1.0 / (jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree_util.tree_leaves(g))) + 1e-6)); t = t + 1
            m = tm(lambda a, b: 0.9 * a + 0.1 * c * b, m, g); v = tm(lambda a, b: 0.999 * a + 0.001 * (c * b) ** 2, v, g)
            p = tm(lambda x, a, b: x - r * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), p, m, v)
            return (p, m, v, t), loss
        return jax.lax.scan(step, state, (ids, lens, jax.random.split(key, len(lr)), lr))

    def score(p, ids, slots, lens, yes, no):
        """Rows x (columns + 1): evidence per column. The class is token 1, only that token differs."""
        i = ids.astype(jnp.int32); mask = jnp.arange(1, i.shape[1])[None] <= lens[:, None]
        z = [picked(logits(p, i.at[:, 1].set(c)), i.at[:, 1].set(c)) for c in (yes, no)]
        return jnp.zeros((len(i), COLUMNS + 1)).at[jnp.arange(len(i))[:, None], slots[:, 1:].astype(jnp.int32)].add((z[0] - z[1]) * mask)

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
    yes, no = (text.rows[int(v)][1] for v in text.index(0, ["Yes", "No"])); assert all(len(text.rows[int(v)]) == 2 for v in text.index(0, ["Yes", "No"]))
    table = text.table(torch.device("cpu")).numpy(); width = (table >= 0).sum(1); L = int(max(width[c].sum(1).max() for c in (C, Ct) + (() if O is None else (O,)))) + 1
    net = _network(make, emb, text, names, encode_text, torch.device("cpu")); start = _from_torch(net); heads, rate = net.config.n_head, float(net.config.resid_pdrop); _CACHE["columns"] = k + 1
    say("rows", n, len(Ct), "vocabulary", len(text.vocab), "tokens a row", L, "original rows", 0 if O is None else len(O), "dropout", rate)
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
            i, q = rows(done, m)
            state, loss = go(state, put(i), put(q), jax.random.wrap_key_data(put(keys)), put(np.tile(rates.astype(np.float32), (D, 1))))
            done += m
            if done == m or done // a.chunk % 20 == 0 or done == total:
                loss = np.asarray(loss); assert np.isfinite(loss).all(), "loss is not finite"
                say(f"{label} step {done} of {total}, loss {np.round(loss[:, -50:].mean(1), 4).tolist()}, {batch * done / (time.time() - t1):.0f} rows a second and chip")
        return state

    for g in range(0, len(todo), D):
        jobs = todo[g:g + D]; real = len(jobs); jobs = (jobs * D)[:D]; t2 = time.time(); say("JOBS", jobs[:real])
        base = [s // 1000 for s, _ in jobs]; order = {b: np.concatenate([[0], 1 + np.random.RandomState(100 + b).permutation(k)])[None] for b in set(base)}
        zero = lambda: put(tm(lambda x: np.zeros((D,) + x.shape, np.float32), start))
        state = (put(tm(lambda x: np.broadcast_to(x, (D,) + x.shape), start)), zero(), zero(), put(np.zeros(D, np.float32)))
        if O is not None:
            per = len(O) // BS_ORIG; mixed = {}
            for b in set(base):  # every row of every epoch in a new column order
                r = np.random.default_rng(b); pick = np.concatenate([r.permutation(len(O))[:per * BS_ORIG] for _ in range(EP_ORIG)])
                i, _, q = _tokens(table, O[pick], r.random((len(pick), k + 1)).argsort(1), text.eos, L)
                mixed[b] = i.reshape(-1, BS_ORIG, L), q.reshape(-1, BS_ORIG)
            state = learn(state, per * EP_ORIG, BS_ORIG, LR_ORIG, lambda s, m: tuple(np.stack([mixed[b][z][s:s + m] for b in base]) for z in (0, 1)), lambda d: base[d], "original")
            state = (state[0], zero(), zero(), put(np.zeros(D, np.float32)))
        T = {b: _tokens(table, np.concatenate([C, Ct]), order[b], text.eos, L) for b in set(base)}; say("tokens ready")
        tr = [np.flatnonzero(fold != f) for _, f in jobs]; per = min(map(len, tr)) // BATCH
        perm = [np.concatenate([np.random.default_rng((s + f, e)).permutation(t)[:per * BATCH] for e in range(EPOCHS)]).reshape(-1, BATCH) for (s, f), t in zip(jobs, tr)]
        state = learn(state, per * EPOCHS, BATCH, LR, lambda s, m: tuple(np.stack([T[b][z][p[s:s + m]] for b, p in zip(base, perm)]) for z in (0, 2)), lambda d: jobs[d][0] + jobs[d][1], "competition")
        where = [np.concatenate([np.flatnonzero(fold == f), np.arange(n, n + len(Ct))]) for _, f in jobs]; big = max(map(len, where)); out = []
        ask = [np.concatenate([w, np.zeros(big - len(w), int)]) for w in where]; both = put(np.full(D, yes, np.int32)), put(np.full(D, no, np.int32))
        for s in range(0, big, INFER):  # the last batch is filled up, so one program is enough
            j = [np.resize(q[s:s + INFER], INFER) for q in ask]
            out.append(score(state[0], *(put(np.stack([T[b][z][q] for b, q in zip(base, j)])) for z in (0, 1, 2)), *both))
            if len(out) % 50 == 0:
                out[-1].block_until_ready()
        F = np.concatenate([np.asarray(o) for o in out], 1)[:, :big, 1:]; say("scored", F.shape)
        for d, (s, f) in enumerate(jobs[:real]):
            va = np.flatnonzero(fold == f); prior = float(np.log(y[tr[d]].mean() / (1 - y[tr[d]].mean()))); e = F[d, :len(where[d])]
            p = 0.5 * (1 + np.tanh(0.5 * (e.sum(1, dtype=np.float64) + prior))); assert np.isfinite(p).all()
            row = dict(auc=round(auc(y[va], p[:len(va)]), 6), sec=round(time.time() - t2, 1), info=dict(machine=f"{D} x {devs[0].device_kind}", order_seed=base[d], rows=len(tr[d])))
            np.savez_compressed(f"{a.out}/{NAME}_s{s}_fold{f}_bag0.npz", pva=p[:len(va)], pte=p[len(va):], row=json.dumps(row), key=f"{digest}-{CODE}-{s}-{len(Xt)}",
                                fva=e[:len(va)].astype(np.float32), fte=e[len(va):].astype(np.float32))
            say("FOLD_RESULT", json.dumps(dict(seed=s, fold=f, **row)))
    say("ALL DONE")


