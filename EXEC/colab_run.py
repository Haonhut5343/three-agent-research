"""Driver for Colab. Started detached by Antigravity (queue item A-006) or from a notebook cell of the owner, in both cases pulled from this private kernel.
At most one machine of a kind: a T4 (takes QUEUE), a big card, A100 or L4 (takes QUEUE_BIG, then QUEUE from its end), a TPU (takes QUEUE_TPU). Two of the same kind would train the same folds.
A big card trains several folds side by side (WORKERS), because the small steps of GPT-2 leave it half idle. (The cloud browser of Claude cannot reach a Colab machine.)

It takes the jobs one after another. Before every job it pulls this kernel again, so a new version of it on Kaggle changes the queue of a machine
that is already running, and it pulls the trainer again, so a repaired trainer is used at once. On a GPU that is the torch script EXEC/kernels/x71.py
(kernel TRAINER_GPU), known to work there, on a TPU the JAX port EXEC/tpu_main.py (kernel TRAINER_TPU). Both write the same fold files.
A job is seed.fold for GPT-2, or kernel:seed.fold for any other model built with tools/build_kernel.py, for example x301-code:1001.0 (GPU only). Its folds go to
mytivi268/s6e12-x301-code-s1001-fold0. New jobs go in FRONT of the GPT-2 seeds, those only fill the time.
Every finished fold is uploaded as private data set mytivi268/s6e12-gpt2-s<seed>-fold<f>; folds that are there already are skipped.
A job that fails twice is left out. With no work left it waits WAIT minutes for a new version and then gives the machine back, so that no compute units are lost.
The token stays in the environment of this process, the trainer does not get it. On Kaggle this file does nothing, it is pushed there only to be pulled.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, threading, time, traceback

QUEUE = "x366-code:7007.0,x366-code:7007.1,x366-code:7007.2,x366-code:7007.3,x366-code:7007.4,x431-code:5005.1,x431-code:5005.2,x431-code:5005.3,x431-code:5005.4,x366-code:9010.0,x366-code:9010.1,x366-code:9010.2,x366-code:9010.3,x366-code:9010.4,x444-code:8008.0,x446-code:16016.0"  # T4. X-366 = short text, 3 epochs, 87 min a fold. X-431 = X-71 (long text) with the fast trainer, 221 min. Short folds first, because a Colab session often dies
QUEUE_BIG = "x431-code:5005.1,x431-code:5005.2,x431-code:5005.3,x431-code:5005.4,x431-code:4004.0,x431-code:4004.1,x431-code:4004.2,x431-code:4004.3,x431-code:4004.4,x445-code:13013.0,x444-code:8008.0,x446-code:16016.0,x366-code:7007.0,x366-code:7007.1,x366-code:7007.2,x366-code:7007.3,x366-code:7007.4"  # A100 and L4 take these, a T4 at the same time takes QUEUE
QUEUE_TPU = "x431-code:4004.0,x431-code:4004.1,x431-code:4004.2,x431-code:4004.3,x431-code:4004.4,x431-code:12012.0,x431-code:12012.1,x431-code:12012.2,x431-code:12012.3,x431-code:12012.4"  # Colab TPU, JAX form of X-431, one fold after another. First fold = speed test
GB = "x444-code:5,x445-code:13,x446-code:5,x452-code:10"  # memory of a job in training, everything else counts as 7. Jobs share a card as long as the sum fits
TRAINER_GPU = "mytivi268/gpt2-torch"
TRAINER_TPU = "mytivi268/x461t-s6e12"
WAIT = 40
BASE = ("p11-s6e12", dict(own="p11_own_0.0001", public="p11_0.001"))  # kernel with the best stacks (OOF and test files), one from own models only, one with public models
SHARE = 0.1  # share of the new model, fixed before any score
if not os.path.isdir("/content") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):  # Colab has an empty /kaggle/input too
    print("only for Colab"); sys.exit(0)
ME, OUT = "mytivi268", "/content/out"
GPU = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
TRAINER = TRAINER_GPU if GPU else TRAINER_TPU
BIG = "A100" in GPU or "L4" in GPU or "H100" in GPU
WORKERS = 5 if "A100" in GPU or "H100" in GPU else 2 if "L4" in GPU else 1  # small steps leave a big card half idle, so several folds share it
CARD = int((re.findall(r"(\d+) MiB", GPU) or ["0"])[0]) / 1024 * 0.95
LOCK, READY_LOCK = threading.RLock(), threading.Lock()
NEED = {}


def sh(*c, tries=3, quiet=False):
    for k in range(tries):
        r = subprocess.run(c, capture_output=True, text=True)
        if r.returncode == 0:
            quiet or print("$", " ".join(c)[:110], "ok", flush=True)
            return r.stdout or " "
        print("$", " ".join(c)[:110], "->", r.returncode, (r.stdout + r.stderr).strip()[-300:], flush=True); time.sleep(10)
    return ""


def say(*x):
    print(time.strftime("[%H:%M UTC]", time.gmtime()), *x, flush=True)


def queue():
    global TRAINER, NEED
    with LOCK:
        shutil.rmtree("queue", ignore_errors=True)
        if not sh("kaggle", "kernels", "pull", f"{ME}/colab-run", "-p", "queue", quiet=True):
            src = open(__file__).read() if "__file__" in globals() else f'QUEUE = "{QUEUE}"\nQUEUE_BIG = "{QUEUE_BIG}"\nQUEUE_TPU = "{QUEUE_TPU}"'
        else:
            src = open(glob.glob("queue/*.py")[0]).read()
    t = re.search(rf'^TRAINER_{"GPU" if GPU else "TPU"} = "([a-z0-9/-]+)"', src, re.M)
    TRAINER = t.group(1) if t and t.group(1).startswith(ME + "/") else TRAINER  # a repaired trainer can be another kernel, the TPU run keeps its own
    NEED = {a: float(b) for a, b in re.findall(r'([a-z0-9-]+):([0-9.]+)', (re.findall(r'^GB = "([^"]*)"', src, re.M) or [GB])[0])}
    get = lambda k: [j for j in (re.findall(rf'^{k} = "([a-z0-9.,:-]*)"', src, re.M) or [""])[0].split(",") if j]
    if not GPU:
        return get("QUEUE_TPU")
    small, big = get("QUEUE"), get("QUEUE_BIG")
    return big + [j for j in small[::-1] if j not in big] if BIG else small  # a big card goes on with the small queue from its end


def parts(job):
    """x301-code:1001.0 -> (kernel, seed, fold), the plain 2002.1 -> (None, 2002, 1)"""
    k, _, r = job.rpartition(":"); return (k or None, *r.split("."))


def name(job):
    k, s, f = parts(job); return f"s6e12-{k or 'gpt2'}-s{s}-fold{f}"


def fits(job, busy):
    """The first job always fits, the next ones only next to the running ones."""
    gb = lambda j: NEED.get(parts(j)[0] or "", 7)
    return not busy or gb(job) + sum(map(gb, busy)) <= CARD


def there():
    """Folds that are on Kaggle already, read again every time, so a second machine or a new start does not repeat them."""
    return set(re.findall(r"s6e12-[a-z0-9-]+-s\d+-fold\d", " ".join(sh("kaggle", "datasets", "list", "--mine", "--search", "s6e12", "--page", str(k), quiet=True) for k in range(1, 5))))


def train(job):
    kernel, seed, fold = parts(job); source = f"{ME}/{kernel}" if kernel and GPU else TRAINER; tag = name(job)[6:]
    here = f"/content/code/{tag}"; shutil.rmtree(here, ignore_errors=True)
    if not sh("kaggle", "kernels", "pull", source, "-p", here, quiet=True):
        say("FAILED", job, "no trainer on Kaggle"); return "none"
    code = glob.glob(f"{here}/*.py")[0]; env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "USE_TORCH_XLA": "0"}; env.pop("KAGGLE_API_TOKEN", None)
    what = ["--seed", seed, "--folds", fold] if GPU else ["--jobs", f"{seed}.{fold}"]
    out, path = f"{OUT}/{kernel or 'gpt2'}", f"/content/logs/{tag}.log"; os.makedirs(out, exist_ok=True); os.makedirs("/content/logs", exist_ok=True)
    say("START", job); t = time.time(); text, told = "", 0
    with open(path, "w") as log:
        p = subprocess.Popen([sys.executable, "-u", code, "--data", "/content/D", "--out", out, *what], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=here)
        while p.poll() is None:
            time.sleep(15); new = open(path).read(); lines = [l for l in new[len(text):].splitlines() if re.search(r"min\]|rows a second|\"auc\"", l)]
            if lines and (WORKERS == 1 or time.time() - told > 300):
                print(f"[{tag}]", lines[-1][:230], flush=True); told = time.time()
            text = new
    text = open(path).read(); hit = glob.glob(f"{out}/*_s{seed}_fold{fold}_bag0.npz"); m = re.findall(r'"auc": ([0-9.]+)', text)
    if p.returncode or not hit or not m:
        say("FAILED", job, "code", p.returncode); print(text[-3000:], flush=True)
        return hashlib.sha1(open(code, "rb").read()).hexdigest()
    box = f"/content/box/{name(job)}"; shutil.rmtree(box, ignore_errors=True); os.makedirs(box); shutil.copy(hit[0], box)
    json.dump(dict(title=name(job), id=f"{ME}/{name(job)}", licenses=[dict(name="other")]), open(f"{box}/dataset-metadata.json", "w"))
    try:
        with READY_LOCK:
            ready_files(job, box)
    except Exception:
        traceback.print_exc(); say("no ready file, the fold itself is fine")
    ok = sh("kaggle", "datasets", "create", "-p", box)  # private is the default
    say("UPLOADED" if ok else "UPLOAD FAILED, the file stays in /content/box", name(job), "AUC", m[-1], f"{(time.time() - t) / 60:.0f} min")
    return ""


def ready_files(job, box):
    """After every fold: files that can go to Kaggle at once. The best stack plus a small fixed share of the new model (mean of all its finished folds).
    Written into the fold's data set and into /content/READY. The gain is measured on the finished folds only, a negative gain is said plainly."""
    import numpy as np, pandas as pd
    from scipy.stats import norm, rankdata
    from sklearn.metrics import roc_auc_score as auc
    z = lambda p: norm.ppf((rankdata(p) - 0.5) / len(p))
    kernel, seed, _ = parts(job); stem = name(job).rsplit("-fold", 1)[0]
    if not glob.glob("base/*_test.csv"):
        assert sh("kaggle", "kernels", "output", f"{ME}/{BASE[0]}", "-p", "base", quiet=True), "no base files"
    for s in there():
        if s.startswith(stem + "-fold") and s != name(job) and not glob.glob(f"/content/box/{s}/*.npz"):
            sh("kaggle", "datasets", "download", f"{ME}/{s}", "--unzip", "-p", f"/content/box/{s}", quiet=True)
    folds = {int(re.search(r"_fold(\d)_", h).group(1)): np.load(h) for h in glob.glob(f"/content/box/{stem}-fold*/*_bag0.npz")}
    os.makedirs("READY", exist_ok=True); new = z(np.mean([z(d["pte"]) for d in folds.values()], 0)); lines = []
    for kind, base in BASE[1].items():
        o = pd.read_csv(f"base/{base}_oof.csv").sort_values("id"); b = pd.read_csv(f"base/{base}_test.csv").sort_values("id")
        assert len(b) == len(new); gain = {}
        for f, d in sorted(folds.items()):
            q = o[o.fold == f]; assert len(q) == len(d["pva"]); y, a, n = q.y.to_numpy(), z(q.p_yes.to_numpy()), z(d["pva"])
            gain[f] = round(auc(y, (1 - SHARE) * a + SHARE * n) - auc(y, a), 6)
        s = (1 - SHARE) * z(b.attrition.to_numpy()) + SHARE * new; g = float(np.mean(list(gain.values())))
        f = f"{stem}_{len(folds)}folds_{kind}.csv"; pd.DataFrame(dict(id=b.id.to_numpy(), attrition=norm.cdf(s / s.std()))).to_csv(f"READY/{f}", index=False)
        shutil.copy(f"READY/{f}", box); lines.append(dict(file=f, base=base, share=SHARE, gain=round(g, 6), gain_by_fold=gain, use=g > 0))
        say("READY TO SUBMIT" if g > 0 else "WEAKER THAN THE STACK, do not submit", f, f"gain {g:+.6f} on fold(s) {sorted(folds)}")
    json.dump(lines, open(f"{box}/ready.json", "w"), indent=1)


def give_back():
    say("no work left, the machine goes back")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:
        say("could not give the machine back, stop the session by hand:", e)


def worker(state):
    """Takes the next job that nobody has. A job that failed twice is left out until the driver starts again."""
    while not state["end"]:
        with LOCK:
            try:
                done = there() | state["mine"]; job = next((j for j in queue() if name(j) not in done and j not in state["busy"] and state["fails"].get(j, 0) < 2 and fits(j, state["busy"])), None)
            except Exception:
                traceback.print_exc(); job = None
            if job:
                state["busy"].add(job); state["since"] = time.time()
        if job:
            try:
                bad = train(job)
            except Exception:
                traceback.print_exc(); bad = "error"
            with LOCK:
                state["busy"].discard(job); state["since"] = time.time()
                if bad:
                    state["fails"][job] = state["fails"].get(job, 0) + 1
                else:
                    state["mine"].add(name(job))
            continue
        if not state["busy"] and time.time() - state["since"] > WAIT * 60:
            state["end"] = True; return
        say("a free place on the card, no job that fits" if state["busy"] else f"waiting for new jobs, {WAIT - (time.time() - state['since']) / 60:.0f} min left"); time.sleep(300)


def main():
    os.chdir("/content"); os.makedirs(OUT, exist_ok=True)
    if not os.path.exists("D/train.csv"):
        assert sh("kaggle", "competitions", "download", "-c", "playground-series-s6e12", "-p", "D") and sh("unzip", "-oq", "D/playground-series-s6e12.zip", "-d", "D")
        assert sh("kaggle", "datasets", "download", "uditjain13/employee-attrition-and-hr-analytics-2026", "--unzip", "-p", "D/orig")
    say(GPU or "no GPU, TPU expected", "trainer", TRAINER, "folds side by side:", WORKERS)
    state = dict(mine=set(), busy=set(), fails={}, since=time.time(), end=False)
    T = [threading.Thread(target=worker, args=(state,)) for _ in range(WORKERS)]
    for k, x in enumerate(T):
        x.start(); time.sleep(60 if k + 1 < len(T) else 0)  # one after another, so that compiling does not happen at the same time
    for x in T:
        x.join()
    give_back()


try:
    main()
except Exception:
    traceback.print_exc(); give_back()
