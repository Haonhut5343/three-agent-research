"""Driver for Colab. Started detached by Antigravity (queue item A-006) or from a notebook cell of the owner, in both cases pulled from this private kernel.
Only ONE machine at a time may run it, two would train the same fold. (The cloud browser of Claude cannot reach a Colab machine: no WebSocket.)

It takes the jobs from QUEUE one after another. Before every job it pulls this kernel again, so a new version of it on Kaggle changes the queue of a machine
that is already running, and it pulls the trainer again, so a repaired trainer is used at once. On a GPU that is the torch script EXEC/kernels/x71.py
(kernel TRAINER_GPU), known to work there, on a TPU the JAX port EXEC/tpu_main.py (kernel TRAINER_TPU). Both write the same fold files.
A job is seed.fold for GPT-2, or kernel:seed.fold for any other model built with tools/build_kernel.py, for example x301-code:1001.0 (GPU only). Its folds go to
mytivi268/s6e12-x301-code-s1001-fold0. New jobs go in FRONT of the GPT-2 seeds, those only fill the time.
Every finished fold is uploaded as private data set mytivi268/s6e12-gpt2-s<seed>-fold<f>; folds that are there already are skipped.
With no work left, or a trainer that fails twice, it waits WAIT minutes for a new version and then gives the machine back, so that no compute units are lost.
The token stays in the environment of this process, the trainer does not get it. On Kaggle this file does nothing, it is pushed there only to be pulled.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time, traceback

QUEUE = "2002.1,2002.2,x400-code:6006.0,x361-code:1001.0,x402-code:6006.0,x420-code:6006.0,4004.0,4004.1,4004.2,4004.3,4004.4,5005.0,5005.1,5005.2,5005.3,5005.4"  # the TPU kernel x73t-s6e12 has seed 3003
TRAINER_GPU = "mytivi268/gpt2-torch"
TRAINER_TPU = "mytivi268/x73t-s6e12"
WAIT = 40
BASE = ("p11-s6e12", dict(own="p11_own_0.0001", public="p11_0.001"))  # kernel with the best stacks (OOF and test files), one from own models only, one with public models
SHARE = 0.1  # share of the new model, fixed before any score
if not os.path.isdir("/content") or os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):  # Colab has an empty /kaggle/input too
    print("only for Colab"); sys.exit(0)
ME, LOG, OUT = "mytivi268", "/content/train.log", "/content/out"
GPU = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
TRAINER = TRAINER_GPU if GPU else TRAINER_TPU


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
    global TRAINER
    shutil.rmtree("queue", ignore_errors=True)
    if sh("kaggle", "kernels", "pull", f"{ME}/colab-run", "-p", "queue", quiet=True):
        src = open(glob.glob("queue/*.py")[0]).read(); m = re.search(r'^QUEUE = "([a-z0-9.,:-]*)"', src, re.M); t = re.search(rf'^TRAINER_{"GPU" if GPU else "TPU"} = "([a-z0-9/-]+)"', src, re.M)
        TRAINER = t.group(1) if t and t.group(1).startswith(ME + "/") else TRAINER  # a repaired trainer can be another kernel, the TPU run keeps its own
        if m:
            return [j for j in m.group(1).split(",") if j]
    return [j for j in QUEUE.split(",") if j]


def parts(job):
    """x301-code:1001.0 -> (kernel, seed, fold), the plain 2002.1 -> (None, 2002, 1)"""
    k, _, r = job.rpartition(":"); return (k or None, *r.split("."))


def name(job):
    k, s, f = parts(job); return f"s6e12-{k or 'gpt2'}-s{s}-fold{f}"


def there():
    """Folds that are on Kaggle already, read again every time, so a second machine or a new start does not repeat them."""
    return set(re.findall(r"s6e12-[a-z0-9-]+-s\d+-fold\d", " ".join(sh("kaggle", "datasets", "list", "--mine", "--search", "s6e12", "--page", str(k), quiet=True) for k in range(1, 5))))


def train(job):
    kernel, seed, fold = parts(job); source = f"{ME}/{kernel}" if kernel else TRAINER
    shutil.rmtree("code", ignore_errors=True); assert sh("kaggle", "kernels", "pull", source, "-p", "code", quiet=True), "no trainer"
    code = glob.glob("code/*.py")[0]; env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "USE_TORCH_XLA": "0"}; env.pop("KAGGLE_API_TOKEN", None)
    what = ["--seed", seed, "--folds", fold] if GPU else ["--jobs", job]
    out = f"{OUT}/{kernel or 'gpt2'}"; os.makedirs(out, exist_ok=True)
    say("START", job); t = time.time(); text = ""
    with open(LOG, "w") as log:
        p = subprocess.Popen([sys.executable, "-u", code, "--data", "/content/D", "--out", out, *what], stdout=log, stderr=subprocess.STDOUT, env=env)
        while p.poll() is None:
            time.sleep(15); new = open(LOG).read()
            for l in new[len(text):].splitlines():
                if re.search(r"min\]|rows a second|\"auc\"", l):
                    print(l[:260], flush=True)
            text = new
    text = open(LOG).read(); hit = glob.glob(f"{out}/*_s{seed}_fold{fold}_bag0.npz"); m = re.findall(r'"auc": ([0-9.]+)', text)
    if p.returncode or not hit or not m:
        say("FAILED", job, "code", p.returncode); print(text[-3000:], flush=True)
        return hashlib.sha1(open(code, "rb").read()).hexdigest()
    box = f"/content/box/{name(job)}"; shutil.rmtree(box, ignore_errors=True); os.makedirs(box); shutil.copy(hit[0], box)
    json.dump(dict(title=name(job), id=f"{ME}/{name(job)}", licenses=[dict(name="other")]), open(f"{box}/dataset-metadata.json", "w"))
    try:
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


def main():
    os.chdir("/content"); os.makedirs(OUT, exist_ok=True)
    if not os.path.exists("D/train.csv"):
        assert sh("kaggle", "competitions", "download", "-c", "playground-series-s6e12", "-p", "D") and sh("unzip", "-oq", "D/playground-series-s6e12.zip", "-d", "D")
        assert sh("kaggle", "datasets", "download", "uditjain13/employee-attrition-and-hr-analytics-2026", "--unzip", "-p", "D/orig")
    say(GPU or "no GPU, TPU expected", "trainer", TRAINER)
    mine, fails, bad, since, broken = set(), 0, "", None, set()
    while True:
        done = there() | mine; todo = [j for j in queue() if name(j) not in done and j not in broken and (GPU or not parts(j)[0])]
        if todo and fails >= 2:  # the same trainer failed twice: wait for a repaired one
            shutil.rmtree("probe", ignore_errors=True); sh("kaggle", "kernels", "pull", TRAINER, "-p", "probe", quiet=True); f = glob.glob("probe/*.py")
            if f and hashlib.sha1(open(f[0], "rb").read()).hexdigest() != bad:
                fails = 0
        if todo and fails < 2:
            since = None; r = train(todo[0])
            if not r:
                mine.add(name(todo[0])); fails, bad = 0, ""
            elif parts(todo[0])[0]:
                broken.add(todo[0])  # a side model that fails is skipped until the driver starts again, GPT-2 goes on
            else:
                fails, bad = fails + 1, r
            continue
        since = since or time.time()
        if time.time() - since > WAIT * 60:
            return give_back()
        say("waiting", "for a repaired trainer" if todo else "for new jobs", f"{WAIT - (time.time() - since) / 60:.0f} min left"); time.sleep(300)


try:
    main()
except Exception:
    traceback.print_exc(); give_back()
