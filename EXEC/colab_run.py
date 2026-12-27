"""Driver for Colab. The notebook pulls this private kernel and runs it with the jobs, for example: %run colab-run.py 2002.1,2002.2

It fetches the data and the trainer (kernel x73t-s6e12, made from EXEC/tpu_main.py) with the Kaggle token of the Colab secret, trains one job after another
and uploads every finished fold at once as private data set mytivi268/s6e12-gpt2-s<seed>-fold<f>. Started again while a run is active it only watches.
On Kaggle this file does nothing, it is pushed there only to be pulled.
"""
import glob, json, os, re, shutil, subprocess, sys, time

if not os.path.isdir("/content") or os.path.isdir("/kaggle/input"):
    print("only for Colab"); sys.exit(0)
JOBS = sys.argv[1]; TRAINER = "mytivi268/x73t-s6e12"; LOG, OUT = "/content/train.log", "/content/out"


def sh(*c, tries=3):
    for k in range(tries):
        r = subprocess.run(c, capture_output=True, text=True); print("$", " ".join(c)[:110], "->", r.returncode, (r.stdout + r.stderr).strip()[-250:], flush=True)
        if r.returncode == 0:
            return True
        time.sleep(10)
    return False


def alive():
    try:
        os.kill(int(open("/content/pid").read()), 0)
        return "Z" not in open(f"/proc/{open('/content/pid').read()}/stat").read().split(")")[1][:3]
    except (OSError, ValueError):
        return False


os.chdir("/content"); os.makedirs(OUT, exist_ok=True)
if not alive():
    if not os.path.exists("D/train.csv"):
        assert sh("kaggle", "competitions", "download", "-c", "playground-series-s6e12", "-p", "D") and sh("unzip", "-oq", "D/playground-series-s6e12.zip", "-d", "D")
        assert sh("kaggle", "datasets", "download", "uditjain13/employee-attrition-and-hr-analytics-2026", "--unzip", "-p", "D/orig")
    shutil.rmtree("code", ignore_errors=True); assert sh("kaggle", "kernels", "pull", TRAINER, "-p", "code")
    log = open(LOG, "a"); env = {**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "USE_TORCH_XLA": "0"}; env.pop("KAGGLE_API_TOKEN", None)
    p = subprocess.Popen([sys.executable, "-u", glob.glob("code/*.py")[0], "--data", "/content/D", "--out", OUT, "--jobs", JOBS], stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    open("/content/pid", "w").write(str(p.pid)); print("STARTED", JOBS, p.pid, flush=True)
seen, done = 0, set(open("/content/uploaded").read().split()) if os.path.exists("/content/uploaded") else set()
while True:
    live = alive(); text = open(LOG).read() if os.path.exists(LOG) else ""
    for l in text[seen:].splitlines():
        if re.search(r"min\]|Error|error|assert|Traceback", l):
            print(l[:260], flush=True)
    seen = len(text)
    for m in re.findall(r"FOLD_RESULT (\{.*\})", text):
        j = json.loads(m); s, f = j["seed"], j["fold"]; name = f"s6e12-gpt2-s{s}-fold{f}"; hit = glob.glob(f"{OUT}/*_s{s}_fold{f}_bag0.npz")
        if name in done or not hit:
            continue
        box = f"/content/box/{name}"; shutil.rmtree(box, ignore_errors=True); os.makedirs(box); shutil.copy(hit[0], box)
        json.dump(dict(title=name, id=f"mytivi268/{name}", licenses=[dict(name="other")]), open(f"{box}/dataset-metadata.json", "w"))
        if sh("kaggle", "datasets", "create", "-p", box):  # private is the default
            done.add(name); open("/content/uploaded", "w").write(" ".join(sorted(done))); print("UPLOADED", name, f"AUC {j['auc']}", flush=True)
    if not live:
        print("TRAINER ENDED", "uploaded so far:", sorted(done), flush=True); print(text[-600:] if "ALL DONE" not in text[-300:] else "ALL DONE", flush=True)
        break
    time.sleep(20)
