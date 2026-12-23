"""Run EXEC/kaggle_job.json: {"jobs": [{"mode": "push" | "collect", "slug", "code", "gpu", "kernel_sources"}]}.

push: private script kernel, internet off, competition data attached. collect: print status and the
*_RESULT= line of the log. Predictions stay on Kaggle. Never submits to the competition.
"""
import json, pathlib, re, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
OWNER, COMP = "mytivi268", "playground-series-s6e12"
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{4,48}")


def kaggle(*a):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def metadata(j):
    assert SLUG.fullmatch(j["slug"]), "bad slug"
    code = (ROOT / j["code"]).resolve()
    assert code.is_relative_to(ROOT / "EXEC") and code.suffix == ".py", "code must be a .py file in EXEC/"
    return code, dict(id=f"{OWNER}/{j['slug']}", title=j["slug"], code_file="script.py", language="python", kernel_type="script",
                      is_private=True, enable_gpu=bool(j.get("gpu")), enable_internet=False, dataset_sources=[],
                      competition_sources=[COMP], kernel_sources=j.get("kernel_sources", []), model_sources=[])


def push(j):
    code, meta = metadata(j)
    code_now, status = kaggle("kernels", "status", meta["id"])
    if code_now == 0 and re.search("running|queued", status, re.I):
        return f"SKIPPED, already active: {status}"
    with tempfile.TemporaryDirectory() as t:
        (pathlib.Path(t) / "script.py").write_text(code.read_text(encoding="utf8"), encoding="utf8")
        (pathlib.Path(t) / "kernel-metadata.json").write_text(json.dumps(meta))
        rc, out = kaggle("kernels", "push", "-p", t)
    return f"rc={rc} {out}"


def collect(j):
    k = f"{OWNER}/{j['slug']}"
    rc, status = kaggle("kernels", "status", k)
    out = [f"rc={rc} {status}"]
    if re.search("complete|error", status, re.I):
        rc, log = kaggle("kernels", "logs", k)
        hits = re.findall(r"[A-Z0-9]+_RESULT=\{.*\}", log.replace('\\"', '"').replace("\\n", "\n"))
        out += hits or ["LOG TAIL: " + log[-3000:]]
    return "\n".join(out)


def main():
    bad = 0
    for j in json.loads((ROOT / "EXEC/kaggle_job.json").read_text())["jobs"]:
        try:
            print("JOB", j["mode"], j["slug"], {"push": push, "collect": collect}[j["mode"]](j), flush=True)
        except Exception as e:
            bad = 1
            print("JOB", j.get("slug"), "FAILED", type(e).__name__, e, flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(main())
