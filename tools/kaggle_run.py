"""Kaggle runner. The workflow "Kaggle run" calls it with the job files that a push changed: EXEC/kaggle_job.json (lane A) or EXEC/jobs/<lane>.json.
A job file is {"note": "...", "jobs": [...]}. Send it with tools/job.py. Only the lane named in SHARED/coordinator.json may use the mode submit.

{"mode": "push", "slug", "code", "gpu": false, "kernel_sources": [], "dataset_sources": []}   private script kernel, internet off
{"mode": "status", "slugs": [...]}                                                            one status line per kernel
{"mode": "collect", "slug"}                                                                   status, result JSON or log tail
{"mode": "inventory"}                                                                         own kernels, private bank, submissions
{"mode": "quota"}                                                                              GPU and TPU hours left this week
{"mode": "leaderboard"}                                                                       public score needed for the top 1, 2, 5, 10 percent, own rank
{"mode": "filehash", "dataset"}                                                              sha256 of the test files in a private data set
{"mode": "submit", "id", "slug" or "dataset", "file", "sha256", "message", "not_before_utc"}  checked upload, at most 5 per UTC day
{"mode": "public", "search": ["gentf"], "pull": ["user/notebook"], "scripts": ["user/dataset"]}                             lists public notebooks of the competition, prints source code for reading
Only the account mytivi268. Predictions stay on Kaggle and on the short-lived runner, they are never printed or committed.
"""
import csv, datetime as dt, hashlib, io, json, math, pathlib, re, subprocess, sys, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
OWNER, COMP, ROWS, CAP = "mytivi268", "playground-series-s6e12", 299867, 5
BANK, ANCHOR = f"{OWNER}/s6e12-private-bank", f"{OWNER}/x01-s6e12-cpu"
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{4,48}")


def kaggle(*a):
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def status(k):
    rc, s = kaggle("kernels", "status", k)
    return s.splitlines()[-1][:300] if s else f"rc={rc}"


def public(j):
    """Public notebooks: list by search word, or print the code of named ones. For reading only, nothing is stored."""
    for w in j.get("search", []):
        rc, t = kaggle("kernels", "list", "--competition", COMP, "-s", w, "--sort-by", "voteCount", "--page-size", "20", "-v")
        print("PUBLIC", w, rc, "\n" + "\n".join("  " + x[:200] for x in t.splitlines()), flush=True)
    for ref in j.get("pull", []):
        assert re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref), "bad notebook name"
        with tempfile.TemporaryDirectory() as d:
            rc, t = kaggle("kernels", "pull", ref, "-p", d, "-m")
            for f in sorted(pathlib.Path(d).iterdir()):
                c = f.read_text(encoding="utf8", errors="replace")
                if f.suffix == ".ipynb":
                    c = "\n\n".join("# --- cell\n" + "".join(q["source"]) for q in json.loads(c)["cells"] if q["cell_type"] in ("code", "markdown"))
                [print("SOURCE", ref, f.name, len(c), json.dumps(c[a:a + 30000]), flush=True) for a in range(0, min(len(c), 240000), 30000)]  # the log drops very long lines
            if rc:
                print("SOURCE", ref, "failed", t[-300:], flush=True)
    for ref in j.get("scripts", []):  # training scripts and notes that authors publish with their data sets
        assert re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", ref), "bad data set name"
        rc, t = kaggle("datasets", "files", ref, "--page-size", "200", "-v")
        print("FILES", ref, rc, json.dumps(t[:6000]), flush=True)
        names = [x.split(",")[0] for x in t.splitlines()]
        for n in [n for n in names if re.search(r"\.(py|md|txt|ipynb)$", n)][:12]:
            with tempfile.TemporaryDirectory() as d:
                rc, t = kaggle("datasets", "download", ref, "-f", n, "-p", d)
                for f in pathlib.Path(d).iterdir():
                    b = f.read_bytes()
                    if b[:2] == b"PK":
                        import zipfile
                        z = zipfile.ZipFile(io.BytesIO(b)); b = z.read(z.namelist()[0])
                    print("SOURCE", ref, n.replace(" ", "_"), len(b), json.dumps(b.decode("utf8", "replace")[:60000]), flush=True)
    return "ok"


def metadata(j):
    assert SLUG.fullmatch(j["slug"]), "bad slug"
    code = (ROOT / j["code"]).resolve()
    assert code.is_relative_to(ROOT / "EXEC") and code.suffix == ".py", "code must be a .py file in EXEC/"
    return code, dict(id=f"{OWNER}/{j['slug']}", title=j["slug"], code_file="script.py", language="python", kernel_type="script",
                      is_private=True, enable_gpu=bool(j.get("gpu")), enable_internet=False, dataset_sources=j.get("dataset_sources", []),
                      competition_sources=[COMP], kernel_sources=j.get("kernel_sources", []), model_sources=[])


def quota(j):
    """Weekly GPU and TPU hours of the account."""
    rc, out = kaggle("quota")
    print("QUOTA", rc, out, flush=True)
    return "ok"


def drop_probe(j):
    """Deletes an own probe kernel, also a queued one. Only slugs that end with -probe, nothing else can be deleted here."""
    assert re.fullmatch(r"[a-z0-9-]+-probe", j["slug"]), "only probe kernels"
    rc, out = kaggle("kernels", "delete", f"{OWNER}/{j['slug']}", "--yes")
    return f"rc={rc} {out}"


def push(j):
    code, meta = metadata(j)
    s = status(meta["id"])
    if re.search("running|queued", s, re.I):
        return f"SKIPPED, already active: {s}"
    with tempfile.TemporaryDirectory() as t:
        (pathlib.Path(t) / "script.py").write_text(code.read_text(encoding="utf8"), encoding="utf8")
        (pathlib.Path(t) / "kernel-metadata.json").write_text(json.dumps(meta))
        rc, out = kaggle("kernels", "push", "-p", t, *(["--accelerator", "TpuV5E8"] if j.get("tpu") else ["--accelerator", "NvidiaTeslaT4"] if j.get("gpu") else []))
    return f"rc={rc} {out}"


def collect(j):
    k = f"{OWNER}/{j['slug']}"
    s = status(k); out = [s]
    if not re.search("complete|error|cancel", s, re.I):
        return s
    with tempfile.TemporaryDirectory() as t:
        kaggle("kernels", "output", k, "-p", t, "-o")
        for f in sorted(pathlib.Path(t).rglob("*")):
            if f.is_file() and f.suffix in (".json", ".csv"):
                out.append(f"FILE {f.name} {f.stat().st_size} {hashlib.sha256(f.read_bytes()).hexdigest()}")
            if f.name.endswith("_result.json"):
                out.append("RESULT_JSON " + f.name + " " + json.dumps(json.loads(f.read_text())))
        logs = "\n".join(f.read_text(errors="replace") for f in pathlib.Path(t).glob("*.log"))
    if not any(x.startswith("RESULT_JSON") for x in out):
        out.append("LOG TAIL: " + (logs or kaggle("kernels", "logs", k)[1])[-3000:])
    return "\n".join(out)


def parse_submissions(s):
    """Rows of the CSV answer. The header may start with a ref column, so begin at the header LINE, not at a column name."""
    lines = s.splitlines()
    start = [i for i, x in enumerate(lines) if "fileName" in x.split(",") and "description" in x.split(",")]
    if not start:
        assert "no submissions" in s.lower(), "unknown answer: " + s[-200:]
        return []
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start[0]:]))))
    assert all(re.match(r"\d{4}-\d\d-\d\d", r["date"]) and None not in r for r in rows), "columns are shifted"
    return rows


def submissions():
    rc, s = kaggle("competitions", "submissions", "-c", COMP, "-v")
    assert rc == 0, s[-300:]
    return parse_submissions(s)


def inventory(_):
    out = ["KERNELS\n" + kaggle("kernels", "list", "--mine", "--page-size", "100", "--sort-by", "dateRun", "-v")[1]]
    out.append("BANK\n" + kaggle("datasets", "files", BANK, "--page-size", "200", "-v")[1])
    out.append("SUBMISSIONS\n" + json.dumps(submissions()))
    return "\n".join(out)


def leaderboard(_):
    """Only numbers: how many teams, the public score at the top percents, our own place."""
    with tempfile.TemporaryDirectory() as t:
        rc, o = kaggle("competitions", "leaderboard", COMP, "--download", "-p", t)
        for z in pathlib.Path(t).rglob("*.zip"):
            subprocess.run(["unzip", "-oq", str(z), "-d", t])
        f = list(pathlib.Path(t).rglob("*.csv")); assert f, o[-300:]
        rows = list(csv.DictReader(io.StringIO(f[0].read_text(encoding="utf-8-sig"))))
    key = next(k for k in rows[0] if k.lower() == "score"); who = [k for k in rows[0] if "member" in k.lower()]
    s = sorted((float(r[key]) for r in rows if r[key]), reverse=True); own = [float(r[key]) for r in rows if any(OWNER in (r[k] or "").lower().replace(" ", "").split(",") for k in who)]
    return json.dumps(dict(teams=len(s), cut={f"top{q}pct": s[max(0, int(len(s) * q / 100) - 1)] for q in (1, 2, 5, 10, 20)}, median=s[len(s) // 2], own=own[:1], own_rank=1 + sum(x > own[0] for x in s) if own else None))


def check_file(path, sha):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == sha, "sha256 differs from the entry"
    rows = list(csv.reader(io.StringIO(raw.decode())))
    assert rows[0] == ["id", "attrition"] and len(rows) == ROWS + 1, "header or row count"
    ids, p = [r[0] for r in rows[1:]], [float(r[1]) for r in rows[1:]]
    assert len(set(ids)) == ROWS and all(map(math.isfinite, p)) and len(set(p)) > 1000, "ids or values"


def filehash(j):
    """sha256, rows and mean of prediction files in one of our private data sets, before an upload."""
    out = []
    with tempfile.TemporaryDirectory() as t:
        names = [x.split(",")[0] for x in kaggle("datasets", "files", j["dataset"], "-v")[1].splitlines()]
        for n in [n for n in names if n.endswith("_test.csv")]:
            rc, o = kaggle("datasets", "download", j["dataset"], "-f", n, "-p", t)
            if rc:
                out.append(f"{n} rc={rc} {o[-200:]!r}")
        for z in pathlib.Path(t).rglob("*.zip"):
            subprocess.run(["unzip", "-oq", str(z), "-d", t])
        for f in sorted(pathlib.Path(t).rglob("*_test.csv")):
            v = [float(x[1]) for x in list(csv.reader(open(f)))[1:]]
            out.append(f"FILE {f.name} {hashlib.sha256(f.read_bytes()).hexdigest()} rows {len(v)} mean {sum(v) / len(v):.5f}")
        out += ["names " + " ".join(sorted(f"{f.name}:{f.stat().st_size}" for f in pathlib.Path(t).rglob("*") if f.is_file()))[:600]]
    return "\n".join(out)


def submit(j):
    now = dt.datetime.now(dt.timezone.utc)
    assert now >= dt.datetime.fromisoformat(j["not_before_utc"].replace("Z", "+00:00")), "too early"
    assert "rc=" not in status(ANCHOR) and re.search("complete", status(ANCHOR), re.I), f"the token does not belong to {OWNER}"
    old = submissions(); note = f"{j['id']} "
    assert not any(r["description"].startswith(note) for r in old), "already uploaded"
    today = [r for r in old if r["date"][:10] == now.date().isoformat()]
    assert len(today) < CAP, f"{len(today)} uploads today"
    with tempfile.TemporaryDirectory() as t:
        if "dataset" in j:
            rc, o = kaggle("datasets", "download", j["dataset"], "-f", j["file"], "-p", t)
        else:
            rc, o = kaggle("kernels", "output", f"{OWNER}/{j['slug']}", "-p", t, "-o")
        hits = [f for f in pathlib.Path(t).rglob("*") if f.name == pathlib.Path(j["file"]).name]
        if not hits:
            for z in pathlib.Path(t).rglob("*.zip"):
                subprocess.run(["unzip", "-oq", str(z), "-d", t])
            hits = [f for f in pathlib.Path(t).rglob("*") if f.name == pathlib.Path(j["file"]).name]
        assert len(hits) == 1, f"{len(hits)} files named {j['file']}: {o[-200:]}"
        check_file(hits[0], j["sha256"])
        rc, o = kaggle("competitions", "submit", "-c", COMP, "-f", str(hits[0]), "-m", note + j["message"])
    out = [f"rc={rc} {o[-300:]}"]
    for _ in range(20):  # never upload again when the answer is unclear, only list
        time.sleep(15)
        r = [r for r in submissions() if r["description"].startswith(note)]
        if r and re.search("complete|error", r[0]["status"], re.I):
            out.append("SCORE " + json.dumps(r[0])); break
    return "\n".join(out)


def main(files):
    bad = 0; boss = json.loads((ROOT / "SHARED/coordinator.json").read_text())["lane"]
    anchor = status(ANCHOR)  # a private kernel, so only its owner can read it
    if not re.search("complete", anchor, re.I):
        print("STOPPED, the token cannot read", ANCHOR, "-> wrong account or bad token:", anchor)
        return 1
    print("ACCOUNT OK", OWNER, flush=True)
    act = dict(leaderboard=leaderboard, push=push, drop_probe=drop_probe, quota=quota, filehash=filehash, public=public, collect=collect, inventory=inventory, submit=submit, status=lambda j: "\n".join(f"{s}: {status(f'{OWNER}/{s}')}" for s in j["slugs"]))
    for lane, j in [("A" if f.name == "kaggle_job.json" else f.stem, j) for f in files for j in json.loads(f.read_text())["jobs"]]:
        name = j.get("slug") or j.get("id") or ""
        try:
            assert j["mode"] != "submit" or lane == boss, f"only lane {boss} uploads, ask it or follow HANDOVER/RESCUE.md"
            print("JOB", j["mode"], name, act[j["mode"]](j), flush=True)
        except Exception as e:
            bad = 1
            print("JOB", j.get("mode"), name, "FAILED", type(e).__name__, str(e)[:400], flush=True)
    return bad


if __name__ == "__main__":
    given = [ROOT / a for a in sys.argv[1:]] or [ROOT / "EXEC/kaggle_job.json"]
    assert all(re.fullmatch(r"EXEC/(kaggle_job|jobs/[A-Z])\.json", str(f.relative_to(ROOT))) for f in given), given
    sys.exit(main([f for f in given if f.exists()]))
