"""One command for every lane. Sends a job file, waits for the run of the workflow "Kaggle run", prints its lines. Needs git and gh with access to this repo.

python tools/job.py B status  x201-s6e12 x202-s6e12          state of kernels
python tools/job.py B collect x201-s6e12                     result JSON -> ../work_B/res/, names and sha256 of its files, or the end of the log
python tools/job.py B run '[{"mode": "push", "slug": "x201-s6e12", "code": "EXEC/kernels/x201.py", "gpu": false, "kernel_sources": [], "dataset_sources": []}]' "X-201 start"
python tools/job.py B run '[{"mode": "leaderboard"}]' "Leaderboard"      all modes: top of tools/kaggle_run.py
"""
import json, os, pathlib, re, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = "Haonhut5343/three-agent-research"
KEEP = re.compile(r"JOB .*|QUOTA.*|GPU .*|TPU .*|STOPPED.*|ACCOUNT.*|FILE .*|LOG TAIL.*|SCORE .*|.*FAILED.*|.*rror.*|[a-z0-9-]+: .*|no job file.*")


def sh(*c, check=True):
    r = subprocess.run(c, cwd=ROOT, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"{' '.join(c)[:120]} -> {r.returncode}\n{(r.stdout + r.stderr)[-800:]}")
    return r.stdout.strip()


def send(lane, jobs, note):
    path = "EXEC/kaggle_job.json" if lane == "A" else f"EXEC/jobs/{lane}.json"
    (ROOT / "EXEC/jobs").mkdir(exist_ok=True)
    (ROOT / path).write_text(json.dumps(dict(note=f"{note} {time.strftime('%d %H:%M:%S', time.gmtime())} UTC", jobs=jobs), indent=2) + "\n", encoding="utf8")
    sh(sys.executable, "tools/check_repo.py"); sh("git", "add", "-A")
    sh("git", "-c", f"user.name=Claude-{lane}", "-c", "user.email=noreply@anthropic.com", "commit", "-qm", f"{lane}: {note}")
    for k in range(6):  # other lanes push too
        sh("git", "pull", "-q", "--rebase")
        if subprocess.run(["git", "push", "-q", "origin", "HEAD:main"], cwd=ROOT, capture_output=True).returncode == 0:
            break
        time.sleep(3 + 2 * k)
    else:
        sys.exit("push failed six times, look at git status")
    sha = sh("git", "rev-parse", "HEAD"); time.sleep(10)
    for _ in range(70):
        got = json.loads(sh("gh", "run", "list", "-R", REPO, "-w", "Kaggle run", "--commit", sha, "--json", "databaseId,status") or "[]")
        if got and got[0]["status"] == "completed":
            log = sh("gh", "run", "view", str(got[0]["databaseId"]), "-R", REPO, "--log")
            return [re.sub(r"^[^\t]*\t[^\t]*\t\S* ?", "", l) for l in log.splitlines()]
        time.sleep(7)
    sys.exit(f"the run of {sha[:7]} did not end in time, see: gh run list -R {REPO} -w 'Kaggle run'")


def main():
    lane, what, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    assert re.fullmatch("[A-Z]", lane), "lane is one capital letter, see HANDOVER/BRANCHES.md"
    if what == "status":
        lines = send(lane, [dict(mode="status", slugs=rest)], "status")
    elif what == "collect":
        lines = send(lane, [dict(mode="collect", slug=s) for s in rest], "collect " + " ".join(rest))
        box = ROOT.parent / f"work_{lane}" / "res"; box.mkdir(parents=True, exist_ok=True)
        for l in lines:
            if l.startswith("RESULT_JSON"):
                name, body = l.split(" ", 2)[1:]; (box / os.path.basename(name)).write_text(body, encoding="utf8"); print("saved", box / os.path.basename(name))
    elif what == "run":
        lines = send(lane, json.loads(rest[0]), rest[1])
    else:
        sys.exit(__doc__)
    for l in lines:
        if KEEP.fullmatch(l) and not l.startswith(("RESULT_JSON", "##[", "env:")):
            print(l[:400])


main()
