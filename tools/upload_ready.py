"""Uploads the entries with status READY in SHARED/submissions.json, in their order, until the 5 slots of this UTC day are full. Started by hand: workflow "Upload ready files".
For days on which no Claude chat is awake. It does not write to the repo, an entry that is already on Kaggle is skipped (same id in the description).
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_run import CAP, ROOT, submissions, submit
import datetime as dt

old = submissions(); day = dt.datetime.now(dt.timezone.utc).date().isoformat(); free = CAP - sum(r["date"][:10] == day for r in old)
todo = [e for e in json.loads((ROOT / "SHARED/submissions.json").read_text(encoding="utf8"))["queue"] if e["status"] == "READY" and not any(r["description"].startswith(e["id"] + " ") for r in old)]
print("free slots", free, "ready", [e["id"] for e in todo], flush=True)
for e in todo[:max(free, 0)]:
    try:
        print(e["id"], submit(dict(id=e["id"], slug=e["kernel"], file=e["file"], sha256=e["sha256"], message=e["message"], not_before_utc=e["not_before_utc"])), flush=True)
    except Exception as x:
        print(e["id"], "FAILED", type(x).__name__, str(x)[:300], flush=True)
