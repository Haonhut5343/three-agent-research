"""python tools/next_colab_job.py  - for Antigravity: pulls the repo once, prints the first queue item that is ready for it, or NONE, and ends.
NONE means: end the turn. Do not wait in the shell, the waiting machine uses up the daily environment time (27 Dec). [hours] waits, for local use only."""
import json, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
end = time.time() + 3600 * float(sys.argv[1] if len(sys.argv) > 1 else 0)
while True:
    subprocess.run(["git", "-C", str(ROOT), "pull", "-q", "--rebase", "--autostash"], check=False)
    queue = json.loads((ROOT / "SHARED" / "state.json").read_text(encoding="utf8"))["queue"]
    done = {j["id"] for j in queue if j["status"] == "completed"}
    ready = [j for j in queue if j.get("runner") == "Antigravity" and j["status"] == "ready" and set(j.get("requires", [])) <= done]
    if ready:
        print(json.dumps(ready[0], indent=1))
        break
    if time.time() > end:
        print("NONE")
        break
    time.sleep(600)
