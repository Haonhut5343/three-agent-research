"""python tools/next_colab_job.py [hours]  - for Antigravity: pulls the repo every 10 minutes until a queue item is ready for it, then prints
the item and ends. Prints NONE after the given hours (default 8). Waiting needs no model calls. Close Colab sessions before waiting."""
import json, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
end = time.time() + 3600 * float(sys.argv[1] if len(sys.argv) > 1 else 8)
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
