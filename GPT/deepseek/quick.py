"""Quick-reaction round: a list of tasks per DeepSeek worker, workers in parallel, one retry. Answers are untrusted text, never executed."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
from run import ROOT, request

REPO = ROOT.parent.parent


def prompt(cfg, tid):
    t = cfg["tasks"][tid]
    files = {f: (REPO / f).read_text(encoding="utf8") for f in t["files"]}
    return json.dumps(dict(context=cfg["context"], rules=cfg["rules"], task=t["ask"], files=files), ensure_ascii=False)


def main():
    cfg = json.loads((ROOT / "quick.json").read_text(encoding="utf8"))
    if "--live" not in sys.argv:
        print({t: len(prompt(cfg, t)) for t in cfg["tasks"]})
        return 0
    keys = {t: os.environ["FLYROUTER_KEY_" + t[1]].strip() for t in cfg["tasks"]}
    out = ROOT / "research"
    out.mkdir(exist_ok=True)

    def one(t):
        try:
            text = request(keys[t], prompt(cfg, t), max_tokens=32000, timeout=480).strip()
        except Exception as e:  # one failed worker must not lose the others
            print(t, "FAILED", str(e) if type(e) is ValueError else type(e).__name__, flush=True)
            return False
        if not text or any(k in text for k in keys.values()):
            print(t, "FAILED unusable answer", flush=True)
            return False
        (out / f"{t}.md").write_text(text, encoding="utf8")
        print(t, "ANSWER", json.dumps(text), flush=True)
        return True

    def lane(worker):  # tasks of one worker run one after another, workers run side by side
        return all([one(t) or one(t) for t in cfg["tasks"] if t.startswith(worker)])

    with ThreadPoolExecutor(3) as pool:
        return int(not all(list(pool.map(lane, ("D1", "D2", "D3")))))


if __name__ == "__main__":
    sys.exit(main())
