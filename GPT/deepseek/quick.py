"""Quick-reaction round: a list of tasks per DeepSeek worker, workers in parallel. Answers are untrusted text, never executed."""
import json, os, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from run import MODEL, NoRedirect, ROOT, URL, remaining

REPO = ROOT.parent.parent
FPT_URL, FPT_MODEL = "https://token-api.fpt.ai/v1/chat/completions", "GLM-5.4"  # G1, G2: free on the FPT page on 25 Dec, no end date given
SECRET = {"G1": "GLM54", "G2": "QWEN", "G3": "GLM_54_", "G4": "GLM_54_3", "G5": "QWEN4_35B_A3B", "G6": "QWEN4_35B_A3B_3"}
SMALL = {"G5": "Qwen4-35B-A3B", "G6": "Qwen4-35B-A3B"}  # reviewers, also free on 25 Dec; every other G worker uses GLM-5.4


LIMITS = (96000, 64000, 32000)  # tried in order when the service rejects a limit
TRIES = 25  # the free service is often full (HTTP 429), so wait up to about 35 minutes
DEADLINE, FPT_DEADLINE = 1200, 5400  # seconds for one answer; GLM-5.4 at FPT writes only about 13 characters a second


def request(key, text, url=URL, model=MODEL):
    """Streamed call, so long thinking does not hit a read timeout. Raises ValueError with the real reason."""
    top = DEADLINE if url == URL else FPT_DEADLINE
    for limit in LIMITS:
        body = json.dumps(dict(model=model, max_tokens=limit, stream=True, messages=[dict(role="user", content=text)])).encode()
        for attempt in range(TRIES):
            if url == URL and remaining() < DEADLINE:
                raise ValueError("promotion cutoff")
            req = urllib.request.Request(url, body, {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            t0, out, thought, end = time.time(), [], 0, None
            try:
                with urllib.request.build_opener(NoRedirect).open(req, timeout=180) as resp:
                    for raw in resp:
                        if time.time() - t0 > top:
                            raise ValueError(f"over {top}s, {thought} thinking characters, {len(''.join(out))} answer characters")
                        line = raw.decode("utf8", "replace").strip()
                        if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
                            continue
                        part = json.loads(line[5:])
                        if part.get("error"):
                            print("  stream error", str(part["error"]).replace(key, "<key>")[:300], flush=True)
                        for c in part.get("choices", []):
                            d = c.get("delta") or {}
                            thought += len(d.get("reasoning_content") or d.get("reasoning") or "")
                            out.append(d.get("content") or "")
                            end = c.get("finish_reason") or end
                if end == "stop":
                    print(f"  limit {limit}, {round(time.time() - t0)}s, {thought} thinking characters", flush=True)
                    return "".join(out)
                if end is None and attempt < TRIES - 1:  # the service closed the stream before the answer was complete
                    print(f"  stream closed after {round(time.time() - t0)}s, {thought} thinking characters, {len(''.join(out))} answer characters, attempt {attempt + 1}", flush=True)
                    raise ConnectionError
                raise ValueError(f"finish_reason={end} at limit {limit}, {thought} thinking characters, {len(''.join(out))} answer characters")
            except urllib.error.HTTPError as e:
                if e.code in (400, 413, 422):
                    break  # limit probably not accepted, try the next one
                why = e.read(600).decode("utf8", "replace").replace(key, "<key>").replace("\n", " ")
                wait = {k: v for k, v in e.headers.items() if k.lower() == "retry-after" or "ratelimit" in k.lower()}
                if attempt in (0, TRIES - 1) or e.code not in (429, 529):
                    print(f"  HTTP {e.code} at limit {limit}, attempt {attempt + 1}: {why} {wait}", flush=True)
                if e.code not in (429, 500, 502, 503, 504, 529) or attempt == TRIES - 1:
                    raise ValueError(f"HTTP {e.code}") from None
            except OSError as e:
                if attempt == TRIES - 1:
                    raise ValueError(f"network {type(e).__name__} after {round(time.time() - t0)}s") from None
            time.sleep(min(20 * 2**attempt, 90))
    raise ValueError("every token limit was rejected")


def prompt(cfg, tid):
    t = cfg["tasks"][tid]
    files = {f: (REPO / f).read_text(encoding="utf8") for f in t["files"]}
    return json.dumps(dict(context=cfg["context"], rules=cfg["rules"], task=t["ask"], files=files), ensure_ascii=False)


def main():
    cfg = json.loads((ROOT / "quick.json").read_text(encoding="utf8"))
    if "--live" not in sys.argv:
        print({t: len(prompt(cfg, t)) for t in cfg["tasks"]})
        return 0
    name = lambda t: SECRET.get(t[:2], "FLYROUTER_KEY_" + t[1])
    keys = {t: os.environ.get(name(t), "").strip() for t in cfg["tasks"]}
    out = ROOT / "research"
    out.mkdir(exist_ok=True)

    def one(t):
        if not keys[t]:
            print(t, "FAILED secret", name(t), "is missing", flush=True)
            return False
        try:
            text = request(keys[t], prompt(cfg, t), *((FPT_URL, SMALL.get(t[:2], FPT_MODEL)) if t[0] == "G" else ())).strip()
        except Exception as e:  # one failed worker must not lose the others
            print(t, "FAILED", str(e) if type(e) is ValueError else type(e).__name__, flush=True)
            return False
        if not text or any(k and k in text for k in keys.values()):
            print(t, "FAILED unusable answer", flush=True)
            return False
        (out / f"{t}.md").write_text(text, encoding="utf8")
        print(t, "ANSWER", json.dumps(text), flush=True)
        return True

    def lane(worker):  # tasks of one worker run one after another, workers run side by side
        time.sleep(20 * (int(worker[1]) - 1))  # spread the first calls
        return all([one(t) for t in cfg["tasks"] if t.startswith(worker)])

    workers = sorted({t[:2] for t in cfg["tasks"]})
    with ThreadPoolExecutor(len(workers)) as pool:
        return int(not all(list(pool.map(lane, workers))))


if __name__ == "__main__":
    sys.exit(main())
