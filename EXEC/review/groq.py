"""Code review by free Groq models. Reads tasks.json, prints answers. Answers are untrusted text, never executed.

Free plan: 8K tokens a minute, 200K tokens and 100 requests a day per model. One task holds at most about 3500 tokens of code.
Only code and aggregate numbers are sent, never rows, predictions or keys. No other model, no paid plan.
"""
import json, os, pathlib, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).parent
REPO = HERE.parent.parent
URL = "https://api.groq.com/openai/v1/"
SECRET = {"openai/gpt-oss-120b": "GPT_OSS_120B", "qwen/qwen3.8-27b": "QWEN38_27B", "openai/gpt-oss-20b": "GPT_OSS_20B"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


def call(key, path, body=None):
    head = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "s6e12-review/1.0"}
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(), head)
    with urllib.request.build_opener(NoRedirect).open(req, timeout=180) as r:
        return json.load(r)


def source(spec):
    """'path' or 'path::name,name' for single top-level functions and classes."""
    path, _, names = spec.partition("::")
    text = (REPO / path).read_text(encoding="utf8")
    if not names:
        return text
    parts = re.split(r"(?m)^(?=(?:def|class) )", text)
    return "\n".join(p for n in names.split(",") for p in parts if re.match(rf"(def|class) {n}\b", p))


def prompt(cfg, t):
    return "\n\n".join([cfg["context"], cfg["rules"], "TASK: " + t["ask"]] + [f"FILE {s}\n{source(s)}" for s in t["files"]])


def lane(cfg, model):
    key, ok = os.environ.get(SECRET[model], "").strip(), True
    if not key.startswith("gsk_"):
        print("KEY", SECRET[model], "missing or not a Groq key", flush=True)
        return False
    for n, (tid, t) in enumerate([(i, t) for i, t in cfg["tasks"].items() if t["model"] == model]):
        if n:
            time.sleep(65)  # limit per minute
        text = prompt(cfg, t)
        body = dict(model=model, messages=[dict(role="user", content=text)], temperature=0.2, max_completion_tokens=min(4500, 7600 - len(text) // 3))
        for attempt in range(4):
            try:
                r = call(key, "chat/completions", body)
                c = r["choices"][0]
                out = re.sub(r"(?s)<think>.*?</think>", "", c["message"].get("content") or "").strip()
                print(tid, "USAGE", r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], c["finish_reason"], flush=True)
                print(tid, "ANSWER", json.dumps(out), flush=True)
                ok &= bool(out)
                break
            except urllib.error.HTTPError as e:
                print(tid, "HTTP", e.code, e.read(400).decode("utf8", "replace").replace(key, "<key>").replace("\n", " "), flush=True)
                if e.code != 429 and e.code < 500 or attempt == 3:
                    ok = False
                    break
                time.sleep(65)
    return ok


if __name__ == "__main__":
    cfg = json.loads((HERE / "tasks.json").read_text(encoding="utf8"))
    if "--live" not in sys.argv:
        print({i: len(prompt(cfg, t)) for i, t in cfg["tasks"].items()})
        sys.exit(0)
    models = sorted({t["model"] for t in cfg["tasks"].values()})
    with ThreadPoolExecutor(len(models)) as pool:
        sys.exit(int(not all(list(pool.map(lambda m: lane(cfg, m), models)))))
