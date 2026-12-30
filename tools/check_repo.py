"""Deterministic acceptance check for the English/agent-first migration (SHARED/migration.json).

usage: python tools/check_repo.py --base <commit>     full migration check, run from a clean commit
       python tools/check_repo.py                     lint only: language, JSON, links
"""
import argparse, collections, json, pathlib, re, subprocess, sys, unicodedata

VI = re.compile("[\u0103\u0102\u00e2\u00c2\u0111\u0110\u00ea\u00ca\u00f4\u00d4\u01a1\u01a0\u01b0\u01af\u1ea0-\u1ef9]")
NUM = re.compile(r"\d+(?:[.,]\d+)*")
LINK = re.compile(r"\]\(([^)\s]+)\)")
MAP = "SHARED/migration-map.json"


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, check=True).stdout.decode("utf8")


def numbers(text):
    """Number tokens of 4+ digits with separators removed: 0,835537 = 0.835537 and 699.689 = 699,689."""
    return {d for d in (re.sub("[.,]", "", t) for t in NUM.findall(text)) if len(d) >= 4}


def lint(files):
    bad = []
    for f in files:
        if f.startswith("PIPELINE/") and f.endswith(".csv"):
            continue  # submission files of the packages (D-042)
        t = unicodedata.normalize("NFC", pathlib.Path(f).read_text(encoding="utf8"))
        if VI.search(t) and not f.startswith("PIPELINE/"):  # PIPELINE/ is written for the owner
            bad.append(f"vietnamese: {f}")
        try:
            if f.endswith(".json"):
                json.loads(t)
            if f.endswith(".jsonl"):
                [json.loads(x) for x in t.splitlines() if x.strip()]
        except ValueError as e:
            bad.append(f"invalid json: {f}: {e}")
        if f.endswith(".md"):
            for u in LINK.findall(t):
                p = u.split("#")[0]
                if p and "://" not in u and not u.startswith("mailto:") and not (pathlib.Path(f).parent / p).exists():
                    bad.append(f"broken link: {f} -> {u}")
    return bad


def migration(base, files):
    bad, spec = [], json.loads(git("show", f"{base}:SHARED/migration.json"))
    old = git("ls-tree", "-r", "--name-only", base).splitlines()
    frozen = [f for f in old if any(pathlib.PurePath(f).match(p) for p in spec["frozen"])]
    changed = set(git("diff", "--name-only", "--no-renames", base, "HEAD").splitlines())
    bad += [f"frozen file changed: {f}" for f in frozen if f in changed]
    if MAP not in files:
        return bad + [f"missing {MAP}"]
    m = json.loads(pathlib.Path(MAP).read_text(encoding="utf8"))
    for f in old:
        if f in frozen or f not in changed or f in spec["free_to_rewrite"]:
            continue
        e = m.get(f)
        if not e or not e.get("to"):
            bad.append(f"changed or removed without a map entry: {f}"); continue
        gone = [t for t in e["to"] if t not in files]
        if gone:
            bad.append(f"map target missing: {f} -> {gone}"); continue
        have = numbers("\n".join(pathlib.Path(t).read_text(encoding="utf8") for t in e["to"]))
        lost = numbers(git("show", f"{base}:{f}")) - have - {re.sub("[.,]", "", x) for x in e.get("dropped_numbers", {})}
        if lost:
            bad.append(f"numbers lost: {f}: {sorted(lost)[:12]}")
    bad += [f"required file missing: {f}" for f in spec["required_files"] if f not in files]
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base"); a = ap.parse_args()
    files = git("ls-files").splitlines()
    bad = lint(files) + (migration(a.base, files) if a.base else [])
    print("\n".join(bad)); print(dict(collections.Counter(b.split(":")[0] for b in bad)) or "OK")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
