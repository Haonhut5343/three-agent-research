"""Keeps ONE private Kaggle data set, mytivi268/s6e12-model-store, with every finished model of the side lanes. The owner looks there and uploads by hand.

Index: HANDOVER/store/<lane>.json, a list of {"id", "what", "kernel", "test", "oof", "result", "oof_auc", "gain", "note"}. test, oof, result are file names in the
output of the private kernel. A push that changes an index starts the workflow "Model store", which runs this file. It compares the index with the data set, fetches
what is missing and writes a new version, so a run that was skipped or repeated does no harm. Files in the data set: 00_INDEX.csv, <id>__submission.csv, <id>__oof.csv, <id>__result.json.
"""
import csv, glob, json, os, pathlib, shutil, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kaggle_run import ANCHOR, OWNER, ROOT, check_file, kaggle, status
import hashlib

STORE = f"{OWNER}/s6e12-model-store"
COLS = ["id", "lane", "uploaded_to_competition", "oof_auc", "gain", "what", "note", "file", "kernel", "sha256"]


def main():
    assert "complete" in status(ANCHOR).lower(), "wrong account or bad token"
    entries = [dict(e, lane=pathlib.Path(f).stem) for f in sorted(glob.glob(str(ROOT / "HANDOVER/store/*.json"))) for e in json.loads(pathlib.Path(f).read_text(encoding="utf8"))]
    ids = [e["id"] for e in entries]; assert len(set(ids)) == len(ids), "an id is used twice"
    with tempfile.TemporaryDirectory() as t:
        box = pathlib.Path(t) / "box"; box.mkdir(); rc, o = kaggle("datasets", "files", STORE, "--page-size", "200"); new = rc != 0
        if not new:
            rc, o = kaggle("datasets", "download", STORE, "--unzip", "-p", str(box)); assert rc == 0, o[-300:]
        print("STORE", "is created now" if new else "has " + " ".join(sorted(p.name for p in box.iterdir())), flush=True)
        good, bad = [], 0
        for e in entries:
            want = {k: box / f"{e['id']}__{n}" for k, n in (("test", "submission.csv"), ("oof", "oof.csv"), ("result", "result.json")) if e.get(k)}
            try:
                if not all(p.exists() for p in want.values()):
                    d = pathlib.Path(t) / e["id"]; d.mkdir(); rc, o = kaggle("kernels", "output", f"{OWNER}/{e['kernel']}", "-p", str(d), "-o")
                    for k, p in want.items():
                        hit = [f for f in d.rglob("*") if f.name == e[k]]; assert len(hit) == 1, f"{len(hit)} files named {e[k]} in {e['kernel']}: {o[-200:]}"
                        shutil.copy(hit[0], p)
                    shutil.rmtree(d)
                sha = hashlib.sha256(want["test"].read_bytes()).hexdigest(); check_file(want["test"], sha)
                good.append(dict(e, file=want["test"].name, sha256=sha)); print("OK", e["id"], sha, flush=True)
            except Exception as x:
                bad = 1; [p.unlink(missing_ok=True) for p in want.values()]; print("FAILED", e["id"], type(x).__name__, str(x)[:300], flush=True)
        keep = {p for g in good for p in (f"{g['id']}__submission.csv", f"{g['id']}__oof.csv", f"{g['id']}__result.json")}
        [p.unlink() for p in box.iterdir() if p.name not in keep]
        with open(box / "00_INDEX.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, COLS, extrasaction="ignore"); w.writeheader(); w.writerows(sorted(good, key=lambda g: -float(g.get("oof_auc") or 0)))
        json.dump(dict(title="s6e12-model-store", id=STORE, licenses=[dict(name="other")]), open(box / "dataset-metadata.json", "w"))
        rc, o = kaggle("datasets", "create", "-p", str(box)) if new else kaggle("datasets", "version", "-p", str(box), "-m", f"{len(good)} models " + time.strftime("%d %H:%M UTC", time.gmtime()))
        print("STORE rc", rc, o[-300:], "models", len(good), flush=True)
        return int(bad or rc != 0 or "error" in o.lower())


if __name__ == "__main__":
    sys.exit(main())
