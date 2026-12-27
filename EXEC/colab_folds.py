"""Runs on the Colab machine itself: trains the listed folds one after another and uploads every finished fold to Kaggle, so nobody has to watch.

nohup python colab_folds.py --item x72 --seed 2002 --folds 1 2 --data D --ref R > folds.log 2>&1 &
Needs x71.py in the same folder and the Kaggle token in the environment or in ~/.kaggle. Every fold becomes its own PRIVATE data set
mytivi268/s6e12-<item>-fold<f>, so an upload never replaces an older one. A fold that is already finished in --out is only uploaded.
"""
import argparse, glob, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--item", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--folds", type=int, nargs="+", required=True)
ap.add_argument("--data", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--out"); ap.add_argument("--script", default="x71.py"); ap.add_argument("--kaggle", default="kaggle")
a = ap.parse_args(); out = a.out or f"{a.item}_out"; os.makedirs(out, exist_ok=True); bad = []
for f in a.folds:
    t = time.time(); find = lambda: glob.glob(f"{out}/*_s{a.seed}_fold{f}_bag0.npz")
    if not find():
        code = subprocess.run([sys.executable, "-u", a.script, "--data", a.data, "--ref", a.ref, "--out", out, "--seed", str(a.seed), "--folds", str(f)]).returncode
        print(f"FOLD {f} exit code {code}, {(time.time() - t) / 60:.1f} minutes", flush=True)
    if len(find()) != 1:
        bad.append(f); continue
    box, name = f"{out}/upload_fold{f}", f"s6e12-{a.item}-fold{f}"
    shutil.rmtree(box, ignore_errors=True); os.makedirs(box); shutil.copy(find()[0], box)
    json.dump(dict(title=name, id=f"mytivi268/{name}", licenses=[dict(name="other")]), open(f"{box}/dataset-metadata.json", "w"))
    for k in range(5):  # private is the default of "datasets create"
        r = subprocess.run([a.kaggle, "datasets", "create", "-p", box], capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-300:], flush=True)
        if r.returncode == 0 and "error" not in r.stdout.lower():
            print(f"UPLOADED fold {f} as {name}", flush=True); break
        time.sleep(60 if a.kaggle == "kaggle" else 0)
    else:
        bad.append(f)
print("ALL DONE" if not bad else f"NOT DONE: folds {bad}", flush=True)
sys.exit(bool(bad))
