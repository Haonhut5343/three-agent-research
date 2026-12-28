"""Lane C: one Kaggle GPU kernel that screens several models on one fold with one network each, a list of jobs per card, then runs EXEC/partial.py.

python EXEC/kernels/x300_make.py x301 "x300" "x310"            card 0 trains X-300, card 1 X-310  -> EXEC/kernels/x301.py
python EXEC/kernels/x300_make.py x302 "x63,x311" "x312"        two jobs one after the other on card 0
python EXEC/kernels/x300_make.py x302 "x63" "x330:2"         X-330 with two networks, suffix _n2
Every job is the normal kernel with SEEDS = 1 and the suffix _n1 in NAME, fold 0, seed 1001. LIMIT minutes stop a card that hangs, finished jobs stay.
Sources to attach: kernels mytivi268/p10-s6e12 and p11-s6e12, data set mytivi268/s6e12-x63, for X-330 also uditjain13/employee-attrition-and-hr-analytics-2026.
"""
import json, os, pathlib, re, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "tools"))
import build_kernel

LIMIT = 60
RUN = '''
import glob, json, os, shutil, subprocess, sys, threading, time
W = "/kaggle/working"; os.makedirs("/tmp/code", exist_ok=True); os.chdir("/tmp/code"); T0 = time.time()
for n, s in SRC.items():
    open(f"/tmp/code/{n}.py", "w").write(s)
print(subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout, flush=True)


def card(g):
    for n in CARDS[g]:
        t = time.time(); left = LIMIT * 60 - (t - T0)
        try:
            c = subprocess.run([sys.executable, "-u", f"/tmp/code/{n}.py", "--out", W, "--folds", "0"], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}, timeout=max(1, left)).returncode
        except subprocess.TimeoutExpired:
            c = "timeout"
        print("JOB", n, "card", g, "exit", c, round((time.time() - t) / 60, 1), "min", flush=True)


ts = [threading.Thread(target=card, args=(g,)) for g in range(len(CARDS))]
[t.start() for t in ts]; [t.join() for t in ts]
subprocess.run([sys.executable, "-u", "/tmp/code/partial.py", "/kaggle", W], check=True)
os.rename(f"{W}/partial_result.json", f"{W}/{ME}_partial_result.json")
'''


def one(m):
    m, _, k = m.partition(":"); k = k or "1"
    path = ROOT / "kernels" / f"{m}.py"; had = path.read_bytes() if path.exists() else None
    s = build_kernel.build(m).read_text(encoding="utf8")
    path.write_bytes(had) if had else path.unlink()
    assert s.count("\nSEEDS = 4\n") == 1, m
    s = s.replace("\nSEEDS = 4\n", f"\nSEEDS = {k}\n"); name = re.search(r'^NAME = "(.*)"', s, re.M).group(1)
    return s.replace(f'\nNAME = "{name}"', f'\nNAME = "{name}_n{k}"'), name + "_n" + k


if __name__ == "__main__":
    out, cards = sys.argv[1], [c.split(",") for c in sys.argv[2:]]
    code = [[m.replace(":", "n") for m in c] for c in cards]
    src, names = {}, []
    for m in [m for c in cards for m in c]:
        src[m.replace(":", "n")], n = one(m); names.append(n)
    p = (ROOT / "partial.py").read_text(encoding="utf8"); a = 'NEW, BASES, WEIGHTS = ["x71_gpt2_fixed_order", "x65_"],'
    assert p.count(a) == 1
    src["partial"] = p.replace(a, f"NEW, BASES, WEIGHTS = {json.dumps(names)},").replace("\"p10_0.001\"]", "\"p11_own_0.0001\"]")
    f = ROOT / "kernels" / f"{out}.py"
    f.write_text(f'"""Screen of {", ".join(names)}. Written by EXEC/kernels/x300_make.py, do not edit."""\nSRC = {json.dumps(src)}\nCARDS, LIMIT, ME = {json.dumps(code)}, {LIMIT}, "{out}"\n{RUN}', encoding="utf8")
    print(f, len(f.read_bytes()))
