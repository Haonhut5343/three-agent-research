"""Turn a blend, stack or portfolio run into one Kaggle script, so predictions never leave Kaggle.

python tools/build_blend.py EXEC/blends/V-16.json  ->  EXEC/kernels/v16.py
Spec: {"id": "V-16", "script": "compare_blends.py", "args": ["--a", "@x23_glmstart_nocounts_b5", ..., "--b", ...]}
"@name" becomes the path of name_oof.csv (or x01_oof_<arm>.csv for "@x01_<arm>") found under /kaggle/input, "@@file" the path of any file name.
Inside "a=@b,@c" every name is replaced as well. --id and --out are added.
"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "EXEC"
FILES = ["combine.py", "compare_blends.py", "stack.py", "portfolio.py", "public/bank.py", "public/stack_bank.py", "public/robust.py"]
BODY = '''"""Built by tools/build_blend.py. {id}: {script}"""
import glob, os, re, subprocess, sys
SRC = {src!r}
ARGS = {args!r}
ROOTS = os.environ.get("BLEND_INPUT", "/kaggle/input")
for name, text in SRC.items():
    p = os.path.join("/tmp/exec", name); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf8") as fh:
        fh.write(text)


def find(m):
    file = m[2] if m[1] == "@@" else "x01_oof_" + m[2][4:] + ".csv" if m[2].startswith("x01_") else m[2] + "_oof.csv"
    hits = sorted(glob.glob(f"{{ROOTS}}/**/{{file}}", recursive=True))
    assert hits, f"input missing: {{file}}"
    return hits[0]


args = [re.sub(r"(@@|@)([A-Za-z0-9_.-]+)", find, a) for a in ARGS]
r = subprocess.run([sys.executable, "-B", "/tmp/exec/{script}", "--id", "{id}", "--out", os.environ.get("BLEND_OUT", "/kaggle/working"), *args])
sys.exit(r.returncode)
'''


def build(spec):
    s = json.loads(pathlib.Path(spec).read_text(encoding="utf8"))
    assert s["script"] in FILES
    out = ROOT / "kernels" / f"{s['id'].lower().replace('-', '')}.py"
    out.write_text(BODY.format(id=s["id"], script=s["script"], src={f: (ROOT / f).read_text(encoding="utf8") for f in FILES}, args=s["args"]), encoding="utf8")
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print(build(a))
