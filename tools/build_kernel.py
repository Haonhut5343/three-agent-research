"""python tools/build_kernel.py x05  ->  EXEC/kernels/x05.py (harness + model in one file, for Kaggle or Colab)."""
import hashlib, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "EXEC"
MARK = 'if __name__ == "__main__":'


def build(name):
    h, m = (ROOT / "harness.py").read_text(encoding="utf8"), (ROOT / "models" / f"{name}.py").read_text(encoding="utf8")
    body = h[: h.rindex(MARK)]
    # harness helpers come first, the model may not redefine them
    names = {l.split("(")[0][4:] for l in body.splitlines() if l.startswith("def ")}
    clash = names & {l.split("(")[0][4:] for l in m.splitlines() if l.startswith("def ")}
    assert not clash, f"model redefines harness functions: {clash}"
    body = body.replace('CODE = "dev"', f'CODE = "{hashlib.sha256((h + m).encode()).hexdigest()[:12]}"', 1)
    out = ROOT / "kernels" / f"{name}.py"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"{body}# ---- model {name} ----\n{m.rstrip()}\n\n\n{MARK}\n    main()\n", encoding="utf8")
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(build(n))
