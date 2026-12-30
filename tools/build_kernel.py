"""python tools/build_kernel.py x05     ->  EXEC/kernels/x05.py (harness + model in one file, for Kaggle or Colab)
python tools/build_kernel.py x05:5   ->  EXEC/kernels/x05b5.py, the same model bagged over 5 inner splits, NAME gets the suffix _b5.
python tools/build_kernel.py x05:5:2 ->  EXEC/kernels/x05b5f10.py, bagged and 90 percent of the rows for training, suffix _b5f10.
python tools/build_kernel.py x63@2002 ->  EXEC/kernels/x63s2002.py, the same model with another seed, suffix _s2002.
python tools/build_kernel.py x63@5005!full ->  EXEC/kernels/x63s5005full.py, trained on all labelled rows, test file only, suffix _s5005_full.
python tools/build_kernel.py x71#0+1 -> EXEC/kernels/x71_0-1.py, trains folds 0 and 1 on one card each; x71#merge joins finished folds. NAME and saved folds stay the same.
python tools/build_kernel.py x71@2002#3+4 -> EXEC/kernels/x71s2002_3-4.py, folds of another seed; x71@2002#merge joins them, suffix _s2002.
python tools/build_kernel.py x431+gpt -> EXEC/kernels/x470.py, the GPT-2 trainer with checkpoints, all rows, fine-tuning and saved networks.
python tools/build_kernel.py x71%2002.1,2002.2 -> EXEC/kernels/x71_tpu_2002f1_2002f2.py, these seed.fold jobs on the Kaggle TPU, one per chip.
"""
import hashlib, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent / "EXEC"
MARK = 'if __name__ == "__main__":'


def build_tpu(name, jobs):
    """name%jobs: EXEC/tpu_main.py instead of the main of the harness. The code hash stays that of the torch kernel, the saved folds belong together."""
    h, m = (ROOT / "harness.py").read_text(encoding="utf8"), (ROOT / "models" / f"{name}.py").read_text(encoding="utf8")
    body = h[: h.index("def load_ref(")].replace('CODE = "dev"', f'CODE = "{hashlib.sha256((h + m).encode()).hexdigest()[:12]}"', 1)
    out = ROOT / "kernels" / f"{name}_tpu_{jobs.replace('.', 'f').replace(',', '_')}.py"
    main = (ROOT / "tpu_main.py").read_text(encoding="utf8").split('"""', 2)[2].lstrip()
    out.write_text(f'{body}# ---- model {name} ----\n{m.rstrip()}\n\n\n# ---- TPU ----\nJOBS = "{jobs}"  # seed.fold\n{main.rstrip()}\n\n\n{MARK}\n    main()\n', encoding="utf8")
    return out


def build_gpt(name):
    """x431+gpt: EXEC/gpt_main.py instead of the main of the harness (checkpoints, all rows, fine-tuning, saved network). Same code hash as the plain kernel, same recipe."""
    h, m = (ROOT / "harness.py").read_text(encoding="utf8"), (ROOT / "models" / f"{name}.py").read_text(encoding="utf8")
    body = h[: h.index("def load_ref(")].replace('CODE = "dev"', f'CODE = "{hashlib.sha256((h + m).encode()).hexdigest()[:12]}"', 1)
    out = ROOT / "kernels" / "x470.py"
    main = (ROOT / "gpt_main.py").read_text(encoding="utf8").split('"""', 2)[2].lstrip()
    out.write_text(f'{body}# ---- model {name} ----\n{m.rstrip()}\n\n\n# ---- X-470 ----\n{main.rstrip()}\n\n\n{MARK}\n    main()\n', encoding="utf8")
    return out


def build(spec):
    if "%" in spec:
        return build_tpu(*spec.split("%"))
    if spec.endswith("+gpt"):
        return build_gpt(spec[:-4])
    spec, _, folds = spec.partition("#")
    spec, _, full = spec.partition("!")
    spec, _, seed = spec.partition("@")
    name, bags, halves = (spec.split(":") + ["", ""])[:3]
    h, m = (ROOT / "harness.py").read_text(encoding="utf8"), (ROOT / "models" / f"{name}.py").read_text(encoding="utf8")
    body = h[: h.rindex(MARK)]
    # harness helpers come first, the model may not redefine them
    names = {l.split("(")[0][4:] for l in body.splitlines() if l.startswith("def ")}
    clash = names & {l.split("(")[0][4:] for l in m.splitlines() if l.startswith("def ")}
    assert not clash, f"model redefines harness functions: {clash}"
    body = body.replace('CODE = "dev"', f'CODE = "{hashlib.sha256((h + m).encode()).hexdigest()[:12]}"', 1)
    if bags:
        body = body.replace("BAGS = 1 ", f"BAGS = {int(bags)} ", 1)
        m = m.rstrip() + f'\n\n\nNAME += "_b{int(bags)}"'
    if halves:
        body = body.replace("HALVES = 1 ", f"HALVES = {int(halves)} ", 1)
        m = m.rstrip() + f'\nNAME += "f{5 * int(halves)}"'
    if folds:
        assert body.count('FOLDS = ""') == 1
        body = body.replace('FOLDS = ""', f'FOLDS = "{folds}"', 1)
    if full:
        assert full == "full" and seed and "no holdout" in m, "only for models that join both training parts"
        a = body.index("def main():")
        m = m.replace("\nSEEDS = 4\n", "\nSEEDS = 12\n", 1)  # one training set instead of five, so more networks
        body = body[:a] + (ROOT / "full_main.py").read_text(encoding="utf8").split('"""', 2)[2].lstrip()
    if seed:
        assert body.count("default=1001") == 1
        body = body.replace("default=1001", f"default={int(seed)}", 1)
        if folds == "merge":  # finished folds carry the plain model name plus _s<seed>, the joined files get the suffix
            line = "            shutil.copy(p, a.out)\n"
            src = 'f"/kaggle/input/**/{NAME}_s{a.seed}_fold*_bag*.npz"'
            assert body.count(line) == 1 and body.count(src) == 1
            body = body.replace(src, 'f"/kaggle/input/**/{BASE}_s{a.seed}_fold*_bag*.npz"', 1)
            body = body.replace(line, "            shutil.copy(p, os.path.join(a.out, os.path.basename(p).replace(BASE, NAME, 1)))\n", 1)
            m = m.rstrip() + "\nBASE = NAME"
        if not folds or folds == "merge":
            m = m.rstrip() + f'\nNAME += "_s{int(seed)}{"_full" if full else ""}"'
    out = ROOT / "kernels" / f"{name}{'b' + bags if bags else ''}{'f' + str(5 * int(halves)) if halves else ''}{'s' + seed if seed else ''}{full}{"_" + folds.replace(",", "").replace("+", "-") if folds else ""}.py"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"{body}# ---- model {name} ----\n{m.rstrip()}\n\n\n{MARK}\n    main()\n", encoding="utf8")
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(build(n))
