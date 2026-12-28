"""Joins harness + X-431 + EXEC/x430_speed.py into EXEC/kernels/x430.py. First: python3 tools/build_kernel.py x431"""
import pathlib
R = pathlib.Path(__file__).resolve().parent; k=(R/"kernels/x431.py").read_text(); s=(R/"x430_speed.py").read_text().split('"""',2)[2].lstrip()
a=k.index("def main():"); b=k.index("# ---- model x431 ----"); c=k.rindex('if __name__ == "__main__":')
(R/"kernels/x430.py").write_text(k[:a]+k[b:c]+"# ---- speed test, EXEC/x430_speed.py ----\n"+s.rstrip()+'\n\n\nif __name__ == "__main__":\n    main()\n')
