"""Prepares one harvest (EXEC/kernels/x540_harvest.py) and prints the job for tools/job.py.

python EXEC/kernels/x540_make.py 541 x365-code:4004 x365-code:7007.0,1   ->  EXEC/kernels/x541_harvest.py with prefix p541, slug x541-s6e12
A reader is kernel:seed for all five folds, or kernel:seed.0,1 when only folds 0 and 1 exist (then only their gain is measured). Name ALL readers of
earlier harvests again, every harvest starts from the members of P-513. After a harvest that passes, write its file names into BEST of x540_harvest.py and
its slug into SOURCES here. Then: python3 tools/job.py E run "$(python3 EXEC/kernels/x540_make.py 541 x365-code:4004)" "P-541 harvest"
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = "x46 x55 x50 x51 x53 x56b5 x26b5f10 x27b5f10 x36b5 x57 x60b5 x67b5 x68 x69b5 x63s2 x71 x72 x270 x504 p11".split()
n, readers = int(sys.argv[1]), sys.argv[2:]; assert 540 < n < 600 and readers
src = (HERE / "x540_harvest.py").read_text(encoding="utf8"); assert src.count('RUN = "p540"') == 1
out = HERE / f"x{n}_harvest.py"; out.write_text(src.replace('RUN = "p540"', f'RUN = "p{n}"'), encoding="utf8"); data = []
for r in readers:
    k, s = r.split(":"); s, _, f = s.partition("."); data += [f"mytivi268/s6e12-{k}-s{s}-fold{q}" for q in (f.split(",") if f else range(5))]
print(json.dumps([dict(mode="push", slug=f"x{n}-s6e12", code=f"EXEC/kernels/{out.name}", gpu=False,
    dataset_sources=["mytivi268/s6e12-private-bank", "mytivi268/s6e12-x61", "mytivi268/s6e12-x63", "next2060/s6e12-oof-judge", "goodpjw2008/s6e12-attrition-series-artifacts"] + data,
    kernel_sources=[f"mytivi268/{k}-s6e12" for k in SOURCES] + ["omralinovtllama/narwhal-beat-gbms-at-their-game-eda-my-halnet"])]))
