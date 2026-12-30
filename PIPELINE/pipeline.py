"""The conveyor belt of PIPELINE/. Works without any chat, workflow "Pipeline". A model or file is in exactly ONE of four folders, by its state (owner, 30 Dec 18:22):

1_CHO_TRAIN      waits for training or is training
2_CHO_CHAY_TEST  is trained, has no csv yet (the step that makes the csv is still to run)
3_CHO_CHAM       has a csv, is not uploaded or has no score yet
4_DA_CHAM        is uploaded and has a public score
THU_VIEN_MODEL   no stage: trained single models whose test predictions already are parts of the packages

python3 PIPELINE/pipeline.py pages    rewrites these folders from queue.json, mo_ta.json, state.json, HANDOVER/store and SHARED/results.json. No network.
python3 PIPELINE/pipeline.py run      1. looks which models of the queue are finished on Kaggle, 2. starts the next CPU models while fewer than 5 run, 3. reads the scores of all uploads,
                                      4. brings the private data set s6e12-packages up to date, same folders 3_CHO_CHAM and 4_DA_CHAM, one folder a package: submission.csv, MO_TA.md, model.py, result.json,
                                      5. puts new files with a proven gain in front of the READY list (SHARED/submissions.json), 6. pages.
Every package folder on GitHub holds submission.csv, MO_TA.md, model.py, the folder name shows order and score (owner, 30 Dec 18:35, he looks at the file list in the phone app).
Nothing is uploaded to the competition here, that is the button "Upload ready files". Trained networks stay on Kaggle.
"""
import csv, datetime as dt, glob, hashlib, json, os, pathlib, re, shutil, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "tools"))
from kaggle_run import ANCHOR, CAP, OWNER, check_file, kaggle, push, status, submissions

CHO, DA, TEST, TRAIN, LIB = "3_CHO_CHAM", "4_DA_CHAM", "2_CHO_CHAY_TEST", "1_CHO_TRAIN", "THU_VIEN_MODEL"
BOX, STORE = f"{OWNER}/s6e12-packages", f"{OWNER}/s6e12-model-store"
read = lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf8")); LINK = "https://www.kaggle.com/"
Q, D = read(HERE / "queue.json")["hang_doi"], read(HERE / "mo_ta.json")
ST = read(HERE / "state.json") if (HERE / "state.json").exists() else dict(model={}, goi={})
CSV = HERE / ".csv"  # on the way from Kaggle to the package folders, empty after a run
SUB = dict(s=read(ROOT / "SHARED/submissions.json"))
now = lambda: dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%d/%m %H:%M")
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def write(p, t):
    p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t.rstrip() + "\n", encoding="utf8")


def colab(q):  # "x470-code:5005.2" -> name of the data set that the Colab program makes
    k, s, f = re.fullmatch(r"([a-z0-9-]+):(\d+)\.(\d)", q["job"]).groups(); return f"s6e12-{k}-s{s}-fold{f}"


def vi(t):  # the short English comparisons of the store in the language of the owner
    for a, b in ((" on its base, on purpose (limit 0.00003)", " so với file gốc, cố ý lệch"), (" on its base", " so với file gốc"), (" on the best track P file", " so với P-513-u6"), (" on the P-11 own (S-19)", " so với P-11 riêng (S-19)"), (" on P-11 own", " so với P-11 riêng"),
                 (" on P-10 own", " so với P-10 riêng"), (" on P-10 all", " so với P-10 có model công khai"), (" on P-511-v4", " so với P-511-v4"), ("folds up", "fold tăng"), (" of 5 fold", "/5 fold"), (" at weight ", ", trọng số "), ("folds 0 and 1", "đo trên fold 0 và 1"), ("95% ", "khoảng 95%: "), (" to ", " đến "), ("lower95", "cận dưới")):
        t = t.replace(a, b)
    return t


def seed_packages():
    """Every file of the store is a package from the start."""
    for f in sorted(glob.glob(str(ROOT / "HANDOVER/store/*.json"))):
        for e in read(f):
            m = D["goi"].get(e["id"], dict(gia_thuyet=e["what"], cach_lam=e["what"], model=e["what"], ma_nguon=""))
            old = ST["goi"].get(e["id"], {})
            ST["goi"][e["id"]] = dict(m, oof_auc=e.get("oof_auc"), so_sanh=vi(e.get("gain") or ""), da_nop=e.get("uploaded_to_competition", "no"), nguon=dict(slug=e["kernel"], file=e["test"], sha256=e.get("sha256") or old.get("nguon", {}).get("sha256", "")),
                                      result=e.get("result"), dong_goi=old.get("dong_goi", ""))
    for n, m in D["goi_cu"].items():  # uploads from before the store
        old = ST["goi"].get(n, {}); ST["goi"][n] = dict(m, so_sanh="", da_nop="no", dong_goi=old.get("dong_goi", ""), nguon=dict(m["nguon"]))
    for e in SUB["s"]["queue"]:  # public scores
        for n, g in ST["goi"].items():
            if (g["nguon"]["sha256"] and g["nguon"]["sha256"] == e.get("sha256") or g["nguon"]["file"] == e.get("file") and g["nguon"].get("slug") == e.get("kernel")) and e["status"] != "READY":
                x = e.get("public_score") or e.get("public")
                if x and g["da_nop"] == "no":
                    g["da_nop"] = f"{e['id']}, public {x}"


def points(g):
    """Public score of a package or None. da_nop is "no" or "S-22, public 0.83897"."""
    m = re.search(r"public ([0-9.]+)", g.get("da_nop", "")); return float(m[1]) if m else None


def stage(g):
    return DA if points(g) else CHO


def places():
    """Path of every package under PIPELINE/. The names are made for a plain file list: order first, then the score, then the package."""
    line = [(e.get("kernel") or e.get("dataset"), e["file"]) for e in SUB["s"]["queue"] if e["status"] == "READY"]; rank = lambda g: (lambda k: line.index(k) + 1 if k in line else 99)((g["nguon"].get("slug") or g["nguon"].get("dataset"), g["nguon"]["file"])); oof = lambda g: g.get("oof_auc") or 0
    three, four = [x for x in ST["goi"].items() if stage(x[1]) == CHO], sorted((x for x in ST["goi"].items() if stage(x[1]) == DA), key=lambda x: (-(x[1].get("diem_private") or 0), -points(x[1]), -oof(x[1])))
    A = sorted((x for x in three if rank(x[1]) < 99), key=lambda x: rank(x[1])); C = sorted((x for x in three if rank(x[1]) == 99 and x[1].get("canh_bao")), key=lambda x: -oof(x[1])); B = sorted((x for x in three if x not in A and x not in C), key=lambda x: -oof(x[1])); P = {}
    for sub, G in ((f"{CHO}/1_NEN_NOP", A), (f"{CHO}/2_NOP_DUOC", B), (f"{CHO}/3_KHONG_NEN_NOP", C)):
        P.update({n: f"{sub}/{i:02d}_OOF-{oof(g) or 'chua-do'}_{n}" for i, (n, g) in enumerate(G, 1)})
    P.update({n: f"{DA}/{i:02d}_{points(g):.5f}_{n}" for i, (n, g) in enumerate(four, 1)}); return P, A, B, C, four


def card(n, g):
    c = g.get("nguon", {}); src = f"kernel {OWNER}/{c['slug']}" if c.get("slug") else f"data set {c.get('dataset')}"; x = points(g); sent = g.get("da_nop", "no") != "no"
    state = f"đã chấm, public **{x}**" + (f", private **{g['diem_private']}**" if g.get("diem_private") else "") if x else "đã nộp, đang chờ điểm" if sent else "chờ chấm (chưa nộp)"
    return f"""# {n}

**Trạng thái:** {state}{f' (lượt {g["da_nop"].split(",")[0]}{", " + g["ngay_nop"] if g.get("ngay_nop") else ""})' if sent else ''}

**Giả thuyết:** {g['gia_thuyet']}

**Cách làm:** {g['cach_lam']}

**Model đã dùng:** {g['model']}

| | |
|---|---|
| Điểm OOF | {g.get('oof_auc') or 'không có (học trên mọi dòng hoặc chưa đủ 5 fold)'} |
| So với file gốc | {g.get('so_sanh') or 'không đo'} |{chr(10) + '| Lưu ý | ' + g['canh_bao'] + ' |' if g.get('canh_bao') else ''}
| File gốc trên Kaggle | {src}, file {c.get('file')} |
| sha256 | {c.get('sha256')} |
| Mã nguồn | {g.get('ma_nguon') or 'model.py trong gói'} |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: {LINK}datasets/{BOX}, thư mục `{stage(g)}/{n}`.
""" + (f"\nMạng đã train (file `*_model.pt`): {', '.join(LINK + 'datasets/' + OWNER + '/' + x for x in g['mang'])}\n" if g.get("mang") else "")


def pages():
    seed_packages(); known = ST.get("diem", {})  # scores read from Kaggle win over the lists of the repo
    for n, x in known.items():
        n in ST["goi"] and ST["goi"][n].update(x)
    P, A, B, C, G4 = places(); CSV.mkdir(exist_ok=True)
    for n, g in ST["goi"].items():  # the csv files move with their packages
        f = HERE / (g.get("duong_dan") or "-") / "submission.csv"; f.exists() and not (CSV / f"{n}.csv").exists() and f.rename(CSV / f"{n}.csv")
    for d in (TRAIN, TEST, CHO, DA, LIB, "2_DA_TRAIN", "3_DONG_GOI"):
        shutil.rmtree(HERE / d, ignore_errors=True)
    s = lambda q: ST["model"].get(q["id"], {}).get("trang_thai", "cho"); names = dict(cho="chờ", dang_train="**đang train**", da_train="đã train", loi="lỗi, xem log"); fam = lambda q: re.match(r"X-\d+", q["id"])[0]
    where = {"kaggle-cpu": "Kaggle CPU, tự chạy", "colab": "Colab, bấm ▶"}; step = lambda q: q.get("buoc") == "test"; copy = lambda q, d: (d.mkdir(parents=True, exist_ok=True), shutil.copy(ROOT / q["ma_nguon"], d / "model.py"))
    # 1: waits for training
    left = [q for q in Q if s(q) != "da_train" and not step(q)]
    write(HERE / TRAIN / "README.md", f"# 1. Chờ train ({len(left)})\n\nMáy lấy từ trên xuống. Train xong, mục đó tự chuyển sang thư mục 2 hoặc 3. Dòng \"Kaggle CPU\" tự chạy, dòng \"Colab\" chạy khi notebook Colab được bấm ▶.\n\n| # | Model | Trạng thái | Chạy ở đâu | Số giờ | Kỳ vọng |\n|---|---|---|---|---|---|\n" +
          "\n".join(f"| {i} | [{q['id']}: {q['ten']}]({fam(q)}/MO_TA.md) | {names[s(q)]} | {where[q['noi_chay']]} | {q['gio']} | {q['ky_vong']} |" for i, q in enumerate(left, 1)) + ("" if left else "\nHàng đợi đã hết. Thêm model mới vào `queue.json`."))
    for k in dict.fromkeys(fam(q) for q in left):
        m = [q for q in left if fam(q) == k]; copy(m[0], HERE / TRAIN / k)
        write(HERE / TRAIN / k / "MO_TA.md", f"# {k}\n\n**Cách làm:** {m[0]['cach_lam']}\n\n**Mã nguồn:** `model.py` trong thư mục này (bản gốc `{m[0]['ma_nguon']}`)\n\n" + "\n\n".join(
            f"## {q['id']}: {q['ten']}\n\n- Giả thuyết: {q['gia_thuyet']}\n- Lệnh chạy: " + (f"`{q['job']}` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy" if q["noi_chay"] == "colab" else f"kernel `{q['job']['slug']}`, nút \"Pipeline\" trong GitHub Actions tự đẩy lên") +
            f"\n- Số giờ: {q['gio']}\n- Kỳ vọng: {q['ky_vong']}\n- File ra: {q['file_ra']}\n- Trạng thái: {names[s(q)]}" for q in m))
    # 2: trained, no csv yet
    done = [q for q in Q if s(q) == "da_train"]; used = {x for q in done for x in q.get("sau", [])}; wait = [q for q in done if not ST["model"][q["id"]].get("goi") and q["id"] not in used]; jobs = [q for q in Q if step(q) and s(q) != "da_train"]
    nxt = lambda q: next((x for x in jobs if q["id"] in x.get("sau", [])), None)
    write(HERE / TEST / "README.md", f"# 2. Chờ chạy test ({len(wait)})\n\nModel đã train xong nhưng chưa ra file csv. Chạy test xong thì gói csv xuất hiện ở thư mục 3.\n\n" + ("| Model | Kết quả train | Xong lúc | Bước chạy test |\n|---|---|---|---|\n" + "\n".join(
          f"| [{q['id']}: {q['ten']}]({q['id']}/MO_TA.md) | {ST['model'][q['id']].get('diem', '')} | {ST['model'][q['id']].get('luc', '')} | {(nxt(q)['id'] + ', tự chạy') if nxt(q) else 'lệnh trong MO_TA.md'} |" for q in wait) if wait else "Hiện không có model nào phải chờ: các model gần đây ra csv ngay trong lần train, nên đi thẳng từ thư mục 1 sang thư mục 3.") +
          ("\n\n## Bước chạy test đang xếp hàng\n\n| Bước | Việc | Chờ | Trạng thái |\n|---|---|---|---|\n" + "\n".join(f"| {q['id']} | {q['ten']}: {q['cach_lam']} | {sum(ST['model'].get(x, {}).get('trang_thai') == 'da_train' for x in q.get('sau', []))}/{len(q.get('sau', []))} phần đã train ({', '.join(q.get('sau', []))}) | {names[s(q)].replace('train', 'chạy')} |" for q in jobs) if jobs else ""))
    for q in wait:
        x = ST["model"][q["id"]]; copy(q, HERE / TEST / q["id"])
        write(HERE / TEST / q["id"] / "MO_TA.md", f"# {q['id']}: {q['ten']}\n\n- Giả thuyết: {q['gia_thuyet']}\n- Cách làm: {q['cach_lam']}\n- Kết quả train: {x.get('diem', '')}\n- Nằm ở: {x.get('noi', '')}\n- Chạy test: " + (f"{nxt(q)['id']} tự chạy khi đủ các phần" if nxt(q) else
              "tải data set trên rồi chạy `python trainer.py --data <thư mục có train.csv, test.csv> --predict <file _model.pt>`, hoặc dùng ô cuối của `TRAIN_COLAB.ipynb`" if q["noi_chay"] == "colab" else "xem log của kernel"))
    # 3 and 4: packages
    sub = lambda n, d: P[n].split("/", d)[d]; three = len(A) + len(B) + len(C); head = "| Gói | Điểm OOF | So với file gốc | Model đã dùng |\n|---|---|---|---|\n"
    row = lambda n, g, d: f"| [{n}]({sub(n, d)}/MO_TA.md) | {g.get('oof_auc') or ''} | {g.get('canh_bao') or g.get('so_sanh') or ''} | {g['model']} |"
    parts = (("1_NEN_NOP", f"Nên nộp, theo thứ tự nút nộp bài sẽ lấy ({len(A)})", A), ("2_NOP_DUOC", f"Nộp được, nhưng gần giống một gói khác hoặc điểm OOF thấp hơn ({len(B)})", B), ("3_KHONG_NEN_NOP", f"Không nên nộp ({len(C)})", C))
    write(HERE / CHO / "README.md", f"# 3. Chờ chấm ({three})\n\nĐã có csv, chưa nộp hoặc chưa có điểm. Mỗi gói có `submission.csv`, `MO_TA.md` và `model.py`. Nộp xong và có điểm, gói tự chuyển sang thư mục 4. Số `OOF-...` trong tên thư mục là điểm OOF.\n\n" + "\n\n".join(f"## {t}\n\n{head}" + "\n".join(row(n, g, 1) for n, g in G) for _, t, G in parts))
    for d, t, G in parts:
        write(HERE / CHO / d / "README.md", f"# {t}\n\n{head}" + "\n".join(row(n, g, 2) for n, g in G))
    priv = any(g.get("diem_private") for _, g in G4)
    write(HERE / DA / "README.md", f"# 4. Đã chấm ({len(G4)})\n\nĐã nộp và có điểm, xếp từ cao xuống thấp. Tên thư mục: thứ hạng, điểm public, tên gói.\n\n| Hạng | Gói | Điểm public |{' Điểm private |' if priv else ''} Điểm OOF | Lượt nộp | Ngày nộp | Model đã dùng |\n|---|---|---|{'---|' if priv else ''}---|---|---|---|\n" +
          "\n".join(f"| {i} | [{n}]({sub(n, 1)}/MO_TA.md) | **{points(g):.5f}** |{' ' + str(g.get('diem_private') or '') + ' |' if priv else ''} {g.get('oof_auc') or ''}{' (' + g['canh_bao'] + ')' if g.get('canh_bao') else ''} | {g['da_nop'].split(',')[0]} | {g.get('ngay_nop', '')} | {g['model']} |" for i, (n, g) in enumerate(G4, 1)) +
          ("\n\n## Lượt nộp không khớp gói nào\n\n| Ngày nộp | File | Mô tả | Điểm public |\n|---|---|---|---|\n" + "\n".join(f"| {x['ngay']} | {x['file']} | {x['mo_ta']} | {x['public']} |" for x in ST["la"]) if ST.get("la") else ""))
    for n, g in ST["goi"].items():
        d = HERE / P[n]; write(d / "MO_TA.md", card(n, g)); g.get("ma_nguon") and shutil.copy(ROOT / g["ma_nguon"], d / "model.py"); g["duong_dan"] = P[n]
        if points(g):
            write(d / f"DIEM_PUBLIC_{points(g):.5f}.txt", f"Điểm public: {points(g):.5f}\nĐiểm private: {g.get('diem_private') or 'chưa có, công bố khi cuộc thi đóng'}\nĐiểm OOF: {g.get('oof_auc') or 'không có'}\nLượt nộp: {g['da_nop'].split(',')[0]}\nNgày nộp: {g.get('ngay_nop', '')}")
        (CSV / f"{n}.csv").exists() and (CSV / f"{n}.csv").rename(d / "submission.csv")
    shutil.rmtree(CSV, ignore_errors=True)
    # library
    rec = [r for r in read(ROOT / "SHARED/results.json")["records"] if r.get("oof_auc") or (r.get("metrics") or {}).get("oof_auc")]
    score = lambda r: (lambda x: max(x.values()) if isinstance(x, dict) else x)(r.get("oof_auc") or r["metrics"]["oof_auc"]); hyp = lambda i: next((h for p, h in D["ho_model"] if re.search(p, i)), "")
    hist = {c[0].strip(): c for c in (l.strip().strip("|").split("|") for l in (ROOT / "HANDOVER/HISTORY.md").read_text(encoding="utf8").splitlines() if l.startswith("| ")) if len(c) >= 5}
    what = lambda r: (r.get("what") if r.get("what") not in (None, r["id"]) else "") or (hist[r["id"]][1].strip() if r["id"] in hist else ""); seen = lambda r: (" ".join(r["reading"]) if isinstance(r.get("reading"), list) else r.get("reading")) or (hist[r["id"]][4].strip() if r["id"] in hist else "")
    rows, one = [], [r for r in rec if not r["id"].startswith(("P-", "V-", "Q-"))]
    for q in done:
        x = ST["model"][q["id"]]
        if q not in wait:
            rows.append(f"| [{q['id']}]({q['id']}.md) | {q['ten']} | {x.get('diem', '')} | {len(x.get('goi', []))} gói |")
            write(HERE / LIB / f"{q['id']}.md", f"# {q['id']}: {q['ten']}\n\n- Giả thuyết: {q['gia_thuyet']}\n- Cách làm: {q['cach_lam']}\n- Mã nguồn: [{q['ma_nguon']}](../../{q['ma_nguon']})\n- Kết quả: {x.get('diem', '')}\n- Nằm ở: {x.get('noi', '')}\n" + ("- Mạng đã train: `*_model.pt` trong data set đó\n" if q["noi_chay"] == "colab" else "") +
                  f"- Gói đã tạo ra: {', '.join(f'[{n}](../{P[n]}/MO_TA.md)' for n in x.get('goi', []) if n in P) or 'không có'}")
    for t in D["them_model"]:
        write(HERE / LIB / f"{t['id']}.md", f"# {t['id']}: {t['ten']}\n\n- Giả thuyết: {t['gia_thuyet']}\n- Điểm: {t['diem']}\n- Mã nguồn: [{t['ma_nguon']}](../../{t['ma_nguon']})\n- Nằm ở: {t['noi']}\n- Nhận xét: {t['nhan_xet']}"); rows.append(f"| [{t['id']}]({t['id']}.md) | {t['ten']} | {t['diem']} | |")
    for r in sorted(one, key=lambda r: -score(r)):
        i = r["id"].replace("+", "_"); base = re.sub(r"^(B5|F10)-", "", r["id"]); code = f"EXEC/models/{base.lower().replace('-', '')}.py"; code = code if (ROOT / code).exists() else ""; slug = r.get("kernel") or ""; note = seen(r)
        write(HERE / LIB / f"{i}.md", f"# {r['id']}\n\n- Giả thuyết: {hyp(r['id'])}\n- Model: {what(r)}\n- Điểm OOF: {score(r)}\n" + (f"- Mã nguồn: [{code}](../../{code})\n" if code else "") + (f"- Kernel: {slug}\n" if slug else "") + (f"- Nhận xét: {note}\n" if note else "") +
              "- Dự đoán OOF và test nằm trong data set riêng `mytivi268/s6e12-private-bank` hoặc kernel cùng tên. Mạng hoặc cây không được lưu ở thời điểm đó, muốn có lại thì chạy lại mã nguồn (cùng seed, cùng kết quả).")
        rows.append(f"| [{r['id']}]({i}.md) | {what(r)[:120].replace('|', '/')} | {score(r)} | |")
    write(HERE / LIB / "README.md", f"# Thư viện model ({len(rows)})\n\nKhông phải hàng đợi. Đây là các model đơn đã train và đã chạy test xong, dự đoán của chúng là thành phần bên trong các gói ở thư mục 3 và 4. Tra ở đây để biết giả thuyết và mã của từng model.\n\n| Model | Nội dung | Điểm OOF / kết quả | Tạo ra |\n|---|---|---|---|\n" + "\n".join(rows))
    json.dump(ST, open(HERE / "state.json", "w", encoding="utf8"), indent=1, ensure_ascii=False); print("PAGES 1 train", len(left), "| 2 test", len(wait), "| 3 to be scored", three, "| 4 scored", len(G4), "| library", len(rows), "| without csv here", sum(not (HERE / p / "submission.csv").exists() for p in P.values()))


def finish_kernel(q, tmp):
    """A finished Kaggle model: every file named in its result.json becomes a package."""
    d = pathlib.Path(tmp) / q["job"]["slug"]; d.mkdir(); rc, o = kaggle("kernels", "output", f"{OWNER}/{q['job']['slug']}", "-p", str(d), "-o"); r = [f for f in d.rglob("*_result.json")]
    if not r and list(d.rglob("*_bag0.npz")):  # single folds, a later model of the queue puts them together
        n = [json.loads(str(__import__("numpy").load(f)["row"])).get("auc") for f in d.rglob("*_bag0.npz")]
        return [], f"fold đơn, AUC {n}", f"kernel {OWNER}/{q['job']['slug']}"
    assert len(r) == 1, f"no result.json: {o[-200:]}"
    r = r[0]; j = read(r); out = []
    for f in j["files"]:
        c = f["comparison"]; n = f"{q['id']}-{f['tag'].replace('_', '-').replace('.', '')}"; p = next(d.rglob(f["test"])); base = dict(u6="P-513-u6", own="P-11 riêng").get(f["base"], f["base"])
        ST["goi"][n] = dict(gia_thuyet=q["gia_thuyet"], cach_lam=q["cach_lam"] + (f" Cấu hình: {f['note']}." if f.get("note") else ""), model=q.get("model") or ("các model tự train như P-11 riêng" if f["base"] == "own" else "kho model tự train và công khai như P-513-u6"), ma_nguon=q["ma_nguon"], oof_auc=f["oof_auc"],
                            so_sanh=f"{c['delta']:+.6f} so với {base}, {c['folds_up']}/5 fold tăng, cận dưới 95% {c['lower95']:+.6f}", tot=bool(c["delta"] > 0 and c["lower95"] > 0 and c["folds_up"] >= 4), da_nop="no",
                            nguon=dict(slug=q["job"]["slug"], file=f["test"], sha256=sha(p)), result=r.name, dong_goi="")
        if c["delta"] < -0.00003:
            ST["goi"][n]["canh_bao"] = "kém file gốc, không nên nộp"
        out.append(n)
    b = max(j["files"], key=lambda f: f["comparison"]["delta"]); return out, f"tốt nhất {b['oof_auc']} ({b['comparison']['delta']:+.6f} so với file gốc)", f"kernel {OWNER}/{q['job']['slug']}"


def finish_colab(q, tmp):
    n = colab(q); d = pathlib.Path(tmp) / n; d.mkdir(); out = []; rc, o = kaggle("datasets", "download", f"{OWNER}/{n}", "-f", "ready.json", "-p", str(d)); unzip(d); m = "xong"
    if (d / "ready.json").exists():
        for r in read(d / "ready.json"):
            rc, o = kaggle("datasets", "download", f"{OWNER}/{n}", "-f", r["file"], "-p", str(d)); unzip(d); g = r["gain"]
            k = r["file"].replace("_submission.csv", "").replace("x470_", "X-470-").replace("_", "-"); kind = "P-11 riêng" if "own" in k else "P-11 có model công khai"
            ST["goi"][k] = dict(gia_thuyet=q["gia_thuyet"], cach_lam=f"{1 - r['share']:.2f} x {kind} + {r['share']} x trung bình {len(r['orders'])} thứ tự cột GPT-2 mới ({', '.join(r['orders'])}).", model=f"{kind} và GPT-2 X-470/X-431, thứ tự {', '.join(r['orders'])}", ma_nguon=q["ma_nguon"], oof_auc=None,
                                so_sanh="chưa đo được" if g is None else f"{g:+.6f} trên các fold đã xong {r['gain_by_fold']}", tot=bool(r["use"] and "own" in k), da_nop="no", nguon=dict(dataset=f"{OWNER}/{n}", file=r["file"], sha256=sha(d / r["file"])), dong_goi="",
                                mang=sorted({colab(x) for x in Q if x["noi_chay"] == "colab" and x["job"].startswith("x470") and any(x["job"].split(":")[1].startswith(s + ".") for s in r["orders"]) and (x is q or ST["model"].get(x["id"], {}).get("trang_thai") == "da_train")}))
            out.append(k); m = ST["goi"][k]["so_sanh"]
    return out, m, f"data set {OWNER}/{n}"


def unzip(d):
    import zipfile
    for z in pathlib.Path(d).glob("*.zip"):
        zipfile.ZipFile(z).extractall(d); z.unlink()


def pack(tmp):
    """Brings the data set s6e12-packages up to date. A version replaces all files, so the old ones are fetched first."""
    todo = [n for n, g in ST["goi"].items() if not g.get("dong_goi")]
    lack = [n for n, g in ST["goi"].items() if not (HERE / (g.get("duong_dan") or "-") / "submission.csv").exists()]; CSV.mkdir(exist_ok=True)
    if not todo and not lack and all(g.get("cho_nam") == stage(g) for g in ST["goi"].values() if g.get("dong_goi")):
        return print("PACK nothing new")
    box = pathlib.Path(tmp) / "box"; box.mkdir(); new = kaggle("datasets", "files", BOX, "--page-size", "20")[0] != 0
    if not new:
        rc, o = kaggle("datasets", "download", BOX, "--unzip", "-p", str(box)); assert rc == 0, o[-300:]
        for d in (CHO, DA):  # all packages side by side while we work
            [p.rename(box / p.name) for p in (box / d).glob("*") if p.is_dir()]; shutil.rmtree(box / d, ignore_errors=True)
    todo += [n for n, g in ST["goi"].items() if n not in todo and not (box / n / "submission.csv").exists()]; store, got = pathlib.Path(tmp) / "store", {}; store.mkdir()
    if any(f.get("id") in todo for l in glob.glob(str(ROOT / "HANDOVER/store/*.json")) for f in read(l)):
        kaggle("datasets", "download", STORE, "--unzip", "-p", str(store))
    for n in todo:
        g = ST["goi"][n]; c = g["nguon"]; f = box / n
        try:
            f.mkdir(exist_ok=True); key = c.get("slug") or c["dataset"]
            if (store / f"{n}__submission.csv").exists():
                src = store / f"{n}__submission.csv"; r = store / f"{n}__result.json"; r.exists() and shutil.copy(r, f / "result.json")
            elif c.get("dataset"):
                t = pathlib.Path(tmp) / "one"; shutil.rmtree(t, ignore_errors=True); t.mkdir(); rc, o = kaggle("datasets", "download", c["dataset"], "-f", c["file"], "-p", str(t)); unzip(t); src = t / c["file"]
            else:
                if key not in got:
                    got[key] = pathlib.Path(tmp) / key; got[key].exists() or (got[key].mkdir(), kaggle("kernels", "output", f"{OWNER}/{key}", "-p", str(got[key]), "-o"))
                src = next(got[key].rglob(c["file"]))
                res = list(got[key].rglob(g.get("result") or "*_result.json")); len(res) == 1 and shutil.copy(res[0], f / "result.json")
            c["sha256"] = c.get("sha256") or sha(src); check_file(src, c["sha256"]); shutil.copy(src, f / "submission.csv")
            g.get("ma_nguon") and shutil.copy(ROOT / g["ma_nguon"], f / "model.py"); g["dong_goi"] = now(); g.pop("khong_co_csv", None); print("PACKED", n, flush=True)
        except Exception as x:
            shutil.rmtree(f, ignore_errors=True); print("FAILED", n, type(x).__name__, str(x)[:200], flush=True)
    good = {n: g for n, g in ST["goi"].items() if (box / n / "submission.csv").exists()}
    for p in box.iterdir():
        p.name in good or (shutil.rmtree(p) if p.is_dir() else p.unlink())
    for n in lack:
        if n in good:
            check_file(box / n / "submission.csv", good[n]["nguon"]["sha256"]); shutil.copy(box / n / "submission.csv", CSV / f"{n}.csv")
    if not todo and all(g.get("cho_nam") == stage(g) for g in good.values()):
        return print("PACK nothing new, csv files for GitHub", len(lack))
    for n, g in good.items():
        write(box / n / "MO_TA.md", card(n, g)); (box / stage(g)).mkdir(exist_ok=True); (box / n).rename(box / stage(g) / n); g["cho_nam"] = stage(g)
    with open(box / "00_MUC_LUC.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["thu_muc", "goi", "diem_public", "diem_oof", "da_nop", "so_sanh", "model_da_dung", "gia_thuyet", "cach_lam", "sha256"])
        [w.writerow([stage(g), n, points(g) or "", g.get("oof_auc") or "", g["da_nop"], g.get("so_sanh"), g["model"], g["gia_thuyet"], g["cach_lam"], g["nguon"]["sha256"]]) for n, g in sorted(good.items(), key=lambda x: (stage(x[1]), -(points(x[1]) or 0), -(x[1].get("oof_auc") or 0)))]
    json.dump(dict(title="s6e12-packages", id=BOX, licenses=[dict(name="other")]), open(box / "dataset-metadata.json", "w"))
    rc, o = kaggle("datasets", "create", "-p", str(box), "--dir-mode", "zip") if new else kaggle("datasets", "version", "-p", str(box), "-m", f"{len(good)} packages", "--dir-mode", "zip")
    print("PACK rc", rc, o[-300:], "packages", len(good), flush=True)
    if rc or "error" in o.lower():
        for n in good:
            ST["goi"][n]["cho_nam"] = ""
        for n in todo:
            ST["goi"][n]["dong_goi"] = ""


def ready():
    """New files with a proven gain go in front of the READY list, so that the upload button takes them first."""
    s = SUB["s"]; have = {(e.get("kernel"), e.get("file")) for e in s["queue"]} | {(e.get("dataset"), e.get("file")) for e in s["queue"]}; k = max(int(e["id"][2:]) for e in s["queue"] if re.fullmatch(r"S-\d+", e["id"])); add = []
    for n, g in ST["goi"].items():
        c = g["nguon"]
        if g.get("tot") and g["da_nop"] == "no" and (c.get("slug"), c["file"]) not in have and (c.get("dataset"), c["file"]) not in have:
            k += 1; add.append(dict(id=f"S-{k}", status="READY", **({"kernel": c["slug"]} if c.get("slug") else {"dataset": c["dataset"]}), file=c["file"], sha256=c["sha256"], message=f"package {n}", not_before_utc="2026-12-30T00:00:00Z", note="added by PIPELINE/pipeline.py")); print("READY", n)
    i = next((i for i, e in enumerate(s["queue"]) if e["status"] == "READY"), len(s["queue"])); s["queue"][i:i] = add[::-1]
    if add or SUB.get("changed"):
        (ROOT / "SHARED/submissions.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def uploaded():
    """Reads all uploads with their scores. A package is found by its name or upload id at the start of the description, or by the file of that id."""
    q = {e["id"]: e for e in SUB["s"]["queue"]}; ST["diem"], ST["la"] = {}, []
    for r in submissions():
        i = r["description"].split(" ")[0].strip(".,:;"); e = q.get(i, {}); x, v = r.get("publicScore") or "", r.get("privateScore") or ""; hit = False; t = dt.datetime.fromisoformat(r["date"][:19]) + dt.timedelta(hours=7)
        if e.get("status") == "READY":
            e.update(status="DONE", uploaded_utc=r["date"], public_score=float(x) if x else None); SUB["changed"] = True
        for n, g in ST["goi"].items():
            c = g["nguon"]
            if n == i or (e and e.get("sha256") and e["sha256"] == c.get("sha256")) or (e.get("file") == c["file"] and (e.get("kernel") or e.get("dataset")) == (c.get("slug") or c.get("dataset"))):
                hit = True; ST["diem"][n] = dict(da_nop=f"{i}, public {x}" if x else f"{i}, chưa có điểm", ngay_nop=t.strftime("%d/%m %H:%M"), **({"diem_private": float(v)} if v else {})); g.update(ST["diem"][n])
        hit or ST["la"].append(dict(ngay=t.strftime("%d/%m %H:%M"), file=r["fileName"], mo_ta=r["description"][:80].replace("|", "/"), public=x))


def run():
    assert re.search("complete", status(ANCHOR), re.I), "wrong account or bad token"
    seed_packages(); full = False; todo = [q for q in Q if ST["model"].get(q["id"], {}).get("trang_thai") != "da_train"]
    with tempfile.TemporaryDirectory() as tmp:
        for q in todo:
            m = ST["model"].setdefault(q["id"], dict(trang_thai="cho")); cpu = q["noi_chay"] == "kaggle-cpu"
            try:
                s = status(f"{OWNER}/{q['job']['slug']}") if cpu else "complete" if kaggle("datasets", "files", f"{OWNER}/{colab(q)}")[0] == 0 else "none"
                if re.search("complete", s, re.I):
                    g, p, w = (finish_kernel if cpu else finish_colab)(q, tmp); m.update(trang_thai="da_train", goi=g, diem=p, noi=w, luc=now())
                elif re.search("running|queued", s, re.I):
                    m["trang_thai"] = "dang_train"
                elif cpu and re.search("error|cancel", s, re.I):
                    m["trang_thai"] = "loi"
                elif cpu and any(ST["model"].get(x, {}).get("trang_thai") not in ("da_train", "loi") for x in q.get("sau", [])):
                    m["trang_thai"] = "cho"
                elif cpu and not full:
                    a = push(q["job"]); full = "Maximum batch" in a; ok = "successfully" in a; m["trang_thai"] = "dang_train" if ok else "cho"; print(a[-200:])
                print(q["id"], m["trang_thai"], s[:120], flush=True)
            except Exception as x:
                print("FAILED", q["id"], type(x).__name__, str(x)[:300], flush=True)
        uploaded(); pack(tmp)
    ready(); pages()


if __name__ == "__main__":
    dict(pages=pages, run=run)[sys.argv[1]]()
