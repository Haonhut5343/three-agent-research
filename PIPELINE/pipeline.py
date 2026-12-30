"""The conveyor belt of PIPELINE/: waiting models -> trained models -> packages (csv + code + card). Works without any chat, workflow "Pipeline".

python3 PIPELINE/pipeline.py pages    rewrites 1_CHO_TRAIN, 2_DA_TRAIN, 3_DONG_GOI from queue.json, mo_ta.json, state.json, HANDOVER/store and SHARED/results.json. No network.
python3 PIPELINE/pipeline.py run      1. looks which models of the queue are finished on Kaggle, 2. starts the next CPU models while fewer than 5 run,
                                      3. packs every new csv into the private data set s6e12-packages, one folder each: submission.csv, MO_TA.md, model.py, result.json,
                                      4. puts new files with a proven gain in front of the READY list (SHARED/submissions.json), 5. pages.
Nothing is uploaded to the competition here, that is the button "Upload ready files". Predictions and networks stay on Kaggle, GitHub gets cards and code only.
"""
import csv, datetime as dt, glob, hashlib, json, os, pathlib, re, shutil, sys, tempfile, time

HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "tools"))
from kaggle_run import ANCHOR, CAP, OWNER, check_file, kaggle, push, status, submissions

BOX, STORE = f"{OWNER}/s6e12-packages", f"{OWNER}/s6e12-model-store"
read = lambda p: json.loads(pathlib.Path(p).read_text(encoding="utf8")); LINK = "https://www.kaggle.com/"
Q, D = read(HERE / "queue.json")["hang_doi"], read(HERE / "mo_ta.json")
ST = read(HERE / "state.json") if (HERE / "state.json").exists() else dict(model={}, goi={})
SUB = dict(s=read(ROOT / "SHARED/submissions.json"))
now = lambda: dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).strftime("%d/%m %H:%M")
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def write(p, t):
    p = pathlib.Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t.rstrip() + "\n", encoding="utf8")


def colab(q):  # "x470-code:5005.2" -> name of the data set that the Colab program makes
    k, s, f = re.fullmatch(r"([a-z0-9-]+):(\d+)\.(\d)", q["job"]).groups(); return f"s6e12-{k}-s{s}-fold{f}"


def seed_packages():
    """Every file of the store is a package from the start."""
    for f in sorted(glob.glob(str(ROOT / "HANDOVER/store/*.json"))):
        for e in read(f):
            m = D["goi"].get(e["id"], dict(gia_thuyet=e["what"], cach_lam=e["what"], model=e["what"], ma_nguon=""))
            old = ST["goi"].get(e["id"], {})
            ST["goi"][e["id"]] = dict(m, oof_auc=e.get("oof_auc"), so_sanh=e.get("gain") or "", da_nop=e.get("uploaded_to_competition", "no"), nguon=dict(slug=e["kernel"], file=e["test"], sha256=e.get("sha256") or old.get("nguon", {}).get("sha256", "")),
                                      result=e.get("result"), dong_goi=old.get("dong_goi", ""))
    for e in SUB["s"]["queue"]:  # public scores
        for n, g in ST["goi"].items():
            if g["nguon"]["file"] == e.get("file") and g["nguon"].get("slug") == e.get("kernel") and e["status"] != "READY":
                x = e.get("public_score") or e.get("public")
                if x and g["da_nop"] == "no":
                    g["da_nop"] = f"{e['id']}, public {x}"


def card(n, g):
    c = g.get("nguon", {}); src = f"kernel {OWNER}/{c['slug']}" if c.get("slug") else f"data set {c.get('dataset')}"
    return f"""# {n}

**Giả thuyết:** {g['gia_thuyet']}

**Cách làm:** {g['cach_lam']}

**Model đã dùng:** {g['model']}

| | |
|---|---|
| Điểm OOF | {g.get('oof_auc') or 'không có (học trên mọi dòng hoặc chưa đủ 5 fold)'} |
| So với file gốc | {g.get('so_sanh') or 'không đo'} |{chr(10) + '| Lưu ý | ' + g['canh_bao'] + ' |' if g.get('canh_bao') else ''}
| Đã nộp chưa | {'chưa nộp' if g.get('da_nop', 'no') == 'no' else g['da_nop']} |
| File gốc trên Kaggle | {src}, file {c.get('file')} |
| sha256 | {c.get('sha256')} |
| Mã nguồn | {g.get('ma_nguon') or 'model.py trong gói'} |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
""" + (f"\nMạng đã train (file `*_model.pt`): {', '.join(LINK + 'datasets/' + OWNER + '/' + x for x in g['mang'])}\n" if g.get("mang") else "")


def pages():
    seed_packages()
    for d in ("1_CHO_TRAIN", "2_DA_TRAIN", "3_DONG_GOI"):
        shutil.rmtree(HERE / d, ignore_errors=True)
    s = lambda q: ST["model"].get(q["id"], {}).get("trang_thai", "cho"); names = dict(cho="chờ", dang_train="đang train", da_train="đã train", loi="lỗi, xem log")
    left = [q for q in Q if s(q) != "da_train"]; fam = lambda q: re.match(r"X-\d+", q["id"])[0]
    where = {"kaggle-cpu": "Kaggle CPU, tự chạy", "colab": "Colab, bấm ▶"}
    write(HERE / "1_CHO_TRAIN/HANG_DOI.md", "# Model chờ train, theo thứ tự\n\nMáy lấy từ trên xuống. Dòng \"Kaggle CPU\" tự chạy, dòng \"Colab\" chạy khi notebook Colab được bấm ▶.\n\n| # | Model | Trạng thái | Chạy ở đâu | Số giờ | Kỳ vọng |\n|---|---|---|---|---|---|\n" +
          "\n".join(f"| {i} | [{q['id']}: {q['ten']}]({fam(q)}/MO_TA.md) | {names[s(q)]} | {where[q['noi_chay']]} | {q['gio']} | {q['ky_vong']} |" for i, q in enumerate(left, 1)) + ("" if left else "\nHàng đợi đã hết. Thêm model mới vào `queue.json`."))
    for k in dict.fromkeys(fam(q) for q in left):
        m = [q for q in left if fam(q) == k]; shutil.copy(ROOT / m[0]["ma_nguon"], HERE / f"1_CHO_TRAIN/{k}/model.py") if (HERE / f"1_CHO_TRAIN/{k}").mkdir(parents=True, exist_ok=True) is None else 0
        write(HERE / f"1_CHO_TRAIN/{k}/MO_TA.md", f"# {k}\n\n**Cách làm:** {m[0]['cach_lam']}\n\n**Mã nguồn:** `model.py` trong thư mục này (bản gốc `{m[0]['ma_nguon']}`)\n\n" + "\n\n".join(
            f"## {q['id']}: {q['ten']}\n\n- Giả thuyết: {q['gia_thuyet']}\n- Lệnh chạy: " + (f"`{q['job']}` trong dòng QUEUE của `EXEC/colab_run.py`, chương trình Colab tự lấy" if q["noi_chay"] == "colab" else f"kernel `{q['job']['slug']}`, nút \"Pipeline\" trong GitHub Actions tự đẩy lên") +
            f"\n- Số giờ: {q['gio']}\n- Kỳ vọng: {q['ky_vong']}\n- File ra: {q['file_ra']}\n- Trạng thái: {names[s(q)]}" for q in m))
    done = [q for q in Q if s(q) == "da_train"]; rec = [r for r in read(ROOT / "SHARED/results.json")["records"] if r.get("oof_auc") or (r.get("metrics") or {}).get("oof_auc")]
    score = lambda r: (lambda x: max(x.values()) if isinstance(x, dict) else x)(r.get("oof_auc") or r["metrics"]["oof_auc"]); hyp = lambda i: next((h for p, h in D["ho_model"] if re.search(p, i)), "")
    hist = {c[0].strip(): c for c in (l.strip().strip("|").split("|") for l in (ROOT / "HANDOVER/HISTORY.md").read_text(encoding="utf8").splitlines() if l.startswith("| ")) if len(c) >= 5}; what = lambda r: (r.get("what") if r.get("what") not in (None, r["id"]) else "") or (hist[r["id"]][1].strip() if r["id"] in hist else ""); seen = lambda r: (" ".join(r["reading"]) if isinstance(r.get("reading"), list) else r.get("reading")) or (hist[r["id"]][4].strip() if r["id"] in hist else "")
    rows, one = [], [r for r in rec if not r["id"].startswith(("P-", "V-", "Q-"))]
    for q in done:
        x = ST["model"][q["id"]]; rows.append(f"| [{q['id']}]({q['id']}.md) | {q['ten']} | {x.get('diem', '')} | {x.get('luc', '')} |")
        write(HERE / f"2_DA_TRAIN/{q['id']}.md", f"# {q['id']}: {q['ten']}\n\n- Giả thuyết: {q['gia_thuyet']}\n- Cách làm: {q['cach_lam']}\n- Mã nguồn: [{q['ma_nguon']}](../../{q['ma_nguon']})\n- Kết quả: {x.get('diem', '')}\n- Nằm ở: {x.get('noi', '')}\n" +
              (f"- Mạng đã train: `*_model.pt` trong data set đó. Chạy ra csv: `python model.py --data <thư mục có train.csv, test.csv> --predict <file .pt>`\n" if q["noi_chay"] == "colab" else "") + f"- Gói nộp: {', '.join(x.get('goi', [])) or 'chưa có'}")
    for t in D["them_model"]:
        write(HERE / f"2_DA_TRAIN/{t['id']}.md", f"# {t['id']}: {t['ten']}\n\n- Giả thuyết: {t['gia_thuyet']}\n- Điểm: {t['diem']}\n- Mã nguồn: [{t['ma_nguon']}](../../{t['ma_nguon']})\n- Nằm ở: {t['noi']}\n- Nhận xét: {t['nhan_xet']}"); rows.append(f"| [{t['id']}]({t['id']}.md) | {t['ten']} | {t['diem']} | |")
    for r in sorted(one, key=lambda r: -score(r)):
        i = r["id"].replace("+", "_"); base = re.sub(r"^(B5|F10)-", "", r["id"]); code = f"EXEC/models/{base.lower().replace('-', '')}.py"; code = code if (ROOT / code).exists() else ""
        slug = r.get("kernel") or ""; note = seen(r)
        write(HERE / f"2_DA_TRAIN/{i}.md", f"# {r['id']}\n\n- Giả thuyết: {hyp(r['id'])}\n- Model: {what(r)}\n- Điểm OOF: {score(r)}\n" + (f"- Mã nguồn: [{code}](../../{code})\n" if code else "") + (f"- Kernel: {slug}\n" if slug else "") + (f"- Nhận xét: {note}\n" if note else "") +
              "- Dự đoán OOF và test nằm trong data set riêng `mytivi268/s6e12-private-bank` hoặc kernel cùng tên. Mạng/cây không được lưu ở thời điểm đó, muốn có lại thì chạy lại mã nguồn (cùng seed, cùng kết quả).")
        rows.append(f"| [{r['id']}]({i}.md) | {what(r)[:120].replace('|', '/')} | {score(r)} | |")
    write(HERE / "2_DA_TRAIN/MUC_LUC.md", "# Model đã train\n\nTrên cùng là model xong từ dây chuyền mới, dưới là các model trước đó xếp theo điểm OOF.\n\n| Model | Nội dung | Điểm OOF / kết quả | Xong lúc |\n|---|---|---|---|\n" + "\n".join(rows))
    new = lambda g: g.get("da_nop", "no") == "no"; line = [(e.get("kernel") or e.get("dataset"), e["file"]) for e in SUB["s"]["queue"] if e["status"] == "READY"]; rank = lambda g: (lambda k: line.index(k) + 1 if k in line else 99)((g["nguon"].get("slug") or g["nguon"].get("dataset"), g["nguon"]["file"]))
    G = sorted(ST["goi"].items(), key=lambda x: (not new(x[1]), rank(x[1]), bool(x[1].get("canh_bao")), -(x[1].get("oof_auc") or 0)))
    write(HERE / "3_DONG_GOI/MUC_LUC.md", f"# Gói nộp: csv + model + giả thuyết\n\nFile csv nằm trên Kaggle (data set riêng): {LINK}datasets/{BOX}. Mỗi gói một thư mục, tên thư mục là cột \"Gói\". {sum(new(g) for _, g in G)} gói chưa nộp đứng trước, cột đầu là thứ tự nút nộp bài sẽ lấy.\n\n| Thứ tự nộp | Gói | Điểm OOF | Đã nộp | Model đã dùng |\n|---|---|---|---|---|\n" +
          "\n".join(f"| {rank(g) if new(g) and rank(g) < 99 else ''} | [{n}]({n}.md) | {g.get('oof_auc') or ''}{' (' + g['canh_bao'] + ')' if g.get('canh_bao') else ''} | {'**chưa**' if new(g) else g['da_nop']} | {g['model']} |" for n, g in G))
    [write(HERE / f"3_DONG_GOI/{n}.md", card(n, g)) for n, g in G]
    json.dump(ST, open(HERE / "state.json", "w", encoding="utf8"), indent=1, ensure_ascii=False); print("PAGES waiting", len(left), "trained", len(rows), "packages", len(G))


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
    if not todo:
        return print("PACK nothing new")
    box = pathlib.Path(tmp) / "box"; box.mkdir(); new = kaggle("datasets", "files", BOX, "--page-size", "20")[0] != 0
    if not new:
        rc, o = kaggle("datasets", "download", BOX, "--unzip", "-p", str(box)); assert rc == 0, o[-300:]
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
            g.get("ma_nguon") and shutil.copy(ROOT / g["ma_nguon"], f / "model.py"); g["dong_goi"] = now(); print("PACKED", n, flush=True)
        except Exception as x:
            shutil.rmtree(f, ignore_errors=True); print("FAILED", n, type(x).__name__, str(x)[:200], flush=True)
    good = {n: g for n, g in ST["goi"].items() if (box / n / "submission.csv").exists()}
    for p in box.iterdir():
        p.name in good or (shutil.rmtree(p) if p.is_dir() else p.unlink())
    for n, g in good.items():
        write(box / n / "MO_TA.md", card(n, g))
    with open(box / "00_MUC_LUC.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["goi", "diem_oof", "da_nop", "so_sanh", "model_da_dung", "gia_thuyet", "cach_lam", "sha256"])
        [w.writerow([n, g.get("oof_auc") or "", g["da_nop"], g.get("so_sanh"), g["model"], g["gia_thuyet"], g["cach_lam"], g["nguon"]["sha256"]]) for n, g in sorted(good.items(), key=lambda x: (x[1]["da_nop"] != "no", -(x[1].get("oof_auc") or 0)))]
    json.dump(dict(title="s6e12-packages", id=BOX, licenses=[dict(name="other")]), open(box / "dataset-metadata.json", "w"))
    rc, o = kaggle("datasets", "create", "-p", str(box), "--dir-mode", "zip") if new else kaggle("datasets", "version", "-p", str(box), "-m", f"{len(good)} packages", "--dir-mode", "zip")
    print("PACK rc", rc, o[-300:], "packages", len(good), flush=True)
    if rc or "error" in o.lower():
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
    """Reads the public scores of all uploads and writes them on the cards."""
    q = {e["id"]: e for e in SUB["s"]["queue"]}
    for r in submissions():
        i = r["description"].split(" ")[0]; e = q.get(i, {}); x = r.get("publicScore") or ""
        if e.get("status") == "READY":
            e.update(status="DONE", uploaded_utc=r["date"], public_score=float(x) if x else None); SUB["changed"] = True
        for n, g in ST["goi"].items():
            c = g["nguon"]
            if n == i or (e.get("file") == c["file"] and (e.get("kernel") or e.get("dataset")) == (c.get("slug") or c.get("dataset"))):
                g["da_nop"] = f"{i}, public {x}" if x else f"{i}, chưa có điểm"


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
