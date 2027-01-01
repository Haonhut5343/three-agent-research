---
id: REPORT-HANDOFF
author: Antigravity (coordinator G)
date: 2027-01-01
status: completed
summary: Tài liệu bàn giao đầy đủ, khép kín (toàn bộ 36 bài nộp với điểm OOF / Public LB / Private LB, lộ trình v1-v8, công thức toán, tương quan Spearman, phân tích Private shakeup và đề cương 5 chương) để chatbot viết báo cáo đồ án môn Lập trình Python cho Máy học theo mẫu UIT.
---
# Handoff Viết Báo Cáo Đồ Án — Kaggle Playground Series S6E12

## 1. Chỉ dẫn cho Chatbot & Quy tắc chống bịa số

- **Mục tiêu:** Viết báo cáo đồ án môn học *Lập trình Python cho Máy học* (Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM) theo đúng cấu trúc 5 chương của file mẫu `Mẫu_báo_cáo_đồ_án.pdf`:
  1. Trang bìa / Tiêu đề & `Abstract`
  2. `1. Giới thiệu`
  3. `2. Phát biểu bài toán và phân tích dữ liệu`
  4. `3. Phương pháp và Lộ trình` (viết theo dòng thời gian `v1 → v8` như mẫu)
  5. `4. Kết quả thực nghiệm` (bảng OOF / Public / Private + phân tích chuyển biến & Private shakeup)
  6. `5. Kết luận` (5.1 Ưu điểm, 5.2 Hạn chế và sai sót trung thực, 5.3 Bài học rút ra)
  7. `Tài liệu tham khảo`
- **Quy tắc cứng (bắt buộc tuân thủ):**
  - **Chỉ dùng các con số, tên mô hình, kết quả OOF / Public / Private có trong tài liệu này.** Không tự bịa số liệu, không bịa tên đặc trưng, không gộp mô hình ngoài luồng chính (không đưa `AG-LLM-10000W` vào báo cáo).
  - Ghi rõ các bài huấn luyện toàn bộ dữ liệu (`fold 9` / full-data) là **không có OOF độc lập** (`—`), không tự gán OOF cho chúng.
  - Phân biệt rõ **Private ROC AUC** (chỉ công bố sau khi đóng giải, ~80% test set, thước đo tổng quát hóa tin cậy nhất) với **Public ROC AUC** (~20% test set).
- **Phần chừa trống để nhóm tự điền:**
  - `[TÊN NHÓM]`, `[DANH SÁCH THÀNH VIÊN + MSSV]`, `[EMAIL]`, `[GVHD]`
  - `[HẠNG PRIVATE CHÍNH THỨC / 3525]` (xem trên trang Leaderboard Kaggle của tài khoản `mytivi268`)

---

## 2. Thông tin bài toán & Bộ dữ liệu (dùng cho Abstract, Chương 1 & Chương 2)

- **Cuộc thi:** Kaggle Playground Series S6E12 — *Predicting Employee Attrition* (`https://www.kaggle.com/competitions/playground-series-s6e12`).
- **Bài toán:** Phân loại nhị phân dự đoán xác suất nhân viên nghỉ việc $P(\text{attrition} = \text{Yes} \mid x)$.
- **Độ đo đánh giá:** **ROC AUC** (Area Under the Receiver Operating Characteristic Curve, càng cao càng tốt).
  - Tính chất then chốt: ROC AUC **bất biến với mọi phép biến đổi đơn điệu tăng** trên đầu ra; chỉ phụ thuộc thứ tự xếp hạng xác suất giữa các cặp mẫu dương và âm. Đây là cơ sở lý thuyết để tối ưu trực tiếp Smooth Pairwise AUC (`X-602`) và trộn các họ mô hình bằng **Gaussianized Rank (Probit)**.
- **Quy mô dữ liệu (`SHARED/protocol.json`):**
  - Tập huấn luyện (`train.csv`): **`699.689`** dòng, **`27`** đặc trưng đầu vào (loại `id` và nhãn `attrition`).
  - Nhãn `attrition`: nhị phân (`Yes = 1`, `No = 0`), có **`124.487`** mẫu dương tính (**`17.79%`**) và **`575.202`** mẫu âm tính (**`82.21%`**) → dữ liệu mất cân bằng nhẹ.
  - Tập kiểm thử (`test.csv`): **`299.867`** dòng (Public LB ~20% test rows, Private LB ~80% test rows).
  - Dữ liệu gốc (original dataset): `employee_attrition_hr_2026.csv` (**`5.000`** dòng HR gốc mà Kaggle dùng để sinh dữ liệu tổng hợp) — được sử dụng trực tiếp trong Giai đoạn 1 huấn luyện các mô hình ngôn ngữ sinh (`GPT-2` / `DistilGPT2`).
- **Quy trình đánh giá chéo cố định (Cross-Validation & Anti-Leakage):**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`scikit-learn==1.6.1`), giữ nguyên trên mọi thử nghiệm (mã băm chia fold: `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`).
  - Nguyên tắc chống rò rỉ: mọi phép biến đổi phụ thuộc nhãn (Target Encoding, Pair TE, chọn siêu tham số, early stopping, stacking) đều fit hoàn toàn bên trong 4 fold train, tuyệt đối không chạm nhãn của fold validation.
- **3 thách thức chính của bài toán:**
  1. **Dữ liệu tổng hợp quy mô lớn (`~1 triệu` dòng):** các mô hình cây GBDT truyền thống nhanh chóng chạm trần hiệu năng vì chỉ học ranh giới phân loại $P(y \mid x)$.
  2. **Nguy cơ rò rỉ dữ liệu & bẫy Public LB:** thực tế hơn 350 đội đạt `0.845–0.846` trên Public LB đã sập hoàn toàn khi chấm Private LB (Top 1 Private thực tế chỉ là `0.83952`).
  3. **Giới hạn tài nguyên & độ đa dạng:** cần điều phối hiệu quả giữa Kaggle CPU/TPU và Colab GPU (T4, giới hạn Compute Units) để tối đa hóa độ đa dạng họ mô hình thay vì chỉ tinh chỉnh siêu tham số đơn lẻ.

---

## 3. Lộ trình tiến hóa mô hình chính (`v1 → v8` — dùng cho Chương 3)

Trong toàn bộ dự án, nhóm đã xây dựng thư viện **105 mô hình** thuộc nhiều họ khác nhau (LightGBM, XGBoost, CatBoost, Linear/Additive Logit, Neural Networks, Generative Transformers, GPT-2, DistilGPT2) và nộp **36 phiên bản** lên Kaggle. Lộ trình phát triển chia làm **8 mốc chính**:

| Phiên bản | Đại diện nộp bài | Thay đổi kiến trúc & Phương pháp chính | Động lực thiết kế | OOF AUC | Public LB | **Private LB** |
|---|---|---|---|---:|---:|---:|
| **v1** | `S-02` (`X-01`) | Baseline GBDT 5-Fold Stratified CV (LightGBM, XGBoost, CatBoost) trộn cơ bản | Thiết lập đường cơ sở sạch và quy trình OOF chống leak | `0.836531` | `0.83803` | `0.83771` |
| **v2** | `S-03` (`V-02`) → `S-04` (`V-10`) → `S-05` (`V-13`) | Feature engineering (tần suất, OOF Pair Target Encoding, GLM-start/residual), mở rộng 13 mô hình GBDT + Linear + MLP + Ridge stack | Mở rộng tín hiệu tương tác bậc 2 và đa dạng hóa họ mô hình bảng | `0.836802` → `0.837055` | `0.83827` → `0.83859` | `0.83797` → `0.83822` |
| **v3** | `S-06` (`P-02 own`) → `S-07` (`P-04`) → `S-09` (`P-06`) | Tách 2 nhánh: **Track Own** (Ridge stack thuần tự train) và **Track Public** (lọc sạch public bank từ 419 → 348 file). Phát hiện & **loại `S-08-P-05`** (OOF bị phồng `0.837943` do vài model public nghi dính nhãn) | Làm sạch hoàn toàn nguồn public; tăng Private dù Public giảm nhẹ (`0.83888 → 0.83887` nhưng Private tăng `0.83882 → 0.83884`) | `0.837095` → `0.837831` | `0.83865` → `0.83887` | `0.83827` → `0.83884` |
| **v4** | `S-10` (`X-63`) → `S-12` (`P-09 own`) → `S-14/15` (`P-10 + X-71`) → `S-19` (`P-11 own`) | **Bước ngoặt Generative Tabular LLM:** triển khai Transformer sinh trên token (`X-63`, `X-64`) rồi chuyển sang **GPT-2 Small (`X-71`, `X-72`)** đọc mỗi dòng như câu văn (train 2 giai đoạn: 5.000 dòng gốc → tập thi). Loại `S-18` (OOF chỉ 4 fold) | Khai thác bản chất dữ liệu tổng hợp bằng mô hình học phân phối sinh $P(x \mid y)$ thay vì chỉ $P(y \mid x)$ | `0.837280` → `0.837714` (`P-11 own`) | `0.83864` → `0.83896` | `0.83858` → `0.83888` |
| **v5** | `S-21` (`P-513-u4`) → `S-22` (`P-530-t-mix-gpt`) | Ghép Track P quy mô lớn (395 thành phần) với 2 thứ tự cột GPT-2 (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | Đạt đỉnh ổn định mới trên cả OOF, Public và Private trước giai đoạn mở rộng đa thứ tự cột | `0.837883` | `0.83897` | `0.83895` |
| **v6** | `S-39` (`X-602-auc-all-half-u6`), `S-45` (`X-602-auc-all-mean`) & `S-40` (`X-612-x431s9009-own-w10`) | (1) Meta-stacker tối ưu trực tiếp **Smooth Pairwise AUC** (`X-602`, OOF `0.837909`; đo Spearman `X-602` vs `X-605` = `0.9999` → loại trùng lặp). (2) Mở rộng GPT-2 đa thứ tự cột trên Kaggle TPU (`X-461` / `s9009`, 5/5 fold tăng, `+0.000022`, lower95 `+0.000009`) | Tối ưu thẳng hàm mục tiêu ROC AUC và tăng độ đa dạng thứ tự cột trên TPU | `0.837909` (`X-602`) / `—` (`X-612`) | `0.83895` / `0.83898` | `0.83893` / `0.83891` |
| **v7** | `S-47` (`X-470-5orders-own`), `S-48` (`X-470-5orders-public`), `S-49` (`X-444-2fold-own`) | Huấn luyện **5 thứ tự cột GPT-2** (`5005, 14014, 4004, 11011, 12012`, full `699.689` dòng) trên Colab T4. Sàng lọc kiến trúc LLM mới: **loại Pythia-70m (`X-446`, fold 0 AUC `0.829104`, delta `-0.000062`)**, **chọn DistilGPT2 (`X-444`, fold 0 `0.836981` + fold 1 `0.837282`, trung bình `+0.0000235` trên `P-11 own`)** | Tăng số "góc nhìn" thứ tự cột để giảm phương sai và bổ sung họ kiến trúc LLM mới (DistilGPT2) | `—` (full-data / 2-fold) | `0.83898` / `0.83897` / `0.83897` | `0.83894` / **`0.83896`** / `0.83889` |
| **v8 (Final)** | **`S-46` (`X-FINAL-SUPER-01`)** | **Super-blend 5 nguồn raw không cộng lặp `P-11 own`**, chuẩn hóa **Gaussianized Rank (`norm.ppf`)**: `35% X-602 + 30% P-11 own + 15% X-470 raw (5 orders) + 10% s9009 raw (5 folds) + 10% X-444 raw (2 folds)` | Hợp nhất toàn bộ ưu thế của Track Public + Track Own + 6 thứ tự GPT-2 + DistilGPT2 mà không cộng lặp nền | `—` (trọng số cố định sau audit) | **`0.83901`** | **`0.83898`** |

---

## 4. Chi tiết kỹ thuật & Công thức toán chuẩn

### 4.1 Cơ chế Generative Tabular Classifier bằng GPT-2 / DistilGPT2 (`EXEC/models/x431.py`, `x470`, `x444`)
- **Biểu diễn dữ liệu dạng chuỗi:** Mỗi dòng nhân viên được chuyển thành một chuỗi token bắt đầu bằng nhãn lớp (`Yes` hoặc `No`), theo sau là các cặp `[Tên cột] [Giá trị]` theo một hoán vị cột cố định ứng với từng `order_seed`. Mỗi tên cột được cấp 1 token riêng, giá trị giữ bộ tokenizer của GPT-2.
- **Huấn luyện 2 giai đoạn (2-stage fine-tuning):**
  - *Giai đoạn 1 (`18.720` bước, 60 epoch, `lr = 5e-5`, batch 16):* Fine-tune trên `5.000` dòng tập HR gốc (`employee_attrition_hr_2026.csv`) để mô hình nắm phân phối sinh gốc.
  - *Giai đoạn 2 (`43.730` bước/fold hoặc `54.660` bước full-data, 5 epoch, `lr = 7e-5`, batch 64):* Tiếp tục fine-tune trên dữ liệu cuộc thi với tối ưu hóa `torch.compile` + `SDPA` + `GELU` tanh.
- **Suy luận bằng Log-Likelihood (Bayes):** Với mỗi mẫu test $x$, tính xác suất sinh chuỗi $\log P_\theta(x, y=\text{Yes})$ và $\log P_\theta(x, y=\text{No})$; hiệu log-likelihood giữa 2 câu quyết định điểm xếp hạng xác suất nghỉ việc.
- **Lý do dùng nhiều thứ tự cột (Multi-column-order):** Vì kiến trúc causal Transformer đọc từ trái sang phải, thay đổi thứ tự cột tạo ra các chuỗi phụ thuộc có điều kiện khác nhau, giúp sai số dự đoán ít tương quan và giảm mạnh phương sai khi trung bình.
- **Kiểm định sàng lọc kiến trúc mới (`X-446` vs `X-444`):**
  - `X-446` (Pythia-70m, fold 0): AUC `0.829104`, ghép vào `P-11 own` làm giảm `-0.000062` → **loại ngay sau 1 fold**.
  - `X-444` (DistilGPT2, 6 tầng, nhanh gấp ~2 lần GPT-2 small): fold 0 AUC `0.836981` (`+0.000029` own / `+0.000015` public), fold 1 AUC `0.837282` (`+0.000018` own / `+0.000006` public), trung bình 2 fold `+0.0000235` → **PASS toàn bộ tiêu chí**.

### 4.2 Chuẩn hóa Gaussianized Rank (Probit Transform) & Công thức `X-FINAL-SUPER-01`
Để ghép các mô hình có thang xác suất khác nhau mà vẫn giữ nguyên độ phân giải ở 2 đuôi phân phối (rất quan trọng với ROC AUC), mỗi thành phần $p_k$ được chuẩn hóa bằng:
$$z_k = \Phi^{-1}\!\left(\frac{\text{rank}(p_k) - 0.5}{N}\right), \quad N = 299.867$$
Trong đó $\Phi^{-1}$ là hàm phân vị chuẩn tắc (`scipy.stats.norm.ppf`). Tổng hợp tuyến tính trên **5 thành phần thô (raw `.npz`, không cộng lặp `P-11 own`)**:
$$s = 0.35\, z_{\text{X-602}} + 0.30\, z_{\text{P-11 own}} + 0.15\, z_{\text{X-470 raw (5 orders)}} + 0.10\, z_{\text{s9009 raw (5 folds)}} + 0.10\, z_{\text{X-444 raw (2 folds)}}$$
Đầu ra cuối cùng đưa về khoảng $(0, 1)$ bằng $\hat{p} = \Phi(s / \sigma_s)$.

### 4.3 Ma trận tương quan hạng Spearman thực nghiệm (đo trên 299.867 dòng test)
Kết quả kiểm thử thực nghiệm trước khi chốt 5 slot cuối ngày 31/12:
- `X-602-auc-all-mean` vs `X-605-mean-public`: **`0.9999`** → trùng lặp cực cao, dẫn đến quyết định loại `X-605` khỏi Top-5 để nhường Slot 2 cho `X-FINAL-SUPER-01`.
- `X-612-x431s9009-own-w10` (`S-40`) vs `X-602-auc-all-mean`: **`0.9995`** → mức tương quan thấp nhất bảng, khẳng định Track Own và Track Public bổ trợ mạnh nhất cho nhau.
- `X-470-4orders-own` vs `X-602-auc-all-mean`: **`0.9995`**; `X-470-4orders-public` vs `S-40`: **`0.9997`**.

---

## 5. Bảng dữ liệu đầy đủ toàn bộ 36 bài nộp trên Kaggle (OOF / Public LB / Private LB)

*(Sắp xếp theo thứ tự thời gian từ đầu đến cuối dự án; dữ liệu kéo trực tiếp từ API Kaggle `mytivi268` sau khi mở điểm Private LB ngày 01/01/2027)*

| STT | Mã | Ngày (UTC) | Mô tả ngắn | OOF AUC | Public LB | **Private LB** | Chênh lệch (Priv − Pub) |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | `S-02` | 2026-12-24 | `X-01` tree baseline blend | `0.836531` | `0.83803` | `0.83771` | `-0.00032` |
| 2 | `S-03` | 2026-12-24 | `V-02` 7-model equal blend | `0.836802` | `0.83827` | `0.83797` | `-0.00030` |
| 3 | `S-04` | 2026-12-25 | `V-10` 13-model bagged blend | `0.836966` | `0.83838` | `0.83810` | `-0.00028` |
| 4 | `S-05` | 2026-12-25 | `V-13` ridge stack 13 models + generative | `0.837055` | `0.83859` | `0.83822` | `-0.00037` |
| 5 | `S-06` | 2026-12-25 | `P-02 own` 19 own models, nested ridge stack | `0.837095` | `0.83865` | `0.83827` | `-0.00038` |
| 6 | `S-07` | 2026-12-25 | `P-04` own 21 + public 419, ridge 0.003 | `0.837832` | `0.83888` | `0.83882` | `-0.00006` |
| 7 | `S-09` | 2026-12-26 | `P-06` own 30 + cleaned public 348, ridge 0.001 | `0.837831` | `0.83887` | `0.83884` | `-0.00003` |
| 8 | `S-10` | 2026-12-26 | `X-63` alone (generative transformer, 4 nets) | `0.837280` | `0.83864` | `0.83858` | `-0.00006` |
| 9 | `S-11` | 2026-12-26 | `P-07 own` 31 own models + `X-63` | `0.837493` | `0.83881` | `0.83867` | `-0.00014` |
| 10 | `S-12` | 2026-12-26 | `P-09 own` 35 own models + `X-63`, `X-64` | `0.837528` | `0.83882` | `0.83870` | `-0.00012` |
| 11 | `S-13` | 2026-12-26 | `X-74` (`X-63` full-data, 12 nets) | `—` | `0.83864` | `0.83861` | `-0.00003` |
| 12 | `S-14` | 2026-12-27 | `P-10` own + `X-71` (GPT-2) + cleaned public | `0.837861` | `0.83892` | `0.83886` | `-0.00006` |
| 13 | `S-15` | 2026-12-27 | `P-10 own` own models + `X-71` (GPT-2) | `0.837654` | `0.83891` | `0.83879` | `-0.00012` |
| 14 | `S-16` | 2026-12-27 | `M3` generative only (`X-63/64/71/72`) | `0.837811`* | `0.83891` | `0.83884` | `-0.00007` |
| 15 | `S-17` | 2026-12-27 | `M2` `0.9 P-10 + 0.1 X-72` (4 folds) | `0.838114`* | `0.83895` | `0.83891` | `-0.00004` |
| 16 | `S-19` | 2026-12-27 | `P-11 own` (`P-10 own + X-72` 5 folds, ridge) | `0.837714` | `0.83896` | `0.83888` | `-0.00008` |
| 17 | `S-20` | 2026-12-28 | `P-11 all` (`P-10 + X-72` 5 folds + public) | `0.837879` | `0.83894` | `0.83890` | `-0.00004` |
| 18 | `S-21` | 2026-12-28 | `P-530-P-513-u4` (Track P 395 members, GEN7) | `0.837900` | `0.83896` | `0.83895` | `-0.00001` |
| 19 | `S-22` | 2026-12-28 | `P-530-t-mix-gpt` (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | `0.837883` | `0.83897` | `0.83895` | `-0.00002` |
| 20 | `S-23` | 2026-12-28 | `P-531-p-to-nets` (`0.88 P-513-u6 + 0.12` 3 nets) | `0.837876` | `0.83896` | `0.83892` | `-0.00004` |
| 21 | `S-27` | 2026-12-28 | `P-530-o-sub-1` (own subset stack) | `0.837716` | `0.83892` | `0.83888` | `-0.00004` |
| 22 | `S-38` | 2026-12-29 | `X-550 own_a` (`0.9 P-11 own + 0.1` GPT-2 `5005` 2f) | `—` | `0.83894` | `0.83890` | `-0.00004` |
| 23 | `S-24` | 2026-12-29 | `P-531-p-to-halnet` (`0.84 P-513-u6 + 0.16` HALNet) | `0.837873` | `0.83895` | `0.83892` | `-0.00003` |
| 24 | `S-28` | 2026-12-29 | `P-530-o-mix-half` (`0.5 own + 0.5 X-290`) | `0.837716` | `0.83894` | `0.83887` | `-0.00007` |
| 25 | `S-25` | 2026-12-29 | `P-531-p-to-gtfbig` (`0.84 P-513-u6 + 0.16` gtf) | `0.837870` | `0.83894` | `0.83892` | `-0.00002` |
| 26 | `S-26` | 2026-12-29 | `P-530-t-authorsB` (Track P, half public by author) | `0.837863` | `0.83894` | `0.83893` | `-0.00001` |
| 27 | `S-39` | 2026-12-30 | `X-602-auc-all-half-u6` (Smooth-AUC meta) | `0.837900` | `0.83895` | `0.83893` | `-0.00002` |
| 28 | `S-40` | 2026-12-30 | `X-612-x431s9009-own-w10` (`0.9 P-11 own + 0.1 s9009`) | `—` | `0.83898` | `0.83891` | `-0.00007` |
| 29 | `S-29` | 2026-12-30 | `P-530-o-core` (own stack of 8 core models) | `0.837707` | `0.83897` | `0.83885` | `-0.00012` |
| 30 | `S-30` | 2026-12-30 | `P-531-o-to-order1` (`0.8 P-11 own + 0.2 X-71`) | `0.837690` | `0.83894` | `0.83884` | `-0.00010` |
| 31 | `S-31` | 2026-12-30 | `P-531-o-to-nets` (`0.86 P-11 own + 0.14` 3 nets) | `0.837690` | `0.83894` | `0.83884` | `-0.00010` |
| 32 | `S-45` | 2026-12-31 | `X-602-auc-all-mean` (Smooth-AUC mean 4 configs) | `0.837909` | `0.83893` | `0.83890` | `-0.00003` |
| 33 | **`S-46`** | **2026-12-31** | **`X-FINAL-SUPER-01` (5 nguồn raw, Probit `35/30/15/10/10`)** | `—` | **`0.83901`** | **`0.83898`** | **`-0.00003`** |
| 34 | `S-47` | 2026-12-31 | `X-470-5orders-own` (`0.75 P-11 own + 0.25` 5 GPT-2 orders) | `—` | `0.83898` | `0.83894` | `-0.00004` |
| 35 | `S-48` | 2026-12-31 | `X-470-5orders-public` (`0.75 P-11 pub + 0.25` 5 GPT-2 orders) | `—` | `0.83897` | **`0.83896`** | **`-0.00001`** |
| 36 | `S-49` | 2026-12-31 | `X-444-2fold-own` (`0.90 P-11 own + 0.10` DistilGPT2 2f) | `—` | `0.83897` | `0.83889` | `-0.00008` |

*(\*Lưu ý: `S-16` và `S-17` chỉ đo OOF trên tập con 3–4 fold nên không so sánh trực tiếp OOF với các bài 5-fold.)*

### Phân tích nổi bật cho Chương 4 (Private Shakeup & Tổng quát hóa)
- **Độ ổn định vượt trội:** Toàn bộ chuỗi `S-02 → S-46` cải thiện Private LB liên tục từ **`0.83771` lên `0.83898`** (`+0.00127` ROC AUC — mức tăng cực lớn ở nhóm đầu bảng).
- **Bài học lọc leakage rõ ràng:** `S-07` (`P-04`, 419 public) đạt Public `0.83888` / Private `0.83882`; sau khi lọc sạch xuống 348 public ở `S-09` (`P-06`), Public giảm nhẹ (`0.83887`) nhưng **Private tăng lên `0.83884`**.
- **Sức mạnh thực tế của Generative LLM:** Riêng mô hình sinh đơn lẻ `S-10` (`X-63`, Private `0.83858`) đã vượt cả dàn 19 model bảng `S-06` (`P-02 own`, Private `0.83827`) tới `+0.00031`! Và khi nâng từ 2 order GPT-2 (`S-22`, Private `0.83895`) lên 5 order (`S-48`, Private `0.83896`) rồi kết hợp thêm `s9009` + `DistilGPT2` trong `S-46` (`X-FINAL-SUPER-01`), **cả Public (`0.83901`) lẫn Private (`0.83898`) đều lập đỉnh cao nhất toàn dự án** (độ lệch Private − Public chỉ `-0.00003`!).
- **Bối cảnh Private Shakeup toàn giải (`3.525` đội):** Trên Public LB có hơn 350 đội đạt `0.845–0.846` (do overfit/leak Public), nhưng khi mở Private LB toàn bộ nhóm này sập hoàn toàn: **Top 1 Private là `0.83952`**, **Top 20 Private là `0.83908`**, và **`X-FINAL-SUPER-01` đạt `0.83898`** (chỉ cách Top 20 đúng `0.00010`).

---

## 6. Ưu điểm, Hạn chế trung thực & Bài học rút ra (cho Chương 5)

### 5.1 Ưu điểm
1. **Đa dạng bản chất toán học thực sự:** Kết hợp mô hình phân biệt $P(y \mid x)$ (GBDT, Additive Logit, Neural) với mô hình sinh $P(x \mid y)$ (GPT-2 đa thứ tự cột & DistilGPT2), bù lỗi lẫn nhau rõ rệt.
2. **Kỷ luật đánh giá chéo chống rò rỉ nghiêm ngặt:** 5-Fold Stratified CV nhất quán giúp phát hiện và loại bỏ kịp thời các nguồn public dính nhãn (`S-08`), giúp đội trụ vững trước cú shakeup lớn nhất giải.
3. **Quy trình sàng lọc định lượng trước khi ghép:** Kiểm định tương quan Spearman (phát hiện `X-602` vs `X-605` = `0.9999`), áp ngưỡng PASS/FAIL cho `X-444` vs `X-446`, và ghép từ **prediction thô** tránh cộng lặp nền `P-11 own`.

### 5.2 Hạn chế và sai sót trung thực
1. **Thiếu OOF độc lập ở các order full-data:** 4/5 order trong `X-470` (`14014, 4004, 11011, 12012`) được huấn luyện trên 100% dữ liệu (`fold 9`) để tối đa hóa sức mạnh dự đoán test trong thời gian giới hạn, nên không đo được OOF riêng cho từng order mới.
2. **Trọng số `X-FINAL-SUPER-01` (`35/30/15/10/10`) chưa được tối ưu nested OOF toàn phần:** Do các thành phần full-data không có OOF đầy đủ, bộ trọng số được chốt cố định theo phân tích đa dạng và kiểm định thủ công thay vì học tự động bằng CV lồng nhau.
3. **Giới hạn tài nguyên GPU:** `X-444` (DistilGPT2) mới kịp huấn luyện 2/5 fold (`8008.0`, `8008.1`) và kiến trúc lớn hơn `X-445` (GPT-2 medium) chưa kịp chạy vì giới hạn GPU T4 trên Colab.
4. **Chi phí suy luận cao:** Các mô hình LLM sinh câu đòi hỏi thời gian huấn luyện và suy luận lớn hơn nhiều so với GBDT (2–4,5 giờ/order trên T4), khó triển khai trực tiếp trong hệ thống thời gian thực nếu không chưng cất (distillation).

### 5.3 Bài học rút ra
1. **Hiểu cơ chế sinh dữ liệu quyết định lựa chọn mô hình:** Nhận ra dữ liệu Playground Series được sinh từ mô hình sinh đã mở ra hướng Generative Tabular LLM — bước nhảy lớn nhất toàn dự án.
2. **Đa dạng họ mô hình quan trọng hơn tinh chỉnh siêu tham số đơn lẻ:** Thêm 1 kiến trúc khác bản chất (GPT-2, DistilGPT2) mang lại cải thiện Private lớn hơn nhiều lần so với tối ưu siêu tham số trên cùng một họ GBDT.
3. **Quy trình CV sạch là tấm khiên tốt nhất trước Private Shakeup:** Kiên quyết không chạy theo Public LB và loại bỏ nguồn nghi dính nhãn giúp tránh hoàn toàn bẫy overfitting của >350 đội.
4. **Kiểm tra tương quan & tránh cộng lặp khi ensemble:** Luôn đo ma trận tương quan hạng và tách prediction thô trước khi trộn để mỗi slot nộp bài và mỗi trọng số đều đóng góp thông tin mới.

---

## 7. Biểu đồ gợi ý & Tài liệu tham khảo chuẩn

### Biểu đồ nên vẽ trong báo cáo (4 hình chính, khớp phong cách mẫu UIT)
1. **Hình 1 (Chương 2):** Biểu đồ phân bố nhãn `attrition` (`Yes 17.79%` vs `No 82.21%`) và quy mô tập train (`699.689`) / test (`299.867`) / gốc (`5.000`).
2. **Hình 2 (Chương 3):** Sơ đồ kiến trúc 3 tầng của `X-FINAL-SUPER-01` (Kho 105 model → 2 Stacker + 3 nhánh LLM thô → Probit Rank Blending).
3. **Hình 3 (Chương 4):** Biểu đồ đường song song **Public LB vs Private LB** xuyên suốt lộ trình `v1 → v8` (`S-02` → `S-46`), làm nổi bật 2 bước nhảy lớn (khi thêm Generative LLM ở `v4` và chốt `X-FINAL-SUPER-01` ở `v8`) cùng độ lệch nhỏ `-0.00003`.
4. **Hình 4 (Chương 4):** Biểu đồ cột so sánh đối chứng các họ LLM (`Pythia-70m 0.829104` bị loại vs `DistilGPT2 0.83713` vs `GPT-2 Small`) và/hoặc heatmap tương quan Spearman (`0.9995–0.9999`).

### Tài liệu tham khảo gợi ý
1. Kaggle Playground Series — Season 6, Episode 12: *Predicting Employee Attrition*, Kaggle, 2026.
2. Ke, G., et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017.
3. Chen, T., & Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. KDD, 2016.
4. Prokhorenkova, L., et al. *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS, 2018.
5. Radford, A., et al. *Language Models are Unsupervised Multitask Learners (GPT-2)*. OpenAI, 2019.
6. Sanh, V., et al. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS Workshop, 2019.
7. Borisov, V., et al. *Language Models are Realistic Tabular Data Generators (GReaT)*. ICLR, 2023.
8. Hanley, J. A., & McNeil, B. J. *The meaning and use of the area under a receiver operating characteristic (ROC) curve*. Radiology, 1982.
