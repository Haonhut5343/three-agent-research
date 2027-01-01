---
id: REPORT-HANDOFF
author: Antigravity (coordinator G)
date: 2027-01-01
status: completed
summary: Tài liệu bàn giao đầy đủ, đã qua kiểm định học thuật (hoàn thiện toàn bộ P0/P1/P2: 27 đặc trưng & EDA định lượng, kiến trúc X-602 và P-11 own, bằng chứng Kaggle API, minh bạch nguồn public & HR gốc, công thức GPT-2 khớp mã nguồn, ngân sách 12 trang) để chatbot viết báo cáo đồ án UIT.
---
# Handoff Viết Báo Cáo Đồ Án — Kaggle Playground Series S6E12

## 1. Chỉ dẫn cho Chatbot, Ngân sách 12 trang & Quy tắc Trung thực Học thuật

### 1.1 Mục tiêu & Ngân sách 12 trang (khớp mẫu `Mẫu_báo_cáo_đồ_án.pdf` — UIT)
Viết báo cáo đồ án môn học *Lập trình Python cho Máy học* (Khoa Khoa học Máy tính, Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM) với ngân sách **12 trang** (tính cả trang bìa và tài liệu tham khảo):

| Mục | Số trang đề xuất | Trọng tâm trình bày |
|---|---:|---|
| Trang bìa và `Abstract` | 1 | Tóm tắt bài toán, phương pháp chính (`Track Own` + `Track Public` + Generative LLM đa thứ tự cột) và kết quả (`S-46`: Public `0.83901`, Private `0.83898`) |
| `1. Giới thiệu` | 1 | Bối cảnh bài toán Employee Attrition, đặc thù dữ liệu tổng hợp Playground Series và mục tiêu nghiên cứu |
| `2. Phát biểu bài toán và phân tích dữ liệu (EDA)` | 2 | Định nghĩa bài toán, độ đo ROC AUC, quy trình 5-Fold Stratified CV chống rò rỉ, bảng 27 đặc trưng và kết quả EDA định lượng (Mục 2.3) |
| `3. Phương pháp và Lộ trình` | 4 | Lộ trình tiến hóa `v1 → v8`, kiến trúc `P-11 own` & `X-602` (Smooth Pairwise AUC), cơ chế Generative Tabular GPT-2/DistilGPT2, minh bạch nguồn public & dữ liệu HR gốc, thiết kế `X-FINAL-SUPER-01` |
| `4. Kết quả thực nghiệm` | 2 | Chọn **8–12 bài nộp tiêu biểu** trong báo cáo chính (tra cứu từ bảng 36 bài ở Mục 6), tách rõ **Own** vs **Public-assisted**, phân tích diễn biến Public/Private LB và bối cảnh bảng xếp hạng |
| `5. Kết luận` | 1 | 5.1 Ưu điểm, 5.2 Hạn chế và sai sót trung thực, 5.3 Bài học rút ra |
| `Tài liệu tham khảo` | 1 | Các nguồn trực tiếp khớp phương pháp (Mục 8) |
| **Tổng** | **12** | |

### 1.2 Quy tắc bổ sung về trung thực học thuật (BẮT BUỘC TUÂN THỦ)
- Khi thiếu thông tin, ghi **`[CẦN NHÓM BỔ SUNG]`**. Tuyệt đối không tự tạo số liệu, kết quả EDA, siêu tham số, thời gian huấn luyện hoặc kết quả kiểm định thống kê.
- Chỉ dùng các con số, tên mô hình, kết quả OOF / Public / Private có trong tài liệu này. Không đưa mô hình ngoài luồng chính (`AG-LLM-10000W`) vào báo cáo.
- Phân biệt rõ **kết quả thực nghiệm**, **giả thuyết giải thích** và **nhận định của nhóm**.
- Không khẳng định quan hệ nhân quả khi chỉ có tương quan.
- Không khẳng định cải thiện có ý nghĩa thống kê nếu chưa thực hiện kiểm định tương ứng (chưa có nhãn Private nên không có khoảng tin cậy cho chênh lệch Private LB).
- Không suy diễn nguyên nhân tụt hạng của các đội khác trên Private Leaderboard.
- Phân biệt rõ mô hình **nhóm tự huấn luyện (Track Own)** với các mô hình **sử dụng nguồn prediction công khai (Track Public / Public-assisted)**.
- Không tự nội suy các ô còn thiếu trong ma trận tương quan (chỉ dùng đúng 4 cặp đã đo; không vẽ heatmap đầy đủ).
- Không gán OOF của một submission cho submission khác.
- Phân biệt rõ 4 loại đánh giá: **Full 5-fold OOF**, **Partial OOF (2–4 fold)**, **Full-data (`fold 9`, không có OOF độc lập)** và **Ensemble chứa thành phần thiếu OOF**.
- Không tuyên bố trọng số ensemble (`35/30/15/10/10`) là tối ưu toàn cục vì chưa có thí nghiệm tối ưu hóa bằng nested CV toàn phần.
- Chỉ tạo biểu đồ từ dữ liệu thực tế được cung cấp.
- Kiểm tra lại mọi số liệu giữa `Abstract`, bảng thực nghiệm, phần phân tích và kết luận trước khi xuất báo cáo.

### 1.3 Các trường để trống cho nhóm tự điền
- `[TÊN NHÓM]`, `[DANH SÁCH THÀNH VIÊN + MSSV]`, `[EMAIL]`, `[GVHD]`
- `[HẠNG PRIVATE CHÍNH THỨC / 3525]` (kiểm tra trực tiếp trên trang Leaderboard tài khoản `mytivi268`)

---

## 2. Phát biểu Bài toán, Kiểm toán Dữ liệu & EDA Định lượng (Chương 1 & Chương 2)

### 2.1 Định nghĩa bài toán & Độ đo đánh giá
- **Cuộc thi:** Kaggle Playground Series S6E12 — *Predicting Employee Attrition* (`https://www.kaggle.com/competitions/playground-series-s6e12`).
- **Bài toán:** Phân loại nhị phân dự đoán điểm xếp hạng nguy cơ nhân viên nghỉ việc $y \in \{\text{No}=0, \text{Yes}=1\}$ từ $27$ đặc trưng đầu vào.
- **Độ đo đánh giá:** **ROC AUC** (Area Under the Receiver Operating Characteristic Curve).
  - **Tính chất toán học:** ROC AUC **bất biến với mọi phép biến đổi đơn điệu tăng nghiêm ngặt** (strictly increasing monotonic transformation) trên đầu ra (tránh phép biến đổi tạo thêm các giá trị đồng hạng). Độ đo chỉ phụ thuộc thứ tự xếp hạng giữa các cặp mẫu dương và âm.
- **Quy trình đánh giá chéo cố định (Cross-Validation & Anti-Leakage):**
  - `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (`scikit-learn==1.6.1`), cố định xuyên suốt dự án (SHA-256 chia fold: `6902f8a82c9da24ebd4280823384630cc2c9f31e99bdf0014affd8b3fc1c7e67`).
  - Mọi phép biến đổi phụ thuộc nhãn (Target Encoding, Pair TE, chọn siêu tham số, early stopping, stacking) đều fit hoàn toàn bên trong 4 fold train, không sử dụng nhãn của fold validation.

### 2.2 Kiểm toán dữ liệu & Danh sách đầy đủ 27 đặc trưng (Nguồn: `CLAUDE/experiments/C-001/audit-output.json` và kiểm tra trực tiếp `train.csv`)
- **Quy mô:** `train.csv` gồm **`699.689`** dòng × `29` cột (`id`, `27` đặc trưng, `attrition`); `test.csv` gồm **`299.867`** dòng × `28` cột (Public LB ~20% test, Private LB ~80% test).
- **Phân bố nhãn:** `No = 575.202` (**`82.2082%`**), `Yes = 124.487` (**`17.7918%`**) → mất cân bằng nhẹ.
- **Chất lượng dữ liệu đã xác minh:**
  - Số đặc trưng theo kiểu dữ liệu: **`20`** đặc trưng dạng số (`9` `int64`, `11` `float64`), **`6`** đặc trưng dạng `object`, **`1`** đặc trưng `bool` (`uses_ai_tools_at_work`).
  - Giá trị thiếu (`missing`): **`0`** trong train và **`0`** trong test.
  - Trùng `id`: **`0`** trong train, **`0`** trong test; giao `id` giữa train và test: **`0`**.
  - Trùng nội dung đặc trưng (27 cột, loại `id` và `attrition`): **`0`** dòng trùng trong toàn bộ `699.689` dòng train.
  - **Hiện tượng số thập phân 1 chữ số ("staircase"):** `8` cột thực (`years_at_company`, `years_since_promotion`, `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `last_review_score`, `perceived_ai_job_risk`) chỉ có `65–182` giá trị duy nhất, trong đó `9.99%–23.56%` rơi đúng số nguyên. Phát hiện này trực tiếp gợi mở kỹ thuật tách số thành 2 token (phần nguyên + phần thập phân) ở mô hình sinh `X-63`.
  - **Giá trị chưa xuất hiện trong train (`unseen_test_rows`):** chỉ xuất hiện ở `5` cột số liên tục (`monthly_income`: 293 dòng, `overtime_hours_per_week`: 14, `total_working_years`: 6, `last_review_score`: 3, `salary_hike_pct`: 1); tất cả `6` cột phân loại có `0` giá trị lạ trong test.

| Nhóm đặc trưng | Tên cột (27 đặc trưng) | Kiểu dữ liệu | Số giá trị duy nhất (train) |
|---|---|---|---|
| **Nhân khẩu học (4)** | `age`, `gender`, `marital_status`, `education_level` | `int64`, `object` ×3 | `44`, `4`, `3`, `4` |
| **Vị trí công việc (4)** | `job_level`, `department`, `job_role`, `work_mode` | `int64`, `object` ×3 | `5`, `8`, `25`, `3` |
| **Thu nhập & Đãi ngộ (3)** | `monthly_income`, `stock_option_level`, `salary_hike_pct` | `int64` ×2, `float64` | `5446`, `4`, `218` |
| **Kinh nghiệm (4)** | `years_at_company`, `total_working_years`, `years_since_promotion`, `num_prior_companies` | `float64` ×3, `int64` | `182`, `285`, `112`, `9` |
| **Điều kiện làm việc (4)** | `commute_minutes`, `overtime_hours_per_week`, `business_travel_days_per_year`, `training_hours` | `int64` ×3, `float64` | `72`, `320`, `39`, `50` |
| **Tâm lý & Môi trường (4)** | `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score` | `float64` ×4 | `91`, `91`, `91`, `90` |
| **Hiệu suất (2)** | `performance_rating`, `last_review_score` | `int64`, `float64` | `4`, `65` |
| **Công nghệ AI (2)** | `perceived_ai_job_risk`, `uses_ai_tools_at_work` | `float64`, `bool` | `91`, `2` |

### 2.3 Kết quả EDA Định lượng (đo trực tiếp trên toàn bộ `699.689` dòng `train.csv`)

#### (a) Tương quan điểm-nhị phân (Point-biserial correlation `r`) giữa các đặc trưng số/boolean và nhãn `attrition`
*(Lưu ý: chỉ phản ánh mức độ liên hệ tuyến tính đơn biến, không khẳng định quan hệ nhân quả hay tầm quan trọng phi tuyến đa biến.)*

| Thứ hạng | Đặc trưng | Tương quan `r` | Trung bình (`mean`) | Độ lệch chuẩn (`std`) |
|---:|---|---:|---:|---:|
| 1 | `engagement_score` | **`-0.3790`** | `6.59` | `1.30` |
| 2 | `burnout_score` | **`+0.3773`** | `3.87` | `1.36` |
| 3 | `manager_support_score` | **`-0.2905`** | `6.71` | `1.61` |
| 4 | `work_life_balance_score` | **`-0.2502`** | `6.28` | `1.04` |
| 5 | `overtime_hours_per_week` | **`+0.2405`** | `6.10` | `3.55` |
| 6 | `performance_rating` | `-0.1896` | `3.62` | `0.56` |
| 7 | `salary_hike_pct` | `-0.1688` | `11.79` | `2.78` |
| 8 | `years_since_promotion` | `+0.1219` | `1.67` | `1.29` |
| 9 | `perceived_ai_job_risk` | `+0.1058` | `4.91` | `1.67` |
| 10 | `commute_minutes` | `+0.1020` | `31.52` | `17.17` |
| 11 | `last_review_score` | `-0.0894` | `8.43` | `0.97` |
| 12 | `monthly_income` | `-0.0538` | `6798.91` | `2230.34` |
| 13–21 | Các biến còn lại (`job_level` `-0.0528`, `years_at_company` `-0.0419`, `num_prior_companies` `+0.0343`, `age` `-0.0333`, `total_working_years` `-0.0314`, `training_hours` `+0.0170`, `stock_option_level` `-0.0144`, `business_travel_days_per_year` `+0.0105`, `uses_ai_tools_at_work` `-0.0021`) | `\|r\| < 0.055` | — | — |

#### (b) Tỷ lệ nghỉ việc (`attrition = Yes`) theo các khoảng giá trị thực tế
*(Mã tái lập và số liệu nguyên gốc: [eda_report.py](eda_report.py) và [eda_report_results.json](eda_report_results.json); quy ước nửa mở `[a, b)` cho mọi khoảng hữu hạn, độ lệch chuẩn tổng thể `ddof=0`, mã hóa `Yes=1, No=0`.)*
- **Theo `burnout_score`:** `< 3.0`: `2.96%` (`n=176.741`, `25.26%`) | `[3.0, 5.0)`: `14.87%` (`n=377.034`, `53.89%`) | `[5.0, 7.0)`: `41.45%` (`n=135.479`, `19.36%`) | `[7.0, 8.5)`: `66.82%` (`n=9.580`, `1.37%`) | `≥ 8.5`: **`73.33%`** (`n=855`, `0.12%`).
- **Theo `engagement_score`:** `< 3.0`: **`76.60%`** (`n=2.342`, `0.33%`) | `[3.0, 5.0)`: `51.39%` (`n=69.266`, `9.90%`) | `[5.0, 7.0)`: `21.35%` (`n=344.123`, `49.18%`) | `[7.0, 8.5)`: `5.51%` (`n=233.842`, `33.42%`) | `≥ 8.5`: `1.47%` (`n=50.116`, `7.16%`).
- **Theo `overtime_hours_per_week`:** `[0, 2)h`: `5.99%` (`n=50.888`) | `[2, 5)h`: `11.92%` (`n=260.861`) | `[5, 10)h`: `19.37%` (`n=298.344`) | `[10, 15)h`: `33.38%` (`n=73.371`) | `≥ 15h`: **`49.68%`** (`n=16.225`).
- **Theo `work_mode`:** `Onsite`: **`23.79%`** (`n=196.551`, `28.09%`) | `Hybrid`: `17.11%` (`n=360.070`, `51.46%`) | `Remote`: `11.26%` (`n=143.068`, `20.45%`).
- **Theo `monthly_income`:** `< 4.000`: `21.38%` (`n=55.312`) | `[4.000, 7.000)`: `18.90%` (`n=350.975`) | `[7.000, 11.000)`: `16.05%` (`n=259.163`) | `≥ 11.000`: `13.80%` (`n=34.239`).
- **Theo `uses_ai_tools_at_work`:** `False`: `17.89%` (`n=274.390`) | `True`: `17.73%` (`n=425.299`) — chênh lệch đơn biến không đáng kể.

---

## 3. Lộ trình Tiến hóa Mô hình (`v1 → v8` — Chương 3)

### 3.1 Quy ước phân loại các dạng đánh giá OOF trong toàn bộ dự án
Để bảo đảm minh bạch đánh giá, mọi mô hình và bài nộp trong báo cáo được phân loại rõ:
1. **Full 5-fold OOF:** Huấn luyện đủ 5 fold trên split chuẩn `StratifiedKFold(5, seed=42)` và đã ghi nhận điểm OOF tổng hợp trên `699.689` dòng.
2. **Đủ thành phần 5-fold nhưng chưa ghi nhận OOF tổng hợp (`S-40`):** `S-40 = 0.9 P-11 own + 0.1 s9009` có cả hai thành phần đủ 5 fold (xác minh tại `PIPELINE/THU_VIEN_MODEL/X-461.md` và `X-612.md`; cải thiện 5/5 fold với delta `+0.000022`, `lower95 +0.000009` trên `P-11 own`), nhưng tệp kết quả chỉ lưu chênh lệch mà chưa ghi điểm OOF tổng hợp tuyệt đối → giữ dấu `—` (tách riêng khỏi nhóm thiếu thành phần OOF).
3. **Partial OOF (2–4 fold):** Chỉ hoàn thành 2–4 fold (ví dụ `S-16`, `S-17`, `X-444` 2 fold `8008.0–8008.1`, `X-470` order `5005` 3 fold `5005.0–5005.2`) → chỉ đo delta trên các fold giao nhau, không so sánh trực tiếp OOF với các bài 5-fold.
4. **Full-data (`fold 9`, không có OOF độc lập):** `fold 9` là quy ước nội bộ trong mã nguồn để huấn luyện trên 100% `699.689` dòng train (`X-74`, và 4/5 order trong `X-470`: `14014, 4004, 11011, 12012`). Huấn luyện full-data **không tự động gây rò rỉ dữ liệu**, nhưng không có tập validation độc lập để đo OOF cho lần fit đó (`—`).
5. **Ensemble chứa thành phần thiếu OOF:** Bất kỳ tổ hợp nào chứa thành phần full-data hoặc partial OOF (`S-38`, `S-46`, `S-47`, `S-48`, `S-49`) đều không có khả năng tạo Full 5-fold OOF (`—`).

### 3.2 Bảng 8 mốc tiến hóa chính (đã sửa lỗi ghép `S-39` / `S-45` và thống nhất `4/5` order full-data)

| Mốc | Đại diện nộp bài | Track | Thay đổi kiến trúc & Phương pháp chính | Loại OOF | OOF AUC | Public LB | **Private LB** |
|---|---|---|---|---|---:|---:|---:|
| **v1** | `S-02` (`X-01`) | Own | Baseline GBDT 5-Fold (LightGBM, XGBoost, CatBoost) | Full 5-fold | `0.836531` | `0.83803` | `0.83771` |
| **v2** | `S-03` → `S-05` (`V-13`) | Own | Feature engineering (tần suất, OOF Pair TE, GLM-start), 13 mô hình GBDT + Linear + MLP + Ridge stack | Full 5-fold | `0.836802` → `0.837055` | `0.83827` → `0.83859` | `0.83797` → `0.83822` |
| **v3** | `S-06` (`P-02 own`), `S-07` (`P-04`), `S-09` (`P-06`) | Own / Public | Mở 2 nhánh độc lập. Lọc sạch public bank từ `419 → 348` thành phần (loại `S-08` `P-05` có OOF `0.837943` nghi bất thường). So sánh `S-07` → `S-09`: Public `0.83888 → 0.83887`, Private `0.83882 → 0.83884` | Full 5-fold | `0.837095` / `0.837832` / `0.837831` | `0.83865` / `0.83888` / `0.83887` | `0.83827` / `0.83882` / `0.83884` |
| **v4** | `S-10` (`X-63`), `S-14/15` (`P-10`), `S-19` (`P-11 own`) | Own / Public | **Generative Tabular LLM:** Transformer sinh trên token tách phần nguyên/thập phân (`X-63`, `X-64`), sau đó **GPT-2 Small (`X-71`, `X-72`)** fine-tune 2 giai đoạn (HR gốc `5.000` dòng → tập thi). Loại `S-18` (4 fold) | Full 5-fold | `0.837280` (`X-63`) / `0.837714` (`S-19`) | `0.83864` / `0.83896` | `0.83858` / `0.83888` |
| **v5** | `S-21` (`P-513-u4`), `S-22` (`P-530-t-mix-gpt`) | Public-assisted | Stack Track P (`395` thành phần) kết hợp 2 thứ tự cột GPT-2 (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | Full 5-fold | `0.837900` / `0.837883` | `0.83896` / `0.83897` | `0.83895` / `0.83895` |
| **v6** | `S-39` (`X-602-auc-all-half-u6`), `S-45` (`X-602-auc-all-mean`), `S-40` (`X-612-s9009-own-w10`) | Public-assisted / Own | (1) Meta-stacker **Smooth Pairwise AUC** (`X-602`): `S-39` (OOF `0.837900`, Pub `0.83895`, Priv `0.83893`) và `S-45` (OOF `0.837909`, Pub `0.83893`, Priv `0.83890`). (2) GPT-2 thứ tự cột mới `s9009` trên Kaggle TPU (`X-461`, tăng 5/5 fold trên `P-11 own`, delta `+0.000022`, lower95 `+0.000009`) → `S-40` | Full 5-fold (`S-39`, `S-45`) / Đủ 5-fold, chưa ghi OOF tổng hợp (`S-40`) | `0.837900` (`S-39`) / `0.837909` (`S-45`) / `—` (`S-40`) | `0.83895` / `0.83893` / `0.83898` | `0.83893` / `0.83890` / `0.83891` |
| **v7** | `S-47` (`X-470-5orders-own`), `S-48` (`X-470-5orders-public`), `S-49` (`X-444-2fold-own`) | Own / Public-assisted | Mở rộng **5 thứ tự cột GPT-2** trên Colab T4 (`5005` gồm 3 CV fold `5005.0–5005.2`; 4 order `14014, 4004, 11011, 12012` chạy full-data `fold 9`). Sàng lọc kiến trúc LLM mới: **loại Pythia-70m (`X-446`)**, **chọn DistilGPT2 (`X-444`, 2 fold)** | Mixed (full-data / partial OOF) | `—` | `0.83898` / `0.83897` / `0.83897` | `0.83894` / **`0.83896`** / `0.83889` |
| **v8 (Final)** | **`S-46` (`X-FINAL-SUPER-01`)** | Public-assisted | **Super-blend 5 nguồn thô (raw, không cộng lặp `P-11 own`)** bằng Gaussianized Rank (`35/30/15/10/10`) | Mixed (trọng số heuristic cố định) | `—` | **`0.83901`** | **`0.83898`** |

---

## 4. Chi tiết Kỹ thuật: Stackers, Generative LLM & Công thức Toán (Chương 3)

### 4.1 Kiến trúc Stacker 1 — `P-11 own` (30% trọng số final, nguồn: `EXEC/kernels/p11.py`, `EXEC/public/robust.py`, `ANTIGRAVITY/experiments/P-11/p11_result.json`)
- **Tập mô hình cơ sở (37 mô hình do nhóm tự huấn luyện 100%, không dùng nguồn public):**
  - *GBDT & Tree-based (11):* `lgb_raw_b5`, `lgb_te_b5`, `lgb_res_b5`, `xgb_hist_te_b5`, `cb_x10_te_b5`, `x18_cat_from_glm_b5`, `x23_glmstart_nocounts_b5f10`, `x24_xgb_counts_b5`, `x25_glmstart_12pairs_b5f10`, `x26_cat_from_start_b5f10`, `x69_trees_evidence_split_b5`.
  - *Linear / GLM / AODE (4):* `X12_LinTE_b5`, `x27_linear_from_start_b5f10`, `x33_hierarchical_b5`, `x36_aode_glmstart_b5`.
  - *Neural / MLP / TabM / Evidence (10):* `x28_mlp_from_start_b5f10`, `x35_tokens_from_start_b5`, `x38_tabm_ple`, `x50_field_evidence`, `x51_mlp_evidence`, `x53_evidence_poly2`, `x56_mlp_evidence4_b5`, `x60_mlp_evidence2_b5`, `x67_mlp_evidence_split_b5`, `x68_evidence_poly2_split`.
  - *Generative Tabular Transformers tự xây (10):* `x30_gentf`, `x31_gentf_ft`, `x34_gentf_order8`, `x40_gentf_regularised`, `x46_gentf_random`, `x55_gentf_4seeds`, `x57_gentf_delta`, `x61_gentf_fixed_orders`, `x63_gentf_split` (OOF `0.837280`), `x63_gentf_split_s2002` (`X-64`, OOF `0.837305`).
  - *Pretrained GPT-2 Small (2):* `x71_gpt2_fixed_order` (`X-71`, OOF `0.836872`) và `x71_gpt2_fixed_order_s2002` (`X-72`, OOF `0.836872`).
- **Ma trận đầu vào & chuẩn hóa:** Ma trận OOF kích thước **`699.689 × 37`** (tất cả OOF khớp chính xác trên 5 fold chính thức). Mỗi cột được chuyển thành **normal scores trong từng fold** (`--fold-norm`: $z_i = \Phi^{-1}((\text{rank}(p_i) - 0.5)/n_f)$) để loại bỏ sai khác thang đo giữa các họ mô hình.
- **Hàm mất mát & tối ưu hóa:** Hồi quy Logistic có điều chuẩn L2 (Ridge Logistic Regression, không phạt hệ số chặn $b$):
  $$\min_{w, b}\; \frac{1}{N}\sum_{i=1}^{N}\Big[\log(1 + e^{z_i^\top w + b}) - y_i (z_i^\top w + b)\Big] + \frac{\lambda}{2}\|w\|_2^2$$
  Giải trực tiếp bằng phương pháp Newton (tối đa 12 bước, ngưỡng hội tụ $10^{-5}$) với $\lambda = 0.0001$ (`p11_own_0.0001`), đánh giá chéo trên 5 outer folds đạt OOF **`0.837714`**.
- **Dự đoán trên tập test:** Fit mô hình một lần trên toàn bộ ma trận `699.689 × 37` với $\lambda = 0.0001$, nhân với ma trận test `299.867 × 37` (đã chuẩn hóa normal scores) và đưa qua hàm sigmoid.
- **Vai trò định lượng của `X-71` và `X-72`:** Khi thêm `X-71` (GPT-2 thứ tự cột 1) vào 35 mô hình tự huấn luyện (`P-09 own`, OOF `0.837528`), OOF tăng lên `0.837654` (`P-10 own`); thêm tiếp `X-72` (GPT-2 thứ tự cột 2) nâng tiếp lên `0.837714` (`P-11 own`, `S-19`: Public `0.83896`, Private `0.83888`).

### 4.2 Kiến trúc Stacker 2 — `X-602` Smooth Pairwise AUC (35% trọng số final, nguồn: `EXEC/kernels/x602_meta.py`)
- **Động lực:** Các stacker thông thường tối ưu log-loss, trong khi độ đo cuộc thi là ROC AUC (xếp hạng cặp). `X-602` tối ưu trực tiếp một hàm xấp xỉ trơn của Pairwise AUC.
- **Ma trận đầu vào:** Toàn bộ các mô hình tự huấn luyện (`36` cột `OWN` + `X-72` + `X-270`), `348` mô hình public đã lọc sạch và `10` nguồn public bổ sung (`nb`, `g3`, `b21–b22`, `e11–e14`, `hal`, `halg`; `g4` đã có sẵn trong bank), chuẩn hóa normal scores theo từng fold.
- **Khởi tạo trọng số:** Fit một Ridge Logistic stack ($\lambda_{\text{init}} = 0.001$ cho `auc_all`) thu được $w_0$, sau đó chuẩn hóa thang $\tilde{w}_0 = w_0 / \text{std}(Z w_0)$.
- **Hàm mục tiêu Smooth Pairwise AUC:**
  $$\mathcal{L}_{\tau, \lambda}(w) = \frac{1}{|P|\,|N|}\sum_{i \in P}\sum_{j \in N} \log\!\left(1 + \exp\!\left(-\frac{s_i - s_j}{\tau}\right)\right) + \frac{\lambda}{2}\|w - \tilde{w}_0\|_2^2, \quad s = Z w$$
  - **Ý nghĩa tham số:** Temperature $\tau \in \{1.0, 0.4\}$ điều khiển độ sắc của hàm mất mát cặp ($\tau$ nhỏ hơn ép thứ tự xếp hạng mạnh hơn quanh biên $s_i \approx s_j$); hệ số kéo $\lambda \in \{0.01, 0.001\}$ giữ trọng số $w$ không lệch quá xa khởi tạo Ridge $\tilde{w}_0$ để tránh overfit.
  - **Tính toán hiệu quả:** Nhóm xấp xỉ hàm mất mát và gradient bằng cách rời rạc hóa điểm dự đoán trên lưới `4.000` điểm, kết hợp nội suy tuyến tính và phép tích chập nhanh FFT (`scipy.signal.fftconvolve`) nhằm giảm chi phí tính toán trên khoảng `71,6` tỷ cặp mẫu dương – âm (`|P| · |N|`), tối ưu bằng `L-BFGS-B` (`maxiter=40`, `maxcor=15`).
- **Tổng hợp 4 cấu hình & Đánh giá:** Chạy đủ `4` cặp $(\tau, \lambda) \in \{(1.0, 0.01), (1.0, 0.001), (0.4, 0.01), (0.4, 0.001)\}$ trên 5 outer folds (và fit full-data cho test), chuẩn hóa normal scores từng cấu hình rồi lấy trung bình (`X-602-auc-all-mean`, `S-45`, OOF **`0.837909`**, Public `0.83893`, Private `0.83890`). Phiên bản `S-39` (`X-602-auc-all-half-u6`) lấy trung bình `0.5 X-602-auc-all-mean + 0.5 P-513-u6` (OOF `0.837900`, Public `0.83895`, Private `0.83893`).

### 4.3 Cơ chế Generative Tabular Classifier bằng GPT-2 / DistilGPT2 (khớp mã nguồn `EXEC/models/x431.py`, `x71.py`)
- **Biểu diễn dạng chuỗi:** Mỗi dòng dữ liệu được mã hóa thành chuỗi token bắt đầu bằng nhãn (`Yes` hoặc `No`), theo sau là các cặp `[Tên cột] [Giá trị]` theo một hoán vị cột cố định xác định bởi `order_seed`. Mỗi tên cột được cấp 1 token riêng; giá trị dùng tokenizer của GPT-2.
- **Huấn luyện 2 giai đoạn:**
  - *Giai đoạn 1 (`18.720` bước, 60 epoch, `lr = 5e-5`, batch `16`):* Fine-tune trên `5.000` dòng tập HR gốc (`employee_attrition_hr_2026.csv`, xáo trộn cột) để học phân phối sinh gốc.
  - *Giai đoạn 2 (`43.730` bước/fold hoặc `54.660` bước full-data, 5 epoch, `lr = 7e-5`, batch `64`):* Fine-tune trên dữ liệu cuộc thi với `torch.compile`, `SDPA` và `GELU` tanh.
- **Công thức suy luận Bayes (khớp chính xác `EXEC/models/x431.py`):**
  $$s(x) = \log P_\theta(x \mid y=1) - \log P_\theta(x \mid y=0) + \log\frac{\pi}{1 - \pi}, \qquad \hat{p}(y=1 \mid x) = \frac{1}{1 + e^{-s(x)}}$$
  Trong đó $\pi$ là tỷ lệ mẫu dương tính trên tập huấn luyện tương ứng (cộng thêm log prior odds theo định lý Bayes).
- **Lý do dùng nhiều thứ tự cột (Multi-column-order):** Vì Transformer nhân quả (causal) phân rã phân phối theo chiều trái sang phải $P(x_1, \dots, x_d \mid y) = \prod_t P(x_{\pi(t)} \mid x_{\pi(<t)}, y)$, thay đổi hoán vị $\pi$ tạo ra các góc nhìn phụ thuộc có điều kiện khác nhau, giảm phương sai khi trung bình.
- **Sàng lọc kiến trúc LLM mới (`X-446` vs `X-444`):**
  - `X-446` (Pythia-70m, fold 0): AUC `0.829104`, ghép vào `P-11 own` làm giảm `-0.000062` → **loại ngay sau 1 fold**.
  - `X-444` (DistilGPT2, 6 tầng, tốc độ nhanh gấp ~2 lần GPT-2 Small): fold 0 AUC `0.836981` (`+0.000029` own / `+0.000015` public), fold 1 AUC `0.837282` (`+0.000018` own / `+0.000006` public), trung bình 2 fold `+0.0000235` → **PASS toàn bộ tiêu chí kiểm định**.

### 4.4 Công thức `X-FINAL-SUPER-01` (`S-46`), Bản chất Trọng số Heuristic & Điểm Xếp hạng
Mỗi thành phần thô (raw `.npz`, không cộng lặp `P-11 own`) được chuyển về chuẩn tắc bằng biến đổi Probit (Gaussianized Rank):
$$z_k = \Phi^{-1}\!\left(\frac{\text{rank}(p_k) - 0.5}{N}\right), \quad N = 299.867$$
Tổ hợp tuyến tính 5 nguồn:
$$s = 0.35\, z_{\text{X-602}} + 0.30\, z_{\text{P-11 own}} + 0.15\, z_{\text{X-470 raw (5 orders)}} + 0.10\, z_{\text{s9009 raw (5 folds)}} + 0.10\, z_{\text{X-444 raw (2 folds)}}$$
Đưa về miền $(0, 1)$ bằng $\hat{p} = \Phi(s / \sigma_s)$.
- **Phân biệt điểm xếp hạng và xác suất hiệu chỉnh:** Đầu ra $\hat{p} = \Phi(s / \sigma_s)$ được dùng làm **điểm dự đoán phục vụ xếp hạng theo ROC AUC**, không đảm bảo là xác suất nghỉ việc đã hiệu chỉnh tốt. Nhóm chưa đánh giá độ hiệu chỉnh xác suất bằng Brier Score, Log Loss hay calibration curve.
- **Bản chất trọng số `35/30/15/10/10` (Heuristic, chưa tối ưu toàn cục):** Bộ trọng số được lựa chọn thủ công dựa trên kết quả OOF khả dụng, mức độ tương quan giữa các nguồn dự đoán và mục tiêu đa dạng hóa kiến trúc (`X-602` 35% đại diện stacker nguồn kết hợp; `P-11 own` 30% đại diện nguồn nhóm tự xây; `X-470` 15% bổ sung 5 thứ tự GPT-2; `s9009` 10% bổ sung thứ tự GPT-2 trên TPU; `X-444` 10% bổ sung kiến trúc DistilGPT2). Do một số thành phần chỉ có dự đoán full-data hoặc OOF không đầy đủ, nhóm chưa thể thực hiện tối ưu trọng số bằng nested CV toàn phần; cấu hình này là **lựa chọn heuristic, chưa có bằng chứng về tính tối ưu toàn cục**. Ngoài ra, việc dùng prediction raw tránh cộng lặp trực tiếp `P-11 own`, nhưng 5 nguồn **không hoàn toàn độc lập** vì `X-602` và `P-11 own` vẫn dùng chung tập mô hình cơ sở của nhóm.

### 4.5 Tương quan hạng Spearman đo thực nghiệm (trên `299.867` dòng test, 4 cặp đã đo)
- `X-602-auc-all-mean` vs `X-605-mean-public`: **`0.9999`** (trùng lặp rất cao → loại `X-605` khỏi Top-5, nhường slot cho `X-FINAL-SUPER-01`).
- `X-612-x431s9009-own-w10` (`S-40`) vs `X-602-auc-all-mean`: **`0.9995`**.
- `X-470-4orders-own` vs `X-602-auc-all-mean`: **`0.9995`**.
- `X-470-4orders-public` vs `S-40`: **`0.9997`**.
- **Diễn giải chặt chẽ:** Cả `0.9995` và `0.9999` đều là mức tương quan rất cao. Trong nhóm ứng viên được khảo sát, cặp có tương quan Spearman thấp hơn được ưu tiên xem xét nhằm tăng tính đa dạng cho ensemble; mức độ cải thiện thực tế cần được xác nhận thông qua đánh giá trên dữ liệu độc lập hoặc thí nghiệm loại bỏ từng thành phần (ablation). *(Không có ma trận tương quan đầy đủ → không yêu cầu vẽ heatmap.)*

### 4.6 Vai trò của Python, Các thư viện & Mã nguồn tiêu biểu (ưu tiên cho môn *Lập trình Python cho Máy học*)
*(Lưu ý chống quá tải 12 trang: Không cố nhồi toàn bộ chi tiết 105 mô hình vào 12 trang. Hãy ưu tiên làm nổi bật năng lực tổ chức pipeline và lập trình Python của nhóm, trình bày 1–2 đoạn mã ngắn lấy trực tiếp từ mã nguồn dưới đây.)*

| Thư viện Python | Vai trò thực tế trong dự án |
|---|---|
| `pandas` | Đọc/ghi `train.csv`, `test.csv`, canh chỉnh `id` OOF/test |
| `numpy` | Tính toán ma trận `699.689 × k` (`float32`), chuẩn hóa và ghép dự đoán |
| `scikit-learn` | Chia fold `StratifiedKFold(5, shuffle=True, random_state=42)`, tính ROC AUC |
| `lightgbm`, `xgboost`, `catboost` | Huấn luyện các họ mô hình cây GBDT (nhánh `Track Own`) |
| `torch` (PyTorch) | Huấn luyện mạng neural bảng, Generative Transformer (`X-63`), GPT-2 / DistilGPT2 (`torch.compile`, `SDPA`) |
| `scipy` | Biến đổi Probit (`scipy.special.ndtri`, `scipy.stats.rankdata`), tích chập `fftconvolve`, tối ưu `L-BFGS-B` |
| `jax` | Huấn luyện GPT-2 đa thứ tự cột trên Kaggle TPU (`X-461` / `s9009`) |
| `matplotlib` / `seaborn` | Vẽ biểu đồ trực quan hóa khi trình bày báo cáo |

**Đoạn mã 1 — Chuẩn hóa Probit (Gaussianized Rank) theo từng fold (trích từ `EXEC/kernels/x602_meta.py`):**
```python
from scipy.special import ndtri
from scipy.stats import rankdata

def z_probit(p):
    return ndtri((rankdata(p) - 0.5) / len(p))

def norm_by_fold(oof_pred, fold_indices):
    out = np.empty(len(oof_pred))
    for idx in fold_indices:
        out[idx] = z_probit(oof_pred[idx])
    return out
```

**Đoạn mã 2 — Kiểm tra chống rò rỉ và chia 5-Fold Stratified CV cố định (trích từ `EXEC/public/bank.py`):**
```python
from sklearn.model_selection import StratifiedKFold

fold = np.empty(len(y), dtype=int)
for f, (_, val_idx) in enumerate(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(y, y)
):
    fold[val_idx] = f
```

---

## 5. Minh bạch Nguồn Dữ liệu Công khai & Nguồn HR Gốc (Trung thực Học thuật)

### 5.1 Minh bạch Public Bank (`419 → 348`, nguồn: `ANTIGRAVITY/experiments/P-01/sources.json`, `EXEC/public/bank.py`)
- **Phạm vi đóng góp của nhóm:** Dự án tách bạch hoàn toàn **Track Own** (chỉ gồm các mô hình nhóm tự code và huấn luyện từ đầu, đỉnh Private **`0.83894`** ở `S-47`) và **Track Public / Public-assisted** (kết hợp mô hình của nhóm với các dự đoán đơn lẻ công khai có giấy phép mở trên Kaggle, đỉnh Private **`0.83898`** ở `S-46`).
- **Nguồn & Giấy phép đã kiểm toán (`419` thành phần đơn lẻ ban đầu):**
  - Tổng hợp từ `9` dataset công khai chính trên Kaggle (ví dụ: `dariushafshar/s6e12-oof-super-bank`, `vedant26s/s6e12-gpt2-fixed-order-oof`, `next2060/s6e12-oof-judge`, `superduperspacezebra/s6e12-giraffe-pure-oof-bank`, `noir1112/s6e12-attrition-oof-and-test-prediction-bank`, v.v.).
  - Phân bố giấy phép của `419` file được chấp nhận ở `P-01`: `CC0-1.0` (`274`), `Apache 2.0` (`108`), `CC BY 4.0` (`34`), `MIT` (`3`). Toàn bộ `6` dataset có giấy phép `other` hoặc `unknown` đều bị loại trước khi đưa vào bank; `18` file là blend/stack sẵn cũng bị loại (`P-01` chỉ nhận single model có `0.80 < AUC ≤ 0.8374` và không trùng lặp với tương quan `> 0.99995`).
- **Tiêu chí lọc `419 → 348` (loại `71` thành phần qua biểu thức `^amanatar|^subodhdahal|^next2060judge|fo10|fieldllr|10f|hierboost|hierglm`):**
  - Do các file public OOF có thể dùng chia fold khác với 5-fold chuẩn của nhóm (như `10f` / 10-fold) hoặc có dấu hiệu bất thường khi kiểm tra tỷ lệ độ lệch `test_sd / oof_sd` trong `EXEC/public/robust.py`, nhóm đã loại toàn bộ `71` thành phần thuộc các nhóm nghi ngờ **khác chia fold hoặc nghi mang thông tin nhãn** (lưu ý: không khẳng định toàn bộ 71 thành phần đều bị rò rỉ dữ liệu).

### 5.2 Nguồn dữ liệu HR gốc (`employee_attrition_hr_2026.csv`)
- **Nguồn & Giấy phép:** Bộ dữ liệu gốc `uditjain13/employee-attrition-and-hr-analytics-2026` trên Kaggle (`5.000` dòng, giấy phép **`CC0`**, được trích dẫn trong `EXEC/models/x71.py` và `EXEC/colab_run.py`).
- **Thời điểm bắt đầu sử dụng & Ghi chú nhất quán tài liệu:** Dữ liệu gốc bắt đầu được sử dụng từ quyết định **`D-034` (2026-12-26)** cho Giai đoạn 1 huấn luyện các mô hình GPT-2 / DistilGPT2 (`X-71`, `X-72`, `X-461`, `X-470`, `X-444`). Trong kho mã nguồn, tệp `SHARED/protocol.json` (khởi tạo ban đầu) chưa được cập nhật lại dòng ghi chú về external data sau khi `D-034` có hiệu lực — cần nêu minh bạch chi tiết này nếu có phần đối chiếu giao thức.

---

## 6. Bảng Dữ liệu Đầy đủ 36 Bài nộp & Bối cảnh Bảng xếp hạng (Chương 4)

*(Nguồn xác minh độc lập: [KAGGLE_EVIDENCE.md](KAGGLE_EVIDENCE.md) và 3 tệp xuất gốc [evidence/submissions.csv](evidence/submissions.csv), [evidence/public_leaderboard.csv](evidence/public_leaderboard.csv), [evidence/private_top20.csv](evidence/private_top20.csv) trích xuất từ Kaggle API ngày `2027-01-01T05:30Z`. Trong báo cáo chính 12 trang, chọn đúng **12 bài nộp tiêu biểu**: `S-02` Baseline, `S-05` Feature engineering, `S-06` Own stacking, `S-07` Public bank ban đầu, `S-09` Public bank sau lọc, `S-10` Generative Transformer, `S-19` GPT-2 Own stacking, `S-22` GPT-2 kết hợp Public, `S-45` Smooth Pairwise AUC, `S-47` GPT-2 đa thứ tự Own, `S-48` GPT-2 đa thứ tự Public, `S-46` Final ensemble — `S-39` giải thích trong phần phương pháp `X-602`; giữ toàn bộ 36 bài bên dưới làm nguồn tra cứu.)*

| STT | Mã | Ngày (UTC) | Nhánh | Mô tả ngắn | OOF AUC | Public LB | **Private LB** | Priv − Pub |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | `S-02` | 2026-12-24 | Own | `X-01` tree baseline blend | `0.836531` | `0.83803` | `0.83771` | `-0.00032` |
| 2 | `S-03` | 2026-12-24 | Own | `V-02` 7-model equal blend | `0.836802` | `0.83827` | `0.83797` | `-0.00030` |
| 3 | `S-04` | 2026-12-25 | Own | `V-10` 13-model bagged blend | `0.836966` | `0.83838` | `0.83810` | `-0.00028` |
| 4 | `S-05` | 2026-12-25 | Own | `V-13` ridge stack 13 models + generative | `0.837055` | `0.83859` | `0.83822` | `-0.00037` |
| 5 | `S-06` | 2026-12-25 | Own | `P-02 own` 19 own models, nested ridge stack | `0.837095` | `0.83865` | `0.83827` | `-0.00038` |
| 6 | `S-07` | 2026-12-25 | Public-assisted | `P-04` own 21 + public 419, ridge 0.003 | `0.837832` | `0.83888` | `0.83882` | `-0.00006` |
| 7 | `S-09` | 2026-12-26 | Public-assisted | `P-06` own 30 + cleaned public 348, ridge 0.001 | `0.837831` | `0.83887` | `0.83884` | `-0.00003` |
| 8 | `S-10` | 2026-12-26 | Own | `X-63` alone (generative transformer, 4 nets) | `0.837280` | `0.83864` | `0.83858` | `-0.00006` |
| 9 | `S-11` | 2026-12-26 | Own | `P-07 own` 31 own models + `X-63` | `0.837493` | `0.83881` | `0.83867` | `-0.00014` |
| 10 | `S-12` | 2026-12-26 | Own | `P-09 own` 35 own models + `X-63`, `X-64` | `0.837528` | `0.83882` | `0.83870` | `-0.00012` |
| 11 | `S-13` | 2026-12-26 | Own | `X-74` (`X-63` full-data `fold 9`, 12 nets) | `—` | `0.83864` | `0.83861` | `-0.00003` |
| 12 | `S-14` | 2026-12-27 | Public-assisted | `P-10` own + `X-71` (GPT-2) + cleaned public | `0.837861` | `0.83892` | `0.83886` | `-0.00006` |
| 13 | `S-15` | 2026-12-27 | Own | `P-10 own` own models + `X-71` (GPT-2) | `0.837654` | `0.83891` | `0.83879` | `-0.00012` |
| 14 | `S-16` | 2026-12-27 | Own | `M3` generative only (`X-63/64/71/72`, 3 folds) | `0.837811`* | `0.83891` | `0.83884` | `-0.00007` |
| 15 | `S-17` | 2026-12-27 | Public-assisted | `M2` `0.9 P-10 + 0.1 X-72` (4 folds) | `0.838114`* | `0.83895` | `0.83891` | `-0.00004` |
| 16 | `S-19` | 2026-12-27 | Own | `P-11 own` (`P-10 own + X-72` 5 folds, ridge `1e-4`) | `0.837714` | `0.83896` | `0.83888` | `-0.00008` |
| 17 | `S-20` | 2026-12-28 | Public-assisted | `P-11 all` (`P-10 + X-72` 5 folds + public) | `0.837879` | `0.83894` | `0.83890` | `-0.00004` |
| 18 | `S-21` | 2026-12-28 | Public-assisted | `P-530-P-513-u4` (Track P 395 members, GEN7) | `0.837900` | `0.83896` | `0.83895` | `-0.00001` |
| 19 | `S-22` | 2026-12-28 | Public-assisted | `P-530-t-mix-gpt` (`0.8 P-513-u6 + 0.1 X-71 + 0.1 X-72`) | `0.837883` | `0.83897` | `0.83895` | `-0.00002` |
| 20 | `S-23` | 2026-12-28 | Public-assisted | `P-531-p-to-nets` (`0.88 P-513-u6 + 0.12` 3 nets) | `0.837876` | `0.83896` | `0.83892` | `-0.00004` |
| 21 | `S-27` | 2026-12-28 | Own | `P-530-o-sub-1` (own subset stack) | `0.837716` | `0.83892` | `0.83888` | `-0.00004` |
| 22 | `S-38` | 2026-12-29 | Own | `X-550 own_a` (`0.9 P-11 own + 0.1` GPT-2 `5005` 2f) | `—` | `0.83894` | `0.83890` | `-0.00004` |
| 23 | `S-24` | 2026-12-29 | Public-assisted | `P-531-p-to-halnet` (`0.84 P-513-u6 + 0.16` HALNet) | `0.837873` | `0.83895` | `0.83892` | `-0.00003` |
| 24 | `S-28` | 2026-12-29 | Own | `P-530-o-mix-half` (`0.5 own + 0.5 X-290`) | `0.837716` | `0.83894` | `0.83887` | `-0.00007` |
| 25 | `S-25` | 2026-12-29 | Public-assisted | `P-531-p-to-gtfbig` (`0.84 P-513-u6 + 0.16` gtf) | `0.837870` | `0.83894` | `0.83892` | `-0.00002` |
| 26 | `S-26` | 2026-12-29 | Public-assisted | `P-530-t-authorsB` (Track P, half public by author) | `0.837863` | `0.83894` | `0.83893` | `-0.00001` |
| 27 | `S-39` | 2026-12-30 | Public-assisted | `X-602-auc-all-half-u6` (Smooth-AUC + `P-513-u6`) | `0.837900` | `0.83895` | `0.83893` | `-0.00002` |
| 28 | `S-40` | 2026-12-30 | Own | `X-612-x431s9009-own-w10` (`0.9 P-11 own + 0.1 s9009`) | `—`† | `0.83898` | `0.83891` | `-0.00007` |
| 29 | `S-29` | 2026-12-30 | Own | `P-530-o-core` (own stack of 8 core models) | `0.837707` | `0.83897` | `0.83885` | `-0.00012` |
| 30 | `S-30` | 2026-12-30 | Own | `P-531-o-to-order1` (`0.8 P-11 own + 0.2 X-71`) | `0.837690` | `0.83894` | `0.83884` | `-0.00010` |
| 31 | `S-31` | 2026-12-30 | Own | `P-531-o-to-nets` (`0.86 P-11 own + 0.14` 3 nets) | `0.837690` | `0.83894` | `0.83884` | `-0.00010` |
| 32 | `S-45` | 2026-12-31 | Public-assisted | `X-602-auc-all-mean` (Smooth-AUC mean 4 configs) | `0.837909` | `0.83893` | `0.83890` | `-0.00003` |
| 33 | **`S-46`** | **2026-12-31** | **Public-assisted** | **`X-FINAL-SUPER-01` (5 nguồn raw, Probit `35/30/15/10/10`)** | `—` | **`0.83901`** | **`0.83898`** | **`-0.00003`** |
| 34 | `S-47` | 2026-12-31 | Own | `X-470-5orders-own` (`0.75 P-11 own + 0.25` 5 GPT-2 orders) | `—` | `0.83898` | `0.83894` | `-0.00004` |
| 35 | `S-48` | 2026-12-31 | Public-assisted | `X-470-5orders-public` (`0.75 P-11 pub + 0.25` 5 GPT-2 orders) | `—` | `0.83897` | **`0.83896`** | **`-0.00001`** |
| 36 | `S-49` | 2026-12-31 | Own | `X-444-2fold-own` (`0.90 P-11 own + 0.10` DistilGPT2 2f) | `—` | `0.83897` | `0.83889` | `-0.00008` |

*(\*`S-16` và `S-17` là Partial OOF trên 3–4 fold; không so sánh trực tiếp OOF với các bài 5-fold. †`S-40` có đủ thành phần 5-fold `P-11 own` và `s9009`, đo được delta `+0.000022`, `lower95 +0.000009`, tăng 5/5 fold trên `P-11 own`, nhưng điểm OOF tổng hợp tuyệt đối chưa ghi nhận riêng nên để dấu `—`. Ngoài ra `S-08` và `S-18` ở trạng thái `DROPPED` trong `SHARED/submissions.json` nên không nằm trong 36 bài nộp.)*

### 6.1 Phân tích kết quả thực nghiệm & Bối cảnh Private Shakeup (diễn giải chặt chẽ)
- **Xu hướng chung (không tăng đơn điệu tuyệt đối):** Qua 36 bài nộp, có những bước thử nghiệm ghi nhận giảm nhẹ trên Private LB (như nhóm `S-29`–`S-31`), nhưng xu hướng tổng thể ghi nhận mức cải thiện rõ rệt từ baseline `S-02` (`0.83771`) đến `S-46` (`0.83898`, chênh lệch `+0.00127`).
- **Tách biệt đóng góp Own vs Public-assisted:**
  - *Nhánh Own (100% mô hình tự huấn luyện):* Tăng từ `0.83771` (`S-02`) → `0.83827` (`S-06`, 19 model bảng) → `0.83858` (`S-10`, mô hình sinh đơn lẻ `X-63`) → `0.83888` (`S-19`, `P-11 own` có `X-71/X-72`) → **`0.83894`** (`S-47`, `X-470-5orders-own`).
  - *Nhánh Public-assisted:* Tăng từ `0.83882` (`S-07`, 419 public chưa lọc) → `0.83884` (`S-09`, 348 public đã lọc) → `0.83895` (`S-22`) → `0.83896` (`S-48`) → **`0.83898`** (`S-46`, `X-FINAL-SUPER-01`, chênh lệch Private − Public là `-0.00003`).
- **Lưu ý thống kê về các chênh lệch nhỏ:** Các mức chênh lệch nhỏ trên Private LB như `S-07 → S-09` (`+0.00002`), `S-22 → S-48` (`+0.00001`) hay `S-48 → S-46` (`+0.00002`) chỉ được ghi nhận là **mức cải thiện quan sát được**; do không có nhãn tập Private nên chưa thể thực hiện kiểm định DeLong hay paired bootstrap để khẳng định ý nghĩa thống kê.
- **Bối cảnh bảng xếp hạng & Private Shakeup (xác minh từ `PIPELINE/KAGGLE_EVIDENCE.md`):** Trên tổng số **`3.525`** đội tham gia, có **`277`** đội đạt điểm Public LB ≥ `0.845` (và `337` đội ≥ `0.840`), trong khi điểm **Top 1 Private LB thực tế là `0.83952`** và **Top 20 Private LB là `0.83908`** (ví dụ, đội đứng #1 Public với `0.84810` đạt `0.83923` và xếp hạng 5 trên Private LB). Sự thay đổi thứ hạng giữa Public và Private Leaderboard cho thấy việc lựa chọn mô hình dựa quá nhiều vào Public LB có thể dẫn đến đánh giá sai khả năng tổng quát hóa. Hiện tượng này có thể liên quan đến overfitting trên tập Public, sự khác biệt phân phối hoặc biến động lấy mẫu; nhóm **không có đủ bằng chứng để xác định nguyên nhân cụ thể đối với từng đội**.

---

## 7. Ưu điểm, Hạn chế trung thực & Bài học rút ra (Chương 5)

### 5.1 Ưu điểm
1. **Đa dạng bản chất mô hình:** Kết hợp mô hình phân biệt $P(y \mid x)$ (GBDT, Linear/GLM, Neural) với mô hình sinh $P(x \mid y)$ (Generative Transformer, GPT-2 đa thứ tự cột, DistilGPT2).
2. **Kỷ luật CV và lọc nguồn công khai:** Duy trì 5-Fold Stratified CV nhất quán, kiểm tra giấy phép và loại bỏ 71 thành phần public bất thường (`419 → 348`), tách bạch rõ kết quả Own và Public-assisted.
3. **Quy trình sàng lọc định lượng trước khi ghép:** Kiểm tra tương quan hạng Spearman (`X-602` vs `X-605` = `0.9999`), áp dụng ngưỡng PASS/FAIL cho kiến trúc mới (`X-444` vs `X-446`), và ghép từ prediction thô để tránh cộng lặp trực tiếp `P-11 own`.

### 5.2 Hạn chế và sai sót trung thực
1. **Thiếu OOF độc lập ở một số thành phần full-data:** `4` trong `5` order của `X-470` (`14014, 4004, 11011, 12012`) được huấn luyện full-data (`fold 9`) để tận dụng toàn bộ `699.689` dòng trong quỹ thời gian hạn chế, nên không có OOF độc lập cho các lần fit này.
2. **Trọng số `X-FINAL-SUPER-01` (`35/30/15/10/10`) là lựa chọn heuristic:** Chưa được tối ưu bằng nested CV toàn phần và chưa có thí nghiệm ablation từng thành phần trên tập Private.
3. **Giới hạn tài nguyên GPU & Chi phí suy luận:** `X-444` (DistilGPT2) mới hoàn thành 2/5 fold (`8008.0`, `8008.1`); kiến trúc lớn hơn (`X-445` GPT-2 medium) chưa kịp chạy do giới hạn Colab T4. Ngoài ra, chi phí suy luận của LLM sinh câu cao hơn nhiều lần so với GBDT (2–4,5 giờ/order trên T4).
4. **Chưa đánh giá hiệu chỉnh xác suất (calibration):** Đầu ra cuối cùng tối ưu cho xếp hạng ROC AUC, chưa đo Brier Score, Log Loss hay đường cong hiệu chỉnh.

### 5.3 Bài học rút ra
1. **Hiểu cấu trúc dữ liệu giúp định hướng đúng họ mô hình:** Phát hiện cột thập phân dạng staircase và bản chất dữ liệu tổng hợp đã mở ra hướng Generative Tabular LLM, mang lại bước nhảy rõ rệt nhất trên nhánh Own (`0.83827 → 0.83894`).
2. **Ưu tiên đa dạng họ mô hình và nhiều góc nhìn biểu diễn:** Bổ sung mô hình khác bản chất (GPT-2 đa thứ tự cột, DistilGPT2) cho hiệu quả rõ rệt hơn tinh chỉnh sâu một họ cây đơn lẻ.
3. **Dựa vào CV sạch thay vì chạy theo Public LB:** Giữ kỷ luật đánh giá chéo giúp độ lệch Private − Public của bài tốt nhất chỉ ở mức `-0.00003`.

---

## 8. 4 Biểu đồ Ưu tiên & Tài liệu Tham khảo Trực tiếp

### 8.1 4 Biểu đồ ưu tiên (chỉ vẽ từ số liệu có trong tài liệu này)
1. **Hình 1 (Chương 2):** Biểu đồ kết hợp phân bố nhãn `attrition` (`Yes 17.79%` vs `No 82.21%`) và EDA thực tế (tỷ lệ nghỉ việc tăng mạnh theo `burnout_score` từ `2.96% → 73.33%`, giảm mạnh theo `engagement_score` từ `76.60% → 1.47%`, và theo `work_mode` / `overtime_hours_per_week`).
2. **Hình 2 (Chương 3):** Sơ đồ quy trình huấn luyện 2 giai đoạn và suy luận Bayes (kèm log prior odds) của Generative Tabular GPT-2 / DistilGPT2.
3. **Hình 3 (Chương 3):** Sơ đồ kiến trúc ensemble `X-FINAL-SUPER-01` (nhánh `P-11 own` 37 model + nhánh `X-602` Smooth Pairwise AUC + 3 nhánh LLM thô → Probit Rank Blending `35/30/15/10/10`).
4. **Hình 4 (Chương 4):** Biểu đồ đường song song **Public LB vs Private LB** qua các bài nộp tiêu biểu (`S-02 → S-46`), tách nhãn màu giữa **Track Own** và **Track Public-assisted**. *(Không vẽ heatmap Spearman vì chưa có ma trận đầy đủ.)*

### 8.2 Tài liệu tham khảo chuẩn (khớp trực tiếp phương pháp)
1. Kaggle Playground Series — Season 6, Episode 12: *Predicting Employee Attrition*, Kaggle, 2026. (`https://www.kaggle.com/competitions/playground-series-s6e12`)
2. Jain, U. *Employee Attrition and HR Analytics 2026* (Original Dataset, CC0), Kaggle, 2026. (`https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026`)
3. Ke, G., et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS, 2017.
4. Chen, T., & Guestrin, C. *XGBoost: A Scalable Tree Boosting System*. KDD, 2016.
5. Prokhorenkova, L., et al. *CatBoost: Unbiased Boosting with Categorical Features*. NeurIPS, 2018.
6. Wolpert, D. H. *Stacked Generalization*. Neural Networks, 5(2), 241–259, 1992.
7. Radford, A., et al. *Language Models are Unsupervised Multitask Learners (GPT-2)*. OpenAI, 2019.
8. Sanh, V., et al. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*. NeurIPS Workshop, 2019; & Hugging Face *DistilGPT2 Model Card* (`https://huggingface.co/distilbert/distilgpt2`).
9. Borisov, V., et al. *Language Models are Realistic Tabular Data Generators (GReaT)*. ICLR, 2023.
10. DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach*. Biometrics, 44(3), 837–845, 1988.
11. Scikit-learn Documentation: `StratifiedKFold` (`https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html`).
12. SciPy Documentation: `scipy.stats.norm` (`https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norm.html`).
