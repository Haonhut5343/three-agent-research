# Phân tích nguyên nhân `AG-LLM-10000W` giảm mạnh điểm test (`0.80377` vs `0.83896`)

> **Mục đích:** Tài liệu phân tích thực nghiệm làm dẫn chứng báo cáo, đối chiếu giữa **Hướng A (Zero-Shot Domain Formula — 10.000 trọng số, không huấn luyện trên nhãn `y`)** và **Hướng B (Supervised Machine Learning huấn luyện trên 699.689 dòng dữ liệu)**.

---

## 1. Bảng số liệu đo thực tế

| Mô hình / Phương pháp | Có fit trên nhãn `y`? | Số trọng số / Kiến trúc | Điểm Train / OOF (699.689 dòng) | Điểm Public LB (Test) | Chênh lệch Public − OOF |
|---|---|---|---:|---:|---:|
| Đoán ngẫu nhiên (baseline) | Không | 0 | `0.500000` | `0.50000` | `0.00000` |
| `AG-LLM-1000W` (thử nghiệm đầu) | **Không (Zero-Shot)** | 1.000 trọng số (5 tầng) | `0.799597` | *(chưa nộp)* | — |
| **`AG-LLM-10000W` (bản nộp)** | **Không (Zero-Shot)** | **10.000 trọng số có điều chuẩn** | **`0.802157`** (std 5 fold: `0.000316`) | **`0.80377`** | **`+0.00161`** |
| GBDT đơn cơ bản (`X-01`) | Có (5-fold CV) | LightGBM | `0.836100 – 0.836300` | — | — |
| Logit cộng tính Bayes (`X-270`) | Có (5-fold CV) | Bayesian additive logit + pairs | `0.836818` | — | — |
| Generative Transformer (`X-63`) | Có (5-fold CV) | Transformer tách nguyên/thập phân | `0.837280` | — | — |
| Stack tự train (`S-19 / P-11 own`) | Có (5-fold CV) | Ridge stack 37+ model tự train | `0.837714` | **`0.83896`** | **`+0.00125`** |

- **Khoảng cách cần giải thích:** `AG-LLM-10000W` đạt **`0.80377`** trên Public LB, thấp hơn **`-0.03519` ROC AUC** (tương đương `-3.52` điểm phần trăm) so với các model huấn luyện có giám sát mạnh nhất (`0.83896`).
- **Tỉ lệ tín hiệu thu được khi không cần học từ nhãn:** so với mức ngẫu nhiên `0.50000`, công thức zero-shot đã bắt được:
  $$\frac{0.80377 - 0.50000}{0.83896 - 0.50000} = 89.62\%$$
  phần tăng ROC AUC, còn **10.38% khoảng cách cuối cùng (`0.03519`)** là phần suy giảm do không huấn luyện có giám sát.

---

## 2. Bác bỏ giả thuyết sai: Nguyên nhân KHÔNG phải do Overfitting

Một trực giác phổ biến khi thấy mô hình 10.000 trọng số đạt điểm test thấp là nghi ngờ **overfitting (học vẹt tập train)**. Tuy nhiên, dữ liệu thực nghiệm chứng minh **điều ngược lại**:

1. **Không hề tồn tại khoảng cách giảm từ Train sang Test:**
   - Điểm Zero-Shot trên toàn bộ 699.689 dòng train là **`0.802157`**.
   - Điểm trên Public Test (Kaggle LB) là **`0.80377`** — tức là **cao hơn tập train `+0.00161`**.
   - Mức chênh lệch `+0.00161` này trùng khớp hoàn toàn với mức dịch chuyển dương tự nhiên của tập Public LB so với OOF ở các model supervised (`+0.00125`, từ `0.837714` lên `0.83896`).
2. **Độ ổn định tuyệt đối giữa 5 fold:**
   - 5 fold đạt lần lượt `0.801934`, `0.801989`, `0.801795`, `0.802501`, `0.802571` (độ lệch chuẩn chỉ `0.000316`).
3. **Tăng từ 1.000 lên 10.000 trọng số có điều chuẩn giúp điểm TĂNG chứ không giảm:**
   - `AG-LLM-10000W` (`0.802157`) cao hơn `AG-LLM-1000W` (`0.799597`) là **`+0.002560`** trên cả 5/5 fold nhờ 3 cơ chế điều chuẩn (làm mượt Laplacian 1D/2D, co trọng số phân tầng L2 và cắt đuôi `[p01..p99]`).

**Kết luận mục 2:** Điểm test thấp (`0.80377` so với `0.83896`) **không phải do Variance / Overfitting**, mà do **Bias / Model Misspecification (sai lệch mô hình)** — giới hạn cố hữu của phương pháp không fit trọng số theo nhãn `y`.

---

## 3. Năm nguyên nhân cốt lõi gây giảm `-0.03519` ROC AUC

### Nguyên nhân 1: Độ lệch giữa tri thức HR thực tế và cơ chế sinh dữ liệu tổng hợp (Domain-to-DGP Shift)
- Bộ dữ liệu `playground-series-s6e12` là **dữ liệu tổng hợp (synthetic)** được sinh ra từ một bảng gốc 5.000 dòng.
- Công thức zero-shot dùng kiến thức pretrained về tâm lý tổ chức và nhân sự (mô hình JD-R, thuyết công bằng Adams, thuyết Effort–Reward Imbalance) nên **đoán đúng chiều tác động** của đa số cột (vì vậy vượt xa mức `0.500` để lên `0.80377`).
- Tuy nhiên, **tỉ lệ biên độ tương đối (relative weight magnitude)** giữa các cột trong cơ chế sinh dữ liệu thật không trùng khớp với tỉ lệ ước lượng bằng trực giác. Ví dụ: các cột có tương quan cực mạnh trong dữ liệu tổng hợp (`burnout_score`, `overtime_hours_per_week`, `manager_support_score`, `engagement_score`, `work_life_balance_score`, `monthly_income`, `work_mode`) có thể bị gán trọng số quá thấp hoặc quá cao so với các cột yếu hơn (`gender`, `education_level`, `training_hours`, `business_travel_days_per_year`). Khi tỉ lệ trọng số lệch, đường đồng mức xác suất bị xoay lệch so với ranh giới tối ưu Bayes, trực tiếp làm tụt ROC AUC.

### Nguyên nhân 2: Bỏ lỡ toàn bộ tín hiệu vi mô đặc thù của bộ dữ liệu (Micro-Structure)
- Kết quả nghiên cứu trong dự án (`HANDOVER/RESEARCH_LESSONS.md`, mục 3.2) đã chỉ ra một đặc trưng quan trọng của tập S6E12: **xác suất nghỉ việc nhảy bậc rõ rệt tại các giá trị số nguyên và theo chữ số phần mười** (ví dụ ở `years_since_promotion`, `years_at_company`, `monthly_income`). Chỉ riêng việc tách phần nguyên và chữ số thập phân đã nâng model `X-63` từ `0.836040` lên `0.837280`.
- Công thức `AG-LLM-10000W` sử dụng các đường cong mượt (Laplacian smoothing) và không đọc nhãn `y`, nên **về nguyên lý không thể phát hiện các bước nhảy rời rạc đặc thù của bộ sinh dữ liệu**.

### Nguyên nhân 3: Đa cộng tuyến và hiện tượng "đếm lặp tín hiệu" (Double Counting)
- Ở Tầng 1, công thức đã cộng điểm trực tiếp cho các biến gốc như `burnout_score`, `overtime_hours_per_week`, `manager_support_score`, `engagement_score`, `work_life_balance_score`, `monthly_income`.
- Ở Tầng 3, 20 chỉ số HR tổng hợp (`jdr_strain_index`, `motivation_deficit`, `effort_reward_imbalance`, `psychological_safety_index`, `work_intensity`, `overtime_per_dollar`...) lại **tiếp tục tổ hợp chính nhóm biến gốc đó**.
- Trong mô hình Supervised ML (Ridge Logistic Regression, LightGBM, XGBoost), quá trình tối ưu hàm mất mát tự động **chia lại trọng số để khử đa cộng tuyến**. Ngược lại, công thức zero-shot cộng dồn các tầng mà không có bước hiệu chỉnh theo nhãn `y`, dẫn tới:
  - Một số cụm biến bị đếm lặp 3–4 lần (quá tải trọng số).
  - Độ lệch phân bố xác suất rất lớn: `test_mean = 0.4926`, `test_std = 0.4171` (trong khi tỉ lệ dương thực tế chỉ là `0.1779`). Dù ROC AUC chỉ phụ thuộc thứ hạng, việc cộng dồn lệch biên độ làm các cụm biến trùng lặp lấn át các biến độc lập khác (như `salary_hike_pct`, `years_since_promotion`, `stock_option_level`), làm xáo trộn thứ hạng ở vùng ranh giới.

### Nguyên nhân 4: Sai lệch dạng hàm ở 7.951 trọng số tương tác (Interaction Misspecification)
- Có tới **79.5% tổng số trọng số** (`7.168` ở Tầng 4 + `783` ở Tầng 5) được dùng để mô hình hóa các tương tác bậc 2 theo giả định đối xứng/khuếch đại (ví dụ: *burnout cao × hỗ trợ thấp* tự động cộng thêm rủi ro).
- Tuy nhiên, phân tích phần dư trong dự án (`HANDOVER/RESEARCH_LESSONS.md`, mục 1) cho thấy **tín hiệu của bộ dữ liệu S6E12 gần như thuần cộng tính (near-additive)**; chỉ một vài cặp rất cụ thể (như `overtime × department`, `engagement × performance_rating`) có tương tác phi tuyến thực sự.
- Do đó, phần lớn các bề mặt 2D giả định bằng tay không khớp đúng cấu trúc tương tác thật của dữ liệu (dù đã co hệ số `0.45` và `0.40`), góp phần tạo thêm sai số xếp hạng.

### Nguyên nhân 5: Giới hạn thông tin lý thuyết khi không khai thác 699.689 mẫu có nhãn
- Một mô hình học có giám sát như `X-270` (Bayesian additive logit, chạy trên CPU không cần deep learning) chỉ dùng một mô hình cộng tính nhưng đạt **`0.836818` OOF** vì nó ước lượng trực tiếp log-odds tối ưu $\log \frac{P(y=1 \mid x)}{P(y=0 \mid x)}$ từ **699.689 dòng có nhãn**.
- Ngược lại, `AG-LLM-10000W` tuân thủ tuyệt đối nguyên tắc Hướng A (**0 bit thông tin từ nhãn `y`**). Việc tăng số lượng trọng số viết tay (từ 1.000 lên 10.000) chỉ giúp **làm mịn hơn tiên nghiệm (prior)** của con người/AI, chứ **không thể thay thế thông tin hậu nghiệm (posterior)** học từ dữ liệu có nhãn.

---

## 4. Kết luận cho báo cáo thực nghiệm

1. **Khẳng định giá trị của tri thức nền (Domain Knowledge / Zero-Shot):** Không cần huấn luyện một tham số nào trên `y`, công thức suy luận 10.000 trọng số vẫn đạt **`0.80377` Public LB** (nắm bắt **89.62%** biên độ tăng ROC AUC so với mức ngẫu nhiên) và hoàn toàn không bị overfitting (`Public 0.80377 > Train 0.802157`).
2. **Khẳng định vai trò không thể thay thế của Supervised Machine Learning:** Khoảng cách **`-0.03519` ROC AUC** so với các mô hình huấn luyện có giám sát (`0.83896`) chứng minh rõ ràng bằng thực nghiệm rằng tri thức pretrained / suy luận tay không thể thay thế quá trình tối ưu tham số trên dữ liệu có nhãn — đặc biệt khi dữ liệu có cấu trúc phân bố riêng, đa cộng tuyến giữa các đặc trưng và các bước nhảy vi mô ở mức giá trị.
3. **Khuyến nghị sử dụng:** `AG-LLM-10000W` là **bằng chứng đối chứng khoa học** cho Hướng A (Zero-Shot AI), không dùng làm mô hình cạnh tranh trực tiếp với các ensemble supervised trên bảng xếp hạng.
