# AG-LLM-10000W

**Trạng thái:** chờ chấm (chưa nộp) — Thực nghiệm Hướng A (Regularized Zero-Shot 10.000-Weight HR Domain Formula)

**Chú thích:** Vẫn so sánh bình thường, nhưng không dùng model này để nộp.

**Giả thuyết:** Mở rộng công thức chấm điểm zero-shot từ 1.000 lên đúng **10.000 trọng số** kết hợp 3 cơ chế điều chuẩn (làm mượt Laplacian 1D/2D + co trọng số phân tầng L2 cho tương tác + cắt đuôi lượng tử `[p01..p99]`) — hoàn toàn **không fit model có giám sát trên nhãn `attrition`** — sẽ mô tả mịn hơn các ngưỡng phi tuyến và tương tác HR thực tế mà không gây nhiễu hay overfit.

**Cơ chế chống overfit / chống nhiễu khi mở rộng lên 10.000 trọng số:**
1. **Làm mượt Laplacian rời rạc (Curvature / Tikhonov Regularization):** 5 bước làm mượt trên mọi đường cong 1D (`alpha=0.35`) và mọi lưới tương tác 2D (`alpha=0.40`), đảm bảo bề mặt rủi ro liên tục, không gãy khúc cục bộ.
2. **Co trọng số phân tầng L2 (Hierarchical Shrinkage):** Tầng 1–2 giữ tín hiệu chính; Tầng 3 (chỉ số tổng hợp) nhân hệ số co `0.75`; Tầng 4 (28 bề mặt tương tác 2D) nhân `0.45`; Tầng 5 (phân loại × liên tục) nhân `0.40`.
3. **Cắt đuôi ngoại lai (Tail Damping):** Lưới lượng tử giới hạn trong `[p01..p99]` (1D) và `[p02..p98]` (2D/phân loại) để các điểm ngoại lai hiếm không khuếch đại sai số.

**Cấu trúc 5 tầng (tổng đúng 10.000 trọng số, zero-shot 100%):**
1. **Tầng 1 (1.000 trọng số):** 20 đặc trưng số gốc × đường cong phi tuyến 50 mốc đã làm mượt.
2. **Tầng 2 (49 trọng số):** Toàn bộ mức phân loại của 7 cột phân loại (`gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`, `uses_ai_tools_at_work`).
3. **Tầng 3 (1.000 trọng số):** 20 chỉ số HR thực tế tự tạo (không dùng nhãn `y`) × đường cong 50 mốc:
   - `income_vs_role_median`, `income_vs_dept_level_median` (công bằng lương nội bộ — Adams Equity Theory)
   - `jdr_strain_index` (mô hình Job Demands–Resources — Bakker & Demerouti)
   - `motivation_deficit`, `psychological_safety_index`
   - `effort_reward_imbalance` (Siegrist ERI), `overtime_per_dollar`
   - `promotion_stagnation_ratio`, `promotion_gap_vs_experience`, `pay_per_tenure_year`
   - `effective_commute_burden`, `commute_to_wlb_stress`, `hourly_effective_wage`
   - `high_performer_flight_risk`, `ai_vulnerability_gap`, `golden_handcuffs`, `job_hopping_rate`, `loyalty_ratio`, `growth_opportunity`, `work_intensity`.
4. **Tầng 4 (7.168 trọng số):** 28 bề mặt tương tác 2D HR × lưới nội suy song tuyến tính 16×16 đã làm mượt.
5. **Tầng 5 (783 trọng số):** 9 bảng tương tác phân loại × liên tục (`work_mode` × commute/overtime/WLB, `department` × overtime/burnout/manager_support, `job_role` × pay equity, `marital_status` × overtime, `uses_ai_tools` × AI risk).

**Model đã dùng:** Không có model học máy có giám sát nào. Chỉ dùng công thức suy luận zero-shot của Antigravity (Python chỉ thực hiện tính toán hàng loạt).

| | |
|---|---|
| Điểm ROC AUC (Zero-shot trên 699.689 dòng train) | 0.802157 |
| Điểm Public LB (Test Kaggle) | 0.80377 (+0.00161 so với train, không overfit; -0.03519 so với stack supervised 0.83896) |
| So với bản 1.000 trọng số (`AG-LLM-1000W`: 0.799597) | +0.002560 (5/5 fold tăng, std giữa các fold chỉ 0.000316) |
| Điểm từng fold (5-fold chuẩn) | 0.801934, 0.801989, 0.801795, 0.802501, 0.802571 |
| Tổng số trọng số | 10000 (1000 + 49 + 1000 + 7168 + 783) |
| Số dòng test | 299867 (không thiếu, không NaN/Inf) |
| File gốc trên Kaggle | kernel mytivi268/ag-llm-10000w-s6e12, file submission_llm.csv |
| sha256 | 8d9b1375430d73ab0cfae911dde2b49f98fdc77bbbbd3464faceec7c8f352f60 |
| Mã nguồn | EXEC/kernels/ag_llm_10000w.py |
| Thời gian chạy | 21.51s (Kaggle CPU) |

Trong thư mục này: `submission.csv` (nộp thẳng được, tương ứng `submission_llm.csv` của Hướng A), `model.py` (mã nguồn tái lập 100%), và [PHAN_TICH_GIAM_DIEM.md](PHAN_TICH_GIAM_DIEM.md) (phân tích định lượng nguyên nhân điểm test 0.80377 thấp hơn -0.03519 so với các model supervised).
