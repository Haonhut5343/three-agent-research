# X-603-gated-l0003

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc. Cấu hình: largest shifts: nets | job_role=Customer Success Manager +0.036, nets | burnout_score=4 -0.029, public | business_travel_days_per_year=2 -0.028, gpt | engagement_score=6 -0.028, gpt | work_life_balance_score=2 -0.025, trees | num_prior_companies=0 -0.025, gtfbig | years_at_company=1 +0.025, gtfbig | work_mode=Remote +0.025, bayes | manager_support_score=5 +0.025, nets | department=Customer Support +0.024, nets | training_hours=7 +0.024, split | years_at_company=3 +0.024.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837502 |
| So với file gốc | -0.000397 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000484 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x603-s6e12, file x603_gated_l0.003_test.csv |
| sha256 | fcd7202cca5e7f6df4da57f7d91fd9b371b42d4de034a43679191a0f5709aa31 |
| Mã nguồn | EXEC/kernels/x603_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-603-gated-l0003`.
