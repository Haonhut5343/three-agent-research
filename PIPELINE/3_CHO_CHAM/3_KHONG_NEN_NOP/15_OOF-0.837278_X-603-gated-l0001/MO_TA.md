# X-603-gated-l0001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc. Cấu hình: largest shifts: nets | job_role=Customer Success Manager +0.055, public | business_travel_days_per_year=2 -0.047, nets | burnout_score=4 -0.044, gtfbig | work_mode=Remote +0.040, gpt | engagement_score=6 -0.040, public | age=3 +0.040, split | overtime_hours_per_week=0 +0.040, public | job_role=Engineering Manager -0.040, public | monthly_income=7 +0.040, gtfbig | years_at_company=1 +0.039, trees | burnout_score=3 -0.039, public | training_hours=7 -0.039.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837278 |
| So với file gốc | -0.000622 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000728 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x603-s6e12, file x603_gated_l0.001_test.csv |
| sha256 | edbfc8910f2f1b2c83cc4bd5c4e6edbf985666d11223dc033d18d156b5ad9746 |
| Mã nguồn | EXEC/kernels/x603_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-603-gated-l0001`.
