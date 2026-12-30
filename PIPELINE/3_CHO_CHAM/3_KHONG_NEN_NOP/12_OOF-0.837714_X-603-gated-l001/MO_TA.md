# X-603-gated-l001

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc. Cấu hình: largest shifts: nets | job_role=Customer Success Manager +0.018, gpt | work_life_balance_score=2 -0.018, gpt | perceived_ai_job_risk=6 +0.016, nets | department=Customer Support +0.015, gpt | last_review_score=2 -0.015, gpt | commute_minutes=1 -0.015, bayes | manager_support_score=5 +0.014, trees | num_prior_companies=0 -0.014, nets | burnout_score=4 -0.014, gpt | manager_support_score=4 -0.014, gpt | engagement_score=6 -0.013, gpt | years_since_promotion=2 -0.013.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837714 |
| So với file gốc | -0.000185 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000247 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x603-s6e12, file x603_gated_l0.01_test.csv |
| sha256 | 3313e8f31394debc79f8c81954d891c3ed9596c084ea15c903b289681c337b03 |
| Mã nguồn | EXEC/kernels/x603_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-603-gated-l001`.
