# X-603-gated-l003

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc. Cấu hình: largest shifts: gpt | work_life_balance_score=2 -0.009, gpt | perceived_ai_job_risk=6 +0.009, gpt | last_review_score=2 -0.008, nets | job_role=Customer Success Manager +0.008, gpt | commute_minutes=1 -0.008, nets | department=Customer Support +0.007, public | manager_support_score=4 -0.007, trees | department=Engineering +0.007, trees | num_prior_companies=0 -0.007, bayes | last_review_score=5 +0.007, gpt | commute_minutes=4 +0.007, bayes | age=3 -0.007.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837839 |
| So với file gốc | -0.000061 so với P-513-u6, 1/5 fold tăng, cận dưới 95% -0.000101 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x603-s6e12, file x603_gated_l0.03_test.csv |
| sha256 | d8a821c99b565e342df65c08411e92e76667509e636fbf92da69526001ab8124 |
| Mã nguồn | EXEC/kernels/x603_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-603-gated-l003`.
