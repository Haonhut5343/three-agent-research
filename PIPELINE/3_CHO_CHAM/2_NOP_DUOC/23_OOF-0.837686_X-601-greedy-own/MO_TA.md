# X-601-greedy-own

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Ridge cho cả ~395 model một trọng số nhỏ nên mang theo nhiễu. Nếu chỉ thêm từng model một, mỗi lần chọn model làm AUC tăng nhiều nhất, blend sẽ gọn và bền hơn.

**Cách làm:** Bắt đầu từ vài model mạnh nhất, mỗi bước thêm (được lặp lại) model làm AUC tăng nhiều nhất, lặp trên nhiều túi model ngẫu nhiên rồi lấy trung bình. Chọn trên 4 fold, chấm ở fold thứ 5. Cấu hình: weights: {"x63_gentf_split": 0.2039, "g2": 0.1958, "x71_gpt2_fixed_order": 0.1759, "x23_glmstart_nocounts_b5f10": 0.1062, "x69_trees_evidence_split_b5": 0.0981, "x63_gentf_split_s2002": 0.0538, "x26_cat_from_start_b5f10": 0.0314, "x28_mlp_from_start_b5f10": 0.0285, "x30_gentf": 0.0247, "x57_gentf_delta": 0.017, "x38_tabm_ple": 0.0079, "x31_gentf_ft": 0.0078, "x68_evidence_poly2_split": 0.0078, "X12_LinTE_b5": 0.0077, "xgb_hist_te_b5": 0.0077, "lgb_te_b5": 0.0045, "x33_hierarchical_b5": 0.0045, "x27_linear_from_start_b5f10": 0.0045, "x61_gentf_fixed_orders": 0.0045, "x25_glmstart_12pairs_b5f10": 0.0039, "x67_mlp_evidence_split_b5": 0.0038}.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.837686 |
| So với file gốc | -0.000029 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000051 |
| File gốc trên Kaggle | kernel mytivi268/x601-s6e12, file x601_greedy_own_test.csv |
| sha256 | c6ca7cad424f1d64dd2359960084deed8f1a379d5aee058ca74fe78ed803a7be |
| Mã nguồn | EXEC/kernels/x601_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-601-greedy-own`.
