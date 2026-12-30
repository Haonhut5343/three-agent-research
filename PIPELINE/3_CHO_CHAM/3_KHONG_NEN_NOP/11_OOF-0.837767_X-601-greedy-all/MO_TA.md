# X-601-greedy-all

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Ridge cho cả ~395 model một trọng số nhỏ nên mang theo nhiễu. Nếu chỉ thêm từng model một, mỗi lần chọn model làm AUC tăng nhiều nhất, blend sẽ gọn và bền hơn.

**Cách làm:** Bắt đầu từ vài model mạnh nhất, mỗi bước thêm (được lặp lại) model làm AUC tăng nhiều nhất, lặp trên nhiều túi model ngẫu nhiên rồi lấy trung bình. Chọn trên 4 fold, chấm ở fold thứ 5. Cấu hình: weights: {"superduperspacezebra_giraffe_k34_lgb_hpvte_nll": 0.1577, "x71_gpt2_fixed_order": 0.1346, "x63_gentf_split": 0.1192, "vedant26s_gpt2_fixed_order_llr": 0.0846, "dimitriostsiakoulias_m038_r1b_hybrid_rev_ema": 0.0577, "g3": 0.0423, "superduperspacezebra_giraffe_k34_xgb_hpvte_nll": 0.0385, "g2": 0.0346, "nb": 0.0308, "x63_gentf_split_s2002": 0.0308, "superduperspacezebra_our5_k12_xgb_bpe_pmi_d4s_gpu": 0.0269, "dimitriostsiakoulias_m019_r1b_causal_rev": 0.0231, "megayak_glm_boost_xgb": 0.0192, "superduperspacezebra_giraffe_hybgen1m_mean": 0.0154, "superduperspacezebra_giraffe_hybgen1m_drv_desc": 0.0154, "dimitriostsiakoulias_m018_r1b_causal": 0.0154, "x69_trees_evidence_split_b5": 0.0154, "dimitriostsiakoulias_m021_r1b_causal_csv_order": 0.0115, "superduperspacezebra_giraffe_hybgen1m_discft_mean": 0.0115, "dimitriostsiakoulias_m028_r1b_causal_perm4": 0.0115, "georgymamarin_xgb_d3_value_te_earlystop": 0.0115, "x67_mlp_evidence_split_b5": 0.0115, "superduperspacezebra_ex_hr_causal": 0.0077, "superduperspacezebra_giraffe_clean_glm94": 0.0077, "areebbb_xgb_te_d3": 0.0077}.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837767 |
| So với file gốc | -0.000133 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000174 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x601-s6e12, file x601_greedy_all_test.csv |
| sha256 | e764bd9dd1bdc6395f4b3d86971fff2ed84868da882f0c2912f3efb102d11fcb |
| Mã nguồn | EXEC/kernels/x601_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-601-greedy-all`.
