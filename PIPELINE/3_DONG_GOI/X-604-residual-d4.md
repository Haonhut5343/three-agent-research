# X-604-residual-d4

**Giả thuyết:** Có thể còn sót tương tác giữa cột gốc và điểm của stack, cây nông bắt đầu từ stack sẽ sửa được.

**Cách làm:** LightGBM rất nông, bắt đầu từ điểm P-513-u6, đặc trưng là cột gốc và các model chính. Cấu hình: rounds [133, 198, 226, 202, 129].

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837821 |
| So với file gốc | -0.000079 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000094 |
| Lưu ý | kém file gốc, không nên nộp |
| Đã nộp chưa | chưa nộp |
| File gốc trên Kaggle | kernel mytivi268/x604-s6e12, file x604_residual_d4_test.csv |
| sha256 | db2227e969cf8c21f572f695907c4445835535d0bcbbc50af61c42d222f8a95b |
| Mã nguồn | EXEC/kernels/x604_meta.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
