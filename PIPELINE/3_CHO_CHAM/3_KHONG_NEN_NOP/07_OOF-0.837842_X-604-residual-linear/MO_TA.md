# X-604-residual-linear

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Có thể còn sót tương tác giữa cột gốc và điểm của stack, cây nông bắt đầu từ stack sẽ sửa được.

**Cách làm:** LightGBM rất nông, bắt đầu từ điểm P-513-u6, đặc trưng là cột gốc và các model chính. Cấu hình: rounds [97, 132, 184, 140, 107].

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837842 |
| So với file gốc | -0.000057 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000071 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x604-s6e12, file x604_residual_linear_test.csv |
| sha256 | fd28511bae9e3a02d1e545d550fa753f6a6d247ca9c59cc3db89197939e467e0 |
| Mã nguồn | EXEC/kernels/x604_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-604-residual-linear`.
