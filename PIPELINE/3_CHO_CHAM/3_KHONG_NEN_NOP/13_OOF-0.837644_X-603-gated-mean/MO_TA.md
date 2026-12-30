# X-603-gated-mean

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Mỗi họ model (cây, mạng nhỏ, GPT-2...) có thể mạnh ở nhóm nhân viên khác nhau, nên trọng số nên thay đổi theo nhóm thay vì cố định.

**Cách làm:** Chia nhân viên theo vài cột chính, học trọng số từng họ model cho từng nhóm và kéo về trọng số chung để không học thuộc. Cấu hình: mean of the four penalties.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837644 |
| So với file gốc | -0.000256 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000328 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x603-s6e12, file x603_gated_mean_test.csv |
| sha256 | f338c6a457a8e83ef8c396651435b0b584b6767691b00eed9811d81c3f1c1642 |
| Mã nguồn | EXEC/kernels/x603_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-603-gated-mean`.
