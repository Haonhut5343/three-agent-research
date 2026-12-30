# X-601-greedy-own-half-p11

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Ridge cho cả ~395 model một trọng số nhỏ nên mang theo nhiễu. Nếu chỉ thêm từng model một, mỗi lần chọn model làm AUC tăng nhiều nhất, blend sẽ gọn và bền hơn.

**Cách làm:** Bắt đầu từ vài model mạnh nhất, mỗi bước thêm (được lặp lại) model làm AUC tăng nhiều nhất, lặp trên nhiều túi model ngẫu nhiên rồi lấy trung bình. Chọn trên 4 fold, chấm ở fold thứ 5.

**Model đã dùng:** các model tự train như P-11 riêng

| | |
|---|---|
| Điểm OOF | 0.83771 |
| So với file gốc | -0.000005 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000016 |
| File gốc trên Kaggle | kernel mytivi268/x601-s6e12, file x601_greedy_own_half_p11_test.csv |
| sha256 | eb0835f3e29aa91f91d923c53fbfc63b894a8555c2f7d6a4df48ca5163c47758 |
| Mã nguồn | EXEC/kernels/x601_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-601-greedy-own-half-p11`.
