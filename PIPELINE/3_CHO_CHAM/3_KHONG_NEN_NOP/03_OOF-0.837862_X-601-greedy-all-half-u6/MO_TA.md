# X-601-greedy-all-half-u6

**Trạng thái:** chờ chấm (chưa nộp)

**Giả thuyết:** Ridge cho cả ~395 model một trọng số nhỏ nên mang theo nhiễu. Nếu chỉ thêm từng model một, mỗi lần chọn model làm AUC tăng nhiều nhất, blend sẽ gọn và bền hơn.

**Cách làm:** Bắt đầu từ vài model mạnh nhất, mỗi bước thêm (được lặp lại) model làm AUC tăng nhiều nhất, lặp trên nhiều túi model ngẫu nhiên rồi lấy trung bình. Chọn trên 4 fold, chấm ở fold thứ 5.

**Model đã dùng:** kho model tự train và công khai như P-513-u6

| | |
|---|---|
| Điểm OOF | 0.837862 |
| So với file gốc | -0.000038 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000058 |
| Lưu ý | kém file gốc, không nên nộp |
| File gốc trên Kaggle | kernel mytivi268/x601-s6e12, file x601_greedy_all_half_u6_test.csv |
| sha256 | efe613e5e09ab8610fc08a915bc5db82247cbc13733dcf5726faf23c68941649 |
| Mã nguồn | EXEC/kernels/x601_meta.py |

Trong thư mục này: `submission.csv` (nộp thẳng được) và `model.py` (mã đã tạo ra file). Bản sao trên Kaggle, có thêm `result.json`: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM/X-601-greedy-all-half-u6`.
