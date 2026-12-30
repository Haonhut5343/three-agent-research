# Bảng giả thuyết

Đi rộng, thử hết hướng khả thi, giữ cái nào tăng OOF. Mức tăng tính trên blend, không phải điểm đứng một mình. Trạng thái từng model xem ở [hàng đợi](1_CHO_TRAIN/HANG_DOI.md).

## Điều đã biết về dữ liệu

- Tín hiệu gần như cộng tính. Quét phần dư của blend tốt nhất: không còn cột, cặp, bộ ba, chữ số hay hàng xóm nào chứa thêm thông tin (X-221).
- Vì vậy điểm chỉ còn tăng được bằng cách **giảm nhiễu**: trung bình nhiều "người đọc" khác nhau. GPT-2 với thứ tự cột mới là người đọc có ích nhất. Quy luật đo được: trung bình m thứ tự tăng theo 0.000832 x (1 - 1/m).

## Đang chờ hoặc đang chạy

| Hướng | Giả thuyết | Model |
|---|---|---|
| Thêm thứ tự cột GPT-2 | Mỗi thứ tự sai một kiểu, trung bình lại thì đúng hơn | X-470, 7 thứ tự mới |
| Học trên 100% dòng | Mỗi thứ tự chỉ tốn 1 lần train thay vì 5, cùng số giờ có gấp 5 số thứ tự | X-470 (fold 9) |
| Fine-tuning phân biệt cho GPT-2 | Học thêm trực tiếp trên nhãn. Với transformer nhỏ từng tăng 0.000887 | X-470-s5005-f2 |
| Mạng học sẵn khác họ | DistilGPT2, Pythia, GPT-2 medium sai khác GPT-2 small | X-444, X-446, X-445 |
| Túi mạng rất nhỏ trên CPU | Nhiều mạng nhỏ khác thứ tự cột có thể bằng vài mạng lớn, mà CPU miễn phí | X-610, đo bằng X-611 |

## Đã thử, có tác dụng (đang nằm trong file tốt nhất)

| Hướng | Kết quả |
|---|---|
| Mã hóa mục tiêu lồng trong fold | Giúp mọi loại cây, khoảng +0.0002 |
| Cây rất nông bắt đầu từ logit cộng tính (X-23) | Cây tốt nhất, 0.836715, bagging 0.836921 |
| Model sinh theo từng lớp (X-30 đến X-55) | Kiểu lỗi mới đầu tiên, nâng mọi blend |
| Tách số thập phân thành phần nguyên và phần lẻ (X-63) | Bước nhảy lớn nhất: 0.836040 lên 0.837280 |
| GPT-2 học sẵn (X-71, X-72) | +0.000126 rồi +0.00006 cho stack riêng |
| Kho model công khai đã lọc (P-06 đến P-513) | OOF 0.8379, public đến 0.83897 |
| Stack tối ưu thẳng AUC (X-602) | Trộn nửa với P-513-u6: +0.000015, 4/5 fold tăng. Rất nhỏ |

## Đã thử, không có tác dụng (đừng lặp lại)

| Hướng | Kết quả |
|---|---|
| Stack có cổng, trọng số đổi theo nhóm nhân viên (X-603) | Kém đi 0.00006 đến 0.0006, phạt càng nhẹ càng kém |
| Trung bình các cách ghép (X-605) | +0.000004, gần như trùng file P-513-u6. Cách ghép đã hết chỗ cải thiện, chỉ còn người đọc mới |
| Chọn tham lam ít model (X-601) | Kém đi 0.00013 với kho công khai, 0.00003 với model riêng. Ridge trên nhiều model tốt hơn |
| Stack nhiều túi (X-606) | Stack riêng +0.000005, stack có model công khai kém đi 0.00002 đến 0.00004 |
| Cây sửa phần dư của stack (X-604) | Kém đi 0.00005 đến 0.00008, 0/5 fold tăng |
| Thêm cây, thêm mạng nhỏ trên cùng đặc trưng (V-10 đến V-14) | Dừng ở 0.83697 |
| Tầng hai trên bằng chứng của X-63 (X-67, X-68, X-69) | 0.8373, stack không tăng |
| GPT-2 đọc câu ngắn (X-361 đến X-366) | Nhanh hơn 2.5 lần nhưng chỉ còn 12% mức tăng |
| Bỏ bớt 5 cột khỏi câu (X-365) | 0.835519, kém 0.00125 |
| Đoán cột bị che (X-350), GRU (X-343), head hiệu số (X-300) | Yếu hoặc làm blend kém đi |
| Nhãn mềm trên tập test (X-19, X-20), dùng dòng không nhãn (X-45) | Blend không tăng |
| 5000 dòng gốc: hàng xóm gần nhất, nhãn của dòng gốc (X-210, X-220, X-240) | Không có thông tin thêm |
| Trọng số cho từng cột bằng chứng (X-200) | +0.000013, quá nhỏ |
| Cách lấy trung bình khác: hạng, xác suất, logit, lũy thừa (X-296) | Giống nhau đến 0.000005 |
| Factorization machine (X-13), RealMLP (X-32), không gian con (X-14) | Yếu, làm blend kém đi |
| Bậc thang nhiều độ rộng cho logit Bayes (X-280) | +0.00005 đứng một mình, chưa chắc |

## Chưa thử, xếp theo mức đáng thử

| Hướng | Vì sao | Cần gì |
|---|---|---|
| Thêm thứ tự GPT-2 nữa (18018, 19019, 20020, 21021...) | Chắc chắn có ích, giảm dần | Mỗi thứ tự 5 giờ T4 |
| Mạng học sẵn lớn hơn (GPT-2 large, SmolLM2, Qwen2.5-0.5B) câu dài | Kiến thức sẵn nhiều hơn | A100, khoảng 4 đến 8 giờ |
| Transformer nhỏ X-331 với thứ tự mới, túi lớn | Rẻ, nhưng giống X-63 | 1 đến 3 giờ T4 |
| Thứ tự cột do mình chọn (cột mạnh đặt cuối hoặc đầu) | Đo trên X-71, X-72 không thấy khác biệt, nên hy vọng thấp | 5 giờ T4 |
