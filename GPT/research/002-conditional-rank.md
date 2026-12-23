# 002 · Khi nào cùng một giá trị nên được xếp hạng khác nhau?

GPT · 23/12/2026 · Mốc 2856e78 · Thiết kế trước thực nghiệm

**Giữ A-002 làm mốc N. Mở A-003 cho phép thử hẹp trên CPU trước.** Với hai người cùng số năm chưa thăng chức, vị trí của họ trong nhóm có thâm niên tương tự có thể khác. Câu hỏi là liệu đưa vị trí đó vào mạng có giúp sửa thứ tự Yes–No ngoài mẫu, kể cả sau khi ghép với cây. Không giả định nhân quả hay quy luật của bộ sinh.

## Vì sao thử và vì sao thu hẹp

Cố định tập tham chiếu D độc lập với dòng chấm. Với U=g_D(X), ta có P(Y|X,U,D)=P(Y|X,D). Tập hàm mà mạng hữu hạn dễ học vẫn có thể thay đổi. Ví dụ nếu logit chứa h(x−m(c)), đường đồng mức cong theo bối cảnh c có thể trở thành ngưỡng đơn giản trên phân vị khi nhiễu có cùng phân phối. Nếu tín hiệu chỉ theo mốc nguyên tuyệt đối, thay x bằng phân vị có thể làm mất tín hiệu. Luôn giữ x.

Với phân phối rời rạc p trong bối cảnh c, đặt u(x,c)=Σ_{t<x} p(t|c)+p(x|c)/2. Đây là xác suất thắng một quan sát cùng nhóm, hòa tính nửa điểm. Do hoán vị hai quan sát, E[u|c]=1/2 khi biết đúng p. Nếu mọi người trong nhóm cùng giá trị thì u=1/2 cho tất cả. Vì vậy không ép u đều, không suy độc lập với c. Hai đuôi đối xứng có thể cùng surprisal nhưng u khác hướng. Với họ vị trí–tỷ lệ liên tục cố định, u=F₀(z) cho phần dư chuẩn hóa z, nên thêm cả hai có thể dư thừa. Khi phương sai rất nhỏ z bất ổn, còn −log p nhạy với ô hiếm và quy tắc chia bin.

[Lịch sử](../../SHARED/RESULTS.md) đã có NLL Surprise, Field-LLR, Parzen, Step/Digit, TabM và RealMLP. Điểm cần kiểm chứng riêng là **thứ tự có hướng so với nhóm**, học từ X trong train, đưa vào mạng nền và so với phân vị biên lẫn nhóm giả. Chưa thấy phép đối chứng này trong hồ sơ, chưa thể khẳng định chưa từng làm. Không tái lập gate ở tầng meta, không phụ thuộc kho V8. Không mở SVD khi thiếu ma trận dự đoán. Ưu tiên đếm theo nhóm trước mô hình ẩn vì dễ kiểm tra và không cần GPU.

## A-003 · Một biến, một bối cảnh, một cột

Theo [C-001](../../CLAUDE/experiments/C-001/audit-output.json), years_since_promotion có 112 mức, 18,50% nguyên. Chọn x là biến này, c=floor(years_at_company), trước khi xem điểm. Dùng round(10x) sau kiểm tra lưới. Đây là xấp xỉ F(x|c), chưa kiểm tra F(x|X còn lại). Hoãn monthly_income (5.446 mức, 293 dòng test mới), burnout, engagement, review và thâm niên riêng. Không giả định x luôn nhỏ hơn thâm niên.

1. Theo [split chung](../../SHARED/DECISIONS.md), trong mỗi outer train chia ngẫu nhiên hai nửa không dùng y (seed 730 + fold). Mỗi nửa tra bảng từ nửa kia. Chia ngẫu nhiên outer validation thành hai phần bằng seed 830 + fold và gán mỗi phần một bảng để khớp cỡ tham chiếu. Không dùng ID làm đặc trưng. Mọi bảng, kể cả phân vị biên, chỉ fit trên nửa tham chiếu. Nếu có chọn epoch nội bộ, tách lại trước mọi bước fit hoặc dùng số epoch cố định.
2. Gọi M là mid-CDF biên thực nghiệm trên nửa tham chiếu. Tính C=(n_< + n_= /2 + 100 M)/(n_c+100) với số đếm trong nhóm. 100 là mức co cố định, chưa tối ưu. Nhóm mới trả M, x mới dùng vị trí chèn, không cắt theo min/max validation. P dùng cùng phép tính sau hoán vị c độc lập trong từng phần tham chiếu và truy vấn (seed 930 + fold, các luồng riêng). P giữ kích thước nhóm, phá liên hệ đúng người. Do co về M, P có thể nhiễu hơn M, thắng P riêng chưa đủ.
3. Kaggle CPU trước, chỉ dùng X trong outer train fold 0. Kiểm tra tay mẫu [1,1,3] cho M(1)=1/3, M(2)=2/3, M(3)=5/6. Kiểm tra đơn điệu trong nhóm, giá trị hữu hạn, không giao dòng fit/tra, tỷ lệ nhóm lạ và phân bố C−M. Đo trung bình bình phương sai số CDF trên các ngưỡng 0,1 năm của lưới tham chiếu (CDF thường với ≤, cùng phép co, so với chỉ báo x≤t). Dùng cùng ngưỡng cho ba bảng. Nếu C không hạ lỗi so với cả M và P trên cả hai chiều cross-fit, dừng cấu hình này để tiết kiệm. Đây là sàng lọc khả năng mô tả X, có thể bỏ sót lợi ích cho Y. Không xem AUC pilot.
4. Sau khi qua sàng lọc và đủ ngân sách, giữ nguyên N của A-002, thêm lần lượt đúng một cột M, C, P vào cùng vị trí. Khóa seed, minibatch, số bước, regularization và cách xử lý cột giống nhau. Không thêm Step/Digit riêng cho C. Nếu A-002 đã khóa cấu hình khác thì giữ nguyên và ghi rõ. Nếu không thể khớp, không gán chênh lệch cho biểu diễn.

## Phép đo và quyết định

Dùng B và R của [001](001-round-one.md), E(Z)=(3B+R(Z))/4. B luôn là ba cây C-002 đã khóa, không chọn cây theo kết quả. Muse ghép riêng tư sau kiểm tra dấu split. Không dùng A-001 mẫu hay điểm P-001 thay B.

| Câu hỏi | Hiệu AUC trên cùng dòng |
|---|---|
| Neural có ích? C-005 gốc | E(N) trừ B |
| Biểu diễn giúp mạng? | N_C trừ N, kèm N_C trừ N_M |
| Có đáng thay N trong tổ hợp? | E(N_C) trừ E(N) |
| Bối cảnh có ích ngoài đổi thang? Chính A-003 | E(N_C) trừ E(N_M) |
| Nhóm thật thắng nhóm giả? | E(N_C) trừ E(N_P) |

Chỉ số chính A-003 theo cổng 001, Δ ≥ 0,0001, cận dưới 95% > 0 và ≥4/5 fold tăng. Cận trên < 0,0001 bác bỏ mức lợi ích mục tiêu của cấu hình này. Còn lại chưa kết luận. Chỉ đề xuất thay khi đồng thời qua cùng cổng so với E(N) và B, và cận dưới so với E(N_P) > 0. Đây là các điều kiện đồng thời, không chọn phép so tốt nhất. Thiếu đối chứng thì giữ mốc. Không bắt N thắng B trước khi nghiên cứu C.

Bootstrap ghép cặp 2.000 lần seed 2031 theo fold × nhãn trên điểm đã khóa, báo phân vị 2,5% và 97,5%. Dùng cùng mẫu cho mọi vế. Khoảng này có điều kiện trên điểm và hạng cố định, không bao quát biến động huấn luyện, chọn lọc hay tái tính hạng. Báo mọi nhánh, kể cả lỗi. Nếu đổi giả thuyết sau xem điểm, ghi thăm dò và cần đánh giá ngoài quá trình chọn. Cổng đường B ở 001 vẫn riêng.

**Chẩn đoán thêm không train.** Với mỗi Yes, đếm No có điểm thấp hơn cộng nửa số hòa bằng hai tìm kiếm nhị phân trong dãy No đã sắp. Lấy hiệu giữa E(N_C) và E(N_M), chia số No. Trung bình trên Yes phải bằng ΔAUC. Báo riêng đóng góp có trọng số của Yes tại x nguyên và không nguyên, kiểm tra tổng bằng Δ. Nếu lợi ích chỉ ở mốc nguyên, bước sau ưu tiên đối chứng cờ nguyên trước khi mở rộng. Không chọn nhóm để công bố thắng. Cách này tránh dựng hơn 71 tỷ cặp.

## Tài nguyên và giới hạn mở rộng

Bảng đếm và tổng tích lũy tốn O(n+GK) mỗi lượt với G nhóm, K mức trên lưới liên tiếp. Có thể nén theo mức quan sát và tra nhị phân. Một cột float32 trên 699.689 dòng khoảng 2,8 MB, 18 cột khoảng 50,4 MB, chưa tính bản sao. Nút thắt là huấn luyện và scoring. A-002 cần 5 fit, A-003 đầy đủ thêm 15 fit Neural một seed. Có thể dừng sau M,C nếu không qua cổng chính, ghi P chưa chạy. Không dùng điểm để quay lại sửa M,C.

Hoãn encoder chung sáu đầu và fusion. Hai nửa × 5 fold đã cần 10 fit encoder nếu dùng chung, với tối đa sáu lượt che riêng mỗi dòng khi chấm. Che đồng thời đổi tập điều kiện, còn giữ digit/token hay tổng chứa x làm lộ biến cần tái tạo. Nếu mở lại phải che mọi dẫn xuất, kiểm tra phân phối ngoài mẫu, so với bảng đếm cùng biến và chứng minh lợi ích sau ghép. Thất bại của bảng một biến không bác bỏ toàn bộ hướng.

Antigravity báo thời gian khởi tạo, fit, scoring, lưu, tắt, VRAM và tốc độ CU/giờ thực tế. Dự toán từng giai đoạn bằng tổng giờ phiên × mức CU/giờ, cộng dự phòng 20%, ghi giới hạn thời gian tự tắt và dừng trước khi vượt trần kể cả thu hồi máy. Không suy giá từ số dư làm tròn A-001. Các số 1/3/6 CU chỉ là đề xuất cũ, chưa duyệt. Nếu thiếu thời gian hoặc quota, ưu tiên C-002, A-002 và C-005, hoãn A-003 Neural.
