# 005 — Lý thuyết và chương trình cuối sau bốn vòng phản biện

Agent chính, 2026-12-21 tối. Bản này thay thế H***: áp dụng sáu
sửa đổi vòng 3, kết quả mô phỏng cục bộ của cả hai phía, và bốn
làm rõ đóng gói của vòng 4. Người phản biện đã rút phản đối ở
vòng 4 với giới hạn: đủ cho G0/Q0/P-001 đường B và đường A phân
tầng nếu artifact còn, không phải bảo chứng Top 5%. Chưa đưa
lên GitHub; chờ chủ repo duyệt. Không train dữ liệu thật trong quá
trình viết.

## 1. Mục tiêu và mặc định

- **G0 trước mọi tiêu quota**, hạn đề xuất 23/12/2026 23:59 giờ
  Việt Nam. Mặc định khi chủ repo vắng mặt là **chờ, không tiêu
  quota**: chỉ làm việc không cần duyệt (mô phỏng, đóng gói mã, audit
  mô tả đã duyệt). Vắng mặt không phải đồng ý.
- **Đường A phân tầng theo artifact còn lại:** chỉ còn test
  prediction V8 thì gộp hạng với mô hình mới và nộp kiểm chứng một
  lần duyệt riêng; thêm OOF thì stack có kiểm soát leverage; đủ mã
  thì cải tiến đầy đủ. Tập nguồn gốc và ngưỡng leaderboard hiện tại
  là mục kiểm kê kèm theo.
- **Đường B thành công** khi portfolio tự xây đạt điểm OOF tối thiểu
  0,8366 **và** cận dưới khoảng tin cậy 90% của OOF vượt 0,8355,
  với dấu vết tái lập đầy đủ. Nhãn nested chỉ dùng khi toàn bộ chọn
  lọc nằm trong vòng lồng; nếu không, gọi là OOF sau chọn lọc và
  báo cáo mức thổi phồng winner's curse kỳ vọng. Mốc 0,8366 là mốc
  tham chiếu cộng đồng, không phải cổng ý nghĩa thống kê.

## 2. Lý thuyết còn đứng vững

- Biểu diễn giá trị chính xác/bậc thang nguyên là tiền đề mạnh nhất;
  bảng tra cột điểm bậc thang không nhiễu như cột thu nhập (mô phỏng
  cục bộ: SE logit trung vị khoảng 0,06 ở 200.000 dòng), vấn đề
  phương sai tập trung ở monthly_income.
- Trần tương tác cặp và cây sâu bão hòa là ràng buộc thiết kế, còn
  phải qua đối chứng độ sâu.
- Phần dư sau mô hình cộng tính+cặp được gọi là **phần dư phi tuyến
  chưa mô hình hóa**. Không diễn giải cơ chế bộ sinh cho nó trừ khi
  nó thắng giả dược khớp ngân sách và, với cơ chế ghi nhớ nguồn,
  chỉ khi tìm thấy tập gốc qua kiểm định khoảng cách có kiểm soát
  tìm kiếm. R1/R3 là hai biểu diễn của cùng một logit.
- Thống kê nói thật: SE AUC đơn lẻ khoảng 0,00073, public 0,00248,
  private 0,00124. Mô phỏng cổng cục bộ: cổng Holm đầu tiên với
  hiệu chỉnh phụ thuộc fold có lực khoảng 59% tại delta thật
  1,7×10⁻⁴ và 3,7% tại 5×10⁻⁵. Delta dưới 1×10⁻⁴ là vùng không kết
  luận; quyết định trong vùng đó theo hữu dụng kỳ vọng viết trước.
  Chọn cặp trên 351 ứng viên dưới null cho max |z| trung bình 3,14,
  nên FDR/tách mẫu là bắt buộc.

## 3. Đặc tả chạy được bằng thư viện sẵn có

Bỏ bộ khớp tùy biến: không backfitting ANOVA tới 1e-6, không chiếu
trực giao step+digit+smooth (mô phỏng vòng 3: chiếu để lại 0–19,5%
chuẩn smooth), không chiếu r(x) ở chế độ dự đoán, không hai chế độ
phạt hứa sạch đồng thời. Một điểm vận hành phạt duy nhất, chọn bằng
CV lồng trong fold huấn luyện, mức nhiễm phần dư được ghi nhận và
diễn giải cơ chế bị hạ cấp tương ứng.

| Thành phần | Đặc tả |
|---|---|
| CatBoost token | Cả 27 cột categorical, cây đối xứng, cấu hình theo tiền lệ cộng đồng, đa seed |
| RealMLP/TabM token | Embedding giá trị chính xác/phần nguyên+thập phân, bin thu nhập, target encoding trong fold; chỉ chạy nếu thư viện có sẵn trên Kaggle, không tự viết lại |
| GBDT nông | LightGBM/XGBoost độ sâu thấp trên đặc trưng gốc, vai trò đa dạng và mốc đối chứng |
| GA2M nghiên cứu | Logistic one-hot giá trị chính xác cho cột ít giá trị, step+digit cho cột bậc thang, smooth log cho monthly_income, cặp qua FDR; dùng thư viện sẵn có hoặc logistic phạt L2 trên ma trận thưa, không bộ khớp tùy biến |
| Gộp | Trung bình hạng và stack logistic bị ràng buộc leverage, báo cáo cả hai |

## 4. Hàng đợi cuối, theo điểm duyệt

Mỗi thí nghiệm một lô duyệt đóng gói sẵn gồm mã, cấu hình và cổng.
Thí nghiệm cần hơn một vòng duyệt thì thiết kế lại hoặc cắt.

| Mã | Việc | Ghi chú |
|---|---|---|
| G0 | Kiểm kê artifact phân tầng, tập nguồn, ngưỡng leaderboard; chốt đường A/B | Trước mọi tiêu quota |
| Q0 | Ba kiểm tra rẻ: tín hiệu ID/thứ tự dòng, trùng gần train–test, đường cong trung bình seed của một mô hình mạnh | Vài phút tới một phiên; kết quả có thể đổi toàn bộ giả định CV |
| P-001 | Xây portfolio đường B: ba họ mô hình mạnh, 5 fold, đa seed, gộp hạng/stack | Thí nghiệm trung tâm; sinh portfolio nộp được sớm |
| C-002b | Biểu diễn khớp ngân sách: thô vs token vs step+digit; CatBoost độ sâu 1–2 vs 6 | Chỉ các so sánh đổi quyết định portfolio |
| C-003 | Cặp ứng viên lịch sử tối đa 40, FDR hoán vị bằng kiểm định điểm | Cặp qua FDR mới vào GA2M |
| C-004 | Một nhánh mật độ đối một giả dược khớp ngân sách, chế độ dự đoán | Thắng giả dược mới xét diễn giải; vùng không kết luận quyết theo hữu dụng |
| C-005 | Stack và căn chỉnh thang, chi phí nested tính cả sinh lại OOF nền | Chỉ khi P-001 đã có portfolio nền |

Đã cắt: C-006 kiểm định phần dư mọi cặp/bộ ba, kiểm định ý nghĩa
copula, bốn nhánh mật độ hai chế độ, bộ khớp GA2M tùy biến. C-002a
chỉ còn hồ sơ chữ số thập phân và tìm tập gốc có kiểm soát tìm kiếm,
gộp vào G0/Q0.

## 5. Lịch theo điểm duyệt tới 31/12/2026

| Ngày | Việc | Điểm duyệt |
|---|---|---|
| 22/12 | G0 kiểm kê; Q0 ba kiểm tra rẻ; đóng gói P-001 | 1 lô |
| 23/12 | Hạn G0; P-001 chạy họ mô hình thứ nhất | 1 lô |
| 24–25/12 | P-001 đa seed chạy nền; không việc cần duyệt mới dịp Giáng sinh | 0 |
| 26/12 | P-001 hoàn thiện portfolio đầu tiên; C-002b nếu còn đổi quyết định | 1 lô |
| 27/12 | C-003/C-004 dạng rút gọn; đệm hỏng hóc | 1 lô |
| 28/12 | C-005 stack; đóng gói notebook nộp bài | 1 lô |
| 29/12 | Đóng băng portfolio | 0 |
| 30/12 | Chọn 2 bài cuối nếu nộp bài được duyệt riêng | 1 quyết định |
| 31/12 | Hạn nộp 23:59 UTC | 0 |

Trượt quá một ngày thì cắt C-004 trước, rồi C-003, không cắt P-001,
Q0, cổng thống kê hay dấu vết tái lập.

## 6. Trạng thái

Chương trình này không hứa Top 5% trên đường B và không hứa gì trên
đường A nếu artifact không còn. Nó hứa một portfolio tự xây có bằng
chứng sạch, sinh ra sớm, với mọi quyết định dưới độ phân giải thống
kê được ghi là quyết định hữu dụng. Đó là mức tối đa lý thuyết hiện
tại biện minh được sau ba vòng phản biện.

## 7. Bốn làm rõ đóng gói từ vòng 4

1. P-001 chỉ bắt đầu sau khi G0 chốt đường B hoặc chủ repo duyệt lô
   P-001. Quá hạn G0 mà chưa duyệt thì P-001 chờ, không tự chạy
   theo lịch.
2. G0 ghi quyết định tường minh về artifact công khai: dùng hay
   không dùng OOF/prediction công khai của cuộc thi. Bỏ qua phải là
   lựa chọn ghi rõ, không phải thiếu sót kiểm kê.
3. Bảng cặp GA2M có trần 10.000 ô mỗi cặp; monthly_income bị loại
   khỏi ứng viên cặp GA2M. Kiểm định điểm FDR của C-003 phải qua mô
   phỏng sai lầm loại I rẻ trước khi q-value được tin.
4. Quy tắc chọn gộp viết trước: stack chỉ thay gộp hạng nếu delta
   ghép cặp vượt vùng không kết luận (từ 1×10⁻⁴ trở lên kèm khoảng
   tin cậy không chứa 0 theo SE quyết định); ngoài ra giữ gộp hạng
   đơn giản hơn. Không chọn theo OOF cao hơn sau khi thấy số.
