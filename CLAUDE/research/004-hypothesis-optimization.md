# 004 — Tối ưu giả thuyết trước thực nghiệm: từ EVAP tới mô hình ba thành phần

Muse, 2026-12-21 tối. Nghiên cứu lý thuyết thuần: không trình duyệt,
không Kaggle, không train. Đầu vào là `SHARED/BRIEF.md`,
`SHARED/RESULTS.md` (lịch sử V0–V9), kết quả kiểm chứng C-001, và
bản phản biện EVAP viết trước đó trong chương trình Solare. Đầu ra là
một giả thuyết trung tâm đã thu hẹp, danh sách hướng đã đóng, và hàng
đợi thí nghiệm viết cổng trước để sau này chạy trên máy ảo.

## 1. Đã nắm được gì, chưa nắm được gì

Đã nắm chắc, có bằng chứng trực tiếp:

- Đề bài, độ đo ROC-AUC, hạn 31/12/2026 23:59 UTC, 5 lượt nộp/ngày,
  chọn 2 bài cuối, dữ liệu ngoài được phép kèm điều kiện (C-001 đối
  chiếu trang chính thức).
- Dữ liệu thật: train 699.689 × 29, test 299.867 × 28, 27 đặc trưng,
  dương tính 17,7918%, không thiếu, không trùng/giao ID, cột phân
  loại không có giá trị test lạ (C-001 audit trên Kaggle).
- Cấu trúc tín hiệu theo lịch sử V0–V8 và cộng đồng: bậc thang giá
  trị nguyên, token chính xác thắng số thô, tương tác cặp có thật,
  tương tác ba gần như không, cây sâu và feature engineering miền
  bão hòa/âm.

Chưa nắm, và không suy diễn thay:

- Artifact của chương trình cũ: không có OOF, prediction, kho 596 mô
  hình hay mã nguồn trong repo này, nên V8 0.83889 không tái lập hay
  cải tiến trực tiếp từ đây được. `RESULTS.md` cũng ghi không giao
  thực thi V9 từ repo này.
- Ngưỡng Top 5% hiện tại trên leaderboard; con số 0.83896–0.83903+
  là ước tính lịch sử tại thời điểm báo cáo.
- Danh tính và quyền dùng tập nguồn gốc khoảng 5.000 dòng mà các kỹ
  thuật Parzen Source-Match/GenTF của chương trình cũ dựa vào.
- Phân công chính thức: `SHARED/ASSIGNMENTS.md` vẫn trống, GPT và
  Antigravity chưa vào hệ. Tài liệu này là đề xuất của Muse trong
  thư mục của mình, không phải quyết định chung.

## 2. Giả thuyết trung tâm sau tối ưu (H*)

EVAP gốc nói logit là tổng bảng tra giá trị chính xác cộng ít cặp.
Lịch sử V0–V8 buộc phải thêm thành phần thứ ba, vì đặc trưng mật độ
tới tập nguồn (Parzen) và họ mô hình sinh (GenTF, trụ G) đóng góp
thật và dai dẳng, trong khi một hàm cộng tính thuần trên giá trị
quan sát không giải thích được vì sao khoảng cách tới các dòng nguồn
lại mang thông tin nhãn.

H* viết thành một phương trình để mọi thí nghiệm đều kiểm chứng một
phần của nó:

```text
logit P(attrition = 1 | x) = β0
  + Σ_j f_j(v_j)                    # bảng tra GIÁ TRỊ CHÍNH XÁC, không làm trơn
  + Σ_(j,k)∈P f_jk(v_j, v_k)        # P nhỏ, chọn ổn định qua seed, không chọn trên fold đánh giá
  + h(q(x))                         # q(x): hậu nghiệm trên thành phần ẩn của bộ sinh
                                    # (cụm/nguồn tiềm ẩn), h đơn điệu, co rút mạnh
  + ε                               # không hạng ba đáng kể; ε là nhiễu nhãn
```

Diễn giải cơ chế: dữ liệu synthetic nhiều khả năng được sinh từ một
quần thể gốc nhỏ bằng một quá trình làm mịn/trộn (mixture). Giá trị
quan sát là bản nhiễu hóa của giá trị gốc (bậc thang nguyên + chữ số
thập phân), và mỗi dòng thuộc một thành phần ẩn của bộ sinh. Ba trụ
T/N/G của chương trình cũ khớp với ba thành phần này: T ước lượng hai
hạng đầu, G ước lượng hạng thứ ba, N là bộ ước lượng linh hoạt bắt
phần dư. Việc gộp trụ thiếu kiểm soát từng làm GenTF chiếm 45–57%
trọng số hiệu dụng và kéo hiệu quả xuống cho thấy hạng h(q(x)) có
thật nhưng dễ bị ước lượng quá tay; chiếu phần dư trực giao ở V8 là
cách kỷ luật hóa nó, không phải mẹo trang trí.

Ba hệ quả kiểm chứng được của H*:

1. Sau khi khớp hai hạng đầu bằng GA2M giá trị chính xác, phần dư
   vẫn còn cấu trúc mật độ: đặc trưng khoảng cách/cụm tính trong
   fold cộng thêm AUC ngoài nhiễu ghép cặp. Nếu không, hạng thứ ba
   bị bác bỏ và EVAP gốc là đủ.
2. Sau khi khớp cả ba hạng, kiểm định phần dư trên mọi cặp và bộ ba
   không còn cấu trúc vượt mô phỏng null. Nếu còn, H* thiếu hạng.
3. Ba bộ ước lượng khác thiên kiến nhưng cùng biểu diễn giá trị
   chính xác hội tụ về tương quan hạng trên 0,995; ensemble của chúng
   chỉ giảm phương sai. Tương quan Spearman 0,999944–0,999998 giữa
   các portfolio V8 đã ủng hộ hệ quả này — và đồng thời cảnh báo
   rủi ro thất bại đồng loạt trên private.

## 3. Độ phân giải thống kê: cổng phải nhỏ tới đâu mới có nghĩa

Với 124.487 dương và 575.202 âm, sai số chuẩn của một AUC đơn lẻ
quanh 0,837 xấp xỉ 0,00073 (Hanley–McNeil). Hệ quả:

- Chênh lệch 0,00007–0,00014 tới ngưỡng Top 5% lịch sử nhỏ hơn sai
  số của chính thước đo trên một tập validation. Chỉ so sánh ghép
  cặp trên cùng fold, cùng seed, với tương quan dự đoán trên 0,999
  mới hạ sai số của hiệu xuống cỡ 0,00003–0,00005 và phán quyết được.
- Public LB chỉ khoảng 20% test (khoảng 60.000 dòng) nên sai số của
  nó cỡ 0,0016; một lần nộp hơn kém 0,0001 là nhiễu, không phải bằng
  chứng. 35+ lần nộp lịch sử đã đủ để heuristic chọn theo public bị
  nhiễm chọn lọc.
- Benchmark V9 trên cùng fold (+33 tới +72 phần triệu) nằm đúng vùng
  mà lạc quan cùng fold sinh ra; chúng là giả thuyết, không phải kết
  quả, đúng như `RESULTS.md` đã cảnh báo.
- Cổng thúc đẩy đúng: delta ghép cặp lớn hơn 2 × paired SE và tối
  thiểu 0,00005 cho thay đổi biểu diễn/cặp; xác nhận ứng viên cuối
  bằng CV lặp lại seed khác và stack lồng nhau (nested), không bằng
  public LB. Cổng cứng +0,00020 cho từng bước sẽ bác bỏ gần hết cải
  thiện thật ở vùng trần này.

Nói thẳng về mục tiêu: nếu lợi thế thật của một portfolio so với
ngưỡng biên chỉ cỡ 0,0001 AUC, việc vào Top 5% trên private (80%
test, sai số cỡ 0,0008) phụ thuộc đáng kể vào nhiễu. Tối ưu giả
thuyết làm tăng xác suất, không biến nó thành chắc chắn.

## 4. Hướng đã đóng, không mở lại nếu không có bằng chứng mới

| Hướng | Lý do đóng |
|---|---|
| Feature engineering theo miền HR (tỉ lệ, hiệu, tích thủ công) | Thử nghiệm có kiểm soát cho khoảng 0 tới âm; GA2M/cây nông đã biểu diễn được |
| Cây sâu, tương tác ba trở lên | Thua cây nông lặp lại; kiểm định bộ ba không vượt nhiễu |
| Spline/làm trơn liên tục làm trụ cột | Xóa bậc thang nguyên, đúng tín hiệu đã đo |
| FM, TAN, RFF/kernel, ranking loss làm hướng chính | Sai biểu diễn hoặc sai cơ chế; dự đoán yếu hơn mốc, blend không cứu được ở khoảng cách 0,0001 |
| Prune mạnh, ép trọng số không âm cứng, leverage lớn | V3/V4 đã cho kết quả giảm LB dù CV tăng |
| Đặc trưng thô/gate trực tiếp ở tầng meta | Đã kém hơn đối chứng trong lịch sử |
| Pseudo-label không tách fold, embedding độ phân giải cao | Đã gây leakage/overfit fold đầu; chỉ dạng fold-strict, co rút mạnh mới được xét lại |
| Chọn mô hình theo public LB | Nhiễu public lớn hơn khoảng cách cần phán quyết |

## 5. Hàng đợi thí nghiệm đã tối ưu (chạy sau, trên máy ảo)

Thứ tự theo thông tin thu được trên mỗi giờ máy và mỗi lần duyệt.
Mỗi thí nghiệm một câu hỏi, đối chứng khớp, cổng viết trước, điều
kiện đóng nhánh viết trước. Chưa thí nghiệm nào được chạy trong tài
liệu này; chạy tốn quota cần phân công hoặc duyệt của chủ repo.

| Mã | Câu hỏi | Đối chứng khớp | Cổng thúc đẩy | Nếu thất bại |
|---|---|---|---|---|
| C-002 | Token chính xác thắng số thô bao nhiêu trên dữ liệu của chính mình | CatBoost thô vs CatBoost token, cùng 5 fold/seed/ngân sách (script pilot đã sẵn) | Delta > 2×paired SE và ≥ 0,00005; kỳ vọng +0,0005 tới +0,0012 | Tiền đề biểu diễn sai; dừng toàn bộ hàng đợi, xét lại H* |
| C-003 | Cặp thanh lọc cộng bao nhiêu trên nền cộng tính thuần | GA2M đơn vs GA2M + 5/10/25 cặp chọn ổn định trong fold huấn luyện | Bước cặp > 2×paired SE; chọn cỡ cặp nhỏ nhất trong 1 SE của tốt nhất | Mô hình đơn đã đủ; bỏ hạng cặp |
| C-004 | Hạng ẩn h(q(x)) có thật khi không có tập nguồn ngoài không | Stack C-002+C-003 vs cộng đặc trưng mật độ/cụm tính trong fold từ chính train | Delta > 2×paired SE và ≥ 0,00005 | Hạng thứ ba cần tập nguồn thật hoặc không tồn tại; đóng nhánh mật độ tự thân |
| C-005 | Ba thiên kiến ước lượng có bổ sung nhau không, căn chỉnh thang logit có cần không | Từng mô hình đơn vs stack logistic nested; stack thô vs stack căn chỉnh thang từng fold | Stack hơn mô hình đơn tốt nhất > 2×paired SE | Giữ mô hình đơn tốt nhất + trung bình seed |
| C-006 | Còn cấu trúc phần dư nào sau H* không | Kiểm định phần dư mọi cặp/bộ ba so với mô phỏng null hoán vị | Kỳ vọng âm; đây là thí nghiệm bác bỏ H* | Nếu dương rõ, H* thiếu hạng; mở lại đúng hạng đó, không mở lưới tự do |

Ước tính chi phí: C-002 khoảng 25 phút GPU theo pilot đã chuẩn bị;
C-003–C-006 chủ yếu CPU, mỗi thí nghiệm dưới một giờ máy ảo nếu giữ
ngân sách mô hình như lịch sử. Tổng hàng đợi vừa trong hạn
31/12/2026 nếu bắt đầu sớm và không mở nhánh ngoài danh sách.

## 6. Điều kiện trước khi đưa ra thực tiễn

1. Chatbot điều hành chốt `ASSIGNMENTS.md`/`DECISIONS.md`, hoặc chủ
   repo duyệt trực tiếp từng thí nghiệm tốn quota; nộp bài luôn duyệt
   riêng.
2. Mọi lần chạy ghi `result.json` theo chuẩn dấu vết ở tài liệu 001:
   seed, cách chia fold, điểm từng fold, commit code, môi trường.
3. Không dùng artifact, OOF hay prediction của chương trình cũ trong
   repo này; nếu chủ repo muốn cải tiến trên V8 thay vì xây lại,
   đó là quyết định riêng cần đưa artifact vào một cách minh bạch,
   vì trần xây lại từ đầu theo bằng chứng cộng đồng (OOF khoảng
   0,8366–0,8373, public khoảng 0,8381–0,8387) thấp hơn mốc V8 đã
   báo cáo 0,83889.
4. Dừng hàng đợi ngay khi một cổng tiền đề thất bại, thay vì mở rộng
   lưới tham số sau khi thấy kết quả.

## 7. Kết luận

Giả thuyết đã tối ưu không còn là "thử thêm họ mô hình nào", mà là
một phương trình ba thành phần có thể bác bỏ từng hạng bằng thí
nghiệm rẻ, kèm cổng thống kê đúng độ phân giải của khoảng cách cần
bù. Phần việc lý thuyết tới đây đã đủ để chạy; phần còn thiếu không
nằm ở ý tưởng mà ở phân công chính thức, artifact nếu muốn đi đường
cải tiến V8, và bằng chứng tự đo từ C-002 trở đi.
