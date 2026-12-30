# Dây chuyền train và nộp bài S6E12

Thư mục này để bạn tự train và tự nộp khi không có Claude. Cuộc thi đóng lúc **06:59 sáng 1/1/2027** (giờ Việt Nam).

## Bốn thư mục, theo trạng thái

Mỗi model chỉ nằm ở **một** thư mục và tự chuyển sang thư mục kế tiếp khi xong bước đó.

| Thư mục | Trạng thái | Chuyển đi khi |
|---|---|---|
| [1_CHO_TRAIN](1_CHO_TRAIN/README.md) | Chờ train (hoặc đang train) | Train xong |
| [2_CHO_CHAY_TEST](2_CHO_CHAY_TEST/README.md) | Đã train, chưa ra csv | Có file csv |
| [3_CHO_CHAM](3_CHO_CHAM/README.md) | Có csv, chưa nộp hoặc chưa có điểm | Nộp xong và có điểm |
| [4_DA_CHAM](4_DA_CHAM/README.md) | Đã nộp, có điểm | Ở lại |

Mỗi gói ở thư mục 3 và 4 có:
- `submission.csv`: file nộp thẳng được.
- `MO_TA.md`: giả thuyết, cách làm, model đã dùng, điểm.
- `model.py`: mã đã tạo ra file.
- `DIEM_PUBLIC_0.838xx.txt`: chỉ có ở thư mục 4.

Tên thư mục đã ghi sẵn điểm, ví dụ `01_0.83897_P-530-t-mix-gpt` là hạng 1, public 0.83897. Thư mục 3 chia ba nhóm: `1_NEN_NOP` (xếp theo thứ tự nên nộp), `2_NOP_DUOC`, `3_KHONG_NEN_NOP`. Mở `README.md` trong mỗi thư mục để xem bảng tổng hợp.

Ngoài bốn thư mục còn có:
- [THU_VIEN_MODEL](THU_VIEN_MODEL/README.md): các model đơn đã train và đã chạy test từ trước, là thành phần bên trong các gói. Dùng để tra cứu, không phải hàng đợi.
- [GIA_THUYET.md](GIA_THUYET.md): ý tưởng đã thử, đang thử, chưa thử.

Trên Kaggle có một bản sao trong data set riêng: **https://www.kaggle.com/datasets/mytivi268/s6e12-packages**. Mạng đã train (file `.pt`) nặng nên chỉ nằm trên Kaggle, link ghi trong `MO_TA.md`.

## Train

**Model GPT-2 (Colab, đây là phần đáng chạy nhất)**

1. Mở notebook Colab bạn vẫn dùng, hoặc [TRAIN_COLAB.ipynb](TRAIN_COLAB.ipynb) (tải về rồi vào Colab chọn File, Upload notebook).
2. Runtime, Change runtime type: chọn A100, không có thì L4, không có nữa thì T4.
3. Bấm ▶. Để tab mở, máy không ngủ.
4. Tốt khi sau 5 phút thấy dòng `START x470-code:...`. Mỗi model khoảng 5 giờ trên T4. Xong model này máy tự sang model kế tiếp, tự ghép với file tốt nhất và tự đưa lên Kaggle.
5. Nếu máy bị ngắt, bấm ▶ lại. Trạng thái được lưu khoảng 20 phút một lần, máy mới chạy tiếp từ đó.

**Model CPU (Kaggle, miễn phí)**

Không phải làm gì. Nút [Pipeline](https://github.com/Haonhut5343/three-agent-research/actions/workflows/pipeline.yml) tự chạy 2 giờ một lần trong ngày 30 và 31/12: xem model nào xong, đẩy model kế tiếp lên Kaggle, đóng gói csv, chuyển model sang thư mục kế tiếp. Muốn chạy ngay: mở link, bấm **Run workflow**.

## Nộp bài

Mỗi ngày 5 lượt, đếm lại lúc 07:00 sáng. Có hai cách:

1. **Bằng nút.** Mở [Upload ready files](https://github.com/Haonhut5343/three-agent-research/actions/workflows/upload-ready.yml), bấm **Run workflow**.
   - Để trống ô `packages`: nộp lần lượt theo bảng "Nên nộp" của [3_CHO_CHAM](3_CHO_CHAM/README.md) cho đến khi hết 5 lượt.
   - Hoặc gõ tên gói, ví dụ `P-511-v4 X-200`: chỉ nộp đúng những gói đó.
2. **Bằng tay.** Mở `3_CHO_CHAM/1_NEN_NOP`, chọn gói trên cùng, tải `submission.csv`, nộp trên trang cuộc thi. Ghi tên gói vào ô mô tả ở đầu ô, để dây chuyền nhận ra và chuyển gói sang thư mục 4.

**Trước 06:59 sáng 1/1:** vào trang Submissions của cuộc thi, tích chọn 2 file cuối cùng. Nên chọn một file có model công khai (đang tốt nhất: `P-530-t-mix-gpt`, public 0.83897) và một file chỉ gồm model tự train (`S-19-P-11-own`, public 0.83896), để hai file khác nhau.

## Đọc điểm thế nào

- **OOF** là điểm trên các dòng model chưa từng thấy. Tin số này hơn điểm public.
- Chênh lệch 0.00001 đến 0.00002 trên public là nhiễu. Đừng bỏ một file tốt vì public thấp hơn chút xíu.
- Gói có ghi "Lưu ý" thì điểm OOF không so được với gói khác.

## Thêm model mới

1. Viết file `.py` trong `EXEC/kernels/`. File phải ghi ra `<tên>_result.json` giống `x602_meta.py`.
2. Thêm một mục vào `hang_doi` trong `queue.json`: giả thuyết, cách làm, file mã, nơi chạy. Mục nằm trên được chạy trước.
3. Bấm nút Pipeline.

Với GPT-2 chỉ cần một số seed mới: thêm `x470-code:21021.9` vào dòng `QUEUE` của `EXEC/colab_run.py` và một mục tương tự vào `queue.json`. Mỗi nghìn là một thứ tự cột khác.

## Khi có lỗi

| Thấy gì | Làm gì |
|---|---|
| Model ghi "lỗi, xem log" | Mở kernel cùng tên trên Kaggle, xem Logs. Sửa mã rồi đẩy lại, hoặc xóa mục đó khỏi `queue.json` |
| Pipeline báo đỏ | Bấm Run workflow lần nữa. Chạy lại không làm hỏng gì |
| Colab báo không có GPU | Chọn loại máy thấp hơn. T4 gần như luôn có |
| Nút nộp bài báo `uploads today` | Hết 5 lượt, chờ 07:00 sáng |
