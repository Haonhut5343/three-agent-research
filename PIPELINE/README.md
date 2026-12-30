# Dây chuyền train và nộp bài S6E12

Thư mục này để bạn tự train và tự nộp khi không có Claude. Cuộc thi đóng lúc **06:59 sáng 1/1/2027** (giờ Việt Nam).

## Ba thư mục

| Thư mục | Có gì |
|---|---|
| [1_CHO_TRAIN](1_CHO_TRAIN/HANG_DOI.md) | Model chờ train, xếp theo thứ tự. Mỗi model có `MO_TA.md` (giả thuyết, cách làm, lệnh, số giờ) và `model.py` |
| [2_DA_TRAIN](2_DA_TRAIN/MUC_LUC.md) | Model đã train: giả thuyết, điểm, mã nguồn, nơi để mạng đã train |
| [3_DONG_GOI](3_DONG_GOI/MUC_LUC.md) | Gói nộp: file csv, model đã dùng, giả thuyết, điểm |

Ý tưởng đã thử và chưa thử nằm ở [GIA_THUYET.md](GIA_THUYET.md).

File csv và mạng đã train nặng và lấy từ dữ liệu cuộc thi, nên để trong data set riêng trên Kaggle, không để trên GitHub: **https://www.kaggle.com/datasets/mytivi268/s6e12-packages**. Mỗi gói là một thư mục gồm `submission.csv`, `MO_TA.md`, `model.py`.

## Train

**Model GPT-2 (Colab, đây là phần đáng chạy nhất)**

1. Mở notebook Colab bạn vẫn dùng, hoặc [TRAIN_COLAB.ipynb](TRAIN_COLAB.ipynb) (tải về rồi vào Colab chọn File, Upload notebook).
2. Runtime, Change runtime type: chọn A100, không có thì L4, không có nữa thì T4.
3. Bấm ▶. Để tab mở, máy không ngủ.
4. Tốt khi sau 5 phút thấy dòng `START x470-code:...`. Mỗi model khoảng 5 giờ trên T4. Xong model này máy tự sang model kế tiếp, tự ghép với file tốt nhất và tự đưa lên Kaggle.
5. Nếu máy bị ngắt, bấm ▶ lại. Trạng thái được lưu khoảng 20 phút một lần, máy mới chạy tiếp từ đó.

**Model CPU (Kaggle, miễn phí)**

Không phải làm gì. Nút [Pipeline](https://github.com/Haonhut5343/three-agent-research/actions/workflows/pipeline.yml) tự chạy 2 giờ một lần trong ngày 30 và 31/12: xem model nào xong, đẩy model kế tiếp lên Kaggle, đóng gói csv, cập nhật ba thư mục. Muốn chạy ngay: mở link, bấm **Run workflow**.

## Nộp bài

Mỗi ngày 5 lượt, đếm lại lúc 07:00 sáng. Có hai cách:

1. **Bằng nút.** Mở [Upload ready files](https://github.com/Haonhut5343/three-agent-research/actions/workflows/upload-ready.yml), bấm **Run workflow**.
   - Để trống ô `packages`: nộp lần lượt theo cột "Thứ tự nộp" của [3_DONG_GOI](3_DONG_GOI/MUC_LUC.md) cho đến khi hết 5 lượt.
   - Hoặc gõ tên gói, ví dụ `P-511-v4 X-200`: chỉ nộp đúng những gói đó.
2. **Bằng tay.** Vào data set `s6e12-packages`, mở thư mục gói, tải `submission.csv`, nộp trên trang cuộc thi. Ghi tên gói vào ô mô tả để dây chuyền nhận ra gói đã nộp.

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
