# S-10-X-63

**Trạng thái:** đã chấm, public **0.83864** (lượt S-10, 26/12 11:48)

**Giả thuyết:** Tách số thập phân thành phần nguyên và phần lẻ giúp transformer sinh đọc đúng chỗ tỉ lệ nghỉ việc nhảy bậc. Một model đứng một mình đã hơn stack của 30 model.

**Cách làm:** Transformer sinh nhỏ, 4 mạng mỗi fold, 4 thứ tự cột mỗi mạng.

**Model đã dùng:** X-63

| | |
|---|---|
| Điểm OOF | 0.83728 |
| So với file gốc | không đo |
| File gốc trên Kaggle | data set mytivi268/s6e12-x63, file x63_gentf_split_test.csv |
| sha256 | 253ca3af1eb91d1c2f6f7041147dde27ae095b974b6cc8d55839fe886dcf295b |
| Mã nguồn | EXEC/models/x63.py |

File nộp `submission.csv` nằm trong data set https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `4_DA_CHAM/S-10-X-63`, cùng `model.py` (mã đã tạo ra file) và `result.json` nếu có.
