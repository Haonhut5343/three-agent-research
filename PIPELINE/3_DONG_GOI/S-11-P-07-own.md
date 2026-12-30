# S-11-P-07-own

**Giả thuyết:** Tách số thập phân thành phần nguyên và phần lẻ giúp transformer sinh đọc đúng chỗ tỉ lệ nghỉ việc nhảy bậc. Thêm nó vào stack riêng.

**Cách làm:** Ridge 0.0001, chỉ model tự train.

**Model đã dùng:** 31 model tự train, model mới là X-63

| | |
|---|---|
| Điểm OOF | 0.837493 |
| So với file gốc | không đo |
| Đã nộp chưa | S-11, public 0.83881 |
| File gốc trên Kaggle | kernel mytivi268/p07-s6e12, file p07_own_0.0001_test.csv |
| sha256 | e5a7a00b84114151e52533428e193bcfcc0e743d865735eac820fed585d36e6f |
| Mã nguồn | EXEC/kernels/p07.py |

Trong gói: `submission.csv` (nộp thẳng được), `model.py` (mã đã tạo ra file), `MO_TA.md`, và `result.json` nếu có (trọng số, điểm từng fold).
