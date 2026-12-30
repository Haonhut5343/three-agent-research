# 2. Chờ chạy test (4)

Model đã train xong nhưng chưa ra file csv. Chạy test xong thì gói csv xuất hiện ở thư mục 3.

| Model | Kết quả train | Xong lúc | Bước chạy test |
|---|---|---|---|
| [X-610-f0: Túi transformer rất nhỏ trên CPU, fold 0](X-610-f0/MO_TA.md) | fold đơn, AUC [0.83609] | 30/12 22:40 | X-611, tự chạy |
| [X-610-f1: Túi transformer rất nhỏ trên CPU, fold 1](X-610-f1/MO_TA.md) | fold đơn, AUC [0.836081] | 31/12 00:07 | X-611, tự chạy |
| [X-610-f3: Túi transformer rất nhỏ trên CPU, fold 3](X-610-f3/MO_TA.md) | fold đơn, AUC [0.836918] | 31/12 00:57 | X-611, tự chạy |
| [X-610-f4: Túi transformer rất nhỏ trên CPU, fold 4](X-610-f4/MO_TA.md) | fold đơn, AUC [0.835538] | 31/12 00:57 | X-611, tự chạy |

## Bước chạy test đang xếp hàng

| Bước | Việc | Chờ | Trạng thái |
|---|---|---|---|
| X-611 | Đo và ghép X-610: Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. | 4/5 phần đã train (X-610-f0, X-610-f1, X-610-f2, X-610-f3, X-610-f4) | chờ |
| X-612 | Đo và ghép GPT-2 train trên TPU: Trộn trọng số cố định 0.1 và 0.2 vào P-11 riêng và P-513-u6, đo trên các fold đã xong. | 0/1 phần đã train (X-461) | chờ |
