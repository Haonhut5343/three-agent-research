# Model chờ train, theo thứ tự

Máy lấy từ trên xuống. Dòng "Kaggle CPU" tự chạy, dòng "Colab" chạy khi notebook Colab được bấm ▶.

| # | Model | Trạng thái | Chạy ở đâu | Số giờ | Kỳ vọng |
|---|---|---|---|---|---|
| 1 | [X-610-f0: Túi transformer rất nhỏ trên CPU, fold 0](X-610/MO_TA.md) | đang train | Kaggle CPU, tự chạy | 11 | thấp, 0 đến +0.00001, nhưng CPU miễn phí |
| 2 | [X-610-f1: Túi transformer rất nhỏ trên CPU, fold 1](X-610/MO_TA.md) | đang train | Kaggle CPU, tự chạy | 11 | thấp, 0 đến +0.00001, nhưng CPU miễn phí |
| 3 | [X-610-f2: Túi transformer rất nhỏ trên CPU, fold 2](X-610/MO_TA.md) | đang train | Kaggle CPU, tự chạy | 11 | thấp, 0 đến +0.00001, nhưng CPU miễn phí |
| 4 | [X-610-f3: Túi transformer rất nhỏ trên CPU, fold 3](X-610/MO_TA.md) | đang train | Kaggle CPU, tự chạy | 11 | thấp, 0 đến +0.00001, nhưng CPU miễn phí |
| 5 | [X-610-f4: Túi transformer rất nhỏ trên CPU, fold 4](X-610/MO_TA.md) | đang train | Kaggle CPU, tự chạy | 11 | thấp, 0 đến +0.00001, nhưng CPU miễn phí |
| 6 | [X-611: Đo và ghép X-610](X-611/MO_TA.md) | chờ | Kaggle CPU, tự chạy | 0.1 | chỉ để đo |
| 7 | [X-470-s5005-f2: GPT-2, thứ tự cột 5005, fold 2, kèm thử fine-tuning](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | thứ tự 5005 đã có 2 fold, đo được +0.00001 đến +0.00002 trên blend riêng |
| 8 | [X-470-s14014-f9: GPT-2, thứ tự cột 14014, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 9 | [X-470-s4004-f9: GPT-2, thứ tự cột 4004, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 10 | [X-470-s11011-f9: GPT-2, thứ tự cột 11011, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 11 | [X-470-s12012-f9: GPT-2, thứ tự cột 12012, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 12 | [X-470-s15015-f9: GPT-2, thứ tự cột 15015, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 13 | [X-470-s17017-f9: GPT-2, thứ tự cột 17017, học trên tất cả các dòng](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | mỗi thứ tự mới khoảng +0.00002 cho blend riêng, giảm dần |
| 14 | [X-470-s5005-f3: GPT-2, thứ tự cột 5005, fold 3](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | hoàn thiện điểm OOF của thứ tự 5005 |
| 15 | [X-470-s5005-f4: GPT-2, thứ tự cột 5005, fold 4](X-470/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 5 (T4) | hoàn thiện điểm OOF của thứ tự 5005 |
| 16 | [X-444: DistilGPT2](X-444/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 2 (T4) | chưa biết, chưa ai thử trên dữ liệu này |
| 17 | [X-446: Pythia-70m](X-446/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 1.5 (T4) | chưa biết |
| 18 | [X-445: GPT-2 medium](X-445/MO_TA.md) | chờ | Colab, bấm ▶ | khoảng 4 (A100), quá lâu trên T4 | chưa biết, chỉ chạy khi có A100 hoặc L4 |
