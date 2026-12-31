# Nên nộp, theo thứ tự nút nộp bài sẽ lấy (11)

> **Chú thích (gói 03 đến 11):** Vẫn so sánh bình thường, nhưng không dùng các model từ gói 03 đến 11 để nộp.

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [X-470-4orders-own](01_OOF-chua-do_X-470-4orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.1': 9e-06, '5005.2': 4.1e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014, 4004, 11011 |
| [x444-1orders-own](02_OOF-chua-do_x444-1orders-own/MO_TA.md) |  | +0.000029 trên các fold đã xong {'8008.0': 2.9e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 8008 |
| [X-470-3orders-own](03_OOF-chua-do_X-470-3orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.2': 4.1e-05, '5005.1': 9e-06} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 4004, 14014, 5005 *(vẫn so sánh bình thường, không dùng để nộp)* |
| [X-470-2orders-own](04_OOF-chua-do_X-470-2orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.1': 9e-06, '5005.0': 2.1e-05, '5005.2': 4.1e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014 *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-531-o-to-gpt2](05_OOF-0.837688_P-531-o-to-gpt2/MO_TA.md) | 0.837688 | -0.000027 so với file gốc, cố ý lệch | P-11 riêng và hai GPT-2 *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-531-o-to-split](06_OOF-0.837687_P-531-o-to-split/MO_TA.md) | 0.837687 | -0.000028 so với file gốc, cố ý lệch | P-11 riêng và hai transformer sinh *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-531-o-to-early](07_OOF-0.837686_P-531-o-to-early/MO_TA.md) | 0.837686 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và 8 transformer nhỏ *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-531-o-to-order2](08_OOF-0.837685_P-531-o-to-order2/MO_TA.md) | 0.837685 | -0.000030 so với file gốc, cố ý lệch | P-11 riêng và X-72 (GPT-2 thứ tự 2) *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-531-o-to-x270](09_OOF-0.837685_P-531-o-to-x270/MO_TA.md) | 0.837685 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và X-270 (logit cộng tính Bayes) *(vẫn so sánh bình thường, không dùng để nộp)* |
| [P-530-X-290](10_OOF-0.837679_P-530-X-290/MO_TA.md) | 0.837679 | -0.000035 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270 *(vẫn so sánh bình thường, không dùng để nộp)* |
| [AG-LLM-10000W](11_OOF-0.802157_AG-LLM-10000W/MO_TA.md) | 0.802157 | Public LB 0.80377 — Thực nghiệm Hướng A (Zero-shot 10000 trọng số, không fit trên y) | Công thức suy luận HR của Antigravity *(vẫn so sánh bình thường, không dùng để nộp)* |
