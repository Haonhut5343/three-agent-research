# Nên nộp, theo thứ tự nút nộp bài sẽ lấy (10)

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [X-612-x431s9009-own-w10](01_OOF-chua-do_X-612-x431s9009-own-w10/MO_TA.md) |  | +0.000022 so với P-11 riêng, 5/5 fold tăng, cận dưới 95% +0.000009 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [P-530-o-core](02_OOF-0.837707_P-530-o-core/MO_TA.md) | 0.837707 | -0.000007 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270, X-23, X-26, X-28 |
| [P-531-o-to-order1](03_OOF-0.83769_P-531-o-to-order1/MO_TA.md) | 0.83769 | -0.000025 so với file gốc, cố ý lệch | P-11 riêng và X-71 (GPT-2 thứ tự 1) |
| [P-531-o-to-nets](04_OOF-0.83769_P-531-o-to-nets/MO_TA.md) | 0.83769 | -0.000025 so với file gốc, cố ý lệch | P-11 riêng và ba mạng nhỏ |
| [P-531-o-to-gpt2](05_OOF-0.837688_P-531-o-to-gpt2/MO_TA.md) | 0.837688 | -0.000027 so với file gốc, cố ý lệch | P-11 riêng và hai GPT-2 |
| [P-531-o-to-split](06_OOF-0.837687_P-531-o-to-split/MO_TA.md) | 0.837687 | -0.000028 so với file gốc, cố ý lệch | P-11 riêng và hai transformer sinh |
| [P-531-o-to-early](07_OOF-0.837686_P-531-o-to-early/MO_TA.md) | 0.837686 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và 8 transformer nhỏ |
| [P-531-o-to-order2](08_OOF-0.837685_P-531-o-to-order2/MO_TA.md) | 0.837685 | -0.000030 so với file gốc, cố ý lệch | P-11 riêng và X-72 (GPT-2 thứ tự 2) |
| [P-531-o-to-x270](09_OOF-0.837685_P-531-o-to-x270/MO_TA.md) | 0.837685 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và X-270 (logit cộng tính Bayes) |
| [P-530-X-290](10_OOF-0.837679_P-530-X-290/MO_TA.md) | 0.837679 | -0.000035 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270 |
