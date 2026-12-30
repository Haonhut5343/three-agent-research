# 3. Chờ chấm (54)

Đã có csv, chưa nộp hoặc chưa có điểm. Mỗi gói có `MO_TA.md` và `model.py`. File csv: https://www.kaggle.com/datasets/mytivi268/s6e12-packages, thư mục `3_CHO_CHAM`. Nộp xong và có điểm, gói tự chuyển sang thư mục 4.

## Nên nộp, theo thứ tự nút nộp bài sẽ lấy (9)

| Thứ tự | Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|---|
| 1 | [P-530-o-core](P-530-o-core/MO_TA.md) | 0.837707 | -0.000007 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270, X-23, X-26, X-28 |
| 2 | [P-531-o-to-order1](P-531-o-to-order1/MO_TA.md) | 0.83769 | -0.000025 so với file gốc, cố ý lệch | P-11 riêng và X-71 (GPT-2 thứ tự 1) |
| 3 | [P-531-o-to-nets](P-531-o-to-nets/MO_TA.md) | 0.83769 | -0.000025 so với file gốc, cố ý lệch | P-11 riêng và ba mạng nhỏ |
| 4 | [P-531-o-to-gpt2](P-531-o-to-gpt2/MO_TA.md) | 0.837688 | -0.000027 so với file gốc, cố ý lệch | P-11 riêng và hai GPT-2 |
| 5 | [P-531-o-to-split](P-531-o-to-split/MO_TA.md) | 0.837687 | -0.000028 so với file gốc, cố ý lệch | P-11 riêng và hai transformer sinh |
| 6 | [P-531-o-to-early](P-531-o-to-early/MO_TA.md) | 0.837686 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và 8 transformer nhỏ |
| 7 | [P-531-o-to-order2](P-531-o-to-order2/MO_TA.md) | 0.837685 | -0.000030 so với file gốc, cố ý lệch | P-11 riêng và X-72 (GPT-2 thứ tự 2) |
| 8 | [P-531-o-to-x270](P-531-o-to-x270/MO_TA.md) | 0.837685 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và X-270 (logit cộng tính Bayes) |
| 9 | [P-530-X-290](P-530-X-290/MO_TA.md) | 0.837679 | -0.000035 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270 |

## Nộp được, nhưng gần giống một gói khác hoặc điểm OOF thấp hơn (30)

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [X-602-auc-all-mean](X-602-auc-all-mean/MO_TA.md) | 0.837909 | +0.000009 so với P-513-u6, 3/5 fold tăng, cận dưới 95% -0.000015 | kho model tự train và công khai như P-513-u6 |
| [X-605-mean-public](X-605-mean-public/MO_TA.md) | 0.837904 | +0.000004 so với P-513-u6, 5/5 fold tăng, cận dưới 95% +0.000000 | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
| [X-602-auc-all-t10-l0001](X-602-auc-all-t10-l0001/MO_TA.md) | 0.837903 | +0.000004 so với P-513-u6, 2/5 fold tăng, cận dưới 95% -0.000022 | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t04-l001](X-602-auc-all-t04-l001/MO_TA.md) | 0.837902 | +0.000002 so với P-513-u6, 3/5 fold tăng, cận dưới 95% -0.000027 | kho model tự train và công khai như P-513-u6 |
| [P-513-u6](P-513-u6/MO_TA.md) | 0.8379 | +0.000013 so với P-511-v4 (khoảng 95%: 0.000001 đến 0.000025, 5/5 folds), +0.000039 so với P-10 có model công khai (5 of 5) | 395 model: toàn bộ model tự train, X-72 và kho công khai |
| [P-511-v4](P-511-v4/MO_TA.md) | 0.837887 | +0.000025 so với P-10 có model công khai (khoảng 95%: 0.000006 đến 0.000045, 4/5 folds) | 394 model |
| [X-606-bag-all-half-u6](X-606-bag-all-half-u6/MO_TA.md) | 0.837885 | -0.000015 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000024 | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-all-rows](X-606-bag-all-rows/MO_TA.md) | 0.837879 | -0.000020 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000034 | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t10-l001](X-602-auc-all-t10-l001/MO_TA.md) | 0.837875 | -0.000025 so với P-513-u6, 1/5 fold tăng, cận dưới 95% -0.000040 | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-own-members](X-606-bag-own-members/MO_TA.md) | 0.837719 | +0.000005 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000007 | các model tự train như P-11 riêng |
| [X-606-bag-own-half-p11](X-606-bag-own-half-p11/MO_TA.md) | 0.837719 | +0.000005 so với P-11 riêng, 4/5 fold tăng, cận dưới 95% -0.000001 | các model tự train như P-11 riêng |
| [X-606-bag-own-rows](X-606-bag-own-rows/MO_TA.md) | 0.837717 | +0.000003 so với P-11 riêng, 4/5 fold tăng, cận dưới 95% -0.000003 | các model tự train như P-11 riêng |
| [X-602-auc-own-half-p11](X-602-auc-own-half-p11/MO_TA.md) | 0.837716 | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000003 | các model tự train như P-11 riêng |
| [X-605-mean-own](X-605-mean-own/MO_TA.md) | 0.837716 | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000004 | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
| [X-602-auc-own-t10-l0001](X-602-auc-own-t10-l0001/MO_TA.md) | 0.837715 | +0.000001 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000008 | các model tự train như P-11 riêng |
| [X-602-auc-own-mean](X-602-auc-own-mean/MO_TA.md) | 0.837715 | +0.000000 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000008 | các model tự train như P-11 riêng |
| [X-601-greedy-own-half-p11](X-601-greedy-own-half-p11/MO_TA.md) | 0.83771 | -0.000005 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000016 | các model tự train như P-11 riêng |
| [X-602-auc-own-t04-l0001](X-602-auc-own-t04-l0001/MO_TA.md) | 0.837709 | -0.000006 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000020 | các model tự train như P-11 riêng |
| [P-510-own50](P-510-own50/MO_TA.md) | 0.837707 | +0.000052 so với P-10 riêng (5/5 folds), -0.000155 so với P-10 có model công khai | P-10 riêng và 6 model sinh |
| [X-602-auc-own-t04-l001](X-602-auc-own-t04-l001/MO_TA.md) | 0.837704 | -0.000011 so với P-11 riêng, 1/5 fold tăng, cận dưới 95% -0.000028 | các model tự train như P-11 riêng |
| [P-510-gen6](P-510-gen6/MO_TA.md) | 0.837691 | +0.000036 so với P-10 riêng, -0.000171 so với P-10 có model công khai | 6 model sinh |
| [X-602-auc-own-t10-l001](X-602-auc-own-t10-l001/MO_TA.md) | 0.837687 | -0.000028 so với P-11 riêng, 0/5 fold tăng, cận dưới 95% -0.000045 | các model tự train như P-11 riêng |
| [X-601-greedy-own](X-601-greedy-own/MO_TA.md) | 0.837686 | -0.000029 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000051 | các model tự train như P-11 riêng |
| [X-290](X-290/MO_TA.md) | 0.837678 | +0.000006 so với P-11 riêng, trọng số 0.2, 5/5 fold tăng, cận dưới 0.000000 | X-63, X-64, X-71, X-72, X-270 |
| [X-200](X-200/MO_TA.md) | 0.837617 | +0.000013 so với P-10 riêng, trọng số 0.3, 5/5 fold tăng, cận dưới +0.000001 | X-63, X-64, X-71 |
| [X-366-s7007](X-366-s7007/MO_TA.md) | 0.835849 | P-11 own at 0.1, folds 0 đến 3: -0.000010 (X-548) | GPT-2 small reads the short text (names as vectors, 3 epochs), column order 7007, five folds, own model |
| [X-550-own-b-2f](X-550-own-b-2f/MO_TA.md) |  | +0.000008 so với file gốc, đo trên fold 0 và 1 | P-11 riêng, X-71, X-72, X-431 thứ tự 5005 |
| [X-550-pub-a-2f](X-550-pub-a-2f/MO_TA.md) |  | -0.000006 so với file gốc, đo trên fold 0 và 1 | P-513-u6 và X-431 thứ tự 5005 |
| [X-550-pub-b-2f](X-550-pub-b-2f/MO_TA.md) |  | -0.000019 so với file gốc, đo trên fold 0 và 1 | P-513-u6, X-71, X-72, X-431 thứ tự 5005 |
| [X-550-pub-c-2f](X-550-pub-c-2f/MO_TA.md) |  | -0.000027 so với file gốc, đo trên fold 0 và 1 | S-22 và X-431 thứ tự 5005 |

## Không nên nộp (15)

| Gói | Điểm OOF | Lý do | Model đã dùng |
|---|---|---|---|
| [S-08-P-05](S-08-P-05/MO_TA.md) | 0.837943 | OOF hơi ảo, có model công khai dính nhãn | 27 model tự train và 419 model công khai (chưa lọc) |
| [S-18-M1-P10own-GPT2](S-18-M1-P10own-GPT2/MO_TA.md) | 0.837939 | OOF chỉ tính trên 4 fold, không so được | P-10 riêng và X-72 |
| [X-601-greedy-all-half-u6](X-601-greedy-all-half-u6/MO_TA.md) | 0.837862 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-all-members](X-606-bag-all-members/MO_TA.md) | 0.837858 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t04-l0001](X-602-auc-all-t04-l0001/MO_TA.md) | 0.837848 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-d2](X-604-residual-d2/MO_TA.md) | 0.837845 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-linear](X-604-residual-linear/MO_TA.md) | 0.837842 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l003](X-603-gated-l003/MO_TA.md) | 0.837839 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-mean](X-604-residual-mean/MO_TA.md) | 0.837838 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-d4](X-604-residual-d4/MO_TA.md) | 0.837821 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-601-greedy-all](X-601-greedy-all/MO_TA.md) | 0.837767 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l001](X-603-gated-l001/MO_TA.md) | 0.837714 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-mean](X-603-gated-mean/MO_TA.md) | 0.837644 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l0003](X-603-gated-l0003/MO_TA.md) | 0.837502 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l0001](X-603-gated-l0001/MO_TA.md) | 0.837278 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
