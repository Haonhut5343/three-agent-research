# 3. Chờ chấm (74)

Đã có csv, chưa nộp hoặc chưa có điểm. Mỗi gói có `submission.csv`, `MO_TA.md` và `model.py`. Nộp xong và có điểm, gói tự chuyển sang thư mục 4. Số `OOF-...` trong tên thư mục là điểm OOF.

## Nên nộp, theo thứ tự nút nộp bài sẽ lấy (11)

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [X-470-5orders-own](1_NEN_NOP/01_OOF-chua-do_X-470-5orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.1': 9e-06, '5005.2': 4.1e-05, '5005.0': 2.1e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 4004, 5005, 11011, 12012, 14014 |
| [X-470-4orders-own](1_NEN_NOP/02_OOF-chua-do_X-470-4orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.1': 9e-06, '5005.2': 4.1e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014, 4004, 11011 |
| [x444-1orders-own](1_NEN_NOP/03_OOF-chua-do_x444-1orders-own/MO_TA.md) |  | +0.000029 trên các fold đã xong {'8008.0': 2.9e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 8008 |
| [X-470-3orders-own](1_NEN_NOP/04_OOF-chua-do_X-470-3orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.0': 2.1e-05, '5005.2': 4.1e-05, '5005.1': 9e-06} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 4004, 14014, 5005 |
| [X-470-2orders-own](1_NEN_NOP/05_OOF-chua-do_X-470-2orders-own/MO_TA.md) |  | +0.000024 trên các fold đã xong {'5005.1': 9e-06, '5005.0': 2.1e-05, '5005.2': 4.1e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 5005, 14014 |
| [P-531-o-to-gpt2](1_NEN_NOP/06_OOF-0.837688_P-531-o-to-gpt2/MO_TA.md) | 0.837688 | -0.000027 so với file gốc, cố ý lệch | P-11 riêng và hai GPT-2 |
| [P-531-o-to-split](1_NEN_NOP/07_OOF-0.837687_P-531-o-to-split/MO_TA.md) | 0.837687 | -0.000028 so với file gốc, cố ý lệch | P-11 riêng và hai transformer sinh |
| [P-531-o-to-early](1_NEN_NOP/08_OOF-0.837686_P-531-o-to-early/MO_TA.md) | 0.837686 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và 8 transformer nhỏ |
| [P-531-o-to-order2](1_NEN_NOP/09_OOF-0.837685_P-531-o-to-order2/MO_TA.md) | 0.837685 | -0.000030 so với file gốc, cố ý lệch | P-11 riêng và X-72 (GPT-2 thứ tự 2) |
| [P-531-o-to-x270](1_NEN_NOP/10_OOF-0.837685_P-531-o-to-x270/MO_TA.md) | 0.837685 | -0.000029 so với file gốc, cố ý lệch | P-11 riêng và X-270 (logit cộng tính Bayes) |
| [P-530-X-290](1_NEN_NOP/11_OOF-0.837679_P-530-X-290/MO_TA.md) | 0.837679 | -0.000035 so với P-11 riêng (S-19) | X-63, X-64, X-71, X-72, X-270 |

## Nộp được, nhưng gần giống một gói khác hoặc điểm OOF thấp hơn (45)

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [X-602-auc-all-mean](2_NOP_DUOC/01_OOF-0.837909_X-602-auc-all-mean/MO_TA.md) | 0.837909 | +0.000009 so với P-513-u6, 3/5 fold tăng, cận dưới 95% -0.000015 | kho model tự train và công khai như P-513-u6 |
| [X-605-mean-public](2_NOP_DUOC/02_OOF-0.837904_X-605-mean-public/MO_TA.md) | 0.837904 | +0.000004 so với P-513-u6, 5/5 fold tăng, cận dưới 95% +0.000000 | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
| [X-602-auc-all-t10-l0001](2_NOP_DUOC/03_OOF-0.837903_X-602-auc-all-t10-l0001/MO_TA.md) | 0.837903 | +0.000004 so với P-513-u6, 2/5 fold tăng, cận dưới 95% -0.000022 | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t04-l001](2_NOP_DUOC/04_OOF-0.837902_X-602-auc-all-t04-l001/MO_TA.md) | 0.837902 | +0.000002 so với P-513-u6, 3/5 fold tăng, cận dưới 95% -0.000027 | kho model tự train và công khai như P-513-u6 |
| [P-513-u6](2_NOP_DUOC/05_OOF-0.8379_P-513-u6/MO_TA.md) | 0.8379 | +0.000013 so với P-511-v4 (khoảng 95%: 0.000001 đến 0.000025, 5/5 folds), +0.000039 so với P-10 có model công khai (5 of 5) | 395 model: toàn bộ model tự train, X-72 và kho công khai |
| [P-511-v4](2_NOP_DUOC/06_OOF-0.837887_P-511-v4/MO_TA.md) | 0.837887 | +0.000025 so với P-10 có model công khai (khoảng 95%: 0.000006 đến 0.000045, 4/5 folds) | 394 model |
| [X-606-bag-all-half-u6](2_NOP_DUOC/07_OOF-0.837885_X-606-bag-all-half-u6/MO_TA.md) | 0.837885 | -0.000015 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000024 | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-all-rows](2_NOP_DUOC/08_OOF-0.837879_X-606-bag-all-rows/MO_TA.md) | 0.837879 | -0.000020 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000034 | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t10-l001](2_NOP_DUOC/09_OOF-0.837875_X-602-auc-all-t10-l001/MO_TA.md) | 0.837875 | -0.000025 so với P-513-u6, 1/5 fold tăng, cận dưới 95% -0.000040 | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-own-members](2_NOP_DUOC/10_OOF-0.837719_X-606-bag-own-members/MO_TA.md) | 0.837719 | +0.000005 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000007 | các model tự train như P-11 riêng |
| [X-606-bag-own-half-p11](2_NOP_DUOC/11_OOF-0.837719_X-606-bag-own-half-p11/MO_TA.md) | 0.837719 | +0.000005 so với P-11 riêng, 4/5 fold tăng, cận dưới 95% -0.000001 | các model tự train như P-11 riêng |
| [X-606-bag-own-rows](2_NOP_DUOC/12_OOF-0.837717_X-606-bag-own-rows/MO_TA.md) | 0.837717 | +0.000003 so với P-11 riêng, 4/5 fold tăng, cận dưới 95% -0.000003 | các model tự train như P-11 riêng |
| [X-602-auc-own-half-p11](2_NOP_DUOC/13_OOF-0.837716_X-602-auc-own-half-p11/MO_TA.md) | 0.837716 | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000003 | các model tự train như P-11 riêng |
| [X-605-mean-own](2_NOP_DUOC/14_OOF-0.837716_X-605-mean-own/MO_TA.md) | 0.837716 | +0.000001 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000004 | P-513-u6 (hoặc P-11 riêng) cùng file tốt nhất của X-601, X-602, X-603, X-606 |
| [X-602-auc-own-t10-l0001](2_NOP_DUOC/15_OOF-0.837715_X-602-auc-own-t10-l0001/MO_TA.md) | 0.837715 | +0.000001 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000008 | các model tự train như P-11 riêng |
| [X-602-auc-own-mean](2_NOP_DUOC/16_OOF-0.837715_X-602-auc-own-mean/MO_TA.md) | 0.837715 | +0.000000 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000008 | các model tự train như P-11 riêng |
| [X-601-greedy-own-half-p11](2_NOP_DUOC/17_OOF-0.83771_X-601-greedy-own-half-p11/MO_TA.md) | 0.83771 | -0.000005 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000016 | các model tự train như P-11 riêng |
| [X-602-auc-own-t04-l0001](2_NOP_DUOC/18_OOF-0.837709_X-602-auc-own-t04-l0001/MO_TA.md) | 0.837709 | -0.000006 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000020 | các model tự train như P-11 riêng |
| [P-510-own50](2_NOP_DUOC/19_OOF-0.837707_P-510-own50/MO_TA.md) | 0.837707 | +0.000052 so với P-10 riêng (5/5 folds), -0.000155 so với P-10 có model công khai | P-10 riêng và 6 model sinh |
| [X-602-auc-own-t04-l001](2_NOP_DUOC/20_OOF-0.837704_X-602-auc-own-t04-l001/MO_TA.md) | 0.837704 | -0.000011 so với P-11 riêng, 1/5 fold tăng, cận dưới 95% -0.000028 | các model tự train như P-11 riêng |
| [P-510-gen6](2_NOP_DUOC/21_OOF-0.837691_P-510-gen6/MO_TA.md) | 0.837691 | +0.000036 so với P-10 riêng, -0.000171 so với P-10 có model công khai | 6 model sinh |
| [X-602-auc-own-t10-l001](2_NOP_DUOC/22_OOF-0.837687_X-602-auc-own-t10-l001/MO_TA.md) | 0.837687 | -0.000028 so với P-11 riêng, 0/5 fold tăng, cận dưới 95% -0.000045 | các model tự train như P-11 riêng |
| [X-601-greedy-own](2_NOP_DUOC/23_OOF-0.837686_X-601-greedy-own/MO_TA.md) | 0.837686 | -0.000029 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000051 | các model tự train như P-11 riêng |
| [X-290](2_NOP_DUOC/24_OOF-0.837678_X-290/MO_TA.md) | 0.837678 | +0.000006 so với P-11 riêng, trọng số 0.2, 5/5 fold tăng, cận dưới 0.000000 | X-63, X-64, X-71, X-72, X-270 |
| [X-200](2_NOP_DUOC/25_OOF-0.837617_X-200/MO_TA.md) | 0.837617 | +0.000013 so với P-10 riêng, trọng số 0.3, 5/5 fold tăng, cận dưới +0.000001 | X-63, X-64, X-71 |
| [X-366-s7007](2_NOP_DUOC/26_OOF-0.835849_X-366-s7007/MO_TA.md) | 0.835849 | P-11 own at 0.1, folds 0 đến 3: -0.000010 (X-548) | GPT-2 small reads the short text (names as vectors, 3 epochs), column order 7007, five folds, own model |
| [X-550-own-b-2f](2_NOP_DUOC/27_OOF-chua-do_X-550-own-b-2f/MO_TA.md) |  | +0.000008 so với file gốc, đo trên fold 0 và 1 | P-11 riêng, X-71, X-72, X-431 thứ tự 5005 |
| [X-550-pub-a-2f](2_NOP_DUOC/28_OOF-chua-do_X-550-pub-a-2f/MO_TA.md) |  | -0.000006 so với file gốc, đo trên fold 0 và 1 | P-513-u6 và X-431 thứ tự 5005 |
| [X-550-pub-b-2f](2_NOP_DUOC/29_OOF-chua-do_X-550-pub-b-2f/MO_TA.md) |  | -0.000019 so với file gốc, đo trên fold 0 và 1 | P-513-u6, X-71, X-72, X-431 thứ tự 5005 |
| [X-550-pub-c-2f](2_NOP_DUOC/30_OOF-chua-do_X-550-pub-c-2f/MO_TA.md) |  | -0.000027 so với file gốc, đo trên fold 0 và 1 | S-22 và X-431 thứ tự 5005 |
| [X-612-x431s10010-own-w10](2_NOP_DUOC/31_OOF-chua-do_X-612-x431s10010-own-w10/MO_TA.md) |  | +0.000005 so với P-11 riêng, 2/5 fold tăng, cận dưới 95% -0.000015 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-612-x431s10010-own-w20](2_NOP_DUOC/32_OOF-chua-do_X-612-x431s10010-own-w20/MO_TA.md) |  | -0.000011 so với P-11 riêng, 0/5 fold tăng, cận dưới 95% -0.000050 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-612-x431s9009-own-w20](2_NOP_DUOC/33_OOF-chua-do_X-612-x431s9009-own-w20/MO_TA.md) |  | +0.000022 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000002 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-612-x431s10010-u6-w10](2_NOP_DUOC/34_OOF-chua-do_X-612-x431s10010-u6-w10/MO_TA.md) |  | -0.000010 so với P-513-u6, 0/5 fold tăng, cận dưới 95% -0.000030 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-612-x431s9009-u6-w10](2_NOP_DUOC/35_OOF-chua-do_X-612-x431s9009-u6-w10/MO_TA.md) |  | +0.000001 so với P-513-u6, 2/5 fold tăng, cận dưới 95% -0.000011 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-612-x431s9009-u6-w20](2_NOP_DUOC/36_OOF-chua-do_X-612-x431s9009-u6-w20/MO_TA.md) |  | -0.000018 so với P-513-u6, 1/5 fold tăng, cận dưới 95% -0.000042 | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-611-x610-own-w10](2_NOP_DUOC/37_OOF-chua-do_X-611-x610-own-w10/MO_TA.md) |  | -0.000002 so với P-11 riêng, 3/5 fold tăng, cận dưới 95% -0.000018 | P-11 riêng hoặc P-513-u6 cùng X-610 |
| [X-611-x610-u6-w10](2_NOP_DUOC/38_OOF-chua-do_X-611-x610-u6-w10/MO_TA.md) |  | -0.000013 so với P-513-u6, 2/5 fold tăng, cận dưới 95% -0.000029 | P-11 riêng hoặc P-513-u6 cùng X-610 |
| [X-470-2orders-public](2_NOP_DUOC/39_OOF-chua-do_X-470-2orders-public/MO_TA.md) |  | +0.000012 trên các fold đã xong {'5005.1': -3e-06, '5005.0': 6e-06, '5005.2': 3.4e-05} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 5005, 14014 |
| [X-470-3orders-public](2_NOP_DUOC/40_OOF-chua-do_X-470-3orders-public/MO_TA.md) |  | +0.000012 trên các fold đã xong {'5005.0': 6e-06, '5005.2': 3.4e-05, '5005.1': -3e-06} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 4004, 14014, 5005 |
| [x446-1orders-own](2_NOP_DUOC/41_OOF-chua-do_x446-1orders-own/MO_TA.md) |  | -0.000062 trên các fold đã xong {'16016.0': -6.2e-05} | P-11 riêng và GPT-2 X-470/X-431, thứ tự 16016 |
| [x446-1orders-public](2_NOP_DUOC/42_OOF-chua-do_x446-1orders-public/MO_TA.md) |  | -0.000061 trên các fold đã xong {'16016.0': -6.1e-05} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 16016 |
| [x444-1orders-public](2_NOP_DUOC/43_OOF-chua-do_x444-1orders-public/MO_TA.md) |  | +0.000015 trên các fold đã xong {'8008.0': 1.5e-05} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 8008 |
| [X-470-4orders-public](2_NOP_DUOC/44_OOF-chua-do_X-470-4orders-public/MO_TA.md) |  | +0.000012 trên các fold đã xong {'5005.0': 6e-06, '5005.1': -3e-06, '5005.2': 3.4e-05} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 5005, 14014, 4004, 11011 |
| [X-470-5orders-public](2_NOP_DUOC/45_OOF-chua-do_X-470-5orders-public/MO_TA.md) |  | +0.000012 trên các fold đã xong {'5005.1': -3e-06, '5005.2': 3.4e-05, '5005.0': 6e-06} | P-11 có model công khai và GPT-2 X-470/X-431, thứ tự 4004, 5005, 11011, 12012, 14014 |

## Không nên nộp (18)

| Gói | Điểm OOF | So với file gốc | Model đã dùng |
|---|---|---|---|
| [S-08-P-05](3_KHONG_NEN_NOP/01_OOF-0.837943_S-08-P-05/MO_TA.md) | 0.837943 | OOF hơi ảo, có model công khai dính nhãn | 27 model tự train và 419 model công khai (chưa lọc) |
| [S-18-M1-P10own-GPT2](3_KHONG_NEN_NOP/02_OOF-0.837939_S-18-M1-P10own-GPT2/MO_TA.md) | 0.837939 | OOF chỉ tính trên 4 fold, không so được | P-10 riêng và X-72 |
| [X-601-greedy-all-half-u6](3_KHONG_NEN_NOP/03_OOF-0.837862_X-601-greedy-all-half-u6/MO_TA.md) | 0.837862 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-606-bag-all-members](3_KHONG_NEN_NOP/04_OOF-0.837858_X-606-bag-all-members/MO_TA.md) | 0.837858 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-602-auc-all-t04-l0001](3_KHONG_NEN_NOP/05_OOF-0.837848_X-602-auc-all-t04-l0001/MO_TA.md) | 0.837848 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-d2](3_KHONG_NEN_NOP/06_OOF-0.837845_X-604-residual-d2/MO_TA.md) | 0.837845 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-linear](3_KHONG_NEN_NOP/07_OOF-0.837842_X-604-residual-linear/MO_TA.md) | 0.837842 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l003](3_KHONG_NEN_NOP/08_OOF-0.837839_X-603-gated-l003/MO_TA.md) | 0.837839 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-mean](3_KHONG_NEN_NOP/09_OOF-0.837838_X-604-residual-mean/MO_TA.md) | 0.837838 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-604-residual-d4](3_KHONG_NEN_NOP/10_OOF-0.837821_X-604-residual-d4/MO_TA.md) | 0.837821 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-601-greedy-all](3_KHONG_NEN_NOP/11_OOF-0.837767_X-601-greedy-all/MO_TA.md) | 0.837767 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l001](3_KHONG_NEN_NOP/12_OOF-0.837714_X-603-gated-l001/MO_TA.md) | 0.837714 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-mean](3_KHONG_NEN_NOP/13_OOF-0.837644_X-603-gated-mean/MO_TA.md) | 0.837644 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l0003](3_KHONG_NEN_NOP/14_OOF-0.837502_X-603-gated-l0003/MO_TA.md) | 0.837502 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-603-gated-l0001](3_KHONG_NEN_NOP/15_OOF-0.837278_X-603-gated-l0001/MO_TA.md) | 0.837278 | kém file gốc, không nên nộp | kho model tự train và công khai như P-513-u6 |
| [X-612-x431s10010-u6-w20](3_KHONG_NEN_NOP/16_OOF-chua-do_X-612-x431s10010-u6-w20/MO_TA.md) |  | kém file gốc, không nên nộp | P-11 riêng hoặc P-513-u6 cùng GPT-2 X-461 |
| [X-611-x610-own-w20](3_KHONG_NEN_NOP/17_OOF-chua-do_X-611-x610-own-w20/MO_TA.md) |  | kém file gốc, không nên nộp | P-11 riêng hoặc P-513-u6 cùng X-610 |
| [X-611-x610-u6-w20](3_KHONG_NEN_NOP/18_OOF-chua-do_X-611-x610-u6-w20/MO_TA.md) |  | kém file gốc, không nên nộp | P-11 riêng hoặc P-513-u6 cùng X-610 |
