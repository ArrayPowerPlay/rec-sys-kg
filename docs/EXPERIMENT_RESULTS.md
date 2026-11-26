<!--
EXPERIMENT_RESULTS.md - kết quả CÔ ĐỌNG: bảng các metric theo run (mean ± std khi có 3 seed), cách đọc, kết luận ablation và giải thích từng hàng.
Nhật ký chi tiết (cấu hình từng run, đường học, sự cố, kiểm tra sức khỏe) nằm ở docs/EXPERIMENT_LOG.md.
Bảng được tạo bằng: python scripts/server/results_tables.py
-->

# EXPERIMENT_RESULTS.md - kết quả

Cập nhật: 2026-11-26 (12 run ablation và run full đã xong). Mọi số là **full-ranking** (xếp hạng toàn bộ item, bỏ item đã nghe ở tập trước), trung bình theo user. Bảng do `python scripts/server/results_tables.py` tạo từ file kết quả của từng run, không gõ tay. Số user: 669 (valid), 698 (test).

**Cách đọc:**
- Run có 3 seed (2020, 2021, 2022) ghi dạng **trung bình ± std**; run chỉ có 1 seed ghi một giá trị.
- **Valid** là điểm của checkpoint tốt nhất theo NDCG@10 valid (checkpoint được chọn theo chỉ số này nên valid hơi lạc quan). **Test** chỉ chấm cho base, LightGCN và Pop; các biến thể ablation chưa chấm test vì không biến thể nào được chọn thay base.
- Valid cao hơn test nhiều (0,09 so với 0,05) vì hai tập khác giai đoạn và khác số user; chỉ so các mô hình với nhau **trong cùng một tập**, không đọc số valid như dự báo cho test.

**Std theo mẫu là gì:** std đo các seed lệch nhau bao nhiêu quanh trung bình. Có hai cách chia: chia cho n (coi 3 seed là toàn bộ các seed có thể có) hoặc chia cho n−1 (coi 3 seed chỉ là một **mẫu** nhỏ lấy từ vô số seed có thể có). File này dùng cách **chia cho n−1 ("std theo mẫu")**, vì mẫu nhỏ hay cho độ lệch thấp hơn thực tế nên cách này an toàn hơn. Ví dụ valid NDCG@10 của base: 0,0915 / 0,0908 / 0,0892, trung bình 0,0905; chia cho 3 ra 0,00096, chia cho 2 ra **0,00118** (số được ghi). Với chỉ 3 seed, std là ước lượng thô, chỉ nên đọc là "cỡ độ lệch giữa các seed".

## 1. Bảng Valid (checkpoint tốt nhất theo NDCG@10 valid)

| Mô hình / run | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| **LightKG base** | 3 | 0,0057 ± 0,0001 | 0,0106 ± 0,0004 | **0,0905 ± 0,0012** | 0,0843 ± 0,0007 | 0,1802 ± 0,0022 | 0,1889 ± 0,0023 |
| `kg_artist_only` | 3 | 0,0059 ± 0,0001 | 0,0105 ± 0,0002 | 0,0921 ± 0,0006 | 0,0849 ± 0,0003 | 0,1857 ± 0,0045 | 0,1941 ± 0,0038 |
| `kg_no_tag` | 3 | 0,0057 ± 0,0002 | 0,0105 ± 0,0003 | 0,0917 ± 0,0012 | 0,0845 ± 0,0007 | 0,1840 ± 0,0030 | 0,1920 ± 0,0026 |
| `kg_no_similar` | 3 | 0,0058 ± 0,0003 | 0,0105 ± 0,0003 | 0,0905 ± 0,0016 | 0,0841 ± 0,0007 | 0,1824 ± 0,0041 | 0,1907 ± 0,0035 |
| `layer3` | 3 | 0,0060 ± 0,0006 | 0,0106 ± 0,0008 | 0,0927 ± 0,0018 | 0,0852 ± 0,0012 | 0,1892 ± 0,0080 | 0,1974 ± 0,0080 |
| `item_loss=1e-6` | 3 | 0,0058 ± 0,0001 | 0,0102 ± 0,0002 | 0,0908 ± 0,0012 | 0,0840 ± 0,0012 | 0,1822 ± 0,0023 | 0,1909 ± 0,0018 |
| `learning_rate=1e-4` | 1 | 0,0052 | 0,0114 | 0,0921 | 0,0852 | 0,1826 | 0,1907 |
| `mess_dropout_rate=0.3` | 1 | 0,0057 | 0,0101 | 0,0889 | 0,0833 | 0,1774 | 0,1858 |
| LightGCN | 3 | 0,0062 ± 0,0003 | 0,0104 ± 0,0005 | 0,0845 ± 0,0001 | 0,0773 ± 0,0006 | 0,1679 ± 0,0028 | 0,1755 ± 0,0039 |
| Pop toàn train (đếm đúng) | không seed | 0,0020 | 0,0036 | 0,0431 | 0,0389 | 0,0933 | 0,0988 |
| Pop 20% tương tác cuối | không seed | 0,0041 | 0,0069 | 0,0676 | 0,0604 | 0,1413 | 0,1458 |
| Pop RecBole (đếm thiếu) | 3 | 0,0020 ± 0,0001 | 0,0035 ± 0,0003 | 0,0432 ± 0,0006 | 0,0391 ± 0,0002 | 0,0963 ± 0,0006 | 0,1020 ± 0,0012 |
| `full_base_s2020` | 1 | không có | không có | không có | không có | không có | không có |

## 2. Bảng Test (chấm một lần, checkpoint tốt nhất theo valid)

| Mô hình / run | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| **LightKG base** | 3 | 0,0057 ± 0,0003 | 0,0094 ± 0,0003 | **0,0536 ± 0,0020** | 0,0516 ± 0,0012 | 0,1088 ± 0,0053 | 0,1167 ± 0,0054 |
| LightGCN | 3 | 0,0032 ± 0,0003 | 0,0062 ± 0,0003 | 0,0455 ± 0,0008 | 0,0437 ± 0,0013 | 0,0989 ± 0,0027 | 0,1069 ± 0,0028 |
| Pop toàn train (đếm đúng) | không seed | 0,0015 | 0,0027 | 0,0340 | 0,0295 | 0,0786 | 0,0825 |
| Pop 20% tương tác cuối | không seed | 0,0046 | 0,0065 | 0,0365 | 0,0330 | 0,0856 | 0,0891 |
| Pop RecBole (đếm thiếu) | 3 | 0,0016 ± 0,0001 | 0,0027 ± 0,0001 | 0,0341 ± 0,0010 | 0,0294 ± 0,0010 | 0,0792 ± 0,0054 | 0,0831 ± 0,0052 |

Các hàng ablation, `learning_rate=1e-4`, `mess_dropout_rate=0.3` và `full_base_s2020` không có test (không được chọn thay base, hoặc không có tập để chấm, xem mục 5).

## 3. Bảng cold (chỉ xếp hạng bài cold, D33)

Bài cold là bài ngoài danh mục huấn luyện nhưng có nghệ sĩ trong KG (36.222 bài; mỗi bài chỉ có một cạnh tới nghệ sĩ). Mỗi user xếp hạng **chỉ các bài cold**; positive là các bài cold user nghe lần đầu trong valid (650 user) hoặc test (652 user). Mô hình train chỉ trên train, nên đây là kết quả sạch. Baseline chỉ dùng dữ liệu train; hòa điểm phá ngẫu nhiên, lấy trung bình 5 lần. LightGCN không chấm được bài cold (không có embedding cho chúng), nên không có trong bảng.

**Valid:**

| Phương pháp | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| Ngẫu nhiên | không seed | 0,0002 | 0,0005 | 0,0026 | 0,0026 | 0,0077 | 0,0091 |
| Độ phổ biến nghệ sĩ | không seed | 0,0001 | 0,0003 | 0,0021 | 0,0022 | 0,0042 | 0,0046 |
| Bài của nghệ sĩ user hay nghe | không seed | 0,0071 | 0,0133 | 0,0295 | 0,0300 | 0,0598 | 0,0641 |
| **LightKG base** | 3 | 0,0013 ± 0,0001 | 0,0026 ± 0,0003 | 0,0107 ± 0,0014 | 0,0104 ± 0,0010 | 0,0202 ± 0,0052 | 0,0216 ± 0,0056 |

**Test:**

| Phương pháp | Số seed | Recall@10 | Recall@20 | NDCG@10 | NDCG@20 | MRR@10 | MRR@20 |
|---|---|---|---|---|---|---|---|
| Ngẫu nhiên | không seed | 0,0002 | 0,0003 | 0,0022 | 0,0019 | 0,0061 | 0,0070 |
| Độ phổ biến nghệ sĩ | không seed | 0,0003 | 0,0005 | 0,0026 | 0,0024 | 0,0058 | 0,0062 |
| Bài của nghệ sĩ user hay nghe | không seed | 0,0059 | 0,0114 | 0,0285 | 0,0285 | 0,0524 | 0,0567 |
| **LightKG base** | 3 | 0,0019 ± 0,0013 | 0,0030 ± 0,0010 | 0,0113 ± 0,0047 | 0,0110 ± 0,0040 | 0,0188 ± 0,0057 | 0,0202 ± 0,0052 |

**Cách đọc:**
- LightKG xếp bài cold tốt hơn ngẫu nhiên khoảng 4 đến 5 lần (NDCG@10 test 0,0113 so với 0,0022), nhưng **kém luật đơn giản** "bài của nghệ sĩ user hay nghe" khoảng 2,5 lần (0,0285). Không nên viết rằng mô hình "dự đoán tốt" bài cold; chỉ nên viết là hơn ngẫu nhiên và độ phổ biến.
- Test của LightKG lệch nhiều giữa các seed (NDCG@10 0,0136 / 0,0144 / 0,0059), nên std lớn.
- Một bài cold chỉ có một cạnh tới nghệ sĩ và embedding riêng của nó gần như chưa học, nên điểm của nó chủ yếu phản ánh nghệ sĩ. Đây là nhận định từ số liệu, chưa kiểm chứng sâu hơn.
- **Hạn chế:** danh sách bài cold được chọn bằng thông tin giai đoạn đánh giá (bài có ≥ 2 user nghe sau `t1`), nên số tuyệt đối lạc quan; mọi phương pháp chịu như nhau nên so sánh vẫn công bằng. Chi tiết: `EXPERIMENT_LOG.md` mục 5.

## 4. Kết luận cho các ablation: quy tắc và kết quả

**Vấn đề:** chạy lại *cùng một cấu hình* với seed khác thì NDCG@10 valid vẫn lệch khoảng 0,0012. Một biến thể hơn base 0,001 có thể chỉ là may rủi của seed.

**Cách làm:** với mỗi seed, lấy NDCG@10 valid của biến thể trừ NDCG@10 valid của base *cùng seed* (cùng seed thì khởi tạo giống nhau, nên phép trừ loại bớt một phần nhiễu). Có 3 hiệu; lấy trung bình và làm kiểm định t theo cặp (ngưỡng 5%, 2 bậc tự do: |t| phải từ 4,30 trở lên).

**Quy tắc:** chỉ khi |t| ≥ 4,30 *và* trung bình hiệu ≥ 0,003 mới kết luận "hơn" (hoặc "kém"); còn lại ghi **"chưa phân biệt được"** và giữ base (đơn giản hơn, đã được kiểm chứng nhiều hơn).

**Ngưỡng thực tế:** mức hiệu trung bình tối thiểu để |t| ≥ 4,30 là 4,30 × std(hiệu) / √3. Std của hiệu đo được ở các biến thể là 0,0005 đến 0,0025 (gộp lại ≈ 0,0017), tức cần hiệu trung bình khoảng **0,004**; 0,003 chỉ là sàn tối thiểu thêm vào. Không biến thể nào gần ngưỡng.

| Biến thể | Hiệu so với base, seed 2020 / 2021 / 2022 | Trung bình hiệu | Std mẫu của hiệu | t | Kết luận |
|---|---|---|---|---|---|
| `kg_artist_only` | +0,0003 / +0,0019 / +0,0025 | +0,0016 | 0,0011 | +2,39 | chưa phân biệt được |
| `kg_no_tag` | +0,0002 / −0,0003 / +0,0037 | +0,0012 | 0,0022 | +0,95 | chưa phân biệt được |
| `kg_no_similar` | +0,0006 / −0,0003 / −0,0002 | +0,0000 | 0,0005 | +0,12 | chưa phân biệt được |
| `layer3` | +0,0019 / −0,0001 / +0,0048 | +0,0022 | 0,0025 | +1,55 | chưa phân biệt được |
| `item_loss=1e-6` (tune cũ) | +0,0006 / −0,0011 / +0,0014 | +0,0003 | 0,0013 | +0,41 | chưa phân biệt được |

**Kết quả:** không biến thể nào hơn hay kém base một cách phân biệt được. Quan sát (không kiểm chứng nguyên nhân): bốn biến thể ablation đều có trung bình ≥ base (0,0905 đến 0,0927), nên xu hướng nhỏ nghiêng về "bỏ bớt KG không hại"; nhưng với 3 seed không đủ để nói chúng *tốt hơn*. Điều đáng ghi cho báo cáo là **KG tối thiểu (chỉ có nghệ sĩ) ngang với KG đầy đủ**: tag và nghệ sĩ giống nhau không thêm được gì đo được ở thiết lập này. **Chốt: giữ base làm cấu hình triển khai.**

## 5. Giải thích từng hàng

**LightKG base.** Cấu hình mẫu của bài báo LightKG chạy trên dữ liệu của ta, không tune: 2 lớp lan truyền (`layer=2`), embedding 64, learning rate 0,0005, `weight_decay` 5e-5, loss tương phản bật, KG đầy đủ 5 quan hệ (140.142 bộ ba), dừng sớm 8 epoch (`stopping_step=8`). Chọn làm cấu hình triển khai vì không cấu hình nào khác thắng nó rõ ràng (mục 4 ở trên), và đã có đủ 3 seed cả valid lẫn test. Chi tiết cấu hình: `EXPERIMENT_LOG.md` mục 1.

**Ablation (bỏ hoặc đổi một phần so với base; mọi thứ khác giữ nguyên, `stopping_step=8`, 3 seed):**
- **`kg_artist_only`:** KG chỉ giữ quan hệ `performed_by` (bài → nghệ sĩ, 100.884 bộ ba). Câu hỏi: mức KG tối thiểu có đủ không?
- **`kg_no_tag`:** bỏ 3 quan hệ tag (còn `performed_by` và `similar_to`, 124.722 bộ ba). Câu hỏi: tag có giúp không?
- **`kg_no_similar`:** bỏ `similar_to` (nghệ sĩ giống nhau; còn `performed_by` và tag, 116.304 bộ ba). Câu hỏi: quan hệ giống nhau có giúp không?
- **`layer3`:** KG đầy đủ như base nhưng lan truyền 3 lớp thay vì 2 (user → bài → nghệ sĩ → bài cùng nghệ sĩ). Câu hỏi: đi xa hơn một bước khai thác KG tốt hơn không? (không phải ablation KG mà là đổi độ sâu).

**Các cấu hình tune cũ (đổi một tham số so với base):** `item_loss=1e-6` (nhân 10 hệ số loss tương phản của item; 3 seed), `learning_rate=1e-4` (học chậm hơn; chỉ 1 seed, đỉnh ở epoch 20 thay vì epoch 2), `mess_dropout_rate=0.3` (dropout lớn hơn; 1 seed). Mục đích: xem có chỉnh nhẹ nào hơn base không; không cái nào hơn (`EXPERIMENT_LOG.md` mục 2). Các cấu hình đã sập khi thử (`weight_decay=5e-4`, `--no-ssl`) không có trong bảng, xem `EXPERIMENT_LOG.md` mục 6.

**LightGCN.** Mô hình nền: cùng kiến trúc lan truyền đồ thị nhưng **không có KG và không có loss tương phản**, chỉ dùng tương tác user–bài. Dùng để xem KG và loss của LightKG đem lại bao nhiêu. Lưu ý bắt buộc: LightGCN **không cùng điều chuẩn** với LightKG (`weight_decay` 0 và `reg_weight` 1e-5 theo mặc định RecBole, vì `weight_decay` 5e-5 làm nó không học, `EXPERIMENT_LOG.md` mục 6.1), nên phần chênh có thể một phần do điều chuẩn, không chỉ do KG. LightGCN không được tune.

**Pop.** Mô hình không học: đề xuất những bài được nghe nhiều nhất, cho mọi user giống nhau. Là mức sàn để xem mô hình có hơn "cứ đề xuất bài phổ biến" không. Ba cách tính: *toàn train (đếm đúng)* và *20% tương tác cuối* là bản dùng trong báo cáo (script `experiments/pop_baselines.py`, không seed nên một giá trị); *RecBole* là Pop có sẵn trong RecBole chạy 3 seed, **đếm thiếu một chút** (`EXPERIMENT_LOG.md` mục 3), chỉ để đối chiếu; "std" của nó là nhiễu của cách đếm, không phải nhiễu huấn luyện.

**Ba baseline trong bảng cold.** *Ngẫu nhiên*: xếp bài cold bất kỳ. *Độ phổ biến nghệ sĩ*: bài của nghệ sĩ có nhiều lượt nghe trong train lên trước, giống nhau cho mọi user. *Bài của nghệ sĩ user hay nghe*: với mỗi user, bài của nghệ sĩ mà user đã nghe nhiều trong train lên trước. Luật cuối không cần mô hình, và là thước đo LightKG cần vượt.

**`full_base_s2020`.** Không phải thí nghiệm so sánh mà là **mô hình triển khai**: cấu hình base huấn luyện trên *toàn bộ dữ liệu* (train + valid + test, `lastfm1k_full`, 2.165.206 dòng), đúng 3 epoch cố định (đổi từ epoch tốt nhất của base, `EXPERIMENT_LOG.md` mục 8). Không có metric: không còn tập nào chưa thấy để chấm (chấm trên test sẽ cho số cao giả vì mô hình đã học test), nên chất lượng của nó dựa vào số test của base ở bảng 2. Đã kiểm tra: chạy trọn 3 epoch, loss giảm đều (BPR 0,530 → 0,237 → 0,154), có checkpoint và `id_mappings.json` trong `runs/lightkg/gpu/full_base_s2020/checkpoints/`.

**Giới hạn cần ghi trong báo cáo:** mỗi cấu hình chỉ 3 seed; run lớp 3 và các biến thể đều đỉnh sớm (epoch 2–6) nên NDCG@10 valid là điểm cực đại trên ít epoch nhiễu; ablation chỉ có valid; run `learning_rate=1e-4` dài hơn nhiều nên có lợi thế chọn "tốt nhất" so với run ngắn (`EXPERIMENT_LOG.md` mục 2).
