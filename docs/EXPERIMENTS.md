# EXPERIMENTS.md - ablation study

File này ghi các thí nghiệm **ablation** (thử đổi một tham số để xem mô hình tốt hơn hay kém đi), tách khỏi các quyết định chính trong `DECISION_LOG.md`. Số liệu chọn ngưỡng nằm ở `docs/dataset/THRESHOLD.md`. Nhật ký các phép đo hệ số tín hiệu (không chạy mô hình) nằm ở `experiments/EXPERIMENTS.md`.

Mỗi mục: mục đích, cách làm, trạng thái, kết quả (điền khi chạy xong).

---

## 0. Vì sao có file này: phân tích hệ số tín hiệu không chốt được các ngưỡng còn lại

Hệ số tín hiệu (`THRESHOLD.md` mục 3) đã loại được phương án rõ ràng tệ, nhưng với các ngưỡng dưới đây nó **không phân biệt được** các lựa chọn. Lý do, theo từng bước, không coi điều gì là hiển nhiên:

1. **Dữ liệu không có điểm gãy.** Hệ số tín hiệu theo bậc tag giảm đều cỡ ×1,2 qua mỗi mốc 0,5% / 1% / 2% / 5% / 10% (`THRESHOLD.md` 4.6). Mọi ranh giới đều là phán đoán; ba lớp 1% / 5% và 0,5% / 3% có cùng độ phân biệt giữa các lớp (0,75).
2. **Giả định "tách lớp theo bậc thì mô hình tốt hơn" chưa từng được kiểm.** D18 cho rằng phải tách vì LightKG chỉ có một hệ số cho mỗi loại quan hệ. Nhưng mô hình kiểu LightGCN đã chia trọng số theo bậc của hai đầu nút, nên tag bậc cao vốn đã truyền ít. Chưa biết phép chia đó thiếu, vừa đủ hay thừa; nếu đủ thì một lớp duy nhất đã đủ. Số đo hiện có không trả lời được câu này.
3. **Giả định "hệ số tín hiệu càng cao thì hệ số quan hệ tối ưu càng lớn" chưa được kiểm.** Thước đo xét từng cặp nghệ sĩ, không tính chuẩn hoá theo bậc, các quan hệ chồng nhau, hay Recall/NDCG.
4. **Hệ số tín hiệu giữa các lớp có thể chưa so sánh được trực tiếp.** Cặp đối chứng chỉ khớp độ nổi tiếng của B, không khớp A; nghệ sĩ trong tag hiếm có thể ít người nghe hơn nghệ sĩ trong tag rộng, và trung bình tỉ số nhạy với nghệ sĩ ít người nghe. Chưa kiểm xem phần này có làm chênh lệch giữa các lớp lớn lên không.
5. **Chưa biết kích thước hiệu ứng.** Chưa có số cho biết đổi ngưỡng tag làm Recall/NDCG thay đổi bao nhiêu so với sai số giữa các seed, nên chưa biết đáng bỏ công sức tinh chỉnh đến đâu (thí nghiệm A0).

Kết luận: **giữ cấu hình D31 làm mặc định** (đổi mặc định khi không có bằng chứng thì tốn công sửa code và tài liệu mà không có lợi chắc chắn), và liệt kê dưới đây các mốc cần thử bằng mô hình.

### Quy ước chung cho mọi thí nghiệm

- Cùng cấu hình LightKG, cùng bộ seed cho mọi cấu hình; **ít nhất 3 seed**, báo trung bình và độ lệch chuẩn. So theo cặp seed.
- Chọn trên tập **valid**; tập test chỉ chạy **một lần** cho cấu hình cuối cùng.
- Chỉ số: Recall@K, NDCG@K, MRR (K theo `DECISION_LOG.md`); lấy NDCG@K chính để quyết, các chỉ số khác để kiểm.
- **Luật hòa (đặt trước khi chạy):** chênh lệch trung bình nhỏ hơn một độ lệch chuẩn giữa các seed thì coi là hòa. Hòa giữa số lớp/số quan hệ khác nhau → chọn **phương án ít quan hệ hơn**; hòa giữa các giá trị ngưỡng của cùng một cấu trúc → **giữ mặc định**.
- Chạy **tuần tự** theo thứ tự A0 → A2 → A3/A4 → A5/A6 → A7 (rồi A8 → A9/A10 cho nhóm ngưỡng dữ liệu), mỗi bước chốt rồi mới sang bước sau; không quét lưới đầy đủ (quét nhiều cấu hình rồi chọn tốt nhất trên valid dễ chọn nhầm do nhiễu).
- Mỗi lần dựng lại KG mất khoảng 15 giây (`06_build_kg.py`, rồi `07_export_recbole.py`); chi phí chính là thời gian huấn luyện.

### Quy ước báo cáo kết quả mô hình: Bảng 1 và Bảng 2 (thống nhất với chủ dự án ngày 2026-11-25)

Áp dụng cho so sánh LightKG với baseline và cho việc tune LightKG. Lệnh chạy: `TRAINING.md` mục 3.1–3.3; số liệu: `EXPERIMENT_RESULTS.md`; tiến độ: `TASKS.md`.

**Bảng 1: so sánh cùng cấu hình mẫu, không mô hình nào được tune.** LightKG base, LightGCN, Pop. Mô hình có seed chạy 3 seed 2020/2021/2022, báo trung bình ± độ lệch chuẩn. Ngoài KG, mọi thứ giống nhau (`configs/common/lastfm1k.yaml`; LightGCN dùng `reg_weight` 0 để điều chuẩn giống LightKG, xem `TRAINING.md` mục 5). LightKG không tương phản (`cos_loss=0`) chỉ thêm **khi đủ thời gian**. Bảng này trả lời "KG có giúp không khi mọi thứ ngang nhau" và là **bảng duy nhất được dùng để kết luận về KG**. Phải ghi rõ hạn chế: siêu tham số mẫu (của LightKG) có thể hợp mô hình này hơn mô hình khác.

**Bảng 2: kết quả cuối, chỉ tune LightKG.**

1. Sàng lọc: 4 cấu hình chạy song song trên 4 GPU, mỗi cấu hình 1 seed (2020), chọn theo valid, không chấm test. Chỉ để tìm hướng; chênh dưới ~0,005 NDCG@10 so với base cùng seed là trong nhiễu của 1 seed.
2. Chọn 1–2 cấu hình dẫn đầu, chạy đủ 3 seed (dùng lại 2020/2021/2022 để so theo cặp với base), chốt bằng trung bình valid.
3. Chấm test **đúng một lần** cho cấu hình chốt (`--test-checkpoint` từ checkpoint đã có, hoặc `--evaluate-test`). Test không dùng để chọn.
4. Cấu hình tune không hơn base quá 1 độ lệch chuẩn (~0,002 NDCG@10) thì coi là hòa và giữ cấu hình mẫu (luật hòa ở trên).
5. LightGCN và Pop **không được tune** (hết thời gian); báo cáo ghi thẳng điều này. Bảng 2 chỉ nói "đây là hiệu năng của cấu hình sẽ triển khai", **không** dùng để kết luận "KG giúp".
6. Tùy chọn (rẻ, nếu cấu hình thắng chỉ đổi một tham số đơn giản như `learning_rate` hay `weight_decay`): chạy LightGCN với đúng thay đổi đó, 3 seed, để biết phần chênh lệch có phải do tune.

**Thứ tự chạy và các kết quả bất ngờ:**

- Bảng 2 **luôn làm**, không chờ Bảng 1, vì mục tiêu là hệ gợi ý KG cho web (D19) và phải gợi ý được cold-item (D26), điều LightGCN không làm được. Thứ tự GPU đã chốt (2026-11-25): sàng lọc LightKG trên 4 GPU trước; sau đó xác nhận cấu hình tốt nhất và LightGCN dùng chung các GPU (chi tiết `TRAINING.md` mục 3.3).
- **LightGCN tốt hơn LightKG ở Bảng 1:** thừa nhận trong báo cáo, nêu giả thuyết và gọi đúng tên là giả thuyết chưa kiểm chứng (ví dụ: cấu hình mẫu chưa hợp với LightKG; KG chưa thêm thông tin so với tương tác; lợi ích của KG nằm ở cold-item, kiểm được bằng đánh giá tách warm/cold). Vẫn tune LightKG như bình thường.
- **LightKG thua Pop:** khả năng cao pipeline hoặc split có lỗi; kiểm tra lại **trước khi tune**.
- Mọi quyết định "đi tiếp hay không" dựa trên **valid**. "Tốt hơn" nghĩa là hơn quá 1 độ lệch chuẩn giữa các seed (~0,002 NDCG@10); dưới mức đó là hòa.

**Pop trong báo cáo** (chốt 2026-11-25): dùng bản đếm đúng của `experiments/pop_baselines.py` (toàn train và 20% tương tác cuối); số RecBole `Pop` chỉ ghi chú để đối chiếu (RecBole 1.1.1 đếm thiếu, `EXPERIMENT_RESULTS.md` mục 3).

**Bảng cold riêng** (chốt 2026-11-25, phương án B): Bảng 1 và Bảng 2 giữ nguyên (chỉ bài warm, như RecBole chấm). Thêm một bảng: mỗi user xếp hạng chỉ các bài cold (`cold_tracks.tsv`), positive từ `cold_eval_pairs.tsv`; so LightKG (base và cấu hình chốt, 3 seed) với ngẫu nhiên, độ phổ biến nghệ sĩ và "bài của nghệ sĩ user hay nghe". LightGCN: không áp dụng. Báo test (valid ghi kèm). Hạn chế phải ghi: tập bài cold được chọn theo D12 (≥ 2 user nghe sau t1) nên dùng thông tin của giai đoạn đánh giá; số tuyệt đối vì vậy lạc quan, nhưng mọi phương pháp trong bảng chịu như nhau. Script: `src/rec_sys_kg/lightkg/eval_cold.py`.

**Bắt buộc có trong báo cáo cuối:** số cấu hình đã thử và cách chọn (selection bias); test chỉ để báo cáo; Pop gần đây là baseline mạnh; giải thích valid cao hơn test (sở thích đổi theo thời gian); giải thích Recall@10 thấp (mỗi user ~150–210 item mới nên trần Recall@10 chỉ ~0,05–0,07; NDCG/MRR là chỉ số chính); số user đánh giá (669 ở valid, 698 ở test, đánh giá riêng rẽ); kết quả tách warm/cold; mô hình triển khai (D24) train lại trên toàn bộ dữ liệu nên không có số test riêng, số báo cáo là của mô hình train-only.

---

## A0. Mốc tham chiếu: kích thước hiệu ứng

- **Trạng thái:** chưa làm. **Làm đầu tiên**, vì kết quả quyết định các thí nghiệm sau đáng làm đến đâu.
- **Vì sao:** để biết đổi ngưỡng có ý nghĩa không, cần biết (i) độ lệch giữa các seed và (ii) KG có tag so với không có tag khác nhau bao nhiêu. Nếu bỏ hẳn tag chỉ đổi NDCG cỡ độ lệch giữa các seed thì việc tinh chỉnh ranh giới tag là uổng công, và có thể bỏ A2–A4.
- **Cấu hình:**
  - Mặc định D31 (3 lớp 1% / 5%, cap 0,10).
  - Không có tag: `--max-degree-frac 0` (mọi tag đều bị chặn; kiểm lại script chạy được với giá trị này trước khi dùng).
  - LightGCN (không dùng KG), cùng tệp `.inter`, để biết KG nói chung có ích không.
- **Kết quả / Kết luận:** (chưa có)

---

## A1. `--max-degree-frac` 0,10 so với 0,13

- **Trạng thái:** chưa làm (làm khi có thời gian, sau khi mô hình LightKG chạy được).
- **Vì sao:** ngưỡng 0,10 đã chốt (D31), nhưng so với 0,13 thì chưa có bằng chứng bên nào hơn (`THRESHOLD.md` mục 4.3). Hệ số tín hiệu và độ phủ không phân biệt được; chỉ chạy mô hình mới biết.
- **Hai cấu hình:**
  - 0,10 (mặc định): bỏ 7 tag `rock`, `indie`, `electronic`, `alternative`, `female vocalists`, `pop`, `indie rock`.
  - 0,13: như trên nhưng **giữ thêm `indie rock`** (khoảng 570 cạnh, +3,8%). Tag này vào lớp `artist_tag_broad`. Cap trong khoảng 0,12–0,14 cho cùng bộ tag ở cả bản eval lẫn bản full; nên dùng 0,13 (giữa khoảng).
- **Cách làm:**
  1. Dựng KG với `uv run python scripts/06_build_kg.py --max-degree-frac 0.13` (các tham số khác như `config.py`), rồi `07_export_recbole.py`, cho mỗi cấu hình.
  2. Cùng cấu hình mô hình (LightKG), cùng seed; chạy nhiều seed (ít nhất 3) vì chênh lệch dự kiến nhỏ.
  3. So Recall@K, NDCG@K, MRR trên tập **valid** (không dùng test để chọn). Chênh lệch nhỏ hơn độ lệch giữa các seed thì coi là hòa và giữ 0,10.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A2. Số lớp quan hệ tag: 1, 2 hay 3

- **Trạng thái:** chưa làm. Làm sau A0.
- **Vì sao:** đây là giả định nền của D18 mà chưa được kiểm (mục 0, ý 2). Hệ số tín hiệu chỉ cho thấy tách `specific` ra có vẻ có căn cứ (độ phân biệt 0,71 so với 0 khi một lớp) và thêm `broad` chỉ nâng thêm khoảng 5% (0,71 → 0,75), nhưng đó là số đo thay thế, không phải kết quả mô hình.
- **Ba cấu hình** (đều giữ `--max-degree-frac 0.10`):

  | Cấu hình | Lệnh | Quan hệ tag |
  |---|---|---|
  | 1 lớp | `--common-degree-frac 0 --broad-degree-frac 0` (mọi tag vào `artist_tag_common`) | 1 |
  | 2 lớp | `--common-degree-frac 0.01 --broad-degree-frac 0` | 2 |
  | **3 lớp (mặc định D31)** | `--common-degree-frac 0.01 --broad-degree-frac 0.05` | 3 |

- **Luật quyết:** 3 lớp chỉ được giữ nếu hơn 2 lớp quá một độ lệch chuẩn; 2 lớp chỉ được giữ nếu hơn 1 lớp quá một độ lệch chuẩn. Nếu không, dùng phương án ít quan hệ hơn (đồng thời bỏ được tham số `--broad-degree-frac` và/hoặc `--common-degree-frac` khỏi danh sách tham số, xem mục "Số tham số" bên dưới).
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A3. Ranh giới ba lớp (chỉ làm nếu A2 giữ 3 lớp)

- **Trạng thái:** chưa làm. Chỉ làm nếu A2 cho 3 lớp hơn 2 lớp; nếu không thì ranh giới không còn ý nghĩa.
- **Vì sao:** hệ số tín hiệu không có điểm gãy và không phân biệt được các bộ ranh giới (mục 0, ý 1; `THRESHOLD.md` 4.6). Lớp nhỏ nhất của mỗi bộ dưới đây đều ≥ 2.608 cạnh.
- **Các mốc** (`common` / `broad`; `--common-degree-frac` / `--broad-degree-frac`):

  | Mốc | Hệ số tín hiệu từng lớp | Cạnh nhỏ nhất | Ghi chú |
  |---|---|---|---|
  | **0,01 / 0,05 (mặc định D31)** | 3,61 / 2,18 / 1,75 | 3.790 | |
  | 0,005 / 0,03 | 4,07 / 2,56 / 1,92 | 2.608 | cùng độ phân biệt 0,75; chưa kiểm ổn định eval/full |
  | 0,01 / 0,03 | 3,61 / 2,29 / 1,92 | 4.298 | |
  | 0,02 / 0,05 | 3,38 / 2,09 / 1,75 | 3.790 | |

  Không thử 0,07 (lớp `broad` chỉ còn 3 tag, 1.201 cạnh).
- **Trước khi thử mốc khác 0,01 / 0,05:** kiểm ổn định giữa bản eval và bản full (bao nhiêu tag đổi lớp) bằng cách dựng KG hai bản; với mặc định đã kiểm, chỉ 2–3 tag đổi lớp.
- **Luật quyết:** mốc khác mặc định chỉ được chọn nếu hơn mặc định quá một độ lệch chuẩn; ngược lại giữ mặc định.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A4. Tag bậc cao: giữ riêng, gộp, hay bỏ

- **Trạng thái:** chưa làm. Làm sau A2.
- **Vì sao:** lý do bỏ tag bậc cao (D14) là rủi ro cấu trúc của mô hình kiểu LightGCN, mà hệ số tín hiệu không đo được (`THRESHOLD.md` 4.3: cả 7 tag trên cap đều có hệ số > 1). Cần biết bỏ hay giữ tag rộng thì mô hình thực sự ra sao.
- **Các cấu hình:**

  | Cấu hình | Lệnh | Ý nghĩa |
  |---|---|---|
  | **Giữ riêng (mặc định D31)** | `--max-degree-frac 0.10 --broad-degree-frac 0.05` | tag 5–10% thành `artist_tag_broad` |
  | Gộp | `--max-degree-frac 0.10 --broad-degree-frac 0` | tag 5–10% chung lớp với `common` |
  | Bỏ | `--max-degree-frac 0.05 --broad-degree-frac 0` | bỏ tag trên 5% (mất 3.790 cạnh) |
  | Nới cap | A1 (`--max-degree-frac 0.13`) | giữ thêm `indie rock` |

  Hàng "Gộp" trùng cấu hình 2 lớp của A2; chạy một lần dùng cho cả hai.
- **Luật quyết:** theo quy ước chung (hòa thì chọn phương án ít quan hệ/ít tag hơn đối với "Gộp" và "Bỏ" so với "Giữ riêng"; A1 giữ nguyên luật riêng của nó).
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A5. `--similar-top-k`: 3, 5, 10 (mở rộng 1, 20)

- **Trạng thái:** chưa làm. `k = 5` hiện chỉ là **mặc định tạm**, chưa chốt.
- **Vì sao:** `THRESHOLD.md` 5.3: dữ liệu không chọn ra được 5. Độ phủ gần như bằng nhau từ k = 1 (97,2% so với 98,0% ở k = 5); hệ số cộng dồn luôn giảm khi k tăng nên luôn nghiêng về k nhỏ và không dùng để chọn k được; hệ số theo hạng vẫn cao ở hạng 6–10 (3,17) nên chưa có bằng chứng cạnh thêm vào gây hại. Số cạnh tăng gấp đôi mỗi lần, và `similar_to` là quan hệ duy nhất nối nghệ sĩ với nghệ sĩ.
- **Việc cần làm trước k ≥ 10:** tìm hiểu vì sao nút có bậc vào cao nhất là nghệ sĩ ít người nghe (`THRESHOLD.md` 5.3), nếu không kết quả ở k lớn khó diễn giải.
- **Mốc (chạy theo hai vòng):**

  | Vòng | k | Số cạnh (eval) | Ghi chú |
  |---|---|---|---|
  | 1 | 3 | 14.208 | KG thưa hơn |
  | 1 | **5 (mặc định)** | 23.371 | |
  | 1 | 10 | 45.137 | KG dày hơn |
  | 2 (có điều kiện) | 1 | 4.787 | Chỉ chạy nếu k = 3 hơn k = 5 |
  | 2 (có điều kiện) | 20 | 81.896 | Chỉ chạy nếu k = 10 hơn k = 5; bậc vào lớn nhất 106 (~2%) |

  Vòng 2 chỉ để kiểm xem xu hướng có tiếp tục ra ngoài biên không; không chạy k = 50 (hệ số 2,93, không có lý do kỳ vọng).
- **Luật quyết:** theo luật hòa chung: chênh lệch NDCG@K nhỏ hơn một độ lệch chuẩn giữa các seed thì giữ mặc định 5. Nếu một mốc hơn 5 quá một độ lệch chuẩn thì chọn mốc đó, rồi (nếu nó là biên của vòng 1) chạy mốc vòng 2 tương ứng. Nếu mọi mốc hòa thì giữ 5, và ghi rõ rằng 5 vẫn chỉ là phán đoán nhưng đã được kiểm là không kém.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A6. `--top-tags`: 3, 5, 8

- **Trạng thái:** chưa làm; ưu tiên thấp.
- **Vì sao:** `THRESHOLD.md` 4.4: chênh lệch giữa các N nằm trong sai số của thước đo, và thước đo không đo Recall/NDCG. Chỉ làm nếu A0 cho thấy tag có ảnh hưởng rõ.
- **Mốc:** 3, **5 (mặc định)**, 8 (`--top-tags`).
- **Luật quyết:** giữ mặc định nếu không có mốc nào hơn quá một độ lệch chuẩn.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A7. `--min-tag-count`: 10 so với tắt (ứng viên để bỏ tham số)

- **Trạng thái:** chưa làm; ưu tiên thấp, nhưng rẻ và có thể giảm một tham số.
- **Vì sao:** khi `top-tags` = 5 đã áp dụng, hệ số tín hiệu gần như phẳng (2,5–2,6) với mọi `min-tag-count` từ 1 đến 70, và chênh giữa 5 và 10 chỉ là 14.911 so với 16.046 cạnh (`THRESHOLD.md` 4.2). Tức hai bộ lọc chồng lên nhau và hệ số tín hiệu không cho thấy cần cả hai. Chưa bỏ ngay vì (i) chỉ có bằng chứng từ thước đo thay thế, (ii) bỏ nó cho thêm cạnh tag điểm thấp, nhất là ở nghệ sĩ có ít hơn 5 tag mạnh, và (iii) danh sách tag cá nhân dựa một phần vào ngưỡng này (`THRESHOLD.md` 4.1).
- **Cấu hình:** 10 (mặc định) so với tắt (`--min-tag-count 0`), cùng `top-tags` 5.
- **Luật quyết:** nếu tắt không kém hơn mặc định quá một độ lệch chuẩn thì bỏ tham số `--min-tag-count` (và xóa dấu tích trong tài liệu); nếu không thì giữ 10.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A8. K-core bài: 10 so với 15 và 20 (mở rộng 5)

- **Trạng thái:** chưa làm. `≥ 10 user` hiện chỉ là **mặc định tạm** (`THRESHOLD.md` 7.2).
- **Vì sao:** số liệu chỉ cho thấy 10 hợp lý về chi phí và độ phủ (catalog 64 nghìn bài, crawl khoảng 4 giờ, mật độ 2,9%), nhưng không có điểm gãy và chưa có kết quả mô hình. Cũng chưa biết lớp contrastive của LightKG có chạy nổi với ~65 nghìn bài trên máy 7 GB RAM không (D11).
- **Mốc:**

  | N | Bài | Cặp train | Cần crawl lại? | Ghi chú |
  |---|---|---|---|---|
  | 15 | 39.595 | 1,36 triệu | Không (tập con của 10) | Vòng 1 |
  | **10 (mặc định)** | 64.457 | 1,65 triệu | | |
  | 20 | 27.361 | 1,15 triệu | Không (tập con của 10) | Vòng 1 |
  | 5 | 141.997 | 2,15 triệu | **Có**, thêm khoảng 5 giờ crawl | Chỉ chạy nếu 10 hơn 15 rõ rệt (xu hướng "càng nhiều bài càng tốt") |

- **Cách làm:** `uv run python scripts/03_split_kcore.py --min-track-users N`, rồi chạy tiếp 04, 06 và 07 (bước 05 dùng cache; mốc 15, 20 là tập con nên không cần gọi API thêm). Giữ nguyên cấu hình KG của D31.
- **Lưu ý khi so điểm:** tập positive trong catalog thay đổi theo N (valid 96 nghìn đến 185 nghìn), nên Recall/NDCG giữa các N không so thẳng được. So trên **phần chung** (các cặp valid/test có bài thuộc catalog ở ngưỡng 20) để công bằng; báo thêm số trên tập đầy đủ.
- **Luật quyết:** theo luật hòa chung: mốc khác chỉ được chọn nếu hơn 10 quá một độ lệch chuẩn giữa các seed trên tập chung. Hòa thì giữ 10. Riêng nếu 10 không chạy nổi vì bộ nhớ thì chuyển sang 15.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A9. K-core user: 20 so với 10 và 50 (ưu tiên thấp)

- **Trạng thái:** chưa làm; ưu tiên thấp. `≥ 20 bài` là **mặc định tạm** và chủ dự án chưa xác nhận rõ (B1).
- **Vì sao:** số liệu cho thấy đổi từ 5 đến 50 chỉ khác nhau 13 user trên 892 (`THRESHOLD.md` 7.3), nên kết quả mô hình gần như chắc chắn không đổi đáng kể. Vẫn ghi lại để có đủ mốc.
- **Mốc:** 10 (888 user), **20 (886 user, mặc định)**, 50 (879 user). `--min-user-tracks N`.
- **Cách làm:** chỉ làm nếu A8 đã chạy xong và thừa thời gian; chạy cùng quy trình như A8. Nếu kết quả hòa (rất có thể), giữ 20 và ghi rõ rằng đã được kiểm là không ảnh hưởng.
- **Luật quyết:** hòa thì giữ mặc định.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## A10. Ngưỡng cold-item: 3 so với 2 và 5

- **Trạng thái:** chưa làm. `≥ 2 user` là **mặc định tạm** (đổi từ 3 ngày 2026-11-04) (`THRESHOLD.md` 7.4). Làm sau khi cách tính điểm cold-item đã quyết (mục E của `DECISION_LOG.md`), vì nếu chưa có cách chấm thì không có gì để so.
- **Vì sao:** số liệu chỉ cho biết chi phí và độ phủ cặp cold-item, không cho biết mô hình gợi ý cold-item tốt hơn khi crawl nhiều bài hơn.
- **Mốc:**

  | N | Bài cold-item | Giờ crawl thêm | Phủ cặp cold-item (valid / test) | Ghi chú |
  |---|---|---|---|---|
  | **2 (mặc định)** | 36.222 | 2,0 | 54% / 57% | |
  | 3 | 14.640 | 0,8 | 33% / 37% | Mặc định cũ; tập con của 2 |
  | 5 | 3.996 | 0,2 | 15% / 20% | Tập con của 3 |
  | 1 | 127.912 | 7,1 | 100% / 100% | Chỉ nếu 2 hơn 3 rõ rệt |

- **Cách làm:** `uv run python scripts/04_crawl_list.py --cold-min-users N`, crawl phần thiếu (cache SQLite), rồi 06 và 07. Đánh giá bằng `cold_eval_pairs.tsv` (riêng với Recall/NDCG của catalog chính).
- **Luật quyết:** mốc khác chỉ được chọn nếu điểm cold-item hơn 3 quá một độ lệch chuẩn **và** chi phí crawl chấp nhận được; nếu không giữ 3.
- **Kết quả:** (chưa có)
- **Kết luận:** (chưa có)

---

## Số tham số: cái nào đem ra thử, cái nào đóng băng

Sau khi rút gọn (D32), KG còn 6 tham số, cộng một quy tắc cố định (tag chỉ gắn một nghệ sĩ luôn bị bỏ, `THRESHOLD.md` 4.5). Không phải tham số nào cũng có ảnh hưởng đo được; chỉ nên tinh chỉnh những cái có, vì mỗi tham số thêm vào là thêm một chỗ để chọn nhầm theo nhiễu và thêm tài liệu phải duy trì.

| Nhóm | Tham số | Cách xử lý |
|---|---|---|
| **Đem ra thử bằng mô hình** | số lớp và ranh giới tag (`--common-degree-frac`, `--broad-degree-frac`), `--max-degree-frac`, `--similar-top-k`, `--top-tags` | A2–A6 ở trên |
| **Ứng viên để bỏ** | `--min-tag-count` | A7 |
| **Ngưỡng dữ liệu (không thuộc KG, mặc định tạm)** | K-core bài `--min-track-users`, K-core user `--min-user-tracks`, cold-item `--cold-min-users` | A8–A10 (`THRESHOLD.md` mục 7) |

Nếu A2 cho thấy một lớp hoặc hai lớp đủ tốt thì số tham số giảm tiếp (bỏ `--broad-degree-frac` và/hoặc `--common-degree-frac`). Nếu A7 cho thấy tắt `--min-tag-count` không kém thì còn 4 hoặc ít hơn.

## Công cụ kiểm tra cục bộ

`experiments/inspect_tag_classes.py` (E4 trong `experiments/EXPERIMENTS.md`) kiểm các giả định ở mục 0 bằng dữ liệu thật trước khi chạy mô hình: có điểm gãy nào theo bậc tag không, xu hướng có còn khi giữ cố định độ nổi tiếng của nghệ sĩ không, tag nào kéo lệch từng lớp, và bao nhiêu tag đổi lớp giữa bản eval và bản full. Nó **không** thay thế A2–A4 vì không đo Recall/NDCG.
