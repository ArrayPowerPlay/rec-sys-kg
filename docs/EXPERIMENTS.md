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
- Chạy **tuần tự** theo thứ tự A0 → A2 → A3/A4 → A5/A6, mỗi bước chốt rồi mới sang bước sau; không quét lưới đầy đủ (quét nhiều cấu hình rồi chọn tốt nhất trên valid dễ chọn nhầm do nhiễu).
- Mỗi lần dựng lại KG mất khoảng 15 giây (`06_build_kg.py`, rồi `07_export_recbole.py`); chi phí chính là thời gian huấn luyện.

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

## A5. `--similar-top-k`: 3, 5, 10

- **Trạng thái:** chưa làm.
- **Vì sao:** `THRESHOLD.md` 5.3: dữ liệu không phân biệt được k = 3 và k = 5; chọn 5 là phán đoán. Hệ số tín hiệu giảm khi k tăng (3,90 / 3,70 / 3,46 ở k = 3 / 5 / 10) nhưng số cạnh tăng gấp đôi, và `similar_to` là quan hệ duy nhất nối nghệ sĩ với nghệ sĩ.
- **Mốc:** 3, **5 (mặc định)**, 10 (`--similar-top-k`).
- **Luật quyết:** giữ mặc định nếu không có mốc nào hơn quá một độ lệch chuẩn.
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

## Số tham số: cái nào đem ra thử, cái nào đóng băng

KG hiện có 9 tham số. Chúng không cùng mức quan trọng; chỉ nên tinh chỉnh những cái có ảnh hưởng đo được, vì mỗi tham số thêm vào là thêm một chỗ để chọn nhầm theo nhiễu và thêm tài liệu phải duy trì.

| Nhóm | Tham số | Cách xử lý |
|---|---|---|
| **Đem ra thử bằng mô hình** | số lớp và ranh giới tag (`--common-degree-frac`, `--broad-degree-frac`), `--max-degree-frac`, `--similar-top-k`, `--top-tags` | A2–A6 ở trên |
| **Đóng băng, không tinh chỉnh** | `--min-tag-count` = 10, `--min-tag-degree` = 2 | `min-tag-degree` 2 là quy tắc cấu trúc (tag bậc 1 là ngõ cụt, `THRESHOLD.md` 4.5), chỉ ảnh hưởng 2,6% cạnh |
| **Gần như không có tác dụng trên dữ liệu hiện tại** | `--similar-min-match` = 0,2 (bỏ 3,9% cạnh, hệ số tín hiệu không đổi), `--similar-max-in-frac` = 0,02 (hiện chặn 0 cạnh) | để nguyên, không thử, không phân tích thêm; có thể bỏ khỏi tài liệu chính |

Nếu A2 cho thấy một lớp hoặc hai lớp đủ tốt thì số tham số giảm tiếp (bỏ `--broad-degree-frac` và/hoặc `--common-degree-frac`).
