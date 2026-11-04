# EXPERIMENTS.md - nhật ký thử nghiệm

Mỗi thí nghiệm một mục: mục đích, lệnh chạy, cách làm, tham số, kết quả, kết luận, hạn chế.
Thư mục `experiments/` nay được git theo dõi; kết quả quan trọng vẫn
phải được chép sang `docs/` (ví dụ `docs/dataset/THRESHOLD.md`) kèm cách tính. Đọc file này TRƯỚC khi làm
thí nghiệm mới, và thêm một mục mới (E2, E3, ...) sau mỗi lần chạy.

Quy ước chung của các thí nghiệm hệ số tín hiệu: dùng bản eval, chỉ dùng tập train (`data/interim/stage3_eval_train.parquet`),
4.972 nghệ sĩ của KG eval, 884 user, 1.655.786 cặp train; thẻ tag đọc từ `data/crawl/lastfm_cache.sqlite`.

---

## E1. Hệ số tín hiệu của cạnh tag theo `--min-tag-count` (ngưỡng cộng dồn ≥ t)

- **Ngày:** 2026-11-03
- **Script:** `experiments/tag_count_signal.py`
- **Lệnh:** `uv run python experiments/tag_count_signal.py` (mặc định `--sample 3000 --repeats 5`, chạy khoảng 10 giây)
- **Kết quả thô:** `experiments/results/tag_count_signal.json`
- **Câu hỏi:** đặt `--min-tag-count` ở đâu? Bảng cũ trong THRESHOLD.md chia `count` thành khoảng loại trừ (1–2, 3–4, ...) trong khi tham số là ngưỡng "≥ t", và cách tính cũ không còn ghi lại.

### Cách làm
1. Với mỗi t trong {1, 3, 5, 10, 15, 20, 30, 40, 70}: dựng lại phần tag của KG eval đúng như `scripts/06_build_kg.py` (bỏ tag cá nhân + gộp cách viết, `count ≥ t`, top 5 mỗi nghệ sĩ, bỏ tag bậc < 2 hoặc tỉ lệ bậc > 0,10).
2. Cặp có cạnh: hai nghệ sĩ cùng mang một tag g trong đồ thị. Lấy mẫu 3.000 cạnh (A, g) ngẫu nhiên; mỗi cạnh bốc một B ngẫu nhiên khác cũng mang g (B phải có ít nhất 1 user train).
3. Độ lệch cặp = số user train nghe cả hai ÷ (n_A·n_B/N), N = 884.
4. Cặp đối chứng: A với B', B' ngẫu nhiên cùng nhóm độ nổi tiếng với B (10 nhóm phân vị theo n, hòa thì xếp theo artist_id), B' ≠ A và B' không mang tag g.
5. **Hệ số tín hiệu cách (b)** = trung bình độ lệch cặp có cạnh ÷ trung bình độ lệch cặp đối chứng. 5 seed (0–4); báo trung bình ± độ lệch chuẩn mẫu.
6. Thêm: bảng khoảng loại trừ theo `count` của A trong đồ thị `t = 1`, có giới hạn 5 tag (như KG) và không giới hạn (top 10 = tối đa Last.fm trả về).

### Kết quả (ngưỡng cộng dồn)
| t | cạnh | tag | phủ nghệ sĩ | phủ cặp train | tag/nghệ sĩ | độ lệch có cạnh | độ lệch đối chứng | hệ số (b) |
|---|---|---|---|---|---|---|---|---|
| ≥1 | 16.397 | 601 | 96,0% | 97,7% | 3,30 | 5,34 | 2,09 | 2,55 ± 0,09 |
| ≥3 | 16.280 | 593 | 95,9% | 97,7% | 3,27 | 5,29 | 2,11 | 2,51 ± 0,07 |
| ≥5 | 16.046 | 575 | 95,8% | 97,6% | 3,23 | 5,32 | 2,07 | 2,57 ± 0,09 |
| ≥10 | 14.911 | 516 | 95,6% | 97,1% | 3,00 | 5,28 | 2,09 | 2,52 ± 0,05 |
| ≥15 | 13.640 | 486 | 95,1% | 96,5% | 2,74 | 5,34 | 2,11 | 2,54 ± 0,06 |
| ≥20 | 12.663 | 448 | 94,4% | 95,7% | 2,55 | 5,47 | 2,12 | 2,58 ± 0,04 |
| ≥30 | 11.398 | 392 | 95,2% | 97,6% | 2,29 | 5,38 | 2,10 | 2,57 ± 0,10 |
| ≥40 | 10.163 | 339 | 95,4% | 97,7% | 2,04 | 5,35 | 2,08 | 2,58 ± 0,06 |
| ≥70 | 7.330 | 259 | 95,4% | 98,0% | 1,47 | 5,32 | 2,09 | 2,55 ± 0,05 |

Khoảng loại trừ theo `count` của A (đồ thị t = 1):

| count của A | cạnh (giới hạn 5) | hệ số (b) | cạnh (không giới hạn) | hệ số (b) |
|---|---|---|---|---|
| 1–2 | 109 | 1,81 ± 0,24 | 9.861 | 2,25 ± 0,07 |
| 3–4 | 221 | 2,55 ± 0,26 | 2.240 | 2,30 ± 0,04 |
| 5–9 | 1.099 | 2,78 ± 0,05 | 3.017 | 2,40 ± 0,05 |
| 10–19 | 2.221 | 2,51 ± 0,05 | 2.115 | 2,51 ± 0,07 |
| 20–39 | 3.726 | 2,54 ± 0,04 | 3.140 | 2,53 ± 0,05 |
| 40–69 | 3.346 | 2,50 ± 0,06 | 2.698 | 2,51 ± 0,05 |
| 70–100 | 5.675 | 2,66 ± 0,02 | 4.875 | 2,51 ± 0,06 |

### Kiểm chứng tái lập
Thay biểu thức tag cá nhân bằng bản cũ (trước 2026-11-03) rồi dựng đồ thị t = 10: **14.937 cạnh, 525 tag**, khớp đúng KG đã dựng (THRESHOLD.md mục 1). Với danh sách tag cá nhân mới (đã thêm `all`, `u2`, `recommended`, ...) ra 14.911 cạnh, 516 tag. Các độ phủ khi hạ xuống 5 (+0,2 / +0,5 điểm phần trăm) và nâng lên 20 (−1,2 / −1,4) khớp số cũ trong THRESHOLD.md.

### Kết luận
1. Hệ số tín hiệu gần như **phẳng (2,5–2,6)** với mọi t từ 1 đến 70; chênh lệch nằm trong sai số.
2. Khi không giới hạn tag, tín hiệu tăng nhẹ theo `count` (2,25 ở `count` 1–2 → 2,5 từ 10 trở lên) và **không có bước nhảy tại 10**. Kết luận "bước nhảy ở 10" của bảng cũ không được tái lập.
3. Giới hạn 5 tag mỗi nghệ sĩ đã loại gần hết tag `count` thấp (chỉ còn 330 cạnh `count` ≤ 4), nên ngưỡng `count` chỉ còn bỏ thêm chủ yếu nhóm `count` 5–9.
4. **Quyết định (2026-11-04, người dùng chốt): `--min-tag-count` đổi từ 10 xuống 5** vì hệ số tín hiệu cao (2,57) và phủ cặp train chỉ giảm 0,1 điểm phần trăm so với không lọc (97,7% → 97,6%). Đã ghi vào `docs/dataset/THRESHOLD.md` 4.2 và đổi `KG_MIN_TAG_COUNT = 5` trong `scripts/common/config.py`; KG chưa được dựng lại. **Đã bị thay thế bởi E3 / D31: chốt lại 10.**

### Hạn chế
- **Mức tuyệt đối không so sánh được với các hệ số cũ** trong THRESHOLD.md (1,13–3,01): cách tính cũ không còn nên không biết khác nhau ở đâu. Chỉ so sánh trong cùng bảng.
- Cặp đối chứng chỉ loại tag g, không loại các tag khác A và B' có thể chung; do đó đối chứng hơi "nhiễm" và hệ số có thể bị đánh giá thấp một chút.
- Mỗi cạnh chỉ bốc một B; hệ số là trung bình theo cạnh (tag phổ biến có nhiều cạnh nên có trọng số lớn hơn).
- Trung bình độ lệch có thể bị chi phối bởi vài cặp có độ lệch rất lớn; độ lệch chuẩn qua 5 seed (≤ 0,10, trừ nhóm `count` 1–4 giới hạn 5 chỉ có 109–221 cạnh) cho thấy ổn định.
- Giải thích phủ không đơn điệu ở t ≥ 30 (tag phổ biến tụt dưới mức chặn 0,10) chưa kiểm chứng.
- Chưa chạy trên bản full và chưa đo các ngưỡng khác (`top-tags`, `max-degree-frac`, `similar_to`); số cũ của các mục đó vẫn là số của lần phân tích 2026-11-02.

---

## E2. Hệ số tín hiệu của cạnh tag theo `--top-tags` (cộng dồn "giữ N tag mạnh nhất")

- **Ngày:** 2026-11-04
- **Script:** `experiments/top_tags_signal.py` (dùng lại hàm của `tag_count_signal.py`)
- **Lệnh:** `uv run python experiments/top_tags_signal.py` (`--sample 3000 --repeats 5 --min-tag-count 5`, ~10 giây)
- **Kết quả thô:** `experiments/results/top_tags_signal.json`
- **Câu hỏi:** bảng 4.3 của THRESHOLD.md đo theo *hạng* tag (khoảng loại trừ, số cũ, count ≥ 10, cách tính không còn). Đo lại theo đúng nghĩa tham số (top-N cộng dồn).
- **Cách làm:** như E1 (phương pháp (b)), nhưng quét `top_tags` ∈ {1,2,3,4,5,6,8,10} với `min_tag_count = 5`.

| top_tags | cạnh | +cạnh | tag | phủ nghệ sĩ | phủ cặp train | tag/nghệ sĩ | hệ số (b) |
|---|---|---|---|---|---|---|---|
| ≤1 | 4.687 | +4.687 | 196 | 94,3% | 97,6% | 0,94 | 2,67 ± 0,09 |
| ≤2 | 8.254 | +3.567 | 301 | 95,1% | 96,7% | 1,66 | 2,64 ± 0,04 |
| ≤3 | 11.276 | +3.022 | 393 | 96,1% | 98,0% | 2,27 | 2,55 ± 0,05 |
| ≤4 | 13.140 | +1.864 | 471 | 94,5% | 94,5% | 2,64 | 2,54 ± 0,12 |
| ≤5 | 16.046 | +2.906 | 575 | 95,8% | 97,6% | 3,23 | 2,57 ± 0,09 |
| ≤6 | 17.129 | +1.083 | 636 | 95,3% | 97,2% | 3,45 | 2,50 ± 0,05 |
| ≤8 | 17.699 | +570 | 667 | 94,7% | 92,9% | 3,56 | 2,52 ± 0,03 |
| ≤10 | 17.703 | +4 | 667 | 94,7% | 92,9% | 3,56 | 2,51 ± 0,05 |

- **Kiểm chứng:** hàng ≤5 khớp E1 (16.046 cạnh, 575 tag, 2,57).
- **Kết luận:** hệ số gần phẳng (2,5–2,7), giảm nhẹ khi N tăng; không có điểm gãy. Chưa có căn cứ từ tín hiệu để đổi 5.
- **Hạn chế:** như E1. Phủ không đơn điệu (≤4 thấp, ≤8 thấp) vì tag phổ biến vượt/tụt khỏi mức chặn 0,10 khi N đổi.

---

## E3. Chốt tuần tự các ngưỡng, mỗi tham số khi các tham số sau nó TẮT

- **Ngày:** 2026-11-04
- **Script:** `experiments/threshold_sweep.py` (cùng phương pháp (b) như E1/E2); kiểm tra phụ: `experiments/top_tags_coverage_check.py`
- **Lệnh** (mặc định của các cờ là giá trị TẮT; truyền các giá trị đã chốt):
  1. `--stage count`
  2. `--stage cap --min-count 10`
  3. `--stage top --min-count 10 --max-frac 0.10`
  4. `--stage classes --min-count 10 --max-frac 0.10 --top 5 --min-deg 2`
  5. `--stage simk`
  (`--sample 3000 --repeats 5`, mỗi lệnh vài chục giây đến vài phút)
- **Kết quả thô:** `experiments/results/threshold_sweep_<stage>.json`
- **Kết quả:** số liệu đầy đủ trong `docs/dataset/THRESHOLD.md` mục 4.2–4.6, 5.3. Giá trị chốt: min-tag-count **10**, max-degree-frac 0,10, top-tags 5, common 0,01, broad 0,05, similar-top-k 5 (tag bậc 1 luôn bị bỏ, mục 4.5).
- **Khác E1:** khi bộ lọc sau còn tắt, hệ số tăng theo `min-tag-count` (2,05 không lọc → 2,22 ở 10 → bão hòa), trong khi E1 (top-tags 5, cap 0,10, tag bậc 1 đã bị bỏ) phẳng 2,5–2,6. Quyết định 5 của ngày 2026-11-04 (dựa trên E1) và kết quả tuần tự (10) khác nhau; **đã chốt 10 (D31)** cùng toàn bộ giá trị trên, code đã cập nhật. Một lần chạy trước đó trong cùng ngày dùng các giá trị cũ làm nền (không tắt) cho kết quả khác chỉ ở min-tag-count; đã được thay bằng lần chạy tuần tự này.
- **Cơ chế phủ giảm khi tăng top-tags** (`top_tags_coverage_check.py`, min-count 10): tag phổ biến vượt cap 0,10 bị bỏ cho mọi nghệ sĩ; số tag vượt cap 4 (N=3) → 7 (N≥4); nghệ sĩ có tag nhưng mất hết cạnh 22 → 102.
- **Hạn chế:** các quy tắc chọn là phán đoán (ghi trong từng mục); `similar-top-k` 3/5/10 không phân biệt được; chưa đo bản full; chưa đo Recall/NDCG.

---

## E4. Kiểm tra cục bộ các lớp tag theo bậc

- **Trạng thái:** script đã viết và thử trên dữ liệu giả (hệ số tín hiệu ≈ 1 như kỳ vọng với dữ liệu ngẫu nhiên); **chưa chạy trên dữ liệu thật**.
- **Script:** `experiments/inspect_tag_classes.py` (dùng lại `Ctx`, `build_tags`, `tag_factor` của `threshold_sweep.py`)
- **Lệnh:** `uv run python experiments/inspect_tag_classes.py [--sections bands strata tags grid stability]` (mặc định `--sample 3000 --repeats 5`; phần `stability` cần `reports/stage6_tag_degrees_*.csv` do `scripts/06_build_kg.py` ghi)
- **Kết quả thô:** `experiments/results/inspect_tag_classes.json`
- **Câu hỏi:** các giả định mà phân tích viết tay chưa kiểm được (`docs/EXPERIMENTS.md` mục 0): (1) hệ số tín hiệu theo bậc có điểm gãy nào không; (2) xu hướng giảm theo bậc có còn khi chia theo độ nổi tiếng của nghệ sĩ A không (loại trừ hiệu ứng độ nổi tiếng); (3) tag nào trong nhóm bậc cao kéo lệch hệ số của lớp; (4) độ phân biệt giữa các lớp của từng bộ ranh giới, kèm sai số; (5) bao nhiêu tag đổi lớp giữa bản eval và bản full.
- **Giới hạn:** chỉ là thước đo thay thế; không chọn được ranh giới tốt nhất cho Recall/NDCG (việc của `docs/EXPERIMENTS.md` A2–A4).
- **Kết quả:** (chưa có)
