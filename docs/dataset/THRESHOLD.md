<!--
THRESHOLD.md - Nguồn duy nhất cho các ngưỡng (siêu tham số) của giai đoạn 6: định nghĩa, giá trị chốt và lý do chọn.
Thay cho phần "Chọn tag" và các mục đo ngưỡng từng nằm trong stage_6.md (phần đó nay chỉ còn con trỏ về đây).
Nguồn số liệu: bộ nhớ đệm crawl `data/crawl/lastfm_cache.sqlite` (6.326 nghệ sĩ) + các cặp (user, bài) của tập train bản eval.
Ngày phân tích: 2026-11-04, đo lại TOÀN BỘ ngưỡng bằng `experiments/threshold_sweep.py` (nhật ký: `experiments/EXPERIMENTS.md`, thí nghiệm E3), theo đúng thứ tự chốt từng tham số: mỗi tham số được đo khi các tham số trước nó đã chốt và các tham số sau nó đang TẮT (không lọc). Mục nào cũng ghi rõ điều kiện đó. Giá trị trong file này là giá trị CHỐT (D31, 2026-11-04) và đã có trong code (`scripts/common/config.py`, `scripts/06_build_kg.py`); KG chưa được dựng lại với cấu hình này (mục 8).
Quyết định liên quan: D14, D16, D18, D20, D29, D30, D31 (DECISION_LOG).
-->

# Ngưỡng của KG (giai đoạn 6): Định nghĩa và lý do chọn

## 1. Tóm tắt

| Tham số | Ý nghĩa | Giá trị chốt | Vì sao (một dòng) | Chi tiết |
|---|---|---|---|---|
| 1. `--min-tag-count` | Last.fm chấm mỗi tag của một nghệ sĩ từ 0 đến 100 (tag số một luôn là 100). Tag có điểm thấp hơn ngưỡng coi là nhiễu và bỏ. Ví dụ nghệ sĩ có `rock` (87) và `chill` (4): `chill` bị bỏ | **10** | Khi chưa có bộ lọc nào khác, hệ số tăng theo ngưỡng rồi bão hòa từ 10 (2,22 ở 10 so với 2,05 không lọc; 2,22–2,26 ở 10–30) và độ phủ không đổi; ngưỡng 10 bỏ 51% cạnh, đều là cạnh yếu nhất | 4.2 |
| 2. `--max-degree-frac` | Tag gắn với nhiều hơn chừng này phần số nghệ sĩ thì bỏ, vì quá chung chung. Ví dụ KG có 5.000 nghệ sĩ, ngưỡng 0,10: tag gắn với hơn 500 nghệ sĩ (như `rock`) bị bỏ | **0,10** | So 0,075 / 0,10 / 0,15 thì hệ số tín hiệu như nhau (2,51 / 2,52 / 2,51); 0,075 mất 3,1 điểm phủ cặp train vô ích; 0,15 cho hai bản KG (eval, full) bộ tag khác nhau và kéo thêm tag chạm 22% cặp train; 0,10 nằm giữa một khoảng trống trong phân bố bậc nên cả hai bản bỏ đúng cùng 7 tag. Chưa phân thắng thua với ~0,13, sẽ thử ở `docs/EXPERIMENTS.md` | 4.3 |
| 3. `--top-tags` | Mỗi nghệ sĩ chỉ giữ tối đa chừng này tag, lấy các tag có điểm cao nhất. Ví dụ nghệ sĩ còn 7 tag sau bước trên thì chỉ giữ 5 tag điểm cao nhất | **5** | Hệ số phẳng (2,5–2,7) với mọi N; từ 5 lên 6 chỉ thêm 2,6% cạnh và từ 6 trở đi độ phủ không đổi; xuống 3 mất 25% cạnh | 4.4 |
| 4. `--common-degree-frac` | Chia các tag còn lại thành hai nhóm: tag gắn với **dưới** chừng này phần nghệ sĩ là *hiếm* (`artist_tag_specific`), từ đó trở lên là *phổ biến vừa* (`artist_tag_common`). Không bỏ thêm tag nào. Cần chia vì mô hình chỉ học một mức quan trọng cho mỗi loại quan hệ | **0,01** | Ranh giới giữa vùng hệ số 3,6 (dưới 1%) và 2,2 (1–5%) | 4.6 |
| 5. `--broad-degree-frac` (**mới**) | Chia tiếp nhóm phổ biến: tag gắn với từ chừng này phần nghệ sĩ trở lên (đến hết ngưỡng `--max-degree-frac`) là *rộng* (`artist_tag_broad`, ví dụ `british`, `folk`). Tách riêng để mô hình tự giảm tầm quan trọng của chúng. Không bỏ thêm tag nào | **0,05** | Ranh giới giữa vùng hệ số 2,2 (1–5%) và 1,75 (5–10%); mỗi lớp có ít nhất 3,8 nghìn cạnh (4,5 / 6,6 / 3,8 nghìn); `broad` là phán đoán, chờ thí nghiệm mô hình | 4.6 |
| 6. `--similar-top-k` | Mỗi nghệ sĩ chỉ được nối với chừng này nghệ sĩ giống nó nhất (chỉ tính nghệ sĩ có trong dữ liệu của ta). Ví dụ 5: nghệ sĩ A nối với 5 nghệ sĩ giống A nhất | **5** (mặc định tạm, **chưa chốt**) | Dữ liệu không phân biệt được k = 3, 5, 10: độ phủ gần như bằng nhau từ k = 1, hệ số cộng dồn luôn giảm khi k tăng (nên không chọn ra được 5), còn hệ số theo hạng vẫn cao ở hạng 6–10 (3,17). 5 là phán đoán; giá trị cuối do mô hình quyết (`docs/EXPERIMENTS.md` A5) | 5.3 |

**Quy tắc cố định (không phải tham số):** tag chỉ gắn một nghệ sĩ luôn bị bỏ, xem mục 4.5.

**Thứ tự chốt và điều kiện đo.** Mỗi tham số được đo khi các tham số trước nó đã chốt, còn các tham số sau nó **tắt** (không lọc: `top-tags` = 10 là tối đa Last.fm trả, tag bậc 1 chưa bị bỏ, `max-degree-frac` = không chặn):

| # | Tham số | Đã chốt trước đó | Chốt |
|---|---|---|---|
| 1 | `--min-tag-count` | (chưa có) | 10 |
| 2 | `--max-degree-frac` | min-tag-count = 10 | 0,10 |
| 3 | `--top-tags` | min-tag-count = 10, max-degree-frac = 0,10 | 5 |
| 4–5 | `--common-degree-frac`, `--broad-degree-frac` | + top-tags = 5 (tag bậc 1 đã bị bỏ) | 0,01 và 0,05 |
| 6 | `--similar-top-k` | toàn bộ ngưỡng tag | 5 (mặc định tạm, chờ A5) |

Quy tắc chọn trong từng mục: ưu tiên hệ số tín hiệu và độ phủ; khi hệ số phẳng thì chọn giá trị nhỏ nhất mà phần cạnh thêm hoặc độ phủ thêm của bước kế tiếp không đáng kể (D19). Các chỗ là phán đoán được ghi rõ. Đã chốt (D31); các núm còn để phiên mô hình thử nằm ở mục 8 và `docs/EXPERIMENTS.md`.

"Tín hiệu" trong cột "Vì sao" là hệ số tín hiệu (mục 3): 1,0 là không hơn ngẫu nhiên, càng cao càng tốt. "Bậc" và "tỉ lệ bậc" xem mục 2.

Số liệu của KG kết quả (số tag, số cạnh mỗi loại, tổng số bộ ba) sẽ được ghi lại sau khi dựng lại KG với cấu hình chốt ở bảng trên.

Năm quan hệ của KG: `performed_by`, `artist_tag_specific`, `artist_tag_common`, `artist_tag_broad`, `similar_to`.

## 2. Khái niệm dùng trong file này

- **Bậc của tag**: Số nghệ sĩ mang tag đó trong KG (sau khi lọc theo từng nghệ sĩ). Tag `rock` gắn với 1.337 nghệ sĩ thì bậc là 1.337.
- **Tỉ lệ bậc**: Bậc chia cho tổng số nghệ sĩ của KG. Bản eval có 4.972 nghệ sĩ, nên 1% = 50 nghệ sĩ, 5% = 249, 10% = 497. Bản full có 6.326 nghệ sĩ, nên 1% = 63, 5% = 316, 10% = 633. Ngưỡng theo **tỉ lệ** để hai bản hành xử như nhau.
- **`count` của tag là điểm tương đối 0–100**, không phải số người gắn tag. Tag đứng đầu của mỗi nghệ sĩ luôn bằng 100 (kiểm tra: 4.798/4.798 nghệ sĩ có tag đều như vậy). `--min-tag-count 10` nghĩa là "tag đạt ít nhất 10% độ mạnh của tag số một của nghệ sĩ đó".
- **`match` của `artist.getSimilar` cũng là điểm tương đối** so với nghệ sĩ giống nhất (luôn là 1,0).
- **Last.fm chỉ trả tối đa 10 tag cho mỗi nghệ sĩ** (trung vị 10, phân vị 90% cũng 10), và tối đa 50 nghệ sĩ tương tự.
- **Hệ số tín hiệu** (thước đo chính của phân tích, mục 3).

## 3. Cách đo: Hệ số tín hiệu

**Câu hỏi cần trả lời:** Một cạnh (cùng tag, hoặc `similar_to`) nối hai nghệ sĩ A và B thì có *tốt* không, tức là hai nghệ sĩ đó có thật sự "cùng gu" không? Đếm số cạnh chỉ cho biết cạnh nhiều hay ít, không cho biết cạnh tốt hay xấu.

**Ý tưởng:** Nếu A và B cùng gu thì những người nghe A cũng hay nghe B. Vậy ta đếm xem có bao nhiêu người nghe cả hai, rồi so với mức "ngẫu nhiên".

Cách đo gồm 4 bước, chỉ dùng dữ liệu **train** (không đụng valid/test nên không bị rò rỉ dữ liệu):

1. **Đếm người nghe chung.** Với cặp A, B có cạnh nối, đếm số user đã nghe cả A lẫn B.
2. **Tính mức ngẫu nhiên.** Nếu A và B chẳng liên quan gì nhau (độc lập), xác suất một user nghe cả hai là `(n_A / N) × (n_B / N)`, với N là số user, n_A là số người nghe A, n_B là số người nghe B. Nhân xác suất này với N để đổi sang **số người** kỳ vọng nghe cả hai: `n_A × n_B / N`. Số này không bằng 0 dù hai nghệ sĩ chẳng liên quan gì nhau. Lấy số đếm ở bước 1 chia cho mức này, ta được **độ lệch nghe chung**: cao hơn 1 nghĩa là nhiều người nghe chung hơn mức ngẫu nhiên.
3. **Làm công bằng với nghệ sĩ nổi tiếng.** Công thức ở bước 2 giả định mọi user nghe nhạc ngẫu nhiên như nhau, nhưng thực tế có user nghe rất nhiều bài và hai nghệ sĩ nổi tiếng thường cùng nằm trong danh sách của những user đó. Vì vậy hai nghệ sĩ nổi tiếng có nhiều người nghe chung hơn mức công thức dự đoán, kể cả khi không cùng gu. Để loại phần này ra, ta tạo một **cặp đối chứng**:
   - Giữ nguyên A.
   - Thay B bằng B', một nghệ sĩ chọn **ngẫu nhiên, không có cạnh nào nối với A**, nhưng **cùng nhóm độ nổi tiếng với B**.
   - Tính độ lệch nghe chung của cặp (A, B') theo đúng cách ở bước 1–2.

   Hai cặp (A, B) và (A, B') khác nhau ở một điểm duy nhất: (A, B) có cạnh, (A, B') không có. Độ nổi tiếng của B và B' như nhau nên phần chênh lệch còn lại là do "cùng gu".

   **Độ nổi tiếng và 10 nhóm:** Độ nổi tiếng của một nghệ sĩ là số user nghe nghệ sĩ đó trong train (chính là `n_A`, `n_B` ở bước 2). Xếp tất cả nghệ sĩ từ ít người nghe đến nhiều người nghe rồi cắt theo phân vị thành 10 nhóm có số nghệ sĩ gần bằng nhau (mỗi nhóm khoảng 10%, tức khoảng 497 nghệ sĩ ở bản eval). B' được bốc ngẫu nhiên từ cùng nhóm với B. *Lưu ý: script phân tích là script tạm nên cách cắt nhóm chính xác chưa được ghi lại, nội dung này mô tả cách cắt theo phân vị.*
4. **Chia hai số cho nhau:**

   **Hệ số tín hiệu = Độ lệch của cặp có cạnh ÷ Độ lệch của cặp đối chứng**

   Trong đó **độ lệch của cặp có cạnh** là độ lệch nghe chung (kết quả bước 2) của các cặp (A, B) có cạnh nối thật, là số người nghe chung thực tế ÷ số người nghe chung kỳ vọng nếu độc lập. Lấy mẫu 3.000 cặp có cạnh, tính độ lệch từng cặp rồi lấy trung bình. **Độ lệch của cặp đối chứng** là con số cùng loại, tính trên các cặp (A, B') tương ứng rồi lấy trung bình.

**Cách đọc hệ số:**
- 1,0: Cạnh không tốt hơn việc ghép ngẫu nhiên, tức là vô ích.
- 2,0: Hai nghệ sĩ có cạnh được nghe chung nhiều gấp 2 lần cặp ngẫu nhiên cùng độ nổi tiếng.
- 3,0: Gấp 3 lần. Càng cao thì cạnh càng "sạch".

**Ví dụ minh họa (số giả định, chỉ để dễ hình dung):** có 884 user; 200 người nghe A, 100 người nghe B. Số người kỳ vọng nghe chung nếu độc lập là 200 × 100 / 884 ≈ 23 người. Thực tế có 68 người nghe cả hai, nên độ lệch của cặp có cạnh = 68 / 23 ≈ 3,0. Cặp đối chứng (A với B' là nghệ sĩ ngẫu nhiên không có cạnh với A, cũng cỡ 100 người nghe) có độ lệch 1,5 (người nghe chung thực tế vẫn cao hơn mức độc lập vì B' cũng khá nổi tiếng). Hệ số tín hiệu = 3,0 / 1,5 = 2,0: cạnh này tốt gấp đôi ghép ngẫu nhiên.

**Phạm vi đo:** 4.972 nghệ sĩ của KG bản eval (mỗi nghệ sĩ có ≥ 10 user trong train), 884 user, 1,66 triệu cặp (user, bài) train. Mọi hệ số trong file là trung bình của 5 lần lấy mẫu (mỗi lần 3.000 cặp, seed 0–4), kèm độ lệch chuẩn qua 5 lần.

**Mọi hệ số trong file đã đo bằng cùng một cách (b)** (scripts `experiments/tag_count_signal.py`, `top_tags_signal.py`, `threshold_sweep.py`; thí nghiệm E1–E3). Các số của lần phân tích cũ 2026-11-02 (cách tính không còn ghi lại, thấp hơn: ≈ 1,1–3,0 với tag) đã được thay hết; không dùng lại. Hệ số của `similar_to` (≈ 2,3–4,1) **cao hơn** hệ số của tag (≈ 1,4–4,5 tuỳ nhóm) ở cùng mức xếp hạng nên chỉ so sánh trong cùng một bảng.

**Giới hạn:** đây là thước đo "gu có giống nhau không", **không phải** điểm cuối cùng của mô hình (xem mục 8).

**Vì sao dùng hệ số tín hiệu thay cho hệ số của LightKG.** Nói chính xác, nó **không thay thế**: lúc huấn luyện LightKG vẫn tự học một cặp hệ số (mỗi chiều một hệ số, gọi là *hệ số quan hệ*) cho mỗi loại quan hệ. Ta chỉ dùng hệ số tín hiệu để quyết định **cách chia quan hệ**, vì LightKG bỏ qua trọng số từng cạnh nên cách duy nhất để hai nhóm cạnh có mức quan trọng khác nhau là cho chúng hai tên quan hệ khác nhau (D18). Lập luận gồm ba bước:

1. Khi lan truyền, một nghệ sĩ nhận embedding của láng giềng nhân với hệ số quan hệ. Cạnh có ích khi hai đầu có cùng người nghe, vì khi đó embedding của láng giềng giúp đoán được người nghe mình.
2. Hệ số tín hiệu đo đúng điều đó trên train: hai nghệ sĩ có cạnh được nghe chung nhiều gấp bao nhiêu lần cặp ngẫu nhiên cùng độ nổi tiếng. Cạnh có hệ số tín hiệu cao thì láng giềng đoán tốt hơn, nên đáng nhận hệ số quan hệ lớn hơn.
3. Mỗi loại quan hệ chỉ có một hệ số quan hệ. Nếu một loại trộn cạnh có hệ số tín hiệu 3,6 với cạnh 1,7 thì một con số phải phục vụ cả hai và sẽ sai cho một nhóm. Chia thành loại riêng khi hệ số tín hiệu khác nhau rõ cho phép mô hình đặt hai hệ số quan hệ khác nhau.

**Giả định chưa kiểm chứng:** (a) hệ số tín hiệu càng cao thì hệ số quan hệ tối ưu càng lớn (chưa có thí nghiệm mô hình xác nhận); (b) thước đo xét từng cặp nghệ sĩ, còn mô hình chịu chuẩn hoá theo bậc, số láng giềng, các quan hệ chồng lên nhau, và được chấm bằng Recall/NDCG chứ không phải mức nghe chung. Vì vậy hệ số tín hiệu chỉ đủ để loại phương án rõ ràng tệ và để chia lớp ở chỗ chênh lệch lớn; khi hai phương án có hệ số tín hiệu gần nhau thì nó **không phân biệt được** và chỉ chạy mô hình mới phân định (mục 8).

## 4. Tag nghệ sĩ

### 4.1 Quy trình chọn tag (theo đúng thứ tự trong `06_build_kg.py`)

Chỉ có tag của nghệ sĩ (tag của bài đã bỏ, D30), nên chỉ có một "họ" thống kê bậc. Bài và cold-item nhận thông tin tag qua nghệ sĩ.

1. **Bỏ tag cá nhân và gộp cách viết (D29).**
   - **Tag cá nhân** là tag nói về người nghe chứ không nói về âm nhạc, ví dụ `seen live` (đã xem biểu diễn trực tiếp), `favorites` (yêu thích), `5 stars`. Chúng không cho biết nghệ sĩ thuộc thể loại nào nên không giúp nối hai nghệ sĩ cùng gu.
   - **Cách xác định:** không dùng mô hình hay thống kê, chỉ dùng một danh sách mẫu viết tay (biểu thức chính quy `_PERSONAL_TAG` trong `scripts/common/text_norm.py`). Tag được chuyển về chữ thường rồi **so khớp nguyên cả tag** với các mẫu sau, khớp thì bỏ:
     - tag trạng thái người nghe: `seen live`, `owned`, `check out`, `checkout`, `to listen`, `spotify`, `under 2000 listeners`, `favorite(s)` / `favourite(s)` (và `favourite …`), `i own …`, `album(s) i own`, `love`, `loved`, `loved track(s)`, số sao (`5 stars`, `4.5 stars`, `3/5 stars`, `five stars`, …);
     - tag `my …` **chỉ khi là cụm "của tôi" về thư viện nhạc**: `my top …`, `my favorites …`, `my best …`, `my own …`, `my music`, `my library`, `my collection`, `my playlist(s)`, `my song(s)`, `my track(s)`, `my album(s)`, `my stuff`, `my cd(s)`, `my radio`, `my mix`. Không dùng mẫu `my .*` chung chung vì sẽ bỏ nhầm tên ban nhạc như `my chemical romance`, `my bloody valentine`, `my morning jacket`;
     - tag nhiễu không phải thể loại (thêm sau khi đối chiếu với dữ liệu crawl): `need to rate`, `recommended`, `pay attention`, `genius`, `kickasstic`, `smoothly sexy sounding`, `sexy`, `lidarr`, `home collection`, `all`, và tên người hoặc phim `mike patton`, `nick cave`, `u2`, `scrubs`, `grey's anatomy`.
   - **Đối chiếu với dữ liệu crawl (6.324 nghệ sĩ, 60.339 lượt gắn tag):** nhóm tag trạng thái người nghe (danh sách gốc) chỉ bắt 42 lượt (0,07%), tất cả có `count` ≤ 8 nên bước `--min-tag-count 10` cũng đã loại; nhóm tag nhiễu bổ sung mỗi tag gắn 2–14 nghệ sĩ có `count` ≥ 10.
   - **Giới hạn:** danh sách vẫn là mẫu viết tay, tag nhiễu khác không có trong danh sách vẫn lọt qua (xem ghi chú chất lượng ở mục 4.5). Muốn bỏ thêm thì thêm mẫu vào `_PERSONAL_TAG`.
   - **Gộp cách viết:** `hip hop` = `hip-hop` = `hiphop` thành một tag (khóa gộp bỏ khoảng trắng, `-`, `_`, `.`). Nếu một nghệ sĩ có cả hai cách viết thì lấy `count` lớn hơn.
2. **Lọc theo từng nghệ sĩ** (`--min-tag-count`, `--top-tags`): Chỉ giữ tag có `count` ≥ ngưỡng, rồi mỗi nghệ sĩ giữ tối đa N tag có `count` cao nhất (bằng nhau thì xếp theo tên).
3. **Lọc theo bậc tag trong cả KG** (quy tắc cố định bỏ tag bậc 1, `--max-degree-frac`, và phân lớp bằng `--common-degree-frac`, `--broad-degree-frac`). Mỗi tag đi qua ba cửa, theo thứ tự:
   - Bậc **nhỏ hơn 2** (tức tag chỉ gắn một nghệ sĩ): bỏ (quy tắc cố định, mục 4.5);
   - Tỉ lệ bậc **lớn hơn** `--max-degree-frac`: bỏ (chặn nút trung tâm, D14);
   - Các tag còn lại được **phân lớp** (không bỏ thêm tag nào): tỉ lệ bậc < `--common-degree-frac` là `specific`; từ đó đến < `--broad-degree-frac` là `common`; từ `--broad-degree-frac` trở lên (đến hết `--max-degree-frac`) là `broad`.
4. **Tag bị loại ở bước 3 không được thay bằng tag khác.** Ví dụ nghệ sĩ X sau bước 2 còn 5 tag: `rock`, `indie`, `chicago house`, `british`, `mellow`. Nếu `rock` bị bỏ ở bước 3 vì quá phổ biến thì X chỉ còn 4 cạnh tag. Tag hạng 6 của X (nếu có) **không** được kéo lên bù vào chỗ trống, vì ở bước 2 nó đã bị cắt khỏi top 5.
   - *Có thể làm ngược lại:* Lọc theo bậc tag trước, rồi mới lấy top-5 trong các tag còn sống. Khi đó X sẽ có đủ 5 tag.
   - *Đã thử cách ngược lại:* Tỉ lệ nghệ sĩ có ít nhất một cạnh tag chỉ tăng từ 95,6% lên 95,7% (với `--max-degree-frac` 0,10), gần như không đổi. Nên giữ thứ tự hiện tại, không sửa code.

**Vì sao phải tách lớp:** LightKG chỉ học **một hệ số cho mỗi loại quan hệ** và bỏ qua trọng số từng cạnh. Cách duy nhất để mô hình coi tag phổ biến khác tag hiếm là cho chúng tên quan hệ khác nhau (D18).

Ví dụ với 10.000 nghệ sĩ, `common 0,01`, `broad 0,05`, `max 0,10`: tag bậc 1 → bỏ; bậc 2–99 → `specific`; bậc 100–499 → `common`; bậc 500–1.000 → `broad`; bậc trên 1.000 → bỏ.

### 4.2 `--min-tag-count` = 10

**Thứ tự chốt: tham số này là cái một.** Đã chốt trước đó: chưa có tham số nào. Các tham số chưa chốt đều ở trạng thái **tắt** (không lọc) khi đo: `--top-tags` = 10 (không giới hạn), tag bậc 1 chưa bị bỏ, `--max-degree-frac` = không chặn.

**Định nghĩa:** tag có `count` (tương đối 0–100) dưới ngưỡng thì bỏ, xét riêng từng nghệ sĩ. Ví dụ nghệ sĩ có `rock` (87) và `chill` (4): với ngưỡng 10 thì `chill` bị bỏ. Đây là ngưỡng một phía: giữ mọi tag có `count` ≥ ngưỡng.

**Hệ số tín hiệu ở bảng này** là hệ số tín hiệu theo cách (b) của mục 3, tính cho toàn bộ cạnh tag (nghệ sĩ, tag) còn lại sau khi bỏ tag `count` dưới ngưỡng (cộng dồn): nó cho biết hai nghệ sĩ cùng có cạnh được nghe chung nhiều gấp bao nhiêu lần so với cặp ngẫu nhiên cùng độ nổi tiếng (1,0 là không hơn ngẫu nhiên, càng cao càng tốt). Cách tính xem mục 3; đo bằng `experiments/threshold_sweep.py` (E3).

**Kết quả** (bản eval, 4.972 nghệ sĩ, 1,66 triệu cặp train):

| `--min-tag-count` | Cạnh tag | Số tag | Phủ nghệ sĩ | Phủ cặp train | Tag/nghệ sĩ | Hệ số tín hiệu |
|---|---|---|---|---|---|---|
| 0 hoặc 1 (không lọc) | 46.372 | 3.409 | 96,5% | 98,4% | 9,33 | 2,05 ± 0,05 |
| 3 | 31.110 | 1.662 | 96,5% | 98,4% | 6,26 | 2,10 ± 0,07 |
| 5 | 27.435 | 1.317 | 96,5% | 98,4% | 5,52 | 2,12 ± 0,08 |
| **10 (chốt)** | **22.514** | **975** | **96,5%** | **98,4%** | **4,53** | **2,22 ± 0,03** |
| 15 | 20.118 | 859 | 96,5% | 98,4% | 4,05 | 2,26 ± 0,05 |
| 20 | 18.484 | 771 | 96,5% | 98,4% | 3,72 | 2,24 ± 0,04 |
| 30 | 16.083 | 658 | 96,5% | 98,4% | 3,23 | 2,23 ± 0,03 |
| 40 | 13.034 | 543 | 96,5% | 98,4% | 2,62 | 2,29 ± 0,06 |
| 70 | 7.986 | 394 | 96,5% | 98,4% | 1,61 | 2,55 ± 0,04 |

"Phủ nghệ sĩ" là tỉ lệ nghệ sĩ có ít nhất một cạnh tag; "phủ cặp train" là tỉ lệ cặp (user, bài) trong train mà nghệ sĩ của bài có ít nhất một cạnh tag. Độ phủ không đổi ở mọi ngưỡng vì tag đứng đầu của mỗi nghệ sĩ luôn có `count` = 100 nên không bao giờ bị bỏ.

**Vì sao chốt 10:**
- Khi chưa có bộ lọc nào khác, ngưỡng `count` là bộ lọc nhiễu duy nhất, nên hệ số tăng theo ngưỡng: 2,05 (không lọc) → 2,12 (5) → **2,22 (10)**, rồi gần phẳng ở 2,22–2,29 từ 10 đến 40. 10 là điểm đầu tiên đạt vùng bão hòa.
- Độ phủ không bị ảnh hưởng ở mọi ngưỡng, nên lọc `count` không có giá phải trả về phủ.
- Ngưỡng 10 bỏ 23.858 cạnh (51%), đều là tag điểm thấp. Ngưỡng 70 có hệ số cao nhất (2,55) nhưng chỉ còn 1,61 tag mỗi nghệ sĩ, mất 83% cạnh; quá ít.
- **Hạn chế và khác với quyết định ngày 2026-11-04 (giá trị 5):** quyết định đó dựa trên thí nghiệm E1, đo khi `top-tags` = 5, `max-degree-frac` = 0,10 đã áp dụng và tag bậc 1 đã bị bỏ; ở điều kiện đó hệ số gần như phẳng (2,5–2,6) với mọi ngưỡng từ 1 đến 70 (5: 2,57; 10: 2,52) vì giới hạn 5 tag đã loại gần hết tag điểm thấp. Tức là ngưỡng `count` quan trọng khi nó là bộ lọc đầu tiên, và ít quan trọng khi các bộ lọc sau đã chạy; chênh lệch giữa 5 và 10 trong KG cuối nhỏ (14.911 so với 16.046 cạnh tag). Đã chốt **10** theo thủ tục tuần tự (D31); `KG_MIN_TAG_COUNT = 10` trong `config.py`.

**Dữ liệu thô:** trong 60.339 lượt (nghệ sĩ, tag) Last.fm trả về, 25.144 lượt (42%) có `count` < 5: phần lớn tag Last.fm trả về là tag điểm rất thấp ("đuôi dài").

### 4.3 `--max-degree-frac` = 0,10

**Thứ tự chốt: tham số này là cái hai.** Đã chốt trước đó: `--min-tag-count` = 10 (mục 4.2). Các tham số chưa chốt đều ở trạng thái **tắt** (không lọc) khi đo: `--top-tags` = 10 (không giới hạn), tag bậc 1 chưa bị bỏ.

**Định nghĩa:** tag có tỉ lệ bậc **lớn hơn** ngưỡng thì bỏ. Lý do (D14): mô hình kiểu LightGCN lan truyền thông tin qua cạnh, nên tag gắn với quá nhiều nút gần như nối mọi thứ với mọi thứ, tạo nhiễu.

**Hệ số tín hiệu ở bảng này** là hệ số tín hiệu theo cách (b) của mục 3, tính cho các cạnh tag còn lại sau khi bỏ tag vượt ngưỡng (bảng 1, cộng dồn), hoặc cho các tag thuộc một khoảng bậc (bảng 2, các khoảng loại trừ nhau): nó cho biết hai nghệ sĩ cùng có cạnh được nghe chung nhiều gấp bao nhiêu lần so với cặp ngẫu nhiên cùng độ nổi tiếng (1,0 là không hơn ngẫu nhiên, càng cao càng tốt). Cách tính xem mục 3; đo bằng `experiments/threshold_sweep.py` (E3).

**Bảng 1: quét ngưỡng (cộng dồn)** (bản eval):

| `max-degree-frac` | Cạnh tag | Số tag | Phủ nghệ sĩ | Phủ cặp train | Tag/nghệ sĩ | Hệ số tín hiệu |
|---|---|---|---|---|---|---|
| 0,03 | 9.212 | 942 | 84,8% | 74,8% | 1,85 | 2,94 ± 0,04 |
| 0,05 | 11.893 | 956 | 89,8% | 83,0% | 2,39 | 2,81 ± 0,04 |
| 0,075 | 14.930 | 966 | 94,6% | 94,3% | 3,00 | 2,51 ± 0,06 |
| **0,10 (chốt)** | **15.818** | **968** | **96,0%** | **97,4%** | **3,18** | **2,52 ± 0,06** |
| 0,15 | 16.403 | 969 | 96,4% | 98,3% | 3,30 | 2,51 ± 0,03 |
| 0,20 | 18.908 | 972 | 96,5% | 98,4% | 3,80 | 2,33 ± 0,04 |
| không chặn | 22.514 | 975 | 96,5% | 98,4% | 4,53 | 2,22 ± 0,03 |

**Bảng 2: hệ số theo bậc của tag** (không chặn; 4.972 nghệ sĩ; các khoảng bậc loại trừ nhau):

| Bậc (số nghệ sĩ) | Tỉ lệ bậc | Số tag | Số cạnh | Hệ số tín hiệu |
|---|---|---|---|---|
| 2 | < 0,05% | 107 | 214 | 4,51 ± 0,53 |
| 3–4 | ~0,06–0,08% | 105 | 359 | 4,79 ± 0,36 |
| 5–9 | 0,1–0,2% | 108 | 714 | 3,89 ± 0,12 |
| 10–24 | 0,2–0,5% | 94 | 1.441 | 3,82 ± 0,05 |
| 25–49 | 0,5–1% | 53 | 1.852 | 3,04 ± 0,04 |
| 50–99 | 1–2% | 27 | 1.860 | 2,53 ± 0,04 |
| 100–249 | 2–5% | 33 | 5.024 | 2,07 ± 0,05 |
| 250–497 | 5–10% | 12 | 3.925 | 1,73 ± 0,04 |
| ≥ 498 | > 10% | 7 | 6.696 | **1,39 ± 0,03** |

Hệ số **giảm đều khi bậc tăng**, không có "vách đá". Bảy tag bậc trên 10%: `rock` 27,5%, `indie` 23,8%, `electronic` 21,2%, `alternative` 19,7%, `female vocalists` 15,6%, `pop` 15,1%, `indie rock` 11,8%. Xem riêng từng tag: `rock` 1,19, `alternative` 1,17, `female vocalists` 1,25, `indie` 1,52, `electronic` 1,51, `indie rock` 1,64, `pop` 1,60 (mỗi số ± 0,03–0,08).

**Bậc tính theo nghệ sĩ đánh giá thấp "tầm với" thật của tag**: nghệ sĩ nổi tiếng có nhiều bài và nhiều lượt nghe nên tag gắn vào họ lan xa hơn. (Số của lần phân tích 2026-11-02, đo ở `min-tag-count` 10; không phải hệ số tín hiệu nên không cần đo lại.)

| Tag | % nghệ sĩ | % bài của KG | % cặp train |
|---|---|---|---|
| `rock` (bị chặn) | 26,9 | 37,7 | 46,7 |
| `alternative` (bị chặn) | 19,6 | 34,1 | 45,9 |
| `indie rock` (bị chặn) | 11,5 | 17,6 | 21,8 |
| `alternative rock` | 5,8 | 9,6 | 14,0 |
| `classic rock` | 6,6 | 9,1 | 10,1 |
| `singer-songwriter` | 9,7 | 12,4 | 12,4 |
| `british` | 7,0 | 7,4 | 9,1 |
| `soul` | 5,2 | 3,1 | 2,4 |

Một tag chiếm 10% nghệ sĩ có thể đã chạm 15–20% số cặp train. Không đổi cách đo bậc (giữ đơn giản, D19), nhưng đây là lý do phải cẩn thận khi nới cap.

**Các tag nằm quanh cap** (bậc đo ở KG cuối, `top-tags` 5; hệ số riêng từng tag đo ở bảng 2, không chặn):

| Tag | % nghệ sĩ, bản eval | % nghệ sĩ, bản full | Hệ số riêng | Với cap 0,10 |
|---|---|---|---|---|
| `singer-songwriter` | 9,7 | 9,3 | nhóm 5–10%: 1,73 | giữ |
| `indie rock` | 11,5 | 10,6 | 1,64 | bỏ |
| `pop` | 14,9 | 14,6 | 1,60 | bỏ |
| `female vocalists` | 15,4 | 14,9 | 1,25 | bỏ |
| `alternative` | 19,6 | 17,5 | 1,17 | bỏ |
| `electronic` | 21,1 | 22,0 | 1,51 | bỏ |
| `indie` | 23,6 | 22,4 | 1,52 | bỏ |
| `rock` | 26,9 | 24,3 | 1,19 | bỏ |

Chọn cap thực chất là chọn giữ hay bỏ vài tag trong bảng này.

**So sánh ba giá trị 0,075 / 0,10 / 0,15** (số của bảng 1):

| | 0,075 | **0,10 (chốt)** | 0,15 |
|---|---|---|---|
| Cạnh tag | 14.930 | 15.818 | 16.403 |
| Phủ cặp train | 94,3% | 97,4% | 98,3% |
| Hệ số tín hiệu | 2,51 | 2,52 | 2,51 |
| So với 0,10 | bỏ thêm `singer-songwriter` | (mốc) | giữ thêm `indie rock` và `pop` (ở KG cuối) |
| Hai bản KG có cùng bộ tag? | có | có | **không** |

- **0,075 loại:** hệ số không hơn (2,51 so với 2,52, trong sai số), nhưng phủ cặp train mất 3,1 điểm phần trăm. Mất này do đúng một tag, `singer-songwriter`, thuộc nhóm 5–10% có hệ số 1,73 (không phải nhiễu). Nghệ sĩ nổi tiếng thường chỉ mang tag rộng nên mất tag nhiều nhất. Bỏ nó là mất thông tin mà không được gì.
- **0,15 loại:** hệ số cũng như nhau, phủ chỉ hơn 0,9 điểm. Hai vấn đề:
  1. Tỉ lệ bậc tính theo số nghệ sĩ của từng bản KG (4.972 ở eval, 6.326 ở full) nên cùng một cap cho hai bộ tag khác nhau: `female vocalists` là 15,4% ở eval (bị bỏ) nhưng 14,9% ở full (lọt vào), mà hệ số của nó chỉ 1,25. Tham số chọn trên bản eval sẽ không còn đúng với bản full, là bản dùng thật. `pop` nằm sát mốc (14,9%) nên chỉ lệch một nghệ sĩ là đổi.
  2. Tag được thêm vào (`indie rock`) chạm khoảng 22% số cặp train, cao hơn mọi tag đang giữ (tối đa khoảng 14%; số từ bảng "tầm với" bên dưới).
- **0,10 chọn:** nằm giữa một khoảng trống trong phân bố bậc (không tag nào có tỉ lệ từ 9,7% đến 10,6% ở cả hai bản), nên cả hai bản đều giữ `singer-songwriter` và bỏ đúng 7 tag trên.

**Vì sao không còn quy tắc "hệ số dưới 1,5 thì bỏ"** (bản trước của mục này dùng quy tắc đó): hệ số không giảm đều theo bậc. `indie rock` (1,64), `pop` (1,60), `indie` (1,52), `electronic` (1,51) đều trên 1,5 trong khi `rock`, `alternative`, `female vocalists` (1,17–1,25) thấp. Cap theo bậc không tách được hai nhóm này, và áp quy tắc cho từng tag sẽ giữ bốn tag lớn.

**Vì sao không chỉ dựa vào bảng 1:** hệ số ở bảng 1 là số cộng dồn, nên phần thêm giữa hai hàng chỉ suy ra được từ hiệu của chúng, mà phần thêm nhỏ so với sai số. Ước lượng thô cho đoạn 0,10 → 0,15 là 2,3 ± 1,9, trong khi đo riêng `indie rock` cho 1,64. Vì vậy việc "hệ số đi ngang từ 0,075 đến 0,15" chỉ cho biết bảng không phân biệt được các mức này; phải dùng thêm bảng 2 và hệ số riêng từng tag.

**Hạn chế:**
- Không tag nào trên cap là nhiễu thuần (cả 7 tag đều có hệ số > 1); lý do bỏ chúng là rủi ro cấu trúc của mô hình kiểu LightGCN (D14), mà hệ số tín hiệu không đo được.
- Bảng 1 đo khi `top-tags` = 10 (chưa chốt); KG cuối dùng 5 nên bậc các tag thấp hơn một chút (ví dụ `pop` 750 so với 742).
- **Chưa phân thắng thua giữa 0,10 và ~0,13** (cap trong khoảng 0,12–0,14 cho cùng bộ tag ở cả hai bản và chỉ khác 0,10 ở chỗ giữ thêm `indie rock`). Cách duy nhất là chạy mô hình; xem `docs/EXPERIMENTS.md`.

### 4.4 `--top-tags` = 5

**Thứ tự chốt: tham số này là cái ba.** Đã chốt trước đó: `--min-tag-count` = 10 (mục 4.2), `--max-degree-frac` = 0,10 (mục 4.3). Các tham số chưa chốt đều ở trạng thái **tắt** (không lọc) khi đo: tag bậc 1 chưa bị bỏ.

**Định nghĩa:** sau khi lọc theo `count`, mỗi nghệ sĩ chỉ giữ N tag có `count` cao nhất, để mỗi nút có ít cạnh tag và tập trung vào tag đặc trưng nhất.

**Hệ số tín hiệu ở bảng này** là hệ số tín hiệu theo cách (b) của mục 3, tính cho toàn bộ cạnh tag còn lại khi mỗi nghệ sĩ giữ N tag mạnh nhất (cộng dồn, không phải riêng từng hạng): nó cho biết hai nghệ sĩ cùng có cạnh được nghe chung nhiều gấp bao nhiêu lần so với cặp ngẫu nhiên cùng độ nổi tiếng (1,0 là không hơn ngẫu nhiên, càng cao càng tốt). Cách tính xem mục 3; đo bằng `experiments/threshold_sweep.py` (E3).

| `top-tags` | Cạnh tag | Thêm so với N trước | Số tag | Phủ nghệ sĩ | Phủ cặp train | Tag/nghệ sĩ | Hệ số tín hiệu |
|---|---|---|---|---|---|---|---|
| 1 | 4.798 | +4.798 | 307 | 96,5% | 98,4% | 0,97 | 2,68 ± 0,07 |
| 2 | 8.421 | +3.623 | 469 | 95,5% | 96,7% | 1,69 | 2,61 ± 0,01 |
| 3 | 11.511 | +3.090 | 643 | 96,3% | 98,0% | 2,32 | 2,58 ± 0,04 |
| 4 | 13.408 | +1.897 | 826 | 94,8% | 94,5% | 2,70 | 2,60 ± 0,04 |
| **5 (chốt)** | **15.313** | +1.905 | **918** | **95,9%** | **97,1%** | **3,08** | **2,59 ± 0,05** |
| 6 | 15.713 | +400 | 953 | 96,0% | 97,4% | 3,16 | 2,57 ± 0,02 |
| 8 | 15.815 | +102 | 966 | 96,0% | 97,4% | 3,18 | 2,53 ± 0,08 |
| 10 | 15.818 | +3 | 968 | 96,0% | 97,4% | 3,18 | 2,52 ± 0,06 |

Last.fm trả tối đa 10 tag nên 10 là không giới hạn. "Thêm so với N trước" là số cạnh tăng thêm so với hàng ngay trên.

**Vì sao 5** (quy tắc: hệ số phẳng nên chọn N nhỏ nhất mà bước kế tiếp chỉ thêm dưới 3% cạnh):
- **Hệ số không phân biệt được các N**: 2,5–2,7, giảm rất nhẹ khi N tăng, không có điểm gãy; chênh lệch nằm trong sai số.
- Từ 5 lên 6 chỉ thêm 400 cạnh (+2,6%); từ 6 trở đi đồng nghĩa không đổi gì (8 và 10 gần như giống hệt). Xuống 3 mất 3.802 cạnh (−25%).
- **Phủ không đơn điệu** (N = 2 và 4 thấp hơn các mức kế bên) vì khi N đổi, tag phổ biến vượt hoặc tụt khỏi mức chặn `max-degree-frac`; đã kiểm chứng bằng `experiments/top_tags_coverage_check.py` (E3): số tag vượt cap tăng từ 4 (N = 3) lên 7 (N ≥ 4), kéo theo 80 nghệ sĩ mất hết cạnh tag (22 → 102 nghệ sĩ).
- **Hạn chế:** chênh lệch giữa các N nằm trong sai số và thước đo không đo Recall/NDCG. Nếu muốn, `top-tags` 3 so với 5 so với 8 là một thí nghiệm mô hình đáng thử.

### 4.5 Quy tắc cố định: bỏ tag chỉ gắn một nghệ sĩ

**Đây là quy tắc, không phải tham số:** hằng `KG_MIN_TAG_DEGREE = 2` trong `config.py`, không có tùy chọn dòng lệnh và không tinh chỉnh. Tag có bậc 1 (chỉ gắn đúng một nghệ sĩ) bị bỏ.

**Vì sao bỏ:** tag bậc 1 là ngõ cụt. Giả sử tag A chỉ gắn với nghệ sĩ B, và B, C là hai nghệ sĩ có `similar_to`. Đường A–B–C có tồn tại, nhưng A không nối được nghệ sĩ nào ngoài B. Nhờ lan truyền nhiều tầng, A nhận được thông tin của C (qua B, từ tầng 2), nhưng A chỉ có một đường ra là B, nên mọi thứ A nhận đều quay về B, mà B đã nhận trực tiếp thông tin của C qua `similar_to`. Thứ mới duy nhất là một tham số khởi đầu riêng mà chỉ B dùng; ngoài ra tag làm tăng bậc của B (phần B truyền đi bị chia nhỏ hơn). Đây là lập luận từ kiến trúc kiểu LightGCN, chưa đo bằng Recall/NDCG; hệ số tín hiệu cũng không có cặp nào để đo cho tag bậc 1. Tag bậc 2 trở lên khác: tag gắn B và D tạo đường B–tag–D mà trước đó không có.

**Số liệu** (bản eval, `top-tags` 5, `max-degree-frac` 0,10): bỏ tag bậc 1 là bỏ 402 tag và 402 cạnh (2,6% cạnh tag), phủ nghệ sĩ từ 95,9% xuống 95,6%, phủ cặp train không đổi (97,1%), hệ số tín hiệu 2,59 → 2,54 (trong sai số ± 0,06). Không nâng quy tắc lên "bỏ tag bậc dưới 3": tag bậc 2 (107 tag, 214 cạnh) và bậc 3–4 (105 tag, 359 cạnh) có hệ số 4,51 và 4,79, cao nhất mọi nhóm (bảng 2 mục 4.3); tag như `chicago house` hay `afrobeat` chỉ gắn 2–3 nghệ sĩ nhưng đúng là những nghệ sĩ cùng gu.

Ghi chú chất lượng (không phải ngưỡng): nhóm tag hiếm có lẫn tag nhiễu, như tên người (`nick cave`, `mike patton`, `queen`), tag không phải thể loại (`kickasstic`, `sexy`, `grey's anatomy`, `all`, `home collection`), và cách viết số ít/số nhiều chưa gộp (`female vocalist` 2 nghệ sĩ so với `female vocalists` 764). Nhóm này nhỏ, không đáng đổi ngưỡng; nếu muốn dọn, mở rộng `is_personal_tag` / `tag_key` trong `scripts/common/text_norm.py`.

### 4.6 `--common-degree-frac` = 0,01 và `--broad-degree-frac` = 0,05 (ba lớp)

**Chốt cố định:** chia tag còn lại thành 3 lớp theo tỉ lệ nghệ sĩ gắn với tag (không bỏ thêm tag nào):

| Lớp | Tỉ lệ nghệ sĩ gắn tag | Hệ số tín hiệu | Cạnh | Tag |
|---|---|---|---|---|
| `artist_tag_specific` (hiếm) | dưới 1% | 3,61 ± 0,07 | 4.513 | 455 |
| `artist_tag_common` (phổ biến vừa) | 1% đến dưới 5% | 2,25 ± 0,05 | 6.635 | 58 |
| `artist_tag_broad` (rộng, vd `british`, `folk`) | 5% đến 10% (cap) | 1,77 ± 0,05 | 3.789 | 12 |

(Bản eval, đo bằng `experiments/inspect_tag_classes.py`. Hệ số tín hiệu: xem mục 3; càng cao thì hai nghệ sĩ chung tag càng hay được nghe chung.)

**Vì sao giữ cả `broad`, không chỉ `common`:**
- Nếu không có `broad`, lớp `common` phải chứa mọi tag từ 1% đến 10%: 10.426 cạnh (70% tổng số), hệ số trung bình 2,07 nhưng bên trong lẫn tag mạnh (khoảng 2,2) với tag yếu (khoảng 1,75). Mô hình chỉ học một mức quan trọng cho cả lớp, nên không thể vừa tin tag 2% (như `jazz`) vừa giảm tầm quan trọng của tag 8% (như `dance`, `british`).
- Mô hình giống LightGCN (lan truyền tuyến tính, chuẩn hóa theo bậc) nên tag rộng là nguồn nhiễu đã biết. Có lớp riêng thì mô hình tự hạ hệ số của lớp `broad` về gần 0 mà không ảnh hưởng lớp `common`.
- Bỏ hẳn tag trên 5% (hạ cap xuống 0,05) thì mất 3.789 cạnh mà chúng vẫn hơn ngẫu nhiên rõ rệt (1,77, so với 1,0 là không hơn ngẫu nhiên). Tách ra thì giữ được chúng, chi phí chỉ là thêm đúng một loại quan hệ.
- **Nhưng đây mới là giả thuyết.** Số đo cho thấy `broad` chỉ nâng độ phân biệt từ 0,70 lên 0,73, nằm trong nhiễu. Nên mặc định giữ `broad`, và để mô hình quyết (A2, A4 bên dưới).

**Kế hoạch thử nghiệm** (chi tiết và luật quyết ở `docs/EXPERIMENTS.md`). Mỗi bước chốt xong mới sang bước sau; ít nhất 3 seed, chọn trên tập valid, so NDCG@K:

| Bước | Gom các cấu hình | Câu hỏi | Cách quyết |
|---|---|---|---|
| A2 | 1 lớp, 2 lớp (1%), **3 lớp (1% / 5%, mặc định)** | Có cần chia lớp, và có cần `broad` không | 3 lớp chỉ giữ nếu hơn 2 lớp quá một độ lệch chuẩn giữa các seed; 2 lớp chỉ giữ nếu hơn 1 lớp quá một độ lệch chuẩn. Hòa thì chọn phương án ít quan hệ hơn |
| A3 | Chỉ làm nếu A2 giữ 3 lớp: **1% / 5%**, 0,5% / 3%, 1% / 3%, 2% / 5% | Mốc nằm ở đâu | Mốc khác chỉ thắng nếu hơn mặc định quá một độ lệch chuẩn, ngược lại giữ mặc định. Với 0,5% / 3% phải dựng KG hai bản kiểm trước (10 tag đổi lớp, nhiều hơn mặc định). Không thử 7% vì lớp `broad` chỉ 3 tag |
| A4 | `broad` riêng (mặc định), gộp vào `common` (cap 10%), bỏ (cap 5%) | Tag 5–10% nên giữ riêng, gộp hay bỏ | Hàng "gộp" trùng với "2 lớp" của A2 nên chạy một lần dùng cho cả hai |

**Cấu hình mặc định: 1% / 5% (3 lớp, cap 10%).** Mốc khác chỉ thay mặc định khi mô hình cho thấy rõ hơn. Nếu A2 cho thấy 1 hoặc 2 lớp đủ tốt, ta bỏ luôn tham số `--broad-degree-frac` và/hoặc `--common-degree-frac`.

**Vì sao phải chia lớp:** mô hình chỉ học một mức quan trọng cho mỗi loại quan hệ. Nếu gộp tất cả vào một lớp, tag hiếm (rất có ích) và tag rộng (gần như vô dụng) bị coi như nhau.

**Vì sao chọn các mốc này:**
- **Việc tách `specific` ra thì chắc, còn vị trí chính xác của mốc thì không.** Một lớp duy nhất cho độ phân biệt giữa các lớp bằng 0; tách ở 0,5%, 1% hoặc 2% đều lên khoảng 0,65–0,70, ngang nhau trong sai số. Nghĩa là "nên tách quanh 1%" có căn cứ, nhưng 1% không hơn 0,5% hay 2% bằng số liệu. Ta chọn 1% vì nó nằm giữa hai mốc kia và là mốc tròn; 0,5% và 2% được giữ lại để thử bằng mô hình.
- **Hệ số giảm đều theo độ phổ biến, không có điểm gãy** nên không có mốc "đúng" duy nhất. Giảm này không phải do nghệ sĩ nổi tiếng: trong từng nhóm độ nổi tiếng (thấp, vừa, cao) hệ số vẫn giảm khi tag phổ biến hơn.
- **Mốc 5% (tách `broad`): là phán đoán.** Đây là một mốc tròn, ở đó hệ số rơi xuống dưới 2 (còn 1,77), vẫn hơn ngẫu nhiên nên không bỏ. Tách ra chỉ tốn thêm một loại quan hệ. Lợi ích đo được rất nhỏ (độ phân biệt 0,73 so với 0,70 khi không có `broad`, nằm trong nhiễu).
- **Mỗi lớp có ít nhất 3,8 nghìn cạnh**, đủ để mô hình học một mức quan trọng.
- **Ổn định:** khi đổi từ dữ liệu bản eval sang bản full, chỉ 3 tag đổi lớp (`jazz`, `lo-fi`, `pop punk`). Cũng không có tag nào bị loại hẳn hoặc được thêm vào chỉ vì vượt hay lọt ngưỡng 10% (`--max-degree-frac`). Nói cách khác, cách chia lớp gần như giống nhau ở hai bản.

**Giới hạn cần biết:** độ phổ biến của tag chỉ là thước đo thô. Trong cùng một lớp, hệ số từng tag chênh rất xa (vd trong 2–5%: `trance` 4,73, `lounge` 4,06, `swedish` 1,15). Số đo không đủ để phân biệt các bộ ranh giới gần nhau, nên chọn tiếp phải dựa vào mô hình.

**Các ranh giới đã thử** (bản eval; "—" nghĩa là không có lớp đó):

| `common` | `broad` | Lớp `specific`: cạnh / hệ số | Lớp `common`: cạnh / hệ số | Lớp `broad`: cạnh / hệ số |
|---|---|---|---|---|
| 0,005 | — | 2.608 / 4,07 | 12.303 / 2,20 | — |
| 0,01 | — | 4.485 / 3,61 | 10.426 / 2,07 | — |
| 0,02 | — | 6.186 / 3,38 | 8.725 / 1,96 | — |
| 0,05 | — | 11.121 / 2,81 | 3.790 / 1,75 | — |
| **0,01** | **0,05** | **4.485 / 3,61** | **6.636 / 2,18** | **3.790 / 1,75** |
| 0,02 | 0,05 | 6.186 / 3,38 | 4.935 / 2,09 | 3.790 / 1,75 |
| 0,01 | 0,03 | 4.485 / 3,61 | 4.298 / 2,29 | 6.128 / 1,92 |
| 0,01 | 0,07 | 4.485 / 3,61 | 9.225 / 2,10 | 1.201 / 1,73 |
| 0,005 | 0,03 | 2.608 / 4,07 | 6.175 / 2,56 | 6.128 / 1,92 |
| 0,02 | 0,07 | 6.186 / 3,38 | 7.524 / 1,97 | 1.201 / 1,73 |

Độ phân biệt giữa các lớp (độ lệch chuẩn của hệ số giữa các lớp, có trọng số theo số cạnh; số tự tính, chưa kiểm định):

| `common` / `broad` | Hệ số tín hiệu 3 lớp | Cạnh nhỏ nhất | Độ lệch chuẩn giữa các lớp |
|---|---|---|---|
| 0,01 / không có (2 lớp) | 3,61 / 2,07 | 4.485 | 0,71 |
| 0,02 / không có (2 lớp) | 3,38 / 1,96 | 6.186 | 0,70 |
| **0,01 / 0,05 (chốt)** | **3,61 / 2,18 / 1,75** | **3.790** | **0,75** |
| 0,005 / 0,03 | 4,07 / 2,56 / 1,92 | 2.608 | 0,75 |
| 0,01 / 0,03 | 3,61 / 2,29 / 1,92 | 4.298 | 0,72 |
| 0,02 / 0,05 | 3,38 / 2,09 / 1,75 | 3.790 | 0,72 |
| 0,01 / 0,07 | 3,61 / 2,10 / 1,73 | 1.201 | 0,72 |
| 0,02 / 0,07 | 3,38 / 1,97 / 1,73 | 1.201 | 0,71 |

(Hai bảng trên từ lần đo cũ bằng `threshold_sweep.py`; lần chạy `inspect_tag_classes.py` mới cho số lệch nhẹ, vd 1% / 5%: 0,73 ± 0,04. Chênh nhỏ hơn hai lần sai số thì không tách được hai bộ.)

### 4.7 Dữ liệu nền về tag nghệ sĩ

Dữ liệu tag nghệ sĩ: 6.101/6.324 nghệ sĩ crawl được có tag; phân vị bậc tag (sau bước 2): 50% = 2, 75% = 9, 90% = 37, 95% = 110, 99% = 351.

## 5. `similar_to` (nghệ sĩ → nghệ sĩ)

### 5.1 Quy trình

Nguồn: `artist.getSimilar` ở giai đoạn 5. Với mỗi nghệ sĩ A trong KG, Last.fm trả về tối đa 50 nghệ sĩ giống A kèm `match` (0–1). Script biến danh sách này thành cạnh `a_A similar_to a_B` qua các bước sau, theo thứ tự:

1. **Đổi tên thành mã.** Tìm B ứng với `artist_id` nào của ta: thử MBID trước, không có thì thử tên đã chuẩn hóa (nếu nhiều nghệ sĩ cùng tên chuẩn hóa thì chọn người có nhiều lượt nghe nhất). Không tìm thấy thì bỏ ứng viên.
2. **Chỉ giữ cặp có cả hai đầu trong KG** (A khác B). Nếu không, ta phải tạo nút nghệ sĩ B "mồ côi" (không có bài, không có tag, không nối tới `.inter`) làm KG lớn thêm mà chỉ thêm nhiễu. "Trong KG" tính theo từng bản: eval gồm nghệ sĩ của catalog `T` và cold-item, full gồm nghệ sĩ của catalog `F` và cold-item.
3. **Giữ top-k** (`--similar-top-k`): với mỗi A, trong các láng giềng còn lại chỉ giữ k người có `match` cao nhất. Vì bước 2 làm trước nên đó là k người mạnh nhất *trong số hợp lệ*, không phải k người đầu của danh sách 50.

Cạnh chỉ ghi một chiều (A → B); LightKG tự thêm chiều ngược. Thống kê từng bước nằm trong `reports/stage6_kg.json`, mục `similar_to`.

### 5.2 Dữ liệu

- 4.859/4.972 nghệ sĩ có danh sách tương tự (trung vị 50 ứng viên).
- Trong 242.591 ứng viên, 88,8% khớp được một nghệ sĩ đã biết, nhưng chỉ **50,3% (122.041) có cả hai đầu trong KG bản eval**; phần còn lại là nghệ sĩ mà 992 user chưa nghe.
- Trung vị 25 ứng viên hợp lệ mỗi nghệ sĩ; 3,7% nghệ sĩ không có ứng viên nào.
- `match` của ứng viên hợp lệ: trung vị 0,41.

### 5.3 `--similar-top-k`: mặc định tạm 5, chờ thí nghiệm mô hình

**Thứ tự chốt: tham số này là cái sáu.** Đã chốt trước đó: toàn bộ ngưỡng tag (4.2–4.6). Cách đo và hệ số tín hiệu: xem mục 3 (cặp có cạnh là A → B; cặp đối chứng là A với B' cùng nhóm độ nổi tiếng với B và B' không nằm trong danh sách ứng viên giống A); đo bằng `experiments/threshold_sweep.py --stage simk` (E3).

Bản eval, hai đầu trong KG:

| k | Số cạnh | Nghệ sĩ chạm tới | Cặp train chạm tới | Bậc vào lớn nhất | Hệ số tín hiệu |
|---|---|---|---|---|---|
| 1 | 4.787 | 97,2% | 99,1% | 32 | 4,19 ± 0,07 |
| 3 | 14.208 | 97,8% | 99,6% | 49 | 3,90 ± 0,15 |
| **5** | **23.371** | **98,0%** | **99,6%** | **52** | **3,70 ± 0,02** |
| 10 | 45.137 | 98,3% | 99,7% | 56 | 3,46 ± 0,08 |
| 20 | 81.896 | 98,3% | 99,7% | 106 | 3,16 ± 0,08 |
| 50 | 121.959 | 98,3% | 99,7% | 156 | 2,93 ± 0,04 |

Hệ số theo hạng của ứng viên (khoảng loại trừ nhau): hạng 1: 4,19; hạng 2: 3,77; hạng 3: 3,64; hạng 4–5: 3,47; hạng 6–10: 3,17; hạng 11–20: 2,80; hạng 21–50: 2,26 (sai số ≤ 0,07).

**Đây là mặc định tạm, không phải giá trị đã chốt bằng chứng cứ.** Dữ liệu cho biết ba điều và không điều nào chọn ra được 5:

1. **Độ phủ không phân biệt k.** Nghệ sĩ được chạm tới là 97,2% ở k = 1 và 98,0% ở k = 5, gần như bằng nhau. Dùng độ phủ làm lý do thì k = 1 hay 3 cũng đạt.
2. **Hệ số cộng dồn luôn nghiêng về k nhỏ.** Nó giảm đều khi k tăng (4,19 → 3,70 → 3,46 → 2,93) vì mỗi lần tăng k lại thêm ứng viên xếp hạng thấp hơn, nên theo thước đo này k = 1 luôn thắng. Thước đo này vì vậy không dùng để chọn k được.
3. **Cạnh xếp hạng thấp vẫn tốt hơn ngẫu nhiên.** Hệ số theo hạng vẫn cao (hạng 6–10: 3,17, cao hơn mọi lớp tag trừ `specific`; hạng 21–50: 2,26). Không có bằng chứng là cạnh thêm vào gây hại; cũng không có bằng chứng là chúng giúp.

Chọn 5 là phán đoán: số cạnh vừa phải (trung bình 4,7 cạnh mỗi nghệ sĩ) và nằm giữa 3 và 10. "Giữ KG gọn" (D19) chỉ là hệ quả của việc chọn k nhỏ, chưa có số liệu nào cho thấy KG dày hơn làm mô hình tệ hơn. Mức đánh đổi giữa độ dày KG và chất lượng cạnh chỉ Recall/NDCG của mô hình trả lời được.

**Giá trị đề xuất thử** (luật quyết ở `docs/EXPERIMENTS.md` A5; mỗi lần dựng lại KG 15 giây):

| k | Số cạnh | Vai trò |
|---|---|---|
| 3 | 14.208 | Thử chính: KG thưa hơn, cạnh tốt hơn |
| **5** | 23.371 | Mặc định tạm |
| 10 | 45.137 | Thử chính: KG dày hơn; là thay đổi đầu tiên đáng thử nếu KG không hơn LightGCN |
| 1 | 4.787 | Mốc mở rộng, chỉ chạy nếu k = 3 tốt hơn 5 (xu hướng nghiêng về k nhỏ) |
| 20 | 81.896 | Mốc mở rộng, chỉ chạy nếu k = 10 tốt hơn 5 (xu hướng nghiêng về k lớn); bậc vào lớn nhất đã 106 (~2%) |

Mốc mở rộng chỉ để xem xu hướng có tiếp tục ra ngoài biên hay không, không nhằm tìm cực đại tinh vi.

**Việc cần làm trước khi thử k ≥ 10:** tìm hiểu vì sao các nút có bậc vào cao nhất lại là nghệ sĩ ít người nghe (xem đoạn dưới). Nếu k lớn làm các nút đó thành trung tâm thì kết quả A5 ở k = 10, 20 khó diễn giải.

**Không có nút trung tâm nên không chặn bậc vào.** Ở k = 5, bậc vào lớn nhất là 52 (1,05% số nghệ sĩ), phân vị 99% là 19; bậc vào này nhỏ hơn bậc của nhiều tag `specific`/`common` đang giữ. Với k = 20 bậc vào lớn nhất đã lên 106 (~2%), nên nếu đổi k hoặc crawl thêm, xem `in_degree_pct` và `top_in_degree` trong `reports/stage6_kg.json`. Các nút có bậc vào cao nhất *không phải nghệ sĩ nổi tiếng* mà là nghệ sĩ ít người nghe (`The Funky Lowlives` 10 user, `Les Gammas` 16 user, `Slow Train Soul` 32 user…); chưa tìm hiểu nguyên nhân.

Trùng lặp với tag (số của lần phân tích 2026-11-02, không phải hệ số tín hiệu): 87,5% cạnh `similar_to` nối hai nghệ sĩ có chung ít nhất một tag đang giữ, 73% nếu chỉ tính tag `specific` + `common`, và chỉ 32,7% chung một tag `specific`. Tức `similar_to` phần lớn nhất quán với tag, nhưng vẫn mang thêm thông tin ở ~1/8 cạnh không có tag chung.

## 6. Độ phủ tổng hợp (bản eval, cấu hình chốt)

**Giải thích dễ hiểu (đọc đoạn này trước khi đọc bảng).**

*"Phủ" là gì?* Tag và `similar_to` đều gắn với **nghệ sĩ**, không phải bài hát (bài hát không có tag riêng). Mỗi bài chỉ có một sợi dây `performed_by` nối tới nghệ sĩ của nó, và từ nghệ sĩ mới có thêm các sợi dây khác: tag (rock, jazz…) và `similar_to` (nghệ sĩ giống ai). Vậy:
- Một **nghệ sĩ "được phủ"** khi nó có ít nhất một sợi dây tag hoặc `similar_to` (mà ta đã giữ lại sau khi lọc).
- Một **bài "được phủ"** khi *nghệ sĩ của nó* được phủ. Bài nhận thông tin qua đường bài → nghệ sĩ → tag / nghệ sĩ giống.
- **"Không được phủ"** nghĩa là nghệ sĩ đó (và mọi bài của nghệ sĩ đó) chỉ còn sợi dây `performed_by`: KG không cho mô hình biết thêm gì về gu nhạc.

*Vì sao phải đo?* Ta vừa lọc bớt tag và cạnh `similar_to` (bỏ tag quá chung, tag chỉ gắn một nghệ sĩ…). Lọc nhiều thì KG gọn, nhưng có thể làm một số bài mất hết dây hữu ích. Bảng dưới kiểm tra xem việc lọc có làm mất nhiều bài không.

*Ý nghĩa 4 cột (cùng một câu hỏi "được phủ bao nhiêu %", chỉ khác đối tượng đếm):*
- **Nghệ sĩ**: trong tất cả nghệ sĩ của KG, bao nhiêu % có dây hữu ích. Mỗi nghệ sĩ đếm 1, dù nổi tiếng hay ít người nghe.
- **Bài của KG**: trong tất cả bài của KG, bao nhiêu % có nghệ sĩ được phủ. Con số này khác cột Nghệ sĩ vì mỗi nghệ sĩ có số bài khác nhau: nghệ sĩ nhiều bài kéo cột này lên nhiều hơn.
- **Cặp train**: trong tất cả lượt "user đã nghe bài X" của tập train, bao nhiêu % có nghệ sĩ của bài X được phủ. Cột này sát thực tế nhất, vì bài nào được nghe nhiều thì đếm nhiều lần, nên nó phản ánh mô hình sẽ học trên dữ liệu có KG hay không.
- **Bài cold-item**: các bài chưa ai nghe trong train nhưng web vẫn phải gợi ý. Với chúng KG là nguồn thông tin duy nhất, nên cần được phủ.

*Ý nghĩa 4 dòng:*
- **Chỉ tag**: nghệ sĩ được phủ nếu có ít nhất một tag được giữ.
- **Chỉ `similar_to` (k = 5)**: nghệ sĩ được phủ nếu có ít nhất một dây "giống nghệ sĩ khác" (mỗi nghệ sĩ giữ tối đa 5 dây).
- **Tag hoặc `similar_to`**: có tag *hoặc* có `similar_to` là đủ. Đây là tình huống thật của KG đang dùng.
- **Không có cạnh nào ngoài `performed_by`**: phần còn lại, tức là 100% trừ dòng trên. Đây là số "đáng lo": càng nhỏ càng tốt.

*Ví dụ đọc một ô:* "Tag hoặc `similar_to`" x "Cặp train" = 99,8% nghĩa là cứ 1000 lượt nghe trong train thì 998 lượt rơi vào bài có nghệ sĩ được phủ, chỉ 2 lượt rơi vào bài mà nghệ sĩ trơ trọi.

*Kết luận:* tỉ lệ trơ trọi rất nhỏ (0,2–1,2%), nên **độ phủ không phải điều cần lo khi chọn ngưỡng**. Tiêu chí quyết định là chất lượng tín hiệu (mục 3) và độ gọn của KG.

*Phủ nghệ sĩ và phủ cặp train của riêng tag khớp bảng ở mục 4.5 (95,6% và 97,1%); các cột theo bài là số của lần phân tích 2026-11-02, cùng cấu hình, sẽ kiểm tra lại khi dựng lại KG.*

| Nguồn thông tin | Nghệ sĩ | Bài của KG | Cặp train | Bài cold-item |
|---|---|---|---|---|
| Chỉ tag | 95,6% | 97,2% | 97,1% | 97,2% |
| Chỉ `similar_to` (k = 5) | 98,0% | 99,3% | 99,6% | 99,1% |
| **Tag hoặc `similar_to`** | **98,8%** | **99,7%** | **99,8%** | **99,4%** |
| Không có cạnh nào ngoài `performed_by` | 1,2% | 0,3% | 0,2% | 0,6% |

*Dòng `similar_to`: phủ nghệ sĩ và phủ cặp train lấy từ bảng k = 5 ở mục 5.3; các cột bài, cold-item và dòng "Tag hoặc `similar_to`" là số của lần phân tích trước (có lọc thêm cạnh có điểm giống nhau thấp, nay đã bỏ), chênh lệch dự kiến nhỏ, sẽ cập nhật khi dựng lại KG.*

Mọi bài (cả cold-item) gần như đều có thêm cạnh ngoài `performed_by` qua nghệ sĩ của nó. Mọi biến thể thử đều cho ≥ 99,6% bài có cạnh, nên **độ phủ không phải ràng buộc khi chọn ngưỡng; tín hiệu và độ gọn mới là**.

Dữ liệu nền: 4.798/4.972 nghệ sĩ (96,5%) có tag; độ phủ tag không phụ thuộc độ nổi tiếng (nhóm 10–49 user có 4,1% không tag, nhóm ≥ 50 user có 2,4%). Số bài mỗi nghệ sĩ rất lệch: trung vị 6, 23% nghệ sĩ chỉ có 1 bài nhưng nhóm ≤ 2 bài chỉ giữ 2,8% tổng số bài; vì vậy độ phủ phải nhìn theo bài và theo cặp train, không chỉ theo nghệ sĩ.

## 7. Ngưỡng đã chốt ở các giai đoạn trước (tham khảo)

Không phải siêu tham số của giai đoạn 6, nhưng quyết định catalog nào đi vào KG. Chi tiết và số liệu: `DECISION_LOG.md`.

| Ngưỡng | Giá trị | Vì sao | Quyết định |
|---|---|---|---|
| Mốc chia thời gian | t1 = phân vị 80%, t2 = phân vị 90% của `first_ts` (≈ 2008-10-06, 2009-01-29) | Chia theo mốc ngày chung để valid/test là tương lai thật | D4 |
| Ngưỡng positive | mọi lần nghe đầu tiên, không ngưỡng `play_count` | Ngưỡng ≥ 2 lệch theo thời gian (15% → 55% tùy cặp nghe cách mốc cắt bao lâu) | D2 |
| K-core bài | ≥ 10 user (trên train) | Giữ đuôi dài gấp 2,4 lần ngưỡng 20; ngưỡng 15/20 là tập con để ablation | D11 |
| K-core user | ≥ 20 bài khác nhau (trên train) | Gần như không ràng buộc (886/992 user thỏa) | B1 |
| Cold-item | track của nghệ sĩ đã biết, được ≥ 2 user eval nghe lần đầu sau t1 | Cold-item chiếm 25–29% cặp bài mới ở valid/test; +0,8 giờ crawl (xem 7.4) | D12 |

### 7.1 Cách đọc các bảng ở mục 7

Các từ dưới đây dùng xuyên suốt, giải thích bằng ví dụ đời thường:

- **Cặp (user, bài):** một người đã nghe một bài ít nhất một lần. Mỗi cặp chỉ tính một lần, bất kể nghe bao nhiêu lượt.
- **Catalog:** danh sách bài hát mà mô hình biết. Bài nào không có trong catalog thì mô hình không học và không gợi ý được (trừ nhóm cold-item ở 7.4).
- **K-core:** luật dọn dữ liệu. "Bài ≥ 10 user" nghĩa là bài nào có ít hơn 10 người nghe (trong tập train) thì bị bỏ. "User ≥ 20 bài" nghĩa là người nào nghe ít hơn 20 bài khác nhau thì bị bỏ.
- **Positive ở valid/test:** một bài mà user nghe lần đầu **sau** mốc chia thời gian, và bài đó có trong catalog. Mô hình được chấm điểm xem có đoán trúng những bài này không.
- **User đánh giá:** user mà ta thực sự dùng để chấm điểm mô hình, tức là người có **ít nhất 1 bài mới trong tập valid và ít nhất 1 bài mới trong tập test**. User nào không có bài mới nào ở một trong hai tập thì không có gì để chấm, nên không tính. Con số này cho biết tập chấm điểm có đủ lớn không (hiện khoảng 600 người).
- **Cold-item:** bài mới được nghe sau mốc chia, **không có** trong catalog huấn luyện, nhưng nghệ sĩ của nó mô hình đã biết.
- **Mật độ:** tỉ lệ ô "user × bài" có dữ liệu. Càng thấp, ma trận càng thưa, mô hình càng khó học.
- **Giờ crawl:** thời gian lấy dữ liệu tag/similar từ Last.fm với 5 yêu cầu mỗi giây. Với mỗi nghệ sĩ cần 2 yêu cầu (tag và similar), mỗi bài 1 yêu cầu (tag của bài).

> **Lưu ý về giờ crawl:** file `reports/catalog_options.json` tính mỗi bài là 2 yêu cầu (có cả `track.getInfo`, đã bỏ từ D20), nên giờ crawl trong đó (3,3 đến 17 giờ) **bị tính dư gần gấp đôi**. Các bảng dưới đây đã tính lại theo quy trình hiện tại (1 yêu cầu mỗi bài). Số trong `DECISION_LOG.md` D11 ("7,7 giờ") cũng là số cũ. Số đúng hiện tại cho danh sách crawl cuối là 5,6 giờ (D25).

Phần này **không** gồm hai mục đã có nguồn khác: mốc chia thời gian (D4) và ngưỡng positive (D2).

---

### 7.2 Tham số 1: K-core cho bài (item): mỗi bài phải có ≥ 10 user nghe trong train

**Số liệu** (nguồn: `reports/catalog_options.json`, sinh bởi `scripts/analyze_catalog_options.py`; K-core user cố định ≥ 20; giờ crawl tính lại). Các ngưỡng lồng nhau: tập ở ngưỡng cao là tập con của ngưỡng thấp.

| Bài phải có ≥ N user nghe | Số bài | Số nghệ sĩ | Cặp train | Mật độ | Giờ crawl (chỉ catalog) |
|---|---|---|---|---|---|
| 5 | 141.997 | 10.984 | 2.146.939 | 1,7% | 9,1 |
| **10 (đã chọn)** | **64.457** | **4.924** | **1.648.773** | **2,9%** | **4,1** |
| 15 | 39.595 | 3.154 | 1.358.756 | 3,9% | 2,5 |
| 20 | 27.361 | 2.317 | 1.153.617 | 4,8% | 1,8 |

| N | Bài mới trong catalog ở valid | Ở test | User đánh giá | User đánh giá có ≥ 5 bài mới ở cả hai tập |
|---|---|---|---|---|
| 5 | 185.471 | 138.504 | 626 | 581 |
| **10** | **140.140** | **103.521** | **616** | **568** |
| 15 | 114.169 | 83.794 | 605 | 549 |
| 20 | 96.327 | 69.813 | 600 | 536 |

Hạ ngưỡng thì được thêm gì và tốn thêm gì:

| Hạ ngưỡng | Bài thêm | Cặp train thêm | Cặp train thêm trên mỗi bài thêm |
|---|---|---|---|
| 20 xuống 15 | +12.234 | +205.139 | 16,8 |
| 15 xuống 10 | +24.862 | +290.017 | 11,7 |
| 10 xuống 5 | +77.540 | +498.166 | 6,4 |

**Vì sao chọn 10:**
- Hạ từ 10 xuống 5 thì số bài tăng hơn gấp đôi (64 nghìn lên 142 nghìn), nhưng số cặp train chỉ tăng 30%. Phần thêm vào toàn là bài ít người nghe (5 đến 9 người), mỗi bài có rất ít dữ liệu để học. Thời gian crawl cũng tăng gấp hơn hai lần (4,1 lên 9,1 giờ), và lớp contrastive của LightKG tốn bộ nhớ theo số bài (máy chỉ có khoảng 7 GB RAM).
- Nâng từ 10 lên 20 thì catalog nhỏ đi 2,4 lần, mất 31% bài mới ở valid (140 nghìn xuống 96 nghìn), trong khi số user đánh giá chỉ giảm từ 616 xuống 600. Tức là bỏ đi nhiều bài người ta vẫn nghe mà không đổi được gì đáng kể về số người chấm điểm.
- 10 nằm giữa hai đầu: giữ phần đuôi dài (cần cho web gợi ý nhạc), crawl xong trong khoảng nửa buổi, và mật độ 2,9% vẫn dày hơn nhiều so với bộ Last.FM trong bài báo LightKG (khoảng 0,3%, xem D9).

**Độ chắc chắn: mặc định tạm, chưa kiểm bằng mô hình.**
- Số liệu thay đổi đều theo N, không có điểm gãy; 10 là phán đoán cân bằng, không phải điểm tối ưu được chứng minh.
- Chưa có kết quả Recall/NDCG nào cho thấy N nào cho gợi ý tốt hơn.
- Chưa kiểm bộ nhớ lớp contrastive của LightKG với khoảng 65 nghìn bài (D11 yêu cầu làm ở tuần đầu giai đoạn mô hình). Nếu chạy không nổi thì phải hạ catalog xuống.
- **Mốc khác để thử:** 15 (39,6 nghìn bài) và 20 (27,4 nghìn bài), đều là tập con của 10 nên không cần crawl lại; 5 (142 nghìn bài) nặng hơn nhiều nên chỉ thử nếu 10 hơn 15 rõ rệt. Xem `docs/EXPERIMENTS.md` A8.
- Khi so Recall/NDCG giữa các mức N lưu ý: số bài mới được chấm khác nhau giữa các mức, nên không so thẳng số điểm với nhau mà không nói rõ điều này.

---

### 7.3 Tham số 2: K-core cho user: mỗi user phải nghe ≥ 20 bài khác nhau trong train

**Số liệu** (tính từ `stage2_pairs.parquet` với mốc t1 = 2008-10-06, **trước** khi áp K-core bài):

| User phải nghe ≥ N bài | Số user giữ lại | Cặp train giữ lại (trên 3.680.110) |
|---|---|---|
| 5 | 892 | 3.680.079 |
| 10 | 888 | 3.680.055 |
| **20 (đã chọn)** | **886** | **3.680.030** |
| 30 | 885 | 3.680.008 |
| 50 | 879 | 3.679.762 |
| 100 | 863 | 3.678.536 |

- Trong 992 user của bộ dữ liệu, 916 người có ít nhất một cặp trong phần train (76 người chỉ bắt đầu nghe sau mốc chia).
- Sau cả hai bước K-core, còn 884 user train. Người có ít bài nhất vẫn có đúng 20 bài; một nửa số user có hơn khoảng 1.300 bài, nên hầu hết user có lượng dữ liệu lớn hơn ngưỡng này rất nhiều.
- Bảng ở 7.2 cũng cho thấy số user train chỉ dao động 875 đến 885 khi đổi ngưỡng bài.

**Vì sao chọn 20:** đây là mức thấp vừa đủ để mỗi user có chút lịch sử để học và để có bài chia sang valid/test. Số liệu cho thấy đổi N từ 5 đến 50 gần như không đổi gì: chỉ khác nhau 13 user và vài trăm cặp trên 3,68 triệu cặp. Nên chọn 20 là an toàn, không phải vì 20 có gì đặc biệt.

**Độ chắc chắn: mặc định tạm, và ít quan trọng.**
- Vì ngưỡng này gần như không loại ai, đổi nó sẽ không làm kết quả khác đi đáng kể. Nó chỉ bắt đầu có tác dụng khi đặt rất cao (ví dụ 100 bài thì mất 23 user).
- `DECISION_LOG.md` B1 ghi đây là "mặc định coi như đã đồng ý", **chưa được chủ dự án xác nhận rõ ràng**.
- **Mốc khác có thể ghi nhận:** 10 (giữ thêm 2 user), 50 (mất 7 user). Không đáng chạy thí nghiệm riêng; nếu muốn kiểm, chỉ cần xem lại khi chạy A8. Xem `docs/EXPERIMENTS.md` A9.

---

### 7.4 Tham số 3: ngưỡng cold-item: bài mới phải được ≥ 2 user đánh giá nghe lần đầu

Bài cold-item (xem 7.1) không có trong catalog huấn luyện nhưng vẫn được crawl tag, để web có thể gợi ý chúng (D26). Câu hỏi là bài phải có bao nhiêu người nghe thì mới đáng crawl.

**Số liệu** (tính trực tiếp từ `stage3_eval_new_pairs.parquet`, catalog hiện tại 64.662 bài, chỉ tính bài có nghệ sĩ đã biết; K-core bài cố định = 10). Cột "Phần cặp cold-item được phủ" là tỉ lệ cặp cold-item (valid hoặc test) có bài nằm trong tập được crawl:

| Bài phải có ≥ N user | Số bài cold-item được crawl | Giờ crawl thêm | Phần cặp cold-item được phủ (valid / test) |
|---|---|---|---|
| 1 | 127.912 | 7,1 | 100% / 100% |
| **2 (đã chọn)** | **36.222** | **2,0** | **54% / 57%** |
| 3 (mặc định cũ) | 14.640 | 0,8 | 33% / 37% |
| 5 | 3.996 | 0,2 | 15% / 20% |
| 10 | 911 | 0,05 | 7% / 11% |

Bối cảnh: tổng số cặp cold-item (nghệ sĩ đã biết) là 109.287 ở valid và 97.062 ở test; chúng chiếm khoảng 27% đến 29% tổng số cặp bài mới (xem bảng tiếp theo). Tỉ lệ này đổi chút theo N của K-core bài:

| K-core bài N | Cặp cold-item valid / test | Tỉ lệ trên tổng cặp bài mới (valid / test) |
|---|---|---|
| 5 | 112.028 / 101.326 | 27,6% / 29,6% |
| **10** | **109.978 / 97.902** | **27,1% / 28,6%** |
| 15 | 105.147 / 93.373 | 25,9% / 27,3% |
| 20 | 101.711 / 90.529 | 25,0% / 26,5% |

(Hai bảng chênh nhau một chút ở N = 10, 109.287 so với 109.978, vì bảng này lấy từ báo cáo cũ chạy trước khi chuẩn hóa tên bài đầy đủ.)

> **Lưu ý về cột "Giờ crawl thêm":** từ D30, KG không dùng tag bài. Bài cold-item chỉ có cạnh `performed_by` tới nghệ sĩ (đã biết, đã crawl), còn tag và `similar_to` lấy từ nghệ sĩ. Vì vậy cột này là chi phí **nếu** vẫn chạy `track.getTopTags` cho chúng, chứ không phải chi phí thật của KG hiện tại (cần xác nhận bằng cách chạy bước 05 với `--kinds artist_tags artist_similar`). Chi phí thật khi hạ N là KG thêm nhiều nút lá (mỗi bài chỉ có một cạnh), tốn bộ nhớ và có thể thêm nhiễu; lý do chọn 3 dưới đây vì vậy **yếu hơn** vẻ ngoài của nó, và A10 nên thử cả N = 2 và N = 1.

**Vì sao chọn 2 (ban đầu là 3, đổi ngày 2026-11-04 sau khi thấy chi phí crawl gần như bằng 0):** các lý do dưới đây là của lần chọn 3 ban đầu và chỉ giữ để tham khảo; lý do đổi sang 2 là phủ thêm khoảng 21 điểm phần trăm số cặp cold-item (33% lên 54%) mà không tốn lời gọi API (D30). Rủi ro còn lại là KG thêm khoảng 21.600 nút lá. Cần kiểm bộ nhớ.

**Lý do chọn 3 ban đầu:**
- Cold-item là nhóm lớn: khoảng 27% số lượt nghe bài mới ở valid/test là cold-item, nên bỏ hẳn là bỏ qua nhu cầu thật (D26).
- Hạ xuống N = 1 thì phải crawl thêm 128 nghìn bài (7 giờ), gần gấp đôi cả catalog, mà phần lớn là bài chỉ một người nghe, ít dùng cho gợi ý chung.
- N = 2 tốn gấp 2,5 lần so với 3 cả về số bài (36 nghìn so với 14,6 nghìn) lẫn thời gian (2,0 giờ so với 0,8), để phủ thêm khoảng 21 điểm phần trăm số cặp cold-item.
- N = 3 phủ khoảng một phần ba cặp cold-item chỉ với 14.640 bài và dưới 1 giờ crawl.
- Từ N = 3 lên N = 5 thì phủ giảm gần nửa (33% còn 15%) nên không có lý do nâng.

**Độ chắc chắn: mặc định tạm, không có thí nghiệm mô hình.**
- Số liệu chỉ cho biết đổi ngưỡng thì được gì về chi phí và độ phủ; không cho biết mô hình gợi ý cold-item tốt hơn khi crawl nhiều bài hơn.
- Cách tính điểm cho cold-item còn mở (mục E của `DECISION_LOG.md`), nên ngưỡng này chưa gắn với một cách đánh giá cụ thể. Cặp cold-item được tách ra `cold_eval_pairs.tsv`, không nằm trong `.valid/.test.inter`.
- **Mốc khác để thử:** 2 (36.222 bài, 2,0 giờ) và 5 (3.996 bài, 0,2 giờ). Mốc 1 chỉ đáng nếu cần phủ toàn bộ. Xem `docs/EXPERIMENTS.md` A10.
- Con số 14.640 chỉ đúng khi K-core bài = 10; đổi N ở 7.2 thì phải tính lại.

---

### 7.5 Tóm tắt độ chắc chắn

| Tham số | Giá trị hiện tại | Độ chắc chắn | Số liệu ủng hộ | Còn thiếu |
|---|---|---|---|---|
| K-core bài | ≥ 10 user | Mặc định tạm | Cân bằng chi phí, độ phủ, mật độ | Kết quả mô hình, bộ nhớ lớp contrastive |
| K-core user | ≥ 20 bài | Mặc định tạm, ít quan trọng | Gần như không loại ai | Chủ dự án xác nhận (B1) |
| Cold-item | ≥ 2 user | Mặc định tạm | Cân bằng chi phí và độ phủ | Kết quả mô hình, cách tính điểm cold-item |

**Cả ba chỉ ủng hộ mức "hợp lý về chi phí và độ phủ". Không có số liệu nào cho thấy chúng tối ưu cho chất lượng gợi ý.** Các thí nghiệm để kiểm: `docs/EXPERIMENTS.md` A8 đến A10.

## 8. Trạng thái code, việc còn lại và giới hạn

**Code đã cập nhật theo D31 (2026-11-04), rồi rút gọn tham số cùng ngày.** `scripts/common/config.py`: `KG_MIN_TAG_COUNT = 10`, `KG_MAX_TAG_DEGREE_FRAC = 0.10`, `KG_TOP_TAGS = 5`, `KG_COMMON_TAG_DEGREE_FRAC = 0.01`, `KG_BROAD_TAG_DEGREE_FRAC = 0.05`, `KG_SIMILAR_TOP_K = 5`, cộng hằng cố định `KG_MIN_TAG_DEGREE = 2` (mục 4.5). `scripts/06_build_kg.py` có lớp `artist_tag_broad` (`--broad-degree-frac`, `0` để tắt); report có thêm `kept_broad` và thống kê bậc vào của `similar_to`. Đã sửa theo: `DECISION_LOG.md` (D14, D18, D20, D31), `stage_6.md` (mục ngưỡng nay chỉ tóm tắt và trỏ về file này), `docs/kg/KG.md`, `KG.svg` (5 quan hệ). `07_export_recbole.py` không nhắc tên quan hệ nên không phải sửa.

**Còn lại:** dựng lại KG (giai đoạn 6, rồi 7) trên máy có cache crawl và ghi số liệu KG kết quả vào mục 1. Kỳ vọng bản eval: 14.911 cạnh tag (4.485 `specific` / 6.636 `common` / 3.790 `broad`), khoảng 23.371 cạnh `similar_to` (k = 5, mục 5.3). `reports/stage6_kg.json` trong repo vẫn là lần chạy với cấu hình cũ.

**Để phiên mô hình quyết (đừng chốt bằng phân tích này).** Các núm đáng thử khi có LightKG chạy được, mỗi lần dựng lại KG 15 giây, và luật quyết nằm ở `docs/EXPERIMENTS.md` (A0–A7): số lớp tag (1 / 2 / 3), ranh giới ba lớp (mặc định 1% / 5%, ứng viên 0,5% / 3%), tag bậc cao (giữ riêng / gộp / bỏ / cap 0,13), `similar-top-k` 3 / 5 / 10, `top-tags` 3 / 5 / 8, và có thể bỏ `min-tag-count` (A7). Hệ số tín hiệu không phân biệt được các mốc này (xem mục 0 của file đó).

**Giới hạn của phân tích:**
- Hệ số tín hiệu đo độ giống gu giữa hai nghệ sĩ, không đo trực tiếp độ tăng Recall/NDCG của mô hình. Tín hiệu mạnh hơn thường có ích hơn nhưng không bảo đảm.
- Đo trên train bản eval. Với bản full chỉ kiểm tra độ ổn định của bậc tag (mục 4.6), chưa đo lại tín hiệu.
- Tag và danh sách tương tự crawl từ Last.fm hiện tại, còn lượt nghe là 2005–2009; độ phổ biến của một số tag có thể đã đổi.
- Bài hát không có tag riêng (D30); mọi thông tin tag của bài đi qua nghệ sĩ nên nghệ sĩ nhiều bài ảnh hưởng nhiều hơn.
- Các script phân tích nằm trong `experiments/` (đã được git theo dõi từ commit "Track experiments directory"). Nếu cần tái lập sau lần crawl khác, nên đưa `threshold_sweep.py` vào `scripts/analyze_kg_thresholds.py` giống `analyze_catalog_options.py`.
