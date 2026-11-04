# Giai đoạn 6 - Dựng knowledge graph (`.kg`) và liên kết item-thực thể (`.link`)

- Script: `scripts/06_build_kg.py`
- Đầu vào: bộ nhớ đệm giai đoạn 5 (ý nghĩa các cột `kind, key, status, payload, fetched_at` xem `stage_5.md`, mục "Các cột của bảng `cache`"), danh sách crawl giai đoạn 4
- Tùy chọn (mọi ngưỡng ở dưới): `--top-tags`, `--min-tag-count`, `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`, `--similar-top-k`, `--similar-min-match`, `--similar-max-in-degree-frac`, `--cache`
- Thời gian chạy: ~15 giây. Quyết định liên quan: D7, D13, D14, D16, D18, D20, D29, D30, D31.

## File đầu ra

Trong `data/processed/<tên>/`, với `<tên>` là `lastfm1k` (bản eval) và `lastfm1k_full` (bản full):

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `<tên>.kg` | Các bộ ba `head_id, relation_id, tail_id` (bài → nghệ sĩ, nghệ sĩ → tag, nghệ sĩ → nghệ sĩ tương tự), chỉ một chiều | Đồ thị tri thức đưa vào LightKG. Giai đoạn 7 kiểm tra lại, rồi bàn giao cho phiên mô hình |
| `<tên>.link` | Bảng nối `item_id, entity_id`: bài trong `.inter` ứng với thực thể nào trong KG | RecBole dùng để biết thực thể KG nào là bài hát. Chỉ có bài thuộc catalog, **không có cold-item** |
| `entities.tsv` | Tên hiển thị của mọi thực thể (xem mục "File phụ") | Đọc cho người xem, không đưa vào mô hình |
| `cold_tracks.tsv` | Danh sách bài có trong KG nhưng không có trong `.link` (xem mục "File phụ") | Giúp phiên mô hình biết bài nào là cold-item |

Trong `reports/`:

| File | Dùng để làm gì |
|---|---|
| `stage6_kg.json` | Độ phủ (bao nhiêu bài và nghệ sĩ có cạnh tag) và số cạnh từng loại, để đánh giá KG sau mỗi lần chạy |
| `stage6_tag_degrees_<tên>.csv` | Mỗi tag một dòng: bậc và kết luận (giữ, bỏ, thuộc `common` hay `specific`). Dữ liệu đã dùng để chốt ngưỡng tag (mục "Các ngưỡng (đã chốt, D31)") |

## Mục đích

Biến dữ liệu crawl thành đồ thị tri thức theo **một** thiết kế duy nhất (D19, D20), dựng hai lần:
- **eval** (`lastfm1k`): Các bài của `T` cộng cold-item `C`.
- **full** (`lastfm1k_full`): Các bài của `F` cộng cold-item.

## Bốn loại quan hệ (D30)

| Quan hệ | Đầu → đuôi | Nguồn |
|---|---|---|
| `performed_by` | bài → nghệ sĩ | giai đoạn 1 (luôn có) |
| `artist_tag_common` / `artist_tag_specific` | nghệ sĩ → tag | `artist.getTopTags` |
| `similar_to` | nghệ sĩ → nghệ sĩ | `artist.getSimilar` |

Không có: `track_tag_common` / `track_tag_specific` (D30, Last.fm chỉ có tag cho ~1–2% bài), `co_listened` (D7), `in_album`, `in_scene` (D20), `artist_type` (D13), `duration` (D8). 

**Không có người dùng** trong KG (xem mục "Người dùng KHÔNG nằm trong `.kg`" bên dưới).

**Chỉ ghi một chiều**: LightKG tự thêm cạnh ngược, không thêm vào `.kg`.

## Cách đặt mã cho mỗi nút trong KG

Mỗi nút (thực thể) trong KG cần một mã dạng chữ, duy nhất, để ghi vào `.kg`. Mã = **chữ cái chỉ loại + dấu gạch dưới + số thứ tự**. Chữ cái đầu cho biết nút đó là gì:

| Mã | Là gì | Số phía sau | Ví dụ |
|---|---|---|---|
| `t_<track_id>` | Một **bài hát** | `track_id` đã đánh ở giai đoạn 1 | `t_1523` |
| `a_<artist_id>` | Một **nghệ sĩ** | `artist_id` đã đánh ở giai đoạn 1 | `a_87` |
| `g_<tag_id>` | Một **tag** (thể loại như rock, indie) | Số thứ tự do giai đoạn 6 đánh cho tag, theo thứ tự chữ cái của tên đã chuẩn hóa | `g_42` |

Chữ cái đầu để các loại không bị trùng số (bài số 87 và nghệ sĩ số 87 là hai nút khác nhau: `t_87` và `a_87`). Muốn biết mã ứng với tên gì, tra `entities.tsv` (ví dụ `g_42` là tag nào).

Ví dụ vài dòng trong `.kg` (ba cột ngăn cách bằng tab; các con số chỉ để minh họa):

```
t_1523   performed_by          a_87    bài 1523 do nghệ sĩ 87 trình bày
a_87     artist_tag_common     g_42    nghệ sĩ 87 mang tag 42 (tag phổ biến)
a_87     artist_tag_specific   g_913   nghệ sĩ 87 mang tag 913 (tag hiếm hơn)
a_87     similar_to            a_204   nghệ sĩ 87 giống nghệ sĩ 204
```

Mã bài trong `.inter` giống hệt mã bài trong KG (`t_<id>`), nên `.link` chỉ ghép `t_1523 → t_1523`.

### Người dùng KHÔNG nằm trong `.kg`

`.kg` chỉ chứa **bài hát, nghệ sĩ và tag**. Không có nút người dùng nào, và không có dòng nào kiểu "người dùng A đã nghe bài B". Thông tin ai nghe gì nằm hoàn toàn trong các file `.inter` (giai đoạn 7), mỗi dòng là một cặp `user_id` – `item_id`. LightKG tự ghép hai nguồn: `.inter` cho quan hệ người dùng – bài, `.kg` cho quan hệ giữa bài/nghệ sĩ/tag, nối với nhau qua `.link`.

## Chọn tag (D29, D14, D16, D18)

Last.fm cho mỗi nghệ sĩ một danh sách tag kèm `count` (số người dùng Last.fm gắn tag đó, càng cao càng đáng tin). Không phải tag nào cũng nên đưa vào KG, nên script lọc qua các bước sau, **theo đúng thứ tự**:

1. **Bỏ tag cá nhân và gộp cách viết.** Bỏ các tag chỉ phản ánh người nghe chứ không phản ánh nghệ sĩ (`seen live`, `favorites`, `my …`, `5 stars`, …). Gộp các cách viết khác nhau của cùng một tag (`hip hop` = `hip-hop` = `hiphop`) thành một.
2. **Lọc theo độ mạnh của từng tag** (hai tham số `--min-tag-count` và `--top-tags`, giải thích bên dưới). Bước này xét **riêng từng nghệ sĩ**.
3. **Lọc theo độ phổ biến của tag trong cả KG** (ba tham số `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`). Bước này xét **toàn bộ KG**: một tag được bao nhiêu nghệ sĩ mang.
4. Tag bị loại ở bước 3 thì **không** được thay bằng tag khác (nghệ sĩ đó chỉ ít cạnh tag đi).

Chỉ có tag của nghệ sĩ (tag bài đã bỏ, D30), nên chỉ có một "họ" thống kê độ phổ biến.

### Các ngưỡng (đã chốt, D31)

D16/D18 quy định chốt ngưỡng **sau khi crawl, dựa trên độ phủ và phân phối độ phổ biến của tag**. Đã chốt ngày 2026-11-04 (D31) từ số liệu ở mục "Số liệu đo sau lần crawl đầu"; giá trị mặc định trong `scripts/common/config.py` là giá trị đã chốt. Muốn thử lại thì đổi tham số rồi chạy lại giai đoạn 6 (khoảng 15 giây, không cần crawl lại).

Từ đây dùng khái niệm **bậc của một tag** là số nghệ sĩ mang tag đó trong KG. Ví dụ tag `rock` gắn với 3.000 nghệ sĩ thì bậc của nó là 3.000. **Tỉ lệ bậc** là bậc chia cho tổng số nghệ sĩ trong KG, ví dụ 3.000 / 10.000 = 0,30.

Dưới đây là các bước lọc sau khi crawl dữ liệu:

#### Bước 2: Lọc theo từng nghệ sĩ

| Tham số | Mặc định | Cơ chế |
|---|---|---|
| `--min-tag-count` | 10 | Chỉ xét các tag có `count` ≥ ngưỡng này. Tag có `count` thấp nghĩa là ít người gắn, nhiều khả năng là nhiễu. Ví dụ bài X có tag `rock` (count 87), `chill` (count 4): với ngưỡng 10 thì `chill` bị bỏ |
| `--top-tags` | 5 | Trong các tag còn lại, mỗi nghệ sĩ chỉ giữ tối đa chừng này tag có `count` cao nhất (bằng nhau thì xếp theo tên). Dùng để mỗi nút có ít cạnh tag, tập trung vào tag đặc trưng nhất |

#### Bước 3: Lọc theo độ phổ biến của tag trong cả KG

Sau bước 2, đếm bậc của từng tag, cho các nghệ sĩ trong KG. Mỗi tag đi qua ba cửa theo thứ tự:

| Tham số | Mặc định | Cơ chế | Vì sao cần |
|---|---|---|---|
| `--min-tag-degree` | 3 | Là **số đếm tuyệt đối**. Tag có bậc **nhỏ hơn** ngưỡng này thì bỏ. Giá trị 3 nghĩa là tag chỉ gắn với 1 hoặc 2 nghệ sĩ thì bỏ | Một tag chỉ gắn 1 nút thì không nối được nút nào với nút khác, nên không giúp mô hình lan truyền thông tin |
| `--max-degree-frac` | 0,10 | Là **tỉ lệ**. Tag có tỉ lệ bậc **lớn hơn** ngưỡng này thì bỏ. Mặc định 0,10: với 10.000 bài, tag nào gắn với hơn 1.000 bài (hơn 10%) thì bỏ | Mô hình lan truyền thông tin kiểu LightGCN, nên tag gắn với quá nhiều nút gần như nối mọi thứ với mọi thứ, tạo nhiễu (D14). Các tag như `rock`, `pop`, `seen live` thường rơi vào đây |
| `--common-degree-frac` | 0,02 | Là **tỉ lệ**, dùng để **phân loại** tag còn sống sót chứ không bỏ thêm tag nào. Tỉ lệ bậc **≥** ngưỡng thì tag là `common` (phổ biến), thấp hơn là `specific` (hiếm, đặc trưng). Giá trị 0,02: với 10.000 nghệ sĩ, tag gắn từ 200 nghệ sĩ trở lên là `common` | LightKG chỉ học **một hệ số cho mỗi loại quan hệ** (bỏ qua trọng số từng cạnh). Tách `common` và `specific` thành hai loại quan hệ (`track_tag_common`, `track_tag_specific`, …) để mô hình học hệ số riêng cho tag phổ biến và tag hiếm (D18) |

Tóm lại, với bản eval (4.972 nghệ sĩ) và các ngưỡng đã chốt: tag có bậc 1–2 → bỏ; bậc 3 đến 99 → `specific`; bậc 100 đến 497 → `common`; bậc trên 497 → bỏ.

Dữ liệu để kiểm tra: `reports/stage6_tag_degrees_lastfm1k.csv` (mỗi tag một dòng: bậc, tỉ lệ bậc, kết luận giữ/bỏ, `common`/`specific`) và `reports/stage6_kg.json` (độ phủ, số cạnh từng loại, phân phối bậc vào của `similar_to`).

| Tham số | Đã chốt (D31) | Mặc định tạm trước đó | Lý do |
|---|---|---|---|
| `--top-tags` | 5 | 5 | Tăng lên 8/10 gần như không đổi: nghệ sĩ ít khi có quá 5 tag đạt `count ≥ 10` |
| `--min-tag-count` | 10 | 10 | Tăng lên 20 mất ~2.400 cạnh (~15%) và ~1 điểm phủ |
| `--min-tag-degree` | **3** | 2 | Bỏ ~100 tag chỉ gắn 2 nghệ sĩ, chỉ mất ~200 cạnh, phủ 95,6% → 95,4% |
| `--max-degree-frac` | 0,10 | 0,10 | Bỏ 7 tag quá chung (`rock`, `indie`, `electronic`, `alternative`, `female vocalists`, `pop`, `indie rock`); hạ xuống 0,05 mất 7 điểm phủ và các thể loại có ích (`folk`, `hip hop`, `jazz`) |
| `--common-degree-frac` | **0,02** | 0,01 | `common` còn 45 tag / 59% cạnh tag (với 0,01 là 70 tag / 71%), hai quan hệ cân hơn; 0,03 thì `common` chỉ còn 24 tag |
| `--similar-top-k` / `--similar-min-match` | 5 / 0,2 | 5 / 0,2 | top-k 5 giữ số cạnh vừa phải (~4,5 cạnh/nghệ sĩ, phủ 97%); `match` gần như không lọc thêm, giữ để chặn cặp rất yếu |
| `--similar-max-in-degree-frac` | **0,02** (mới) | (dùng chung 0,10 của tag) | Tách khỏi ngưỡng tag vì 0,10 chặn 0 cạnh. 2% ≈ 99 cạnh vào (eval) / 127 (full), cùng mức ranh giới `common` của tag. **Chưa đo trên dữ liệu thật**: xem `in_degree_pct`, `top_in_degree`, `dropped_hub_target` trong `stage6_kg.json` sau lần chạy tới |

Kết quả dự kiến với ngưỡng đã chốt (tính từ `stage6_tag_degrees_*.csv`): bản eval 423 tag, 14.733 cạnh tag (8.723 `common`, 6.010 `specific`), phủ 95,4% nghệ sĩ; bản full 493 tag, 18.974 cạnh tag (10.923 `common`). Số cạnh `similar_to` sẽ giảm so với 22.448 / 28.564 tùy số nút trung tâm bị chặn. `reports/stage6_kg.json` hiện vẫn là lần chạy với mặc định tạm cũ; cần chạy lại giai đoạn 6 trên máy có cache crawl.

### Số liệu đo sau lần crawl đầu (2026-10-29)

Đo với các giá trị mặc định tạm, bản eval (`lastfm1k`: 79.302 bài, 4.972 nghệ sĩ). Đây là số liệu để chốt ngưỡng, **chưa phải ngưỡng đã chốt**.

**1. Tag của bài hát gần như trống (vấn đề chặn).** Trong 88.836 bài đã crawl, chỉ **15 bài** có tag, nên `track_tag_*` chỉ có 34 cạnh (13 bài có cạnh). Hai nguyên nhân:

- *Lỗi crawl* (đã sửa trong `05_crawl_lastfm.py`, xem `stage_5.md`): tra theo MBID lạ trả HTTP 400 kèm `{}`, bản cũ ghi `ok` + `[]` mà không tra lại bằng tên. Ví dụ Radiohead – Creep và Depeche Mode – Enjoy The Silence bị ghi rỗng, tra bằng tên thì mỗi bài có 10 tag.
- *Dữ liệu thật sự thưa*: tra bằng tên cho 300 bài ngẫu nhiên trong danh sách crawl chỉ **5 bài (1,7%)** có tag; 200 bài thử qua chính script đã sửa cho kết quả tương tự (2 bài, 1,0%). Với `--min-tag-count 10`, trung bình mỗi bài chỉ còn khoảng 0,08 tag. Chỉ bài rất nổi tiếng mới có tag.

Ước tính: sửa lỗi chỉ nâng độ phủ tag bài lên khoảng 1–2% (khoảng 1.000–1.500 bài).

**Quyết định (chủ dự án, 2026-10-29): BỎ `track_tag_common` / `track_tag_specific` khỏi KG và KHÔNG crawl lại tag bài.** Lý do: dù sửa lỗi MBID, Last.fm chỉ có tag cho khoảng 1–2% bài, trong khi crawl lại tốn khoảng 11 giờ (mỗi bài ~2 lời gọi). KG còn 4 quan hệ: `performed_by`, `artist_tag_common`, `artist_tag_specific`, `similar_to` (sửa D20). Bài, kể cả cold-item, nhận thông tin tag và độ tương tự qua nghệ sĩ của nó. Đã áp dụng (D30): `scripts/06_build_kg.py` không còn dựng và không còn đọc `track_tag_*`; DECISION_LOG, `docs/kg/KG.md`, `KG.svg` và các mục trong file này đã sửa cho khớp. Cache `track_tags` hiện có giữ nguyên trong SQLite, không dùng. Bản sửa lỗi MBID trong `05_crawl_lastfm.py` vẫn giữ lại để lần sau không bị lại.

**2. Tag nghệ sĩ là nguồn tag duy nhất dùng được.** 6.101/6.324 nghệ sĩ có tag; 96,5% có tag với `count ≥ 10`. Bậc tag (số nghệ sĩ mang tag, sau bước 2): phân vị 50% = 2, 75% = 9, 90% = 37, 95% = 110, 99% = 351. Các tag có tỉ lệ bậc cao nhất: `rock` 26,9%, `indie` 23,6%, `electronic` 21,1%, `alternative` 19,6%, `female vocalists` 15,4%, `pop` 14,9%, `indie rock` 11,5% (cả bảy bị loại bởi `--max-degree-frac 0,10`); tiếp theo `singer-songwriter` 9,7%, `dance` 7,3%, `80s` 7,1%, `british` 7,0%, `classic rock` 6,6%.

Thử nhiều bộ ngưỡng (bản eval; "phủ" là tỉ lệ nghệ sĩ có ít nhất một cạnh tag):

| `min-tag-count` / `top-tags` / `min-tag-degree` / `max-degree-frac` / `common-degree-frac` | Số tag | Số cạnh (trong đó common) | Phủ |
|---|---|---|---|
| 10 / 5 / 2 / 0,10 / 0,01 (mặc định) | 525 | 14.937 (10.424) | 95,6% |
| 10 / 5 / 2 / 0,05 / 0,01 | 513 | 11.148 (6.635) | 88,6% |
| 10 / 5 / 3 / 0,10 / 0,01 | 423 | 14.733 (10.424) | 95,4% |
| 10 / 5 / 5 / 0,10 / 0,02 | 318 | 14.373 (8.723) | 95,4% |
| 20 / 5 / 3 / 0,10 / 0,02 | 376 | 12.522 (6.795) | 94,3% |
| 20 / 5 / 3 / 0,05 / 0,02 | 367 | 9.858 (4.131) | 87,9% |
| 30 / 5 / 3 / 0,05 / 0,02 | 318 | 9.351 (3.730) | 89,1% |
| 10 / 8 / 3 / 0,05 / 0,02 (và 10 / 10: giống hệt) | 425 | 11.273 (5.024) | 88,9% |

Nhận xét dẫn tới đề xuất (đã chốt thành D31): giữ `min-tag-count 10` (tăng lên 20 mất ~2.400 cạnh); giữ `top-tags 5` (tăng lên 8 hoặc 10 gần như không đổi vì nghệ sĩ ít khi có quá 5 tag đạt `count ≥ 10`); tăng `min-tag-degree` lên 3 (bỏ ~100 tag chỉ gắn 2 nghệ sĩ, độ phủ gần như không đổi); giữ `max-degree-frac 0,10` (hạ xuống 0,05 mất 7 điểm phủ và các thể loại có ích như `folk`, `hip hop`, `jazz`); tăng `common-degree-frac` lên 0,02 (với 0,01 tag `common` chiếm 70% cạnh, với 0,02 còn khoảng 60%).

**3. `similar_to`.** Với mặc định: 22.448 cạnh, 4.833/4.972 nghệ sĩ (97%) có cạnh, ngưỡng chặn nút trung tâm 10% chặn **0 cạnh**, tức chưa bảo vệ gì. `top-k` 5 và `match ≥ 0,2` gần như không còn tác dụng lọc. Đã xử lý ở D31: thêm tham số riêng `--similar-max-in-degree-frac` = 0,02 và ghi phân phối bậc vào trong report; cần chạy lại để xác nhận.

**4. Kết quả dựng KG với mặc định, sau khi bỏ tag bài** (`reports/stage6_kg.json`): bản eval 116.687 bộ ba (`performed_by` 79.302, `artist_tag_specific` 4.513, `artist_tag_common` 10.424, `similar_to` 22.448); bản full 136.608 bộ ba (`performed_by` 88.844, `artist_tag_specific` 6.093, `artist_tag_common` 13.107, `similar_to` 28.564). Trước khi bỏ, tag bài chỉ đóng góp 34 và 38 cạnh.

## `similar_to` (nghệ sĩ → nghệ sĩ)

Nguồn: `artist.getSimilar` ở giai đoạn 5. Với mỗi nghệ sĩ A trong KG, Last.fm trả về tối đa 50 nghệ sĩ giống A kèm điểm `match` từ 0 đến 1 (1 là rất giống). Script biến danh sách này thành cạnh `a_A similar_to a_B` qua các bước sau, theo thứ tự:

1. **Đổi tên thành mã.** Last.fm trả về tên (và MBID) của nghệ sĩ B. Script tìm xem B ứng với `artist_id` nào của ta: thử MBID trước, không có thì thử tên đã chuẩn hóa. Nếu không tìm thấy (nghệ sĩ B không hề có trong dữ liệu của ta) thì bỏ ứng viên này.
2. **Chỉ giữ cặp có cả hai đầu trong KG.** Cạnh `A → B` chỉ được giữ nếu **cả A và B đều là nghệ sĩ của ít nhất một bài đang có trong KG này** (A khác B). Lý do: Last.fm hay gợi ý những nghệ sĩ nổi tiếng mà tập nghe của 992 người dùng không có bài nào của họ. Nếu giữ lại, ta phải tạo ra một nút nghệ sĩ B "mồ côi": không có bài nào nối vào (không có `performed_by`), không có tag, không nối tới bài nào trong `.inter`. Nút đó không đem thông tin gì cho mô hình mà chỉ làm KG lớn hơn và thêm nhiễu. Ví dụ A là nghệ sĩ có trong KG, Last.fm gợi ý B = "Nghệ sĩ nổi tiếng nhưng không ai trong 992 người dùng nghe": cặp này bị bỏ. Chú ý "trong KG" tính theo từng bản: bản eval chỉ tính nghệ sĩ của bài thuộc `T` cộng cold-item, bản full tính nghệ sĩ của bài thuộc `F` cộng cold-item.
3. **Lọc theo điểm.** Chỉ giữ cặp có `match ≥ --similar-min-match` (mặc định 0,2). Cặp dưới ngưỡng bị coi là giống nhau quá yếu.
4. **Giữ top-k.** Với mỗi nghệ sĩ A, trong các láng giềng còn lại, chỉ giữ `--similar-top-k` người có `match` cao nhất (mặc định 5). Vì bước 2 và 3 làm trước nên 5 người này là 5 người mạnh nhất **trong số hợp lệ**, không phải 5 người đầu của danh sách 50.
5. **Chặn nút "trung tâm".** Đếm số cạnh `similar_to` đi **vào** mỗi nghệ sĩ B. Nếu số này lớn hơn `--similar-max-in-degree-frac` × tổng số nghệ sĩ trong KG (mặc định 2%, D31; ví dụ KG có 4.972 nghệ sĩ thì ngưỡng là 99,4) thì **bỏ toàn bộ** cạnh trỏ vào B. Lý do giống tag quá phổ biến: nghệ sĩ cực nổi tiếng được rất nhiều người "giống" sẽ nối với quá nhiều nút, gây nhiễu cho mô hình kiểu LightGCN (D20).

Cạnh chỉ ghi **một chiều** (A → B): nếu cần cả chiều ngược lại thì B cũng phải tự có A trong top-k của mình, và LightKG tự thêm cạnh ngược khi huấn luyện. Thống kê từng bước (bao nhiêu cặp giữ lại, ngưỡng chặn, bao nhiêu cặp và nghệ sĩ bị chặn do nút trung tâm, phân vị bậc vào, 10 nghệ sĩ có bậc vào cao nhất, bao nhiêu nghệ sĩ có cạnh) nằm trong `reports/stage6_kg.json`, mục `similar_to`.

## File phụ

- `entities.tsv`: bảng tên hiển thị (D28): `entity_id, type, name, artist_name, mbid` cho bài, nghệ sĩ, tag.
- `cold_tracks.tsv`: bài có trong KG nhưng không có trong `.link` (cold-item). Cách tính điểm cho chúng là việc của phiên mô hình (DECISION_LOG, mục E).

## Các chi tiết khác trong code

- **Hai bản dùng chung cold-item.** Cả bản eval lẫn bản full đều thêm mọi bài cold-item (cờ `is_cold` hoặc `is_cold_full` của giai đoạn 4) vào KG, nên bản full cũng chứa cold-item của bản eval chưa thuộc `F`. Những bài này có cạnh trong `.kg` nhưng **không** có trong `.link` (`.link` chỉ ghi bài thuộc catalog `T` hoặc `F`), và được liệt kê trong `cold_tracks.tsv`.
- **Nghệ sĩ trong KG** = nghệ sĩ chính của các bài trong KG (catalog cộng cold-item). Mỗi bài luôn có một cạnh `performed_by`; bài không có cạnh tag riêng (D30).
- **Nghệ sĩ chưa có kết quả crawl** (hoặc `not_found`) không có cạnh tag. Nếu số nghệ sĩ có kết quả trong cache thấp hơn 90% số nghệ sĩ trong danh sách crawl, script in cảnh báo "crawl chưa xong". Script không đọc `track_tags` trong cache.
- **Gộp tag trùng.** Các cách viết khác nhau của cùng một tag được gộp theo khóa (bỏ khoảng trắng, `-`, `_`, `.`); khi một nghệ sĩ có hai cách viết, lấy `count` lớn hơn. Tên hiển thị của tag là cách viết chữ thường xuất hiện nhiều nhất (tính theo tổng `count`).
- **Mã tag `g_<tag_id>` dùng chung cho hai bản.** `tag_id` được đánh trên mọi tag của nghệ sĩ có trong cache, nên cùng một tag có cùng mã ở bản eval và bản full. Mã không liên tục vì `.kg` chỉ giữ tag còn sống sau bước lọc; `entities.tsv` chỉ liệt kê các tag đó.
- **Nối nghệ sĩ tương tự về `artist_id`.** Nếu nhiều nghệ sĩ cùng tên chuẩn hóa, tra theo tên chọn nghệ sĩ có nhiều lượt nghe nhất.
- **Định dạng file.** `.kg` có dòng tiêu đề `head_id:token  relation_id:token  tail_id:token`; `.link` có `item_id:token  entity_id:token`. `entities.tsv` có thêm cột `artist_name` (với bài) và `mbid`; ký tự tab trong tên được đổi thành khoảng trắng.
- **Đồ thị sau khi dựng xong** được vẽ và mô tả ở [`docs/kg/KG.md`](../../kg/KG.md).

## Việc cần người làm

Ngưỡng đã chốt (D31). Chạy lại giai đoạn 6 rồi giai đoạn 7 trên máy có cache crawl, rồi kiểm tra mục `similar_to` trong `reports/stage6_kg.json`: nếu bỏ quá nhiều cạnh (vd. >5%) hoặc không bỏ cạnh nào thì báo lại để chỉnh `--similar-max-in-degree-frac`.
