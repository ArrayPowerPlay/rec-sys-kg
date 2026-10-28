# Giai đoạn 6 - Dựng knowledge graph (`.kg`) và liên kết item-thực thể (`.link`)

- Script: `scripts/06_build_kg.py`
- Đầu vào: bộ nhớ đệm giai đoạn 5 (ý nghĩa các cột `kind, key, status, payload, fetched_at` xem `stage_5.md`, mục "Các cột của bảng `cache`"), danh sách crawl giai đoạn 4
- Tùy chọn (mọi ngưỡng ở dưới): `--top-tags`, `--min-tag-count`, `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`, `--similar-top-k`, `--similar-min-match`, `--cache`
- Thời gian chạy: ~15 giây. Quyết định liên quan: D7, D13, D14, D16, D18, D20, D29.

## File đầu ra

Trong `data/processed/<tên>/`, với `<tên>` là `lastfm1k` (bản eval) và `lastfm1k_full` (bản full):

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `<tên>.kg` | Các bộ ba `head_id, relation_id, tail_id` (bài → nghệ sĩ, bài → tag, nghệ sĩ → tag, nghệ sĩ → nghệ sĩ tương tự), chỉ một chiều | Đồ thị tri thức đưa vào LightKG. Giai đoạn 7 kiểm tra lại, rồi bàn giao cho phiên mô hình |
| `<tên>.link` | Bảng nối `item_id, entity_id`: bài trong `.inter` ứng với thực thể nào trong KG | RecBole dùng để biết thực thể KG nào là bài hát. Chỉ có bài thuộc catalog, **không có cold-item** |
| `entities.tsv` | Tên hiển thị của mọi thực thể (xem mục "File phụ") | Đọc cho người xem, không đưa vào mô hình |
| `cold_tracks.tsv` | Danh sách bài có trong KG nhưng không có trong `.link` (xem mục "File phụ") | Giúp phiên mô hình biết bài nào là cold-item |

Trong `reports/`:

| File | Dùng để làm gì |
|---|---|
| `stage6_kg.json` | Độ phủ (bao nhiêu bài và nghệ sĩ có cạnh tag) và số cạnh từng loại, để đánh giá KG sau mỗi lần chạy |
| `stage6_tag_degrees_<tên>.csv` | Mỗi tag một dòng: bậc và kết luận (giữ, bỏ, thuộc `common` hay `specific`). Dùng để chọn ngưỡng tag ở mục "Các ngưỡng này CHƯA CHỐT" |

## Mục đích

Biến dữ liệu crawl thành đồ thị tri thức theo **một** thiết kế duy nhất (D19, D20), dựng hai lần:
- **eval** (`lastfm1k`): Các bài của `T` cộng cold-item `C`.
- **full** (`lastfm1k_full`): Các bài của `F` cộng cold-item.

## Sáu loại quan hệ

| Quan hệ | Đầu → đuôi | Nguồn |
|---|---|---|
| `performed_by` | bài → nghệ sĩ | giai đoạn 1 (luôn có) |
| `track_tag_common` / `track_tag_specific` | bài → tag | `track.getTopTags` |
| `artist_tag_common` / `artist_tag_specific` | nghệ sĩ → tag | `artist.getTopTags` |
| `similar_to` | nghệ sĩ → nghệ sĩ | `artist.getSimilar` |

Không có: `co_listened` (D7), `in_album`, `in_scene` (D20), `artist_type` (D13), `duration` (D8). 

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
t_1523   track_tag_common      g_42    bài 1523 mang tag 42 (tag phổ biến)
a_87     artist_tag_specific   g_913   nghệ sĩ 87 mang tag 913 (tag hiếm hơn)
a_87     similar_to            a_204   nghệ sĩ 87 giống nghệ sĩ 204
```

Mã bài trong `.inter` giống hệt mã bài trong KG (`t_<id>`), nên `.link` chỉ ghép `t_1523 → t_1523`.

### Người dùng KHÔNG nằm trong `.kg`

`.kg` chỉ chứa **bài hát, nghệ sĩ và tag**. Không có nút người dùng nào, và không có dòng nào kiểu "người dùng A đã nghe bài B". Thông tin ai nghe gì nằm hoàn toàn trong các file `.inter` (giai đoạn 7), mỗi dòng là một cặp `user_id` – `item_id`. LightKG tự ghép hai nguồn: `.inter` cho quan hệ người dùng – bài, `.kg` cho quan hệ giữa bài/nghệ sĩ/tag, nối với nhau qua `.link`.

## Chọn tag (D29, D14, D16, D18)

Last.fm cho mỗi bài/nghệ sĩ một danh sách tag kèm `count` (số người dùng Last.fm gắn tag đó, càng cao càng đáng tin). Không phải tag nào cũng nên đưa vào KG, nên script lọc qua các bước sau, **theo đúng thứ tự**:

1. **Bỏ tag cá nhân và gộp cách viết.** Bỏ các tag chỉ phản ánh người nghe chứ không phản ánh bài (`seen live`, `favorites`, `my …`, `5 stars`, …). Gộp các cách viết khác nhau của cùng một tag (`hip hop` = `hip-hop` = `hiphop`) thành một.
2. **Lọc theo độ mạnh của từng tag** (hai tham số `--min-tag-count` và `--top-tags`, giải thích bên dưới). Bước này xét **riêng từng bài/nghệ sĩ**.
3. **Lọc theo độ phổ biến của tag trong cả KG** (ba tham số `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`). Bước này xét **toàn bộ KG**: một tag được bao nhiêu bài (hoặc nghệ sĩ) mang.
4. Tag bị loại ở bước 3 thì **không** được thay bằng tag khác (bài đó chỉ ít cạnh tag đi).

Bài và nghệ sĩ được xử lý riêng (hai "họ"), mỗi họ có thống kê độ phổ biến riêng.

### Các ngưỡng này CHƯA CHỐT

D16/D18 quy định: chốt ngưỡng **sau khi crawl, dựa trên độ phủ và phân phối độ phổ biến của tag**. Giá trị mặc định trong code chỉ là điểm bắt đầu lấy từ kế hoạch gốc, chưa thử. Ngưỡng nào chưa hợp thì đổi tham số rồi chạy lại giai đoạn 6 (mất khoảng 15 giây, không cần crawl lại).

Từ đây dùng khái niệm **bậc của một tag** là số bài (hoặc nghệ sĩ) mang tag đó trong KG. Ví dụ tag `rock` gắn với 3.000 bài thì bậc của nó là 3.000. **Tỉ lệ bậc** là bậc chia cho tổng số bài (hoặc nghệ sĩ) trong KG, ví dụ 3.000 / 10.000 = 0,30.

Dưới đây là các bước lọc sau khi crawl dữ liệu:

#### Bước 2: Lọc theo từng bài/nghệ sĩ

| Tham số | Mặc định | Cơ chế |
|---|---|---|
| `--min-tag-count` | 10 | Chỉ xét các tag có `count` ≥ ngưỡng này. Tag có `count` thấp nghĩa là ít người gắn, nhiều khả năng là nhiễu. Ví dụ bài X có tag `rock` (count 87), `chill` (count 4): với ngưỡng 10 thì `chill` bị bỏ |
| `--top-tags` | 5 | Trong các tag còn lại, mỗi bài/nghệ sĩ chỉ giữ tối đa chừng này tag có `count` cao nhất (bằng nhau thì xếp theo tên). Dùng để mỗi nút có ít cạnh tag, tập trung vào tag đặc trưng nhất |

#### Bước 3: Lọc theo độ phổ biến của tag trong cả KG

Sau bước 2, đếm bậc của từng tag, tách riêng cho họ bài và họ nghệ sĩ. Mỗi tag đi qua ba cửa theo thứ tự:

| Tham số | Mặc định | Cơ chế | Vì sao cần |
|---|---|---|---|
| `--min-tag-degree` | 2 | Là **số đếm tuyệt đối**. Tag có bậc **nhỏ hơn** ngưỡng này thì bỏ. Mặc định 2 nghĩa là tag chỉ gắn với đúng 1 bài thì bỏ | Một tag chỉ gắn 1 nút thì không nối được nút nào với nút khác, nên không giúp mô hình lan truyền thông tin |
| `--max-degree-frac` | 0,10 | Là **tỉ lệ**. Tag có tỉ lệ bậc **lớn hơn** ngưỡng này thì bỏ. Mặc định 0,10: với 10.000 bài, tag nào gắn với hơn 1.000 bài (hơn 10%) thì bỏ | Mô hình lan truyền thông tin kiểu LightGCN, nên tag gắn với quá nhiều nút gần như nối mọi thứ với mọi thứ, tạo nhiễu (D14). Các tag như `rock`, `pop`, `seen live` thường rơi vào đây |
| `--common-degree-frac` | 0,01 | Là **tỉ lệ**, dùng để **phân loại** tag còn sống sót chứ không bỏ thêm tag nào. Tỉ lệ bậc **≥** ngưỡng thì tag là `common` (phổ biến), thấp hơn là `specific` (hiếm, đặc trưng). Mặc định 0,01: với 10.000 bài, tag gắn từ 100 bài trở lên là `common` | LightKG chỉ học **một hệ số cho mỗi loại quan hệ** (bỏ qua trọng số từng cạnh). Tách `common` và `specific` thành hai loại quan hệ (`track_tag_common`, `track_tag_specific`, …) để mô hình học hệ số riêng cho tag phổ biến và tag hiếm (D18) |

Tóm lại, với 10.000 bài và các mặc định: tag có bậc 1 → bỏ; bậc 2 đến 99 → `specific`; bậc 100 đến 1.000 → `common`; bậc trên 1.000 → bỏ.

Cách chốt: sau khi crawl xong, mở `reports/stage6_tag_degrees_lastfm1k.csv` (mỗi tag một dòng: bậc, tỉ lệ bậc, kết luận giữ/bỏ, `common`/`specific`), xem phân phối rồi chọn ngưỡng. `reports/stage6_kg.json` cho biết độ phủ (bao nhiêu bài/nghệ sĩ còn ít nhất một cạnh tag) và số cạnh từng loại.

| Tham số | Mặc định tạm | Nguồn |
|---|---|---|
| `--top-tags` | 5 | Kế hoạch gốc |
| `--min-tag-count` | 10 | Kế hoạch gốc |
| `--min-tag-degree` | 2 | Tự đặt (tag 1 cạnh không lan truyền được gì) |
| `--max-degree-frac` | 0,10 | D14 ("~5–10%") |
| `--common-degree-frac` | 0,01 | Tự đặt, chờ xem phân phối |
| `--similar-top-k` / `--similar-min-match` | 5 / 0,2 | Kế hoạch gốc |

## `similar_to` (nghệ sĩ → nghệ sĩ)

Nguồn: `artist.getSimilar` ở giai đoạn 5. Với mỗi nghệ sĩ A trong KG, Last.fm trả về tối đa 50 nghệ sĩ giống A kèm điểm `match` từ 0 đến 1 (1 là rất giống). Script biến danh sách này thành cạnh `a_A similar_to a_B` qua các bước sau, theo thứ tự:

1. **Đổi tên thành mã.** Last.fm trả về tên (và MBID) của nghệ sĩ B. Script tìm xem B ứng với `artist_id` nào của ta: thử MBID trước, không có thì thử tên đã chuẩn hóa. Nếu không tìm thấy (nghệ sĩ B không hề có trong dữ liệu của ta) thì bỏ ứng viên này.
2. **Chỉ giữ cặp có cả hai đầu trong KG.** Cạnh `A → B` chỉ được giữ nếu **cả A và B đều là nghệ sĩ của ít nhất một bài đang có trong KG này** (A khác B). Lý do: Last.fm hay gợi ý những nghệ sĩ nổi tiếng mà tập nghe của 992 người dùng không có bài nào của họ. Nếu giữ lại, ta phải tạo ra một nút nghệ sĩ B "mồ côi": không có bài nào nối vào (không có `performed_by`), không có tag, không nối tới bài nào trong `.inter`. Nút đó không đem thông tin gì cho mô hình mà chỉ làm KG lớn hơn và thêm nhiễu. Ví dụ A là nghệ sĩ có trong KG, Last.fm gợi ý B = "Nghệ sĩ nổi tiếng nhưng không ai trong 992 người dùng nghe": cặp này bị bỏ. Chú ý "trong KG" tính theo từng bản: bản eval chỉ tính nghệ sĩ của bài thuộc `T` cộng cold-item, bản full tính nghệ sĩ của bài thuộc `F` cộng cold-item.
3. **Lọc theo điểm.** Chỉ giữ cặp có `match ≥ --similar-min-match` (mặc định 0,2). Cặp dưới ngưỡng bị coi là giống nhau quá yếu.
4. **Giữ top-k.** Với mỗi nghệ sĩ A, trong các láng giềng còn lại, chỉ giữ `--similar-top-k` người có `match` cao nhất (mặc định 5). Vì bước 2 và 3 làm trước nên 5 người này là 5 người mạnh nhất **trong số hợp lệ**, không phải 5 người đầu của danh sách 50.
5. **Chặn nút "trung tâm".** Đếm số cạnh `similar_to` đi **vào** mỗi nghệ sĩ B. Nếu số này lớn hơn `--max-degree-frac` × tổng số nghệ sĩ trong KG (mặc định 10%; ví dụ KG có 4.000 nghệ sĩ thì ngưỡng là 400) thì **bỏ toàn bộ** cạnh trỏ vào B. Lý do giống tag quá phổ biến: nghệ sĩ cực nổi tiếng được rất nhiều người "giống" sẽ nối với quá nhiều nút, gây nhiễu cho mô hình kiểu LightGCN (D20).

Cạnh chỉ ghi **một chiều** (A → B): nếu cần cả chiều ngược lại thì B cũng phải tự có A trong top-k của mình, và LightKG tự thêm cạnh ngược khi huấn luyện. Thống kê từng bước (bao nhiêu cặp giữ lại, bao nhiêu cặp bị bỏ do nút trung tâm, bao nhiêu nghệ sĩ có cạnh) nằm trong `reports/stage6_kg.json`, mục `similar_to`.

## File phụ

- `entities.tsv`: bảng tên hiển thị (D28): `entity_id, type, name, artist_name, mbid` cho bài, nghệ sĩ, tag.
- `cold_tracks.tsv`: bài có trong KG nhưng không có trong `.link` (cold-item). Cách tính điểm cho chúng là việc của phiên mô hình (DECISION_LOG, mục E).

## Các chi tiết khác trong code

- **Hai bản dùng chung cold-item.** Cả bản eval lẫn bản full đều thêm mọi bài cold-item (cờ `is_cold` hoặc `is_cold_full` của giai đoạn 4) vào KG, nên bản full cũng chứa cold-item của bản eval chưa thuộc `F`. Những bài này có cạnh trong `.kg` nhưng **không** có trong `.link` (`.link` chỉ ghi bài thuộc catalog `T` hoặc `F`), và được liệt kê trong `cold_tracks.tsv`.
- **Nghệ sĩ trong KG** = nghệ sĩ chính của các bài trong KG (catalog cộng cold-item). Mỗi bài luôn có một cạnh `performed_by`, dù bài đó không có tag nào.
- **Bài chưa có kết quả crawl** (hoặc `not_found`) chỉ có cạnh `performed_by`, không có cạnh tag. Nếu số bài có tag trong cache thấp hơn 90% danh sách crawl, script in cảnh báo "crawl chưa xong".
- **Gộp tag trùng.** Các cách viết khác nhau của cùng một tag được gộp theo khóa (bỏ khoảng trắng, `-`, `_`, `.`); khi một bài có hai cách viết, lấy `count` lớn hơn. Tên hiển thị của tag là cách viết chữ thường xuất hiện nhiều nhất (tính theo tổng `count`).
- **Mã tag `g_<tag_id>` dùng chung cho hai bản.** `tag_id` được đánh trên mọi tag có trong cache, nên cùng một tag có cùng mã ở bản eval và bản full. Mã không liên tục vì `.kg` chỉ giữ tag còn sống sau bước lọc; `entities.tsv` chỉ liệt kê các tag đó.
- **Nối nghệ sĩ tương tự về `artist_id`.** Nếu nhiều nghệ sĩ cùng tên chuẩn hóa, tra theo tên chọn nghệ sĩ có nhiều lượt nghe nhất.
- **Định dạng file.** `.kg` có dòng tiêu đề `head_id:token  relation_id:token  tail_id:token`; `.link` có `item_id:token  entity_id:token`. `entities.tsv` có thêm cột `artist_name` (với bài) và `mbid`; ký tự tab trong tên được đổi thành khoảng trắng.
- **Đồ thị sau khi dựng xong** được vẽ và mô tả ở [`docs/kg/KG.md`](../../kg/KG.md).

## Việc cần người làm

Sau khi giai đoạn 5 xong: xem phân phối bậc và chốt các ngưỡng ở trên (hoặc nhắn nhờ chốt cùng). Nếu chưa muốn chốt, chạy với mặc định để có bản đầu.
