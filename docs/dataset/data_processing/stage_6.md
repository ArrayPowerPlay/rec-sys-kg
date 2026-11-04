# Giai đoạn 6 - Dựng knowledge graph (`.kg`) và liên kết item-thực thể (`.link`)

- Script: `scripts/06_build_kg.py`
- Đầu vào: bộ nhớ đệm giai đoạn 5 (ý nghĩa các cột `kind, key, status, payload, fetched_at` xem `stage_5.md`, mục "Các cột của bảng `cache`"), danh sách crawl giai đoạn 4
- Tùy chọn (mọi ngưỡng ở dưới): `--top-tags`, `--min-tag-count`, `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`, `--broad-degree-frac`, `--similar-top-k`, `--similar-min-match`, `--similar-max-in-frac`, `--cache`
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

## Năm loại quan hệ (D30, D31)

| Quan hệ | Đầu → đuôi | Nguồn |
|---|---|---|
| `performed_by` | bài → nghệ sĩ | giai đoạn 1 (luôn có) |
| `artist_tag_specific` / `artist_tag_common` / `artist_tag_broad` | nghệ sĩ → tag | `artist.getTopTags` (ba lớp theo tỉ lệ bậc của tag: < 1%, 1–5%, 5–10%) |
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

## Chọn tag và các ngưỡng (D14, D16, D18, D29, D31)

**Nguồn duy nhất cho ngưỡng: [`docs/dataset/THRESHOLD.md`](../THRESHOLD.md)** (định nghĩa từng tham số, quy trình chọn tag, cách đo hệ số tín hiệu, bảng số liệu và lý do chọn). Mục này chỉ tóm tắt.

Quy trình (theo đúng thứ tự trong code): bỏ tag cá nhân và gộp cách viết (D29) → mỗi nghệ sĩ giữ tag `count ≥ --min-tag-count`, tối đa `--top-tags` tag → bỏ tag có bậc < `--min-tag-degree` hoặc tỉ lệ bậc > `--max-degree-frac` → chia tag còn lại thành ba lớp quan hệ. Tag bị bỏ không được thay bằng tag khác. "Bậc" của tag là số nghệ sĩ mang tag trong KG; "tỉ lệ bậc" là bậc chia tổng số nghệ sĩ của bản đó.

| Tham số | Giá trị (D31) |
|---|---|
| `--min-tag-count` | 10 |
| `--max-degree-frac` | 0,10 |
| `--top-tags` | 5 |
| `--min-tag-degree` | 2 |
| `--common-degree-frac` | 0,01 (dưới: `artist_tag_specific`) |
| `--broad-degree-frac` | 0,05 (từ đây đến 0,10: `artist_tag_broad`; giữa 0,01 và 0,05: `artist_tag_common`; `0` để tắt lớp `broad`) |
| `--similar-top-k` / `--similar-min-match` | 5 / 0,2 |
| `--similar-max-in-frac` | 0,02 (`0` để tắt) |

Đổi tham số rồi chạy lại giai đoạn 6 mất khoảng 15 giây, không cần crawl lại. Giá trị mặc định nằm trong `scripts/common/config.py`.

**Lịch sử (2026-10-29):** lần crawl đầu cho thấy Last.fm chỉ có tag cho ~1–2% bài, nên `track_tag_*` bị bỏ (D30); chi tiết ở DECISION_LOG D30. Số liệu đo ngưỡng của lần đó được thay bằng THRESHOLD.md (E3).

## `similar_to` (nghệ sĩ → nghệ sĩ)

Nguồn: `artist.getSimilar` ở giai đoạn 5. Với mỗi nghệ sĩ A trong KG, Last.fm trả về tối đa 50 nghệ sĩ giống A kèm điểm `match` từ 0 đến 1 (1 là rất giống). Script biến danh sách này thành cạnh `a_A similar_to a_B` qua các bước sau, theo thứ tự:

1. **Đổi tên thành mã.** Last.fm trả về tên (và MBID) của nghệ sĩ B. Script tìm xem B ứng với `artist_id` nào của ta: thử MBID trước, không có thì thử tên đã chuẩn hóa. Nếu không tìm thấy (nghệ sĩ B không hề có trong dữ liệu của ta) thì bỏ ứng viên này.
2. **Chỉ giữ cặp có cả hai đầu trong KG.** Cạnh `A → B` chỉ được giữ nếu **cả A và B đều là nghệ sĩ của ít nhất một bài đang có trong KG này** (A khác B). Lý do: Last.fm hay gợi ý những nghệ sĩ nổi tiếng mà tập nghe của 992 người dùng không có bài nào của họ. Nếu giữ lại, ta phải tạo ra một nút nghệ sĩ B "mồ côi": không có bài nào nối vào (không có `performed_by`), không có tag, không nối tới bài nào trong `.inter`. Nút đó không đem thông tin gì cho mô hình mà chỉ làm KG lớn hơn và thêm nhiễu. Ví dụ A là nghệ sĩ có trong KG, Last.fm gợi ý B = "Nghệ sĩ nổi tiếng nhưng không ai trong 992 người dùng nghe": cặp này bị bỏ. Chú ý "trong KG" tính theo từng bản: bản eval chỉ tính nghệ sĩ của bài thuộc `T` cộng cold-item, bản full tính nghệ sĩ của bài thuộc `F` cộng cold-item.
3. **Lọc theo điểm.** Chỉ giữ cặp có `match ≥ --similar-min-match` (mặc định 0,2). Cặp dưới ngưỡng bị coi là giống nhau quá yếu.
4. **Giữ top-k.** Với mỗi nghệ sĩ A, trong các láng giềng còn lại, chỉ giữ `--similar-top-k` người có `match` cao nhất (mặc định 5). Vì bước 2 và 3 làm trước nên 5 người này là 5 người mạnh nhất **trong số hợp lệ**, không phải 5 người đầu của danh sách 50.
5. **Chặn nút "trung tâm".** Đếm số cạnh `similar_to` đi **vào** mỗi nghệ sĩ B. Nếu số này lớn hơn `--similar-max-in-frac` × tổng số nghệ sĩ trong KG (mặc định 2%, D31; KG eval có 4.972 nghệ sĩ thì ngưỡng là 99,4) thì **bỏ toàn bộ** cạnh trỏ vào B. Đây là lưới an toàn: với cấu hình hiện tại bậc vào lớn nhất chỉ 52, nên không cạnh nào bị bỏ (THRESHOLD.md 5.5).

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

Ngưỡng đã chốt (D31, THRESHOLD.md). Chạy lại giai đoạn 6 rồi giai đoạn 7 trên máy có cache crawl, rồi ghi số liệu KG kết quả (số tag, số cạnh mỗi quan hệ) vào THRESHOLD.md mục 1. `reports/stage6_kg.json` trong repo vẫn là lần chạy với mặc định tạm cũ.
