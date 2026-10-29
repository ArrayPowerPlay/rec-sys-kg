# Giai đoạn 5 - Crawl tag và nghệ sĩ tương tự từ Last.fm

- Script: `scripts/05_crawl_lastfm.py`
- Đầu vào: `data/interim/stage4_crawl_*.parquet`, **API key Last.fm**
- Tùy chọn: `--dry-run` (chỉ đếm, không cần key), `--rps` (mặc định 4,5), `--workers` (mặc định 4), `--limit N` (chạy thử), `--kinds` (chỉ crawl một số loại), `--similar-limit` (số ứng viên mỗi lần gọi `artist.getSimilar`, mặc định 50), `--cache`
- Thời gian chạy: **≈ 6 giờ** (101.496 lời gọi). Quyết định liên quan: D6, D17, D20, D25.

## File đầu ra

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `data/crawl/lastfm_cache.sqlite` | Bảng `cache(kind, key, status, payload, fetched_at)`: mỗi câu trả lời của Last.fm một dòng (tag của bài, tag của nghệ sĩ, nghệ sĩ tương tự), kể cả kết quả "không tìm thấy". **Không đưa lên git**, nên sao lưu | Giai đoạn 6 đọc để dựng các cạnh tag và `similar_to` của KG. Cũng cho phép dừng rồi chạy tiếp mà không gọi lại API |

## Mục đích

Lấy thông tin làm cạnh cho KG. Theo D20 chỉ gọi 3 phương thức Last.fm (không MusicBrainz, không album, không `duration`):

| Loại (`kind`) | Phương thức API | Gọi cho | Số lời gọi |
|---|---|---|---|
| `artist_tags` | `artist.getTopTags` | mỗi nghệ sĩ | 6.326 |
| `artist_similar` | `artist.getSimilar` (`limit=50`) | mỗi nghệ sĩ | 6.326 |
| `track_tags` | `track.getTopTags` | mỗi bài | 88.844 |

## Cách hoạt động

- **Key** lấy từ biến môi trường `LASTFM_API_KEY`, hoặc từ file `.env` ở thư mục gốc repo (nạp bằng python-dotenv, file này nằm trong `.gitignore`; biến môi trường thật được ưu tiên hơn) (D17). Có thể đặt thêm `LASTFM_USER_AGENT` để đổi User-Agent gửi lên Last.fm. Không có key thì script dừng và nhắc. `--dry-run` không cần key.
- **Tra cứu**: dùng MBID nếu có; nếu Last.fm không biết MBID đó **hoặc trả về rỗng** thì tra lại bằng tên nghệ sĩ (+ tên bài), `autocorrect=1`.
- **Lỗi MBID đã sửa**: với MBID lạ, Last.fm trả HTTP 400 kèm nội dung rỗng `{}` (không có mã lỗi). Bản cũ coi `{}` là câu trả lời hợp lệ, ghi `ok` + `[]` và **không** thử lại bằng tên, nên 88.821/88.836 bài bị ghi rỗng. Bản mới coi HTTP 4xx không kèm mã lỗi là "không tìm thấy" (429/5xx thì thử lại), và kết quả rỗng của MBID vẫn chuyển sang tra bằng tên. Hệ quả: bài có MBID tốn khoảng 2 lời gọi (một cho MBID, một cho tên), nên crawl lại bài mất tối đa khoảng 2 lần thời gian ước tính.
- **Crawl lại**: `uv run python scripts/05_crawl_lastfm.py --refetch-empty` xóa các dòng `ok` + `[]` cũ rồi crawl lại chúng (thêm `--kinds track_tags` để chỉ làm bài). Có thể dùng lại sau khi bị ngắt: dòng đã crawl lại có status `ok` (có dữ liệu) hoặc `empty` (rỗng thật) nên không bị xóa lần nữa.
- **Log tiến độ**: sau mỗi lô 400, và khi kết thúc, script in cho từng loại: số mục đã xong, số lời gọi API (và số lời gọi trung bình mỗi mục; lớn hơn 1 nghĩa là đã dùng tra bằng tên), số mục **có dữ liệu** (kèm tỉ lệ), số mục `empty`, số mục `not_found`. Dùng dòng `track_tags` để quyết định có nên tiếp tục crawl tag bài hay không.
- **Tốc độ**: tối đa `--rps` lời gọi/giây cho cả chương trình (Last.fm cho phép khoảng 5/giây). Dùng 4 luồng để đạt tốc độ này.
  - `rps` (requests per second) là số **thực**, không bắt buộc nguyên. Mặc định 4,5 nghĩa là cách nhau `1 / 4,5 ≈ 0,22 giây` giữa hai lần bắt đầu gọi. Chọn 4,5 thay vì 5 để chừa một khoảng an toàn dưới giới hạn ~5/giây của Last.fm (vượt giới hạn sẽ bị mã lỗi 29 và phải chờ).
  - Giới hạn này là **chung cho cả 4 luồng**, không phải mỗi luồng 1 request/giây. Một bộ hẹn giờ dùng chung (`RateLimiter`) cấp "lượt bắt đầu" cho từng luồng, cách nhau đúng 0,22 giây. Vì mỗi lời gọi mất khoảng 0,3–1 giây để Last.fm trả lời, cần nhiều luồng chạy chồng nhau thì mới giữ được ~4,5 lời gọi/giây. Với 1 luồng, tốc độ sẽ bị kéo xuống còn `1 / thời gian trả lời`. Số luồng (`--workers`) chỉ quyết định có đủ luồng để lấp đầy hạn mức hay không, còn hạn mức do `--rps` quyết định.
- **Lỗi tạm thời** (mạng, mã 8/11/16, mã 29 "vượt giới hạn") thì chờ rồi thử lại tối đa 6 lần. Lỗi key (mã 2,3,4,5,9,10,13,26) thì dừng ngay. Mục thất bại hẳn (hết 6 lần thử) không được ghi vào cache, script bỏ qua và chạy tiếp; cuối lần chạy script báo số mục lỗi và thoát với mã 2, chạy lại sẽ thử đúng các mục đó.
- **Bộ nhớ đệm SQLite** `cache(kind, key, status, payload, fetched_at)`: mỗi câu trả lời, kể cả "không tìm thấy" (`status = not_found`), được lưu ngay. Dừng bằng Ctrl-C rồi chạy lại là tiếp tục từ chỗ dở, **không gọi lại cái đã có**.
- Thứ tự: nghệ sĩ trước (≈ 45 phút), sau đó bài theo độ ưu tiên của giai đoạn 4. Việc được gửi theo từng lô 400; sau mỗi lô cache được ghi xuống đĩa (commit) và in tiến độ, nên mất điện giữa chừng chỉ mất tối đa một lô.
- **Không tìm thấy**: một mục chỉ bị ghi `not_found` khi tra cả bằng MBID lẫn bằng tên đều không ra (mã lỗi 6/7 của Last.fm).
- Payload rút gọn: tag là `[[tên, count], …]`, tương tự là `[[tên, mbid, match], …]`.
- **Lọc nghệ sĩ tương tự (`match`)**: giai đoạn 5 **không lọc**. Mỗi nghệ sĩ lưu nguyên tối đa `--similar-limit` (mặc định 50) ứng viên từ `artist.getSimilar`, kèm điểm `match` (0–1) của Last.fm, để sau này đổi ngưỡng mà không phải crawl lại. Việc chỉ giữ cặp có `match ≥ 0,2` (và top-5 láng giềng, hai đầu trong KG) làm ở **giai đoạn 6** (`--similar-min-match`, `--similar-top-k`, xem `stage_6.md`, mục `similar_to`). Lưu ý: 0,2 là giá trị mặc định tạm theo kế hoạch gốc, theo D16 sẽ chốt sau khi xem phân phối `match` trên dữ liệu crawl.

### Các cột của bảng `cache`

Khóa chính là cặp `(kind, key)`: mỗi cặp chỉ có một dòng, chạy lại sẽ ghi đè.

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `kind` | text | Loại lời gọi: `artist_tags` (tag của nghệ sĩ), `artist_similar` (nghệ sĩ tương tự), `track_tags` (tag của bài) |
| `key` | integer | Định danh của thứ được tra: `artist_id` (với hai loại nghệ sĩ) hoặc `track_id` (với `track_tags`), đều lấy từ giai đoạn 1. Giai đoạn 6 dùng nó để nối ngược kết quả về đúng bài/nghệ sĩ |
| `status` | text | `ok` (Last.fm trả về ít nhất một tag/nghệ sĩ tương tự), `empty` (Last.fm biết mục này nhưng không có gì để trả; payload `[]`) hoặc `not_found` (đã tra cả MBID lẫn tên mà không thấy). Lưu cả hai loại sau để không gọi lại vô ích. Cache cũ (trước khi sửa lỗi MBID bên dưới) có các dòng `ok` với payload `[]`; đó là kết quả sai, dùng `--refetch-empty` để crawl lại |
| `payload` | text (JSON) | Kết quả rút gọn: tag là `[[tên, count], …]`, tương tự là `[[tên, mbid, match], …]`. Với `not_found` là `[]` |
| `fetched_at` | integer | Thời điểm nhận câu trả lời, tính bằng giây Unix (UTC). Để biết dữ liệu cũ hay mới, không dùng trong mô hình |

## Việc cần người làm

1. Đăng ký API key tại https://www.last.fm/api/account/create (miễn phí, chỉ cần tên ứng dụng và mô tả).
2. `export LASTFM_API_KEY=<key của bạn>`
3. Chạy thử: `uv run python scripts/05_crawl_lastfm.py --limit 50`, rồi chạy đầy đủ không có `--limit`. Có thể để chạy qua đêm; dừng/chạy lại thoải mái.
4. Nếu muốn dùng chung cache giữa các máy trong nhóm, chép file `data/crawl/lastfm_cache.sqlite`.

**Lưu ý điều khoản:** Đọc điều khoản API Last.fm về lưu trữ dữ liệu trước khi công khai web (DECISION_LOG, mục E).
