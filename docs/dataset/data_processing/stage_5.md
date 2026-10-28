# Giai đoạn 5 — Crawl tag và nghệ sĩ tương tự từ Last.fm

- Script: `scripts/05_crawl_lastfm.py` (code: `src/rec_sys_kg/stage5_crawl.py`)
- Đầu vào: `data/interim/stage4_crawl_*.parquet`, **API key Last.fm**
- Đầu ra: `data/crawl/lastfm_cache.sqlite` (bộ nhớ đệm; **không đưa lên git**, nên sao lưu)
- Tùy chọn: `--dry-run` (chỉ đếm, không cần key), `--rps` (mặc định 4,5), `--workers` (mặc định 4), `--limit N` (chạy thử), `--kinds`, `--cache`
- Thời gian chạy: **≈ 6 giờ** (101.496 lời gọi). Quyết định liên quan: D6, D17, D20, D25.

## Mục đích

Lấy thông tin làm cạnh cho KG. Theo D20 chỉ gọi 3 phương thức Last.fm (không MusicBrainz, không album, không `duration`):

| Loại (`kind`) | Phương thức API | Gọi cho | Số lời gọi |
|---|---|---|---|
| `artist_tags` | `artist.getTopTags` | mỗi nghệ sĩ | 6.326 |
| `artist_similar` | `artist.getSimilar` (`limit=50`) | mỗi nghệ sĩ | 6.326 |
| `track_tags` | `track.getTopTags` | mỗi bài | 88.844 |

## Cách hoạt động

- **Key** lấy từ biến môi trường `LASTFM_API_KEY` (D17). Không có key thì script dừng và nhắc.
- **Tra cứu**: dùng MBID nếu có; nếu Last.fm không biết MBID đó thì tra lại bằng tên nghệ sĩ (+ tên bài), `autocorrect=1`.
- **Tốc độ**: tối đa `--rps` lời gọi/giây cho cả chương trình (Last.fm cho phép khoảng 5/giây). Dùng 4 luồng để đạt tốc độ này.
- **Lỗi tạm thời** (mạng, mã 8/11/16, mã 29 "vượt giới hạn") thì chờ rồi thử lại tối đa 6 lần. Lỗi key (mã 2,3,4,5,9,10,13,26) thì dừng ngay. Bài thất bại hẳn không được ghi, lần chạy sau sẽ thử lại.
- **Bộ nhớ đệm SQLite** `cache(kind, key, status, payload, fetched_at)`: mỗi câu trả lời, kể cả "không tìm thấy" (`status = not_found`), được lưu ngay. Dừng bằng Ctrl-C rồi chạy lại là tiếp tục từ chỗ dở, **không gọi lại cái đã có**.
- Thứ tự: nghệ sĩ trước (≈ 45 phút), sau đó bài theo độ ưu tiên của giai đoạn 4.
- Payload rút gọn: tag là `[[tên, count], …]`, tương tự là `[[tên, mbid, match], …]`.

## Việc cần người làm

1. Đăng ký API key tại https://www.last.fm/api/account/create (miễn phí, chỉ cần tên ứng dụng và mô tả).
2. `export LASTFM_API_KEY=<key của bạn>`
3. Chạy thử: `uv run python scripts/05_crawl_lastfm.py --limit 50`, rồi chạy đầy đủ không có `--limit`. Có thể để chạy qua đêm; dừng/chạy lại thoải mái.
4. Nếu muốn dùng chung cache giữa các máy trong nhóm, chép file `data/crawl/lastfm_cache.sqlite`.

Lưu ý điều khoản: đọc điều khoản API Last.fm về lưu trữ dữ liệu trước khi công khai web (DECISION_LOG, mục E).
