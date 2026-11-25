# Giai đoạn 4 - Lập danh sách cần crawl

- Script: `scripts/04_crawl_list.py`
- Đầu vào: kết quả giai đoạn 1–3
- Tùy chọn: `--cold-min-users` (mặc định 2), `--include-full-cold` / `--no-include-full-cold` (mặc định bật, D36)
- Thời gian chạy: vài giây. Quyết định liên quan: D6, D12, D25, D26, D36.

## File đầu ra

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `data/interim/stage4_crawl_tracks.parquet` | Mỗi bài cần crawl một dòng: `track_id, track_mbid, track_name, artist_id, artist_mbid, artist_name`, các cờ `in_eval, in_full, is_cold, is_cold_full` (bài thuộc tập nào) và `priority` (thứ tự crawl) | Giai đoạn 5 đọc để gọi `track.getTopTags`. Giai đoạn 6 đọc các cờ để biết bài nào thuộc bản eval, bản full hay là cold-item |
| `data/interim/stage4_crawl_artists.parquet` | Mỗi nghệ sĩ cần crawl một dòng: `artist_id, artist_mbid, artist_name, priority` | Giai đoạn 5 đọc để gọi `artist.getTopTags` và `artist.getSimilar` |
| `reports/stage4_crawl_list.json` | Số bài, nghệ sĩ, lời gọi API và thời gian ước tính | Kiểm tra quy mô crawl trước khi chạy giai đoạn 5 |

## Mục đích

Crawl rất chậm (≈ 5–6 giờ), nên chỉ crawl **sau khi đã lọc**, và chỉ những bài thật sự cần. Danh sách là hợp của ba tập (D25):

| Tập | Định nghĩa | Số bài |
|---|---|---|
| `T` | Catalog bản eval (K-core trên train) | 64.662 |
| `F` | Catalog bản full (K-core trên toàn bộ cặp); 16.239 bài không thuộc `T` | 80.901 |
| `C` | Cold-item (D12): bài **không thuộc `T`**, nghệ sĩ thuộc `T`, và có **≥ 2 người dùng eval** nghe lần đầu sau `t1` | 14.640 |

Hợp: **88.844 bài, 6.326 nghệ sĩ**. Từ D30, bước 5 chỉ gọi API cho **nghệ sĩ**: nghệ sĩ × 2 (`artist.getTopTags`, `artist.getSimilar`) = **12.652 lời gọi ≈ 0,7 giờ** ở 5 lời gọi/giây. Danh sách bài vẫn dùng để quyết định bài nào vào KG (catalog và cold-item) nhưng không tốn lời gọi nào. (Con số 101.496 lời gọi ≈ 5,6 giờ của D25 là khi còn crawl tag bài.)

Tập thứ tư `CF` (D36, bật mặc định): cold-item của bản full, gồm bài **ngoài `F`**, nghệ sĩ thuộc `F`, có **≥ 2 người dùng của bản full nghe lần đầu sau `t1`**: 40.609 bài. Nghệ sĩ của các bài này đều thuộc `F` nên không tốn thêm lời gọi API. Giai đoạn 6 chỉ đưa `CF` vào KG bản full. Với `CF`, danh sách có 121.510 bài (vẫn 6.326 nghệ sĩ, 12.652 lời gọi).

## Các bước

1. Đọc `T`, `F`, `C` như trên.
2. Gắn tên hiển thị và MBID (từ giai đoạn 1) để giai đoạn 5 không cần đọc gì khác.
3. Gán độ ưu tiên cho bài: 0 = thuộc `T`, 1 = chỉ thuộc `F`, 2 = chỉ là cold-item. Nghệ sĩ lấy độ ưu tiên nhỏ nhất (quan trọng nhất) trong các bài của mình. Giai đoạn 5 crawl theo thứ tự này, nên dừng giữa chừng thì phần quan trọng nhất đã xong.

## Kiểm tra nhanh

Giai đoạn 4 đòi hỏi đã có đủ kết quả giai đoạn 1–3 (script dừng và nhắc nếu thiếu file). Báo cáo `stage4_crawl_list.json` còn ghi `tracks_with_mbid_pct` (tỉ lệ bài có MBID, để biết bao nhiêu lời gọi phải tra bằng tên) và số cold-item của bản full (`cold_full_tracks`, bằng 0 khi chạy với `--no-include-full-cold`).

## Việc cần người làm

Không có.
