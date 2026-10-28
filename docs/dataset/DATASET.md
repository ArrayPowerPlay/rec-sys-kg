# Bộ dữ liệu Last.fm-1K

Nguồn: Òscar Celma, *Music Recommendation and Discovery* (Springer, 2010). 

Trang gốc: http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html

Tải về: `uv run python scripts/download_dataset.py` (xem README). 

Phiên bản được ghim trong `data/raw/MANIFEST.json`.

**Giấy phép:** dữ liệu chỉ dùng cho **mục đích phi thương mại** (README của bộ dữ liệu). Muốn dùng thương mại hoặc công khai web thì phải đọc điều khoản API Last.fm (xem `docs/DECISION_LOG.md`, mục E).

## Có gì trong đó

Toàn bộ lịch sử nghe nhạc của **992 người dùng**, lấy từ API Last.fm (`user.getRecentTracks`). Mỗi lần nghe một bài được gọi là một *scrobble*.

| Thông tin | Giá trị |
|---|---|
| Số dòng (scrobble) | 19.150.868 |
| Số người dùng | 992 |
| Khoảng thời gian thật | 14/02/2005 → 19/06/2009 (README ghi "đến 05/05/2009" là **sai**) |
| Số lần nghe mỗi người | Trung vị ≈ 11.500; ít nhất 2, nhiều nhất 183.004 |
| Thời gian hoạt động của một người | Trung vị ≈ 923 ngày |
| Dòng có MBID nghệ sĩ / bài hát | 96,9% / 88,7% |

Sau khi giải nén, hai file nằm ở `data/raw/lastfm-dataset-1K/`:

```
data/raw/lastfm-dataset-1K/
├── README.txt
├── userid-profile.tsv
└── userid-timestamp-artid-artname-traid-traname.tsv
```

## File 1: `userid-timestamp-artid-artname-traid-traname.tsv` (lịch sử nghe)

6 cột, ngăn cách bằng tab, **không có dòng tiêu đề**, không có dấu ngoặc kép.

| # | Cột | Kiểu | Ý nghĩa | Ghi chú |
|---|---|---|---|---|
| 1 | `userid` | Chuỗi | Mã người dùng, ví dụ `user_000639` | 992 giá trị |
| 2 | `timestamp` | Chuỗi | Thời điểm nghe, UTC, dạng `2009-04-08T01:57:47Z` | File sắp xếp mới → cũ trong từng người dùng. 2 dòng bị sai đồng hồ (năm 2010 và 2013) |
| 3 | `musicbrainz-artist-id` | Chuỗi | MBID nghệ sĩ (UUID) | **Có thể rỗng** (≈3% dòng) |
| 4 | `artist-name` | Chuỗi | Tên nghệ sĩ do người dùng/ứng dụng nghe nhạc ghi | Cùng một nghệ sĩ có nhiều cách viết |
| 5 | `musicbrainz-track-id` | Chuỗi | MBID bài hát (UUID) | **Có thể rỗng** (≈11% dòng). Một bài có thể có nhiều MBID (mỗi bản phát hành một mã) |
| 6 | `track-name` | Chuỗi | Tên bài hát | Hay lẫn ghi chú như `(Remastered 2009)`, `feat. X`, đuôi `.mp3` |

Ví dụ:

```
user_000639  2009-04-08T01:57:47Z  15676fc4-ba0b-4871-ac8d-ef058895b075  The Dogs D'Amour  6cc252d0-3f42-4fd3-a70f-c8ff8b693aa4  How Do You Fall in Love Again
```

## File 2: `userid-profile.tsv` (hồ sơ người dùng)

Có dòng tiêu đề (`#id gender age country registered`), ngăn cách bằng tab. 992 dòng.

| Cột | Ý nghĩa | Đầy đủ | Ghi chú |
|---|---|---|---|
| `#id` | Mã người dùng, khớp cột 1 của file lịch sử | 992/992 | |
| `gender` | `m` hoặc `f` | 884/992 | 502 nam, 382 nữ, 108 trống |
| `age` | Tuổi (số nguyên) | 286/992 | Từ 3 đến 103, trung vị 23. Có giá trị vô lý, thiếu nhiều |
| `country` | Tên nước | 907/992 | 66 nước; nhiều nhất Mỹ (228), Anh (126), Ba Lan (50) |
| `registered` | Ngày đăng ký, ví dụ `Aug 13, 2006` | 984/992 | |

**Dự án không dùng file hồ sơ này** (người dùng không phải thực thể trong KG; mô hình chỉ thấy người dùng qua tương tác).

## Những điểm bẩn đã biết (và cách xử lý)

| Vấn đề | Cách xử lý | Chi tiết |
|---|---|---|
| Mốc cuối sai trong README (thật: 19/06/2009) | Giữ lượt nghe có `ts < 2009-06-20` | D1, giai đoạn 1 |
| 2 dòng mang năm 2010 và 2013 | Bỏ | D1, giai đoạn 1 |
| MBID rỗng | Gán theo tên đã chuẩn hóa vào MBID phổ biến nhất của tên đó (nếu ≥ 80%), không thì giữ ID theo tên | C1, giai đoạn 1 |
| Cùng một bài ghi khác nhau (`feat.`, `remastered`...) | Chuẩn hóa tên | D22, giai đoạn 1 |
| Nghệ sĩ không rõ, `track 01`, `untitled`, tên chứa URL | Bỏ (32.097 dòng) | giai đoạn 1 |
| 75,9% lượt nghe là nghe lại | Chỉ giữ lần nghe đầu của mỗi cặp (người dùng, bài) | D3, giai đoạn 2 |

## Từ dữ liệu thô đến dữ liệu huấn luyện

```
19.150.868 lượt nghe  →  (Giai đoạn 1) 19.118.768 lượt nghe, 1.478.281 bài, 173.200 nghệ sĩ
                      →  (Giai đoạn 2) 4.600.138 cặp (người dùng, bài)
                      →  (Giai đoạn 3) train 1.655.786 / valid 140.650 / test 104.005 cặp (catalog 64.662 bài)
```

Chi tiết từng bước: `docs/dataset/data_processing/stage_1.md` … `stage_7.md`.
