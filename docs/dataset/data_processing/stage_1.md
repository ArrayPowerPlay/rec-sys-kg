# Giai đoạn 1 — Đọc, làm sạch và gán ID cho bài hát / nghệ sĩ

- Script: `scripts/01_clean_ids.py` (code: `src/rec_sys_kg/stage1_clean.py`, quy tắc tên: `src/rec_sys_kg/text_norm.py`)
- Đầu vào: `data/raw/lastfm-dataset-1K/userid-timestamp-…tsv`
- Đầu ra (`data/interim/`): `stage1_scrobbles.parquet` (user_id, t, track_id, artist_id), `stage1_tracks.parquet`, `stage1_artists.parquet`, `stage1_raw_map.parquet` (bảng ánh xạ từ dòng thô sang ID, để truy vết)
- Báo cáo (`reports/`): `stage1_clean.json`, `stage1_merge_review.csv`
- Thời gian chạy: khoảng 2 phút. Quyết định liên quan: D1, D15, D22, C1.

## Mục đích

Cùng một bài hát bị ghi theo nhiều kiểu (`Creep`, `Creep (Radio Edit)`, `Creep (Album Version)`), và hơn 10% dòng thiếu MBID. Nếu không gộp lại, một bài bị tính thành nhiều bài, mô hình học sai. Bước này tạo **một ID duy nhất cho mỗi bài và mỗi nghệ sĩ**.

## Các bước

1. **Đọc TSV** bằng DuckDB (không dùng pandas vì 2,5 GB). Chuyển `timestamp` sang giây Unix. Bỏ dòng có thời gian hỏng, hoặc ngoài `[2005-01-01, 2009-06-20)` (D1). Kết quả: bỏ đúng 2 dòng (năm 2010 và 2013).
2. **Chuẩn hóa tên** (chỉ làm một lần trên mỗi tên khác nhau: 174.091 tên nghệ sĩ, 1.084.873 tên bài):
   - Chung: NFKC, chữ thường (casefold), gộp khoảng trắng, bỏ đuôi `.mp3/.wav/.flac…`.
   - **Bài hát — bỏ** ghi chú không đổi bản thu: `remaster(ed)` (kể cả `- remastered 2009`, `2011 remaster`), `explicit`, `album version`, `mono/stereo`, `bonus track`, `radio edit`, `single version`, `feat. X` / `featuring X` / `ft. X` (D22).
   - **Bài hát — giữ** vì là bản khác: `live`, `remix`, `acoustic`, `demo`, `instrumental`, `unplugged`.
   - `feat. X` không nằm trong ngoặc chỉ bị bỏ khi chắc chắn là phần ghi công. Nếu sau nó còn có `-`, `/`, `:` hoặc quá 8 từ (ví dụ `DJ Shadow feat. Chris James - You Made It`) thì giữ nguyên, để không gộp nhầm các bài khác nhau.
   - Số thứ tự đầu tên (`01 - `) **không bị bỏ** (nguyên tắc C1: chỉ bỏ nếu đo thấy ảnh hưởng, tránh làm hỏng `1979`, `99 problems`).
   - **Nghệ sĩ**: bỏ dấu (`Beyoncé` → `beyonce`), `&` / `+` → `and`, bỏ `the ` đầu tên (D22).
3. **Bỏ dòng rác**: nghệ sĩ không rõ (`[unknown]`, `various artists`, …), tên bài rỗng, `track 01`, `untitled`, tên chứa URL. Tổng 32.097 dòng (10.583 + 13.062 + 8.453).
4. **Gán ID nghệ sĩ** (quy tắc MBID, C1):
   - Với mỗi tên đã chuẩn hóa, đếm các MBID của nó. Nếu MBID phổ biến nhất chiếm **≥ 80%** số dòng có MBID của tên đó → mọi dòng của tên đó (kể cả dòng thiếu MBID và dòng mang MBID lệch) dùng MBID này.
   - Ngược lại (tên mơ hồ, ví dụ hai nghệ sĩ cùng tên): dòng có MBID giữ MBID riêng; dòng không có MBID dùng ID theo tên (`n:<tên>`).
5. **Gán ID bài hát**: cùng quy tắc, nhưng khóa là cặp (ID nghệ sĩ, tên bài đã chuẩn hóa). Mỗi bài có đúng **một nghệ sĩ chính** (nghệ sĩ xuất hiện nhiều nhất với bài đó), vì KG cần quan hệ `performed_by`.
6. **Đánh số**: `track_id`, `artist_id` là số nguyên liên tục bắt đầu từ 0, sắp theo khóa nên chạy lại cho kết quả giống nhau. Tên hiển thị = dạng viết gốc phổ biến nhất (D28).
7. **Báo cáo**: tỉ lệ gộp và file duyệt tay `stage1_merge_review.csv` (50 nhóm gộp lớn nhất + 200 nhóm ngẫu nhiên, đúng yêu cầu C1).

## Kết quả (dữ liệu thật)

| | Số lượng |
|---|---|
| Dòng đọc | 19.150.868 |
| Dòng giữ lại | 19.118.768 |
| Bài hát (ID cuối) | 1.478.281 (từ 1.492.361 cặp tên khác nhau; 14.817 bài là kết quả gộp nhiều cách viết) |
| Nghệ sĩ | 173.200 |
| Bài dùng MBID làm ID / ID theo tên | 64,5% / 35,5% |
| Dòng thiếu MBID bài được gán MBID nhờ tên | 0,31% |

## Việc cần người làm

Mở `reports/stage1_merge_review.csv` và xem các nhóm gộp. Cột cuối liệt kê các cách viết bị gộp vào một bài; nếu thấy hai bài thật sự khác nhau bị gộp thì báo để chỉnh quy tắc trong `text_norm.py`. (Đã xem thử: các nhóm lớn nhất là `feat.`, `radio edit`, `album version`, kết quả đúng ý.)
