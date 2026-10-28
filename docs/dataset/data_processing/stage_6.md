# Giai đoạn 6 — Dựng knowledge graph (`.kg`) và liên kết item–thực thể (`.link`)

- Script: `scripts/06_build_kg.py` (code: `src/rec_sys_kg/stage6_build_kg.py`)
- Đầu vào: bộ nhớ đệm giai đoạn 5, danh sách crawl giai đoạn 4
- Đầu ra (`data/processed/<tên>/`, với `<tên>` = `lastfm1k` và `lastfm1k_full`): `<tên>.kg`, `<tên>.link`, `entities.tsv`, `cold_tracks.tsv`; báo cáo `reports/stage6_kg.json` và `reports/stage6_tag_degrees_<tên>.csv`
- Tùy chọn (mọi ngưỡng ở dưới): `--top-tags`, `--min-tag-count`, `--min-tag-degree`, `--max-degree-frac`, `--common-degree-frac`, `--similar-top-k`, `--similar-min-match`, `--cache`
- Thời gian chạy: ~15 giây. Quyết định liên quan: D7, D13, D14, D16, D18, D20, D29.

## Mục đích

Biến dữ liệu crawl thành đồ thị tri thức theo **một** thiết kế duy nhất (D19, D20), dựng hai lần:
- **eval** (`lastfm1k`): các bài của `T` cộng cold-item `C`.
- **full** (`lastfm1k_full`): các bài của `F` cộng cold-item.

## Sáu loại quan hệ

| Quan hệ | Đầu → đuôi | Nguồn |
|---|---|---|
| `performed_by` | bài → nghệ sĩ | giai đoạn 1 (luôn có) |
| `track_tag_common` / `track_tag_specific` | bài → tag | `track.getTopTags` |
| `artist_tag_common` / `artist_tag_specific` | nghệ sĩ → tag | `artist.getTopTags` |
| `similar_to` | nghệ sĩ → nghệ sĩ | `artist.getSimilar` |

Không có: `co_listened` (D7), `in_album`, `in_scene` (D20), `artist_type` (D13), `duration` (D8). Người dùng không phải thực thể. **Chỉ ghi một chiều**: LightKG tự thêm cạnh ngược, không thêm vào `.kg`.

Token thực thể: `t_<track_id>`, `a_<artist_id>`, `g_<tag_id>`. Token item trong `.inter` giống hệt token bài (`t_<id>`).

## Chọn tag (D29, D14, D16, D18)

1. Bỏ tag cá nhân (`seen live`, `favorites`, `my …`, `5 stars`, …) và gộp cách viết (`hip hop` = `hip-hop` = `hiphop`).
2. Giữ tag có `count ≥ --min-tag-count`, rồi lấy `--top-tags` tag mạnh nhất cho mỗi bài/nghệ sĩ.
3. Với mỗi họ (bài, nghệ sĩ) và mỗi bản: tính **bậc** của tag = tỉ lệ thực thể mang tag đó.
   - Bậc `< --min-tag-degree` thực thể (tag chỉ gắn 1 thực thể thì vô dụng) hoặc `> --max-degree-frac` → **bỏ** (D14: nút bậc quá cao là nguồn nhiễu của kiến trúc kiểu LightGCN).
   - Bậc `≥ --common-degree-frac` → quan hệ `*_common`; còn lại → `*_specific` (D18: tách để mô hình học hệ số riêng cho tag phổ biến).
4. Không bù tag khác khi một tag bị bỏ.

### Các ngưỡng này CHƯA CHỐT

D16/D18 quy định: chốt ngưỡng **sau khi crawl, dựa trên độ phủ và phân phối bậc**. Mặc định trong code chỉ là điểm bắt đầu lấy từ kế hoạch gốc, chưa thử:

| Tham số | Mặc định tạm | Nguồn |
|---|---|---|
| `--top-tags` | 5 | kế hoạch gốc |
| `--min-tag-count` | 10 | kế hoạch gốc |
| `--min-tag-degree` | 2 | tự đặt (tag 1 cạnh không lan truyền được gì) |
| `--max-degree-frac` | 0,10 | D14 ("~5–10%") |
| `--common-degree-frac` | 0,01 | tự đặt, chờ xem phân phối |
| `--similar-top-k` / `--similar-min-match` | 5 / 0,2 | kế hoạch gốc |

Sau khi crawl xong: mở `reports/stage6_tag_degrees_lastfm1k.csv` (mỗi tag, bậc, kết luận), chọn ngưỡng, chạy lại bước này với các tham số tương ứng (rất nhanh). `reports/stage6_kg.json` cho biết độ phủ (bao nhiêu bài/nghệ sĩ có cạnh tag) và số cạnh từng loại.

## `similar_to`

Từ `artist.getSimilar`: đổi tên/MBID trả về thành `artist_id` (MBID trước, rồi tên chuẩn hóa); chỉ giữ cặp có **cả hai đầu trong KG**, `match ≥ --similar-min-match`, tối đa `--similar-top-k` láng giềng mạnh nhất; bỏ nghệ sĩ-đích có số cạnh vào lớn hơn `--max-degree-frac` × số nghệ sĩ (D20: chặn trên theo bậc).

## File phụ

- `entities.tsv`: bảng tên hiển thị (D28): `entity_id, type, name, artist_name, mbid` cho bài, nghệ sĩ, tag.
- `cold_tracks.tsv`: bài có trong KG nhưng không có trong `.link` (cold-item). Cách tính điểm cho chúng là việc của phiên mô hình (DECISION_LOG, mục E).

## Việc cần người làm

Sau khi giai đoạn 5 xong: xem phân phối bậc và chốt các ngưỡng ở trên (hoặc nhắn nhờ chốt cùng). Nếu chưa muốn chốt, chạy với mặc định để có bản đầu.
