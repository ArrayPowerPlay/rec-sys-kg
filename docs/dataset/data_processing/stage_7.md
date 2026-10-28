# Giai đoạn 7 - Xuất file RecBole và kiểm tra toàn bộ

- Script: `scripts/07_export_recbole.py`
- Đầu vào: giai đoạn 3 (tương tác), giai đoạn 6 (`.kg`, `.link`)
- Thời gian chạy: vài giây. Quyết định liên quan: D2, D12, D24, D28.

## Mục đích

Bước dữ liệu cuối cùng, bàn giao cho phiên mô hình (bước 8: file YAML và nhánh `lastfm1k` trong `main.py` của LightKG chưa làm ở đây).

## File sinh ra

```
data/processed/lastfm1k/            (bản eval, chọn mô hình và đo)
├── lastfm1k.train.inter   lastfm1k.valid.inter   lastfm1k.test.inter
├── lastfm1k.kg            lastfm1k.link           (giai đoạn 6)
├── entities.tsv           cold_tracks.tsv         (giai đoạn 6)
└── cold_eval_pairs.tsv                            (cặp valid/test trên bài cold-item)

data/processed/lastfm1k_full/       (bản cuối, huấn luyện lại trên toàn bộ dữ liệu)
├── lastfm1k_full.inter    (một file duy nhất, không chia tập)
├── lastfm1k_full.kg       lastfm1k_full.link
└── entities.tsv           cold_tracks.tsv
```

Ý nghĩa từng file:

| File | Dùng để làm gì |
|---|---|
| `lastfm1k.train.inter`, `.valid.inter`, `.test.inter` | Cặp (người dùng, bài) để huấn luyện, chọn mô hình (valid) và đo cuối cùng (test). Chỉ gồm bài thuộc catalog |
| `lastfm1k.kg`, `lastfm1k.link` | Đồ thị tri thức và bảng nối bài với thực thể KG (từ giai đoạn 6), đưa vào LightKG |
| `entities.tsv` | Tên hiển thị của bài, nghệ sĩ, tag, để người xem kết quả gợi ý. Mô hình không đọc |
| `cold_tracks.tsv` | Danh sách bài cold-item có trong KG nhưng không có trong `.link` |
| `cold_eval_pairs.tsv` | Cặp valid/test trên bài cold-item, để đo cold-item riêng vì RecBole không đọc chúng |
| `lastfm1k_full.inter` | Toàn bộ cặp, không chia tập, để huấn luyện lại mô hình cuối (D24) |
| `lastfm1k_full.kg`, `lastfm1k_full.link` | KG và bảng nối tương ứng cho bản full |
| `reports/stage7_export.json` | Số liệu từng file xuất và kết quả các kiểm tra tự động bên dưới |

## Định dạng file

- `.inter` (ngăn cách bằng tab, có tiêu đề RecBole):
  - `user_id:token`: mã người dùng gốc, ví dụ `user_000639`.
  - `item_id:token`: `t_<track_id>`.
  - `rating:float`: tổng số lần nghe. **Chỉ để phân tích** (D2): mọi cặp đều là positive, không được dùng làm nhãn hay ngưỡng, và có chứa cả lần nghe sau mốc chia nên không dùng làm đặc trưng huấn luyện.
  - `timestamp:float`: thời điểm nghe **lần đầu** (giây Unix).
- `.kg`: `head_id:token  relation_id:token  tail_id:token`.
- `.link`: `item_id:token  entity_id:token` (cùng token).

`cold_eval_pairs.tsv` (user_id, item_id, timestamp, part) là 71.495 cặp valid/test trên bài cold-item. Chúng **không** nằm trong `.valid/.test.inter` (nếu nằm, RecBole sẽ thêm item chưa từng được huấn luyện vào bảng xếp hạng). Chỉ các bài thuộc danh sách cold-item của giai đoạn 4 (`is_cold`, nghệ sĩ đã biết và ≥ 3 người dùng eval) mới được ghi; cặp trên bài ngoài catalog nhưng không đủ điều kiện đó, và cặp của nghệ sĩ lạ hoàn toàn, không xuất ra file nào. Cách đánh giá cold-item là việc để dành cho phiên mô hình (E).

## Các bước

1. Ghi `.train/.valid/.test.inter` của bản eval và `lastfm1k_full.inter` của bản full từ các file parquet của giai đoạn 3. Mỗi dòng sắp theo `user_id` rồi `timestamp`; `item_id` = `t_` + `track_id`; `rating` = `plays` (chỉ để phân tích).
2. Ghi `cold_eval_pairs.tsv` (mục trên).
3. Đọc lại chính các file vừa ghi và chạy các kiểm tra bên dưới. Kiểm tra dùng hai mốc `t1`, `t2` đọc từ `data/interim/stage3_split.json`.
4. Ghi `reports/stage7_export.json`: số dòng từng file, số bộ ba KG và số quan hệ, số bài nối `.link`, số bài/người dùng trong train, danh sách vấn đề (`problems`).

Giai đoạn 7 không sửa `.kg`, `.link` mà chỉ đọc để kiểm tra. Thiếu file đầu vào của giai đoạn 3 hoặc 6 thì script dừng và nhắc chạy lại các giai đoạn đó.

## Kiểm tra tự động

Script thoát lỗi (mã 1) nếu một điều kiện sau bị vi phạm:

1. Cặp (người dùng, bài) không xuất hiện ở hai tập khác nhau.
2. Train toàn trước `t1`, valid trong `[t1, t2)`, test từ `t2`.
3. Người dùng và bài trong valid/test đều đã có ở train.
4. K-core vẫn đúng trên train (mỗi người dùng ≥ 20 bài, mỗi bài ≥ 10 người dùng).
5. Mọi item trong `.inter` (train, valid và test của bản eval; toàn bộ của bản full) đều có trong `.link`, và mọi item được liên kết đều có ít nhất một bộ ba với vai trò đầu (`head`) trong `.kg`. Kiểm tra này chạy cho cả hai bản.
6. `.kg` không trùng bộ ba, không có cạnh ngược `performed_by`, không có người dùng là thực thể.

## Việc cần người làm

Chạy script và đảm bảo in ra `all consistency checks passed`.
