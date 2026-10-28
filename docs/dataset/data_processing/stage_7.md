# Giai đoạn 7 — Xuất file RecBole và kiểm tra toàn bộ

- Script: `scripts/07_export_recbole.py` (code: `src/rec_sys_kg/stage7_export.py`)
- Đầu vào: giai đoạn 3 (tương tác), giai đoạn 6 (`.kg`, `.link`)
- Đầu ra: `data/processed/lastfm1k/` và `data/processed/lastfm1k_full/`; báo cáo `reports/stage7_export.json`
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

Định dạng `.inter` (ngăn cách bằng tab, có tiêu đề RecBole):

| Cột | Ý nghĩa |
|---|---|
| `user_id:token` | mã người dùng gốc, ví dụ `user_000639` |
| `item_id:token` | `t_<track_id>` |
| `rating:float` | tổng số lần nghe. **Chỉ để phân tích** (D2): mọi cặp đều là positive, không được dùng làm nhãn hay ngưỡng, và có chứa cả lần nghe sau mốc chia nên không dùng làm đặc trưng huấn luyện |
| `timestamp:float` | thời điểm nghe **lần đầu** (giây Unix) |

`.kg`: `head_id:token  relation_id:token  tail_id:token`. `.link`: `item_id:token  entity_id:token` (cùng token).

`cold_eval_pairs.tsv` (user_id, item_id, timestamp, part) là 71.495 cặp valid/test trên bài cold-item. Chúng **không** nằm trong `.valid/.test.inter` (nếu nằm, RecBole sẽ thêm item chưa từng được huấn luyện vào bảng xếp hạng). Cách đánh giá cold-item là việc để dành cho phiên mô hình (E).

## Kiểm tra tự động

Script thoát lỗi (mã 1) nếu một điều kiện sau bị vi phạm:

1. Cặp (người dùng, bài) không xuất hiện ở hai tập khác nhau.
2. Train toàn trước `t1`, valid trong `[t1, t2)`, test từ `t2`.
3. Người dùng và bài trong valid/test đều đã có ở train.
4. K-core vẫn đúng trên train (mỗi người dùng ≥ 20 bài, mỗi bài ≥ 10 người dùng).
5. Mọi item trong `.inter` đều có trong `.link`, và mọi item được liên kết đều có ít nhất một bộ ba trong `.kg`.
6. `.kg` không trùng bộ ba, không có cạnh ngược `performed_by`, không có người dùng là thực thể.

## Việc cần người làm

Chạy script và đảm bảo in ra `all consistency checks passed`.
