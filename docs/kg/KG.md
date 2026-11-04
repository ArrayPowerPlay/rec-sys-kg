# Knowledge graph (KG) của lastfm1k

Tài liệu này mô tả đồ thị tri thức **sau khi giai đoạn 6 dựng xong** (`data/processed/lastfm1k/lastfm1k.kg` và `data/processed/lastfm1k_full/lastfm1k_full.kg`). Cách dựng từng bước xem [`stage_6.md`](../dataset/data_processing/stage_6.md).

![Sơ đồ KG của lastfm1k](KG.svg)

> Số liệu thật (số nút, số cạnh) chỉ có sau khi crawl xong (giai đoạn 5) và chạy giai đoạn 6; lúc đó xem `reports/stage6_kg.json`. Các ngưỡng lọc đã chốt ở D31; `reports/stage6_kg.json` cần chạy lại để có số liệu theo ngưỡng mới. Cấu trúc (loại nút, loại quan hệ) thì đã chốt (D20).

## 3 loại nút

| Mã | Là gì | Số phía sau mã | Nguồn |
|---|---|---|---|
| `t_<track_id>` | Bài hát (catalog + cold-item) | `track_id` của giai đoạn 1; **giống hệt** `item_id` trong `.inter` | Giai đoạn 1 |
| `a_<artist_id>` | Nghệ sĩ chính của các bài trên | `artist_id` của giai đoạn 1 | Giai đoạn 1 |
| `g_<tag_id>` | Tag (thể loại, phong cách), đã gộp cách viết (`hip hop` = `hip-hop`) | số thứ tự do giai đoạn 6 đánh, dùng chung cho hai bản | Last.fm |

**Người dùng không phải nút KG.** Việc ai nghe bài nào nằm trong file `.inter`; LightKG nối `.inter` với KG qua `.link` (`t_1523 → t_1523`).

## 4 loại quan hệ

Tất cả đi từ đầu (head) tới đuôi (tail), chỉ **một chiều** trong `.kg`. LightKG tự thêm chiều ngược.

| Quan hệ | Từ → tới | Nghĩa | Nguồn | Ghi chú |
|---|---|---|---|---|
| `performed_by` | bài → nghệ sĩ | Bài do nghệ sĩ này trình bày | Giai đoạn 1 | Mỗi bài đúng một cạnh |
| `artist_tag_common` | nghệ sĩ → tag | Nghệ sĩ mang tag **phổ biến** | `artist.getTopTags` | Tag có tỉ lệ bậc ≥ `--common-degree-frac` |
| `artist_tag_specific` | nghệ sĩ → tag | Nghệ sĩ mang tag **hiếm, đặc trưng** | `artist.getTopTags` | Tỉ lệ bậc < `--common-degree-frac` |
| `similar_to` | nghệ sĩ → nghệ sĩ | Hai nghệ sĩ giống nhau | `artist.getSimilar` | Top-k mỗi nghệ sĩ, cả hai đầu phải có trong KG |

Bài hát **không có cạnh tag riêng**: Last.fm chỉ có tag cho khoảng 1–2% bài, nên bài nhận thông tin tag qua nghệ sĩ của nó (xem `stage_6.md`, quyết định ngày 2026-10-29).

Vì sao tách `common` và `specific` thành hai quan hệ: LightKG chỉ học **một hệ số cho mỗi loại quan hệ** và bỏ qua trọng số từng cạnh, nên cách duy nhất để mô hình coi tag phổ biến và tag hiếm khác nhau là cho chúng hai tên quan hệ khác nhau (D18).

## Quy tắc chọn cạnh (tóm tắt)

- **Tag**: bỏ tag cá nhân (`seen live`, `my …`, `5 stars`); chỉ giữ tag có `count` ≥ 10; mỗi nghệ sĩ giữ tối đa 5 tag mạnh nhất; bỏ tag chỉ gắn 1 nghệ sĩ và tag gắn quá 10% số nghệ sĩ (tránh "nút trung tâm" gây nhiễu cho mô hình kiểu LightGCN, D14).
- **`similar_to`**: chỉ giữ cặp có `match` ≥ 0,2 và cả hai nghệ sĩ có trong KG; mỗi nghệ sĩ giữ tối đa 5 láng giềng; nghệ sĩ được quá nhiều nghệ sĩ khác "giống" (hơn 10% tổng số nghệ sĩ) bị bỏ hết cạnh trỏ vào.
- Mọi bài nằm trong KG nhờ cạnh `performed_by`; thông tin tag và độ tương tự của bài đến từ nghệ sĩ.

## Hai bản KG

| Bản | Thư mục | Bài trong KG | Bài có trong `.link` |
|---|---|---|---|
| eval | `data/processed/lastfm1k/` | catalog `T` + cold-item | chỉ catalog `T` |
| full | `data/processed/lastfm1k_full/` | catalog `F` + cold-item | chỉ catalog `F` |

**Cold-item** là bài có cạnh trong KG nhưng không có trong `.link` và không có trong `.inter` lúc huấn luyện; chúng được liệt kê trong `cold_tracks.tsv`. Nhờ KG, mô hình có thể gợi ý chúng qua nghệ sĩ và tag chung với bài đã biết.

## Ví dụ vài dòng `.kg`

```
t_1523   performed_by          a_87    bài 1523 do nghệ sĩ 87 trình bày
a_87     artist_tag_common     g_42    nghệ sĩ 87 mang tag 42 (tag phổ biến)
a_87     artist_tag_specific   g_913   nghệ sĩ 87 mang tag 913 (tag hiếm hơn)
a_87     similar_to            a_204   nghệ sĩ 87 giống nghệ sĩ 204
```

Các con số chỉ để minh họa. Muốn biết mã ứng với tên gì, tra `entities.tsv` cùng thư mục.

## Những thứ cố ý KHÔNG có

`track_tag_*` (D30), `co_listened` (D7), `in_album` và `in_scene` (D20), `artist_type` (D13), `duration` (D8), và nút người dùng. Nếu thêm sau, crawl đã có cache nên chi phí thấp (D20).

## Tạo lại hình

`docs/kg/KG.svg` là file vẽ tay. Khi đổi quan hệ trong `scripts/06_build_kg.py`, sửa cả hình và bảng trên.
