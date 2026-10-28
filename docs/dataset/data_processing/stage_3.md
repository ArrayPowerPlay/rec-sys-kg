# Giai đoạn 3 - Chia train/valid/test theo thời gian và lọc K-core

- Script: `scripts/03_split_kcore.py`
- Đầu vào: `data/interim/stage2_pairs.parquet`
- Tùy chọn: `--min-user-tracks` (mặc định 20), `--min-track-users` (mặc định 10)
- Thời gian chạy: vài giây. Quyết định liên quan: D4, D11, B1, D12, D24.

## Một số từ dùng trong tài liệu này

- **Cặp**: Một dòng `(người dùng, bài hát)` kèm thời điểm người đó nghe bài đó **lần đầu**. Ví dụ: "An nghe bài X lần đầu lúc 10/2008" là một cặp. Nghe lại bài đó không tạo cặp mới (D3).
- **Catalog**: Danh sách các bài hát mà mô hình biết và có thể gợi ý. Ở đây là các bài còn lại sau khi lọc K-core trên tập train.
- **K-core**: Lọc lặp đi lặp lại để bỏ người dùng nghe quá ít bài và bỏ bài quá ít người nghe. Loại bỏ bên này có thể làm bên kia tụt dưới ngưỡng, nên phải lặp đến khi không còn gì bị loại.
- **Cold-item**: Bài **không thuộc catalog** nhưng **nghệ sĩ của nó đã có trong catalog**.

## File đầu ra

Trong `data/interim/`:

| File | Nội dung | Dùng để làm gì |
|---|---|---|
| `stage3_split.json` | Hai mốc thời gian `t1`, `t2` (giây Unix và ngày) | Giai đoạn 4 và 7 đọc lại để biết "sau `t1`" và kiểm tra train/valid/test đúng mốc |
| `stage3_eval_train.parquet` | Cặp train của bản eval sau K-core (`user_id, track_id, artist_id, first_ts, plays`) | Thành `.train.inter` ở giai đoạn 7. Giai đoạn 4 lấy catalog `T` từ đây |
| `stage3_eval_valid.parquet`, `stage3_eval_test.parquet` | Cặp valid và test của bản eval, chỉ gồm bài thuộc catalog `T` | Thành `.valid.inter` và `.test.inter`, dùng để chọn mô hình và đo chất lượng |
| `stage3_eval_new_pairs.parquet` | Cặp valid/test có bài **ngoài** catalog `T`, thêm cột `part` (valid hay test) và `artist_known` (nghệ sĩ có trong catalog không) | Giai đoạn 4 lấy cold-item từ đây để crawl. Giai đoạn 7 xuất phần `artist_known = true` thành `cold_eval_pairs.tsv` |
| `stage3_full_inter.parquet` | Toàn bộ cặp của bản full sau K-core, không chia tập | Thành `lastfm1k_full.inter`, dùng huấn luyện lại mô hình cuối (D24). Giai đoạn 4 lấy catalog `F` từ đây |

Trong `reports/`: `stage3_split.json` chứa số liệu tổng hợp (số cặp, người dùng, bài sau mỗi bước), để kiểm tra nhanh.

## Mục đích

Tạo hai bộ dữ liệu:

- Bản **eval**: Chọn mô hình và đo chất lượng.
- Bản **full**: Huấn luyện lại, dùng cho mô hình cuối (D24).

**Không rò rỉ**: Mọi con số dùng để lọc (K-core) chỉ lấy từ train, không nhìn vào valid/test.

## Các bước

1. **Chia theo thời gian** (D4). Lấy tất cả cặp, sắp theo thời điểm nghe lần đầu (`first_ts`). Mốc `t1` là phân vị 80%, mốc `t2` là phân vị 90%. Kết quả: `t1 = 2008-10-06`, `t2 = 2009-01-29`.
   - Nghe trước `t1` → train.
   - Nghe từ `t1` đến trước `t2` → valid.
   - Nghe từ `t2` trở đi → test.
   - Mỗi cặp nằm trong đúng một tập.
   - Số cặp trước khi lọc K-core: train 3.680.110, valid 460.014, test 460.014.
2. **Bản eval: lọc K-core, chỉ trên train** (D11, B1). Lặp đến khi ổn định (4 vòng). Điều kiện giữ lại:
   - Người dùng phải nghe **ít nhất 20 bài khác nhau**.
   - Bài phải có **ít nhất 10 người dùng** nghe.
   - Kết quả (catalog train, gọi là `T`): 64.662 bài, 4.972 nghệ sĩ, 884 người dùng, mật độ 2,9%.
3. **Lọc valid/test của bản eval.** Chỉ giữ cặp thỏa **cả hai** điều kiện: người dùng còn lại sau K-core, và bài nằm trong catalog `T`.
   - Người dùng không có cặp valid/test vẫn ở lại train (D4).
   - Kết quả: valid 140.650 cặp (669 người dùng), test 104.005 cặp (698 người dùng). Có 616 người dùng có đủ train, valid và test.
4. **Các cặp bị loại ở bước 3 không bị vứt đi mà được lưu lại.** Mỗi cặp có bài không thuộc catalog `T` được ghi vào file `stage3_eval_new_pairs.parquet`, kèm cột `artist_known` (nghệ sĩ của bài đó có trong catalog không).
   - `artist_known = true` → **cold-item**: 206.349 cặp. Ta sẽ crawl KG cho các bài này và dùng chúng ở giai đoạn 4 và phiên mô hình.
   - `artist_known = false` → nghệ sĩ lạ hoàn toàn: 295.959 cặp. Nhóm này **bị loại hẳn** (D12), nhưng con số được báo cáo ở đây.
   - Hai nhóm cộng lại chiếm 67,2% số cặp valid/test của người dùng eval, tức là phần lớn dữ liệu đánh giá nằm ngoài catalog.
5. **Bản full** (D24). Cùng ngưỡng (≥ 20 bài, ≥ 10 người dùng) nhưng tính trên **toàn bộ cặp**, không chia tập (3 vòng).
   - Kết quả: 2.165.206 cặp, 980 người dùng, 80.901 bài, 6.326 nghệ sĩ, mật độ 2,7%.
   - Chỉ có một file.

## Lưu ý: valid/test chỉ đo trên bài đã biết

Do bước 3 và 4, `.valid.inter` và `.test.inter` của bản eval **chỉ chứa bài thuộc catalog `T`**, tức là bài mô hình đã thấy trong train. Hệ quả:

- **Không có valid/test trên cold-item.** Các cặp cold-item (206.349 cặp) nằm riêng trong `stage3_eval_new_pairs.parquet`, sau này tách thành `cold_eval_pairs.tsv` (giai đoạn 7). RecBole không đọc file này nên Recall@K, NDCG@K, MRR do RecBole báo **không đo cold-item**.
- **Nghệ sĩ lạ hoàn toàn (295.959 cặp) không được đo ở đâu cả.**
- Hai nhóm ngoài catalog chiếm 67,2% số cặp valid/test, nên điểm RecBole chỉ phản ánh khoảng một phần ba dữ liệu nghe thực tế. Điểm này **lạc quan hơn** tình huống web thật, và không dùng nó để kết luận mô hình gợi ý tốt cho bài mới.
- Lý do cold-item không nằm trong `.valid/.test.inter`: nếu nằm, RecBole sẽ thêm bài chưa từng được huấn luyện vào bảng xếp hạng (xem giai đoạn 7).
- Cách đo cold-item (ứng viên là gì, tính điểm ra sao) **chưa được chốt**, là việc của phiên mô hình (DECISION_LOG, mục E).

## Việc cần người làm

Không có.
