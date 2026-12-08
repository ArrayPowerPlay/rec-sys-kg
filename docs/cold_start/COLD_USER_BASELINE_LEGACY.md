# Cold-user: baseline lịch sử (protocol P1, trước khi có LightKG fold-in)

**Đây là bản ghi lịch sử, không phải nguồn số liệu hiện hành.** Phần cold-item cũ của file này
đã chuyển hẳn sang `docs/cold_start/COLD_ITEM_GUIDE.md` (không trùng nội dung). Phần cold-user
dưới đây là lượt đo **baseline-chỉ đầu tiên** (Pop/artist affinity, không có LightKG), dùng
protocol loại ứng viên P1 (chỉ loại đúng K track hồ sơ khỏi candidate). Từ 2026-12-08, nguồn số
liệu cold-user hiện hành là **LightKG fold-in, protocol P2** (loại toàn bộ lịch sử holdout trước
thời điểm target) — xem `docs/cold_start/COLD_USER_GUIDE.md` mục 10 và bảng cô đọng ở
`docs/results/EXPERIMENT_RESULTS.md` mục 4. Hai protocol **không so trực tiếp được** dù cùng
177 user holdout, cùng `split_seed=2026` (ví dụ Pop K=0 test: 0,0145 ở P1 dưới đây so với 0,0336
ở P2) — chỉ đổi protocol loại ứng viên, không đổi gì khác. File này giữ lại để tham khảo lịch sử
và vì một số tài liệu khác còn trỏ tới số liệu P1 làm đối chiếu.

## 1. Bài toán

Trong dataset hiện tại, user thuộc tập eval đã có lịch sử train do K-core yêu cầu tối thiểu 20
item. Vì thế kết quả LightKG chuẩn không đánh giá user mới. Mô hình hiện không có embedding cá
nhân hóa cho một user chưa từng xuất hiện trong quá trình train.

## 2. Protocol baseline user-disjoint (P1)

`src/rec_sys_kg/lightkg/eval_cold_user.py` mô phỏng user mới theo cách sau:

1. Chọn ngẫu nhiên cố định 20% user trong tập train làm holdout (`seed=2026`). Không dùng tương
   tác của họ để đếm popularity hoặc tạo catalog fold.
2. Catalog candidate chỉ gồm item có tương tác từ các user còn lại trong train.
3. Giữ valid/test của user holdout làm target, chỉ tính target item có trong catalog fold. Hiện
   coverage là 100% trên dữ liệu chạy.
4. Với K=0, không có hồ sơ user: dùng Pop từ train của các user còn lại.
5. Với K=5/10/20, lộ đúng K track đầu tiên của user có mặt trong fold catalog; xếp hạng track
   catalog theo số track trong profile cùng nghệ sĩ. Ở test, profile được lấy từ lịch sử trước
   thời điểm test. Đây là heuristic, không phải LightKG — **chỉ loại đúng K track hồ sơ khỏi
   candidate** (protocol P1), khác P2 ở `eval_cold_user_lightkg.py`.

Chạy validation:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split valid
```

Sau khi chọn kịch bản profile bằng valid, chạy test một lần. Ví dụ valid gợi ý K=20:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split test --profile-sizes 20
```

## 3. Kết quả của fold hiện tại (P1, baseline-chỉ)

Holdout 20% = 177 user, seed 2026; mỗi kết quả là trung bình 5 lần phá hòa. Candidate catalog có
64.662 item.

| Split | Phương pháp | User có target | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---:|---:|---:|---:|---:|
| Valid | Pop, K=0 | 142 | 0,0234 | 0,0014 | 0,0203 | 0,0019 |
| Valid | Artist affinity, K=5 | 142 | 0,0217 | 0,0011 | 0,0206 | 0,0021 |
| Valid | Artist affinity, K=10 | 142 | 0,0216 | 0,0013 | 0,0212 | 0,0022 |
| **Valid** | **Artist affinity, K=20** | **142** | **0,0295** | **0,0015** | **0,0277** | **0,0025** |
| Test | Pop, K=0 | 135 | **0,0145** | 0,0007 | **0,0123** | 0,0010 |
| Test | Artist affinity, K=20 (chọn theo valid) | 135 | 0,0102 | **0,0033** | 0,0112 | **0,0051** |

## 4. Diễn giải và giới hạn

- Với K=0, Pop là fallback rõ ràng vì không có tín hiệu cá nhân hóa.
- K=20 artist affinity tăng Recall trên test (0,0033 so với 0,0007), nhưng giảm NDCG@10 (0,0102
  so với 0,0145). Nó tìm thấy nhiều positive hơn nhưng xếp chúng thấp hơn; không thể nói heuristic
  này tốt hơn Pop trên mọi chỉ số.
- K=5/10 không cải thiện NDCG@10 validation so với Pop. Chỉ K=20 được chọn để báo cáo test, dựa
  trên valid.
- Phép đo là một random holdout fold, chưa lặp nhiều seed user split; kết luận có độ bất định
  cao.
- Đây chỉ là heuristic dựa trên nghệ sĩ, **không phải** đánh giá cold-user của LightKG. Việc này
  đã được làm sau đó (2026-12-07/08, protocol P2): train lại bỏ hẳn user holdout, tạo user vector
  từ K track profile bằng BPR fold-in, đánh giá trên cùng cohort, nay đã có đủ 3 seed — xem
  `docs/cold_start/COLD_USER_GUIDE.md` mục 10 và `docs/results/EXPERIMENT_RESULTS.md` mục 4 cho
  số liệu hiện hành.

## 5. Khuyến nghị triển khai (đã lỗi thời, xem bản hiện hành)

Khuyến nghị dưới đây dựa trên P1, chỉ còn giá trị lịch sử. Số liệu hiện hành (3-seed LightKG
fold-in, P2) ở `docs/cold_start/COLD_USER_GUIDE.md` mục 10 và `docs/results/EXPERIMENT_RESULTS.md`
mục 4; chính sách đề xuất ở mục 8 của `COLD_USER_GUIDE.md` được viết trước khi có kết quả fold-in
nên mục 8.2 còn ghi "chưa đo" — đọc mục 10 để có kết luận mới nhất trước khi dùng mục 8.

- User mới chưa có profile: Pop toàn cục.
- Sau khi user cung cấp lịch sử: artist affinity (K=20) hơn Pop ở Recall nhưng không rõ ràng ở
  NDCG@10 trên test — **không kết luận artist affinity tốt hơn Pop** từ lượt đo P1 này.
