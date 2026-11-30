# Cold-start: cold-item và cold-user

Tài liệu này ghi hai protocol cold-start đang có trong repo. Cold-item có kết quả LightKG và baseline; cold-user hiện có user-disjoint baseline, chưa có kết quả LightKG.

## 1. Cold-item

### Định nghĩa và kết quả hiện có

Cold-item là track không thuộc catalog huấn luyện nhưng nghệ sĩ đã có trong KG. Danh sách candidate cold hiện có 36.222 track. Cách đo `eval_cold.py` xếp hạng trong nhóm cold; trên test LightKG đạt NDCG@10 0,0113, còn heuristic `user_artist_affinity` đạt 0,0285. LightKG hơn random nhưng heuristic nghệ sĩ mạnh hơn.

### Hai câu hỏi khác nhau

- `eval_cold_hybrid.py` xếp hạng **chỉ các track cold**; trộn sở thích user-artist, artist similarity, popularity và LightKG. Dùng nó để chọn cold track nào nên đứng trước track cold khác.
- `eval_joint.py` xếp hạng **warm và cold chung**; dùng nó để xem cold boost có đưa thêm track cold vào top-K toàn hệ thống hay làm giảm chất lượng tổng thể không.

Chọn tham số bằng valid. Chạy test sau khi đã chốt. Cold candidate pool theo D12 được xác định từ giai đoạn đánh giá (ít nhất hai user nghe sau t1), nên ghi rõ đây là hạn chế của phép đo.

## 2. Cold-user

### Bài toán

Trong dataset hiện tại, user thuộc tập eval đã có lịch sử train do K-core yêu cầu tối thiểu 20 item. Vì thế kết quả LightKG chuẩn không đánh giá user mới. Mô hình hiện không có embedding cá nhân hóa cho một user chưa từng xuất hiện trong quá trình train.

### Protocol baseline user-disjoint

`src/rec_sys_kg/lightkg/eval_cold_user.py` mô phỏng user mới theo cách sau:

1. Chọn ngẫu nhiên cố định 20% user trong tập train làm holdout (`seed=2026`). Không dùng tương tác của họ để đếm popularity hoặc tạo catalog fold.
2. Catalog candidate chỉ gồm item có tương tác từ các user còn lại trong train.
3. Giữ valid/test của user holdout làm target, chỉ tính target item có trong catalog fold. Hiện coverage là 100% trên dữ liệu chạy.
4. Với K=0, không có hồ sơ user: dùng Pop từ train của các user còn lại.
5. Với K=5/10/20, lộ đúng K track đầu tiên của user có mặt trong fold catalog; xếp hạng track catalog theo số track trong profile cùng nghệ sĩ. Ở test, profile được lấy từ lịch sử trước thời điểm test. Đây là heuristic, không phải LightKG.

Chạy validation:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split valid
```

Sau khi chọn kịch bản profile bằng valid, chạy test một lần. Ví dụ valid gợi ý K=20:

```bash
python -m rec_sys_kg.lightkg.eval_cold_user --split test --profile-sizes 20
```

### Kết quả của fold hiện tại

Holdout 20% = 177 user, seed 2026; mỗi kết quả là trung bình 5 lần phá hòa. Candidate catalog có 64.662 item.

| Split | Phương pháp | User có target | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---:|---:|---:|---:|---:|
| Valid | Pop, K=0 | 142 | 0,0234 | 0,0014 | 0,0203 | 0,0019 |
| Valid | Artist affinity, K=5 | 142 | 0,0217 | 0,0011 | 0,0206 | 0,0021 |
| Valid | Artist affinity, K=10 | 142 | 0,0216 | 0,0013 | 0,0212 | 0,0022 |
| **Valid** | **Artist affinity, K=20** | **142** | **0,0295** | **0,0015** | **0,0277** | **0,0025** |
| Test | Pop, K=0 | 135 | **0,0145** | 0,0007 | **0,0123** | 0,0010 |
| Test | Artist affinity, K=20 (chọn theo valid) | 135 | 0,0102 | **0,0033** | 0,0112 | **0,0051** |

### Diễn giải và giới hạn

- Với K=0, Pop là fallback rõ ràng vì không có tín hiệu cá nhân hóa.
- K=20 artist affinity tăng Recall trên test (0,0033 so với 0,0007), nhưng giảm NDCG@10 (0,0102 so với 0,0145). Nó tìm thấy nhiều positive hơn nhưng xếp chúng thấp hơn; không thể nói heuristic này tốt hơn Pop trên mọi chỉ số.
- K=5/10 không cải thiện NDCG@10 validation so với Pop. Chỉ K=20 được chọn để báo cáo test, dựa trên valid.
- Phép đo là một random holdout fold, chưa lặp nhiều seed user split; kết luận có độ bất định cao.
- Đây chỉ là heuristic dựa trên nghệ sĩ, **không phải** đánh giá cold-user của LightKG. Để đo LightKG inductive cần train lại bỏ hẳn user holdout, sau đó định nghĩa cách tạo user vector từ K track profile (ví dụ trung bình embedding các item profile) và đánh giá trên cùng protocol. Checkpoint base hiện tại không dùng được vì đã train trên các user holdout.

## 3. Khuyến nghị triển khai hiện tại

- User mới chưa có profile: Pop toàn cục.
- Sau khi user cung cấp lịch sử: có thể thử artist affinity như một tín hiệu phụ; trên fold này nó tăng recall nhưng chưa tăng NDCG test.
- Không tuyên bố LightKG đã giải quyết cold-user cho tới khi có fold-specific checkpoint và đánh giá inductive.

