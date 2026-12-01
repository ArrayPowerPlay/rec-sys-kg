# Cold-user: cách hoạt động, cách đánh giá và cách xử lý
 
Tài liệu này mô tả chi tiết bài toán người dùng mới (cold-user) trong repo `rec-sys-kg`: vì sao khó, đang đo như thế nào, kết quả hiện có nói được gì và không nói được gì, chính sách đề xuất cho sản phẩm, và phần còn thiếu (LightKG inductive).
 
---
 
## 1. Tóm tắt nhanh
 
| Câu hỏi | Trả lời hiện tại |
|---|---|
| LightKG có xử lý được user hoàn toàn mới không? | **Không** ở dạng hiện tại. Mỗi user có một embedding học riêng trong train; user mới không có embedding. |
| Có số liệu cho cold-user chưa? | Có, nhưng **chỉ cho baseline** (Pop và artist affinity) trên một fold user-disjoint. **Chưa có LightKG.** |
| Baseline nào tốt hơn? | **Chưa đủ bằng chứng.** Kết quả trái chiều: artist affinity K=20 hơn Pop trên valid nhưng kém Pop (NDCG@10) trên test, và chưa có kiểm định nào về độ bất định. |
| Nên làm gì khi user chưa có lịch sử? | Gợi ý Pop (bài được nhiều người nghe nhất). Đây là nhánh duy nhất có cơ sở rõ ràng. |
| Hỏi user chọn nghệ sĩ/thể loại có ích không? | Hợp lý về thiết kế, **chưa được đo** bằng dữ liệu thật. |
 
---
 
## 2. Vì sao cold-user khó trong repo này
 
### 2.1 Mô hình là transductive
 
LightKG và LightGCN học một vector (embedding) riêng cho từng user, từ các tương tác của user đó trong train. Điểm của cặp (user, item) là tích vô hướng giữa vector user và vector item sau lan truyền. Một user chưa từng xuất hiện trong train thì không có vector → mô hình không có gì để chấm điểm.
 
### 2.2 Dữ liệu hiện tại không có user mới để đo
 
Pipeline áp dụng K-core: mỗi user trong train phải có **ít nhất 20 track**. Hệ quả:
 
- Mọi user trong tập eval đều có lịch sử train → đánh giá warm chuẩn không đo được cold-user.
- Muốn đo phải **tự tạo** tình huống user mới (giữ riêng một nhóm user khỏi train).
### 2.3 Cold-user khác cold-item
 
| | Cold-item | Cold-user |
|---|---|---|
| Đối tượng mới | Bài hát chưa có trong catalog train | Người nghe chưa có trong train |
| Còn tín hiệu gì? | Nghệ sĩ của bài (cạnh `performed_by` trong KG) | Chỉ những gì user cung cấp (hồ sơ ngắn, câu trả lời onboarding) |
| Trạng thái | Có bảng đo và baseline mạnh | Chỉ có baseline user-disjoint |
 
---
 
## 3. Ba tình huống "người dùng mới"
 
Số lượt nghe $K$ mà hệ thống biết về user quyết định cách xử lý:
 
| Tình huống | Hệ thống biết gì | Cách xử lý | Trạng thái bằng chứng |
|---|---|---|---|
| **A. Chưa có gì** ($K=0$) hoặc bỏ qua câu hỏi | Không có tín hiệu cá nhân | Pop toàn cục | **[Đã có]** đo bằng Pop |
| **B. Có vài lượt nghe** ($K=5,10,20$) | Một vài bài đầu tiên | Hồ sơ nghệ sĩ → gợi ý bài cùng nghệ sĩ | **[Đã có]** đo, kết quả chưa nhất quán |
| **C. Trả lời câu hỏi onboarding** | Vài nghệ sĩ/thể loại user tự chọn | Dựng hồ sơ từ lựa chọn, mở rộng qua KG, trộn Pop | **[Đề xuất]** chưa đo |
 
Lưu ý: tình huống C **không giống** tình huống B. Trong B, hồ sơ lấy từ lịch sử nghe thật; trong C, hồ sơ là sở thích user tự nhận, thường khác lịch sử nghe. Vì vậy số liệu B chỉ là xấp xỉ gần nhất cho C, và có thể lệch theo cả hai chiều.
 
---
 
## 4. Giao thức đánh giá user-disjoint **[Đã có]**
 
Script: `src/rec_sys_kg/lightkg/eval_cold_user.py`.
 
### 4.1 Các bước
 
1. **Chọn user holdout.** Lấy ngẫu nhiên cố định 20% user trong tập train với `seed=2026`. Trên dữ liệu hiện tại là **177 user**. Họ đóng vai "người dùng mới".
2. **Loại họ khỏi mọi thống kê.** Không dùng tương tác của họ để đếm độ phổ biến (Pop) hay tạo catalog của fold.
3. **Dựng catalog của fold** chỉ từ các user còn lại. Hiện catalog có **64.662 item** (bằng catalog đầy đủ; không item nào bị loại).
4. **Lấy target.** Target của mỗi user holdout là các bài họ nghe lần đầu trong `valid.inter` (hoặc `test.inter`). Chỉ giữ target nằm trong catalog fold; hiện **coverage = 100%** (29.752/29.752 cặp valid, 20.335/20.335 cặp test). **Phạm vi con số này:** chỉ tính các cặp warm trong `valid/test.inter`. Positive cold-item nằm riêng trong `cold_eval_pairs.tsv` không được tính, nên đây là cold-user với catalog warm, không phải cold-user và cold-item cùng lúc.
5. **Tạo hồ sơ (profile).** Với $K \in \{5, 10, 20\}$, lộ đúng $K$ track đầu tiên của user có mặt trong catalog fold. Với $K=0$ không có hồ sơ.
6. **Xếp hạng** toàn bộ catalog theo phương pháp đang đo, loại các bài thuộc hồ sơ (và lịch sử trước đó) khỏi danh sách.
7. **Tính metric** Recall@K, NDCG@K, MRR@K (K = 10, 20) theo kiểu full-ranking, trung bình trên các user có ít nhất một target.
8. **Phá hòa ngẫu nhiên:** các bài hòa điểm được xếp ngẫu nhiên; mỗi số báo cáo là **trung bình của 5 lần phá hòa**.
### 4.2 Số user thực sự được chấm
 
177 user holdout nhưng không phải ai cũng có target:
 
| Split | User có target |
|---|---:|
| Valid | 142 |
| Test | 135 |
 
Tập đo rất nhỏ → kết quả nhiễu (xem mục 7).
 
### 4.3 Quy tắc chọn cấu hình (chống rò rỉ)
 
- Chọn $K$ tốt nhất **chỉ bằng NDCG@10 trên valid**.
- Chạy test **một lần** với cấu hình đã chọn. Cấu hình được chọn là $K=20$.
- Không chỉnh gì sau khi nhìn số test.
### 4.4 Chi tiết đã đối chiếu với code **[Đã kiểm tra trong `eval_cold_user.py`]**
 
1. **Loại trừ khỏi danh sách xếp hạng:** chỉ loại đúng các bài trong hồ sơ K (chỉ khi K ≥ 1). Với K=0 (Pop) **không loại gì cả**. Phần lịch sử còn lại của user, và ở test cả các bài positive của valid, **không bị loại**. Điều này nhất quán với tình huống "hệ thống chỉ biết hồ sơ", nhưng khiến số của Pop thấp hơn Pop ở bảng warm (xem mục 6.2).
2. **Hồ sơ lấy từ đâu:** K bài đầu tiên theo `timestamp` (hòa thì theo mã item) trong lịch sử `train` (valid) hoặc `train + valid` (test), chỉ tính bài nằm trong catalog fold. Vì train luôn đứng trước valid theo thời gian, hồ sơ của valid và test **gần như trùng nhau**: đó là K bài **cũ nhất** của user, có thể cách giai đoạn target nhiều tháng đến vài năm.
3. **Phá hòa là ngẫu nhiên thuần.** Điểm affinity là `log1p(count)` cho mọi bài của nghệ sĩ có trong hồ sơ, các bài còn lại bằng 0; phần hòa được phá bằng nhiễu ngẫu nhiên rất nhỏ. **Không dùng độ phổ biến để phá hòa.** Hệ quả: top-K là các bài ngẫu nhiên của vài nghệ sĩ trong hồ sơ, bỏ phí thông tin Pop (xem mục 9).
4. **Tính cùng một đoạn mã đo** với bảng cold-item (`rank_metrics` từ `eval_cold.py`), nên Recall/NDCG/MRR tính cùng công thức.
5. **Cột thời gian:** `read_timed_inter` đọc cột thứ tư làm `timestamp`; header của file `.inter` xác nhận đúng.
6. **Quyết định chưa chốt: có chấp nhận gợi ý lại bài đã nghe không?** Target luôn là bài user nghe **lần đầu**, nên mọi bài họ đã nghe trước đó không bao giờ trúng và chỉ chiếm chỗ trong top-K. Hiện chỉ K bài hồ sơ bị loại. Có hai protocol hợp lệ:
   - **P1 (hiện tại):** chỉ loại hồ sơ K, tức hệ thống "không biết" phần lịch sử còn lại.
   - **P2:** loại toàn bộ lịch sử trước thời điểm target khỏi danh sách đánh giá, dù mô hình chỉ được thấy K bài. Giống đánh giá warm hơn, và số của Pop so được với bảng warm.
   Cần chọn một protocol chính, ghi vào `DECISION_LOG.md`, và có thể báo cáo protocol còn lại như phân tích độ nhạy. Nếu đổi protocol thì phải chạy lại cả valid và test, và lần chạy test hiện có chỉ còn là thăm dò (xem mục 9).
---
 
## 5. Các phương pháp được đo
 
### 5.1 Pop ($K=0$)
 
Mọi user holdout nhận cùng một danh sách: các bài có **nhiều người nghe nhất** trong train của 80% user còn lại.
 
- "Nhiều người nghe" = số cặp (user, track) nghe lần đầu, tức số user khác nhau. Dữ liệu không có số lượt xem.
- Không dùng tương tác của user holdout.
### 5.2 Artist affinity ($K=5,10,20$)
 
Với hồ sơ gồm $K$ bài của user $u$:
 
```
profile_artists(u)   = nghệ sĩ của K bài trong hồ sơ
count(u, a)          = số bài trong hồ sơ thuộc nghệ sĩ a
score(u, track c)    = log1p( count(u, nghệ_sĩ_của(c)) )   # 0 nếu nghệ sĩ không có trong hồ sơ
xếp hạng             = giảm dần theo score; hòa → nhiễu ngẫu nhiên (không dùng Pop)
loại khỏi xếp hạng   = chính K bài trong hồ sơ
```
 
Ý nghĩa: ưu tiên bài thuộc những nghệ sĩ user vừa nghe. Đây là heuristic, **không dùng KG** (không dùng `similar_to` hay tag) và **không dùng LightKG**.
 
### 5.3 Cái gì chưa được đo
 
- LightKG cho user mới (cần checkpoint riêng, mục 8).
- Mở rộng hồ sơ qua nghệ sĩ tương tự hoặc tag chung.
- Trung bình embedding các bài trong hồ sơ.
- Tình huống C (câu hỏi onboarding thật).
---
 
## 6. Kết quả hiện có và cách đọc
 
Fold: 177 user holdout, `seed=2026`, catalog 64.662 item, mỗi số là trung bình 5 lần phá hòa.
 
| Split | Phương pháp | User có target | NDCG@10 | Recall@10 | NDCG@20 | Recall@20 |
|---|---|---:|---:|---:|---:|---:|
| Valid | Pop, K=0 | 142 | 0,0234 | 0,0014 | 0,0203 | 0,0019 |
| Valid | Artist affinity, K=5 | 142 | 0,0217 | 0,0011 | 0,0206 | 0,0021 |
| Valid | Artist affinity, K=10 | 142 | 0,0216 | 0,0013 | 0,0212 | 0,0022 |
| Valid | Artist affinity, K=20 | 142 | **0,0295** | 0,0015 | 0,0277 | 0,0025 |
| Test | Pop, K=0 | 135 | **0,0145** | 0,0007 | 0,0123 | 0,0010 |
| Test | Artist affinity, K=20 (chọn theo valid) | 135 | 0,0102 | **0,0033** | 0,0112 | **0,0051** |
 
### 6.1 Cách đọc đúng
 
1. **Kết quả trái chiều.** Valid: affinity K=20 hơn Pop (0,0295 so với 0,0234). Test: Pop hơn affinity về NDCG@10 (0,0145 so với 0,0102). Chưa có kiểm định nào (bootstrap theo user hoặc nhiều fold) nên **chưa kết luận được đó là nhiễu hay khác biệt thật**. Lưu ý độ lệch qua 5 lần phá hòa chỉ đo ảnh hưởng của cách phá hòa, không phải độ bất định giữa các cách chia user.
2. **Không đơn điệu theo K.** NDCG@10 valid: K=5 → 0,0217, K=10 → 0,0216, K=20 → 0,0295. Nếu hồ sơ dài hơn thật sự giúp thì đường cong phải tăng dần. Bước nhảy ở K=20 có thể là ngẫu nhiên.
3. **Recall rất nhỏ.** Recall@10 trên test là 0,0007 và 0,0033; với 135 user, đó có thể chỉ là một vài lượt trúng. Không đủ cơ sở nói affinity "tìm được nhiều positive hơn" Pop.
4. **K=20 thắng không phải phát hiện.** Thêm lượt nghe vào hồ sơ gần như luôn làm tín hiệu tốt hơn, nên K lớn nhất thắng là điều dự đoán được.
**Kết luận được phép viết:** *Trên một fold gồm 177 user, kết quả của Pop và artist affinity trái chiều giữa valid và test; hiện chưa đủ bằng chứng để kết luận phương pháp nào tốt hơn.* Nhánh $K=0$ dùng Pop là lựa chọn hiển nhiên vì không có tín hiệu cá nhân hóa.
 
### 6.2 Không so trực tiếp với các bảng khác
 
Con số ở đây (NDCG@10 ≈ 0,02) **không so được** với bảng warm (Pop 0,0431 valid) hay bảng cold-item, vì khác tập user, khác catalog và khác cách tính Pop (ở đây tính từ 80% user).
 
---
 
## 7. Giới hạn của phép đo
 
| Giới hạn | Hệ quả |
|---|---|
| Một fold, một seed chia user | Không biết độ bất định giữa các cách chia |
| Chỉ 135–142 user có target | Metric nhiễu; chưa có khoảng tin cậy |
| Hồ sơ lấy từ lịch sử nghe thật | Có thể khác sở thích user tự nhận khi onboarding; chưa biết lệch về phía nào |
| Catalog giữ đủ 64.662 item | Danh sách ứng viên có thể chứa bài mà 80% user kia chưa từng nghe; cần ghi rõ trong báo cáo |
| Pop tính từ 80% user, không loại lịch sử nào khỏi xếp hạng | Thấp hơn Pop của bảng warm (0,0431 valid) một phần vì top-K có thể chứa bài user đã nghe; không so trực tiếp |
| Hồ sơ là K bài **cũ nhất** của user, target nằm ở 2008–2009 | Khoảng cách thời gian lớn giữa hồ sơ và target; khác tình huống user mới nhận gợi ý ngay sau khi nghe K bài |
| Phá hòa ngẫu nhiên, không dùng độ phổ biến của bài | Có thể làm affinity bị đánh giá thấp (mục 9) |
| Chưa có LightKG | Chưa trả lời được "KG giúp user mới thế nào" |
 
---
 
## 8. Chính sách xử lý người dùng mới **[Đề xuất]**
 
```
                       người dùng mới
                             |
              có trả lời câu hỏi onboarding?
                 /                         \
               không                       có
                 |                          |
            Pop toàn cục        dựng hồ sơ từ nghệ sĩ/thể loại đã chọn
                                            |
                         mở rộng qua KG (similar_to, tag chung)
                                            |
                                trộn thêm Pop để bổ sung
                                            |
                      về sau: user nghe thêm bài → gộp vào hồ sơ
```
 
### 8.1 Chi tiết từng nhánh
 
**Nhánh 1: bỏ qua câu hỏi → Pop**
- Danh sách chung, giống nhau cho mọi user.
- Có bằng chứng thực nghiệm ($K=0$).
- Nên chọn loại Pop (toàn train hay 20% gần nhất) dựa trên valid. Bằng chứng giữa hai loại chưa chắc: Pop 20% cuối hơn rõ ở valid nhưng chỉ nhỉnh nhẹ ở test.
**Nhánh 2: trả lời câu hỏi → hồ sơ + KG**
- Câu hỏi nên hỏi **nghệ sĩ hoặc thể loại** (vì đây là thực thể có sẵn trong KG), không hỏi bài hát cụ thể.
- Gợi ý bài của nghệ sĩ đã chọn, rồi nghệ sĩ tương tự qua `similar_to`, và nghệ sĩ cùng tag.
- Trộn thêm Pop để lấp chỗ trống.
- **Chưa đo.** Có thể mô phỏng rẻ bằng cách coi $K$ nghệ sĩ nghe nhiều nhất của user holdout là "câu trả lời". Đây chỉ là **mô phỏng thay thế**: người thật chọn theo sở thích tự nhận, có thể khác lịch sử nghe, và chưa biết lệch về phía nào. Không gọi là cận trên và không trích như hiệu năng của câu hỏi onboarding.
**Nhánh 3: có lịch sử → gộp**
- Mỗi bài user nghe thêm được đưa vào hồ sơ.
- Khi hồ sơ đủ dài (ví dụ đủ 20 bài trở lên) có thể cân nhắc đăng ký embedding thật cho user ở lần train lại sau đó.
### 8.2 Điều không nên tuyên bố
 
- Không nói artist affinity "tốt hơn" Pop cho user mới (chưa có bằng chứng).
- Không nói LightKG xử lý được cold-user (chưa đo).
- Không trích số của mô phỏng $K$ như hiệu năng của câu hỏi onboarding.
---
 
## 9. Một cải tiến rẻ nên thử: Pop làm tiêu chí phá hòa **[Đề xuất]**
 
Code xác nhận: trong `eval_cold_user.py`, các bài **cùng nghệ sĩ trong hồ sơ hòa điểm và được xếp ngẫu nhiên**. Một nghệ sĩ có thể có hàng chục đến hàng trăm bài trong catalog, nên top-10/20 là mẫu ngẫu nhiên các bài của vài nghệ sĩ, phần lớn là bài ít người nghe.
 
Khác với cold-item (bài cold không có lịch sử nghe nên không có độ phổ biến theo bài), ở đây catalog gồm **bài warm**, và vector `popularity` theo từng bài **đã có sẵn** trong hàm. Vì vậy có thể phá hòa theo độ phổ biến của bài mà không cần dữ liệu mới. Sửa gợi ý (giữ nguyên thứ tự chính theo affinity, vì các bậc `log1p(count)` cách nhau ít nhất 0,048, lớn hơn nhiều so với hệ số phụ):
 
```python
# trong evaluate_split, sau khi có `popularity`
pop_tiebreak = popularity / (popularity.max() + 1.0) * 1e-3   # trong [0, 1e-3)
...
runs.append(rank_metrics(lambda u, s=artist_scores, nz=noise: s[u] + pop_tiebreak + nz,
                         users, positives, excluded, len(catalog)))
```
 
Nên thêm cờ `--tiebreak {random,popularity}` để giữ kết quả cũ tái lập được và so hai biến thể cạnh nhau. Đây vẫn là giả thuyết giải thích vì sao affinity kém Pop ở NDCG; cần chạy mới biết.
 
Quy tắc khi thử:
- Chọn bằng valid.
- Nếu nhìn test của biến thể đầu rồi mới thêm biến thể này, ghi rõ trong báo cáo đây là lần nhìn test thứ hai.
---
 
## 10. LightKG inductive cho user mới **[Đề xuất, chưa làm]**
 
### 10.1 Vì sao không dùng checkpoint base
 
Checkpoint base đã **học trên toàn bộ user, gồm cả 177 user holdout**. Chấm điểm họ bằng embedding đã học sẽ là gian lận (rò rỉ), không còn là user mới.
 
### 10.2 Các việc cần làm
 
1. **Tách hai bộ dữ liệu, đừng xóa hẳn dữ liệu của holdout.**
   - **Bộ để train:** dùng đúng hàm chọn user của `eval_cold_user.py` (`seed=2026`) rồi loại 177 user khỏi `.train.inter`, `.valid.inter` và `.test.inter` của **bản sao dùng để train**. Như vậy họ không vào đồ thị train và không ảnh hưởng valid nội bộ dùng chọn checkpoint hay early stopping.
   - **Bộ để đánh giá:** giữ nguyên các file gốc. Evaluator riêng đọc từ đây để lấy K bài làm profile và phần còn lại làm target của holdout.
   - Họ vắng mặt trong dữ liệu mô hình được học, nhưng dữ liệu của họ vẫn được bảo toàn cho phép đánh giá.
2. **Giữ nguyên cấu hình base và KG.** Kiểm tra catalog sau khi bỏ user còn 64.662 item (hoặc ghi số mới). Để dữ liệu mới ngoài Git.
3. **Train checkpoint mới** (GPU). LightKG đạt đỉnh sớm (epoch 2–3), nên không tốn.
4. **Tạo vector user từ hồ sơ.** Hai cách rẻ:
   - **Trung bình embedding:** `user_vec = mean(embedding sau lan truyền của các bài trong hồ sơ)`.
   - **Nút user tạm:** thêm một nút user nối với các bài trong hồ sơ rồi cho lan truyền một lần.
   **Chưa giải quyết:** trung bình embedding item chỉ là một baseline thử được, chưa chắc tương thích với cách LightKG lan truyền và chấm điểm (thang embedding, số lớp, chuẩn hóa theo bậc). "Nút user tạm" cũng cần định nghĩa chính xác cách nối cạnh và tính biểu diễn. Cần đọc `on_demand.py`, cài evaluator riêng, rồi chọn cách tạo vector bằng valid của nhóm holdout trước khi chạm vào test.
5. **Chấm điểm:** `score(c) = user_vec · embedding(c)` cho mọi bài trong catalog, rồi đánh giá đúng protocol mục 4 (cùng 177 user, cùng K, cùng cách loại trừ).
6. **So sánh** với Pop và artist affinity trên **cùng nhóm user**.
### 10.3 Hạn chế dự kiến
 
- Mỗi fold cần train lại; chỉ nên làm 1–2 fold nên kết quả nhiễu tương tự.
- Embedding item học khi các user khác còn trong train; với user holdout thật sự không ảnh hưởng vì họ bị loại, nhưng cần ghi rõ cách xử lý bài chỉ họ nghe.
---
 
## 11. Cách chạy và mở rộng
 
### 11.1 Chạy baseline hiện có
 
```bash
# Từ root repo, trong environment lightkg
export PYTHONPATH="$PWD/src"
 
# Valid: quét K = 0, 5, 10, 20
python -m rec_sys_kg.lightkg.eval_cold_user --split valid
 
# Test: chỉ chạy một lần, với K đã chọn từ valid
python -m rec_sys_kg.lightkg.eval_cold_user --split test --profile-sizes 20
```
 
Chạy trên CPU, không cần checkpoint.
 
### 11.2 Nên làm thêm (rẻ, không cần GPU)
 
1. **Nhiều fold:** chia user thành 5 phần, lần lượt giữ mỗi phần làm holdout, để mọi user được đánh giá đúng một lần. Báo cáo trung bình và độ lệch giữa các fold.
2. **Khoảng tin cậy bootstrap theo user** cho hiệu `NDCG(affinity) − NDCG(Pop)`. Nếu khoảng chứa 0 thì ghi "chưa phân biệt được".
3. **Đếm số lượt trúng thật (hits)** thay vì chỉ trình bày Recall rất nhỏ.
4. **Mốc tham chiếu:** chạy artist affinity với toàn bộ lịch sử trên đúng nhóm holdout để biết hồ sơ ngắn làm mất bao nhiêu.
5. **Biến thể Pop phá hòa** (mục 9).
---
 
## 12. Checklist cho báo cáo
 
- [ ] Ghi rõ cold-user mới có baseline, **chưa có LightKG**.
- [ ] Trình bày kết quả valid và test cạnh nhau, nói rõ chiều đảo.
- [ ] Nêu số user có target (142 / 135), không chỉ 177.
- [ ] Ghi định nghĩa "phổ biến" = số user đã nghe, không phải lượt xem.
- [ ] Ghi chính sách onboarding là **thiết kế**, chưa đánh giá.
- [ ] Ghi catalog giữ đủ 64.662 item và hệ quả.
- [ ] Ghi quy tắc chọn $K$ đã đặt trước khi chạy test.
- [ ] Cập nhật `docs/DECISION_LOG.md` với chính sách fallback và quy tắc chọn.
---
 
## 13. Thuật ngữ
 
| Thuật ngữ | Nghĩa |
|---|---|
| Cold-user | Người dùng không có tương tác trong dữ liệu huấn luyện |
| Transductive | Mô hình có embedding riêng cho từng user/item thấy lúc train; không chấm được thực thể mới |
| Inductive | Mô hình tạo biểu diễn cho thực thể mới từ thông tin đầu vào (ví dụ hồ sơ ngắn) |
| User-disjoint | Nhóm user đánh giá hoàn toàn tách khỏi train |
| Profile / hồ sơ | $K$ track đầu tiên của user, được lộ ra làm "lịch sử ngắn" |
| Artist affinity | Điểm = số bài trong hồ sơ cùng nghệ sĩ với bài ứng viên |
| Pop | Xếp theo số user đã nghe bài đó, giống nhau cho mọi user |
| Full-ranking | Xếp hạng toàn bộ catalog, không lấy mẫu |
| Fold | Một lần chia user thành nhóm holdout và phần còn lại |
 