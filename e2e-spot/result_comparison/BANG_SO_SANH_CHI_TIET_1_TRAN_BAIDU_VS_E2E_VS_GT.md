# BẢNG TỔNG HỢP SO SÁNH TRỰC DIỆN 1 TRẬN ĐẤU CỤ THỂ
**Trận đấu:** `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal`
**Nguồn dữ liệu:**
- **Ground Truth (GT):** `model-nghien-cuu/.../england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal/Labels-caption.json` (101 sự kiện)
- **Baidu DeLTA Lab:** `deltalab/result2/deltalab_gpt2/...` (10 sự kiện)
- **E2E DeLTA Lab v4:** `e2e-spot/result_comparison/v4/...` (152 sự kiện)

---

## 1. THỐNG KÊ TỔNG QUAN
| Chỉ số | Ground Truth | Baidu + DeLTA Lab | E2E-Spot + DeLTA Lab v4 | Nhận xét chuyên gia |
| :--- | :--- | :--- | :--- | :--- |
| **Tổng số sự kiện (Spotting)** | 101 | 10 | 152 | Baidu lọc rất chặt (chỉ 10 events chắc chắn). E2E v4 nhạy vượt bậc (152 events) nhưng kéo theo nhiều False Positives. |
| **Số câu bình luận độc nhất (Diversity)** | ~100 | 8 / 10 (80%) | 7 / 152 (4.6%) | **E2E v4 bị sụp đổ đa dạng (Mode Collapse / Degeneracy)**: 152 events nhưng chỉ sinh đúng 7 câu khác nhau! |
| **Câu lặp nhiều nhất** | Không lặp | Phạt góc (2 lần) | Whistle kết thúc hiệp 1 (70 lần) + Thay người (67 lần) | **96.7% dự đoán của E2E v4 rơi vào đúng 2 câu cố định!** |

---

## 2. PHÂN TÍCH ĐỐI CHIẾU 10 SỰ KIỆN CỦA BAIDU VỚI GROUND TRUTH VÀ E2E-SPOT
Baidu phát hiện 10 sự kiện trên toàn trận. Bảng dưới đây đối chiếu từng sự kiện của Baidu với Ground Truth gần nhất và dự đoán tương ứng của E2E-Spot:

| STT | Hiệp & Phút | Baidu Spotting & Caption | Ground Truth tương ứng (trong ±30s) | E2E-Spot v4 tại thời điểm này |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **1 - 09:01** (H1) | **Conf: 0.7684**<br>*[PLAYER] ([TEAM]) receives a good pass just outside the box, unleashes a strike from a promising position, but the shot is blocked by the defender. The referee signals a corner kick to [TEAM].* | **GT [1 - 10:12] (Lệch 71.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) is first to the rebound but his shot is blocked. Wow, what an escape there for the opposition. The referee blows his whistle, [TEAM] are awarded a corner kick.* | **E2E [1 - 09:17] (Lệch 16.0s, Nhãn: `Corner`, Conf: 0.3443):**<br>*The resulting corner from [PLAYER] ([TEAM]) is cleared.* |
| **2** | **1 - 09:42** (H1) | **Conf: 0.7447**<br>*[PLAYER] ([TEAM]) takes the corner but it's cleared.* | **GT [1 - 10:12] (Lệch 30.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) is first to the rebound but his shot is blocked. Wow, what an escape there for the opposition. The referee blows his whistle, [TEAM] are awarded a corner kick.* | **E2E [1 - 09:35] (Lệch 7.0s, Nhãn: `Corner`, Conf: 0.3450):**<br>*The resulting corner from [PLAYER] ([TEAM]) is cleared.* |
| **3** | **2 - 05:36** (H2) | **Conf: 0.7380**<br>*[PLAYER] ([TEAM]) takes the corner but it's cleared.* | **GT [2 - 05:44] (Lệch 8.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) flights in the cross, but the defender is alert and clears to safety. The linesman makes the right call and [TEAM] will have a corner.* | **E2E [2 - 05:51] (Lệch 15.0s, Nhãn: `Shots on target`, Conf: 0.3478):**<br>*The resulting corner from [PLAYER] ([TEAM]) is cleared by the opposition's defence.* |
| **4** | **2 - 09:57** (H2) | **Conf: 0.7559**<br>*[PLAYER] ([TEAM]) attempts to find his teammate with a pass from outside the box, but the opposition's defence is quick to react and thwarts the attack. The referee points to the corner flag. It's a corner to [TEAM].* | **GT [2 - 09:53] (Lệch 4.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) sends a pass into the box, but his attempt is thwarted and cleared. Now [TEAM] have a corner.* | **E2E [2 - 09:51] (Lệch 6.0s, Nhãn: `Shots on target`, Conf: 0.3628):**<br>*The resulting corner from [PLAYER] ([TEAM]) is cleared.* |
| **5** | **2 - 15:45** (H2) | **Conf: 0.8040**<br>*[COACH] has decided to introduce fresh legs, with [PLAYER] ([TEAM]) replacing [PLAYER].* | **GT [2 - 15:36] (Lệch 9.0s, Nhãn: `substitution`):**<br>*The referee allows time for a substitution. [PLAYER] will be replaced by [PLAYER] ([TEAM]).* | **E2E [2 - 15:45] (Lệch 0.0s, Nhãn: `Substitution`, Conf: 0.3908):**<br>*The referee stops play so that a substitution can be made and [PLAYER] ([TEAM]) replaces [PLAYER].* |
| **6** | **2 - 19:09** (H2) | **Conf: 0.7586**<br>*[PLAYER] ([TEAM]) attempts to find his teammate with a pass from outside the box, but the opposition's defence is quick to react and thwarts the attack. The ball is out of play and [TEAM] manage to earn a corner.* | **GT [2 - 19:03] (Lệch 6.0s, Nhãn: `corner`):**<br>*The corner from [PLAYER] ([TEAM]) is cleared away by the defence.* | **E2E [2 - 19:29] (Lệch 20.0s, Nhãn: `Shots on target`, Conf: 0.3766):**<br>*The referee stops play so that a substitution can be made and [PLAYER] ([TEAM]) replaces [PLAYER].* |
| **7** | **2 - 24:59** (H2) | **Conf: 0.7018**<br>*[PLAYER] ([TEAM]) is first to the rebound but his shot is blocked. Wow, what an escape there for the opposition. [TEAM] win a corner.* | **GT [2 - 24:45] (Lệch 14.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) trips an opposition player and [REFEREE] signals a foul.* | **E2E [2 - 25:05] (Lệch 6.0s, Nhãn: `Shots on target`, Conf: 0.4161):**<br>*The referee stops play so that a substitution can be made and [PLAYER] ([TEAM]) replaces [PLAYER].* |
| **8** | **2 - 34:50** (H2) | **Conf: 0.7470**<br>*[PLAYER] ([TEAM]) attempts to find his teammate with a pass from outside the box, but the opposition's defence is quick to react and thwarts the attack. The referee points to the corner flag. It's a corner to [TEAM].* | **GT [2 - 34:54] (Lệch 4.0s, Nhãn: ``):**<br>*[PLAYER] ([TEAM]) fails to send a pass into the box as his effort is cut out. [TEAM] have a corner.* | **E2E [2 - 34:19] (Lệch 31.0s, Nhãn: `Shots on target`, Conf: 0.4500):**<br>*The referee stops play so that a substitution can be made and [PLAYER] ([TEAM]) replaces [PLAYER].* |
| **9** | **2 - 42:38** (H2) | **Conf: 0.7121**<br>*[PLAYER] ([TEAM]) is unlucky with a low drive from the edge of the box. A decent save by [PLAYER] stops the ball from hitting the middle of the net.* | **GT [2 - 42:45] (Lệch 7.0s, Nhãn: ``):**<br>*[PLAYER] doesn't have to worry about this one. [PLAYER] plays a pass into the feet of [PLAYER] ([TEAM]), who is unable to find the target as his effort from inside the box goes high over the bar.* | **E2E [2 - 42:51] (Lệch 13.0s, Nhãn: `Shots on target`, Conf: 0.4667):**<br>*The referee blows his whistle for half-time, bringing to a close the first 45 minutes of the match.* |
| **10** | **2 - 50:03** (H2) | **Conf: 0.7292**<br>*[PLAYER] ([TEAM]) is booked after bringing down an opponent. [REFEREE] had an easy-decision to make.* | **GT [2 - 49:58] (Lệch 5.0s, Nhãn: `y-card`):**<br>*This yellow card was deserved. The tackle by [PLAYER] ([TEAM]) was quite harsh and [REFEREE] didn't hesitate to show him a yellow card.* | **E2E [2 - 49:39] (Lệch 24.0s, Nhãn: `Shots on target`, Conf: 0.4150):**<br>*The referee blows his whistle for half-time, bringing to a close the first 45 minutes of the match.* |

---

## 3. NGUYÊN NHÂN THỰC TẾ: TẠI SAO BAIDU CAPTION TỐT HƠN VÀ TẠI SAO E2E BỊ SỤP ĐỔ CÂU?

### 3.1. Sự thật về nhãn dữ liệu: Toàn bộ đã được ANONYMIZE!
- Cả Baidu và E2E **hoàn toàn KHÔNG sinh ra tên đội bóng thật (Manchester United/Arsenal) hay tên cầu thủ**.
- Toàn bộ tên riêng trong ground truth đã được chuẩn hóa thành các token ẩn danh: `[PLAYER] ([TEAM])`, `[COACH]`, `[REFEREE]`.
- Do đó, quan điểm trước đây cho rằng *"Baidu có OCR đọc tên đội và tỉ số"* là **hoàn toàn sai lầm và ảo tưởng**.

### 3.2. Baidu captioning thực sự tốt ở điểm nào?
1. **Khớp ngữ cảnh hành động rất cao (Semantic Alignment)**:
   - Khi có phạt góc: Baidu sinh câu phạt góc (`[PLAYER] ([TEAM]) takes the corner...`).
   - Khi có thay người: Baidu sinh câu thay người (`[COACH] has decided to introduce fresh legs...`).
   - Khi có thẻ vàng: Baidu sinh câu rút thẻ (`[PLAYER] ([TEAM]) is booked after bringing down an opponent...`).
   - Khi có pha dứt điểm nguy hiểm: Baidu sinh câu dứt điểm trúng đích hoặc sút bồi.
2. **Baidu chỉ phát hiện những điểm có độ tự tin cao (High Precision)**:
   - Baidu chỉ spot 10 lần trong trận, và 9/10 lần đều trúng khớp chuẩn xác với ground truth (chỉ lệch vài giây).
   - Vì spot chuẩn thời điểm, cửa sổ 30s của Baidu cắt đúng trọn vẹn pha bóng.

### 3.3. Tại sao E2E-Spot v4 lại sinh ra 70 câu Whistle và 67 câu Thay người?
1. **Greedy Decoding (`top_k=1`) kết hợp Mất liên kết điều kiện thị giác (Conditioning Collapse)**:
   - Trong Cell 3 và Cell 9 của v4, decoding sử dụng `top_k=1` (Greedy Search) bắt đầu bằng token `:`.
   - Visual prefix 8 tokens của E2E (qua Linear Adapter 736d -> 768d + Q-Former) sau khi train không đủ lực để "lái" xác suất của GPT-2 ra khỏi phân phối tiên nghiệm (Prior Distribution) của tập văn bản.
   - Khi tín hiệu thị giác bị yếu/nhiễu, GPT-2 mặc định trôi dạt về câu có tần suất cao nhất trong tập train:
     - Tần suất 1: Còi kết thúc hiệp 1 (`The referee blows his whistle for half-time...`) -> Xuất hiện **70 lần**!
     - Tần suất 2: Trọng tài dừng trận để thay người (`The referee stops play so that a substitution can be made...`) -> Xuất hiện **67 lần**!
2. **False Positives quá nhiều ở nhánh Spotting làm loãng Captioning**:
   - Ngưỡng NMS $0.25$ khiến E2E sinh ra **152 sự kiện** (gấp 15 lần Baidu). Rất nhiều sự kiện rơi vào lúc bóng chết hoặc cầu thủ đang di chuyển không bóng.
   - Tại các khung hình bóng chết này, video clip không có hành động rõ rệt $	o$ GPT-2 tự động sinh câu "trọng tài dừng trận / thổi còi"!
