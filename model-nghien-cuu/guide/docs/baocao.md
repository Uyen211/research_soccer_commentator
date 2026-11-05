# BÁO CÁO NGHIÊN CỨU DỰ ÁN SOCCERCOMMENTATOR

---

# PHẦN 1: PROBLEM ANALYST (PHÂN TÍCH BÀI TOÁN & DỮ LIỆU)

## 1. Phát biểu Bài toán
* **Bản chất nghiệp vụ:** Hệ thống tiếp nhận luồng video trận đấu bóng đá theo thời gian thực, tự động nhận diện các sự kiện then chốt trên sân để sinh ra lời bình luận (văn bản và giọng nói) chuẩn xác, sống động và đồng bộ với diễn biến.
* **Giả định vận hành cốt lõi (Vùng đệm phát sóng 5 phút - $T_{\text{buffer}} = 5$ phút):** Hệ thống nhận tín hiệu video trước màn hình người xem 5 phút.
  - *Ý nghĩa:* Cho phép hệ thống nhìn trước cục bộ $1.0 - 3.0$ giây sau pha bóng để xác thực kết quả (bóng có vào lưới hay không, trọng tài có rút thẻ hay không), triệt tiêu hoàn toàn hiện tượng đoán mò (ảo giác).
  - *Ràng buộc vận hành:* Tốc độ xử lý của toàn bộ hệ thống bắt buộc phải đạt $\ge 1.0\times$ thời gian thực ($\ge 25 - 30$ FPS) trên 1 GPU thương mại. Nếu xử lý chậm hơn, vùng đệm 5 phút sẽ cạn kiệt (*buffer underrun*) và hệ thống bị trễ luồng phát sóng.
* **Ranh giới phạm vi:** Tập trung vào bình luận trực tiếp diễn biến pha bóng (*Play-by-play*) và câu nối duy trì không khí khi bóng chết (*Gap-filling*). Dứt khoát không làm phân tích chiến thuật 22 cầu thủ toàn sân do chi phí tính toán vượt ngưỡng thời gian thực.

---

## 2. Phân Tích Thực Thực Dữ Liệu (Data Analysis - SoccerNet-v2)

### 2.1. Đối tượng nhỏ & Mặt cỏ chiếm phần lớn khung hình
* Quả bóng trên video độ phân giải chuẩn $398 \times 224$ (224p) chỉ có kích thước khoảng $12 \times 14$ pixels, chiếm chưa đầy **$0.04\%$ diện tích khung hình**. Khi sút mạnh, bóng bị nhòe chuyển động (*motion blur*) và tiêu biến hoàn toàn khi qua các tầng nén tích chập sâu ($\div 32 \to 0.43$ cell) $\implies$ không thể áp dụng các phương pháp theo dõi quả bóng (*ball-tracking*) truyền thống.
* Nền sân cỏ chiếm từ **$60\% - 75\%$ diện tích khung hình**, độ tương đồng cosine giữa các frame liên tiếp vượt $0.92$, dễ khiến không gian biểu diễn bị sụp đổ (*representation collapse*). Cắt cúp ngẫu nhiên (*Random Crop*) sẽ làm mất khung thành và phá hủy ngữ cảnh toàn sân.

### 2.2. Mất cân bằng lớp cực đoan (Class Imbalance)
Khảo sát toàn diện 500 trận đấu với tổng số **$110.458$ sự kiện** cho thấy sự chênh lệch lớn:
* Lớp phổ biến nhất: **`Ball out of play`** xuất hiện **$31.810$ lần** ($28.80\%$).
* Lớp thiểu số nhất: **`Yellow->red card`** chỉ xuất hiện **$46$ lần** ($0.04\%$).
* Tỷ số mất cân bằng cực đại: $\text{Imbalance Ratio} = \frac{31.810}{46} \approx \mathbf{691.52\times}$.
* Các sự kiện bước ngoặt có tần suất rất thấp: `Goal` chỉ có $1.703$ lần ($1.54\%$), `Penalty` có $173$ lần ($0.16\%$), `Red card` có $55$ lần ($0.05\%$).

### 2.3. Sự chênh lệch giữa Mẫu Âm (Background) và Mẫu Dương (Foreground)
* Tổng thời lượng chuẩn của 500 trận: $2.700.000$ giây.
* Thời lượng diễn tiến trung bình có trọng số của một sự kiện là **$6.34$ giây**.
* Do hiện tượng các sự kiện gối đầu lên nhau, sau khi trừ phần giao nhau:
  - **Mẫu dương (Foreground thực tế):** Chiếm khoảng **$18\% - 22\%$** tổng thời lượng trận đấu.
  - **Mẫu âm (Background thực tế):** Chiếm khoảng **$78\% - 82\%$** thời lượng bóng lăn bình thường hoặc bóng chết không sự kiện.
  - Tỷ lệ chênh lệch thực tế giữa Mẫu Âm và Mẫu Dương dao động quanh mức **$3.6 : 1$ đến $4.5 : 1$**.

### 2.4. Biến thiên nội lớp & Sự kiện khác nhau nhưng hành động giống nhau
* **Biến thiên nội lớp lớn:** Nhãn `Substitution` có lúc chiếu bảng LED của trọng tài bàn, có lúc quay cận cảnh hai cầu thủ bắt tay, có lúc lại quay huấn luyện viên chỉ đạo ngoài đường biên; ba khung cảnh hoàn toàn khác nhau nhưng mang chung một nhãn.
* **Hành động giống nhau nhưng nhãn khác nhau:**
  - Nhóm dứt điểm (`Shots on target` ↔ `Shots off target` ↔ `Goal`): Động tác vung chân dứt điểm tại thời điểm tiếp xúc bóng ($t_0$) có độ tương đồng cosine lên tới $0.992$. Khác biệt chỉ lộ diện sau $1.5 - 3.0$ giây dựa vào quỹ đạo bay của bóng và phản ứng của thủ môn.
  - Nhóm va chạm (`Foul` ↔ `Penalty`): Động tác truy cản, ngáng chân giống hệt nhau, chỉ khác biệt duy nhất ở vị trí xảy ra bên trong hay bên ngoài vạch $16\text{m}50$.

### 2.5. Các sự kiện có đường dây nhân quả
Diễn biến bóng đá tuân theo chuỗi xác suất chuyển tiếp Markov chặt chẽ:

| Sự Kiện Tiền Đề ($E_t$) | Sự Kiện Kế Tiếp Liền Kề ($E_{t+1}$) | Xác Suất Thực Tế | Bản Chất Logic |
| :--- | :--- | :---: | :--- |
| **Shots off target** | **Ball out of play** | **$81.3\%$** | Dứt điểm ra ngoài biên dẫn đến bóng chết phát bóng lên. |
| **Foul** | **Indirect free-kick** | **$35.0\%$** | Phạm lỗi dẫn đến quyền đá phạt gián tiếp cho đối phương. |
| **Foul** | **Yellow card** | **$12.5\%$** | Phạm lỗi thô bạo dẫn trực tiếp đến quyết định phạt thẻ. |
| **Shots on target** | **Corner** | **$26.4\%$** | Thủ môn đẩy bóng cứu thua đi hết đường biên ngang. |
| **Shots on target** | **Goal** | **$15.7\%$** | Cú dứt điểm trúng đích chuyển hóa thành bàn thắng. |

### 2.6. Thời lượng diễn ra các sự kiện chênh lệch lớn
Thời gian diễn tiến thực tế từ khi bắt đầu (*Onset*) đến khi kết thúc hoàn toàn (*Offset*) chênh lệch đáng kể giữa 17 lớp:

| STT | Tên Lớp Sự Kiện (`Class`) | Khoảng Bắt Đầu ($t_{\text{onset}}$) | Điểm Neo ($t_{\text{spot}}$) | Khoảng Kết Thúc ($t_{\text{offset}}$) | Tổng Thời Lượng Ước Tính |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | **Clearance** (Phá bóng) | $[-2.0\text{s}, -0.5\text{s}]$ | $0.0\text{s}$ | $[+1.5\text{s}, +3.0\text{s}]$ | **$2.5\text{s} - 5.0\text{s}$** |
| 2 | **Foul** (Phạm lỗi) | $[-2.0\text{s}, -0.5\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +4.0\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| 3 | **Shots on target** (Sút trúng đích) | $[-3.0\text{s}, -1.0\text{s}]$ | $0.0\text{s}$ | $[+1.5\text{s}, +3.5\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| 4 | **Shots off target** (Sút ra ngoài) | $[-3.0\text{s}, -1.0\text{s}]$ | $0.0\text{s}$ | $[+1.5\text{s}, +3.5\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| 5 | **Offside** (Việt vị) | $[-2.0\text{s}, 0.0\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +4.5\text{s}]$ | **$3.0\text{s} - 6.5\text{s}$** |
| 6 | **Throw-in** (Ném biên) | $[-6.0\text{s}, -2.0\text{s}]$ | $0.0\text{s}$ | $[+1.0\text{s}, +3.0\text{s}]$ | **$4.0\text{s} - 9.0\text{s}$** |
| 7 | **Ball out of play** (Bóng ngoài cuộc) | $[-3.0\text{s}, -1.0\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +5.0\text{s}]$ | **$4.0\text{s} - 8.0\text{s}$** |
| 8 | **Kick-off** (Giao bóng) | $[-3.0\text{s}, 0.0\text{s}]$ | $0.0\text{s}$ | $[+3.0\text{s}, +5.0\text{s}]$ | **$4.0\text{s} - 8.0\text{s}$** |
| 9 | **Indirect free-kick** (Phạt gián tiếp) | $[-5.0\text{s}, -2.0\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +4.0\text{s}]$ | **$5.0\text{s} - 9.0\text{s}$** |
| 10 | **Yellow card** (Thẻ vàng) | $[-4.0\text{s}, -1.0\text{s}]$ | $0.0\text{s}$ | $[+3.0\text{s}, +7.0\text{s}]$ | **$5.0\text{s} - 11.0\text{s}$** |
| 11 | **Direct free-kick** (Phạt trực tiếp) | $[-7.0\text{s}, -3.0\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +5.0\text{s}]$ | **$6.0\text{s} - 12.0\text{s}$** |
| 12 | **Corner** (Phạt góc) | $[-10.0\text{s}, -4.0\text{s}]$ | $0.0\text{s}$ | $[+2.0\text{s}, +5.0\text{s}]$ | **$8.0\text{s} - 14.0\text{s}$** |
| 13 | **Substitution** (Thay người) | $[-6.0\text{s}, -2.0\text{s}]$ | $0.0\text{s}$ | $[+5.0\text{s}, +10.0\text{s}]$ | **$8.0\text{s} - 16.0\text{s}$** |
| 14 | **Yellow->red card** (Thẻ đỏ gián tiếp) | $[-4.0\text{s}, -1.0\text{s}]$ | $0.0\text{s}$ | $[+6.0\text{s}, +14.0\text{s}]$ | **$8.0\text{s} - 18.0\text{s}$** |
| 15 | **Penalty** (Phạt đền) | $[-8.0\text{s}, -3.0\text{s}]$ | $0.0\text{s}$ | $[+6.0\text{s}, +12.0\text{s}]$ | **$10.0\text{s} - 18.0\text{s}$** |
| 16 | **Red card** (Thẻ đỏ trực tiếp) | $[-5.0\text{s}, -1.5\text{s}]$ | $0.0\text{s}$ | $[+6.0\text{s}, +15.0\text{s}]$ | **$8.0\text{s} - 20.0\text{s}$** |
| 17 | **Goal** (Bàn thắng) | $[-4.0\text{s}, -2.0\text{s}]$ | $0.0\text{s}$ | $[+10.0\text{s}, +15.0\text{s}]$ | **$14.0\text{s} - 19.0\text{s}$** |

### 2.7. Hiện tượng các sự kiện xuất hiện dồn dập
* **$25\%$ số sự kiện xảy ra cách nhau $\le 3.61$ giây**, và **$10\%$ xảy ra cách nhau $\le 1.14$ giây**.
* Nhiều biến cố liên tiếp diễn ra trong tích tắc (phạm lỗi $\to$ rút thẻ; sút bóng $\to$ thủ môn đẩy $\to$ phạt góc).
* Giả định mỗi cửa sổ chỉ có 1 nhãn duy nhất bị phá vỡ hoàn toàn; hệ thống bắt buộc phải thiết kế theo bài toán **Đa nhãn thời gian (Temporal Multi-label)**.

### 2.8. Sai số độ trễ tự nhiên của điểm neo nhãn (Bằng chứng thực nghiệm)
Dữ liệu có độ trễ ngẫu nhiên bắt nguồn từ giới hạn sinh lý và nhận thức của con người:
* **Thời gian phản xạ thần kinh:** Độ trễ bấm nút trung bình của con người là **$150 - 250\text{ms}$** (tương đương lệch $4 - 6$ frames ở chuẩn 25 FPS).
* **Độ bất định tư thế tĩnh:** Với các sự kiện thẻ phạt (`Yellow card`, `Red card`), trọng tài giơ tay cầm thẻ đứng yên suốt **$1 - 3$ giây ($25 - 75$ frames)**. Người gán nhãn dừng video ở bất kỳ frame nào nhìn thấy thẻ, tạo ra độ rung sai số $\sigma_{\text{jitter}} \approx \pm 200 - 400\text{ms}$ ($\pm 5 - 10$ frames).
* **Bất đồng thuận giữa các chuyên gia:** Khi cùng gán nhãn một pha va chạm, thời điểm tiếp xúc chân, thời điểm ngã xuống sân và thời điểm còi vang lệch nhau từ **$100 - 300\text{ms}$ ($3 - 8$ frames)**.

### 2.9. Hiện tượng "Mù thị giác" (`not shown`)
* Trong $110.458$ nhãn sự kiện, có tới **$17.81\%$ (gần 20.000 nhãn)** hoàn toàn không xuất hiện trên màn hình truyền hình do đạo diễn đang bận quay chậm (Replay), quay khán giả hoặc cận cảnh nét mặt huấn luyện viên.
* Tỷ lệ che khuất ở các lớp: **`Kick-off` bị che $72.6\%$**, **`Clearance` bị che $54.5\%$**, **`Indirect free-kick` bị che $45.5\%$**, **`Throw-in` bị che $28.9\%$**.
* Các khung hình này không chứa thông tin điểm ảnh về hành vi. Nếu đưa vào huấn luyện mô hình thị giác sẽ gây **nhiễm độc nhãn (Toxic Label Noise)** và làm phân rã gradient.

---

# PHẦN 2: PROBLEM SOLVING — MODULE TRÍCH XUẤT SỰ KIỆN (EVENT EXTRACTOR)

Dựa trên các sự thật khách quan thu được từ bước phân tích dữ liệu, giải pháp kỹ thuật cho module Event Extractor được thiết lập với chiến lược lấy mẫu đại diện và kiến trúc mạng nơ-ron phân tầng giải quyết triệt để từng điểm nghẽn.

---

## 1. Chiến Lược Lựa Chọn Tập Con Dữ Liệu Đại Diện (Representative Subset Selection)

* **Lý do bắt buộc:** Toàn bộ 500 trận đấu của SoccerNet-v2 chứa hơn **750 giờ video**, vượt quá khả năng huấn luyện trên 1 GPU thương mại ($\le 12$ GB VRAM). Việc chọn một tập con đại diện tinh gọn là điều kiện tiên quyết để mô hình hội tụ thực chất trong thời gian hợp lý.
* **Quy mô phân chia:** Tuyển chọn **22 trận đấu tối ưu** được phân chia độc lập, không rò rỉ dữ liệu: **16 trận Train** (~2.000 sự kiện), **3 trận Validation** và **3 trận Test** (đại diện đa giải đấu).

* **4 tiêu chí bảo toàn chất lượng thống kê:**
  - *Đa dạng 5 giải đấu châu Âu:* Lấy đều các trận từ EPL, La Liga, Serie A, Bundesliga, Ligue 1 để chống Overfitting vào một góc máy, ánh sáng hay mặt cỏ của một sân vận động cụ thể.
  - *Bảo toàn biến cố hiếm:* Ưu tiên các trận giàu kịch tính để tập dữ liệu có đủ các ca thẻ đỏ trực tiếp, thẻ đỏ gián tiếp và phạt đền.
  - *Kiểm soát tỷ lệ che khuất:* Giữ tỷ lệ `not shown` trong dải $[15\%, 20\%]$ (sát trung bình toàn cục $17.81\%$) để kiểm chứng chính xác Mặt nạ mù thị giác ($\mathcal{M}_{t, c}$).
  - *Cân bằng batch động (Positive-Biased Dynamic Sampling):* Ép tỷ lệ nạp GPU $50\%$ clip có sự kiện và $50\%$ clip nền, hạ mức mất cân bằng thô từ $4:1$ xuống $1:1$ trong quá trình tối ưu hóa.

---

## 2. Toàn Cảnh Luồng Kiến Trúc Xử Lý Dữ Liệu (Overall Pipeline Architecture)

Kiến trúc mô hình Event Extractor vận hành theo luồng tuần tự 7 bước từ video thô đến danh sách sự kiện hoàn chỉnh:

```text
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   LUỒNG XỬ LÝ DỮ LIỆU TỔNG THỂ                                         │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                                        │
│   [ Video CFR 25.0 FPS: Kích thước 398 × 224 pixels ]                                                  │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 1: TIỀN XỬ LÝ HÌNH HỌC & LẤY MẪU THỜI GIAN ]                                                  │
│   • Lấy mẫu cách frame (Subsampling): 25.0 FPS -> 12.5 FPS (chu kỳ lấy mẫu Δτ = 80ms).                 │
│   • Co giãn hình học (Rectangular Resize): 398 × 224 -> 384 × 224 (HxW: 224 × 384).                    │
│   • Chuẩn hóa kênh màu (ImageNet Normalization): Trừ mean, chia std -> Tensor: [3, 224, 384].          │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 2: QUẢN LÝ CỬA SỔ TRƯỢT VĨ MÔ 28.0 GIÂY ]                                                     │
│   • Cửa sổ quan sát (T_window): 28.0 giây = 350 frames @ 12.5 FPS.                                     │
│   • Bước trượt suy luận (Δt_stride): 1.0 giây = 12 frames @ 12.5 FPS.                                  │
│   • Tensor Clip nạp mô hình: [B, 350, 3, 224, 384].                                                    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 3: TRÍCH XUẤT ĐẶC TRƯNG KHÔNG GIAN 2D (RegNet-Y-800MF w/ LLRD) ]                              │
│   • Trích xuất đặc trưng từng khung hình độc lập qua 4 Stages tích hợp Squeeze-and-Excitation.         │
│   • Điều phối tốc độ học phân tầng LLRD (LR stem: 1e-6 -> LR stage 4: 2e-5).                           │
│   • Bản đồ đặc trưng không gian tầng cuối: [B × 350, 512, 7, 12].                                      │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 4: BỘ ĐIỀU HÒA KHÔNG GIAN ĐA NHÁNH (CoordConv & Dual Spatial Attention Pooling) ]             │
│   • Kênh tọa độ không gian (CoordConv): Bổ sung 2 kênh (x, y) ∈ [-1, 1] -> Tensor: [514, 7, 12].        │
│   • Head 1 (Thực thể nổi bật): Tích chập 1x1 + Softmax -> Trọng số tập trung cụm cầu thủ & bóng.        │
│   • Head 2 (Mốc địa lý sân cỏ): Tích chập 1x1 + Softmax -> Trọng số tập trung khung thành & vạch 16m50. │
│   • Chiếu tuyến tính dung hợp (Linear Projection): Ghép 2 Head -> Chiếu về chiều ẩn d = 512.           │
│   • Chuỗi đặc trưng sau khi phục hồi trục thời gian: [B, 350, 512].                                    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 5: MÔ HÌNH HÓA THỜI GIAN ĐA TẦNG THỨ BẬC (Temporal SGP Encoder-Decoder) ]                     │
│   • 1D SGP Encoder (Cấp độ Động học Cục bộ 7.0s):                                                      │
│     - Tích chập 1D cục bộ học mẫu vận động tức thời (vung chân, va chạm, thổi còi).                    │
│     - Nén dần trục thời gian: 350 tokens -> 175 tokens -> 88 tokens.                                   │
│   • Bottleneck & 1D SGP Decoder (Cấp độ Bối cảnh Chiến thuật Vĩ mô 28.0s):                             │
│     - Trường tiếp nhận mở rộng bao trọn toàn bộ 28.0 giây (14s phát triển bóng + 14s hệ quả).          │
│     - Giải nén trục thời gian: 88 tokens -> 175 tokens -> 350 tokens.                                  │
│     - Đường truyền tắt (Skip Connections): Hợp nhất chi tiết cục bộ với bối cảnh vĩ mô.               │
│   • Chuỗi đặc trưng thời gian hoàn chỉnh: [B, 350, 512] (Bảo toàn độ phân giải 80ms/frame).           │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 6: ĐẦU DỰ ĐOÁN ĐA NHIỆM (Dual Prediction Heads) ]                                             │
│   • Nhánh Phân loại Điểm rơi (Spotting Head): 17 kênh Sigmoid -> Ma trận xác suất P ∈ [0, 1]^(B×350×17)│
│   • Nhánh Hồi quy Vi sai Thời gian (Displacement Head): 17 kênh Tanh -> Ma trận vi sai Δ ∈ [-1, +1]    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 7: GIẢI MÃ CHỐT NHÃN TRUNG TÂM & BỘ LỌC HẬU XỬ LÝ NHÂN QUẢ ]                                  │
│   • Giải mã Chốt nhãn Trung tâm (Center-Valid Stride Decoding):                                        │
│     - Chỉ chốt kết quả cho 12 frames (1.0s) ở chính giữa tâm cửa sổ: [t - 0.5s, t + 0.5s].             │
│   • Tái chấm điểm Nhân quả Markov (Causal Markov Rescoring):                                           │
│     - Khuếch đại cặp sự kiện logic chuẩn xác suất bóng đá P(E_t+1 | E_t), triệt tiêu cặp phi lý.       │
│   • Triệt tiêu Đỉnh mềm theo thời gian (Temporal Soft-NMS): Bán kính triệt tiêu 1.0 giây.              │
│   • Tinh chỉnh mốc thời gian sub-frame: t_chính_xác = (t_frame + Δt) × 0.08 giây.                      │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ ĐẦU RA SỰ KIỆN: Danh sách bộ ba hoàn chỉnh E = {(Thời gian t, Tên sự kiện c, Điểm tin cậy s)} ]   │
│                                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Chi Tiết Các Bước Kỹ Thuật & Tác Dụng Giải Quyết Vấn Đề

### BƯỚC 1: Tiền Xử Lý Hình Học & Lấy Mẫu Thời Gian
* **Lấy mẫu cách frame (Subsampling: 25.0 FPS $\to$ 12.5 FPS, chu kỳ $\Delta \tau = 80\text{ms}$):**
  - *Là gì:* Thao tác lọc lấy các khung hình có chỉ số chẵn ($0, 2, 4, \dots$), giảm tần số khung hình xuống còn một nửa.
  - *Tác dụng / Giải quyết vấn đề gì:* Giảm chính xác **$50\%$ chi phí tính toán và bộ nhớ VRAM** cho toàn bộ pipeline phía sau, trong khi vẫn bảo toàn đầy đủ tính liên tục động học của trận đấu (trong $80\text{ms}$, bóng bay $\le 2.4\text{m}$ và cầu thủ di chuyển $\le 0.7\text{m}$, không bị hiện tượng nhảy cóc mất dấu).
* **Co giãn hình học chữ nhật (Rectangular Resize: $398 \times 224 \to 224 \times 384$):**
  - *Là gì:* Phép nội suy song tuyến tính đưa khung hình về kích thước $H = 224, W = 384$, giữ nguyên $100\%$ chiều cao và co nhẹ $3.51\%$ chiều ngang.
  - *Tác dụng / Giải quyết vấn đề gì:* Hóa giải hoàn toàn cạm bẫy Squish về hình vuông $224 \times 224$ (làm bóp dẹt quả bóng tròn thành elip $7 \times 14\text{px}$, phá hủy vector chuyển động) và cạm bẫy Letterbox (lãng phí $44\%$ diện tích tính toán vào viền đen và làm quả bóng teo nhỏ còn $6.7\text{px}$). Quả bóng bảo toàn nguyên vẹn kích thước $12\text{px}$ và tỷ lệ chia hết cho 32 giúp mạng CNN xử lý trơn tru không sinh pixel lẻ.
* **Chuẩn hóa kênh màu (ImageNet Normalization):**
  - *Là gì:* Trừ giá trị trung bình $\mu = [0.485, 0.456, 0.406]$ và chia độ lệch chuẩn $\sigma = [0.229, 0.224, 0.225]$ trên 3 kênh RGB.
  - *Tác dụng / Giải quyết vấn đề gì:* Đưa phân phối điểm ảnh về miền chuẩn hóa tối ưu, tương thích hoàn toàn với các trọng số tiền huấn luyện của mạng 2D Backbone.
* **Mặt nạ lọc mù thị giác (Visual Mask $\mathcal{M}_{t, c} \in \{0, 1\}$):**
  - *Là gì:* Ma trận nhị phân gán trọng số $\mathcal{M}_{t, c} = 0$ tại các khung hình mà sự kiện mang nhãn `not shown` trong tập huấn luyện.
  - *Tác dụng / Giải quyết vấn đề gì:* Triệt tiêu hoàn toàn gradient lan truyền ngược tại các khung hình camera quay cận cảnh HLV hoặc chiếu lại Replay, ngăn chặn hiện tượng nhiễm độc nhãn và triệt tiêu gradient giữa các mẫu thấy và mẫu mù.

---

### BƯỚC 2: Quản Lý Cửa Sổ Trượt Vĩ Mô 28.0 Giây
* **Cửa sổ quan sát vĩ mô ($T_{\text{window}} = 28.0\text{s} = 350$ frames @ 12.5 FPS):**
  - *Là gì:* Khối tensor gồm 350 khung hình liên tiếp trượt dọc theo chiều dài trận đấu.
  - *Tác dụng / Giải quyết vấn đề gì:* Cung cấp trường tiếp nhận thời gian đủ lớn để bao trọn cả giai đoạn phát triển tình huống phía trước (14s) lẫn giai đoạn hệ quả dứt điểm, ăn mừng bàn thắng và tranh cãi thẻ phạt phía sau (14s), giải quyết triệt để tính chất kết quả trễ của các biến cố bóng đá.
* **Bước trượt suy luận ($\Delta t_{\text{stride}} = 1.0\text{s} = 12$ frames @ 12.5 FPS):**
  - *Là gì:* Khoảng cách dịch chuyển của cửa sổ trượt sau mỗi lần suy luận của mô hình.
  - *Tác dụng / Giải quyết vấn đề gì:* Tạo ra độ gối đầu liên tục giữa các cửa sổ, đảm bảo mọi tích tắc thời gian đều được quan sát từ nhiều góc độ trong cửa sổ trượt.
* **Tensor Clip nạp mô hình ($[B, 350, 3, 224, 384]$):**
  - *Là gì:* Định dạng tensor 5 chiều chuẩn nạp vào GPU với $B$ là kích thước batch.
  - *Tác dụng / Giải quyết vấn đề gì:* Khóa cứng hợp đồng chiều không gian và thời gian, tối ưu hóa xử lý song song trên bộ nhớ VRAM của GPU.

---

### BƯỚC 3: Trích Xuất Đặc Trưng Không Gian 2D (RegNet-Y-800MF with LLRD)
* **Backbone 2D RegNet-Y-800MF có Squeeze-and-Excitation:**
  - *Là gì:* Mạng tích chập 2D hiện đại, hiệu quả cao gồm 4 Stages xử lý độc lập từng khung hình, tích hợp cơ chế chú ý kênh Squeeze-and-Excitation.
  - *Tác dụng / Giải quyết vấn đề gì:* Chi phí tính toán cực kỳ tinh gọn (~800 MFLOPs mỗi frame), tiêu thụ VRAM thấp giúp mô hình nằm gọn trong giới hạn $\le 12$ GB VRAM của 1 GPU thương mại và duy trì tốc độ suy luận $\ge 25$ FPS.
* **Suy giảm tốc độ học phân tầng LLRD (Layer-wise Learning Rate Decay):**
  - *Là gì:* Kỹ thuật thiết lập tốc độ học tăng dần theo cấp số nhân từ tầng nông (Stem: $10^{-6}$) lên tầng sâu (Stage 4: $2 \times 10^{-5}$) với hệ số suy giảm $\beta = 0.75$.
  - *Tác dụng / Giải quyết vấn đề gì:* Bảo toàn các bộ lọc trích xuất đường nét cơ bản từ ImageNet ở tầng nông, chỉ cho phép các tầng sâu thích nghi với đặc trưng sân cỏ, ngăn ngừa hiện tượng phá hủy trọng số gốc (*Catastrophic Forgetting*).
* **Bản đồ đặc trưng không gian tầng cuối ($[B \times 350, 512, 7, 12]$):**
  - *Là gì:* Tensor biểu diễn đặc trưng không gian 512 kênh kích thước lưới $7 \times 12$.
  - *Tác dụng / Giải quyết vấn đề gì:* Nén dữ liệu hình ảnh thành biểu diễn ngữ nghĩa cô đọng nhưng vẫn giữ nguyên tương quan tọa độ của các thực thể trên sân.

---

### BƯỚC 4: Bộ Điều Hòa Không Gian Đa Nhánh (CoordConv & Dual Spatial Attention)
* **Kênh tọa độ không gian CoordConv (2 kênh $x, y \in [-1, 1]$):**
  - *Là gì:* Phép nối bổ sung trực tiếp 2 kênh tọa độ mặt phẳng chuẩn hóa vào tensor đặc trưng, nâng số kênh từ 512 lên 514.
  - *Tác dụng / Giải quyết vấn đề gì:* Phá vỡ tính bất biến tịnh tiến của tích chập thông thường, cung cấp cho mạng nhận thức tọa độ tuyệt đối trên sân cỏ (đâu là giữa sân, đâu là vòng cấm địa).
* **Head 1 - Thực thể nổi bật (Action Dynamics Head):**
  - *Là gì:* Nhánh tích chập $1 \times 1$ kết hợp Softmax không gian sinh ma trận trọng số tập trung vào các vùng có mật độ chuyển động cao (cụm cầu thủ tranh chấp, bóng).
  - *Tác dụng / Giải quyết vấn đề gì:* Lọc sạch năng lượng pixel của $75\%$ mặt cỏ xanh đơn điệu vốn chiếm áp đảo khung hình nhưng không chứa thông tin biến cố.
* **Head 2 - Mốc địa lý sân cỏ (Landmark Head):**
  - *Là gì:* Nhánh tích chập $1 \times 1$ kết hợp Softmax thứ hai tập trung vào các đường biên và mốc hình học (khung thành, vạch $16\text{m}50$).
  - *Tác dụng / Giải quyết vấn đề gì:* Phân định ranh giới không gian, giúp mô hình phân biệt chuẩn xác giữa pha phạm lỗi thông thường (`Foul` ngoài cấm địa) và quả phạt đền (`Penalty` bên trong cấm địa).
* **Chiếu tuyến tính dung hợp ($[B, 350, 512]$):**
  - *Là gì:* Phép ghép nối vector đặc trưng từ 2 Head và chiếu tuyến tính về chiều ẩn $d = 512$, phục hồi trục thời gian.
  - *Tác dụng / Giải quyết vấn đề gì:* Kết hợp đồng thời thông tin động tác của cầu thủ và vị trí địa lý sân thành một chuỗi đặc trưng thời gian duy nhất.

---

### BƯỚC 5: Mô Hình Hóa Thời Gian Đa Tầng Thứ Bậc (Temporal SGP 1D U-Net)
* **1D SGP Encoder (Cấp độ Động học Cục bộ 7.0s = 88 frames):**
  - *Là gì:* Các khối tích chập 1D Scalable-Granularity Perception nén dần trục thời gian qua 2 lần giảm mẫu ($350 \to 175 \to 88$ tokens).
  - *Tác dụng / Giải quyết vấn đề gì:* Nắm bắt các vi động tác cơ học diễn ra chớp nhoáng (vung chân dứt điểm, va chạm phạm lỗi, tiếng còi của trọng tài).
* **Bottleneck & 1D SGP Decoder (Cấp độ Bối cảnh Chiến thuật Vĩ mô 28.0s):**
  - *Là gì:* Tầng thắt cổ chai mở rộng trường tiếp nhận bao trọn $28.0\text{s}$, kết hợp các khối giải nén đưa chuỗi từ $88 \to 175 \to 350$ tokens.
  - *Tác dụng / Giải quyết vấn đề gì:* Nhận diện cấu trúc chiến thuật dài hạn (chuỗi phản công, pha dàn xếp đá phạt), tránh việc mô hình bị giới hạn tầm nhìn trong các clip ngắn.
* **Đường truyền tắt (Skip Connections) & Bảo toàn độ phân giải 80ms/frame:**
  - *Là gì:* Các đường truyền kết nối trực tiếp từ các tầng Encoder sang tầng Decoder tương ứng.
  - *Tác dụng / Giải quyết vấn đề gì:* Tránh hiện tượng nhòe thời gian (*temporal smearing*) thường gặp ở các mạng hồi quy (RNN/GRU), đảm bảo chuỗi đặc trưng đầu ra giữ đúng độ phân giải gốc $80\text{ms}$ để xác định mốc thời gian chuẩn xác.

---

### BƯỚC 6: Đầu Dự Đoán Đa Nhiệm (Dual Prediction Heads) & Hàm Mất Mát
* **Nhánh Phân loại Điểm rơi Spotting Head (17 kênh Sigmoid độc lập):**
  - *Là gì:* Tầng tích chập 1D xuất ra ma trận xác suất $P \in [0, 1]^{B \times 350 \times 17}$ qua hàm kích hoạt Sigmoid độc lập.
  - *Tác dụng / Giải quyết vấn đề gì:* Mô hình hóa bài toán Đa nhãn thời gian (Temporal Multi-label). Bắt trọn các **chùm sự kiện dồn dập ($25\% \le 3.61\text{s}$)**, loại bỏ hoàn toàn hạn chế loại trừ lẫn nhau của hàm Softmax khi nhiều sự kiện cùng xảy ra sát nhau.
* **Nhánh Hồi quy Vi sai Thời gian Displacement Head (17 kênh Tanh):**
  - *Là gì:* Tầng tích chập 1D dự đoán độ lệch tương đối $\Delta t \in [-1, +1]$ so với tâm khung hình.
  - *Tác dụng / Giải quyết vấn đề gì:* Tinh chỉnh mốc thời gian sự kiện đạt độ chính xác dưới cấp độ khung hình (sub-frame $< 80\text{ms}$).
* **Hàm mất mát Soft-Gaussian Weighted Focal Loss ($\mathcal{L}_{\text{spot}}$):**
  - *Là gì:* Hàm mất mát kết hợp Focal Loss ($\gamma = 2.0$) với nhãn mục tiêu làm mềm theo phân phối Gaussian hình chuông có bán kính thích ứng theo 4 nhóm vật lý ($\sigma_c \in \{1.0, 1.5, 3.0, 5.0\}$ frames) và mặt nạ mù $\mathcal{M}_{t, c}$.
  - *Tác dụng / Giải quyết vấn đề gì:* Hóa giải bẫy trừng phạt oan khi mô hình dự đoán lệch chỉ $40\text{ms}$ do độ trễ sinh lý con người; triệt tiêu dao động gradient; cân bằng tỷ số mất cân bằng lớp cực đoan ($691.52\times$) và sự áp đảo của mẫu âm nền ($78\% - 82\%$).
* **Hàm mất mát Hồi quy Vi sai Smooth L1 ($\mathcal{L}_{\text{disp}}$):**
  - *Là gì:* Hàm mất mát Smooth L1 chỉ kích hoạt tại các vị trí lân cận sự kiện (nơi có nhãn mềm Gaussian $y^* > 0.1$).
  - *Tác dụng / Giải quyết vấn đề gì:* Khóa nhánh Displacement ở các vùng nền không có sự kiện, hướng dẫn nhánh hồi quy hội tụ chuẩn xác về đỉnh thời gian thực của hành động.

---

### BƯỚC 7: Giải Mã Chốt Nhãn Trung Tâm & Bộ Lọc Hậu Xử Lý Nhân Quả
* **Giải mã Chốt nhãn Trung tâm (Center-Valid Stride Decoding):**
  - *Là gì:* Cơ chế chỉ chốt kết quả dự đoán cho 12 frames ($1.0\text{s}$) nằm ở chính giữa tâm cửa sổ trượt $28.0\text{s}$ ($[t - 0.5\text{s}, t + 0.5\text{s}]$).
  - *Tác dụng / Giải quyết vấn đề gì:* Tận dụng tối đa ưu thế nhìn hai chiều của vùng đệm 5 phút; đảm bảo mọi sự kiện khi chốt nhãn đều đã được quan sát đầy đủ bối cảnh quá khứ ($13.5\text{s}$) và tương lai ($13.5\text{s}$), xóa bỏ hoàn toàn hiện tượng đoán mò khi tình huống chưa ngã ngũ.
* **Tái chấm điểm Nhân quả Markov (Causal Markov Rescoring):**
  - *Là gì:* Thuật toán hiệu chuẩn điểm tin cậy dựa trên ma trận xác suất chuyển tiếp trạng thái $P(E_{t+1} \mid E_t)$ từ thực nghiệm 500 trận.
  - *Tác dụng / Giải quyết vấn đề gì:* Khuếch đại điểm số cho các chuỗi biến cố hợp quy luật bóng đá (Sút trượt $\xrightarrow{81.3\%}$ Bóng ngoài cuộc) và dập tắt các dự đoán phi lý vi phạm luật thi đấu.
* **Triệt tiêu Đỉnh mềm theo thời gian (Temporal Soft-NMS):**
  - *Là gì:* Thuật toán triệt tiêu các đỉnh dự đoán lân cận trong bán kính $1.0$ giây bằng cách hạ điểm tin cậy thay vì xóa cứng.
  - *Tác dụng / Giải quyết vấn đề gì:* Loại bỏ hiện tượng một pha bóng bị kích hoạt báo động nhiều lần liên tiếp, đồng thời không triệt tiêu nhầm các sự kiện khác loại diễn ra đồng thời.
* **Tinh chỉnh mốc thời gian sub-frame ($t = (t_{\text{frame}} + \Delta t) \times 0.08\text{s}$):**
  - *Là gì:* Công thức cộng gộp chỉ số frame nguyên với giá trị vi sai dự đoán để xuất ra giây thực tế.
  - *Tác dụng / Giải quyết vấn đề gì:* Xuất ra danh sách bộ ba sự kiện hoàn chỉnh $E = \{(t_k, c_k, s_k)\}$ có độ chuẩn xác thời gian cao nhất phục vụ trực tiếp cho module sinh bình luận giọng nói phía sau.

