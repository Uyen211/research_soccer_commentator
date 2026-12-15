# BÁO CÁO PHÂN TÍCH NGUYÊN NGUYÊN THẤT BẠI TỪNG THÀNH PHẦN V2 & KHÁM NGHIỆM ĐIỂM MÙ TƯ DUY THIẾT KẾ
## Critical Post-Mortem of V2 Draft Architecture: Component-by-Component Failure Analysis, Data Mismatch & Epistemological Root Causes

> **Vị trí tài liệu:** `overview/result-analyst/v2/v2_draft_component_failure_and_cognitive_audit.md`  
> **Dự án:** SoccerCommentator — VNU-Lab  
> **Tài liệu đối chiếu:**  
> - Báo cáo tổng kết EDA: [overall_dataset_problems_summary.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/overall_dataset_problems_summary.md)  
> - Phân tích sự bất định & nhập nhằng: [ambiguity.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md)  
> - Bản phác thảo V2 sơ bộ: [event_extractor_pipeline_architecture_v2.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v2/event_extractor/event_extractor_pipeline_architecture_v2.md)  
> - Tài liệu tái quy chiếu: [v2_problem_reframing_and_formulation_alignment.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v2/event_extractor/v2_problem_reframing_and_formulation_alignment.md)  
> **Mục tiêu:** Mổ xẻ chi tiết từng vấn đề khách quan được nêu trong Problem Analyst ban đầu, đối chiếu với thành phần giải pháp đã được đề xuất trong bản thảo V2, chỉ ra chính xác tại sao thành phần đó bị sai, và truy nguyên tận gốc các sai lầm trong mô hình tư duy thiết kế (Mental Models) đã sản sinh ra nó.

---

## 📌 BẢN TỔNG HỢP ĐỐI CHIẾU 8 VẤN ĐỀ EDA VÀ SỰ SỤP ĐỔ CỦA CÁC THÀNH PHẦN V2 SƠ BỘ

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                   MA TRẬN MỔ XẺ 8 THÀNH PHẦN V2 DƯỚI GÓC NHÌN PROBLEM ANALYST                          │
├─────────────────────────┬─────────────────────────┬──────────────────────────┬─────────────────────────┤
│ VẤN ĐỀ TỪ PROBLEM       │ THÀNH PHẦN ĐỀ XUẤT      │ TẠI SAO THÀNH PHẦN ĐÓ    │ LỖI TƯ DUY / ĐIỂM MÙ    │
│ ANALYST (EDA GỐC)       │ TRONG BẢN THẢO V2       │ LẠI SAI VÀ THẤT BẠI?     │ SUY LUẬN DẪN ĐẾN SAI LẦM│
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 1. Bóng siêu nhỏ        │ RegNet-Y tích hợp GSF   │ GSF không tăng độ phân   │ Buzzword Reification    │
│    (<0.04%), mờ nhòe,   │ ("Bắt chuyển động bóng  │ giải không gian. Ở 7x12, │ (Thần thánh hóa từ khóa │
│    tiêu biến qua CNN.   │ và chi dưới").          │ bóng < 0.38 cell, biến   │ SOTA mà quên số học     │
│                         │                         │ mất hoàn toàn.           │ không gian).            │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 2. Cỏ xanh >62%-75%,    │ Lưới CoordConv 2x3      │ Camera truyền hình liên  │ Frame-to-World          │
│    Cosine Sim >0.92     │ Sectors cố định trên    │ tục lia và phóng to; tọa │ Conflation (Đồng nhất   │
│    (Sụp đổ biểu diễn).  │ khung hình ảnh.         │ độ ảnh (x, y) không gắn  │ hệ tọa độ ảnh với hệ    │
│                         │                         │ với tọa độ sân cỏ.       │ tọa độ thế giới thực).  │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 3. Mất cân bằng cực đại │ Trọng số α_c lớn        │ Trên batch nhỏ, mẫu hiếm │ Isolated Univariate     │
│    (IR = 691.52x) và    │ kết hợp chia loss cho   │ tạo xung gradient cực lớn│ Optimization (Tối ưu    │
│    87.7% Background.    │ N_pos.                  │ phá vỡ các trọng số khác │ đơn biến cục bộ làm vỡ  │
│                         │                         │ của AdamW.               │ tính ổn định hệ thống). │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 4. Nhập nhằng nhãn      │ Gán Sector 1 và 3 là    │ Nhãn Penalty trong       │ Domain Inattention      │
│    Foul vs Penalty      │ vòng cấm để kích hoạt   │ SoccerNet gán ở cú sút   │ (Không đọc quy chuẩn    │
│    (Hành động giống hệt)│ nhãn Penalty.           │ đền 11m, KHÔNG gán ở lúc │ gán nhãn thực tế của    │
│                         │                         │ bị đốn ngã trong cấm địa!│ tập dữ liệu).           │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 5. Nhập nhằng dứt điểm  │ Dự đoán cửa sổ động     │ SoccerNet là Action      │ Data Hallucination /    │
│    (Shots on vs off     │ (w_pre, w_post) và tối  │ Spotting (chỉ có nhãn 1  │ Cognitive Projection    │
│    vs Goal Cosine 0.992)│ ưu bằng hàm GIoU Loss.  │ điểm), KHÔNG CÓ nhãn     │ (Bóp méo bản chất bài   │
│                         │                         │ khoảng để tính GIoU!     │ toán theo công cụ).     │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 6. Chùm sự kiện dồn dập │ Dynamic Soft-NMS lấy    │ Khi mạng đoán span lớn,  │ Unbounded Coupling      │
│    (25% ≤ 3.6s) và      │ bán kính suy giảm tỷ lệ │ Soft-NMS biến thành "hố  │ Fallacy (Móc nối biến   │
│    chuỗi Markov.        │ theo độ rộng span W.    │ đen" xóa sạch toàn bộ    │ bất định vào cơ chế lọc │
│                         │                         │ sự kiện thật kế cận.     │ mà thiếu bộ phanh).     │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 7. Độ dài sự kiện biến  │ Chia thành 3 tầng tĩnh  │ Vẫn là chia hộp nhân     │ Pseudosolution of       │
│    thiên (0.3s đến 20s) │ P1, P2, P3 và dùng      │ tạo; sự kiện nằm ở ranh  │ Categorization (Ngụy    │
│    làm ô nhiễm thông tin│ Learnable Scale Router. │ giới tầng bị phân mảnh   │ biện phân loại rời rạc  │
│                         │                         │ gradient.                │ hóa trên đại lượng đo). │
├─────────────────────────┼─────────────────────────┼──────────────────────────┼─────────────────────────┤
│ 8. Mù thị giác          │ Đặt trọng số loss = 0   │ Đúng khi train, nhưng mù │ Equating Filtering      │
│    (not shown 17.81%)   │ trên các mẫu not shown. │ khi inference; bỏ sót    │ with Solving (Đồng nhất │
│    ở Kick-off, Clear.   │                         │ 72.6% giao bóng sau bàn  │ việc lọc bỏ dữ liệu với │
│                         │                         │ thắng mà không bù đắp.   │ việc giải quyết bài toán)│
└─────────────────────────┴─────────────────────────┴──────────────────────────┴─────────────────────────┘
```

---

# 🔬 PHÂN TÍCH CHI TIẾT TỪNG TRƯỜNG HỢP CỤ THỂ

---

### VẤN ĐỀ 1: QUẢ BÓNG SIÊU NHỎ ($<0.04\%$) VÀ MỜ NHÒE BIẾN MẤT QUA CNN
* **Hiện tượng trong Problem Analyst (Part 3 EDA):** Trên khung hình $398 \times 224$, quả bóng chỉ có kích thước $12 \times 14$ pixels. Khi cầu thủ sút mạnh, bóng bay với vận tốc $>100\text{ km/h}$, bị nhòe chuyển động (*motion blur*) thành một vệt mờ trong suốt. Qua các tầng tích chập nén của mạng nơ-ron ($\div 32$), quả bóng co lại còn $\approx 0.38$ điểm ảnh trên feature map, hoàn toàn tiêu biến vào nền.
* **Thành phần được V2 sơ bộ đề xuất:** Sử dụng **RegNet-Y kết hợp Gate-Shift-Fuse (GSF)** và lập luận rằng: *"GSF sẽ bắt được chuyển động của quả bóng và chi dưới cầu thủ"*.
* **Tại sao thành phần này lại sai?**  
  Module GSF là một kỹ thuật dịch chuyển một phần tư kênh đặc trưng ($C/4$) sang các frame lân cận để mô phỏng tương tác thời gian. **GSF hoàn toàn không làm tăng độ phân giải không gian của mạng.**
  - Khi quả bóng đã bị thu nhỏ xuống dưới $1$ cell ở tầng sâu ($7 \times 12$), việc dịch chuyển kênh chỉ dịch chuyển... các vector nền cỏ đã nuốt chửng quả bóng.
  - GSF không có phép màu nào để "tái tạo" lại thông tin điểm ảnh đã bị mất qua 4 tầng pooling.
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Căn bệnh "Thần thánh hóa từ khóa SOTA" (Buzzword Reification):**  
  Người thiết kế đọc bài báo T-DEED thấy GSF vô địch giải bóng đá, liền lập tức gán ghép cho GSF một công năng thần thánh: *"Có GSF thì sẽ bắt được bóng"*. Người thiết kế đã bỏ qua phép toán số học không gian cơ bản nhất: $\frac{12\text{px}}{32} = 0.375\text{ cell} < 1\text{ cell}$.

---

### VẤN ĐỀ 2: NỀN CỎ XANH $>62\%-75\%$ VÀ COSINE SIMILARITY $>0.92$ (SỤP ĐỔ BIỂU DIỄN)
* **Hiện tượng trong Problem Analyst (Part 4 EDA):** Mặt cỏ chiếm phần lớn diện tích. Năng lượng điểm ảnh của màu xanh lá cây áp đảo toàn bộ tín hiệu của 22 cầu thủ. Độ tương đồng Cosine giữa gần như mọi cặp frame đều $> 0.92$, khiến không gian biểu diễn bị sụp đổ (Representation Collapse).
* **Thành phần được V2 sơ bộ đề xuất:** Thêm **CoordConv $(x, y) \in [-1, 1]$** và chia ảnh thành **Lưới $2 \times 3$ Sectors** cố định trên khung hình.
* **Tại sao thành phần này lại sai?**  
  Giải pháp này dựa trên một giả định ngây thơ: Coi camera truyền hình bóng đá giống như một **camera an ninh (Static Surveillance Camera)** gắn cố định trên cột điện.
  - Trong thực tế, máy quay truyền hình liên tục **Lia máy (Pan), Nghiêng (Tilt) và Phóng to (Zoom)** theo quả bóng.
  - Khi máy quay lia sang cánh trái, vùng cấm địa nằm ở giữa màn hình. Khi máy quay zoom cận cảnh vào một pha tranh chấp ở giữa sân, toàn bộ 6 ô sector đều chỉ là mặt cỏ xanh!
  - Tọa độ $(x, y)$ trên bức ảnh hoàn toàn không có mối liên hệ cố định nào với tọa độ $(X, Y)$ trên mặt sân cỏ thực tế.
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Cạm bẫy "Đồng nhất Hệ tọa độ Quan sát với Hệ tọa độ Thế giới" (Frame-to-World Conflation):**  
  Người thiết kế ngồi nhìn một bức ảnh tĩnh chụp toàn cảnh từ trên cao, thấy góc trái màn hình là vòng cấm địa, nên suy diễn rằng: *"Cứ góc trái màn hình là vòng cấm địa"*. Đây là lỗi tư duy bỏ qua tính tương đối của chuyển động quang học (Camera Motion Dynamics).

---

### VẤN ĐỀ 3: MẤT CÂN BẰNG LỚP CỰC ĐẠI ($IR = 691.52\times$) VÀ BACKGROUND $87.7\%$
* **Hiện tượng trong Problem Analyst (Part 1-2 EDA):** Sự kiện `Ball out of play` xuất hiện $31.810$ lần, trong khi `Yellow->red card` chỉ xuất hiện $46$ lần. Khoảng cách chênh lệch lên tới $691.52$ lần. Trong khi đó, $87.7\%$ thời lượng video là mẫu nền không có sự kiện.
* **Thành phần được V2 sơ bộ đề xuất:** Áp dụng trọng số nghịch đảo $\alpha_c = \sqrt{N_{\max}/N_c}$ và chia mẫu số loss cho $N_{\text{pos}}$.
* **Tại sao thành phần này lại sai (mặt trái số học)?**  
  Về mặt lý thuyết, công thức này đúng hướng. Nhưng khi ghép nối vào hệ thống thực tế huấn luyện với **Mini-batch nhỏ** (do giới hạn VRAM GPU 16GB):
  - Lớp cực hiếm có $\alpha_c \approx 15.6$. Trong hàng trăm batch, lớp này không xuất hiện, gradient của nó bằng 0.
  - Bỗng nhiên ở batch thứ 80, xuất hiện một ca thẻ phạt. Lỗi dự đoán của ca này bị nhân vọt lên $15.6$ lần kết hợp với Focal Loss, tạo ra một **Cú sốc Gradient (Gradient Spike)** khổng lồ.
  - Vector gradient đột biến này đá văng các trọng số của bộ tối ưu AdamW ra khỏi vùng cực tiểu hội tụ, gây ra hiện tượng mất ổn định và làm hỏng khả năng nhận diện của các lớp khác vừa học được.
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Tối ưu hóa đơn biến cục bộ (Isolated Univariate Optimization):**  
  Chỉ tập trung suy nghĩ vào việc: *"Làm sao để tăng tín hiệu cho lớp hiếm?"* mà không đặt nó vào bài toán tối ưu hóa ngẫu nhiên (Stochastic Optimization) với mini-batch nhỏ, không lường trước hiện tượng phương sai gradient bùng nổ khi gặp ngoại lai.

---

### VẤN ĐỀ 4: NHẬP NHẰNG NHÃN CÙNG ĐỘNG TÁC NHƯNG KHÁC VỊ TRÍ (`Foul` vs `Penalty`)
* **Hiện tượng trong Problem Analyst (Part 4 EDA & Ambiguity):** Động tác xoạc bóng, ngáng chân, kéo áo giữa một pha phạm lỗi thông thường (`Foul`) và một quả phạt đền (`Penalty`) có hình thái cử động cơ thể giống nhau $100\%$. Khác biệt duy nhất là vị trí xảy ra nằm trong hay nằm ngoài vạch $16\text{m}50$.
* **Thành phần được V2 sơ bộ đề xuất:** Gán Sector 1 và Sector 3 trên lưới ảnh làm đại diện cho vòng cấm địa để mô hình phân biệt `Penalty`.
* **Tại sao thành phần này lại sai hoàn toàn?**  
  Nó sai ở hai tầng bản chất:
  1. *Tầng thị giác:* Như đã phân tích ở Vấn đề 2, camera lia máy khiến Sector 1 không còn là vòng cấm.
  2. *Tầng quy chuẩn dữ liệu (Cực kỳ nghiêm trọng):* **Trong bộ dữ liệu SoccerNet-v2, sự kiện `Penalty` KHÔNG HỀ ĐƯỢC GÁN VÀO LÚC CẦU THỦ BỊ ĐỐN NGÃ TRONG VÒNG CẤM!**
     - SoccerNet gán nhãn `Penalty` vào **thời điểm cầu thủ đặt bóng và vung chân sút quả phạt đền từ chấm 11m** (thường diễn ra sau pha phạm lỗi $1 - 2$ phút tranh cãi)!
     - Còn thời điểm cầu thủ bị ngã trong vòng cấm chỉ được gán nhãn là một pha `Foul` thông thường!
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Không chịu đọc kỹ quy chuẩn nhãn của Dataset (Domain Inattention):**  
  Người thiết kế ngồi trong phòng máy lạnh tự suy diễn ra "luật bóng đá theo trí tưởng tượng của mình" (cho rằng Penalty phải là lúc bị ngã), mà không chịu mở tệp JSON và video thực tế lên để xem người gán nhãn SoccerNet thực sự bấm nút ở giây nào!

---

### VẤN ĐỀ 5: NHẬP NHẰNG DỨT ĐIỂM (`Shots on` vs `Shots off` vs `Goal` CÓ COSINE $0.992$)
* **Hiện tượng trong Problem Analyst (Part 4 EDA & Ambiguity):** Tại thời điểm chân tiếp xúc bóng ($t_0$), động tác vung chân của cú sút thành bàn, sút trúng đích bị đẩy ra và sút chệch cột dọc là đồng nhất $100\%$. Khác biệt duy nhất nằm ở quỹ đạo bóng bay $1.5 - 3.0\text{s}$ ở phía sau.
* **Thành phần được V2 sơ bộ đề xuất:** Thiết kế đầu ra dự đoán Cửa sổ động $(\hat{w}^{\text{pre}}, \hat{w}^{\text{post}})$ và tối ưu hóa bằng hàm **1D Temporal Generalized IoU Loss ($\mathcal{L}_{\text{span}}$)**.
* **Tại sao thành phần này lại sai?**  
  Đây là sai lầm phương pháp luận nghiêm trọng nhất của bản thảo V2:
  - **SoccerNet-v2 là bài toán Action Spotting (chỉ có 1 mốc timestamp duy nhất), hoàn toàn KHÔNG CÓ nhãn đoạn bắt đầu $t_{\text{start}}$ và kết thúc $t_{\text{end}}$.**
  - Hàm loss GIoU bắt buộc phải có một khoảng Ground-Truth $\mathbf{I}^* = [s^*, e^*]$ để tính toán diện tích giao nhau và bao lồi. Vì tập dữ liệu không có nhãn này, hàm $\mathcal{L}_{\text{span}}$ hoàn toàn không thể tính toán được!
  - Để có thể chạy được, kỹ sư sẽ buộc phải tự bịa ra các con số cứng (ví dụ: bịa rằng sút bóng dài 2s, phạt góc dài 15s) $\implies$ **Lại quay về đúng cái bẫy gán cứng của V1!**
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Bóp méo bản chất bài toán theo công cụ yêu thích (Cognitive Projection):**  
  Người thiết kế bị ám ảnh bởi câu hỏi "làm sao để xử lý cửa sổ dài ngắn khác nhau" nên đã tự ý vay mượn công cụ của bài toán khác (Temporal Action Detection / Object Detection Bounding Box) và phóng chiếu nó vào bài toán Action Spotting, tự tạo ra một bài toán không có dữ liệu giám sát.

---

### VẤN ĐỀ 6: CHÙM BIẾN CỐ DỒN DẬP ($25\% \le 3.6\text{s}$) VÀ CHUỖI NHÂN QUẢ MARKOV
* **Hiện tượng trong Problem Analyst (Part 4 & 5 EDA):** Bóng đá có tính dồn dập cao: Sút bóng $\to$ Thủ môn đẩy ra diễn ra trong $0.5\text{s}$; Phạm lỗi $\to$ Rút thẻ vàng trong $1.1\text{s}$.
* **Thành phần được V2 sơ bộ đề xuất:** Dynamic Soft-NMS tự động lấy độ rộng cửa sổ động $\hat{W}$ làm bán kính suy giảm Gaussian.
* **Tại sao thành phần này lại sai?**  
  Trong quá trình huấn luyện ban đầu, khi mô hình chưa hội tụ, giá trị $\hat{W}$ dự đoán ra sẽ bị rung sai lớn.
  - Nếu mô hình vô tình dự đoán một sự kiện có $\hat{W} = 15.0\text{ giây}$, bán kính suy giảm của Soft-NMS sẽ lan rộng ra $\pm 15\text{ giây}$.
  - Thuật toán Soft-NMS lúc này biến thành một **"Hố đen triệt tiêu" (Suppression Black Hole)**: Nó quét sạch toàn bộ các dự đoán thật khác nằm trong bán kính 15 giây đó. Pha bóng thứ hai trong chuỗi dồn dập (ví dụ: cú sút bồi cách đó 1.5s) sẽ bị xóa sổ hoàn toàn khỏi kết quả nghiệm thu!
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Móc nối trực tiếp biến số bất định mà thiếu bộ phanh bảo vệ (Unbounded Coupling Fallacy):**  
  Cho phép một biến số đầu ra chưa được kiểm chứng ($\hat{W}$) trực tiếp điều khiển một cơ chế hậu xử lý mang tính sống còn (Soft-NMS) mà không đặt bất kỳ một ngưỡng chặn an toàn vật lý nào.

---

### VẤN ĐỀ 7: ĐỘ DÀI BIẾN THIÊN (0.3s ĐẾN 20s) VS Ô NHIỄM THÔNG TIN RÁC
* **Hiện tượng trong Problem Analyst (Part 5 EDA):** Cú sút chỉ diễn ra trong $0.3\text{s}$, nhưng pha bóng chết kéo dài $20\text{s}$. Cửa sổ cứng 28s nhồi $93\%$ thông tin rác vào cú sút làm phân tán sự chú ý.
* **Thành phần được V2 sơ bộ đề xuất:** Băm nhỏ dòng thời gian thành 3 tầng tĩnh cố định: P1 ($0.3 - 1.5\text{s}$), P2 ($1.5 - 5\text{s}$), P3 ($5 - 20\text{s}$) và dùng Learnable Scale Router để chọn tầng.
* **Tại sao thành phần này lại sai?**  
  Bản chất của P1, P2, P3 **vẫn là các cửa sổ tĩnh nhân tạo**.
  - Nếu một pha bóng kéo dài $1.4\text{s}$ hay $1.6\text{s}$, nó rơi đúng vào ranh giới chia cắt giữa P1 và P2. Gradient bị phân mảnh, mạng router bị bối rối giữa hai quyết định rời rạc.
  - Nó làm tăng gấp 3 lần số lượng tham số của đầu dự đoán và tạo ra thêm một bài toán phân loại phụ (Router Loss) không cần thiết.
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Ngụy biện phân loại rời rạc hóa (Pseudosolution of Categorization):**  
  Khi đối mặt với một đại lượng biến thiên liên tục trong tự nhiên (độ dài thời gian của hành vi), phản xạ lười biếng của người thiết kế là chia nó thành các ngăn tủ rời rạc (P1, P2, P3) rồi tự huyễn hoặc rằng mình đã giải quyết xong bài toán liên tục.

---

### VẤN ĐỀ 8: MÙ THỊ GIÁC KHI TIVI KHÔNG CHIẾU TỚI SỰ KIỆN (`not shown` $17.81\%$)
* **Hiện tượng trong Problem Analyst (Part 7 EDA):** $72.6\%$ pha giao bóng (`Kick-off`) và $54.5\%$ pha phá bóng (`Clearance`) không hề xuất hiện trên tivi do máy quay bận chiếu cận cảnh HLV, ăn mừng hoặc quay chậm.
* **Thành phần được V2 sơ bộ đề xuất:** Đặt cờ $v_i = 0$ để triệt tiêu loss trên các mẫu `not shown` trong quá trình huấn luyện.
* **Tại sao thành phần này chưa trọn vẹn?**  
  Việc đặt $v_i = 0$ khi huấn luyện là hoàn toàn chính xác để bảo vệ mô hình thị giác không bị nhiễm độc dữ liệu. Nhưng **ở pha suy luận (Inference), mô hình thị giác sẽ hoàn toàn bị "mù" trước $72.6\%$ các pha giao bóng**:
  - Khán giả xem truyền hình thấy đội nhà bị thủng lưới, sau đó trận đấu tiếp diễn mà hệ thống bình luận AI hoàn toàn im lặng, không biết rằng trận đấu đã được giao bóng lại!
  - Chỉ lọc bỏ dữ liệu mà không xây dựng cơ chế suy diễn trạng thái logic (State-machine deduction) là bỏ quên một phần yêu cầu của bài toán bình luận tự động.
* **Tư duy sai lầm dẫn đến giải pháp này:**  
  **Đồng nhất việc loại bỏ dữ liệu với việc giải quyết bài toán (Equating Filtering with Solving):**  
  Thỏa mãn với việc "lọc sạch dữ liệu để loss đẹp", nhưng quên mất mục tiêu tối thượng của hệ thống là phục vụ người nghe bình luận xuyên suốt trận đấu.

---

## 💡 BÀI HỌC TỔNG KẾT: SỰ THỨC TỈNH TRONG PHƯƠNG PHÁP LUẬN THIẾT KẾ AI

Khám nghiệm 8 thất bại trên cho ta thấy một chân lý sâu sắc:
> **Mọi sự phức tạp hóa quá mức trong kiến trúc mô hình đều bắt nguồn từ việc KHÔNG HIỂU RÕ BẢN CHẤT DỮ LIỆU VÀ ĐỀ BÀI.**

Khi ta:
1. Hiểu rằng SoccerNet là bài toán **Point Spotting**, ta sẽ không bao giờ phát minh ra hàm GIoU loss cho cửa sổ động.
2. Hiểu rằng camera truyền hình **liên tục lia máy**, ta sẽ không bao giờ áp đặt lưới CoordConv cố định trên ảnh.
3. Hiểu rằng thời gian trong mạng nơ-ron được giải quyết bằng **Receptive Field đa tầng tự nhiên**, ta sẽ không bao giờ phải băm video thành các hộp cứng 28s hay các tầng nhân tạo P1/P2/P3.

Đây chính là tài sản trí tuệ lớn nhất giúp chúng ta định hình lại một kiến trúc V2 đích thực: **Đơn giản, Đúng bản chất toán học, và Trung thành tuyệt đối với Problem Formulation.**

