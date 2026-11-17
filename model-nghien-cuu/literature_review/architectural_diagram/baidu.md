# GIẢI THÍCH CHI TIẾT TỪNG KHỐI TRONG SƠ ĐỒ KIẾN TRÚC BAIDU SOCCER (`baidu.drawio`)

Tài liệu này giải thích chi tiết và trực quan **từng khối một** có mặt trên sơ đồ kiến trúc [**`baidu.drawio`**](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/architectural_diagram/baidu.drawio) (Đội Quán quân SoccerNet-v2 Challenge tại CVPR 2021 ActivityNet Workshop - bài báo khoa học `2106.14447v1.pdf`).

---

## 1. TỔNG QUAN HỆ THỐNG: MÔ HÌNH HAI GIAI ĐOẠN THỐNG NHẤT (TWO-STAGE PARADIGM)

Sơ đồ được tổ chức thành 3 phân khu chức năng lớn (Swimlanes), kết nối chặt chẽ theo luồng dữ liệu liên hoàn:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ GIAI ĐOẠN 1: TRÍCH XUẤT ĐẶC TRƯNG NGỮ NGHĨA ĐA MÔ HÌNH (STAGE 1 · FEATURE EXTRACTION)   │
│ Video 90 phút ──► Snippets 5s ──► 5 Backbone Video Action Recognition ──► Concat & L2 │
│ ──► KHO ĐẶC TRƯNG BAIDU SOCCER EMBEDDINGS (Ma trận [T_match, 8576-d] tại 1 fps)         │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │ Phân phối Embeddings
                    ┌──────────────────────┴──────────────────────┐
                    ▼                                             ▼
┌─────────────────────────────────────────┐ ┌────────────────────────────────────────────┐
│ GIAI ĐOẠN 2A: ĐỊNH VỊ HÀNH ĐỘNG         │ │ GIAI ĐOẠN 2B: ĐỊNH VỊ PHA PHÁT LẠI         │
│ (STAGE 2A · ACTION SPOTTING)            │ │ (STAGE 2B · REPLAY GROUNDING)              │
│                                         │ │                                            │
│ • Chunking 7 giây ([B, 7, 8576])        │ │ • Cặp đặc trưng [Ứng viên 30s + Replay]    │
│ • Mix-up Data Augmentation              │ │ • Mã hóa vị trí Sine/Cosine                │
│ • Mã hóa vị trí Sine/Cosine             │ │ • 4-Layer Transformer Encoder              │
│ • 3-Layer Transformer Encoder (d=64)    │ │ • Đầu ra kép: Replay Prob + Offset         │
│ • 18-class Sigmoid Head (BCELoss)       │ │ • Lọc thời gian ngưỡng 120s                │
│ • Temporal NMS (Cửa sổ 20s)             │ │ • HỢP NHẤT CHÉO NHIỆM VỤ (CROSS-TASK)      │
│ ──► MỐC 17 SỰ KIỆN BÓNG ĐÁ              │ │ • Ensemble Cmn + Transformer & NMS (25s)   │
│     (74.84% Average-mAP)                │ │ ──► MỐC THỜI GIAN PHA BÓNG GỐC TRÊN SÂN    │
│            │                            │ │     (71.90% Average-AP)                    │
│            └────────────────────────────┼─┼─────► (Trợ lực nhận dạng pha Replay)       │
└─────────────────────────────────────────┘ └────────────────────────────────────────────┘
```

---

# GIAI ĐOẠN 1: TRÍCH XUẤT ĐẶC TRƯNG ĐA MÔ HÌNH & KHO BAIDU SOCCER EMBEDDINGS (`ST1_SWIM`)

Phân khu này giải quyết nhược điểm chí mạng của các đặc trưng 2D tĩnh (ResNet ImageNet) bằng cách xây dựng một biểu diễn video đa chiều giàu tính động học.

---

### 1. `Soccer Broadcast Videos` (ID: `S1_V_IN`)
- **Nó là gì:** Tệp video phát sóng truyền hình đầy đủ của một trận đấu bóng đá (thời lượng $\sim 90$ phút, chia làm 2 hiệp).
- **Hoạt động như thế nào:** Video được chuẩn hóa ở định dạng chất lượng thấp (LQ) độ phân giải $398 \times 224$ pixels tại tốc độ $25$ khung hình/giây (fps) từ tập dữ liệu SoccerNet-v2 (500 trận) và tập dữ liệu mở rộng LaLiga (77 trận). Đây là luồng hình ảnh thô ban đầu, chưa qua cắt tỉa hay xử lý.

---

### 2. `Temporal Snippet Generation` (ID: `S1_SNIP_GEN`)
- **Nó là gì:** Khối tiền xử lý tạo tập dữ liệu đoạn trích phụ trợ (Auxiliary Snippet Dataset) phục vụ huấn luyện tinh chỉnh.
- **Hoạt động như thế nào:** 
  - Khối này quét qua video và cắt các đoạn video ngắn có độ dài cố định đúng **5 giây** ($125$ khung hình tại $25$ fps).
  - Điểm tâm của mỗi đoạn trích được đặt chính xác vào mốc thời gian của một trong **17 sự kiện bóng đá mục tiêu** (Bàn thắng, Thẻ vàng, Thẻ đỏ, Phạm lỗi, Phạt góc, Thay người...).
  - Đồng thời, trích xuất ngẫu nhiên các đoạn 5 giây ở những khoảng thời gian không có sự kiện để tạo thành **lớp Nền (Background)**.
  - **Đầu ra:** Tập dữ liệu phân loại hành động gồm 18 lớp dùng để huấn luyện 5 mô hình thị giác ở khối tiếp theo.

---

### 3. `Temporal Sliding Window` (ID: `S1_SLIDE_WIN`)
- **Nó là gì:** Bộ trượt thời gian phục vụ trích xuất đặc trưng trên toàn bộ trận đấu 90 phút.
- **Hoạt động như thế nào:** 
  - Sau khi các mô hình thị giác đã được huấn luyện xong, khối này trượt dọc trận đấu với tần số lấy mẫu đều đặn **1 fps** (mỗi giây trích một đoạn ngữ cảnh 5s: $[t - 2.5s, t + 2.5s]$).
  - Biến toàn bộ video dài thành một dòng dữ liệu gồm hàng nghìn đoạn clip 5 giây liên tiếp, sẵn sàng đưa vào các mô hình trích xuất.

---

### 4. `TPN (Temporal Pyramid Network)` (ID: `S1_M_TPN`)
- **Nó là gì:** Mô hình nhận dạng hành động dựa trên mạng Kim tự tháp thời gian, dùng xương sống ResNet-101 / ResNet-50 tiền huấn luyện trên Kinetics-400.
- **Hoạt động như thế nào:** 
  - TPN tích hợp thông tin thị giác ở nhiều dải tốc độ chuyển động khác nhau tại cấp độ đặc trưng (nắm bắt cả những pha bứt tốc nhanh của cầu thủ lẫn nhịp di chuyển chậm quan sát).
  - **Đầu ra:** Vector đặc trưng ngữ nghĩa kích thước **2048 chiều ($2048$-d)** cho mỗi giây video.

---

### 5. `GTA (Global Temporal Attention)` (ID: `S1_M_GTA`)
- **Nó là gì:** Mô hình nhận dạng hành động với cơ chế chú ý thời gian toàn cục, dùng xương sống SlowFast ResNet-50 tiền huấn luyện trên Kinetics-400.
- **Hoạt động như thế nào:** 
  - Tách biệt hoàn toàn việc tính toán chú ý không gian (spatial) và chú ý thời gian (temporal). Nhờ đó, nó nhận biết được sự tương tác giữa các cầu thủ và quả bóng trên quy mô toàn sân bóng.
  - **Đầu ra:** Vector đặc trưng kích thước **2048 chiều ($2048$-d)**.

---

### 6. `VTN (Video Transformer Network)` (ID: `S1_M_VTN`)
- **Nó là gì:** Mô hình nhận dạng hành động xây dựng thuần túy trên kiến trúc Transformer, sử dụng ViT-Base tiền huấn luyện trên Kinetics-400.
- **Hoạt động như thế nào:** 
  - VTN áp dụng cơ chế tự chú ý (Self-Attention) trực tiếp trên chuỗi biểu diễn khung hình, cho tốc độ xử lý nhanh hơn các mạng tích chập 3D và học được phụ thuộc thời gian rộng.
  - **Đầu ra:** Vector đặc trưng kích thước **384 chiều ($384$-d)**.

---

### 7. `irCSN (Interaction-reduced CSN)` (ID: `S1_M_CSN`)
- **Nó là gì:** Mạng tích chập 3D phân tách kênh (Channel-Separated Network), dùng xương sống ResNet-152 tiền huấn luyện trên tập dữ liệu video khổng lồ IG-65M và Kinetics-400.
- **Hoạt động như thế nào:** 
  - Tách tích chập 3D thành 2 bước riêng: tương tác kênh 1D và tương tác không-thời gian 3D. Cấu trúc này tạo hiệu ứng điều chuẩn tự nhiên, giảm overfitting và nắm bắt cực tốt các pha va chạm cơ học.
  - **Đầu ra:** Vector đặc trưng kích thước **2048 chiều ($2048$-d)**.

---

### 8. `I3D-Slow (SlowFast Spatial Pathway)` (ID: `S1_M_I3D`)
- **Nó là gì:** Nhánh "chậm" (Slow pathway) trong kiến trúc SlowFast trích xuất từ mạng I3D, dùng ResNet-101 tiền huấn luyện trên OmniSource.
- **Hoạt động như thế nào:** 
  - Hoạt động ở tốc độ khung hình thưa để tập trung tối đa năng lực tính toán vào việc trích xuất cấu trúc không gian chi tiết (tư thế cầu thủ, vị trí thủ môn, đường ranh giới vòng cấm).
  - **Đầu ra:** Vector đặc trưng kích thước **2048 chiều ($2048$-d)**.

---

### 9. `Action Fine-tuning & Mega Features Note` (ID: `S1_M_NOTE`)
- **Nó là gì:** Khối giải thích cơ chế huấn luyện tinh chỉnh và tăng cường dữ liệu Mega.
- **Ý nghĩa:** Cả 5 mô hình trên đều được tinh chỉnh phân loại 18 lớp trên tập Snippet bóng đá (đạt Top-1 Accuracy $78\% \sim 82\%$). Khi bổ sung thêm 77 trận LaLiga (tạo thành **Mega Features**), năng lực tổng quát hóa của toàn bộ hệ thống tăng vọt.

---

### 10. `Feature Concatenation Layer` (ID: `S1_FEAT_CONCAT`)
- **Nó là gì:** Tầng ghép kênh đặc trưng đa mô hình theo trục đặc trưng.
- **Hoạt động như thế nào:** 
  - Nhận đồng thời 5 vector đầu ra từ TPN, GTA, VTN, irCSN và I3D-Slow tại từng giây $t$.
  - Thực hiện phép nối tensor (Concatenation):
    $$\mathbf{f}_{\text{concat}} = [\mathbf{f}_{\text{TPN}} \,\|\, \mathbf{f}_{\text{GTA}} \,\|\, \mathbf{f}_{\text{VTN}} \,\|\, \mathbf{f}_{\text{irCSN}} \,\|\, \mathbf{f}_{\text{I3D}}] \in \mathbb{R}^{2048 + 2048 + 384 + 2048 + 2048} = \mathbb{R}^{8576}$$
  - **Đầu ra:** Vector kết hợp toàn diện kích thước **$8576$ chiều** (hoặc $10624$-d nếu dùng đủ 6 mô hình).

---

### 11. `L2 Normalization Layer` (ID: `S1_L2_NORM`)
- **Nó là gì:** Tầng chuẩn hóa chuẩn $L_2$ trên không gian vector.
- **Hoạt động như thế nào:** 
  - Do 5 mô hình có biên độ giá trị khác nhau, khối này chuẩn hóa vector về độ dài đơn vị:
    $$\hat{\mathbf{f}} = \frac{\mathbf{f}_{\text{concat}}}{\|\mathbf{f}_{\text{concat}}\|_2}$$
  - Giúp cân bằng độ lớn gradient, triệt tiêu sự thống trị của một nhánh mạng nhất định và ổn định quá trình tối ưu ở Giai đoạn 2.

---

### 12. `Baidu Soccer Embeddings Hub` (ID: `S1_BAIDU_HUB`)
- **Nó là gì:** Kho lưu trữ đặc trưng chuẩn hóa hoàn chỉnh của toàn bộ trận đấu bóng đá.
- **Hoạt động như thế nào:** 
  - Đại diện cho toàn bộ 90 phút thi đấu dưới dạng một ma trận tensor dày đặc kích thước **$[T_{\text{match}}, 8576]$** (tương ứng khoảng $5400$ vector cho một trận đấu tại tần số 1 fps).
  - Đóng vai trò là đầu vào độc lập, chất lượng cao, cung cấp dữ liệu cho cả hai nhánh bài toán ở Giai đoạn 2A và 2B thông qua các đường truyền dữ liệu lớn.

---

# GIAI ĐOẠN 2A: ĐỊNH VỊ HÀNH ĐỘNG THỜI GIAN QUA TRANSFORMER (`ST2A_SWIM`)

Phân khu này giải quyết bài toán: *Sự kiện gì đã diễn ra và xảy ra chính xác ở giây nào trong trận đấu?*

---

### 13. `Sliding Window Clip Extraction` (ID: `S2A_CLIP`)
- **Nó là gì:** Khối trích xuất đoạn đặc trưng cửa sổ trượt phục vụ định vị hành động.
- **Hoạt động như thế nào:** 
  - Khối này lấy từ Kho Baidu Embeddings các đoạn cửa sổ thời gian có kích thước tối ưu **$T = 7$ giây** (bước trượt $1$ giây).
  - **Kích thước tensor đầu ra:** $[B, 7, 8576]$ ($B$ là Batch size).
  - *Ý nghĩa thực nghiệm:* Kích thước 7s ngắn hơn nhiều so với chuẩn cũ (15s), giúp mô hình tập trung tối đa vào diễn biến tức thời của hành động mà không bị loãng bởi các khung hình xa.

---

### 14. `Mix-up Data Augmentation` (ID: `S2A_MIXUP`)
- **Nó là gì:** Khối tăng cường dữ liệu trộn mẫu ngẫu nhiên (chỉ kích hoạt trong quá trình Huấn luyện).
- **Hoạt động như thế nào:** 
  - Chọn ngẫu nhiên hai đoạn clip $(\mathbf{x}_i, \mathbf{y}_i)$ và $(\mathbf{x}_j, \mathbf{y}_j)$ và trộn chúng theo tỷ lệ nội suy tuyến tính $\lambda \in [0, 1]$:
    $$\tilde{\mathbf{x}} = \lambda \mathbf{x}_i + (1 - \lambda)\mathbf{x}_j, \quad \tilde{\mathbf{y}} = \lambda \mathbf{y}_i + (1 - \lambda)\mathbf{y}_j$$
  - Ngăn ngừa tình trạng ghi nhớ máy móc (overfitting) trên các lớp hành động hiếm gặp (như Thẻ đỏ). Khi Suy luận (Inference), dữ liệu đi thẳng bỏ qua khối này.

---

### 15. `Sine / Cosine Positional Encoding` (ID: `S2A_POS`)
- **Nó là gì:** Bộ nhúng tọa độ thời gian cục bộ dạng sóng hình sin/cosin.
- **Hoạt động như thế nào:** 
  - Bản thân Transformer không biết thứ tự trước sau của 7 bước thời gian. Khối này cộng thêm một vector tọa độ vào đặc trưng:
    $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$
  - Giúp mô hình phân biệt rõ ràng giây thứ nhất (chuẩn bị hành động), giây thứ 4 (tâm điểm tiếp xúc bóng) và giây thứ 7 (kết thúc).

---

### 16. `3-Layer Transformer Encoder` (ID: `S2A_TF_SWIM`, gồm `S2A_TF_L1`, `S2A_TF_L2`, `S2A_TF_L3`)
- **Nó là gì:** Khối mạng Transformer Encoder gồm 3 tầng xếp chồng nối tiếp nhau.
- **Hoạt động như thế nào:** 
  - Mỗi tầng gồm hai phân lớp chính:
    1. **Multi-Head Self-Attention (4 Heads, ẩn số chiều $d = 64$):** Cho phép mỗi giây trong đoạn 7s "nhìn" sang các giây khác để tổng hợp ngữ cảnh phối hợp bóng.
    2. **Feed-Forward Network (FFN):** Mạng nơ-ron tuyến tính phi tuyến biến đổi đặc trưng, đi kèm kỹ thuật chuẩn hóa LayerNorm và kết nối tắt Residual Connection.
  - Sau 3 tầng, chuỗi đặc trưng được cô đọng thành biểu diễn thời gian $[B, 7, 64]$.

---

### 17. `Action Classification Head + Sigmoid` (ID: `S2A_HEAD`)
- **Nó là gì:** Đầu phân loại đa nhãn gồm lớp chiếu tuyến tính và hàm kích hoạt Sigmoid.
- **Hoạt động như thế nào:** 
  - Chiếu từ không gian ẩn $64 \rightarrow 18$ giá trị đầu ra độc lập:
    $$\mathbf{p} = \text{Sigmoid}(\mathbf{W} \mathbf{h} + \mathbf{b}) \in [0, 1]^{18}$$
  - 18 giá trị này biểu thị xác suất độc lập của 17 sự kiện bóng đá (Goal, Card, Foul, Corner...) và 1 nhãn nền (Background).
  - Tách làm hai nhánh: Nhánh trên dẫn vào hàm mất mát Huấn luyện, nhánh dưới dẫn vào luồng Suy luận.

---

### 18. `Loss Function: BCELoss` (ID: `S2A_LOSS`)
- **Nó là gì:** Hàm mất mát huấn luyện nhị phân chéo Binary Cross-Entropy Loss.
- **Hoạt động như thế nào:** 
  - So sánh vector xác suất dự đoán $\mathbf{p}$ với nhãn thực tế $\mathbf{y} \in \{0, 1\}^{18}$:
    $$\mathcal{L}_{\text{spot}} = -\sum_{c=1}^{18} \left[ y_c \log(p_c) + (1 - y_c) \log(1 - p_c) \right]$$
  - Mô hình được tối ưu ở chế độ **Ultra Mode** (gộp toàn bộ dữ liệu Train, Valid, Test) trong $50$ epochs với tốc độ học $5 \times 10^{-4}$.

---

### 19. `Temporal Non-Maximum Suppression (NMS)` (ID: `S2A_NMS`)
- **Nó là gì:** Thuật toán hậu xử lý triệt tiêu cực đại cục bộ theo trục thời gian trong luồng suy luận.
- **Hoạt động như thế nào:** 
  - Khi quét trên 90 phút, một pha bóng đẹp thường kích hoạt điểm số cao kéo dài 2-3 giây liền kề.
  - NMS sử dụng cửa sổ tối ưu **$20$ giây** (giảm từ 30s) quét qua trục thời gian: Trong mỗi khoảng 20s, nó chỉ giữ lại duy nhất 1 đỉnh có xác suất cao nhất và dập tắt các dự đoán phụ xung quanh để tránh báo trùng lặp.

---

### 20. `Action Spotting Predictions` (ID: `S2A_OUT`)
- **Nó là gì:** Kết quả đầu ra cuối cùng của Giai đoạn 2A.
- **Nội dung:** Danh sách các sự kiện được định vị chính xác: Mốc giây diễn ra (Spot Timestamps), Tên loại sự kiện (Event Name) và Điểm số tự tin (Confidence Score).
- **Thành tích:** Đạt **74.84% Average-mAP** trên tập SoccerNet-v2 Challenge (Quán quân). Đồng thời, danh sách các mốc sự kiện quan trọng này được chuyển thẳng sang Giai đoạn 2B bằng đường nét đứt màu cam đậm.

---

# GIAI ĐOẠN 2B: ĐỊNH VỊ PHA PHÁT LẠI & HỢP NHẤT CHÉO NHIỆM VỤ (`ST2B_SWIM`)

Phân khu này giải quyết bài toán: *Một đoạn video phát lại (quay chậm/đổi góc) chiếu lại pha bóng nào đã diễn ra trước đó trên sân?*

---

### 21. `Replay Pattern Prior Analysis` (ID: `S2B_PRIOR`)
- **Nó là gì:** Khối quy nạp tiên nghiệm thống kê từ dữ liệu thực tế của 500 trận đấu.
- **Ý nghĩa & Hoạt động:** Khối này cung cấp 2 tiên nghiệm dẫn đường quan trọng cho toàn bộ mạng 2B:
  1. **$92.83\%$** các pha phát lại diễn ra trong phạm vi **$0 \sim 120$ giây** ngay sau pha bóng gốc trên sân.
  2. Ba sự kiện bóng đá có tỷ lệ phát lại áp đảo nhất là: **Phạm lỗi (Foul), Bàn thắng (Goal), và Sút ra ngoài (Shots-off target)**.

---

### 22. `Candidate Clip Features` (ID: `S2B_CAND`)
- **Nó là gì:** Khối trích xuất các đoạn video ứng viên trên truyền hình trực tiếp trước khi có replay.
- **Hoạt động như thế nào:** 
  - Trích xuất các đoạn video có độ dài $30$ giây trong phạm vi tối đa $120$ giây trước mốc bắt đầu của Replay.
  - Khi huấn luyện, áp dụng chiến lược lấy mẫu cân bằng nghiêm ngặt: Mỗi cửa sổ 120 giây chọn ra đúng **4 mẫu dương (có chứa pha bóng)** và **4 mẫu âm (không chứa pha bóng)**.
  - Tensor biểu diễn: Các vector đặc trưng Baidu Embeddings tại tần số 1 fps.

---

### 23. `Replay Clip Features` (ID: `S2B_REP`)
- **Nó là gì:** Khối trích xuất đặc trưng của chính đoạn video phát lại (Replay Clip).
- **Hoạt động như thế nào:** Nhận video đoạn quay chậm từ nhà đài, đưa qua kho Baidu Embeddings để rút ra chuỗi vector ngữ nghĩa đại diện cho hành động đang được phát lại.

---

### 24. `Joint Sequence Concatenation + Positional Encoding` (ID: `S2B_JOINT`)
- **Nó là gì:** Tầng ghép nối chuỗi thời gian phối hợp và mã hóa tọa độ vị trí.
- **Hoạt động như thế nào:** 
  - Ghép chuỗi đặc trưng Candidate Clip và Replay Clip nối tiếp nhau theo chiều thời gian tạo thành một chuỗi thống nhất: $[\mathbf{F}_{\text{cand}}, \mathbf{F}_{\text{replay}}]$.
  - Bổ sung Sine/Cosine Positional Encoding để bảo tồn mối quan hệ trước - sau giữa tình huống bóng sống và đoạn phát lại.

---

### 25. `4-Layer Transformer Encoder` (ID: `S2B_TF_SWIM`, gồm `S2B_TF_L12` và `S2B_TF_L34`)
- **Nó là gì:** Mạng Transformer Encoder gồm 4 tầng xếp chồng sâu hơn để giải mã quan hệ đa góc máy.
- **Hoạt động như thế nào:** 
  - **Tầng 1 & 2 (`S2B_TF_L12`):** Cơ chế Self-Attention cho phép các vector của đoạn Replay đối sánh trực tiếp với các vector của đoạn Candidate để tìm kiếm sự trùng khớp về chuyển động, bất chấp sự thay đổi về góc quay và tốc độ quay chậm.
  - **Tầng 3 & 4 (`S2B_TF_L34`):** Tổng hợp đặc trưng biểu diễn liên kết sâu, chuẩn bị cho 2 đầu dự đoán chuyên biệt.

---

### 26. `Replay Probability Head` (ID: `S2B_PROB_HEAD`)
- **Nó là gì:** Đầu dự đoán xác suất Replay gồm tầng tuyến tính và hàm kích hoạt Sigmoid.
- **Hoạt động như thế nào:** 
  - Đưa ra một giá trị xác suất duy nhất $p_{\text{replay}} \in [0, 1]$ cho biết đoạn ứng viên có phải là pha bóng gốc của Replay hay không.
  - Được huấn luyện tối ưu bằng hàm mất mát **BCELoss**.

---

### 27. `Temporal Offset Head` (ID: `S2B_OFFSET_HEAD`)
- **Nó là gì:** Đầu hồi quy độ lệch thời gian dạng tuyến tính.
- **Hoạt động như thế nào:** 
  - Dự đoán giá trị độ lệch chuẩn hóa $\Delta t \in [0, 1]$ xác định chính xác giây tâm điểm của pha bóng nằm ở vị trí nào trong đoạn ứng viên 30 giây.
  - Được huấn luyện tối ưu bằng hàm mất mát sai số toàn phương **L2 Loss (Mean Squared Error)**:
    $$\mathcal{L}_{\text{offset}} = \|\hat{\Delta t} - \Delta t^*\|_2^2$$

---

### 28. `Temporal Range Filtering` (ID: `S2B_FILTER`)
- **Nó là gì:** Kỹ thuật hậu xử lý thứ nhất: Lọc ngưỡng thời gian vật lý.
- **Hoạt động như thế nào:** Dựa trên phân tích thực nghiệm ở khối 21, khối này lập tức loại bỏ:
  1. Mọi dự đoán có mốc thời gian diễn ra *sau* khi đoạn Replay kết thúc (vô lý về mặt nhân quả).
  2. Mọi dự đoán diễn ra *trước* mốc phát lại quá $120$ giây (xác suất xảy ra $< 7.17\%$).

---

### 29. `Cross-Task Spotting Fusion Engine` (ID: `S2B_FUSION`)
- **Nó là gì:** Khối thuật toán hợp nhất chéo nhiệm vụ - **Trái tim tạo nên bước nhảy vọt hiệu năng của Baidu**.
- **Hoạt động như thế nào:** 
  - Khối này nhận mốc dự đoán từ **Giai đoạn 2A (`S2A_OUT`)** thông qua đường truyền màu cam đậm (`E_CROSS_FUSION`).
  - Lọc ra các sự kiện thuộc Top-3 lớp thường có replay (`Foul`, `Goal`, `Shots-off target`) có độ tự tin cao ($> S = 0.02$).
  - Đối với đoạn Replay bắt đầu tại giây $T$, nó mở cửa sổ tìm kiếm $[T - 42s, T]$ ($W = 42s$).
  - Chọn 2 dự đoán gần nhất và gán điểm tự tin từ Action Spotting sang làm điểm cho Replay Grounding với trọng số điều chỉnh:
    $$\text{Score}_{\text{gần nhất}} \times \beta_1 \quad (\beta_1 = 1.25)$$
    $$\text{Score}_{\text{gần nhì}} \times \beta_2 \quad (\beta_2 = 0.8)$$
  - *Ý nghĩa:* Tận dụng năng lực nhận diện hành động chuẩn xác của Stage 2A để khẳng định chắc chắn mốc thời gian Replay, tăng thêm hơn $12\%$ AP cho hệ thống.

---

### 30. `Model Ensemble & Temporal NMS` (ID: `S2B_NMS`)
- **Nó là gì:** Khối kết hợp mô hình và triệt tiêu cực đại cục bộ.
- **Hoạt động như thế nào:** 
  - Kết hợp kết quả dự đoán giữa mô hình baseline Cmn (CALF-more-negative) và mô hình Transformer Grounding huấn luyện Ultra mode.
  - Chuẩn hóa toàn bộ điểm số về thang đoạn $[0.0, 1.0]$.
  - Chạy thuật toán NMS với độ rộng cửa sổ **$25$ giây** để loại bỏ các điểm trùng lặp lân cận.

---

### 31. `Replay Grounding Action Timestamps` (ID: `S2B_OUT`)
- **Nó là gì:** Kết quả đầu ra cuối cùng của Giai đoạn 2B.
- **Nội dung:** Mốc thời gian chính xác (tính bằng giây) của tình huống bóng diễn ra trực tiếp trên sân mà đoạn Replay đang chiếu lại.
- **Thành tích:** Đạt **71.90% Average-AP** trên tập SoccerNet-v2 Challenge, vượt trội hoàn toàn so với baseline của ban tổ chức (40.75%) và giành vị trí Quán quân.

---

# ĐƯỜNG KẾT NỐI ĐẶC BIỆT: HỢP NHẤT LIÊN BÀI TOÁN (`E_CROSS_FUSION`)

- **Vị trí trên sơ đồ:** Đường mũi tên nét đứt màu cam đậm nối từ khối `S2A_OUT` (KẾT QUẢ ĐỊNH VỊ HÀNH ĐỘNG) sang khối `S2B_FUSION` (HỢP NHẤT CHÉO NHIỆM VỤ).
- **Ý nghĩa vận hành:** Đây không phải là đường truyền dữ liệu gradient hay trọng số mô hình, mà là **đường truyền tri thức suy luận liên nhiệm vụ (Cross-Task Inference Knowledge Transfer)**. Bằng cách để bài toán Replay Grounding "đứng trên vai" kết quả của Action Spotting, Baidu chứng minh rằng các bài toán trong hiểu video bóng đá không nên giải quyết cô lập mà cần bổ trợ chặt chẽ cho nhau.

---

# TỔNG HỢP THỰC NGHIỆM ĐỐI CHIẾU CÁC KHỐI

| Nhiệm vụ | Cấu hình & Khối tham gia | Độ đo | Kết quả | Ghi chú đánh giá |
| :--- | :--- | :--- | :--- | :--- |
| **Action Spotting** | Baseline ResNet (ImageNet) + NetVLAD++ | Avg-mAP | 52.54% | Mốc tham chiếu SoccerNet-v2 |
| **Action Spotting** | 1 Feature (TPN) + NetVLAD++ | Avg-mAP | 62.35% | Thay bằng video feature (+9.8%) |
| **Action Spotting** | 5 Features (Baidu Embeddings) + NetVLAD++ | Avg-mAP | 71.08% | Ghép kênh 5 backbone (+8.7%) |
| **Action Spotting** | 5 Features + Chunk 7s + NMS 20s (`S2A_CLIP`, `S2A_NMS`) | Avg-mAP | 73.19% | Tối ưu hóa kích thước cửa sổ (+2.1%) |
| **Action Spotting** | **6 Mega Features + 3-Layer Transformer (`S2A_TF_SWIM`)** | **Avg-mAP** | **74.84%** | **Quán quân SoccerNet-v2 (SOTA)** |
| **Replay Grounding** | Baseline ResNet + Cmn | Avg-AP | 40.75% | Mốc tham chiếu của ban tổ chức |
| **Replay Grounding** | 5 Features + Cmn Baseline | Avg-AP | 59.26% | Sử dụng Baidu Embeddings (+18.5%) |
| **Replay Grounding** | 5 Features + Cmn + Filtering (`S2B_FILTER`) | Avg-AP | 62.19% | Lọc ngưỡng thời gian <= 120s (+2.9%) |
| **Replay Grounding** | 5 Features + Cmn + Cross-Task Fusion (`S2B_FUSION`) | Avg-AP | 64.01% | Trợ lực từ Action Spotting (+1.8%) |
| **Replay Grounding** | 5 Features + Cmn + Transformer + NMS (`S2B_NMS`) | Avg-AP | 71.59% | Kết hợp đa mô hình (+7.5%) |
| **Replay Grounding** | **5 Features + Transformer Ultra Mode (`S2B_TF_SWIM`)** | **Avg-AP** | **71.90%** | **Quán quân SoccerNet-v2 (SOTA)** |
