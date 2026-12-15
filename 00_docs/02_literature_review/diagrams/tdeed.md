# GIẢI THÍCH CHI TIẾT TỪNG KHỐI TRONG SƠ ĐỒ KIẾN TRÚC T-DEED (`tdeed.drawio`)

Tài liệu này giải thích chi tiết và trực quan **từng khối một** có mặt trên sơ đồ kiến trúc [**`tdeed.drawio`**](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/architectural_diagram/tdeed.drawio) (Công trình nghiên cứu đột phá của Universitat de Barcelona, CVC và Aalborg University công bố tại **CVPRW 2024**, thiết lập kỷ lục SOTA thế giới trong bài toán Định vị Sự kiện Thể thao Chính xác - bài báo khoa học `2404.05392v2.pdf`).

---

## 1. TỔNG QUAN HỆ THỐNG: MÔ HÌNH U-NET THỜI GIAN ĐẦU TIÊN CHO PRECISE EVENT SPOTTING

Bài toán **Precise Event Spotting (PES)** yêu cầu định vị mốc thời gian của các sự kiện thể thao diễn ra chớp nhoáng với dung sai sai số cực kỳ khắt khe: **$\delta = 1$ khung hình** (tương đương sai số chỉ khoảng $33 \sim 40$ mili-giây).

T-DEED giải quyết triệt để 3 thách thức lớn nhất mà các mô hình trước (như E2E-Spot hay TriDet/ActionFormer) gặp phải:
1. **Triệt tiêu hiện tượng sụp đổ phân biệt (Rank-Loss):** Thay thế cơ chế Attention của Transformer bằng khối **SGP (Scalable-Granularity Perception)** để duy trì độ cách biệt tối đa giữa các khung hình liền kề có hình ảnh giống nhau.
2. **Khắc phục sự sụt giảm độ phân giải của Feature Pyramid:** Thay vì đưa ra dự đoán ở các tầng kim tự tháp bị nén thời gian làm mất độ chính xác, T-DEED xây dựng cấu trúc **U-Net thời gian (Encoder-Decoder)**: nén để học ngữ cảnh đa quy mô rồi **phục hồi 100% độ phân giải thời gian gốc ($L = 100$ khung hình)** trước khi dự đoán.
3. **Phát minh tầng SGP-Mixer trên đường nối tắt (Skip Connections):** Hợp nhất mượt mà đặc trưng giữa các tầng thời gian khác nhau bằng phép nội suy, khử trùng lặp token và gating chéo.

Sơ đồ được phân thành hai phần lớn:
- **PHẦN A:** Kiến trúc mô hình U-Net thời gian & Quy trình huấn luyện End-to-End.
- **PHẦN B:** Luồng thực nghiệm suy luận toàn cục & Đối sánh hiệu năng SOTA trên các tập dữ liệu thể thao.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PHẦN A · QUY TRÌNH HUẤN LUYỆN END-TO-END (SINGLE-GPU E2E TRAINING PIPELINE)            │
│                                                                                        │
│   Clip 100 Khung hình ──► RegNet-Y + GSF (Module F) ──► Positional Encoding            │
│                               │                                                        │
│                               ▼                                                        │
│   ┌────────────────────────────────────────────────────────────────────────────────┐   │
│   │ U-NET THỜI GIAN: ENCODER-DECODER TĂNG CƯỜNG TÍNH PHÂN BIỆT                     │   │
│   │ • Encoder: SGP Layers + Max-Pooling (100 ──► 50 ──► 25 frames) ──┐ (Skip Conn) │   │
│   │ • Bottleneck Neck: SGP Layer tại vùng nén sâu nhất (25 frames)   │             │   │
│   │ • Decoder: Phục hồi độ phân giải bằng SGP-Mixer (25 ──► 50 ──► 100 frames) ◄───┘   │
│   │   (Nội suy tuyến tính + Dual Instant Branches + Dual Window Cross-Gating)      │   │
│   └───────────────────────────┬────────────────────────────────────────────────────┘   │
│                               │ Tokens phục hồi nguyên vẹn độ phân giải cao [B, 100, d]│
│                               ▼                                                        │
│   ┌────────────────────────────────────────────────────────────────────────────────┐   │
│   │ ĐẦU DỰ ĐOÁN KÉP & GIÁM SÁT MẤT MÁT (DUAL HEAD & LOSS)                          │   │
│   │ • Classification Head: Xác suất sự kiện y^c trong bán kính r_E (Loss CE_w 5x)  │   │
│   │ • Displacement Head: Hồi quy độ lệch thời gian y^d đến mốc thực (Loss MSE)     │   │
│   │ • Hàm mất mát kết hợp: L = L_c + L_d (Tối ưu hóa trực tiếp từ pixel thô)       │   │
│   └────────────────────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────┬────────────────────────────────────────────────────────┘
                                │
                                │ Chuyển giao trọng số mô hình tối ưu
                                ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PHẦN B · LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC (FULL VIDEO INFERENCE & SOTA BENCHMARKS)  │
│                                                                                        │
│   Video Dài ──► Cửa sổ trượt gối đầu 50% ──► Prediction Averaging                      │
│   ──► Tinh chỉnh mốc sự kiện (t* = t + y^d) ──► Soft-NMS (Cửa sổ 3 frames Gauss)       │
│   ──► KẾT QUẢ ĐỊNH VỊ CHÍNH XÁC TUYỆT ĐỐI (Thiết lập kỷ lục SOTA thế giới)            │
│   ──► ĐỐI SÁNH: Figure Skating FS-Perf (88.17%), FineDiving (73.23% mAP @ δ=1)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

# PHẦN A: KIẾN TRÚC MÔ HÌNH U-NET THỜI GIAN & QUY TRÌNH HUẤN LUYỆN END-TO-END (`SEC_A`)

Phần này phân rã toàn bộ mạng nơ-ron từ đầu vào video thô, bộ trích xuất đặc trưng cục bộ $F$, mạng U-Net thời gian với các tầng SGP/SGP-Mixer, cho tới hai đầu dự đoán độc lập và hàm mục tiêu huấn luyện.

---

### 1. `RGB Video Clip (Huấn luyện)` (ID: `TR_CLIP_IN`)
- **Nó là gì:** Một đoạn clip video ngắn gồm các khung hình ảnh màu RGB liên tục được lấy mẫu ngẫu nhiên từ video phát sóng thể thao.
- **Hoạt động như thế nào:** 
  - Khối nạp vào một chuỗi liên tục gồm đúng **$L = 100$ khung hình** kề cận nhau tại tần số chuẩn $25 \sim 30$ fps.
  - Mỗi khung hình có độ phân giải chuẩn hóa chiều cao $224$ pixels.
  - **Kích thước tensor đầu vào:** $[\text{Batch Size } B, 100, 3, 224, 224]$.

---

### 2. `Bộ Tăng cường Dữ liệu (Augmentation)` (ID: `TR_AUG`)
- **Nó là gì:** Khối áp dụng các phép biến đổi dữ liệu ngẫu nhiên đa dạng nhằm nâng cao năng lực tổng quát hóa của mô hình và chống học vẹt (overfitting).
- **Hoạt động như thế nào:**
  - **Cắt ngẫu nhiên ngang (Random Crop $224 \times 224$):** Chỉ cắt xén dọc theo trục chiều rộng (width) của ảnh $398 \times 224$, bảo toàn nguyên vẹn trục chiều cao (height) để không làm mất vận động viên hoặc mặt sân.
  - **Lật ngang ngẫu nhiên (Random Horizontal Flip)** với xác suất 50%.
  - **Biến đổi màu sắc (Color Jitter)** và **Làm mờ Gauss (Gaussian Blur)** với xác suất $0.25$.
  - **Trộn mẫu thời gian (Mixup):** Áp dụng phân phối Beta với $\alpha = \beta = 0.2$ để trộn mờ cả đặc trưng lẫn nhãn giữa hai mẫu khác nhau.

---

### 3. `Bộ Trích Xuất Đặc Trưng Không-Thời Gian Cục Bộ F` (ID: `F_BOX`)
Bao gồm ba thành phần phối hợp chặt chẽ bên trong:

- **`F_REGNET` (2D RegNet-Y Backbone):**
  - Mạng tích chập 2D hiện đại hiệu năng cao, khởi tạo trọng số tiền huấn luyện từ tập ImageNet-1K.
  - Hỗ trợ 2 phiên bản: **RegNetY-200MF** (nhỏ gọn, số chiều ẩn $d = 368$) và **RegNetY-800MF** (mạnh mẽ, $d = 768$).
  - Nửa đầu của mạng tập trung thuần túy vào việc học các biểu diễn không gian tĩnh sắc nét (hình thể vận động viên, trang phục, dụng cụ).

- **`F_GSF` (Gate-Shift-Fuse Modules):**
  - Khối tích hợp mô-đun dịch chuyển và hợp nhất cổng GSF. Khác với E2E-Spot (vốn dùng GSM trên toàn bộ mạng), T-DEED **chỉ tích hợp GSF vào nửa sau của RegNet-Y** (Latter Half).
  - *Ý nghĩa thực nghiệm:* Cho phép mạng xây dựng các đặc trưng không gian sâu sắc trước khi cho các kênh thông tin chuyển động giao thoa thời gian, đem lại hiệu năng vượt trội $+0.4 \sim +0.8\%$ mAP so với GSM.

- **`F_SPOOL` (Spatial Global Average Pooling):**
  - Gộp trung bình trên không gian ảnh $(H, W)$ để nén ma trận không gian về $1 \times 1$.
  - Bảo toàn trọn vẹn $100$ bước thời gian, không thực hiện gộp thời gian.

---

### 4. `Tokens Cấp Khung Hình Ban Đầu` (ID: `F_TOKENS`)
- **Nó là gì:** Tập hợp các vector đại diện cho từng khung hình xuất xưởng từ bộ trích xuất $F$.
- **Kích thước tensor:** $\mathbf{X} \in \mathbb{R}^{B \times 100 \times d}$ với $d \in \{368, 768\}$.
- **Đặc tính:** Mỗi vector đã tích hợp đầy đủ thông tin nhận diện không gian và động học vi mô tức thời.

---

### 5. `Learnable Temporal Positional Encoding` (ID: `F_POS`)
- **Nó là gì:** Bộ nhúng tọa độ thời gian có thể học được (Learnable Parameters).
- **Hoạt động như thế nào:** Cộng trực tiếp một ma trận trọng số $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{100 \times d}$ vào chuỗi tokens $\mathbf{X}$. Nhờ đó, mạng nhận thức được chính xác vị trí thời gian tương đối của từng khung hình trong cửa sổ 100 bước.

---

## BỘ MÃ HÓA - GIẢI MÃ TĂNG CƯỜNG TÍNH PHÂN BIỆT THỜI GIAN (`UNET_BOX`)

Đây là **kiến trúc U-Net thời gian trung tâm** của bài báo, được chia làm 3 phân khu: Encoder (Mã hóa đa quy mô), Anatomy (Giải phẫu SGP & SGP-Mixer), và Decoder (Giải mã phục hồi độ phân giải).

---

### [BỘ MÃ HÓA ĐA QUY MÔ THỜI GIAN - ENCODER] (`ENC_BOX`)

Encoder gồm $B$ khối xếp chồng ($B \in \{2, 3\}$ tùy cấu hình tập dữ liệu). Mỗi khối gồm một tầng SGP và một phép nén Max-Pooling:

### 6. `Tầng SGP Mã hóa 1` (ID: `ENC_SGP1`)
- **Nó là gì:** Tầng nhận thức độ chi tiết có thể mở rộng (Scalable-Granularity Perception Layer) đầu tiên.
- **Hoạt động như thế nào:** Xử lý chuỗi $100$ tokens ở độ phân giải gốc. Tăng cường tính phân biệt giữa các token kề cận và thu thập ngữ cảnh cục bộ qua các bộ lọc tích chập 1D. Tensor đầu ra: $[B, 100, d]$.
- **Đường rẽ nhánh (Skip Connection 2):** Đồng thời gửi một bản sao của đặc trưng $100$ frames này sang thẳng tầng giải mã cuối cùng (`DEC_MIX2`).

### 7. `Temporal Max-Pooling 1` (ID: `ENC_POOL1`)
- **Nó là gì:** Phép nén cực đại theo trục thời gian với hệ số bước $k = 2$.
- **Hoạt động như thế nào:** Nén $100$ frames xuống còn **$50$ frames** ($[B, 50, d]$). Thao tác này giúp nhân đôi tầm nhìn ngữ cảnh (Receptive Field) của các tầng tiếp theo.

### 8. `Tầng SGP Mã hóa 2` (ID: `ENC_SGP2`)
- **Nó là gì:** Tầng SGP thứ hai hoạt động trên chuỗi thời gian đã được gom cụm.
- **Hoạt động như thế nào:** Học các mối tương quan động tác diễn ra trên quy mô thời gian rộng hơn (ví dụ: giai đoạn lấy đà kéo dài nhiều khung hình). Tensor đầu ra: $[B, 50, d]$.
- **Đường rẽ nhánh (Skip Connection 1):** Gửi một bản sao đặc trưng $50$ frames này sang tầng giải mã `DEC_MIX1`.

### 9. `Temporal Max-Pooling 2` (ID: `ENC_POOL2`)
- **Nó là gì:** Phép nén thời gian tầng 2 với hệ số $k = 2$.
- **Hoạt động như thế nào:** Nén tiếp từ $50$ frames xuống còn **$25$ frames** ($[B, 25, d]$).

### 10. `Tầng Cổ Chai (Bottleneck Neck SGP Layer)` (ID: `NECK_SGP`)
- **Nó là gì:** Tầng xử lý SGP nằm tại vị trí đáy sâu nhất của kiến trúc U-Net.
- **Hoạt động như thế nào:** Tiếp nhận chuỗi đặc trưng bị nén sâu nhất ($25$ frames) nhưng có tầm bao quát toàn cảnh lớn nhất. Mô hình hóa mối liên kết logic giữa điểm đầu và điểm cuối của toàn bộ chuỗi hành động. Tensor đầu ra: $[B, 25, d]$.

---

### [GIẢI PHẪU NGUYÊN LÝ CỐT LÕI: TẦNG SGP & SGP-MIXER] (`ANAT_BOX`)

Khối này giải phẫu cơ chế hoạt động chi tiết bên trong hai phát minh quan trọng nhất của bài báo:

### 11. `Khối SGP Module (Scalable-Granularity Perception) & Khử Rank-Loss` (ID: `SGP_MOD_TITLE`)
- **Bản chất vấn đề mà nó giải quyết:** Cơ chế Self-Attention trong Transformer truyền thống khiến các token qua nhiều tầng bị hội tụ về cùng một điểm trung bình (Rank-Loss), làm các khung hình $t-1, t, t+1$ bị đồng nhất hóa.
- **Cấu trúc 2 nhánh đột phá của SGP:**
  1. **Nhánh tức thời (Instant-level Branch):** Tính toán độ lệch giữa vector của từng khung hình với vector trung bình của toàn bộ đoạn clip $\bar{\mathbf{x}} = \frac{1}{L}\sum \mathbf{x}_i$. Sau đó áp dụng phép trừ và nhân scaling để **tối đa hóa khoảng cách cosine** giữa các token. Nhờ đó, các khung hình kề nhau luôn duy trì được tính độc bản, sắc nét.
  2. **Nhánh cửa sổ (Window-level Branch):** Sử dụng các tầng tích chập 1D với nhiều kích cỡ nhân khác nhau (Multi-receptive Fields, ví dụ kernel size $ks \in \{5, 7, 9\}$) để gom ngữ cảnh cục bộ một cách linh hoạt.
- Đi kèm với **Group Normalization (GroupNorm)** thay thế một phần LayerNorm, giúp tốc độ lan truyền gradient ổn định và loại bỏ hoàn toàn hiện tượng suy giảm rank.

### 12. `Khối SGP-Mixer Module & Hợp Nhất Đột Phá Trên Skip Connections` (ID: `MIXER_MOD_TITLE`)
- **Nhiệm vụ:** Hợp nhất hai luồng dữ liệu có độ phân giải thời gian cọc cạch: Luồng nén từ tầng trước $\mathbf{z} \in \mathbb{R}^{L/k^j \times d}$ và luồng chi tiết từ đường nối tắt Skip Connection $\mathbf{x} \in \mathbb{R}^{L/k^{j-1} \times d}$.
- **Quy trình xử lý 4 bước:**
  1. **Nội suy tuyến tính (Linear Interpolation):** Nâng kích thước thời gian của $\mathbf{z}$ lên gấp đôi ($L/k^j \to L/k^{j-1}$) để khớp kích thước với $\mathbf{x}$.
  2. **Hai nhánh tức thời độc lập (Dual Instant Branches):** Nội suy tuyến tính thường sinh ra các token kề sát bị giống hệt nhau. Hai nhánh này ngay lập tức kích hoạt để phân tách các token nội suy, khôi phục tính phân biệt.
  3. **Hai nhánh cửa sổ có kiểm soát cổng chéo (Dual Window Branches with Cross-Gating):** Luồng đặc trưng $\mathbf{x}$ sau khi biến đổi sẽ trở thành cổng kiểm soát (gating) lọc thông tin cho luồng $\mathbf{z}$, và ngược lại.
  4. **Nối kênh và chiếu tuyến tính (Concatenation & Linear Projection):** Thay vì chỉ cộng gộp thô sơ ($\mathbf{x} + \mathbf{z}$) làm triệt tiêu các đặc trưng quý giá ở tầng cao, T-DEED ghép nối kênh $[\mathbf{x} \,\|\, \mathbf{z}]$ rồi chiếu qua tầng Linear. Thực nghiệm chứng minh cơ chế này giúp tăng thêm **$+1.18\%$ mAP**.

### 13. `Ghi Chú So Sánh U-Net và Feature Pyramid` (ID: `MIXER_ADV_NOTE`)
- Nhấn mạnh nguyên lý khoa học: Feature Pyramid (như trong TriDet, ActionFormer) dự đoán hành động ở cả các tầng bị giảm độ phân giải ($L/2, L/4$). Với bài toán PES khắt khe sai số 1 khung hình, dự đoán ở độ phân giải thấp sẽ phá hỏng độ chính xác mốc thời gian. U-Net của T-DEED nén để học ngữ cảnh nhưng **phục hồi 100% độ phân giải ban đầu trước khi dự đoán**.

---

### [BỘ GIẢI MÃ PHỤC HỒI ĐỘ PHÂN GIẢI - DECODER] (`DEC_BOX`)

Decoder gồm $B$ khối xếp chồng, thực hiện hành trình đi ngược lại để đưa dữ liệu về độ phân giải $100$ khung hình:

### 14. `Tầng SGP-Mixer Giải mã 1` (ID: `DEC_MIX1`)
- **Nó là gì:** Khối giải mã đầu tiên.
- **Hoạt động như thế nào:**
  - Nhận đầu vào $\mathbf{z}$ ($25$ frames) từ Bottleneck Neck và đầu vào $\mathbf{x}$ ($50$ frames) từ **Skip Connection 1** (nối từ `ENC_SGP2`).
  - Nội suy thời gian $25 \to 50$ frames, hợp nhất thông tin qua SGP-Mixer Module.
  - Tensor đầu ra: $[B, 50, d]$.

### 15. `Tầng SGP-Mixer Giải mã 2` (ID: `DEC_MIX2`)
- **Nó là gì:** Khối giải mã thứ hai.
- **Hoạt động như thế nào:**
  - Nhận đầu vào $\mathbf{z}$ ($50$ frames) từ `DEC_MIX1` và đầu vào $\mathbf{x}$ ($100$ frames) từ **Skip Connection 2** (nối từ `ENC_SGP1`).
  - Nội suy thời gian $50 \to 100$ frames, hoàn tất quá trình phục hồi độ phân giải gốc.
  - Tensor đầu ra: $[B, 100, d]$.

### 16. `Tokens Phục hồi Nguyên vẹn Độ phân giải Cao` (ID: `DEC_OUT`)
- **Nó là gì:** Chuỗi vector đặc trưng hoàn chỉnh ở tầng cao nhất của Decoder: $\mathbf{Z} \in \mathbb{R}^{B \times 100 \times d}$.
- **Đặc tính:** Đạt trạng thái lý tưởng nhất cho bài toán PES: vừa có độ phân giải dày đặc $100$ khung hình riêng biệt, vừa chứa đựng ngữ cảnh đa quy mô từ U-Net, và có tính phân biệt token cực cao nhờ SGP.

---

## ĐẦU DỰ ĐOÁN KÉP & HÀM MẤT MÁT KẾT HỢP (`PRED_BOX`)

Khối này biến các vector đặc trưng $\mathbf{Z}$ thành các dự đoán cụ thể và tiến hành giám sát tối ưu hóa mô hình.

---

### 17. `Đầu Phân loại Sự kiện (Classification Head)` (ID: `HEAD_CLS`)
- **Nó là gì:** Tầng phân loại xác suất sự kiện cho từng khung hình.
- **Hoạt động như thế nào:**
  - Lớp chiếu tuyến tính $\text{Linear}(d \to C + 1)$ kết hợp hàm Softmax:
    $$\hat{\mathbf{y}}_l^c = \text{Softmax}(\mathbf{W}_c \mathbf{z}_l + \mathbf{b}_c) \in [0, 1]^{C+1}$$
  - $C$ là số lớp sự kiện thể thao và $+1$ là lớp nền (Background).
  - **Khái niệm bán kính phát hiện $r_E$:** Khác với phân loại thông thường chỉ gán nhãn cho đúng 1 khung hình đơn độc, T-DEED quy ước mọi khung hình nằm trong bán kính $r_E \in \{1, 2\}$ frames xung quanh mốc sự kiện thực tế đều được coi là khung hình tích cực (Positive frames) thuộc về lớp sự kiện đó.

### 18. `Đầu Hồi quy Độ lệch Thời gian (Displacement Head)` (ID: `HEAD_DISP`)
- **Nó là gì:** Tầng hồi quy khoảng cách thời gian từ khung hình hiện tại tới mốc sự kiện thực tế.
- **Hoạt động như thế nào:**
  - Lớp chiếu tuyến tính $\text{Linear}(d \to 1)$:
    $$\hat{y}_l^d = \mathbf{W}_d \mathbf{z}_l + b_d \in \mathbb{R}$$
  - *Ý nghĩa then chốt:* Nếu khung hình thứ $l=45$ dự đoán có sự kiện trong bán kính lân cận, đầu này sẽ dự đoán độ lệch $\hat{y}_l^d = +2.0$ (nghĩa là sự kiện thực tế nằm ở frame $45 + 2 = 47$). Nhờ có đầu này, mô hình mở rộng được phạm vi phát hiện mà **hoàn toàn không làm suy giảm độ chính xác định vị** (thay thế cho kỹ thuật Label Dilation thô sơ).

### 19. `Hàm Mất Mát Kết Hợp Toàn Phần (Joint Multi-Task Loss)` (ID: `LOSS_JOINT`)
- **Nó là gì:** Hàm mục tiêu tối ưu hóa kết hợp đồng thời hai nhiệm vụ:
  $$\mathcal{L} = \mathcal{L}_c + \mathcal{L}_d = \frac{1}{L} \sum_{l=1}^{L} \left[ \text{CE}_w(y_l^c, \hat{y}_l^c) + \text{MSE}(y_l^d, \hat{y}_l^d) \right]$$
- **Chi tiết các thành phần:**
  - $\mathcal{L}_c$: Mất mát phân loại Cross-Entropy có trọng số phạt $w = 5.0$ cho các lớp sự kiện (Foreground) nhằm khắc phục mất cân bằng mẫu cực đoan ($<2.5\%$ frames có sự kiện).
  - $\mathcal{L}_d$: Sai số toàn phương trung bình Mean Squared Error của độ lệch, chỉ tính toán trên các khung hình nằm trong bán kính $r_E$ của sự kiện.

### 20. `Bộ Tối ưu Hóa End-to-End Toàn diện` (ID: `TRAIN_OPT`)
- **Nó là gì:** Quy trình tối ưu hóa trọng số mô hình.
- **Cấu hình:** Thuật toán **AdamW**, tốc độ học cơ sở $8 \times 10^{-4}$, 3 epoch khởi động tuyến tính (Linear Warmup) và giảm tốc theo hàm Cosine trong $50$ epochs. Gradient lan truyền ngược đồng thời từ cả hai hàm mất mát về U-Net và RegNet-Y.

### 21. `Trọng số Mô hình T-DEED Tối ưu Hoàn chỉnh` (ID: `MODEL_CKPT`)
- **Nó là gì:** Checkpoint lưu trữ toàn bộ tham số tối ưu sau khi huấn luyện, sẵn sàng chuyển giao cho luồng suy luận ở Phần B.

---

# PHẦN B: LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC & ĐỐI SÁNH HIỆU NĂNG SOTA (`SEC_B`)

Phần này mô tả cách thức T-DEED quét video thể thao dài chưa cắt tỉa, tinh chỉnh mốc thời gian bằng độ lệch và áp dụng thuật toán Soft-NMS để thiết lập kỷ lục thế giới.

---

### 22. `Untrimmed Match Video` (ID: `INF_VIN`)
- **Nó là gì:** Video thi đấu thể thao đầy đủ, chưa qua biên tập hay cắt gọt (Figure Skating, FineDiving, v.v.). Tắt bỏ toàn bộ các phép biến đổi tăng cường dữ liệu ngẫu nhiên.

---

### 23. `Cửa sổ Trượt Gối đầu 50% (50% Overlapping Stride)` (ID: `INF_SLIDE`)
- **Nó là gì:** Cơ chế trượt cửa sổ $L = 100$ khung hình với bước nhảy **$50$ khung hình**.
- **Tác dụng:** Đảm bảo mọi khung hình đều được dự đoán trong 2 cửa sổ độc lập, triệt tiêu sai số ở các khung hình biên của mỗi clip.

---

### 24. `Bộ Suy luận T-DEED Đóng băng (Frozen T-DEED Engine)` (ID: `INF_ENGINE`)
- **Nó là gì:** Mô hình T-DEED đã nạp trọng số tối ưu, chạy ở chế độ đánh giá (`eval`). Đồng thời sinh ra chuỗi xác suất phân loại $\hat{p}_t(c)$ và độ lệch thời gian $\hat{d}_t$ cho từng khung hình.

---

### 25. `Trung bình hóa Xác suất Giao thoa (Prediction Averaging)` (ID: `INF_AVG`)
- **Nó là gì:** Phép lấy trung bình cộng xác suất tại các khung hình nằm trong vùng giao nhau của 2 clip kề cận:
  $$\bar{p}_t(c) = \frac{p_t^{(\text{clip 1})}(c) + p_t^{(\text{clip 2})}(c)}{2}$$
- Tạo ra chuỗi phân phối xác suất êm dịu, không bị gián đoạn.

---

### 26. `Tinh chỉnh Mốc Sự kiện (Displacement Refinement)` (ID: `INF_REFINE`)
- **Nó là gì:** Bước hiệu chỉnh tọa độ thời gian cực kỳ sắc sảo.
- **Hoạt động như thế nào:** 
  - Tại mỗi khung hình $t$, mốc thời gian thực tế của sự kiện được tính lại bằng:
    $$t^* = t + \hat{d}_t$$
  - Giúp "kéo" các dự đoán lân cận về hội tụ đúng vào khung hình tâm điểm thực tế của pha bóng/động tác.

---

### 27. `Soft Non-Maximum Suppression (Soft-NMS)` (ID: `INF_SNMS`)
- **Nó là gì:** Thuật toán triệt tiêu cực đại cục bộ làm mềm.
- **Sự khác biệt với Hard NMS:**
  - Hard NMS đặt ngay xác suất của các khung hình lân cận về $0$, dễ làm triệt tiêu các sự kiện thể thao diễn ra quá sát nhau.
  - **Soft-NMS** làm suy giảm điểm số tự tin của các khung hình xung quanh theo **hàm phân phối Gauss (Gaussian Decay)** trong phạm vi cửa sổ hẹp **$3$ khung hình**.
  - *Ý nghĩa thực nghiệm:* Đem lại bước nhảy vọt hiệu năng **$+3.88\%$ mAP** trên tập Figure Skating so với Hard NMS.

---

### 28. `KẾT QUẢ ĐỊNH VỊ SỰ KIỆN CHÍNH XÁC TUYỆT ĐỐI` (ID: `INF_OUT`)
- **Nó là gì:** Danh sách các sự kiện thể thao được định vị chính xác: Chỉ số khung hình ($t^*$), Mốc giây tuyệt đối, Tên loại sự kiện và Điểm tự tin đã qua Soft-NMS.
- **Độ chính xác:** Đáp ứng hoàn hảo dung sai khắt khe nhất **$\delta = 1$ khung hình** ($\sim 33$ mili-giây).

---

## BẢNG ĐỐI SÁNH THỰC NGHIỆM SOTA TRÊN CÁC TẬP DỮ LIỆU THỂ THAO (`BM_BOX`)

Khối này tổng hợp các kết quả đối sánh thực nghiệm đỉnh cao được công bố trong bài báo:

---

### 29. `Figure Skating (Trượt băng nghệ thuật)` (ID: `C_SKATE`)
- **Tập FS-Comp (Đánh giá trên giải đấu mới với bối cảnh sân thi đấu khác biệt):**
  - E2E-Spot 200MF: $81.00\%$ mAP &bull; E2E-Spot 800MF: $84.00\%$ mAP.
  - **T-DEED 200MF: đạt 85.15% mAP (@ $\delta = 1$ frame) (+4.15% so với E2E-Spot) [SOTA]**.
- **Tập FS-Perf (Đánh giá trên các bài biểu diễn của vận động viên mới):**
  - E2E-Spot 200MF: $85.10\%$ mAP &bull; E2E-Spot 800MF: $83.60\%$ mAP.
  - **T-DEED 800MF: đạt 88.17% mAP (@ $\delta = 1$ frame) (+3.07% so với E2E-Spot) [SOTA]**.

---

### 30. `FineDiving (Nhảy cầu đỉnh cao)` (ID: `C_DIVE`)
- Gồm $3000$ video clip nhảy cầu với 4 lớp chuyển bước kỹ thuật vi mô (somersaults, twists, pike, tuck, entry).
- Baseline TSP: $57.70\%$ mAP.
- E2E-Spot 200MF: $68.40\%$ mAP &bull; E2E-Spot 800MF: $64.60\%$ mAP.
- **T-DEED 200MF: đạt 71.48% mAP (@ $\delta = 1$ frame)**.
- **T-DEED 800MF: đạt 73.23% mAP (@ $\delta = 1$ frame) (+4.83% so với E2E-Spot) [SOTA]**.
- Tại dung sai $\delta = 2$ frames: T-DEED đạt **88.88% mAP** (Top-1 SOTA).

---

### 31. `Kết Quả Ablation Cốt Lõi (Chứng minh vai trò từng khối)` (ID: `C_ABL`)
- **So sánh mô-đun thời gian:** SGP ($73.14\%$ mAP) vượt trội hơn hẳn GRU ($72.04\%$) và áp đảo hoàn toàn Transformer ($69.68\%$) nhờ đập tan hiện tượng Rank-Loss.
- **So sánh cơ chế Skip Connection:** SGP-Mixer ($77.96\%$ mAP) vượt trội hơn hẳn phép nối Concat ($76.78\%$), phép cộng Addition ($73.27\%$) và trường hợp không có Skip Connection ($74.29\%$).
- **Hậu xử lý:** Soft-NMS ($85.15\%$) vượt Hard NMS ($81.27\%$) tới **$+3.88\%$ mAP**.

---

### 32. `Các Bài Học Kiến Trúc Đỉnh Cao` (ID: `BM_SUMMARY`)
Tổng kết 3 nguyên lý vàng cho các hệ thống AI hiểu video thể thao trong tương lai:
1. **Duy trì tính phân biệt token là điều kiện sống còn:** Với video thể thao có các khung hình sát nhau rất giống nhau, Transformer Self-Attention truyền thống bị suy giảm rank. Mạng tích chập SGP là vũ khí tối thượng bảo toàn sự khác biệt giữa các token.
2. **Cấu trúc U-Net thời gian vượt trội hơn hẳn Feature Pyramid:** Đừng bao giờ dự đoán sự kiện ở tầng kim tự tháp có độ phân giải thời gian thấp. Hãy nén để học ngữ cảnh toàn cục, rồi phục hồi nguyên vẹn $100\%$ độ phân giải thời gian qua SGP-Mixer.
3. **Đầu dự đoán kép (Phân loại + Độ lệch thời gian):** Vừa xác định sự kiện trong bán kính lân cận, vừa tính toán độ lệch chính xác đến từng mili-giây, giải quyết triệt để vấn đề mất cân bằng dữ liệu cực đoan mà không làm mất tính chuẩn xác.

