# GIẢI THÍCH CHI TIẾT TỪNG KHỐI TRONG SƠ ĐỒ KIẾN TRÚC E2E-SPOT (`e2espot.drawio`)

Tài liệu này giải thích chi tiết và trực quan **từng khối một** có mặt trên sơ đồ kiến trúc [**`e2espot.drawio`**](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/architectural_diagram/e2espot.drawio) (Công trình nghiên cứu của Stanford University & Adobe Research công bố tại **ECCV 2022**, đồng thời đạt **Á quân SoccerNet Action Spotting Challenge tại CVPR 2022** - bài báo khoa học `2207.10213v1.pdf`).

---

## 1. TỔNG QUAN HỆ THỐNG: BƯỚC CHUYỂN DỊCH TỪ HAI GIAI ĐOẠN SANG END-TO-END

Trước E2E-Spot, cộng đồng nghiên cứu thường giải quyết bài toán định vị sự kiện thể thao qua **hai giai đoạn tách rời (Two-Phase Approach)**:
1. Trích xuất đặc trưng ngoại tuyến bằng các mạng 3D CNN nặng nề (I3D, SlowFast, ResNet) đã được tiền huấn luyện hoặc tinh chỉnh gián tiếp.
2. Nạp các vector đặc trưng cố định vào một mô hình đuôi (MS-TCN, GCN, Transformer, NetVLAD++).

**Nhược điểm chí mạng của cách làm cũ:**
- Đặc trưng cố định không học được những biến động vi mô tức thời giữa hai khung hình sát kề (ví dụ: mặt vợt tiếp xúc bóng tennis, bóng nảy chạm vạch sân, vận động viên bật nhảy/tiếp đất).
- Không thể huấn luyện đầu-cuối (End-to-End) do các mạng 3D chiếm dụng bộ nhớ khổng lồ khi trượt cửa sổ dày đặc.

**Giải pháp của E2E-Spot:**
Tích hợp một bộ trích xuất đặc trưng không-thời gian siêu gọn nhẹ **RegNet-Y + GSM ($F$)** kết hợp với mạng hồi quy hai chiều **Bi-GRU ($G$)**, cho phép **huấn luyện trực tiếp từ pixel thô đến nhãn từng khung hình trên một GPU đơn lẻ (Nvidia A5000 24GB)** với tốc độ suy luận kỷ lục $0.3 \sim 0.6$ mili-giây/khung hình.

Sơ đồ được phân thành hai phần lớn:
- **PHẦN A:** Kiến trúc mô hình & Quy trình huấn luyện End-to-End trên GPU đơn.
- **PHẦN B:** Luồng thực nghiệm suy luận toàn cục & Đối sánh hiệu năng trên 5 tập dữ liệu thể thao.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PHẦN A · QUY TRÌNH HUẤN LUYỆN END-TO-END (SINGLE-GPU E2E TRAINING PIPELINE)            │
│ Clip 100 Frames ──► RegNet-Y + GSM (Mô-đun F) ──► Bi-GRU (Mô-đun G) ──► Loss (5x Weight)│
│ (0 FLOPs bổ sung từ GSM &bull; Lan truyền gradient trực tiếp từ Loss xuống pixel thô)  │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │ Lưu trữ trọng số tối ưu (G o F)
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ PHẦN B · LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC (FULL VIDEO INFERENCE & BENCHMARKS)       │
│ Video dài ──► Cửa sổ trượt gối đầu 50% ──► Averaging ──► NMS (±1 frame) ──► KẾT QUẢ   │
│ (Đạt độ chính xác khắt khe δ = 1 frame; Á quân SoccerNet Action Spotting CVPR 2022)   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

# PHẦN A: KIẾN TRÚC MÔ HÌNH & QUY TRÌNH HUẤN LUYỆN END-TO-END (`SEC_A`)

Phần này mô tả cấu trúc mạng nơ-ron và cơ chế huấn luyện đồng thời toàn bộ mô hình trên chuỗi 100 khung hình liên tiếp.

---

### 1. `RGB Video Clip (Huấn luyện)` (ID: `TR_CLIP_IN`)
- **Nó là gì:** Một đoạn clip video ngắn gồm các khung hình ảnh màu RGB liên tục được trích xuất ngẫu nhiên từ video thể thao phục vụ huấn luyện.
- **Hoạt động như thế nào:** 
  - Thay vì chỉ cắt vài khung hình thưa thớt, khối này nạp một chuỗi liên tục gồm đúng **$N = 100$ khung hình** kề cận nhau.
  - Mỗi khung hình được cố định kích thước chiều cao $224$ pixels.
  - **Kích thước tensor đầu vào:** $[\text{Batch Size } B, 100, 3, 224, 224]$.

---

### 2. `Bộ Tăng cường Dữ liệu (Augmentation Suite)` (ID: `TR_AUG`)
- **Nó là gì:** Tập hợp các phép biến đổi tăng cường dữ liệu thị giác ngẫu nhiên trong quá trình huấn luyện nhằm chống quá khớp (Overfitting).
- **Hoạt động như thế nào:** 
  - **Cắt ngẫu nhiên ngang (Random Crop $224 \times 224$):** Chỉ cắt theo trục chiều rộng (width), giữ nguyên trục chiều cao (height) vì trong thể thao (tennis, nhảy cầu, trượt băng), vận động viên và mặt sân trải dài theo chiều dọc, nếu cắt chiều dọc sẽ làm mất sự kiện.
  - **Biến đổi màu (Color Jitter):** Thay đổi ngẫu nhiên độ sáng, tương phản, độ bão hòa.
  - **Làm mờ Gauss (Gaussian Blur):** Mô phỏng các pha chuyển động quá nhanh gây mờ ảnh.
  - **Trộn mẫu thời gian (Mixup):** Trộn đặc trưng và nhãn giữa hai clip khác nhau theo hệ số nội suy ngẫu nhiên.

---

### 3. `Dòng Khung hình Chuẩn hóa` (ID: `TR_STREAM`)
- **Nó là gì:** Chuỗi 100 khung hình sau khi đi qua bộ tăng cường, đã được chuẩn hóa giá trị điểm ảnh về phân phối chuẩn.
- **Kích thước tensor:** $[B, 100, 3, 224, 224]$, sẵn sàng truyền thẳng vào bộ trích xuất đặc trưng cục bộ $F$.

---

### 4. `Ưu thế Tối ưu Bộ nhớ & Tốc độ Huấn luyện` (ID: `TR_GPU_NOTE`)
- **Nó là gì:** Khối ghi chú làm rõ ưu thế kỹ thuật vượt trội về mặt tài nguyên tính toán của E2E-Spot.
- **Ý nghĩa:**
  - Nhờ loại bỏ cơ chế cửa sổ trượt lồng nhau của các mạng 3D, mô hình có thể xử lý mượt mà **100 khung hình liên tục trên duy nhất 1 GPU cá nhân** (Nvidia RTX A5000 24GB).
  - Cho phép cấu hình **Batch size tối đa lên tới 18 clips (bản 200MF)** hoặc **8 clips (bản 800MF)**.
  - Toàn bộ 1 chu kỳ huấn luyện (500K frames) chỉ mất từ $8.5$ đến $14$ phút.

---

## BỘ TRÍCH XUẤT ĐẶC TRƯNG KHÔNG-THỜI GIAN CỤC BỘ $F$ (`F_SWIM`)

Khối $F$ có nhiệm vụ biến 100 khung hình ảnh thô thành 100 vector đặc trưng dày đặc, vừa giữ được chi tiết sắc nét của ảnh 2D, vừa nhạy bén với sự dịch chuyển chuyển động giữa các khung hình kề cận.

---

### 5. `Xương sống 2D CNN: RegNet-Y` (ID: `F_REGNET`)
- **Nó là gì:** Mạng tích chập 2D hiện đại thuộc họ RegNet, được khởi tạo trọng số tiền huấn luyện từ tập ImageNet-1K.
- **Hoạt động như thế nào:** 
  - Thay vì sử dụng ResNet-18 hay ResNet-152 nặng nề, tác giả chọn **RegNet-Y 200MF** (chỉ có $3.2$ triệu tham số) và **RegNet-Y 800MF** ($6.2$ triệu tham số).
  - Xử lý độc lập từng khung hình dọc theo trục không gian, trích xuất các đường nét, hình dáng cơ thể cầu thủ, vị trí bóng và vợt với hiệu quả sử dụng tham số vượt trội.

---

### 6. `Giải phẫu Mô-đun Dịch chuyển Cổng GSM` (ID: `GSM_BOX`)
Đây là **trái tim công nghệ** giúp biến một mạng 2D CNN thông thường thành một bộ trích xuất không-thời gian 3D mà **hoàn toàn không làm tăng thêm số phép tính FLOPs**:

- **`GSM_SPLIT` (Phân tách Kênh):**
  - Tại mỗi khối phần dư (Residual Block) của RegNet-Y, mô-đun trích ra đúng **$1/4$ số kênh (tức $C/4$)**.
  - $3/4$ số kênh còn lại ($3C/4$) được giữ nguyên vẹn để bảo toàn các đặc trưng không gian tĩnh.

- **`GSM_GATE` (Cổng Học Trọng số):**
  - Một nhánh tích chập cực nhẹ học trọng số cổng $\alpha \in [0, 1]$.
  - Cổng này quyết định mức độ thông tin chuyển động cần trao đổi giữa các bước thời gian, tránh việc làm biến dạng đặc trưng hình ảnh nếu chuyển động quá nhỏ.

- **`GSM_SHIFT` (Dịch chuyển Thời gian Hai chiều):**
  - Trong số $C/4$ kênh được chọn, một nửa được **dịch lùi về khung hình phía trước** ($x_{t-1}$, tức $\Delta t = -1$).
  - Nửa còn lại được **dịch tiến sang khung hình phía sau** ($x_{t+1}$, tức $\Delta t = +1$).
  - **Phép toán dịch chuyển này tốn 0 FLOPs** vì nó chỉ là thao tác dịch con trỏ bộ nhớ (memory shift), nhưng lập tức cho phép tầng tích chập 2D kế tiếp "nhìn thấy" thông tin của cả 3 khung hình liên tiếp $(t-1, t, t+1)$. Nhờ đó, mạng nhận biết chính xác vận tốc và hướng di chuyển của quả bóng hay chân tay vận động viên.

- **`GSM_MERGE` (Ghép lại Kênh):**
  - Ghép các kênh đã dịch chuyển trở lại với $3/4$ kênh gốc ban đầu và đưa qua các tầng tích chập không gian thông thường của RegNet.

---

### 7. `Loại bỏ Hoàn toàn Temporal Pooling` (ID: `F_NOPOOL`)
- **Nó là gì:** Một nguyên lý thiết kế then chốt phân biệt E2E-Spot với các mạng phân loại video (Video Classification).
- **Ý nghĩa:** Các mạng phân loại video truyền thống luôn gộp trung bình theo thời gian (Temporal Pooling) ở tầng cuối để đưa ra 1 nhãn duy nhất cho cả video. E2E-Spot **loại bỏ hoàn toàn phép gộp thời gian này**, đảm bảo đầu ra luôn giữ nguyên vẹn đúng **$100$ bước thời gian độc lập** cho $100$ khung hình.

---

### 8. `Spatial Global Average Pooling` (ID: `F_SPOOL`)
- **Nó là gì:** Tầng gộp trung bình toàn cục trên mặt phẳng không gian ảnh $(H, W)$.
- **Hoạt động như thế nào:** Nén ma trận đặc trưng không gian của mỗi khung hình từ kích thước $[H', W']$ thành một điểm duy nhất $1 \times 1$.
- **Đầu ra:** Mỗi khung hình trở thành 1 vector đặc trưng có kích thước **$368$ chiều ($368$-d)** đối với RegNet-Y 200MF, hoặc **$768$ chiều ($768$-d)** đối với RegNet-Y 800MF.

---

### 9. `Chuỗi Vector Đặc trưng Dày đặc (Dense Frame Features)` (ID: `F_OUT`)
- **Nó là gì:** Tập hợp các vector đặc trưng đầu ra của mô-đun $F$.
- **Kích thước tensor:** $[B, 100, D]$ với $D \in \{368, 768\}$.
- **Đặc tính:** Mỗi vector tại giây thứ $t$ đã được "nhúng" sẵn các biến động vi mô không-thời gian từ các khung hình kề cận $(t-1, t, t+1)$ thông qua GSM, sẵn sàng truyền tiếp sang mô-đun $G$.

---

## BỘ LẬP LUẬN THỜI GIAN DÀI HẠN $G$ & GIÁM SÁT MẤT MÁT (`G_SWIM`)

Khối $G$ có nhiệm vụ xâu chuỗi 100 vector đặc trưng rời rạc thành một bức tranh toàn cảnh, hiểu được nhịp điệu của toàn bộ hành động và dự đoán xác suất sự kiện cho từng khung hình.

---

### 10. `1-Layer Bidirectional GRU (Bi-GRU)` (ID: `G_BIGRU`)
- **Nó là gì:** Mạng nơ-ron hồi quy 2 chiều gồm 1 tầng Gated Recurrent Unit duy nhất.
- **Hoạt động như thế nào:** 
  - Số chiều ẩn được thiết lập bằng đúng số chiều của $F$ ($H = D$).
  - **Nhánh tiến (Forward GRU):** Quét từ khung hình $1 \to 100$, tích lũy ngữ cảnh quá khứ (ví dụ: giai đoạn vận động viên chạy đà, vung vợt).
  - **Nhánh lùi (Backward GRU):** Quét ngược từ khung hình $100 \to 1$, nắm bắt diễn biến tương lai (ví dụ: bóng nảy trên sân, vận động viên tiếp đất sau cú nhảy).
  - Nối hai trạng thái ẩn lại với nhau tạo thành tensor biểu diễn ngữ cảnh hoàn chỉnh: $[B, 100, 2H]$.
  - *Ý nghĩa thực nghiệm:* Tác giả đã thử nghiệm các kiến trúc đuôi phức tạp hơn như MS-TCN (Tích chập giãn nở đa tầng) hay ASFormer (Transformer), nhưng kết quả cho thấy **1 tầng Bi-GRU đơn giản lại mang lại hiệu năng cao nhất**. Lý do là vì bộ trích xuất $F$ đã làm quá tốt việc học đặc trưng, $G$ chỉ cần làm nhiệm vụ truyền dẫn ngữ cảnh.

---

### 11. `Tầng Phân loại Dày đặc Cấp Khung hình` (ID: `G_HEAD`)
- **Nó là gì:** Tầng phân loại đầu cuối gồm một lớp liên kết đầy đủ (Fully Connected Linear Layer) và hàm kích hoạt Softmax.
- **Hoạt động như thế nào:** 
  - Chiếu từ không gian ẩn $2H \to (K + 1)$ lớp đầu ra:
    $$\hat{\mathbf{y}}_t = \text{Softmax}(\mathbf{W} \mathbf{h}_t + \mathbf{b}) \in [0, 1]^{K+1}$$
  - Trong đó: $K$ là số lượng sự kiện thể thao mục tiêu (ví dụ: $K=6$ ở Tennis, $K=4$ ở Trượt băng, $K=17$ ở SoccerNet-v2), và $+1$ là lớp nền (**Background** - biểu thị khung hình bình thường không có sự kiện).

---

### 12. `Ma trận Dự đoán Xác suất Khung hình` (ID: `G_PRED`)
- **Nó là gì:** Kết quả dự đoán trung gian của mô hình trong quá trình huấn luyện.
- **Kích thước tensor:** $[B, 100, K + 1]$. Mỗi khung hình trong số 100 khung hình đều sở hữu một phân phối xác suất riêng biệt trên $K+1$ lớp.

---

### 13. `Nhãn Thực tế One-hot (Ground-truth Labels)` (ID: `GT_LABEL`)
- **Nó là gì:** Chuỗi nhãn thực tế của dữ liệu huấn luyện, mã hóa dưới dạng vector One-hot cho từng khung hình: $\mathbf{y}_t \in \{0, 1\}^{K+1}$.
- **Đặc điểm:** Dữ liệu định vị sự kiện chính xác có độ thưa thớt cực cao: các khung hình chứa sự kiện chỉ chiếm **dưới 3%** tổng số khung hình, hơn 97% còn lại là lớp nền.

---

### 14. `Hàm Mất Mát Có Trọng Số Phạt (Weighted Cross-Entropy Loss)` (ID: `G_LOSS`)
- **Nó là gì:** Hàm mục tiêu tối ưu hóa được thiết kế đặc thù để xử lý hiện tượng mất cân bằng dữ liệu cực đoan.
- **Công thức tính toán:**
  $$\mathcal{L} = \sum_{t=1}^{100} w_{y_t} \cdot \text{CE}(\hat{\mathbf{y}}_t, \mathbf{y}_t) = -\sum_{t=1}^{100} w_{y_t} \sum_{c=1}^{K+1} y_{t, c} \log(\hat{y}_{t, c})$$
- **Cơ chế trọng số phạt $5\times$:**
  - Lớp nền (Background): $w_{\text{bg}} = 1.0$.
  - Toàn bộ $K$ lớp sự kiện thể thao (Foreground): được nhân trọng số phạt cao gấp **$5.0$ lần ($w_{\text{fg}} = 5.0$)**.
  - Nếu mô hình dự đoán trượt một khung hình có sự kiện, nó sẽ bị phạt cực nặng, buộc mạng phải tập trung tối đa năng lực vào việc phát hiện các sự kiện hiếm gặp.

---

### 15. `Bộ Tối ưu Hóa End-to-End Toàn diện` (ID: `G_OPT`)
- **Nó là gì:** Thuật toán tối ưu hóa lan truyền ngược toàn phần.
- **Hoạt động như thế nào:** 
  - Sử dụng bộ tối ưu **AdamW** với tốc độ học cơ sở $10^{-3}$, đi qua 3 chu kỳ khởi động tuyến tính (Linear Warmup) và giảm dần theo hàm Cosine (Cosine Annealing).
  - Gradient sai số từ hàm mất mát được lan truyền ngược trực tiếp: từ tầng phân loại $\to$ qua Bi-GRU ($G$) $\to$ qua các tầng GSM và tích chập RegNet-Y ($F$) $\to$ xuống tận pixel ảnh đầu vào.
  - Nhờ đó, các bộ lọc tích chập của RegNet-Y tự động thích ứng hoàn hảo với các chi tiết động học đặc thù của từng môn thể thao.

---

### 16. `Trọng số Mô hình Huấn luyện Hoàn chỉnh` (ID: `G_CKPT`)
- **Nó là gì:** File checkpoint lưu trữ toàn bộ tham số tối ưu của mô hình $G \circ F$.
- **Ý nghĩa:** Trọng số này được đóng băng và nạp trực tiếp sang **Phần B** để tiến hành suy luận và đánh giá thực nghiệm trên các video dài thực tế.

---

# PHẦN B: LUỒNG THỰC NGHIỆM SUY LUẬN TOÀN CỤC & ĐỐI SÁNH HIỆU NĂNG (`SEC_B`)

Phần này mô tả cách thức hệ thống quét qua các video phát sóng thể thao dài hàng tiếng đồng hồ, cách khử nhiễu biên và các kết quả thực nghiệm thực tế.

---

### 17. `Untrimmed Match Video` (ID: `INF_VIN`)
- **Nó là gì:** Tệp video trận đấu thể thao hoàn chỉnh chưa qua cắt tỉa (ví dụ: một trận tennis đầy đủ gồm nhiều hiệp đấu, một bài thi trượt băng, hoặc 90 phút thi đấu bóng đá).
- **Quy chuẩn:** Toàn bộ các phép tăng cường dữ liệu ngẫu nhiên (crop, jitter, mixup) đều bị tắt bỏ.

---

### 18. `Cửa sổ Trượt Gối đầu 50% (50% Overlapping Stride)` (ID: `INF_SLIDE`)
- **Nó là gì:** Cơ chế trích xuất các đoạn clip cửa sổ trượt phục vụ suy luận toàn cục.
- **Hoạt động như thế nào:** 
  - Mỗi cửa sổ có độ dài $100$ khung hình liên tiếp.
  - Bước trượt được thiết lập là **$50$ khung hình** (tương ứng độ gối đầu $50\%$).
  - **Mục đích:** Đảm bảo mọi khung hình trong video (ngoại trừ 50 frame đầu và cuối) đều xuất hiện trong **ít nhất hai cửa sổ clip kề nhau**. Điều này loại bỏ hoàn toàn hiện tượng suy giảm độ chính xác ở vùng biên (boundary effect) vốn thường xảy ra với các mạng hồi quy khi mới bắt đầu hoặc sắp kết thúc chuỗi.

---

### 19. `Bộ Suy luận E2E-Spot Đóng băng (Frozen Inference Engine)` (ID: `INF_ENGINE`)
- **Nó là gì:** Thực thể mô hình $G \circ F$ đã nạp trọng số huấn luyện, hoạt động ở chế độ đánh giá (`eval mode`).
- **Tốc độ thực thi:** 
  - Bản RegNet-Y 200MF chỉ mất **$0.3$ mili-giây** để xử lý 1 khung hình trên GPU Nvidia A5000 (tương đương tốc độ xử lý hơn $3000$ hình/giây).
  - Bản RegNet-Y 800MF chỉ mất **$0.6$ mili-giây/khung hình**.
  - Nhanh hơn từ $10\times$ đến $30\times$ so với chỉ riêng bước trích xuất đặc trưng của các mạng 3D như I3D ($8.5$ ms) hay R(2+1)D ($11.0$ ms).

---

### 20. `Trung bình hóa Xác suất Giao thoa (Temporal Prediction Averaging)` (ID: `INF_AVG`)
- **Nó là gì:** Thuật toán cộng gộp và làm mịn chuỗi xác suất dự đoán (Overlap-Add Averaging).
- **Công thức:** Tại mỗi khung hình $t$ nằm trong vùng giao nhau của clip thứ nhất và clip thứ hai:
  $$\bar{p}_t(c) = \frac{p_t^{(\text{clip 1})}(c) + p_t^{(\text{clip 2})}(c)}{2}$$
- **Tác dụng:** Triệt tiêu các đột biến ngẫu nhiên, tạo ra đường cong xác suất thời gian liên tục, mượt mà và tin cậy cao trên toàn bộ chiều dài video.

---

### 21. `Triệt tiêu Cực đại Cục bộ Cực hẹp (Fine-grained Temporal NMS)` (ID: `INF_NMS`)
- **Nó là gì:** Thuật toán hậu xử lý chọn lọc đỉnh xác suất.
- **Nguyên lý cửa sổ cực hẹp:**
  - Đối với các môn thể thao đòi hỏi độ chính xác từng khung hình (Tennis, Trượt băng, Thể dục dụng cụ, Nhảy cầu): Sử dụng cửa sổ triệt tiêu cực hẹp **$\pm 1$ khung hình** (tổng độ rộng cửa sổ chỉ 3 khung hình).
  - Đối với bài toán bóng đá SoccerNet-v2 (lấy mẫu ở tần số thấp $2$ fps): Sử dụng cửa sổ **$\pm 2$ khung hình**.
  - Thuật toán quét qua chuỗi xác suất, tìm các điểm cực đại địa phương và dập tắt các khung hình kề sát có xác suất thấp hơn, đảm bảo mỗi sự kiện chỉ được kích hoạt tại đúng **1 khung hình tâm điểm duy nhất**.

---

### 22. `KẾT QUẢ ĐỊNH VỊ SỰ KIỆN CHÍNH XÁC (Precise Spotting Output)` (ID: `INF_OUT`)
- **Nó là gì:** Kết quả đầu ra cuối cùng của toàn bộ hệ thống E2E-Spot.
- **Nội dung:** Danh sách các sự kiện được phát hiện, bao gồm:
  - Chỉ số khung hình chính xác (Frame index $t$).
  - Mốc thời gian tuyệt đối trong trận đấu (Timestamp $t / \text{FPS}$).
  - Tên loại hành động thể thao ($c \in \{c_1, \dots, c_K\}$).
  - Điểm số tự tin (Confidence score $\bar{p}_t$).
- **Độ chính xác:** Đáp ứng xuất sắc dung sai sai số khắt khe nhất **$\delta = 1$ khung hình** (sai số thời gian thực không quá $33$ mili-giây).

---

## BẢNG ĐỐI SÁNH THỰC NGHIỆM TRÊN CÁC TẬP DỮ LIỆU THỂ THAO (`BM_BOX`)

Khối này tổng hợp các kết quả thực nghiệm đỉnh cao được công bố trong bài báo, chứng minh sự áp đảo toàn diện của E2E-Spot trước các phương pháp hai giai đoạn truyền thống:

---

### 23. `Tennis (Vid2Player Dataset)` (ID: `C_TENNIS`)
- **Đặc thù bài toán:** 6 lớp sự kiện có nhịp độ cực nhanh (vợt chạm bóng khi giao bóng, vợt chạm bóng khi đánh bóng thông thường, bóng nảy chạm mặt sân ở cả hai nửa sân gần và xa).
- **Kết quả đối sánh tại dung sai khắt khe $\delta = 1$ khung hình:**
  - Baseline mạnh nhất dùng đặc trưng tinh chỉnh (TSP + ASFormer): $89.8\%$ mAP.
  - **E2E-Spot 200MF (chỉ dùng ảnh RGB): đạt $96.1\%$ mAP** ($+6.3\%$).
  - **E2E-Spot 800MF (kết hợp 2 luồng RGB + Luồng quang học Flow): đạt $96.9\%$ mAP** ($+7.1\%$).

---

### 24. `Figure Skating (Trượt băng nghệ thuật)` (ID: `C_SKATE`)
- **Đặc thù bài toán:** 4 lớp sự kiện thể thao vi mô gồm thời điểm bật nhảy (Take-off) và tiếp đất (Landing) của các cú nhảy xoay vòng trên không (Jumps) và động tác xoay trên không (Flying spins).
- **Kết quả đối sánh tại $\delta = 1$ frame:**
  - Mô hình I3D truyền thống tiền huấn luyện Kinetics-400: chỉ đạt $41.8\%$ mAP.
  - Mô hình TSP tinh chỉnh gián tiếp: chỉ đạt $68.4\%$ mAP.
  - Phương pháp chuyên biệt theo dõi khớp xương người thủ công (2D-VPD dùng pose tracking): đạt $83.5\%$ mAP (nhưng tốn kém chi phí xây dựng bộ ước lượng pose).
  - **E2E-Spot 200MF: đạt $81.0\%$ (tập Comp) và $85.1\%$ (tập Perf)**.
  - **E2E-Spot 800MF: đạt $83.4\%$ (tập Comp) và $83.3\%$ (tập Perf)**.
  - *Ý nghĩa:* E2E-Spot hoàn toàn không cần bất kỳ tri thức miền hay bộ dò khớp xương nào nhưng vẫn đạt hiệu năng tương đương bộ đặc trưng chuyên biệt.

---

### 25. `FineGym & FineDiving (Gymnastics & Diving)` (ID: `C_GYM`)
- **Đặc thù bài toán:** Động tác kỹ thuật cao của vận động viên nhảy cầu (chuyển bước xoay vòng somersaults, gập người, tiếp nước) và thể dục dụng cụ (32 lớp ranh giới hành động phức tạp).
- **Kết quả đối sánh tại $\delta = 1$ frame:**
  - FineDiving: **E2E-Spot đạt $68.4\%$ mAP** (vượt trội baseline TSP $57.7\%$).
  - FineGym-Start: **E2E-Spot đạt $65.3\%$ mAP** (vượt trội baseline TSP $53.9\%$).

---

### 26. `SoccerNet-v2 Action Spotting (Bóng đá 90 phút)` (ID: `C_SOCCER`)
- **Đặc thù bài toán:** 17 lớp sự kiện bóng đá trên 550 trận đấu phát sóng truyền hình độ phân giải thấp (LQ), tần số trích xuất $2$ fps.
- **Kết quả đối sánh tại SoccerNet Challenge:**
  - Mô hình Quán quân 2021 (Baidu Research - Zhou et al.): đạt $49.56\%$ Average-mAP ở thang đo dung sai hẹp ($1 \sim 5$ giây).
  - **E2E-Spot 800MF đạt $66.01\%$ Average-mAP** ở thang đo hẹp $1 \sim 5$ giây (tăng vọt **$+16.45\%$ mAP** so với Baidu 2021).
  - Tại cuộc thi **SoccerNet Action Spotting Challenge CVPR 2022**: E2E-Spot giành vị trí **Á quân (2nd Place)** với **$66.73\%$ Average-mAP**, đồng thời **chiếm vị trí Top-1 tuyệt đối ở các sự kiện có hình ảnh hiển thị trên sân (74.84% mAP)**, vượt qua phương pháp quán quân của Soares et al. (72.84%).
  - *Ý nghĩa lịch sử:* Một mô hình End-to-End nhỏ gọn, huấn luyện trên 1 GPU đã đánh bại và vượt mặt các hệ thống tổ hợp 5-6 mô hình 3D cồng kềnh của năm 2021.

---

### 27. `Các Kết luận Kiến trúc Then chốt` (ID: `BM_SUMMARY`)
Khối tổng kết rút ra 3 bài học thiết kế sâu sắc cho toàn bộ lĩnh vực Video Action Understanding:
1. **Chất lượng biểu diễn cấp khung hình là yếu tố quyết định:** Việc huấn luyện End-to-End từ pixel thô quan trọng hơn rất nhiều so với việc cố gắng thiết kế các đầu mạng phía sau thật phức tạp.
2. **GSM là giải pháp vàng cho video:** Dịch chuyển $1/4$ số kênh mang lại năng lực mô hình hóa không-thời gian mạnh mẽ tương đương 3D CNN nhưng với **0 FLOPs bổ sung** và tiết kiệm bộ nhớ triệt để.
3. **Mô hình đuôi tối giản là tốt nhất:** 1 tầng Bi-GRU gọn nhẹ đạt hiệu năng tương đương hoặc vượt trội so với MS-TCN hay Transformer khi các vector đặc trưng đầu vào đã được học tối ưu cho bài toán.

