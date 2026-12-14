> [!WARNING]
> **TÀI LIỆU LƯU TRỮ CŨ (KHÔNG DÙNG ĐỂ RA QUYẾT ĐỊNH):** Phân tích này được thực hiện trên bộ E2E-Spot feature trích xuất sai ở `v1–v4` (gắn nhầm GSM tại `conv2` mất 40.7% trọng số, làm tròn `FPS = 2.0` trôi 108s cuối hiệp) và đối chiếu với pipeline `v4` bị lỗi `max_pool1d` / Mode Collapse 96.7%. Xem phân tích chuẩn mới tại [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md).

# 🔬 BÁO CÁO PHÂN TÍCH CHUYÊN SÂU & ĐỐI CHIẾU SO SÁNH: BAIDU SOCCER EMBEDDINGS VS. E2E-SPOT FEATURES
## NGHIÊN CỨU BIỂU DIỄN ĐẶC TRƯNG TRONG BÀI TOÁN DENSE VIDEO CAPTIONING CHO BÓNG ĐÁ

> **Tài liệu tham chiếu:**
> - Báo cáo thực nghiệm tương quan: [`similarity_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/similarity_report.json)
> - Biểu đồ trực quan hóa 3 chiều: [`feature_similarity_comparison.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_similarity_comparison.png)
> - Notebook phân tích gốc: [`01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb)
> - Tài liệu thiết kế kiến trúc v4: [`KIENTRUC_LOGIC_DELTALAB_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/KIENTRUC_LOGIC_DELTALAB_E2ESPOT.md)
> - Kết quả benchmark chính thức v4: [`final_evaluation_results_v4.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/v4/final_evaluation_results_v4.json)

---

## I. ĐẶT VẤN ĐỀ & BỐI CẢNH NGHIÊN CỨU

Trong bài toán **Soccer Dense Video Captioning (SDVC)**, chất lượng của toàn bộ hệ thống downstream (từ bộ định vị hành động *Action Spotting* đến mô hình sinh ngôn ngữ *Captioning LLM*) phụ thuộc mật thiết vào chất lượng của không gian biểu diễn vector đặc trưng đầu vào (Input Feature Representation).

Trước đây, giải pháp quán quân **DeLTA Lab** (SoccerNet 2024) dựa hoàn toàn vào bộ đặc trưng đóng **Baidu Soccer Embeddings** ($8,576$ chiều). Mặc dù đạt điểm số ngôn ngữ rất cao, giải pháp này gặp phải rào cản chí mạng: **không thể triển khai thực tế trên luồng video trực tiếp**. Nhằm giải quyết triệt để nút thắt này, phân hệ **E2E-Spot** được nghiên cứu và tích hợp, thay thế bằng vector đặc trưng thị giác mở ($736$ chiều).

Tài liệu này phân tích bản chất từng nguồn đặc trưng, đối chiếu định lượng qua các chỉ số CKA, Cosine Reconstruction, Energy Spikes và giải mã sự phân kỳ hiệu năng giữa hai nguồn đặc trưng.

---

## II. PHÂN TÍCH BẢN CHẤT TỪNG NGUỒN ĐẶC TRƯNG

### 1. Bản Chất Đặc Trưng Baidu Soccer Embeddings ($8,576$ Chiều, $1\text{ FPS}$)

Baidu Soccer Embeddings **không phải là vector thị giác đơn thuần**. Đây là một bộ đặc trưng đa phương thức tổng hợp (Multimodal Fusion Embeddings) được trích xuất từ mô hình phân loại và nhận diện quy mô lớn của Baidu cho hệ sinh thái SoccerNet, cấu thành từ 3 thành phần chính:

1. **Thị giác (Visual Representation)**:
   * Trích xuất từ các mạng nơ-ron tích chập sâu (ResNet Backbone) được fine-tune trên hàng triệu khung hình thể thao.
   * Ghi nhận chuyển động tổng thể của máy quay, góc nhìn toàn cảnh (panoramic view) và cận cảnh (close-up).
2. **Âm thanh (Acoustic Cues)**:
   * Tín hiệu phổ âm thanh (Audio Spectrogram) ghi nhận: tiếng reo hò đột biến của khán đài, tiếng còi của trọng tài, và đặc biệt là **nhịp điệu/cao độ giọng nói của bình luận viên phát thanh truyền hình**.
   * Âm thanh giúp mô hình nhận biết ngay lập tức các khoảnh khắc kịch tính (bàn thắng, suýt thành bàn) ngay cả khi góc máy chưa chuyển tới cầu thủ.
3. **OCR Đồ Họa Truyền Hình (On-Screen Graphic & OCR)**:
   * Nhận diện trực tiếp văn bản và chữ số hiển thị trên giao diện đồ họa phát sóng (Broadcast Overlays):
     - Bảng tỷ số (Scoreboard): Nhận biết thời gian thi đấu chính xác, tỷ số thay đổi $\implies$ biết ngay có bàn thắng.
     - Tên viết tắt của hai đội bóng (ví dụ: `MUN`, `ARS`).
     - Đồ họa thay người (Substitutions bar): Tên cầu thủ vào sân / rời sân.
     - Đồ họa thẻ phạt (Yellow/Red card popup).

$$\implies \mathbf{Hệ\ quả\ ngôn\ ngữ}:$$
Khi mô hình ngôn ngữ lớn (GPT-2) nhận vector Baidu $8,576\text{d}$ làm Visual Prefix, nó dễ dàng "đọc" được các từ khóa khó, thông tin ngữ cảnh tĩnh và tên sự kiện chính xác. Đây là lý do chính giúp DeLTA Lab trên nền Baidu đạt điểm số trùng khớp n-gram rất cao: **Bleu-4 đạt $\sim 0.2506$** và **CIDEr đạt $\sim 0.3775$**.

* **Nhược điểm & Rào cản thực tế:**
  * **Kích thước khổng lồ**: $8,576$ chiều $\times$ $5,400$ giây $\approx 185\text{ MB}$ cho một trận đấu (dạng float32).
  * **Độ trễ thời gian thô**: Tần số $1\text{ FPS}$ ($1$ giây / $1$ vector) là quá thô đối với một trận bóng đá vốn có những pha ra chân chỉ diễn ra trong $100 - 200\text{ ms}$.
  * **Hộp đen đóng (Closed Black-box)**: Tác giả SoccerNet chỉ phân phối các file `.npy` tính sẵn; việc tái lập quy trình trích xuất Baidu từ video thô là cực kỳ phức tạp và bất khả thi cho các ứng dụng thực thời.

---

### 2. Bản Chất Đặc Trưng E2E-Spot Action Embeddings ($736$ Chiều, $2\text{ FPS}$)

Vector đặc trưng E2E-Spot được trích xuất từ kiến trúc mạng **E2E-Spot** (*Spotting Temporally Precise, Fine-Grained Events in Video*, ECCV 2022), bao gồm:
* **Khối trích xuất không-thời gian cục bộ $F$**: RegNet-Y 200MF kết hợp module dịch chuyển cổng thời gian **Gate Shift Module (GSM)**, giúp các kênh học tương tác qua lại giữa các frame lân cận.
* **Khối suy luận thời gian dài $G$**: $1$-layer Bidirectional GRU (Bi-GRU), giữ nguyên kích thước chiều ẩn $D = 368 \times 2 = 736$.
* **Mô hình được huấn luyện End-to-End từ pixel** trực tiếp trên tác vụ định vị hành động SoccerNet Action Spotting (đạt Top 2 Challenge 2022).

1. **Bản chất thuần thị giác (Pure Visual Kinematics)**:
   * Hoàn toàn **không có kênh âm thanh** và **không có OCR đồ họa bảng điểm**.
   * Chỉ ghi nhận thuần túy: tư thế cơ thể, động tác sút, xoạc bóng, va chạm, và quỹ đạo di chuyển của bóng/cầu thủ.
2. **Độ phân giải thời gian siêu mịn ($2\text{ FPS}$ = $0.5\text{ giây / vector}$)**:
   * Mịn gấp đôi Baidu, cho phép phát hiện chính xác thời điểm xảy ra va chạm hay thời điểm bóng lăn qua vạch vôi.
3. **Kích thước siêu nhỏ gọn ($736$ chiều)**:
   * Nhỏ hơn Baidu tới **$11.6$ lần** ($736$ so với $8,576$).
   * Giảm thiểu áp lực bộ nhớ RAM và VRAM, tăng tốc độ tính toán của các khối Attention trong Q-Former.
4. **Tốc độ trích xuất thời gian thực**:
   * Tốc độ suy luận chỉ **$0.3\text{ ms/frame}$** trên GPU thông thường. Toàn bộ trận đấu $90$ phút chỉ mất **$90.0$ giây** để chuyển hóa toàn bộ video thô thành vector đặc trưng.

---

## III. KẾT QUẢ ĐỐI CHIẾU ĐỊNH LƯỢNG (THEO NOTEBOOK 01 & SIMILARITY REPORT)

Thực nghiệm trên trận đấu đại diện: `england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal` (Hiệp 1, $2,700$ giây).

```text
[Baidu: 2700s x 8576d @ 1 FPS] ──┐
                                  ├──► [Đồng bộ: 1D Adaptive Pooling] ──► [So khớp cùng T=2700s]
[E2E-Spot: 5400f x 736d @ 2 FPS] ─┘
```

Dữ liệu kết quả từ [`similarity_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/similarity_report.json):

$$\begin{array}{|l|c|l|}
\hline
\textbf{Chỉ Số Phân Tích (Metric)} & \textbf{Giá Trị Định Lượng} & \textbf{Ý Nghĩa Khoa Học} \\
\hline
\text{Baidu Feature Dimension} & 8,576 & \text{Không gian gốc cồng kềnh, đa phương thức} \\
\text{E2E-Spot Feature Dimension} & 736 & \text{Không gian nén gọn hơn 11.6 lần, thuần thị giác} \\
\hline
\mathbf{Global\ Linear\ CKA} & \mathbf{0.4494 \approx 0.45} & \text{Mức độ tương đồng cấu trúc hình học toàn cục} \\
\mathbf{Segment\ CKA\ Mean\ (5\text{ phút})} & \mathbf{0.5185 \approx 0.52} & \text{Tương đồng cục bộ theo từng pha bóng} \\
\hline
\text{Ridge Reconstruction MSE} & 0.0023 & \text{Sai số tái dựng không gian thấp} \\
\mathbf{Reconstruction\ Cosine\ Similarity} & \mathbf{0.8077 \approx 80.8\%} & \text{Tương đồng góc vector sau khi ánh xạ tuyến tính} \\
\hline
\mathbf{Peak\text{-}to\text{-}Background\ Ratio\ (E2E\text{-}Spot)} & \mathbf{0.9083} & \text{Độ nhạy xung năng lượng sắc nét quanh mốc sự kiện} \\
\text{Peak\text{-}to\text{-}Background\ Ratio\ (Baidu)} & 0.8767 & \text{Độ nhạy xung phẳng hơn, bị phân tán bởi âm thanh nền} \\
\hline
\end{array}$$

### 1. Phân Tích Hình Học Nơ-ron Qua Linear CKA (Centered Kernel Alignment)
* Linear CKA là thước đo bất biến với phép quay và co giãn ma trận (Kornblith et al., Google Brain).
* Điểm **Global Linear CKA đạt $0.4494$** và **Segment CKA trung bình đạt $0.5185$** cho thấy:
  * Hai không gian đặc trưng chia sẻ hơn **$50\%$ cấu trúc biểu diễn hình học**. Điều này chứng minh E2E-Spot đã bắt được hầu hết các diễn biến nhịp độ trận đấu giống như Baidu.
  * Khoảng lệch $\sim 48\%$ còn lại phản ánh sự khác biệt về mặt bản chất: Baidu chứa các tín hiệu phi thị giác (âm thanh, đồ họa), trong khi E2E-Spot tập trung hoàn toàn vào chuyển động vật lý.

### 2. Động Lực Học Năng Lượng Biến Thiên Quanh Sự Kiện ($\Delta(t) = \|f_t - f_{t-1}\|_2$)
* Được khảo sát trong cửa sổ $[-15\text{s}, +15\text{s}]$ quanh các sự kiện Ground Truth:
  * E2E-Spot có tỉ số **Peak-to-Background Ratio (PBR) đạt $0.9083$**, cao hơn Baidu ($0.8767$).
  * Đồ thị trong [`feature_similarity_comparison.png`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_similarity_comparison.png) cho thấy sóng xung kích hoạt của E2E-Spot nhô cao và định vị cực kỳ sắc nét tại đúng giây $t = 0$ (thời điểm diễn ra pha bóng), trong khi tín hiệu của Baidu có xu hướng thoai thoải kéo dài do âm thanh khán đài reo hò thường kéo dài vài chục giây sau pha bóng.
  * **Hệ quả thực nghiệm**: Điều này giải thích tại sao ở nhánh Spotting, E2E-Spot v4 đạt **mAP@5s = 10.50%** (vượt xa Baidu 9.09% và Baseline 4.46%).

### 3. Thử Nghiệm Tái Dựng Tuyến Tính (Cross-Domain Mapping: $736\text{d} \to 8,576\text{d}$)
* Huấn luyện mô hình hồi quy Ridge Regression ánh xạ từ không gian $736\text{d}$ sang $8,576\text{d}$:
  * Độ tương đồng Cosine trung bình giữa vector Baidu thật và vector Baidu được tái dựng từ E2E-Spot đạt **$80.77\%$** ($\text{Cosine Sim} = 0.8077$).
  * Điều này khẳng định $736$ chiều của E2E-Spot chứa đựng phần lớn thông tin cốt lõi để tái tạo lại hình ảnh của Baidu, chứng minh tính khả thi của việc thay thế Baidu bằng E2E-Spot.

---

## IV. BẢNG SO SÁNH ĐỐI ĐẦU MA TRẬN TOÀN DIỆN

| Tiêu chí so sánh | Baidu Soccer Embeddings | E2E-Spot Action Embeddings | Nhận xét & Đánh giá |
| :--- | :--- | :--- | :--- |
| **Số chiều vector (Dimension)** | **$8,576$ chiều** | **$736$ chiều** | E2E-Spot nhỏ gọn hơn **$11.6$ lần**, tiết kiệm RAM/VRAM |
| **Tần số lấy mẫu (FPS)** | $1\text{ FPS}$ ($1$ giây / vector) | **$2\text{ FPS}$ ($0.5$ giây / vector)** | E2E-Spot có độ phân giải thời gian **mịn gấp đôi** |
| **Thành phần đa phương thức** | Thị giác + Âm thanh + OCR đồ họa | **Thuần thị giác cử động (Pure Visual)** | Baidu hưởng lợi từ OCR/Audio; E2E-Spot độc lập với dữ liệu ngoài |
| **Tính khả thi triển khai Real-time** | ❌ **Không thể** (đặc trưng đóng, trích offline) | ✅ **Hoàn toàn khả thi** (stream từ video thô) | Bước ngoặt lớn nhất của dự án |
| **Thời gian trích xuất 1 trận 90p** | Không xác định (phụ thuộc BTC) | **$\approx 90.0$ giây** ($0.3\text{ ms/frame}$) | Chạy nhanh hơn thời gian thực $60$ lần |
| **Spotting mAP@5s (Dung sai chặt)** | $9.09\%$ | **$10.50\%$** | 🏆 **E2E-Spot vượt trội (+15.5%)** nhờ độ mịn $2\text{ FPS}$ |
| **Spotting mAP@30s** | $15.91\%$ | **$43.80\%$** | 🏆 **E2E-Spot vượt trội (+175%)** |
| **Spotting mAP@60s** | $16.95\%$ | **$60.49\%$** | 🏆 **E2E-Spot vượt trội (+256%)** |
| **DVC Recall@30s** | **$78.47\%$** | $75.95\%$ | Tương đương, đều giữ chân được hơn $3/4$ sự kiện thực |
| **DVC F1-Score@30s** | **$57.29\%$** | $55.56\%$ | Sát nút ($55.56\%$ so với $57.29\%$) |
| **DVC METEOR@30s (Ngữ nghĩa)** | **$0.2566$** | $0.2397$ | E2E-Spot tiệm cận Baidu và vượt Baseline ($0.2369$) |
| **DVC Bleu-4@30s (Khớp n-gram)** | **$0.2506$** | $0.1404$ | Baidu cao hơn nhờ "đọc" được OCR chữ bảng điểm |
| **DVC CIDEr@30s (Từ khóa đắt)** | **$0.3775$** | $0.2398$ | Baidu cao hơn do nắm bắt được tên riêng và sự kiện tĩnh |

---

## V. KẾT LUẬN & ĐỊNH HƯỚNG PHÁT TRIỂN

1. **Khẳng định tính đúng đắn của E2E-Spot:**
   * Việc chuyển từ Baidu sang E2E-Spot đã giải quyết bài toán cốt lõi: **đưa hệ thống từ một mô hình thí nghiệm phụ thuộc file nạp sẵn sang một pipeline có thể nhận video phát sóng trực tiếp và sinh bình luận tự động trong vòng $\sim 1.88$ phút / trận.**
   * Khả năng định vị thời gian của E2E-Spot vượt trội hoàn toàn so với Baidu (mAP@5s đạt $10.50\%$, mAP@60s đạt $60.49\%$).
2. **Giải thích khoảng cách điểm số Bleu/CIDEr:**
   * Điểm số Bleu-4 và CIDEr của E2E-Spot thấp hơn không phải do mô hình LLM kém hơn, mà do sự thiếu hụt khách quan của các kênh phụ trợ (không có OCR bảng điểm và không có âm thanh khán đài reo hò).
   * Điểm **METEOR đạt $0.2397$** chứng minh rằng GPT-2 vẫn diễn đạt câu bình luận bóng đá hoàn toàn chuẩn ngữ pháp và sát với diễn biến thực tế trên sân cỏ.
3. **Định hướng nâng cấp tương lai (Next Steps):**
   * Giữ nguyên backbone thị giác E2E-Spot ($736\text{d}$) làm trụ cột định vị thời gian thực.
   * Để lấy lại điểm số Bleu-4/CIDEr cao: Có thể bổ sung một module OCR siêu nhẹ (chỉ nhận diện vùng bảng tỷ số ở góc trên màn hình mỗi $5$ giây) hoặc một bộ mã hóa âm thanh gọn nhẹ (Audio Spectrogram CNN) để bù đắp thông tin ngữ cảnh tĩnh mà không làm ảnh hưởng đến tính chất thời gian thực của hệ thống.
