# Quy Trình Chuẩn Hóa & Tiền Xử Lý Dữ Liệu SoccerNet-v2
## Phục Vụ Module Trích Xuất Sự Kiện (Luồng A - Temporal Event Extractor)

> **Căn cứ kiến trúc pipeline:** [pipeline.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/pipeline.md)  
> **Căn cứ yêu cầu dữ liệu:** [data.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/data.md)  
> **Căn cứ kết quả khai phá dữ liệu:** [soccernet_v2_eda_report.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2_eda_report.md)  

---

## 1. Mục Tiêu & Phạm Vi Ứng Dụng

Tài liệu này quy định chi tiết quy trình xử lý và làm sạch dữ liệu từ bộ dữ liệu gốc **SoccerNet-v2 (500 trận đấu, 110.458 sự kiện, 17 classes)** để phục vụ việc huấn luyện và kiểm thử mô hình **Luồng A (Temporal Event Spotting - kiến trúc E2E-Spot)** trong Pipeline Bình Luận Viên Trực Tuyến Đa Tầng.

Nhãn SoccerNet-v2 nguyên bản không thể đưa trực tiếp vào mạng nơ-ron học sâu nếu chưa qua các bước xử lý lọc nhiễu, làm mềm nhãn thời gian và cân bằng lớp được đặc tả dưới đây.

---

## 2. Các Đặc Tính Dữ Liệu Trọng Yếu Rút Ra Từ EDA

Dựa trên kết quả phân tích tại [soccernet_v2_eda_report.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2_eda_report.md):

1. **Mất cân bằng lớp cực đoan (691,52 lần):**
   - 5 lớp phổ biến nhất (*Ball out of play*, *Throw-in*, *Foul*, *Indirect free-kick*, *Clearance*) chiếm **73,17%** tổng số nhãn.
   - Các biến cố bước ngoặt (*Penalty*, *Red card*, *Yellow $\to$ Red card*) chỉ chiếm **0,25%**. *Goal* chỉ chiếm **1,54%**.
2. **Nhiễu thị giác từ thuộc tính `not shown` (17,49%):**
   - Có **19.319 sự kiện** không hề xuất hiện trên góc quay trực tiếp lúc diễn ra (do đài truyền hình đang phát lại pha quay chậm, chiếu cận cảnh HLV, hoặc khán đài).
   - Tỷ lệ che khuất cực cao ở các tình huống bóng chết: *Kick-off* (**72,60%**), *Clearance* (**54,53%**), *Indirect free-kick* (**45,50%**).
3. **Đặc tính thời gian co cụm & dồn dập:**
   - Trung vị khoảng cách giữa 2 sự kiện liên tiếp chỉ là **8,74 giây**.
   - Có tới **32,62%** các sự kiện diễn ra dồn dập cách nhau $\le 5$ giây.
4. **Nhãn mốc thời gian cứng (Hard Spot):**
   - Nhãn nguyên bản đánh đúng 1 frame điểm nổ. Nếu không làm mềm nhãn thời gian, sai lệch dù chỉ $0,1$ giây cũng bị phạt lỗi cực đại, làm mất ổn định gradient.

---

## 3. Quy Trình 5 Bước Tiền Xử Lý Dữ Liệu Chi Tiết

```mermaid
flowchart TD
    Raw["Dữ liệu thô SoccerNet-v2<br/>(Video 25 FPS CFR + Labels-v2.json)"] --> Step1["Bước 1: Lọc bỏ nhiễu 'not shown'<br/>Chỉ giữ mẫu visible cho tập Train"]
    Step1 --> Step2["Bước 2: Làm mềm nhãn thời gian<br/>Gaussian Label Smoothing (σ = 1.0s)"]
    Step2 --> Step3["Bước 3: Cân bằng lớp & Đánh trọng số<br/>Under-sample bóng chết + Focal Loss (γ = 2.0)"]
    Step3 --> Step4["Bước 4: Cắt lát cửa sổ & Hạ tần<br/>Subsample 12.5 FPS, Window 6s (75 frames), Stride 2s"]
    Step4 --> Dataset["Tập Dữ Liệu Chuẩn Hóa Cho E2E-Spot<br/>(Tensor X: 1x3x75x224x224, Target Y: 75x17)"]
```

---

### BƯỚC 1: Lọc Bỏ Nhiễu Thị Giác (`visibility` Filtering)

* **Vấn đề giải quyết:** Tránh để mô hình học đặc trưng rác từ các khung hình đang chiếu khán đài/HLV nhưng lại bị gán nhãn hành động bóng đá.
* **Chiến lược phân bổ:**
  * **Tập Huấn luyện (Train Split):**
    * Loại bỏ hoàn toàn ($100\%$) các mẫu sự kiện có nhãn `"visibility": "not shown"`.
    * Với các frame thuộc tình huống `not shown`, đặt mặt nạ tính lỗi $M_t = 0$ (không tính gradient loss vào các frame này).
  * **Tập Đánh giá & Kiểm thử (Validation / Test Split):**
    * Giữ nguyên đầy đủ để đánh giá cả 2 chỉ số: mAP trên tập chỉ nhìn thấy (`Visible mAP`) và mAP trên toàn bộ (`All mAP`) theo chuẩn thi đấu quốc tế.
* **Bảo toàn sự kiện đinh:** Toàn bộ các biến cố lớn (*Penalty* $100\%$ visible, *Goal* $99,94\%$ visible, *Red card* $98,18\%$ visible) đều được giữ lại trọn vẹn trong tập huấn luyện.

---

### BƯỚC 2: Làm Mềm Nhãn Thời Gian (Temporal Gaussian Label Smoothing)

* **Vấn đề giải quyết:** Hành động bóng đá (tiếp xúc bóng, tranh chấp, bóng vào lưới) là một quá trình liên tục kéo dài $0,5 - 1,5$ giây, không phải một điểm rời rạc 1 frame.
* **Công thức biến đổi:**
  * Tại mỗi mốc sự kiện $t_{\text{spot}}$ của lớp $c$, nhãn mục tiêu cứng $y_t \in \{0, 1\}$ được thay thế bằng phân bố Gauss liên tục trong bán kính dung sai $\Delta t = \pm 1,5\text{ giây}$:
    $$y_t^{(c)} = \exp\left(-\frac{(t - t_{\text{spot}})^2}{2\sigma^2}\right), \quad \text{với } \sigma = 1.0\text{ giây}$$
  * Giá trị $y_t^{(c)} \in [0.0, 1.0]$, đạt cực đại $1.0$ tại chính xác frame va chạm $t_{\text{spot}}$ và giảm dần mượt mà ra hai phía.
* **Lợi ích:** Tránh hiện tượng mô hình bị phạt oan khi dự đoán lệch $0,1 - 0,2$ giây so với người gán nhãn thủ công; gradient huấn luyện trở nên ổn định và hội tụ nhanh hơn.

---

### BƯỚC 3: Giải Quyết Mất Cân Bằng Lớp Cực Đoan (Class Re-balancing)

* **Vấn đề giải quyết:** Tỷ số chênh lệch $691,52$ lần khiến mô hình có xu hướng bỏ qua các lớp hiếm.
* **Quy trình xử lý kết hợp 3 tầng:**
  1. **Lược bớt mẫu phổ biến (Under-sampling):**
     * Ngẫu nhiên loại bỏ $50\% - 60\%$ các đoạn video chỉ chứa nhãn `Ball out of play` đơn điệu không có tranh chấp.
  2. **Tăng cường mẫu hiếm (Temporal Jittering & Augmentation):**
     * Với các clip chứa `Goal`, `Penalty`, `Red card`, `Yellow -> Red card`: Thực hiện nhân bản dữ liệu bằng cách dịch chuyển nhẹ cửa sổ thời gian (Temporal Jittering $\pm 0,5\text{s}$), lật ngang ngẫu nhiên (Horizontal Flip) và biến thiên độ sáng nhẹ.
  3. **Hàm mất mát Class-Balanced Focal Loss:**
     * Áp dụng Focal Loss với hệ số điều chế $\gamma = 2.0$ để dìm trọng số của các mẫu dễ (easy examples) và tập trung vào các mẫu khó:
       $$\mathcal{L}_{\text{focal}}(p_t) = -\alpha_c (1 - p_t)^\gamma \log(p_t)$$
     * Hệ số $\alpha_c$ được tính nghịch đảo căn bậc hai của tần suất xuất hiện lớp: $\alpha_c = \frac{1}{\sqrt{N_c}}$.

---

### BƯỚC 4: Cắt Lát Cửa Sổ Trượt & Hạ Tần Lấy Mẫu (Sliding Window & Subsampling)

* **Quy cách video đầu vào:**
  * Video chuẩn SoccerNet-v2: Tốc độ cố định **25.0 FPS (CFR)**, kích thước $398 \times 224$.
* **Hạ tần lấy mẫu (Subsampling):**
  * Lấy mẫu cách frame (bỏ frame chẵn, giữ frame lẻ) để đưa tốc độ về **12.5 FPS**.
  * Việc hạ tần này tiết kiệm $50\%$ chi phí tính toán GPU mà hoàn toàn không làm mất mát thông tin chuyển động của các pha bóng.
* **Thông số cửa sổ trượt:**
  * **Độ dài cửa sổ chuẩn ($W$):** $6.0\text{ giây} = 75\text{ frames}$ (hoặc khối $15.0\text{ giây} = 187\text{ frames}$ cho chế độ chunk dài).
  * **Bước trượt ($S$):** $2.0\text{ giây} = 25\text{ frames}$ @ 12.5 FPS.
  * **Độ gối đầu (Overlap):** $4.0\text{ giây}$ ($66,7\%$) giúp đảm bảo không bỏ sót bất kỳ pha bóng nào nằm ở biên của hai cửa sổ kế tiếp.
* **Chuẩn hóa không gian:** Resize khung hình về $224 \times 224$ pixels, chuẩn hóa kênh màu RGB về dải $[0.0, 1.0]$.

---

### BƯỚC 5: Bộ Lọc Cực Đại Thời Gian (1D Temporal NMS) Khi Suy Luận

* **Vấn đề giải quyết:** Xử lý hiện tượng kích hoạt lặp trên nhiều frame kế cận và giải quyết cụm sự kiện dồn dập ($32,62\%$ sự kiện xảy ra $\le 5$s).
* **Quy trình thực thi:**
  1. Đầu ra của mô hình E2E-Spot là ma trận xác suất $\mathbf{P} \in \mathbb{R}^{T \times 17}$ cho $T$ frames trong cửa sổ.
  2. Áp dụng thuật toán **Non-Maximum Suppression trên trục thời gian 1D (1D Temporal NMS)** độc lập cho từng class:
     * Tìm frame có xác suất cao nhất $p_{\max} \ge 0.5$.
     * Triệt tiêu (đặt về 0) toàn bộ các đỉnh lân cận cùng class trong bán kính thời gian $R_{\text{suppress}} = 2.0\text{ giây}$.
     * Lặp lại cho đến khi không còn đỉnh nào vượt ngưỡng.
  3. Kết quả được đẩy vào **Timeline Event Registry** của Pipeline để tiếp tục khử trùng lặp giữa các cửa sổ trượt gối đầu.

---

## 4. Đặc Tả Cấu Trúc Mẫu Dữ Liệu Sau Khi Tiền Xử Lý $(X \to Y)$

Mỗi mẫu huấn luyện nạp vào mô hình Luồng A (E2E-Spot) có cấu trúc chuẩn như sau:

* **Tensor đầu vào ($X$):**
  $$\mathbf{X} \in \mathbb{R}^{1 \times 3 \times 75 \times 224 \times 224}, \quad \text{dtype = float32}$$
  *(1 batch, 3 kênh RGB, 75 frames thời gian tương ứng 6 giây, kích thước 224x224)*.

* **Ma trận nhãn mục tiêu ($Y$):**
  $$\mathbf{Y} \in \mathbb{R}^{75 \times 17}, \quad y_{t, c} \in [0.0, 1.0], \quad \text{dtype = float32}$$
  *(75 bước thời gian $\times$ 17 classes hành động, chứa các giá trị nhãn Gaussian mượt)*.

* **Mặt nạ hợp lệ ($M$):**
  $$\mathbf{M} \in \{0, 1\}^{75}, \quad \text{dtype = bool}$$
  *($M_t = 0$ nếu frame thuộc khoảng thời gian `not shown`, $M_t = 1$ cho các frame hợp lệ)*.

---

## 5. Kết Luận

Bằng việc áp dụng nghiêm ngặt 5 bước tiền xử lý trên:
1. Bộ dữ liệu SoccerNet-v2 được làm sạch triệt để khỏi các khung hình "rác" không có hình ảnh hành động.
2. Mô hình Luồng A (E2E-Spot) tránh được nguy cơ bị chi phối bởi các nhãn bóng chết thông thường và học nhạy bén các pha bóng bước ngoặt trận đấu.
3. Độ trễ và tính toán được tối ưu hóa hoàn toàn, đảm bảo chạy ổn định trong ngân sách $2.2\text{ GB VRAM}$ và thời gian xử lý $8.3\text{ ms} / \text{cửa sổ 6s}$ như thiết kế tại [pipeline.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/pipeline.md).
