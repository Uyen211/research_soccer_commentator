# BÁO CÁO PHÂN TÍCH VẤN ĐỀ TOÀN DIỆN: KẾT QUẢ THỰC NGHIỆM & GIẢI PHẪU LỖI KIẾN TRÚC
## MODULE TRÍCH XUẤT SỰ KIỆN (EVENT EXTRACTOR V1)
### Đối Chiếu Đặc Tả Kiến Trúc Pipeline vs Kết Quả Triển Khai Thực Nghiệm

> **Quy chuẩn thực hiện:**  
> - Báo cáo này **TẬP TRUNG TUYỆT ĐỐI VÀO VIỆC PHÂN TÍCH BẢN CHẤT CÁC VẤN ĐỀ, SAI LỆCH VÀ NGHẼN CỔ CHAI** giữa lý thuyết đặc tả tại [event_extractor_pipeline_architecture.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v1/event_extractor/event_extractor_pipeline_architecture.md) và kết quả thực tế thu được tại [src/event_extractor/output/event_extractor_complete_submission/](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/).  
> - Báo cáo phân định rạch ròi giữa **Lỗi thực thi / lập trình (Implementation Bugs)** và **Lỗi kiến trúc bản chất (Structural Architectural Flaws)**.
> - **Tuyệt đối tuân thủ kỷ luật phân tích: Chỉ tập trung mổ xẻ nguyên nhân và cơ chế gây lỗi, không tự ý đưa ra các đề xuất giải pháp.**

---

## 📌 PHẦN 1: TỔNG HỢP VÀ PHÂN TÍCH KẾT QUẢ HUẤN LUYỆN & ĐO ĐẠC THỰC TẾ

### 1.1. Diễn Biến Tiến Trình Huấn Luyện (Training Dynamics & Early Stopping)

Theo nhật ký huấn luyện tại [training_history.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/training_history.csv) và thông số ghi nhận thực tế trên hệ thống:

| Epoch | Learning Rate (LR) | Train Loss | Validation Loss | Thời Gian (giây) | Trạng Thái Early Stopping (Patience = 3, Min Delta = 0.005) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **01/15** | $5.00 \times 10^{-5}$ | $1.6433$ | $1.8031$ | $2.867,1\text{s}$ ($\approx 47.8\text{m}$) | Lưu Best Checkpoint (Val Loss: $1.8031$) |
| **02/15** | $2.75 \times 10^{-4}$ | **`inf`** | $1.7566$ | $3.002,4\text{s}$ ($\approx 50.0\text{m}$) | Giảm $0.0465$ $\to$ Lưu Best Checkpoint (Val Loss: $1.7566$) |
| **03/15** | $5.00 \times 10^{-4}$ | $1.6535$ | $1.5846$ | $3.015,8\text{s}$ ($\approx 50.3\text{m}$) | Giảm $0.1720$ $\to$ Lưu Best Checkpoint (Val Loss: $1.5846$) |
| **04/15** | $4.93 \times 10^{-4}$ | **`inf`** | **$1.4231$** | $3.017,7\text{s}$ ($\approx 50.3\text{m}$) | Giảm $0.1615$ $\to$ **Lưu Best Checkpoint Tối Ưu (Val Loss: $1.4231$)** |
| **05/15** | $4.71 \times 10^{-4}$ | **`inf`** | $1.7133$ | $3.018,3\text{s}$ ($\approx 50.3\text{m}$) | Tăng $+0.2902$ $\to$ **Patience: 1/3** (Không cải thiện) |
| **06/15** | $4.37 \times 10^{-4}$ | $1.4678$ | $1.4418$ | $3.019,9\text{s}$ ($\approx 50.3\text{m}$) | Cao hơn Best $1.4231$ $\to$ **Patience: 2/3** (Không cải thiện) |
| **07/15** | $3.92 \times 10^{-4}$ | $1.4315$ | $1.6572$ | $3.021,2\text{s}$ ($\approx 50.4\text{m}$) | Tăng $+0.2154$ $\to$ **Patience: 3/3 $\implies$ KÍCH HOẠT EARLY STOPPING** |

#### Các hiện tượng bất thường nghiêm trọng trong tiến trình huấn luyện:
1. **Hiện tượng tràn số vô cực (`Train Loss: inf`):** Xuất hiện tại $3/7$ epochs (Epoch 2, Epoch 4, Epoch 5). Trong các epoch này, tại một số bước cập nhật, giá trị loss bùng nổ vượt ngưỡng biểu diễn số học thực của kiểu dữ liệu, làm biến số tích lũy `total_train_loss` bị nhiễm độc và biến thành `inf` cho toàn bộ epoch.
2. **Dao động bất ổn định của Validation Loss:** Sau khi chạm đáy ở Epoch 4 ($1.4231$), Val Loss bật tăng mạnh lên $1.7133$ ở Epoch 5 (tăng tới $+20.4\%$), hạ xuống $1.4418$ ở Epoch 6, rồi lại vọt lên $1.6572$ ở Epoch 7. Đường cong loss không thể hiện sự hội tụ đơn điệu trơn tru mà dao động dữ dội quanh đáy.
3. **Kích hoạt ngắt sớm ở Epoch 7:** Hệ thống ngắt huấn luyện ngay tại Epoch 7 do chạm ngưỡng kiên nhẫn 3 lần liên tiếp, tổng thời gian huấn luyện tiêu tốn **$20.962\text{ giây} \approx 5.82\text{ giờ}$** nhưng mô hình chỉ mới học qua được chưa đầy một nửa số epoch dự kiến (7/15 epochs).

---

### 1.2. Đánh Giá Độ Chính Xác Điểm Nhận Diện Sự Kiện (mAP Benchmark)

Theo báo cáo nghiệm thu [latency_benchmark_report.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/reports/latency_benchmark_report.json) và [test_evaluation_report.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/reports/test_evaluation_report.csv) trên tập kiểm định:

| Chỉ Số Đánh Giá Nghiệm Thu | Mục Tiêu Ràng Buộc / Đặc Tả | Kết Quả Đạt Được Thực Tế | Mức Độ Chênh Lệch / Thất Bại |
| :--- | :---: | :---: | :--- |
| **Tổng số sự kiện thực tế (Ground-Truth)** | $237$ sự kiện | $237$ sự kiện | — |
| **Tổng số sự kiện mô hình AI phát hiện** | $\sim 200 - 250$ | **Đúng 2 sự kiện** | **Bỏ sót tới $235 / 237$ sự kiện (Tỷ lệ phát hiện chỉ đạt $0.84\%$)** |
| **Độ chính xác chặt (Tight-mAP @ 1.0s)** | $\ge 55.0\%$ | **$0.0000$ ($0.00\%$)** | **Thất bại hoàn toàn (Sụp đổ về $0$)** |
| **Độ chính xác trung bình (Average-mAP)** | $\ge 68.0\%$ | **$0.0067$ ($0.67\%$)** | **Thấp hơn mục tiêu hơn $100$ lần** |

Truy xuất tệp nhãn dự đoán xuất ra tại [results_spotting.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/predictions/england_epl/2016-2017/2017-05-13%20-%2014-30%20Manchester%20City%202%20-%201%20Leicester/results_spotting.json):
```json
{
  "UrlLocal": "england_epl/2016-2017/2017-05-13 - 14-30 Manchester City 2 - 1 Leicester",
  "predictions": [
    {"gameTime": "1 - 35:25", "label": "Shots off target", "position": "2125671", "half": "1", "confidence": "0.4915"},
    {"gameTime": "1 - 35:25", "label": "Shots on target",  "position": "2125676", "half": "1", "confidence": "0.5039"}
  ]
}
```
* Trên toàn bộ 45 phút của Hiệp 1, mô hình chỉ xuất hiện duy nhất 2 dự đoán, và cả 2 dự đoán này lại xuất hiện **tại cùng một giây thi đấu (Phút 35:25)**, cách nhau vỏn vẹn **$5\text{ mili-giây}$**.
* Toàn bộ 235 sự kiện thi đấu khác trong hiệp 1 (Bàn thắng, Thẻ phạt, Phạm lỗi, Phạt góc, Ném biên...) hoàn toàn bị mô hình bỏ qua (tỷ lệ False Negative lên tới **$99.16\%$**).

---

### 1.3. Khám Nghiệm Điểm Tin Cậy Trên 10 Sự Kiện Ground-Truth Tiêu Biểu

Bảng đo đạc phân phối điểm xác suất thô của mô hình trên 10 cửa sổ chứa sự kiện thật:

| # | Sự Kiện Ground-Truth (GT) | Mốc Thời Gian | Điểm AI Cho Lớp Thật | AI Đoán Lớp Gì Cao Nhất (Điểm Tối Đa) | Hiện Trạng Nhận Diện |
| :-: | :--- | :---: | :---: | :--- | :---: |
| 1 | `Kick-off` | 00:00 | $0.0132$ | `Throw-in` ($0.0434$) | ❌ BỎ SÓT |
| 2 | `Ball out of play` | 00:22 | $0.0256$ | `Yellow card` ($0.0523$) | ❌ BỎ SÓT |
| 3 | `Throw-in` | 00:24 | $0.0505$ | `Yellow card` ($0.0531$) | ❌ BỎ SÓT |
| 4 | `Clearance` | 01:31 | $0.1110$ | `Ball out of play` ($0.1531$) | ⚠️ ĐIỂM QUÁ THẤP |
| 5 | `Corner` | 03:00 | $0.0750$ | `Ball out of play` ($0.2034$) | ❌ BỎ SÓT |
| 6 | `Shots off target` | 03:02 | $0.1947$ | `Shots on target` ($0.2123$) | ⚠️ ĐIỂM QUÁ THẤP |
| 7 | `Shots on target` | 04:01 | $0.1884$ | `Ball out of play` ($0.1935$) | ⚠️ ĐIỂM QUÁ THẤP |
| 8 | `Foul` | 06:57 | $0.0303$ | `Throw-in` ($0.0418$) | ❌ BỎ SÓT |
| 9 | `Indirect free-kick` | 07:16 | $0.0222$ | `Ball out of play` ($0.0646$) | ❌ BỎ SÓT |
| 10 | `Direct free-kick` | 15:44 | $0.0845$ | `Ball out of play` ($0.2263$) | ❌ BỎ SÓT |

#### Đặc trưng phân phối điểm số của mô hình:
* **Điểm số trung bình dành cho lớp sự kiện thật:** chỉ đạt **$0.0795$** ($7.95\%$).
* **Điểm số cao nhất mà mô hình gán cho sự kiện thật:** chỉ đạt **$0.1947$** (ở pha dứt điểm `Shots off target`).
* **Điểm số thấp nhất trên sự kiện thật:** rớt xuống **$0.0132$** (ở sự kiện `Kick-off`).
* **Điểm tự tin trung bình cao nhất (bất kể lớp gì):** chỉ đạt **$0.1244$** ($12.44\%$). Điểm kích hoạt cao nhất trong toàn bộ 10 mẫu không vượt quá $0.2263$.

---

### 1.4. Đo Đạc Hiệu Năng Thông Lượng & Độ Trễ (Latency & Throughput Breakdown)

Theo báo cáo hiệu năng phần cứng tại [latency_benchmark_report.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/event_extractor/output/event_extractor_complete_submission/reports/latency_benchmark_report.json):

```
ĐO ĐẠC ĐỘ TRỄ SUY LUẬN TRÊN 415 CỬA SỔ TRƯỢT (MỖI BƯỚC STRIDE = 1.0 GIÂY VIDEO):
• Thời gian xử lý trung bình mỗi cửa sổ (Mean Latency):  2243.22 ms ± 227.92 ms
• Trung vị thời gian xử lý (P50 Median):               2302.80 ms
• Phân vị 95 (P95 Tail Latency):                       2549.33 ms
• Phân vị 99 (P99 Tail Latency):                       2614.57 ms
• Tỷ số thời gian thực (Real-Time Factor - XRT):        0.446x Real-time
• Tốc độ thông lượng khung hình thực tế (Throughput):    5.35 FPS
• Mức chiếm dụng bộ nhớ GPU đỉnh (Peak VRAM):           9344.47 MB (~9.12 GB)
```

#### So sánh trực diện với Ràng buộc R1 trong bản đặc tả kiến trúc:
* **Mục tiêu đặc tả trong [event_extractor_pipeline_architecture.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v1/event_extractor/event_extractor_pipeline_architecture.md) (§6.2):**
  - Thời gian xử lý ước tính: $18.2\text{ ms}$ cho $1.0\text{ giây}$ video mới.
  - Tốc độ tương đương: $54.9\times$ Real-time (vượt xa mức tối thiểu $25.0$ FPS).
* **Kết quả đo đạc thực tế khi vận hành:**
  - Thời gian xử lý thực tế: **$2.243,22\text{ ms} = 2.24\text{ giây}$** cho $1.0\text{ giây}$ video!
  - Tốc độ tương đương: **$0.446\times$ Real-time** (tốc độ khung hình thực tế chỉ đạt **$5.35$ FPS**).
  - Hệ thống xử lý chậm hơn thời gian thực **$2.24\text{ lần}$**, vi phạm nghiêm trọng Ràng buộc C1 và Giả định Vận hành Vùng đệm 5 phút.

---

## 📌 PHẦN 2: PHÂN TÍCH CÁC VẤN ĐỀ THỰC THI & LỖI LẬP TRÌNH (IMPLEMENTATION & NUMERICAL BUGS)

---

### 🚨 Lỗi 1: Sai lệch công thức hàm mất mát Focal Loss trong `MultiTaskSoccerLoss` (Khối 11)
* **Đối chiếu công thức:**
  * *Thiết kế chuẩn (§4.1):*
    $$\mathcal{L}_{\text{spot}} = - \frac{1}{TC} \sum \mathcal{M} \left[ \alpha_c \mathbf{(1 - \hat{p})^\gamma} y^* \log(\hat{p}) + (1 - \alpha_c) \mathbf{\hat{p}^\gamma} (1 - y^*) \log(1 - \hat{p}) \right]$$
  * *Mã nguồn thực tế trong notebook:*
    ```python
    focal_pos = - self.alpha * (y_star ** self.gamma) * torch.log(p_hat)
    focal_neg = - (1.0 - y_star) ** self.gamma * torch.log(1.0 - p_hat)
    ```
* **Cơ chế gây lỗi:**
  Lập trình viên viết nhầm hệ số điều biến $(1-\hat{p})^\gamma$ và $\hat{p}^\gamma$ thành $(y^*)^\gamma$ và $(1-y^*)^\gamma$. Trên toàn bộ $87.7\%$ khung hình nền ($y^* = 0$), hệ số trở thành $(1-0)^\gamma = \mathbf{1.0}$. Hệ số Focal Loss bị vô hiệu hóa hoàn toàn trên mẫu âm: Mọi khung hình nền dễ không hề bị dìm gradient, khiến gradient âm khổng lồ đè bẹp toàn bộ xác suất dự đoán của mô hình xuống dưới $0.20$.

---

### 🚨 Lỗi 2: Xung đột ranh giới giữa Phân phối điểm số và Ngưỡng lọc suy luận
* **Cơ chế:**
  * Do Lỗi 1, điểm số cao nhất của mô hình chỉ đạt $0.08 - 0.19$.
  * Nhưng mã nguồn suy luận `stream_inference_single_half` (Khối 13) lại áp đặt ngưỡng lọc cứng:
    ```python
    if score > threshold:  # threshold = 0.45!
    ```
    và Soft-NMS quy định `score >= 0.35`.
  * Ngưỡng $0.45$ nằm hoàn toàn ngoài tầm với của mô hình, tự động cắt bỏ $99.16\%$ dự đoán của mạng nơ-ron trước khi đưa vào bộ chấm điểm mAP.

---

### 🚨 Lỗi 3: Bỏ qua hoàn toàn cơ chế tái cân bằng trọng số lớp ($\alpha_c$)
* **Cơ chế:**
  * Kiến trúc yêu cầu $\alpha_c = \sqrt{N_{\text{max}} / N_c}$ để nén độ lệch $691.52\times$.
  * Mã nguồn gán cứng `alpha_weights = torch.ones(17).cuda()`, cào bằng giữa lớp $31.810$ mẫu và lớp $46$ mẫu. Tín hiệu học của các biến cố bước ngoặt (`Goal`, `Penalty`, `Cards`) bị triệt tiêu hoàn toàn bởi các sự kiện bóng chết thông thường.

---

### 🚨 Lỗi 4: Bất ổn định số học dưới chế độ Mixed Precision (AMP FP16)
* **Cơ chế:**
  * Trong biểu diễn FP16, giá trị dương tối đa là $65.504$. Phép chia cho $num\_pos + 1e-6$ trong `loss_spot` khi $num\_pos \to 0$ và phép tính chuẩn L2 trong `loss_diverse` dễ dàng vượt trần $65.504$, trả về `inf`.
  * Bộ tối ưu phát hiện `inf` liền hủy bước cập nhật trọng số (`scaler.step()` bỏ qua), trong khi `total_train_loss += loss.item()` đã kịp cộng `inf` vào biến tổng, làm ô nhiễm nhật ký huấn luyện tại Epoch 2, 4, 5.

---

### 🚨 Lỗi 5: Nghẽn cổ chai I/O giải mã video trong DataLoader huấn luyện
* **Cơ chế:**
  * `StratifiedBalancedSoccerDataset` khởi tạo `decord.VideoReader` mới trên từng step đơn lẻ để mở tệp MKV nén từ đĩa cứng.
  * Cấu hình `num_workers = 0` ép toàn bộ I/O chạy tuần tự trên main thread. GPU bị đói dữ liệu tới $75\%$ thời gian, khiến 600 steps mất hơn 50 phút.

---

### 🚨 Lỗi 6: Tiêu chí Early Stopping bị lệch pha so với mục tiêu thực tế
* **Cơ chế:**
  * Hệ thống giám sát tổng `val_loss` (hỗn tạp 4 thành phần loss). Khi các hàm phụ trợ $\mathcal{L}_{\text{diverse}}$ và $\mathcal{L}_{\text{tdr}}$ biến động mạnh trong giai đoạn đầu, tổng `val_loss` bật tăng giả tạo, kích hoạt Early Stopping dừng non ở Epoch 7 khi năng lực trích xuất sự kiện (mAP) còn chưa kịp hội tụ.

---

### 🚨 Lỗi 7: Pha loãng tín hiệu dương cực hạn trong clip 28.0 giây
* **Cơ chế:**
  * Trong một clip dương $350$ frames, vùng có nhãn dương chỉ chiếm $5 - 7$ frames, còn lại $343$ frames ($98\%$) vẫn là mẫu âm. Trên ma trận $350 \times 17 = 5.950$ ô dự đoán, chỉ có $\approx 5 - 10$ ô dương, tạo áp lực mất cân bằng cực lớn ở cấp độ khung hình.

---

## 📌 PHẦN 3: PHÂN TÍCH CHUYÊN SÂU 4 TẦNG LỖI KIẾN TRÚC BẢN CHẤT (STRUCTURAL ARCHITECTURAL FLAWS)

Nếu toàn bộ 7 lỗi lập trình ở Phần 2 được sửa chữa hoàn hảo, hệ thống vẫn sẽ gặp phải **những giới hạn trần chặn vật lý không thể vượt qua** bắt nguồn từ chính các khuyết tật trong bản vẽ thiết kế kiến trúc [event_extractor_pipeline_architecture.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v1/event_extractor/event_extractor_pipeline_architecture.md):

---

### 🏛️ TẦNG KIẾN TRÚC 1: LỖI TRONG MÔ HÌNH HÓA KHÔNG GIAN (SPATIAL MODELING FLAWS)

#### 3.1. Sự Sụp Đổ Quan Hệ Hình Học Tương Đối Do Phép Tính Tổng Trọng Số (Spatial Relation Collapse)
* **Bản chất thiết kế trong kiến trúc (§3.3):**  
  Kiến trúc sử dụng CoordConv để gắn tọa độ $(x, y) \in [-1, 1]$ vào feature map $7 \times 12$, sau đó dùng 2 nhánh Attention độc lập nén thành 2 vector:
  $$v^{(1)} = \sum_{h=1}^7 \sum_{w=1}^{12} A^{(1)}_{h,w} F_{h,w} \quad \text{và} \quad v^{(2)} = \sum_{h=1}^7 \sum_{w=1}^{12} A^{(2)}_{h,w} F_{h,w}$$
  rồi ghép nối $[v^{(1)} \,\|\, v^{(2)}] \in \mathbb{R}^{1024} \xrightarrow{W_p} \mathbb{R}^{512}$.
* **Khuyết tật kiến trúc:**
  * Phép tính tổng trọng số $\sum_{h,w}$ là một phép toán **triệt tiêu hoàn toàn cấu trúc topo không gian (Loss of Spatial Topology)**.
  * Trong bóng đá, bản chất của sự kiện phụ thuộc vào **khoảng cách và vector tương đối** giữa thực thể và mốc sân:
    * `Penalty` vs `Foul`: Cầu thủ ngã *nằm trong* hay *nằm ngoài* vạch 16m50 (khoảng cách tương đối $\vec{r}_{\text{cầu\_thủ}} - \vec{r}_{\text{vạch}}$).
    * `Shots on target` vs `Shots off target`: Quả bóng bay *hướng vào tâm cầu môn* hay *hướng chệch ra ngoài* (vector vận tốc $\vec{v}_{\text{bóng}}$ so với tọa độ cầu môn $\vec{r}_{\text{gôn}}$).
  * Khi nén toàn bộ lưới $7 \times 12$ thành 2 vector vô hướng $v^{(1)}$ (chỉ biết "có cầu thủ ở đâu đó") và $v^{(2)}$ (chỉ biết "có vạch sân ở đâu đó"), mạng nơ-ron **hoàn toàn mất khả năng tính toán mối quan hệ hình học tương đối giữa 2 đối tượng này**. Phép cộng dồn đã hòa tan thông tin tọa độ $(x, y)$ vào kênh channel, làm mất đi khả năng phân định ranh giới chiến thuật của CoordConv.

#### 3.2. Mâu Thuẫn Vật Lý Trực Diện Trong Hàm Phạt Attention Đa Dạng ($\mathcal{L}_{\text{diverse}}$)
* **Bản chất thiết kế trong kiến trúc (§4.4):**  
  Hàm phạt ép buộc Head 1 (Cầu thủ) và Head 2 (Mốc sân) phải nhìn lệch nhau:
  $$\mathcal{L}_{\text{diverse}} = \frac{1}{H \cdot W} \sum_{h=1}^7 \sum_{w=1}^{12} A^{(1)}_{h,w} \cdot A^{(2)}_{h,w}$$
* **Khuyết tật kiến trúc:**
  * Bản đồ đặc trưng tầng sâu chỉ có kích thước thô **$7 \times 12$ cells** (mỗi ô cell bao phủ một vùng không gian thực địa rất lớn trên sân: $\approx 55 \times 32$ pixels, tức rộng hàng chục mét trên sân cỏ).
  * Trong các tình huống bóng đá then chốt nhất:
    * Thủ môn bắt bóng: Thủ môn ($A^{(1)}$) đứng **ngay trên vạch vôi khung thành** ($A^{(2)}$).
    * Cú sút phạt đền: Cầu thủ sút bóng ($A^{(1)}$) đứng **ngay trên chấm phạt đền 11m** ($A^{(2)}$).
    * Pha đốn ngã dẫn đến phạt đền: Cầu thủ ngã ($A^{(1)}$) đè **ngay lên vạch giới hạn 16m50** ($A^{(2)}$).
  * Việc ép $A^{(1)} \cdot A^{(2)} \to 0$ là một **sai lầm cơ học đối kháng với thực tế vật lý**: Mô hình bị trừng phạt khi nhìn thấy cầu thủ đứng gần khung thành. Gradient của $\mathcal{L}_{\text{diverse}}$ ép Head 2 phải dạt ra quan sát một góc sân trống không liên quan, tạo ra sự xung đột gradient trực tiếp với hàm mục tiêu phân loại $\mathcal{L}_{\text{spot}}$.

#### 3.3. Sự "Mù Động Học" Tuyệt Đối Tại Tầng Trích Xuất Đặc Trưng Không Gian 2D
* **Bản chất thiết kế trong kiến trúc (§3.1):**  
  Sử dụng RegNet-Y-200MF/800MF xử lý $350$ khung hình **hoàn toàn độc lập** theo từng frame tĩnh: $[B \times 350, 3, 224, 384] \to [B \times 350, 512, 7, 12]$.
* **Khuyết tật kiến trúc:**
  * Backbone 2D thuần túy không có bất kỳ cơ chế nhận thức thời gian nào (không có Temporal Shift Module TSM, không có Gate Shift Module GSM, không có tích chập vi phân khung hình).
  * Như báo cáo [Part 3](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part3_spatial_and_scale_analysis.md) và [Part 4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) đã chứng minh: Trên 1 khung hình tĩnh 224p, thảm cỏ xanh chiếm $>62\%$, quả bóng chiếm $<0.04\%$. Cú sút trúng đích và sút ra ngoài có độ tương đồng Cosine lên tới **$0.9920$**.
  * Khi đưa 350 frame qua Backbone 2D cô lập, mạng xuất ra một chuỗi 350 vector đặc trưng **bị chi phối gần như tuyệt đối bởi kết cấu tĩnh của mặt cỏ và góc máy truyền hình**. Sự sụp đổ biểu diễn (Representation Collapse) đã diễn ra **ngay từ đầu ra của Backbone 2D**, truyền một chuỗi tín hiệu bão hòa vào mạng thời gian SGP phía sau.

---

### ⏳ TẦNG KIẾN TRÚC 2: LỖI TRONG MÔ HÌNH HÓA THỜI GIAN (TEMPORAL MODELING FLAWS)

#### 3.4. Mâu Thuẫn Giữa Kiến Trúc Đối Xứng 1D U-Net Và Tính Bất Đối Xứng Cực Đoan Của Sự Kiện (Vi Phạm Trực Tiếp FE5)
* **Bản chất thiết kế trong kiến trúc (§3.4):**  
  Temporal SGP được thiết kế dưới dạng **1D U-Net hoàn toàn đối xứng**: Tích chập 1D với kernel $k=3$, padding đối xứng, cửa sổ trượt đối xứng quanh tâm $[-14.0\text{s}, +14.0\text{s}]$.
* **Khuyết tật kiến trúc:**
  * Bản Problem Formulation tại [event_extractor_problem_formulation.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md) (Trụ cột **FE5**) đã chỉ ra sự bất đối xứng năng lượng cực đoan của bóng đá:
    * `Corner`: **Lệch tiền cực đại** (Tỷ số Post/Pre chỉ đạt $0.45$, năng lượng chuẩn bị bóng chết nằm ở quá khứ $-13\text{s}$, pha chạm bóng chỉ là tích tắc).
    * `Goal`, `Red card`, `Penalty`: **Lệch hậu cực đại** (Tỷ số Post/Pre lên tới $1.99 - 2.58$, năng lượng bùng nổ ăn mừng, tranh cãi kéo dài suốt $+15\text{s}$ ở tương lai).
  * Một cấu trúc 1D U-Net đối xứng cứng nhắc phân bổ trường tiếp nhận bằng nhau về hai phía quá khứ và tương lai trên mọi kênh nhãn. Nó **bắt buộc một pha phạt góc phải tìm kiếm bối cảnh tương lai vô nghĩa (khi bóng đã bay vào cuộc), và bắt một bàn thắng phải tìm kiếm năng lượng quá khứ tương đương với giai đoạn ăn mừng phía sau**. Cấu trúc này hoàn toàn không có khả năng co giãn linh hoạt theo hướng trục thời gian của từng nhóm sự kiện.

#### 3.5. Sự Nhòe Thời Gian (Temporal Smearing) Do Giảm Mẫu Thời Gian $4\times$ Trên Các Biến Cố Tức Thời
* **Bản chất thiết kế trong kiến trúc (§3.4):**  
  Encoder thực hiện 2 lần giảm mẫu thời gian bằng tích chập 1D stride=2:
  $$350\text{ tokens } (\Delta \tau = 80\text{ms}) \xrightarrow{\text{stride}=2} 175\text{ tokens } (160\text{ms}) \xrightarrow{\text{stride}=2} 88\text{ tokens } (320\text{ms})$$
* **Khuyết tật kiến trúc:**
  * Tại Bottleneck, mỗi token thời gian đại diện cho một khoảng thời gian dài **$320\text{ms}$** (gần $1/3$ giây).
  * Trong khi đó, các biến cố mang bản chất va chạm cơ học tức thời ([Part 6](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part6_spot_anchor_and_jitter_analysis.md) §6.1: `Shot`, `Goal`, `Ball out of play`) chỉ diễn ra trong đúng **$40 - 80\text{ms}$** (chân tiếp xúc bóng hoặc bóng cắt qua vạch vôi).
  * Việc nén $4\times$ trên trục thời gian làm tín hiệu va chạm đanh thép bị **hòa tan và khuếch tán sang các token lân cận (Temporal Smearing)**. Khi Decoder giải nén trở lại 350 tokens, dù có Skip Connections, thông tin thời điểm chính xác đã bị nhòe thành một dải phẳng tù đầu, làm mất đi tính định vị tức thời của biến cố điểm.

#### 3.6. Hiểm Họa Phá Hủy Tính Liên Tục Thời Gian Từ Hàm Mất Mát TDR ($\mathcal{L}_{\text{tdr}}$)
* **Bản chất thiết kế trong kiến trúc (§4.3):**  
  Phạt độ tương đồng Cosine giữa 2 frame liên tiếp nếu vượt quá $\tau = 0.70$:
  $$\mathcal{L}_{\text{tdr}} \sim \max\left(0, \frac{u_t \cdot u_{t+1}}{\|u_t\| \|u_{t+1}\|} - 0.70\right) \quad \text{khi } y^* > 0.1$$
* **Khuyết tật kiến trúc:**
  * Khoảng cách giữa 2 khung hình liên tiếp sau khi subsample $12.5\text{ FPS}$ chỉ là **$80\text{ mili-giây}$**.
  * Trong một pha bóng bình thường (kể cả khi đang diễn ra sự kiện như cầu thủ chạy đà sút bóng hay trọng tài giơ thẻ), chuyển động của con người giữa frame $t$ và frame $t+1$ (cách nhau $0.08\text{s}$) về mặt vật lý là **hoàn toàn liên tục và có độ tương đồng thị giác rất cao ($>0.85 - 0.90$)**.
  * Việc kiến trúc ép Cosine Similarity giữa 2 frame cách nhau $80\text{ms}$ phải tụt xuống dưới $0.70$ là hành động **cưỡng bức mạng nơ-ron phải tạo ra sự đứt gãy nhân tạo (Artificial Discontinuity)**. Nó trừng phạt chính tính chất mượt mà tự nhiên của chuỗi chuyển động, gây ra hiện tượng dao động gradient dữ dội dọc theo trục thời gian.

---

### 🔄 TẦNG KIẾN TRÚC 3: LỖI TRONG CƠ CHẾ CỬA SỔ TRƯỢT VÀ SUY LUẬN STREAMING (STREAMING PIPELINE BREAKDOWN)

#### 3.7. Sự Trói Buộc Chặt (Tight Coupling) Giữa Backbone 2D Và Cửa Sổ Trượt Dẫn Đến Vòng Lặp Tính Toán Lãng Phí $96.57\%$
* **Bản chất thiết kế trong kiến trúc (§2.3 & §6.1):**  
  Kiến trúc định nghĩa cửa sổ quan sát $T_{\text{window}} = 28.0\text{s}$ ($350$ frames) và bước trượt $\Delta t_{\text{stride}} = 1.0\text{s}$ ($12$ frames), xử lý tuần tự End-to-End từ video thô đến dự đoán.
* **Khuyết tật kiến trúc:**
  * Đây là **lỗi thiết kế hệ thống nghiêm trọng nhất**, giải thích tại sao mô hình mất tới $2.24\text{s}$ để xử lý $1\text{s}$ video (chậm hơn thời gian thực $2.24$ lần):
  ```
  Cửa sổ k   (Giây 0 -> 28):  [Frame 0  -----------------------------> Frame 349] -> Forward Backbone 350 frames
  Cửa sổ k+1 (Giây 1 -> 29):         [Frame 12 -----------------------------> Frame 361] -> Forward Backbone 350 frames
                                     └────────── VÙNG TRÙNG LẶP 338 FRAMES ─────────┘
                                                (96.57% KHỐI LƯỢNG TÍNH TOÁN BỊ LẶP LẠI!)
  ```
  * Kiến trúc **không có tầng trừu tượng tách rời giữa Khâu trích xuất đặc trưng tĩnh (Spatial Feature Ingestion) và Khâu suy luận ngữ cảnh thời gian (Temporal Sliding Reasoning)**.
  * Việc nạp nguyên khối $350$ frames từ video thô qua mạng 2D Backbone ở mỗi bước trượt $1.0\text{s}$ đồng nghĩa với việc mỗi khung hình bị mạng 2D forward lặp đi lặp lại tới **$29.17\text{ lần}$**! 
  * Đây là lỗi thuần túy ở cấp độ thiết kế quy trình (Architectural Workflow Flaw), biến mục tiêu thông lượng $\ge 25$ FPS trên 1 GPU thương mại thành điều bất khả thi về mặt vật lý.

#### 3.8. Sự "Ảo Tưởng Khối Lượng Tính Toán" Trong Bảng Ước Tính Độ Trễ
* **Bản chất thiết kế trong kiến trúc (§6.1 & §6.2):**  
  Bản đặc tả kiến trúc tính toán khối lượng: Backbone 2D tốn $287.0\text{ GFLOPs}$, Temporal SGP tốn $3.5\text{ GFLOPs}$, tổng cộng $\approx 291.3\text{ GFLOPs}$ cho cả clip $350$ frames, và kết luận rằng thời gian xử lý cho $1.0\text{s}$ video mới chỉ tốn $18.2\text{ ms}$.
* **Khuyết tật kiến trúc:**
  * Phép tính $18.2\text{ ms}$ dựa trên một giả định ngầm sai lầm: Chia đều chi phí forward của 350 frames cho 28 giây ($291.3\text{ GFLOPs} / 28 \approx 10.4\text{ GFLOPs/giây}$).
  * Nhưng trong cơ chế vận hành thực tế mà kiến trúc đề xuất (Center-Valid Stride $1.0\text{s}$), **mỗi $1.0\text{ giây}$ trôi qua, mô hình bắt buộc phải forward trọn vẹn cả $350$ frames ($291.3\text{ GFLOPs}$)** để lấy được bối cảnh vĩ mô $28\text{s}$ cho tầng U-Net!
  * Khối lượng tính toán thực tế mà phần cứng phải gánh vác ở mỗi giây phát sóng lớn gấp **$28\text{ lần}$** so với con số lý thuyết được trình bày trong tài liệu kiến trúc.

#### 3.9. Đứt Gãy Tính Nhất Quán Giữa Các Cửa Sổ Kế Tiếp Do Cơ Chế Center-Valid Đơn Lẻ
* **Bản chất thiết kế trong kiến trúc (§2.3):**  
  Chỉ trích xuất và chốt nhãn cho $12$ frames ($1.0\text{s}$) ở chính giữa cửa sổ $28\text{s}$.
* **Khuyết tật kiến trúc:**
  * Một hành động bóng đá thông thường kéo dài từ $3$ đến $6$ giây (ví dụ: một pha ngã phạm lỗi và còi kéo dài $4.5\text{s}$, hoặc một pha dứt điểm kéo dài $3.5\text{s}$).
  * Cơ chế Center-Valid biến chuỗi thời gian liên tục thành các lát cắt $1.0\text{s}$ độc lập. Nửa đầu của pha phạm lỗi nằm ở phân đoạn chốt của cửa sổ $k$, nửa sau của pha phạm lỗi nằm ở phân đoạn chốt của cửa sổ $k+1$.
  * Vì không có cơ chế chuyển giao trạng thái ẩn (State Transfer) hay bộ đệm nhớ giữa cửa sổ $k$ và cửa sổ $k+1$, hai phân đoạn này được giải mã hoàn toàn độc lập. Điều này dễ dẫn đến việc: Cửa sổ $k$ dự đoán một phần sự kiện, cửa sổ $k+1$ lại dự đoán một phần khác, hoặc thuật toán NMS cục bộ ở cửa sổ sau không nhận biết được đỉnh xác suất đã được chốt ở cửa sổ trước, gây đứt gãy hoặc nhân bản sự kiện tại ranh giới mỗi giây.

---

### 🎯 TẦNG KIẾN TRÚC 4: LỖI TRONG THIẾT KẾ ĐẦU DỰ ĐOÁN & HẬU XỬ LÝ (PREDICTION & POST-PROCESSING FLAWS)

#### 3.10. Sự Phân Mảnh Khái Niệm Giữa Nhánh Hồi Quy Vi Sai ($\mathcal{L}_{\text{disp}}$) Và Nhánh Phân Loại ($\mathcal{L}_{\text{spot}}$)
* **Bản chất thiết kế trong kiến trúc (§3.5):**  
  Tách thành 2 nhánh song song: Spotting Head xuất xác suất $\hat{p} \in [0, 1]$, Displacement Head xuất độ lệch thời gian $\hat{\Delta} \in [-1, 1]$.
* **Khuyết tật kiến trúc:**
  * Hai nhánh này hoạt động hoàn toàn không có sự ràng buộc hình học lẫn nhau (Decoupled Heads).
  * Mục tiêu của Displacement Head là dự đoán khoảng cách tới tâm sự kiện: $\Delta = (t^* - t) / \sigma$.
  * Trong thực tế, tại các khung hình lân cận sự kiện (ví dụ 3 frame: $t-1, t, t+1$), nhánh Spotting Head có thể xuất ra 3 giá trị xác suất đều cao ($\hat{p} > 0.5$). 
  * Cả 3 frame này đều kích hoạt công thức tính thời gian:
    $$\hat{t}_1 = (t - 1 + \hat{\Delta}_{t-1}) \times 0.08, \quad \hat{t}_2 = (t + \hat{\Delta}_t) \times 0.08, \quad \hat{t}_3 = (t + 1 + \hat{\Delta}_{t+1}) \times 0.08$$
  * Vì mạng nơ-ron không phải là một hàm toán học hoàn hảo, ba giá trị $\hat{t}_1, \hat{t}_2, \hat{t}_3$ này **không bao giờ hội tụ về cùng một con số duy nhất**, mà phân rã thành **3 mốc thời gian vi sai cạnh nhau**. 
  * Thay vì làm mịn thời gian, việc dự đoán vi sai độc lập trên từng frame mà không có cơ chế neo cụm (Anchor Clustering) đã làm trầm trọng thêm hiện tượng đa đỉnh (Multi-peak Jitter) trước khi đưa vào NMS.

#### 3.11. Sai Lầm Cấu Trúc Của Bộ Lọc Markov Hậu Nghiệm (Post-hoc Markov Filter vs Causal Graph Decoding)
* **Bản chất thiết kế trong kiến trúc (§5.1):**  
  Bộ lọc Markov được thiết kế như một **bảng nhân điểm số tĩnh (Rule-based Multiplier)** nằm ngoài mạng nơ-ron, chạy sau khi đã xuất nhãn:
  - Thấy `Shots off target` $\to$ `Ball out of play` thì nhân điểm $\times 1.35$.
  - Thấy `Goal` $\to$ `Ball out of play` thì nhân điểm $\times 0.05$.
* **Khuyết tật kiến trúc:**
  * Đây là một sự hạ cấp nghiêm trọng so với tinh thần của Problem Formulation (Trụ cột **FE7**: Causal Graph Decoding).
  * **Hiểm họa lan truyền sai số và khuếch đại báo động giả (Error Propagation & False Positive Amplification):**
    * Nếu mạng nơ-ron nhận diện nhầm một pha bóng bình thường thành `Shots off target` (False Positive).
    * Khi bóng bay ra ngoài đường biên ngang (một pha bóng bình thường), bộ lọc Markov sẽ mù quáng **nhân thêm $+35\%$ điểm tin cậy** cho nhãn `Ball out of play`, biến một nhận diện sai ban đầu thành một chuỗi sai dây chuyền được hợp thức hóa!
  * **Bất lực trước hiện tượng bỏ sót sự kiện (False Negatives):**
    * Nếu mạng nơ-ron dự đoán một quả phạt đền (`Penalty`) với điểm số thấp ($0.08$) và bị rơi rụng trước đó, thì ở bước sau, bàn thắng (`Goal`) hoàn toàn không nhận được bất kỳ sự hỗ trợ nào từ ma trận Markov.
  * Việc đặt Markov ở khâu hậu xử lý dựa trên các quyết định nhị phân cứng biến tri thức bóng đá thành một bộ lọc chắp vá, thay vì tích hợp ma trận xác suất chuyển tiếp trực tiếp vào không gian biểu diễn hoặc quá trình giải mã chùm tia (Beam Search) của mô hình thời gian.

---

## 🧭 PHẦN 4: MA TRẬN PHÂN ĐỊNH RẠCH RÒI: LỖI LẬP TRÌNH VS LỖI KIẾN TRÚC

Bảng đối chiếu tổng hợp giúp phân biệt rõ ràng hai nhóm vấn đề:

| Thành Phần Hệ Thống | Bản Chất Lỗi Lập Trình (Code Bugs - Có Thể Sửa Bằng Mã Nguồn) | Bản Chất Lỗi Kiến Trúc (Architectural Flaws - Phải Thay Đổi Thiết Kế) |
| :--- | :--- | :--- |
| **Hàm Mất Mát Điểm Rơi** | Viết nhầm hệ số điều biến Focal Loss thành $(y^*)^\gamma$ thay vì $(1-\hat{p})^\gamma$. Gán cứng $\alpha_c = 1.0$. | Cơ chế nhãn mềm Gaussian đối xứng mâu thuẫn với sự bất đối xứng của các sự kiện lệch tiền/lệch hậu. |
| **Điều Hòa Chú Ý Không Gian** | Không ép kiểu FP32 cho phép tính chuẩn L2 dẫn đến tràn số `inf` dưới FP16. | Phép cộng dồn $\sum_{h,w}$ triệt tiêu quan hệ topo giữa người và vạch sân. Hàm $\mathcal{L}_{\text{diverse}}$ mâu thuẫn với sự đồng xuất hiện vật lý. |
| **Trích Xuất Đặc Trưng 2D** | Khởi tạo DataLoader với `num_workers=0` làm nghẽn cổ chai CPU đọc đĩa. | Mạng 2D Backbone hoàn toàn mù động học thời gian, xuất ra các đặc trưng bị bão hòa bởi $62\%$ cỏ xanh. |
| **Mô Hình Hóa Thời Gian** | LR Scheduler đẩy LR lên quá cao ($5\times 10^{-4}$) gây bất ổn định hội tụ. | 1D U-Net nén thời gian $4\times$ ($320\text{ms}$) làm nhòe va chạm $40\text{ms}$. $\mathcal{L}_{\text{tdr}}$ phá hủy tính liên tục tự nhiên của chuỗi chuyển động $80\text{ms}$. |
| **Cửa Sổ Trượt Suy Luận** | Đặt ngưỡng lọc cứng `threshold = 0.45` gạt bỏ nhầm các dự đoán trong dải $0.05 - 0.20$. | Trói buộc chặt Backbone 2D với cửa sổ trượt $28\text{s}$ làm tính toán lặp $96.57\%$, kéo sụp thông lượng xuống $5.35$ FPS ($0.45\times$ Real-time). |
| **Bộ Lọc Nhân Quả** | Chưa truyền ma trận chuyển tiếp vào hàm NMS trong Khối 13. | Thiết kế Markov như bộ nhân điểm tĩnh hậu xử lý làm khuếch đại False Positive dây chuyền và bất lực trước False Negative. |

---

> **Kết luận phân tích:**  
> Báo cáo này đã phân rã toàn diện và bóc tách triệt để toàn bộ các cạm bẫy thực thi: từ các sai lệch cài đặt mã nguồn đến 4 tầng khuyết tật cấu trúc trong bản vẽ kiến trúc V1. Đây là cơ sở khoa học bất biến để định hình không gian cải tiến cho thế hệ kiến trúc V2 tiếp theo.
