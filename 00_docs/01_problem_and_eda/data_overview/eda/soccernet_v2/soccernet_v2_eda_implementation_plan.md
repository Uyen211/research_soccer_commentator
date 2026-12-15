# Kế Hoạch Hiện Thực Hóa Khai Phá Dữ Liệu SoccerNet-v2 (Implementation Plan)

> **Mục tiêu:** Chuyển hóa toàn bộ câu hỏi nghiên cứu trong [soccernet_v2_eda_plan.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/soccernet_v2_eda_plan.md) thành mã nguồn Python thực thi trong Jupyter Notebook (`src/eda/soccernet_v2_eda.ipynb`).  
>
> **Hai nguyên tắc thực hiện cốt lõi:**  
> 1. **Quy chuẩn trích xuất hình ảnh (Frame vs Giây):**  
>    - **Trích xuất theo FRAME liên tiếp (bước nhảy 1 frame = 40ms):** CHỈ dùng duy nhất cho bài toán chọn mức FPS chuyển động và soi vi sai số điểm neo vật lý sát mốc $Position$ ($\pm 10$ frames = $\pm 400$ms).  
>    - **Trích xuất theo GIÂY (bước nhảy 1.0 giây = 25 frames):** Áp dụng cho **tất cả các khảo sát còn lại** (diễn tiến pha bóng $\pm 15$s, khảo sát `unshown`, biến thiên nội lớp, cặp nhãn dễ nhầm) để thấy rõ nhịp độ và sự biến thiên thực tế theo thời gian.  
> 2. **Vai trò của các mô hình Pretrained:**  
>    - Nhãn SoccerNet-v2 (`Labels-v2.json`) thuần túy là nhãn thời gian, **hoàn toàn không có tọa độ Bounding Box**.  
>    - Tận dụng các mô hình Pretrained phù hợp (YOLOv8-nano cho kích thước vật thể; RegNet-Y/ResNet cho Feature Embedding & Cosine Similarity) để lấy các **chỉ số đo đạc tham chiếu định lượng (Quantitative Reference Proxies)**.  
>    - **Nguyên tắc khoa học bắt buộc:** Mô hình Pretrained chỉ mang tính chất tham khảo do có khoảng cách miền (Domain Gap). **Khảo sát trực quan trên bộ ảnh trích xuất (Visual Inspection) vẫn là căn cứ thẩm định thực tế tối thượng (Ground-Truth Validation)**.

---

## 🧭 I. Bảng Phân Bổ Nhiệm Vụ Theo 2 Phương Pháp Thực Hiện

| Nội Dung Khai Phá Từ EDA Plan | Phương Pháp 1: Code Tự Động Hóa (Kèm Pretrained Proxy) | Phương Pháp 2: Trích Xuất Khung Hình Khảo Sát Thị Giác (Ground Truth) |
| :--- | :--- | :--- |
| **Phần 1: Kỹ thuật số video & Timeline** | Dùng `cv2` và `ffprobe` đo FPS thực, CFR/VBR, Codec, Audio; đo độ trôi `gameTime` vs `position`. | N/A (Code tự động giải quyết 100%). |
| **Phần 2: Phân phối 17 nhãn & Độ thưa** | Quét 500 file JSON: Tính count, %, Imbalance Ratio, Data Drift 3 tập, mật độ 5 phút. | N/A (Code tự động giải quyết 100%). |
| **Phần 3: Không gian & Kích thước vật thể** | **Pretrained YOLOv8-nano:** Tự động đo kích thước (width, height, area) của bóng & cầu thủ ở 720p, 224p, 112p; vẽ Heatmap phân bố không gian; phân đoạn HSV đo % cỏ xanh. | Trích xuất cùng 1 frame ở 720p, 224p, 112p và ảnh Random Crop; zoom x4 vào bóng/chân để nhìn độ vỡ nét bằng mắt. |
| **Phần 4: Biến thiên nội lớp & Nhầm lẫn liên lớp** | **1. Ma trận Markov $17 \times 17$** chuỗi sự kiện.<br/>**2. Pretrained Backbone (RegNet-Y/ResNet):** Trích xuất feature vector 512-d, tính ma trận **Cosine Similarity $17 \times 17$**, đo độ phân tán nội lớp (Intra-class spread) và vẽ đồ thị 2D t-SNE clustering. | **Trích xuất theo bước nhảy 1.0s:** Các biến thể của *Goal* (xa vs cận thành vs đầu) và các cặp nhãn có điểm Cosine Similarity cao nhất (*Direct* vs *Indirect free-kick*) để mắt người/agent kiểm chứng trực quan. |
| **Phần 5: Diễn tiến thời gian & Chuyển động** | **1. Optical Flow/Pixel Displacement:** Đo theo 4 mức FPS tiềm năng (25, 12.5, 8.33, 6.25).<br/>**2. Temporal Motion Energy Curve:** Vẽ đồ thị biến thiên năng lượng chuyển động trên dải $\pm 15$s.<br/>**3. Phân vị $\Delta t$:** Thống kê từ 1% đến 99%. | **Trích xuất dải mở rộng $\pm 15.0\text{ giây}$ (31 frames, step 1.0s)** cho 17 nhãn để nhìn bằng mắt điểm bắt đầu ($t_{\text{onset}}$) và kết thúc ($t_{\text{offset}}$), đối chiếu cùng đồ thị Motion Energy. |
| **Phần 6: Bản chất điểm neo & Sai số gán nhãn** | Tính thống kê phân vị và độ lệch dòng thời gian. | **Trích xuất chuỗi 21 frames liên tiếp (-10f đến +10f @ 25 FPS)** sát mốc $Position$ để soi khoảnh khắc vật lý (vung chân vs chạm bóng vs bóng rời chân) $\implies$ Đo $\sigma_{\text{jitter}}$. |
| **Phần 7: Che khuất (`unshown`) & Mù thị giác** | Thống kê tỷ lệ % `unshown` trên 17 classes; lọc danh sách các trận có nhiều ca `unshown`. | **Trích xuất dải $[-5.0\text{s} \text{ đến } +5.0\text{s}]$ (step 1.0s)** tại các mốc `unshown` để kiểm tra màn hình đang chiếu gì (Replay, cận cảnh HLV, đồ họa) $\implies$ Khẳng định bằng chứng loại bỏ khỏi tập Train. |

---

## 🛠️ II. Thiết Kế Chi Tiết Kiến Trúc Notebook (`soccernet_v2_eda.ipynb`)

Notebook sẽ được chia thành **15 Khối Code (Sections)** tuần tự, chạy mượt mà trên cả Google Colab và Kaggle:

---

### Khối 1: Khởi Tạo Môi Trường & Cấu Hình Thư Mục
* **Cài đặt thư viện:**
  ```python
  !pip install -q SoccerNet opencv-python-headless huggingface_hub ultralytics torchvision scikit-learn tabulate
  ```
* **Xác thực Hugging Face Token (`HF_TOKEN`):** Tự động nhận diện Colab Secrets / Kaggle Secrets.
* **Cây thư mục lưu trữ output:**
  ```
  output/
  ├── tables/              # Chứa các bảng số liệu CSV
  ├── figures/             # Chứa các biểu đồ phân tích PNG
  ├── visual_evidence/     # Chứa ảnh trích xuất phục vụ khảo sát thị giác
  │   ├── 1_anchor_strips/     # Dải 21 frames liên tiếp (-10f đến +10f @ 25 FPS) soi điểm neo
  │   ├── 2_action_spans_30s/  # Dải 31 frames [-15s đến +15s, step 1s] đo diễn tiến
  │   ├── 3_resolution_tests/  # So sánh chi tiết bóng ở 720p vs 224p vs 112p & Random Crop
  │   ├── 4_unshown_inspect/   # Dải [-5s đến +5s, step 1s] soi các ca bị che khuất
  │   └── 5_class_galleries/   # Biến thể nội lớp & Cặp nhãn dễ nhầm (step 1s)
  └── extracted_reports/   # File markdown tổng hợp danh mục ảnh và metadata
  ```

---

### Khối 2: Tải & Tổng Hợp Toàn Bộ 500 File Annotations (`Labels-v2.json`)
* **Thực thi:**
  - Tải toàn bộ 500 file `Labels-v2.json` (Train / Valid / Test) qua `SoccerNetDownloader`.
  - Quét đệ quy, đọc JSON và đưa toàn bộ ~110.000 sự kiện vào một `pandas.DataFrame` duy nhất (`df_events`).
  - Thêm các trường dẫn xuất: `position_sec = position / 1000.0`, `position_min = position_sec / 60.0`, `tournament`, `season`, `match_id`.

---

### Khối 3 [Tự Động 100%]: Phân Tích Định Lượng Vĩ Mô (Macro EDA Trên 500 Trận)
* **Thực thi bằng code:**
  - **Phân phối 17 lớp:** Tính số lượng, tỷ lệ %, xếp hạng từ cao xuống thấp.
  - **Hệ số mất cân bằng thực tế:** $\text{IR} = \frac{\text{Count}(\text{Max Class})}{\text{Count}(\text{Min Class})}$.
  - **Data Drift:** Lập bảng chéo (Crosstab) tỷ lệ 17 lớp giữa 3 tập Train (300 trận), Valid (100 trận), Test (100 trận).
  - **Mật độ thời gian 90 phút:** Phân bổ sự kiện vào các block 5 phút ($0-5, 5-10, \dots, 85-90+$), so sánh Hiệp 1 vs Hiệp 2.
  - **Khoảng cách giữa 2 sự kiện liên tiếp ($\Delta t$):**
    - Tính $\Delta t = position_{i+1} - position_i$ trên cùng hiệp thi đấu.
    - Xuất toàn bộ phân vị: 1%, 5%, 10%, 25%, 50% (trung vị), 75%, 90%, 95%, 99%.
    - Đo tỷ lệ cụm dồn dập ở các ngưỡng: $\Delta t \le 1\text{s}, \le 2\text{s}, \le 3\text{s}, \le 5\text{s}$.
  - **Tỷ lệ che khuất (`visibility: not shown`):** Thống kê % sự kiện bị che khuất cho từng nhãn trong 17 classes (chuẩn hóa giá trị `"not shown"` của SoccerNet-v2). Biểu đồ hiển thị số % cụ thể trên từng thanh.
  - **Ma trận chuyển dịch Markov ($17 \times 17$):** Tính bảng xác suất có điều kiện $P(E_{t+1} \mid E_t)$. Heatmap hiển thị trực tiếp số % xác suất trong từng ô (`annot=True, fmt='.1f'`).
* **Sản phẩm xuất ra:**
  - CSV: `class_distribution.csv`, `train_val_test_drift.csv`, `delta_t_percentiles.csv`, `visibility_by_class.csv`, `markov_transition_matrix.csv`.
  - PNG: `1_class_distribution.png`, `2_temporal_density_90min.png`, `3_delta_t_distribution.png`, `4_unshown_ratio_by_class.png`, `5_markov_heatmap.png`.

---

### Khối 4: Thuật Toán Chọn 2 Trận Đấu Mẫu Đại Diện (Data-Driven Match Selection)
* **Thực thi:**
  - Quét metadata 500 trận, chạy thuật toán chấm điểm để tự động chọn ra **2 trận đấu tối ưu nhất**:
    1. **Trận 1 (Độ phủ nhãn tối đa):** Trận có đủ **17/17 unique classes** trong cùng một trận đấu (ví dụ: *Real Madrid vs Rayo Vallecano* mùa 2015-2016).
    2. **Trận 2 (Nhịp độ dồn dập & biến cố hiếm):** Trận có mật độ sự kiện dày đặc, có nhiều thẻ phạt, phạt đền (*Penalty*) và nhiều sự kiện `not shown`.
  - Xuất file: `selected_matches.json`.

---

### Khối 5: Tải Video Thô Của 2 Trận Mẫu (Resolution: 720p & 224p)
* **Thực thi:**
  - Tải video theo từng trận cụ thể qua hàm `SoccerNetDownloader.downloadGame(game=m_id, files=...)`:
    - Bản `1_720p.mkv` (1 hiệp cho Trận 1 để khảo sát kích thước vật thể và độ phân giải).
    - Bản `1_224p.mkv`, `2_224p.mkv` (cả 2 hiệp cho cả 2 trận để khảo sát toàn diện 17 sự kiện).
  - Có cơ chế fallback và kiểm tra số file thực tế trước khi chuyển sang các khối phân tích thị giác tiếp theo.

---

### Khối 6 [Tự Động 100%]: Khảo Sát Cấu Trúc Kỹ Thuật Số Của Video (Media Profiling)
* **Thực thi bằng code:**
  - Dùng `cv2.VideoCapture` và `ffprobe`:
    - Đo độ phân giải thực tế (Width, Height), Aspect Ratio.
    - Kiểm tra tính ổn định của FPS: Đọc `CAP_PROP_FPS`, sau đó lặp đếm tổng frame thực tế để đối chiếu với $\text{Thời lượng} \times \text{FPS} \implies$ Khẳng định chuẩn CFR (cố định) hay VBR (biến thiên).
    - Đo khoảng offset đầu video: Tính độ lệch từ giây 0.0 của video đến mốc thời gian của tiếng còi khai cuộc (*Kick-off* đầu tiên).
    - Đo độ trôi thời gian (Time Drift): Đối chiếu chuỗi `gameTime` với giá trị mili-giây `position` thực tế.
    - Khảo sát âm thanh: Codec, tần số lấy mẫu (44.1kHz vs 48kHz), số kênh audio.
* **Sản phẩm xuất ra:**
  - CSV: `video_technical_profiles.csv`, `timeline_drift_analysis.csv`.

---

### Khối 7 [Tự Động Bằng Pretrained Model]: Đo Kích Thước Vật Thể & Phân Bố Không Gian Bằng YOLOv8
* **Thực thi bằng code:**
  - Tải mô hình pretrained nhẹ: `from ultralytics import YOLO; model = YOLO('yolov8n.pt')`.
  - Chạy inference tự động trên 50 khung hình đại diện chứa sự kiện bóng đá ở cả bản gốc 720p và bản nén 224p.
  - Lọc detections theo 2 class: `person` và `sports ball`:
    - **Đo kích thước vật thể:** Tính diện tích trung bình (Bounding Box Width, Height, Area, % diện tích khung hình).
    - **Đo độ suy giảm khi nén ảnh:** Quả bóng từ kích thước $W_{720} \times H_{720}$ co lại thành bao nhiêu pixel ở 224p và 112p?
    - **Spatial Heatmap:** Vẽ bản đồ nhiệt tọa độ tâm $(x, y)$ của cầu thủ và bóng để định lượng phân bố không gian trên sân.
    - **Phân đoạn màu sân cỏ:** Chuyển frame sang hệ màu HSV, lọc ngưỡng màu xanh lá để đo % diện tích mặt cỏ xanh trên khung hình $\implies$ Chứng minh định lượng Domain Gap với ImageNet.
* **Sản phẩm xuất ra:**
  - CSV: `object_scale_statistics_yolo.csv`.
  - PNG: `6_spatial_distribution_heatmap.png`, `7_object_scale_comparison.png`.

---

### Khối 8 [Tự Động 100%]: Đo Độ Dịch Chuyển Chuyển Động Liên Frame Theo 4 Mức FPS Tiềm Năng
* **Thực thi bằng code:**
  - Áp dụng thuật toán Optical Flow (Gunnar Farneback) trên 10 clip hành động nhanh ở 4 mức FPS khả thi:
    + **25.0 FPS:** Bước nhảy 1 frame ($\Delta \tau = 40\text{ms}$).
    + **12.5 FPS:** Bước nhảy 2 frames ($\Delta \tau = 80\text{ms}$).
    + **8.33 FPS:** Bước nhảy 3 frames ($\Delta \tau = 120\text{ms}$).
    + **6.25 FPS:** Bước nhảy 4 frames ($\Delta \tau = 160\text{ms}$).
  - Tính toán: Độ dịch chuyển pixel trung bình ($d_{\text{mean}}$) và dịch chuyển cực đại của bóng/chân ($d_{\text{max}}$) $\implies$ Xác định ngưỡng FPS mà quỹ đạo bóng không bị đứt gãy.
* **Sản phẩm xuất ra:**
  - CSV: `motion_displacement_by_fps.csv`.
  - PNG: `8_motion_magnitude_vs_fps.png` $\implies$ Cung cấp con số thực nghiệm chọn Sampling FPS và cấu hình dịch chuyển kênh của GSM.

---

### Khối 9 [Không - Thời Gian TSM]: Đo Độ Tương Đồng Động Học Bằng TSM (Temporal Shift Module) + ResNet-18
* **Thực thi bằng code:**
  - Áp dụng cơ chế **Temporal Shift Module (TSM)** chuẩn theo tư duy bài báo `2207.10213v1` / ICCV trên nền 2D Backbone ResNet-18:
    - Định nghĩa lớp `TemporalShift` dịch chuyển $1/8$ số kênh về quá khứ $(t-1)$ và $1/8$ số kênh tới tương lai $(t+1)$ bên trong các `BasicBlock` của ResNet-18.
    - Với mỗi sự kiện, trích xuất clip **$T=8$ segments** phân bố đều trong cửa sổ động học $\pm 1.4$s (2.8 giây).
    - Các khung hình trao đổi ngữ cảnh chuyển động qua lại trước mỗi tầng tích chập spatial convolution mà không làm tăng thêm số lượng tham số học.
    - Pooling đặc trưng 8 segments thành một **vector Không - Thời Gian 512 chiều** duy nhất đại diện cho cả chuỗi hành động.
  - **Tính ma trận Cosine Similarity ($17 \times 17$):** Đo độ tương đồng động học giữa các Class Prototypes không - thời gian của 17 lớp sự kiện.
  - **Đo độ phân tán nội lớp (Intra-Class Spread):** Đo mức độ biến thiên động tác giữa các pha bóng trong cùng một lớp.
  - Tìm Top các cặp nhãn dễ nhầm lẫn nhất về mặt động học để chuyển tiếp cho Khối 14 trích xuất dải frame đối chứng.
* **Sản phẩm xuất ra:**
  - CSV: `class_cosine_similarity_matrix.csv`, `intra_class_variance_scores.csv`.
  - PNG: `9_cosine_similarity_heatmap.png`.

---

### Khối 10 [Tự Động 100%]: Đo Đường Cong Năng Lượng Chuyển Động Thời Gian (Temporal Motion Energy Signature)
* **Thực thi bằng code:**
  - Trên dải 31 khung hình ($\pm 15$s) của từng loại sự kiện:
    - Tính mức độ biến thiên chuyển động (Frame Difference / Optical Flow Magnitude) giữa các frame liên tiếp $t$ và $t-1$.
    - Vẽ đồ thị đường cong năng lượng chuyển động (Motion Energy Curve) xuyên suốt 30 giây quanh điểm neo:
      + Nhóm tức thời (*Shot*): Đường cong xuất hiện đỉnh nhọn đột biến (sharp peak) tại đúng giây 0.0s.
      + Nhóm bóng chết (*Substitution, Red card*): Năng lượng chuyển động chạm đáy phẳng (flat valley) kéo dài.
      + Nhóm tình huống cố định (*Corner, Penalty*): Năng lượng thấp trong lúc dàn xếp, sau đó bùng nổ đỉnh nhọn khi bóng được đá.
* **Sản phẩm xuất ra:**
  - PNG: `11_temporal_motion_signatures_17_events.png` $\implies$ Cung cấp đồ thị hỗ trợ định lượng việc xác định $t_{\text{onset}}$ và $t_{\text{offset}}$ trong Khối 12.

---

### Khối 11 [Trích Xuất Theo FRAME]: Dải 21 Khung Hình Liên Tiếp Soi Khoảnh Khắc Vật Lý Điểm Neo
* **Nguyên tắc:** Duy nhất bài toán này trích xuất theo **chỉ số frame liên tục** (bước nhảy 1 frame = 40ms) vì sai số tiếp xúc bóng diễn ra trong phạm vi mili-giây.
* **Thực thi bằng code:**
  - Với từng nhãn trong 17 classes trên trận mẫu:
    - Lấy frame trung tâm: $Frame_{\text{center}} = \text{round}(Position / 1000 \times \text{FPS})$.
    - Trích xuất **21 frames liên tiếp** tại tốc độ 25 FPS:
      $$\text{Frame Indices} = [Frame_{\text{center}} - 10, \dots, Frame_{\text{center}}, \dots, Frame_{\text{center}} + 10]$$
      (Phủ dải thời gian từ $-400\text{ms}$ đến $+400\text{ms}$ quanh điểm neo).
    - Lưu từng ảnh `.jpg` độc lập và xuất ảnh ghép Grid 21 khung hình, viền đỏ tại frame 0 ($Position$).
* **Mục đích khảo sát thị giác sau đó:**
  - Mở ảnh ra soi trực tiếp: Điểm neo trong dữ liệu rơi vào lúc vung chân, lúc tiếp xúc bóng, hay lúc bóng rời chân?
  - Đo độ lệch khung hình giữa các sự kiện $\implies$ Căn cứ khoa học chọn bán kính làm mềm nhãn Gaussian ($\sigma$) và bán kính triệt tiêu NMS.
* **Sản phẩm xuất ra:**
  - Thư mục ảnh: `output/visual_evidence/1_anchor_strips/<class_name>/`.

---

### Khối 12 [Trích Xuất Theo GIÂY]: Dải Khung Hình Mở Rộng $\pm 15$ Giây Đo Diễn Tiến Pha Bóng
* **Nguyên tắc:** Trích xuất theo **bước nhảy 1.0 giây (25 frames)** để quan sát rõ nét toàn bộ diễn biến biến thiên theo thời gian.
* **Thực thi bằng code:**
  - Trích xuất dải mở rộng **tổng cộng 31 khung hình** trong phạm vi **$\pm 15.0\text{ giây}$** quanh điểm neo:
    $$\text{Time Offsets} = [-15.0\text{s}, -14.0\text{s}, \dots, -1.0\text{s}, 0.0\text{s}, +1.0\text{s}, \dots, +15.0\text{s}]$$
    (Mỗi giây lấy đúng 1 frame).
  - Lưu từng ảnh độc lập và xuất ảnh Timeline Grid ghép toàn cảnh dải 30 giây.
* **Mục đích khảo sát thị giác sau đó:**
  - Nhìn bằng mắt (kết hợp đối chiếu đồ thị Motion Signature ở Khối 10) để xác định:
    + Dấu hiệu nhận biết bắt đầu từ giây thứ mấy trước điểm neo ($t_{\text{onset}}$)?
    + Pha bóng kết thúc hoàn toàn ở giây thứ mấy sau điểm neo ($t_{\text{offset}}$)?
    + Tính tổng thời lượng $T_{\text{span}} = t_{\text{offset}} - t_{\text{onset}}$ cho toàn bộ 17 lớp $\implies$ **Căn cứ khoa học chốt kích thước cửa sổ cắt clip ($W$)**.
* **Sản phẩm xuất ra:**
  - Thư mục ảnh: `output/visual_evidence/2_action_spans_30s/<class_name>/`.

---

### Khối 13 [Trích Xuất Thị Giác]: Kiểm Chứng Độ Phân Giải & Random Crop
* **Thực thi bằng code:**
  - Lấy 5 khung hình mẫu có bóng và pha tranh chấp từ bản video 720p:
    1. Giữ nguyên độ phân giải gốc $1280 \times 720$.
    2. Resize xuống $224 \times 224$.
    3. Resize xuống $112 \times 112$.
    4. Thử nghiệm Random Crop $224 \times 224$ từ ảnh $1280 \times 720$.
  - Tự động crop zoom cận cảnh (x4) vào vùng quả bóng trên cả 3 mức phân giải, ghép thành bảng so sánh.
* **Mục đích khảo sát thị giác sau đó:**
  - Đánh giá bằng mắt: Quả bóng ở $224 \times 224$ còn nhận ra không? Ở $112 \times 112$ có bị vỡ nét mất dấu không?
  - Kiểm chứng ảnh Random Crop: Có bị cắt mất cột cờ góc, đường biên hay khung thành không $\implies$ Khẳng định bằng chứng cấm dùng Random Crop.
* **Sản phẩm xuất ra:**
  - Thư mục ảnh: `output/visual_evidence/3_resolution_tests/`.

---

### Khối 14 [Trích Xuất Theo GIÂY]: Khảo Sát Các Ca Bị Che Khuất (`unshown`) & Thư Viện Cặp Nhãn Dễ Nhầm
* **Thực thi bằng code:**
  - **Khảo sát `unshown`:** Lọc 10 ca `unshown` trong 2 trận mẫu, trích xuất dải frame theo bước nhảy 1.0 giây từ **$-5.0\text{s}$ đến $+5.0\text{s}$** quanh mốc $Position$.
  - **Khảo sát các cặp nhãn có Cosine Similarity cao nhất (từ Khối 9):** Trích xuất dải frame theo bước nhảy 1.0s cho các cặp nhãn bị mô hình pretrained đánh giá là dễ nhầm nhất (*Direct* vs *Indirect free-kick*; *Shot on target* vs *Clearance*).
* **Mục đích khảo sát thị giác sau đó:**
  - Quan sát thực tế màn hình lúc `unshown` đang chiếu gì: Pha quay chậm Replay, cận cảnh HLV, hay bảng đồ họa? $\implies$ Cung cấp bằng chứng thực nghiệm quyết định **loại bỏ 100% nhãn `unshown` khỏi tập Train**.
  - Soi các cặp nhãn có Cosine Similarity cao: Xem xét sự tương đồng đó đến từ đâu (góc máy, tư thế sút, hay màu nền sân).
* **Sản phẩm xuất ra:**
  - Thư mục ảnh: `output/visual_evidence/4_unshown_inspect/` và `output/visual_evidence/5_class_galleries/`.

---

### Khối 15: Xuất Báo Cáo Manifest & Đóng Gói File ZIP
* **Thực thi bằng code:**
  - Tạo file `extracted_evidence_manifest.md` liệt kê toàn bộ danh mục ảnh đã trích xuất kèm metadata thời gian.
  - Tự động nén toàn bộ thư mục `output/` thành file `soccernet_v2_eda_full_artifacts.zip` và kích hoạt lệnh tải về máy trên Colab / Kaggle.

---

## 🔍 III. Quy Trình Khai Phá Thị Giác Sau Khi Nhận File ZIP (Post-Execution Visual Analysis)

Sau khi chạy notebook và tải file zip về, người/agent sẽ mở thư mục `visual_evidence/` để quan sát trực tiếp và hoàn thiện báo cáo:

```
[BƯỚC 1: SOI ĐIỂM NEO VẬT LÝ (1_anchor_strips/)]
  └── Mở 17 dải frame cực dày -> Xác nhận điểm neo rơi vào vung chân, chạm bóng hay bóng rời chân.
  └── Đo độ lệch khung hình -> Ghi nhận sai số gán nhãn thực tế sigma_jitter và bán kính NMS.

[BƯỚC 2: ĐO THỜI LƯỢNG DIỄN TIẾN (2_action_spans_30s/ & Đồ Thị Motion Energy)]
  └── Mở dải frame 30s của 17 nhãn -> Đối chiếu đỉnh nhọn đồ thị Motion -> Xác định t_onset và t_offset.
  └── Lập bảng thời lượng T_span thực tế của 17 lớp -> Chốt kích thước cửa sổ Clip W có căn cứ.

[BƯỚC 3: KIỂM CHỨNG ĐỘ TƯƠNG ĐỒNG & UNSHOWN (3_resolution_tests/, 4_unshown/ & 5_class_galleries/)]
  └── Soi ảnh zoom quả bóng ở 224p vs 112p -> Khẳng định độ phân giải tối thiểu.
  └── Xem 10 ca unshown -> Xác nhận màn hình chiếu Replay/Cận cảnh -> Khẳng định lý do loại bỏ khỏi tập Train.
  └── Xem các cặp có Cosine Similarity cao nhất -> Giải thích bản chất tại sao mô hình dễ nhầm lẫn.

[BƯỚC 4: HOÀN THIỆN BÁO CÁO soccernet_v2_eda_report.md]
  └── Điền toàn bộ số liệu đo đạc thực tế (kết hợp cả con số tự động và quan sát thị giác) vào báo cáo.
```
