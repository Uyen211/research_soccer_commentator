# Kế Hoạch Khai Phá Dữ Liệu SoccerNet-v2 (Action Spotting EDA Plan)

> **Triết lý cốt lõi:** Khai phá dữ liệu (EDA) là quá trình **đi tìm sự thật khách quan (Truth-Seeking)** từ dữ liệu thực tế, **tuyệt đối không áp đặt hay chứng minh các con số có sẵn mang tính trực giác**.  
> **Mục tiêu:** Trả lời các câu hỏi nghiên cứu định lượng và định tính về dữ liệu SoccerNet-v2 nhằm cung cấp **bằng chứng thực nghiệm (Empirical Evidence)** để thiết kế:
> 1. Quy chuẩn tiền xử lý dữ liệu (Preprocessing & Data Augmentation).
> 2. Kiến trúc mô hình (Spatial Backbone, Local Temporal Shift, Sequence Modeling).
> 3. Chiến lược gán nhãn, hàm Loss và hậu xử lý (Label Smoothing, Loss Weighting, NMS).

---

## 📌 PHẦN 1: KHAI PHÁ CẤU TRÚC KỸ THUẬT SỐ DỮ LIỆU THÔ (DIGITAL & PHYSICAL PROFILING)

*Mục đích: Tìm hiểu đặc tính kỹ thuật số thô sơ của video và tệp nhãn để xây dựng bộ giải mã (Data Loader/Ingestion) chuẩn xác 100%.*

### 1. Đặc tính kỹ thuật Video (.mkv / .mp4)
* **Câu hỏi cần trả lời:**
  - Định dạng container, codec video (H.264, H.265), bitrate và dung lượng trung bình của mỗi trận đấu là bao nhiêu?
  - Độ phân giải thực tế (Width $\times$ Height) và tỷ lệ khung hình (Aspect Ratio) của các bản video (720p, 224p) là gì?
  - Tốc độ khung hình (FPS) là cố định tuyệt đối (Constant Frame Rate - CFR) hay biến thiên (Variable Frame Rate - VBR)? Tổng số frame đọc được từ video có khớp chính xác với $\text{Thời lượng (giây)} \times \text{FPS}$ không?
  - Luồng âm thanh: Tần số lấy mẫu (44.1 kHz hay 48 kHz), số kênh (Mono/Stereo), âm thanh sân vận động thuần túy hay có tiếng bình luận viên gốc?
* **Phương pháp đo đạc:**
  - Dùng `ffprobe` và `cv2.VideoCapture` quét toàn bộ metadata trên các video mẫu.
  - Đếm tổng số frame thực tế bằng vòng lặp giải mã để kiểm chứng hiện tượng drop frame / VBR.
* **Đầu ra phục vụ thiết kế:**
  - Công thức quy đổi toán học chuẩn giữa mili-giây (`position`) sang chỉ số frame (`frame_index`).
  - Lựa chọn backend giải mã tối ưu (PyAV, Decord, OpenCV hay NVDEC GPU).

### 2. Tính toàn vẹn và sai lệch dòng thời gian (Timeline & Annotations)
* **Câu hỏi cần trả lời:**
  - Cấu trúc các trường metadata trong file `Labels-v2.json` (GameTime, Position, Visibility, Team).
  - Khoảng dôi đầu video (Offset): Trận đấu thực tế bắt đầu (tiếng còi khai cuộc Phút 00:00) ở giây thứ bao nhiêu trong tệp video? Khoảng dôi này có cố định giữa các trận không?
  - Thời gian bù giờ thực tế kéo dài bao lâu ở Hiệp 1 và Hiệp 2?
  - Độ trôi thời gian (Time Drift): So sánh chuỗi hiển thị `gameTime` và mốc mili-giây `position` để đánh giá độ sai lệch.
* **Phương pháp đo đạc:**
  - Viết script quét 500 file JSON, tính toán độ lệch giữa sự kiện đầu tiên của hiệp với giây 0.0 của video.
* **Đầu ra phục vụ thiết kế:**
  - Quy tắc đồng bộ trục thời gian thực của video với đồng hồ trận đấu, loại bỏ các đoạn video thừa ngoài giờ thi đấu.

---

## 📌 PHẦN 2: PHÂN PHỐI NHÃN, ĐỘ MẤT CÂN BẰNG & MẪU ÂM (MACRO DISTRIBUTION & SPARSITY)

*Mục đích: Tìm hiểu tần suất, độ hiếm và mật độ xuất hiện của sự kiện để làm căn cứ khoa học chọn hàm Loss và chiến lược lấy mẫu.*

### 1. Phân phối 17 nhãn sự kiện và độ mất cân bằng (Class Imbalance)
* **Câu hỏi cần trả lời:**
  - Tần số xuất hiện (Count) và Tỷ lệ phần trăm (%) thực tế của từng nhãn trong 17 nhãn sự kiện trên toàn bộ 500 trận (~110.000 sự kiện) là bao nhiêu?
  - Mức độ mất cân bằng lớp thực tế (Imbalance Ratio): Tỷ lệ giữa nhãn xuất hiện nhiều nhất so với nhãn xuất hiện ít nhất là bao nhiêu lần?
  - Phân phối nhãn có đồng đều giữa các tập dữ liệu không: Train (300 trận), Validation (100 trận), Test (100 trận) có bị Data Drift không?
  - Phân phối nhãn theo giải đấu (EPL, La Liga, Serie A, Bundesliga, Ligue 1, UCL): Có giải đấu nào có phong cách thi đấu đặc thù (nhiều thẻ phạt hơn, nhiều lỗi hơn) không?
* **Phương pháp đo đạc:**
  - Tổng hợp 500 file JSON thành bảng dữ liệu tổng, chạy thống kê mô tả, vẽ biểu đồ phân phối (Linear & Log scale).
* **Đầu ra phục vụ thiết kế:**
  - Căn cứ chọn hàm Loss: Có cần dùng Focal Loss hay Weighted Cross-Entropy không?
  - Bảng vector trọng số loss thực nghiệm ($w_c$) cho từng lớp dựa trên tần số xuất hiện thực tế.

### 2. Độ thưa thớt thời gian (Temporal Sparsity) & Phân phối mẫu âm (Background)
* **Câu hỏi cần trả lời:**
  - Trên toàn bộ 90 phút thi đấu, có bao nhiêu % khung hình thực sự chứa sự kiện (Foreground), và bao nhiêu % là khung hình bóng lăn bình thường/bóng chết (Background)?
  - Mật độ sự kiện phân bố theo dòng thời gian trận đấu như thế nào (đầu hiệp, giữa hiệp, cuối hiệp, bù giờ)?
* **Phương pháp đo đạc:**
  - Tính tỷ lệ tổng thời lượng các sự kiện trên tổng thời lượng toàn trận.
  - Chia trận đấu thành các block 5 phút để vẽ biểu đồ mật độ xuất hiện sự kiện.
* **Đầu ra phục vụ thiết kế:**
  - Tỷ lệ lấy mẫu giữa clip chứa sự kiện (foreground clip) và clip không chứa sự kiện (background clip) trong mỗi batch khi train.

---

## 📌 PHẦN 3: ĐẶC TRƯNG THỊ GIÁC & QUY MÔ KHÔNG GIAN (SPATIAL & VISUAL CHARACTERISTICS)

*Mục đích: Khảo sát kích thước đối tượng, trường nhìn và góc máy để làm căn cứ quyết định độ phân giải đầu vào, chính sách Crop và Data Augmentation cho Spatial Backbone (RegNet-Y).*

### 1. Kích thước và độ phân giải đối tượng (Scale Variance & Resolution)
* **Câu hỏi cần trả lời:**
  - Quả bóng, cầu thủ và trọng tài chiếm diện tích bao nhiêu pixel (Bounding Box area) trên khung hình gốc (720p)?
  - Khi resize ảnh xuống các mức phân giải thấp hơn ($224 \times 224, 112 \times 112$):
    + Quả bóng còn lại bao nhiêu pixel? Có bị vỡ nét, biến mất hoặc nhòe chuyển động (motion blur) đến mức không thể nhận ra không?
    + Tư thế chân và chuyển động của cầu thủ có còn phân biệt được không?
* **Phương pháp đo đạc:**
  - Vì file `Labels-v2.json` thuần túy là nhãn thời gian (không có Bounding Box), ta áp dụng mô hình pretrained nhẹ **YOLOv8-nano** (COCO: `person` và `sports ball`) chạy inference tự động trên các khung hình mẫu để đo kích thước pixel thực tế (width, height, area) của bóng và người ở 720p, 224p và 112p.
* **Đầu ra phục vụ thiết kế:**
  - Bằng chứng thực tế để chọn độ phân giải ảnh đầu vào tối thiểu mà mô hình vẫn nhận biết được sự kiện.

### 2. Phân bố vị trí sự kiện trên khung hình (Spatial Distribution) & Chính sách Crop
* **Câu hỏi cần trả lời:**
  - Các đối tượng tham gia sự kiện và đường bóng diễn ra ở khu vực nào trên khung hình? Nằm ở trung tâm hay tập trung ở vùng biên và rìa ngoài (periphery)?
  - Nếu áp dụng Random Crop (cắt ngẫu nhiên khung hình như trong bài toán nhận diện ảnh thông thường): Tỷ lệ khung thành, đường biên hoặc đối tượng chính bị cắt mất khỏi khung hình là bao nhiêu %?
* **Phương pháp đo đạc:**
  - Dùng pretrained YOLOv8-nano xuất tọa độ $(x, y)$ của bóng và cầu thủ để vẽ bản đồ nhiệt không gian (Spatial Heatmap).
* **Đầu ra phục vụ thiết kế:**
  - Căn cứ thực nghiệm quyết định có được dùng Random Crop hay phải giữ nguyên khung hình toàn cảnh (No-crop policy).
  - Thiết kế các phép biến đổi dữ liệu (Augmentation) hợp lệ: Lật ngang (Horizontal Flip), Color Jitter, Mixup.

### 3. Phân loại góc máy (Shot Types) & Khoảng cách miền dữ liệu (Domain Gap)
* **Câu hỏi cần trả lời:**
  - Tỷ lệ các loại góc máy khi sự kiện diễn ra: Toàn cảnh (Long shot) chiếm bao nhiêu %, Trung cảnh (Medium shot) bao nhiêu %, Cận cảnh (Close-up) bao nhiêu %?
  - Dữ liệu bóng đá khác biệt gì so với tập tiền huấn luyện ImageNet (Domain Gap):
    + Nền sân cỏ xanh chiếm diện tích bao nhiêu % khung hình?
    + Tính chất đa đối tượng nhỏ chuyển động hỗn loạn so với vật thể đơn lẻ chiếm trung tâm của ImageNet.
* **Phương pháp đo đạc:**
  - Phân loại thủ công và thống kê tỷ lệ góc máy trên tập sự kiện mẫu.
  - Phân tích biểu đồ màu sắc (Color Histogram) để đo độ đồng nhất của màu sân cỏ.
* **Đầu ra phục vụ thiết kế:**
  - Quyết định chiến lược khởi tạo trọng số cho Backbone: Pretrained ImageNet cần Finetune toàn bộ hay đóng băng (Freeze) các tầng đầu; có cần điều chỉnh Color Jitter cho kênh xanh lá cây không.

---

## 📌 PHẦN 4: BIẾN THIÊN NỘI LỚP & NHẦM LẪN LIÊN LỚP (INTRA-CLASS VARIANCE & INTER-CLASS AMBIGUITY)

*Mục đích: Tìm ra các nhóm hình thái dễ thất bại và các cặp nhãn dễ gây nhầm lẫn để thiết kế kiến trúc phân loại phù hợp.*

### 1. Biến thiên nội lớp (Intra-Class Variance - Cùng 1 nhãn nhưng khác biệt thị giác)
* **Câu hỏi cần trả lời:**
  - Trong cùng một nhãn sự kiện, có những biến thể thị giác nào tồn tại trong thực tế?
    + *Goal:* Sút xa, đệm bóng cận thành, đánh đầu, phản lưới nhà, sút phạt trực tiếp khác nhau thế nào về mặt hình ảnh?
    + *Foul:* Phạm lỗi tranh chấp bóng sống khác thế nào so với phạm lỗi cố ý không bóng?
    + *Corner / Free-kick:* Góc máy tĩnh trước khi đá vs góc máy lia nhanh theo quỹ đạo bóng bay.
  - Những biến thể nào là nguyên nhân chính gây thất bại cho mô hình (Failure Modes)?
* **Phương pháp đo đạc:**
  - Trích xuất và lập bảng phân loại trực quan (Visual Gallery) các biến thể cho từng nhãn trong 17 lớp.
* **Đầu ra phục vụ thiết kế:**
  - Xác định mức độ phức tạp của bài toán, định hướng các lớp cần thêm dữ liệu hoặc cần cơ chế chú ý (Spatial Attention).

### 2. Độ tương đồng và nhầm lẫn liên lớp (Inter-Class Ambiguity - Khác nhãn nhưng giống thị giác)
* **Câu hỏi cần trả lời:**
  - Những cặp nhãn nào có đặc trưng thị giác tương tự nhau nhất, dễ gây dự đoán nhầm?
    + *Direct free-kick* vs *Indirect free-kick* (khác nhau cử chỉ trọng tài hay cách chạm bóng?).
    + *Shots on target* vs *Goal* vs *Clearance* (ranh giới thị giác giữa bóng được cứu thua và bóng vào lưới).
    + *Foul* vs *Tackle hợp lệ* vs *Trượt ngã tự nhiên*.
  - Ma trận chuyển dịch chuỗi sự kiện (Transition Probability Matrix): Sự kiện loại $B$ có xác suất xuất hiện sau sự kiện loại $A$ là bao nhiêu (ví dụ: *Foul* $\to$ *Card*, *Shot* $\to$ *Corner*)?
* **Phương pháp đo đạc:**
  - Xây dựng ma trận chuyển dịch Markov kích thước $17 \times 17$ từ chuỗi sự kiện trong 500 trận.
  - Phân tích trực quan các cặp khung hình dễ nhầm lẫn.
* **Đầu ra phục vụ thiết kế:**
  - Căn cứ để quyết định mô hình dự đoán nhãn độc lập (Multi-label) hay phân loại loại trừ (Softmax), và có cần dùng mô hình chuỗi (Sequential Modeling) để bắt mối quan hệ nhân quả giữa các sự kiện không.

### 3. Đo đạc độ tương đồng biểu diễn đặc trưng bằng Pretrained Backbone (Feature Embedding & Cosine Similarity)
* **Câu hỏi cần trả lời:**
  - Khi biểu diễn các sự kiện qua không gian vector của một mạng nơ-ron tích chập tiền huấn luyện (ví dụ: RegNet-Y / ResNet pretrained trên ImageNet):
    + Các lớp sự kiện nào có vector biểu diễn gần nhau nhất (độ tương đồng Cosine cao nhất)?
    + Lớp nào có độ phân tán nội lớp (Intra-class spread) lớn nhất (tính đa dạng thị giác cao)?
* **Phương pháp đo đạc:**
  - Trích xuất feature vector (512-dim) từ các khung hình sự kiện mẫu qua Pretrained Backbone.
  - Tính ma trận Cosine Similarity trung bình ($17 \times 17$) giữa các vector trung tâm (class prototypes) và vẽ biểu đồ giảm chiều 2D t-SNE.
  - **Lưu ý khoa học bắt buộc:** Mô hình pretrained ImageNet chỉ đóng vai trò **chỉ số tham chiếu định lượng (reference proxy)** vì có khoảng cách miền (domain gap). Khảo sát trực tiếp bằng mắt trên các khung hình trích xuất (Visual Gallery) vẫn là **căn cứ thẩm định thực tế (Ground-Truth Validation)**.
* **Đầu ra phục vụ thiết kế:**
  - Xác định các cụm nhãn dễ va chạm trong không gian biểu diễn để thiết kế hàm Loss phạt nhầm lẫn (Margin Loss / Contrastive penalty).

---

## 📌 PHẦN 5: ĐẶC TRƯNG CHUYỂN ĐỘNG & DIỄN TIẾN THỜI GIAN (TEMPORAL EXTENT & MOTION DYNAMICS)

*Mục đích: Tìm ra sự thật khách quan về thời lượng diễn tiến của sự kiện và tốc độ chuyển động để chọn FPS hạ tần, kích thước cửa sổ cắt clip ($W$) và cấu hình dịch chuyển thời gian (GSM).*

### 1. Đo đạc thời lượng diễn tiến thực tế của 17 loại hành động (Action Span Profiling)
* **Câu hỏi cần trả lời:**
  - Một hành động thực tế bắt đầu từ khi nào và kết thúc khi nào (Onset $\to$ Offset)?
    + **Điểm bắt đầu (Onset):** Dấu hiệu nhận biết xuất hiện trước mốc gán nhãn bao nhiêu giây/bao nhiêu frame? (ví dụ: đà chạy, tư thế vung chân, trọng tài chuẩn bị rút thẻ).
    + **Điểm kết thúc (Offset):** Hành động kết thúc hoàn toàn sau mốc gán nhãn bao nhiêu giây/bao nhiêu frame?
    + **Tổng thời lượng diễn tiến ($T_{\text{span}}$):** Thời lượng thực tế của từng loại hành động là bao lâu?
* **Phương pháp đo đạc:**
  - Khảo sát thực tế trên dải khung hình mở rộng **$\pm 15.0\text{ giây}$ (31 frames, bước nhảy 1.0 giây)** quanh điểm neo của các sự kiện mẫu: Ghi nhận giây bắt đầu có dấu hiệu ($t_{\text{onset}}$) và giây kết thúc hành vi ($t_{\text{offset}}$).
  - Thống kê phân vị: Min, 25%, Median, 75%, Max của $T_{\text{span}} = t_{\text{offset}} - t_{\text{onset}}$ cho từng lớp trong 17 sự kiện.
* **Đầu ra phục vụ thiết kế:**
  - **Bằng chứng khoa học để chọn độ dài cửa sổ Clip ($W$):** Cửa sổ $W$ phải đủ rộng để bao trùm được phần lớn thời lượng diễn tiến của các sự kiện quan trọng.

### 2. Đo đạc độ dịch chuyển chuyển động cục bộ (Local Motion Dynamics) theo các mức FPS
* **Câu hỏi cần trả lời:**
  - Khoảng cách dịch chuyển pixel của bóng và chân cầu thủ giữa 2 frame liền kề là bao nhiêu ở các mức FPS có tiềm năng ứng dụng:
    + 25.0 FPS (tốc độ gốc, bước nhảy 1 frame = 40ms).
    + 12.5 FPS (hạ tần 1/2, bước nhảy 2 frames = 80ms).
    + 8.33 FPS (hạ tần 1/3, bước nhảy 3 frames = 120ms).
    + 6.25 FPS (hạ tần 1/4, bước nhảy 4 frames = 160ms).
  - Ở mức FPS nào thì chuyển động của bóng và cầu thủ vẫn duy trì được tính liên tục (không bị mất dấu / đứt gãy trajectory)?
  - Khi quan sát 1-2 frame đơn lẻ, con người có nhận biết được sự kiện không? Cần tối thiểu bao nhiêu frame lân cận để khẳng định một hành động đang diễn ra?
* **Phương pháp đo đạc:**
  - Tính toán Optical Flow hoặc pixel displacement của đối tượng chuyển động nhanh nhất (bóng/chân) qua các bước nhảy frame tương ứng với từng mức FPS tiềm năng.
* **Đầu ra phục vụ thiết kế:**
  - **Căn cứ khoa học chọn tần số lấy mẫu (Sampling FPS):** Tìm điểm cân bằng giữa tiết kiệm tài nguyên tính toán và giữ trọn vẹn thông tin chuyển động.
  - **Căn cứ cấu hình Gate Shift Module (GSM):** Xác định tỷ lệ channels dịch chuyển sang frame trước/sau ($\frac{1}{8}, \frac{1}{4}$ hay $\frac{1}{2}$).

### 3. Phân phối khoảng cách giữa các sự kiện kế tiếp ($\Delta t$)
* **Câu hỏi cần trả lời:**
  - Khoảng cách thời gian giữa hai sự kiện liên tiếp ($\Delta t = position_{i+1} - position_i$) trong cùng một trận đấu phân phối như thế nào?
  - Các giá trị phân vị thực tế là bao nhiêu: 1%, 5%, 10%, 25%, 50% (trung vị), 75%, 90%, 95%, 99%?
  - Tỷ lệ các sự kiện diễn ra dồn dập (cách nhau $\le 1$s, $\le 2$s, $\le 3$s, $\le 5$s) là bao nhiêu %?
* **Phương pháp đo đạc:**
  - Tính toán $\Delta t$ trên toàn bộ 110.000 cặp sự kiện liên tiếp từ 500 trận đấu, vẽ biểu đồ phân phối xác suất (KDE / Histogram).
* **Đầu ra phục vụ thiết kế:**
  - **Căn cứ chọn bước trượt (Stride $S$):** Bước trượt của cửa sổ kiểm thử phải đảm bảo không bỏ sót các cụm sự kiện dồn dập.
  - Quyết định bài toán là dự đoán đơn nhãn (Single-label) hay đa nhãn thời gian (Temporal Multi-label).

---

## 📌 PHẦN 6: BẢN CHẤT ĐIỂM NEO & ĐỘ RUNG SAI SỐ GÁN NHÃN (SPOT ANCHOR & ANNOTATION JITTER)

*Mục đích: Khảo sát thực tế điểm neo trong file nhãn được gắn vào khoảnh khắc nào và mức độ sai số của con người để thiết kế hàm làm mềm nhãn (Label Smoothing) và Non-Maximum Suppression (NMS).*

### 1. Bản chất vật lý thực tế của điểm neo ($Position$)
* **Câu hỏi cần trả lời:**
  - Khung hình ứng với timestamp $Position$ trong file JSON rơi vào khoảnh khắc vật lý cụ thể nào?
    + Sự kiện tương tác bóng (*Shot, Pass, Clearance, Corner, Free-kick*): Điểm neo rơi vào lúc vung chân, lúc chân chạm bóng, hay lúc bóng rời chân?
    + Sự kiện ghi bàn (*Goal*): Điểm neo rơi vào lúc bóng vừa chạm chân người sút, lúc bóng qua vạch vôi, hay lúc ăn mừng?
    + Sự kiện trọng tài (*Foul, Card*): Điểm neo rơi vào lúc va chạm phạm lỗi, lúc cầu thủ ngã xuống, hay lúc tiếng còi cất lên?
* **Phương pháp đo đạc:**
  - Trích xuất dải frame cực chi tiết ($\pm 5$ frames liên tiếp quanh $Position$) trên video 25 FPS cho từng loại nhãn, xác định điểm neo thực tế rơi vào pha nào của hành động.
* **Đầu ra phục vụ thiết kế:**
  - Định nghĩa chính xác tiêu chuẩn điểm neo (Spot Anchor Definition) phục vụ việc đánh giá mô hình.

### 2. Độ phân tán sai số gán nhãn (Human Annotation Jitter) & Bán kính dung sai
* **Câu hỏi cần trả lời:**
  - Độ lệch khung hình giữa các sự kiện cùng loại: Người gán nhãn có sự sai lệch (jitter) bao nhiêu frame giữa các trận đấu khác nhau?
  - Sai số gán nhãn trung bình là bao nhiêu mili-giây/bao nhiêu frame ($\pm 1, \pm 2$ hay $\pm 5$ frames)?
  - Nếu dùng nhãn One-hot cứng tại duy nhất 1 frame: Mô hình dự đoán lệch 1-2 frame có bị trừng phạt oan không?
* **Phương pháp đo đạc:**
  - Đo độ lệch chuẩn (Standard Deviation) và khoảng tin cậy của vị trí gán nhãn so với khoảnh khắc vật lý chuẩn.
* **Đầu ra phục vụ thiết kế:**
  - **Căn cứ thiết kế Gaussian Label Smoothing:** Xác định tham số độ lệch chuẩn $\sigma$ tối ưu cho hàm Gauss:
    $$y(t) = \exp\left(-\frac{(t - t_{\text{spot}})^2}{2\sigma^2}\right)$$
  - **Căn cứ thiết kế bán kính NMS:** Xác định ngưỡng cửa sổ Non-Maximum Suppression (ví dụ $\pm K$ frames) để loại bỏ kích hoạt đa đỉnh mà không triệt tiêu nhầm sự kiện thật.

---

## 📌 PHẦN 7: KHAI PHÁ THUỘC TÍNH CHE KHUẤT (`unshown`) & HIỆN TƯỢNG MÙ THỊ GIÁC

*Mục đích: Tìm hiểu bản chất của các sự kiện bị ẩn để đưa ra quy chuẩn làm sạch dữ liệu (Data Cleaning) có căn cứ khoa học.*

### 1. Thống kê định lượng nhãn `unshown`
* **Câu hỏi cần trả lời:**
  - Tỷ lệ % sự kiện bị gán nhãn `"unshown"` trên toàn bộ dataset là bao nhiêu?
  - Tỷ lệ `unshown` cụ thể ở từng nhãn trong 17 classes là bao nhiêu (xếp hạng từ cao nhất đến thấp nhất)?
  - Các nhãn mang tính bước ngoặt (*Goal, Penalty, Red card*) có bao giờ bị gán `unshown` không?
* **Phương pháp đo đạc:**
  - Lập bảng thống kê tỷ lệ `unshown` trên 500 file JSON, phân nhóm theo loại nhãn.

### 2. Khảo sát trực quan khung hình thực tế khi bị gán `unshown`
* **Câu hỏi cần trả lời:**
  - Tại frame ứng với mốc $Position$ của sự kiện `unshown`, màn hình TV thực tế đang hiển thị nội dung gì?
    + Pha quay chậm (Replay) của tình huống trước đó?
    + Góc máy cận cảnh mặt cầu thủ, huấn luyện viên, hay khán đài?
    + Bảng đồ họa tỉ số hoặc thời gian nghỉ?
  - Sau bao nhiêu giây kể từ mốc `unshown` thì góc máy trực tiếp quay trở lại diễn biến trận đấu?
  - **Câu hỏi cốt lõi:** Một mô hình thị giác thuần túy (Computer Vision) có thể "nhìn thấy" bất kỳ dấu hiệu nào của hành động trên các frame `unshown` này không?
* **Phương pháp đo đạc:**
  - Trích xuất dải frame tại các mốc `unshown` trên video thực tế, phân loại nội dung đang hiển thị trên màn hình.
* **Đầu ra phục vụ thiết kế:**
  - Bằng chứng thực tế để trả lời: **Có nên loại bỏ hoàn toàn các sự kiện `unshown` khỏi tập Train của mô hình thị giác không?** (Tránh làm hỏng gradient khi ép mô hình học thứ không nhìn thấy).
  - Định hướng xử lý sự kiện `unshown` ở tầng hệ thống (suy luận theo ngữ cảnh/thời gian chết thay vì thị giác).

---

## 📋 PHẦN 8: DANH MỤC SẢN PHẨM ĐẦU RA CẦN THU THẬP (EMPIRICAL DELIVERABLES)

Mọi phân tích khai phá phải được lưu trữ thành các artifacts đo đạc thực tế để làm bằng chứng chuyển giao cho khâu thiết kế mô hình:

| STT | Tên Artifact Đầu Ra | Nội Dung Thực Nghiệm | Phục Vụ Trực Tiếp Cho Khâu Nào |
| :---: | :--- | :--- | :--- |
| 1 | **`video_digital_profiles.csv`** | Thông số kỹ thuật thực tế: Codec, CFR/VBR, Resolution, FPS thực, audio channels | Xây dựng pipeline giải mã video (Data Ingestion) |
| 2 | **`class_distribution_and_weights.csv`** | Số lượng, tỷ lệ %, Imbalance Ratio thực tế của 17 lớp trên 500 trận | Tính toán trọng số cho hàm Loss ($w_c$) |
| 3 | **`action_span_statistics.csv`** | Bảng đo đạc thời lượng diễn tiến thực tế ($T_{\text{span}}$: Min, Median, Max) của 17 nhãn | Căn cứ khoa học chọn kích thước cửa sổ Clip ($W$) |
| 4 | **`motion_displacement_by_fps.csv`** | Độ dịch chuyển pixel liên frame của bóng và chân theo từng mức FPS | Căn cứ khoa học chọn Sampling FPS và GSM shift ratio |
| 5 | **`delta_t_percentiles.csv`** | Phân vị khoảng cách thời gian giữa các sự kiện (1% đến 99%) và tỷ lệ cụm $\le 3$s, $\le 5$s | Căn cứ chọn bước trượt Stride ($S$) và Temporal Multi-label |
| 6 | **`anchor_jitter_and_smoothing.json`** | Đo độ lệch chuẩn sai số gán nhãn ($\sigma_{\text{jitter}}$) so với khoảnh khắc vật lý | Căn cứ chọn bán kính Gaussian Smoothing $\sigma$ và NMS |
| 7 | **`unshown_visual_inspection_report.md`** | Khảo sát bằng chứng thị giác khung hình Replay/Cận cảnh của các sự kiện `unshown` | Tiêu chuẩn lọc sạch dữ liệu Train (Data Cleaning Rules) |
| 8 | **`spatial_and_motion_visual_gallery/`** | Bộ ảnh trực quan hóa độ phân giải, tỷ lệ vật thể, và dải frame của 17 nhãn sự kiện | Kiểm chứng thị giác cho các giả thuyết nghiên cứu |
