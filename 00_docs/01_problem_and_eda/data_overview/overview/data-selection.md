### 1. Bối cảnh và Vấn đề cốt lõi (Problem Statement)

Khi triển khai bài toán trích xuất sự kiện bóng đá (Event Extraction / Action Spotting) trên bộ dữ liệu **SoccerNet-v2**, các rào cản kỹ thuật xuất hiện:

* **Áp lực dung lượng và I/O khổng lồ:** SoccerNet gồm 500 trận đấu untrimmed (764 giờ video 720p), chiếm hàng trăm GB đến cả TB lưu trữ. Tải và giải nén video thô theo luồng (streaming) khi train sẽ khiến GPU bị "bỏ đói" (idle I/O bound).
* **Feature có sẵn bị triệt tiêu không gian:** Pre-extracted features chính thức của SoccerNet đều đã qua Global Average Pooling (GAP) thành vector 1D $(T, D)$, không còn lưu ma trận không gian $(C \times H \times W)$ để phục vụ kiến trúc convolution/spatial modeling tùy biến.
* **Mất cân bằng dữ liệu cực đoan (Extreme Class Imbalance):** Hơn 90% thời lượng là background noise/pha bóng thường. Một số nhãn chiếm tỷ trọng áp đảo (*Throw-in* ~24%, *Foul* ~13%), trong khi nhãn có tác động lớn lại cực hiếm (*Goal* ~1.3%, *Penalty* ~0.2%, *Red card* ~0.08%).
* **Nguy cơ Overfitting bối cảnh (Background Bias):** Nếu chỉ lấy một lượng nhỏ video (20–30 trận), mô hình dạng giữ ma trận không gian rất dễ "học vẹt" màu áo, biển quảng cáo, đặc trưng mặt cỏ của từng sân vận động thay vì học hành vi vận động của cầu thủ.

---

### 2. Phương pháp giải quyết: Chiến lược "Anchor Games + Rare-Event Harvest"

Giải pháp tập trung vào việc **tái cấu trúc dữ liệu ngoại tuyến (Offline Data Structuring)** kết hợp **lấy mẫu phân tầng** để giảm 80–90% dung lượng đĩa cứng mà vẫn bảo toàn độ phong phú và tính học thuật của SoccerNet.

```text
SoccerNet Official Train Split (300 Trận)
│
├── [Nhánh 1: 20-25 Trận Xương Sống (Anchor Games)]
│    ├── Lọc đa dạng giải đấu (EPL, La Liga, Serie A...) + ánh sáng (ngày/đêm)
│    ├── Cắt Cửa sổ dương tính (Positive Windows - 60s quanh nhãn phổ biến)
│    └── Cắt Cửa sổ âm tính (Negative Windows - 60s ngẫu nhiên không nhãn)
│
└── [Nhánh 2: Gom nhãn hiếm (Rare Harvest) từ các trận còn lại]
     └── Chỉ trích xuất duy nhất cửa sổ 60s quanh: Goal, Penalty, Red Card

```

---

### 3. Quy trình thực hiện chi tiết 4 bước

#### Bước 1: Khai thác Metadata toàn cục (No-Video Data Exploration)

* **Thao tác:** Tải toàn bộ file annotation (`Labels-v2.json`) của tập Train (~vài chục MB).
* **Mục tiêu:** Phân tích tần suất và phân phối thời gian của 17 classes trên toàn bộ 300 trận để hiểu rõ bức tranh tổng thể trước khi tải bất kỳ byte video nào.

#### Bước 2: Thiết lập Split cấp trận đấu (Game-level Split) chống Data Leakage

* Tuân thủ tuyệt đối phân chia chính thức: **300 Train / 100 Validation / 100 Test**.
* Toàn bộ việc chọn trận, cắt mẫu, gom sự kiện hiếm **chỉ được thực hiện bên trong 300 trận Train**. Tuyệt đối không trích xuất mẫu train từ các trận thuộc tập Validation/Test để tránh rò rỉ bối cảnh sân đấu.

#### Bước 3: Lọc mẫu phân tầng (Stratified Sampling)

* **20–25 Trận Xương Sống (Anchor Games):**
* Dùng script đọc JSON để chọn các trận có mật độ sự kiện cao, cân bằng giữa 6 giải đấu và điều kiện thời tiết/ánh sáng khác nhau.
* *Trích xuất:* Cắt cửa sổ thời gian 60 giây ($[-30s, +30s]$ quanh mốc `position`) cho các sự kiện thông thường (*Throw-in, Foul, Corner...*).
* *Tạo mẫu Negative:* Cắt các đoạn 60 giây ở các vùng timeline không có sự kiện (tỷ lệ $1:1$ hoặc $1:2$ so với mẫu dương tính) để mô hình học cách từ chối background noise.


* **Bổ sung nhãn hiếm (Rare Harvest):**
* Quét các trận còn lại trong tập Train.
* Chỉ tải/cắt duy nhất cửa sổ 60 giây chứa các nhãn: **Goal, Penalty, Red Card, Yellow-to-Red**.
* Việc này làm thay đổi tỷ lệ tự nhiên (Oversampling), nhưng là kỹ thuật bắt buộc để gradient của nhãn hiếm không bị triệt tiêu trong quá trình tối ưu hóa.



#### Bước 4: Tiền xử lý theo lô & Xóa video gốc (Batch Preprocessing & Cache)

* Chạy theo mô hình cuốn chiếu: Tải 5 trận $\to$ Cắt các clip 60s cần thiết (hoặc trích xuất feature map ma trận $C \times H \times W$ qua pretrained backbone) $\to$ Lưu cache dạng nén (`.h5` / `.npy`) $\to$ Xóa ngay video raw 90 phút.
* Dung lượng lưu trữ giảm từ hàng trăm GB xuống mức an toàn (~15–25 GB).
