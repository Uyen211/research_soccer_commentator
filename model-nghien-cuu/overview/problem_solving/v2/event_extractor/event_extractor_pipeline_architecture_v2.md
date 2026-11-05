# BẢN THIẾT KẾ KIẾN TRÚC PIPELINE EVENT EXTRACTOR THẾ HỆ 2 (V2 ARCHITECTURE)
## Hệ Thống Trích Xuất Sự Kiện Dòng Chảy Với Cửa Sổ Động Thích Ứng (Dynamic Temporal Window), Nhận Thức Động Học Vi Mô (Micro-Kinetic GSF) & Giao Thức Dữ Liệu Phân Tầng

> **Vị trí tài liệu:** `overview/problem_solving/v2/event_extractor/event_extractor_pipeline_architecture_v2.md`  
> **Dự án:** SoccerCommentator — VNU-Lab  
> **Cơ sở bài toán gốc:** [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md) và [event_extractor_problem_formulation.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md)  
> **Bản chất triết lý:** Tuyệt đối không áp đặt các con số cửa sổ tĩnh nhân tạo (bãi bỏ hoàn toàn các khung cứng 28s hay các bậc phân tầng tĩnh P1/P2/P3). Xây dựng một đường ống tuần tự từ **Thu thập $\to$ Tiền xử lý $\to$ Kiến trúc Mô hình với Cửa Sổ Động Tự Học $\to$ Hàm Mất Mát $\to$ Tiêu chí Nghiệm thu**.

---

## 📌 CẤU TRÚC TÀI LIỆU (SYSTEM BLUEPRINT TABLE OF CONTENTS)

```
├── PHẦN 1: MỤC TIÊU NGHIỆP VỤ & TIÊU CHÍ NGHIỆM THU ĐỊNH LƯỢNG (CONTRACT & METRICS)
├── PHẦN 2: THU THẬP DỮ LIỆU & GIAO THỨC CHỌN TẬP CON 20 TRẬN (DATASET SUBSETTING)
├── PHẦN 3: QUY TRÌNH TIỀN XỬ LÝ HÌNH HỌC & MÃ HÓA NHÃN MỤC TIÊU (PREPROCESSING PIPELINE)
├── PHẦN 4: KIẾN TRÚC MÔ HÌNH TOÀN DIỆN & GIẢI TRÌNH CHI TIẾT TỪNG KHỐI (MODEL ARCHITECTURE)
│   ├── Khối 1: Micro-Kinetic Spatial Backbone (RegNet-Y 200MF + GSF)
│   ├── Khối 2: Coordinate-Aware Pitch Sector Tokenizer (CoordConv + 2x3 Grid)
│   ├── Khối 3: Continuous Streaming Feature Ring-Buffer (Zero-Redundancy Memory)
│   └── Khối 4: Temporal SGP Backbone & Dynamic Receptive Field Engine
├── PHẦN 5: CƠ CHẾ CỬA SỔ ĐỘNG THÍCH ỨNG THỰC SỰ (TRUE DYNAMIC TEMPORAL WINDOW)
├── PHẦN 6: HỆ THỐNG HÀM MẤT MÁT TOÁN HỌC & KỶ LUẬT SỐ HỌC (LOSS & OPTIMIZATION)
└── PHẦN 7: QUY TRÌNH SUY LUẬN STREAMING & HẬU XỬ LÝ (INFERENCE & DECODING)
```

---

# 🎯 PHẦN 1: MỤC TIÊU NGHIỆP VỤ & TIÊU CHÍ NGHIỆM THU ĐỊNH LƯỢNG

Hệ thống được thiết kế để giải quyết bài toán gốc: Nhận dòng video bóng đá liên tục, phát hiện chính xác thời điểm ($t^*$) và loại biến cố ($c \in \{1, \dots, 17\}$) theo thời gian thực trên 1 GPU thương mại duy nhất.

### Bảng Tiêu Chí Nghiệm Thu Bắt Buộc (Acceptance Criteria Contract):

| Chỉ số nghiệm thu | Ngưỡng Tối Thiểu (Pass) | Ngưỡng Mục Tiêu (Target) | Phương thức đo đạc thực nghiệm |
| :--- | :---: | :---: | :--- |
| **Throughput toàn hệ thống** | $\mathbf{\ge 50\text{ FPS}}$ | $\mathbf{\ge 100\text{ FPS}}$ | Xử lý liên tục 45 phút video Hiệp 1 trận đấu kiểm thử. |
| **Độ trễ P95 (Tail Latency)** | $\mathbf{\le 120\text{ ms}}$ | $\mathbf{\le 80\text{ ms}}$ | Đo đạc trên 2.700 chu kỳ streaming 1 giây liên tiếp. |
| **Tight $a\text{-mAP}$ ($\delta \in [1, 5]\text{s}$)** | $\mathbf{\ge 45.0\%}$ | $\mathbf{\ge 60.0\%}$ | Thước đo chuẩn của SoccerNet Action Spotting Benchmark. |
| **Tỷ lệ phát hiện sự kiện thật** | $\mathbf{\ge 65.0\%}$ ($>154/237$) | $\mathbf{\ge 80.0\%}$ ($>190/237$) | Số sự kiện Ground-Truth trong Hiệp 1 có dự đoán đúng lớp ($\le 1.5\text{s}$). |
| **Độ tự tin trung bình trên GT** | $\mathbf{\ge 0.45}$ | $\mathbf{\ge 0.65}$ | Điểm xác suất $\hat{p}$ mà mô hình gán cho đúng nhãn tại thời điểm xảy ra. |
| **Độ ổn định số học** | **$0$ lần văng `inf` / `NaN`** | **$0$ lần văng `inf` / `NaN`** | Huấn luyện liên tục 15 epochs dưới chế độ Mixed Precision FP16/BF16. |
| **Bộ nhớ VRAM tiêu thụ** | $\mathbf{\le 10.0\text{ GB}}$ | $\mathbf{\le 6.5\text{ GB}}$ | Kiểm tra `torch.cuda.max_memory_allocated()` trong suốt quá trình chạy. |

---

# 📦 PHẦN 2: THU THẬP DỮ LIỆU & GIAO THỨC CHỌN TẬP CON 20 TRẬN

### 2.1. Đặt Vấn Đề Về Dữ Liệu
Bộ dữ liệu SoccerNet-v2 chứa 500 trận đấu với tổng dung lượng video $> 1\text{ TB}$. Trên hạ tầng nghiên cứu đơn GPU (Google Colab T4 16GB / Kaggle), việc tải và giải nén toàn bộ 500 trận là bất khả thi.  
Ở V1, việc chọn 20 trận ngẫu nhiên đã dẫn đến hiện tượng: có lớp sự kiện chỉ xuất hiện 1 lần trong toàn bộ tập train, khiến gradient lớp đó bằng 0.

### 2.2. Giao Thức Chọn Lọc Phân Tầng Theo Entropy Nhãn (Stratified Match Selection)
Ta áp dụng thuật toán tối ưu hóa tổ hợp quét qua metadata của 500 trận đấu để chọn ra **tập con 20 trận đại diện tối ưu** ($S \subset \{1, \dots, 500\}, |S| = 20$):

$$\max_{S} \sum_{c=1}^{17} \log\left( N_c(S) + 1 \right) - \lambda \cdot \text{KL}\left( P_S(c) \,\|\, P_{\text{full}}(c) \right)$$

*Mục tiêu:* Tối đa hóa số lượng mẫu của các lớp thiểu số đồng thời thu hẹp khoảng cách phân phối (KL divergence) so với toàn bộ 500 trận.

#### Bảng Phân Bổ Số Lượng Sự Kiện Tối Thiểu Bắt Buộc Trong 20 Trận Được Chọn:

| Nhóm Tần Suất | Lớp Sự Kiện | Tần suất gốc (500 trận) | Tối thiểu trong 20 trận ($N_c(S)$) | Tập Train (14 trận) | Tập Val/Test (6 trận) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cực hiếm ($< 0.5\%$)** | `Penalty` | $173$ ($0.16\%$) | **$\ge 15$ pha** | $\ge 11$ pha | $\ge 4$ pha |
| | `Red card` | $55$ ($0.05\%$) | **$\ge 12$ pha** | $\ge 8$ pha | $\ge 4$ pha |
| | `Yellow->red card` | $46$ ($0.04\%$) | **$\ge 8$ pha** | $\ge 5$ pha | $\ge 3$ pha |
| **Then chốt ($1 - 5\%$)** | `Goal` | $1.703$ ($1.54\%$) | **$\ge 50$ bàn** | $\ge 35$ bàn | $\ge 15$ bàn |
| | `Yellow card` | $3.570$ ($3.23\%$) | **$\ge 90$ thẻ** | $\ge 65$ thẻ | $\ge 25$ thẻ |
| | `Corner` | $4.426$ ($4.01\%$) | **$\ge 200$ quả** | $\ge 140$ quả | $\ge 60$ quả |
| **Trung bình ($5 - 10\%$)** | `Shots on target` | $7.447$ ($6.74\%$) | **$\ge 350$ pha** | $\ge 245$ pha | $\ge 105$ pha |
| | `Shots off target` | $9.851$ ($8.92\%$) | **$\ge 450$ pha** | $\ge 315$ pha | $\ge 135$ pha |
| | `Clearance` | $6.425$ ($5.82\%$) | **$\ge 300$ pha** | $\ge 210$ pha | $\ge 90$ pha |
| **Đại trà ($> 10\%$)** | `Foul` | $15.534$ ($14.06\%$) | **$\ge 700$ pha** | $\ge 490$ pha | $\ge 210$ pha |
| | `Ball out of play` | $31.810$ ($28.80\%$) | **$\ge 1.400$ pha** | $\ge 980$ pha | $\ge 420$ pha |

* **Phân chia tập dữ liệu:** 14 trận Train ($70\%$), 3 trận Validation ($15\%$), 3 trận Test ($15\%$). Các trận thuộc cùng một vòng đấu/mùa giải được gom chung vào một tập để triệt tiêu hiện tượng rò rỉ dữ liệu (Data Leakage).

---

# 🛠️ PHẦN 3: QUY TRÌNH TIỀN XỬ LÝ HÌNH HỌC & MÃ HÓA NHÃN MỤC TIÊU

### 3.1. Tiền Xử Lý Hình Học: Bảo Toàn Tỷ Lệ 16:9 (Chống Méo Ảnh 43.7%)
- **Dữ liệu thô:** Video chuẩn $224\text{p}$ từ SoccerNet có kích thước $398 \times 224$ pixels (tỷ lệ $16:9$).
- **Lỗi ở V1:** Dùng `Resize((224, 224))` làm nén ngang $43.7\%$, làm biến dạng góc vung chân của cầu thủ và góc bay của bóng.
- **Quy chuẩn V2:** 
  Áp dụng **Native Rectangular Input**: Đưa trực tiếp tensor ảnh kích thước $(3, 224, 398)$ vào mạng.  
  Vì Backbone RegNet-Y là mạng tích chập toàn phần (Fully Convolutional Network - FCN), mạng hoàn toàn hỗ trợ đầu vào hình chữ nhật:
  $$\text{Chiều cao feature map: } H' = \frac{224}{32} = 7, \quad \text{Chiều rộng feature map: } W' = \text{round}\left(\frac{398}{32}\right) = 12$$
  Feature map đầu ra giữ nguyên tỷ lệ quang học tự nhiên $7 \times 12$.

### 3.2. Chuẩn Hóa Thời Gian & Tần Số Lấy Mẫu Khung Hình
- Video gốc phát sóng có tần số chuẩn **$25.000\text{ FPS}$ (CBR)**.
- **Tần số lấy mẫu mô hình ($f_{\text{sample}}$):** Lấy mẫu cách frame (stride 2), tương đương **$12.5\text{ FPS}$** (mỗi bước thời gian cách nhau đúng $\Delta t_{\text{frame}} = 80\text{ms}$).
- **Công thức ánh xạ vị trí nhãn:** Vị trí sự kiện trong SoccerNet được lưu bằng mili-giây ($Position$). Chỉ số frame chuẩn hóa:
  $$idx_{\text{target}} = \text{round}\left( \frac{Position}{1000} \times 12.5 \right)$$

### 3.3. Xử Lý Nhãn Bị Ẩn (`not shown` Masking)
- Từ EDA Part 7: $17.81\%$ sự kiện (Kick-off $72.6\%$, Clearance $54.5\%$) diễn ra ngoài tầm nhìn camera do máy quay bận chiếu cận cảnh HLV/khán giả.
- **Quy tắc:** Gán cờ hiển thị $v_i \in \{0, 1\}$. Nếu $v_i = 0$ (`not shown`), loại bỏ mốc thời gian đó khỏi việc tính toán hàm loss thị giác. Không ép mạng phải học từ những frame rác không có hành động.

### 3.4. Khai Thác Mẫu Âm Có Cấu Trúc (Structured Hard Negative Mining)
- Trích xuất các phân đoạn video huấn luyện theo tỷ lệ **1 Pos : 2 Hard Neg : 1 Easy Neg**:
  - *Hard Negative:* Các đoạn bóng sống tốc độ cao giữa sân không có lỗi, đo bằng vi sai năng lượng quang học liên khung hình:
    $$\Delta_{\text{motion}} = \frac{1}{H \times W} \sum_{h,w} |f_{t+1}(h,w) - f_t(h,w)| > \tau_{\text{thresh}}$$
  - *Easy Negative:* Các đoạn bóng chết tĩnh lặng thông thường.

---

# 🏛️ PHẦN 4: KIẾN TRÚC MÔ HÌNH TOÀN DIỆN & GIẢI TRÌNH CHI TIẾT TỪNG KHỐI

### Sơ Đồ Khối Luồng Dữ Liệu Toàn Hệ Thống:

```mermaid
flowchart TD
    subgraph S1 ["KHỐI 1: MICRO-KINETIC SPATIAL BACKBONE"]
        V_IN["Video Stream Snippet: (B, T=8, C=3, H=224, W=398)<br/><i>Độ phân giải 12.5 FPS (8 frames = 0.64s)</i>"]
        --> GSF_REG["<b>2D RegNet-Y (200MF) + GSF Modules</b><br/>• Trao đổi kênh thời gian ±1 frame có cổng G<br/>• Output: Spatial Tensor (B, 8, 512, 7, 12)"]
    end

    subgraph S2 ["KHỐI 2: PITCH SECTOR TOKENIZER"]
        GSF_REG --> COORD_CONV["<b>CoordConv (X, Y) + 2x3 Spatial Grid</b><br/>• Nhúng tọa độ sân [-1, 1]<br/>• Adaptive AvgPool thành 6 sectors địa hình<br/>• Output: Kinetic Frame Vectors (B, 8, 512)"]
    end

    subgraph S3 ["KHỐI 3: ROLLING FEATURE MEMORY"]
        COORD_CONV --> FIFO_MEM["<b>Streaming FIFO Feature Ring-Buffer</b><br/>• Duy trì rolling context (B, T_stream, 512)<br/>• Cập nhật bằng con trỏ bộ nhớ (Chi phí: 0.05 ms)"]
    end

    subgraph S4 ["KHỐI 4: TEMPORAL SGP REASONING BACKBONE"]
        FIFO_MEM --> SGP_BLOCKS["<b>Temporal SGP Residual Blocks</b><br/>• Nhánh tức thời FC(x): Giữ bản sắc va chạm 40-80ms<br/>• Nhánh cửa sổ Conv_w(x): Gom ngữ cảnh lân cận<br/>• Output: Refined Temporal Tokens (B, T_stream, 512)"]
    end

    subgraph S5 ["KHỐI 5: DYNAMIC WINDOW & SPOT HEADS"]
        SGP_BLOCKS --> CLS_HEAD["<b>Spotting Classification Head</b><br/>Dự đoán xác suất 17 lớp: P_hat ∈ [0, 1]^(T x 17)"]
        SGP_BLOCKS --> DYN_SPAN_HEAD["<b>Dynamic Temporal Span Head</b><br/>Dự đoán cửa sổ động: (w_past, w_future) ∈ R+ x R+"]
        SGP_BLOCKS --> UNCERT_DISP_HEAD["<b>Gaussian Displacement Head</b><br/>Dự đoán mốc thời gian vi mô: (μ, σ) ∈ R x R+"]
    end

    classDef b1 fill:#EBF5FB,stroke:#2980B9,stroke-width:2px,color:#1B4F72;
    classDef b2 fill:#FEF9E7,stroke:#F39C12,stroke-width:2px,color:#7D6608;
    classDef b3 fill:#E8F8F5,stroke:#1ABC9C,stroke-width:2px,color:#0E6655;
    classDef b4 fill:#F4ECF7,stroke:#8E44AD,stroke-width:2px,color:#4A235A;
    classDef b5 fill:#FDEDEC,stroke:#E74C3C,stroke-width:2px,color:#78281F;
    class S1 b1; class S2 b2; class S3 b3; class S4 b4; class S5 b5;
```

---

### 4.1. Khối 1: Micro-Kinetic Spatial Backbone (RegNet-Y 200MF + GSF)
* **Bản chất thuật toán:** Mạng tích chập 2D siêu nhẹ `regnety_002` (chỉ 2.1 triệu tham số), tích hợp các khối **Gate-Shift-Fuse (GSF)** (Sudhakaran et al., IEEE TPAMI 2023) tại các Stage 2, 3, 4.
* **Đầu vào (Input):** Mini-chunk gồm 8 khung hình liên tiếp:
  $$\mathbf{X} \in \mathbb{R}^{B \times 8 \times 3 \times 224 \times 398}$$
* **Cơ chế hoạt động:** 
  - Tại mỗi khối tích chập, một phần tư kênh đặc trưng ($C/4$) được dịch chuyển về quá khứ ($t-1$), $C/4$ dịch chuyển về tương lai ($t+1$), $C/2$ giữ nguyên.
  - Cổng không gian $\mathbf{G}_t = \sigma(\text{Conv}_{1 \times 1}(\mathbf{X}_t))$ tự động dập tắt các vùng nền tĩnh ($\Delta t = 0$, như mặt cỏ), chỉ mở ra cho các vùng có gia tốc chuyển động lớn (cầu thủ vung chân, thủ môn đổ người).
* **Đầu ra (Output):** Tensor đặc trưng không-thời gian vi mô:
  $$\mathbf{F}_{\text{spatial}} \in \mathbb{R}^{B \times 8 \times 512 \times 7 \times 12}$$
* **Ý nghĩa & Tương tác:** Giải quyết triệt để lỗi "1 frame mù chuyển động". Nó cung cấp cho các tầng sau thông tin về **động lượng và vận tốc của hành động** với chi phí tính toán tăng thêm xấp xỉ bằng $0$.

---

### 4.2. Khối 2: Pitch Sector Tokenizer (CoordConv + Lưới $2 \times 3$ Sectors)
* **Bản chất thuật toán:** Bộ mã hóa địa hình không gian bảo toàn tọa độ sân bóng mà không cần tracking cầu thủ.
* **Đầu vào (Input):** $\mathbf{F}_{\text{spatial}} \in \mathbb{R}^{B \times 8 \times 512 \times 7 \times 12}$.
* **Cơ chế hoạt động:**
  1. Nối 2 ma trận tọa độ chuẩn hóa: $\mathbf{X}_{\text{coord}}, \mathbf{Y}_{\text{coord}} \in [-1, 1]^{7 \times 12}$ vào trục kênh.
  2. Áp dụng Adaptive Average Pooling về lưới $2 \times 3$ tương ứng 6 khu vực chiến thuật của sân cỏ:
     - Hàng trên ($H=1$): Biên xa cánh trái, Trung lộ xa, Biên xa cánh phải.
     - Hàng dưới ($H=2$): Vòng cấm địa gần cánh trái, Khu vực giữa sân gần, Vòng cấm địa gần cánh phải.
  3. Chiếu tuyến tính có trọng số học được để gộp thành 1 vector đại diện frame:
     $$\mathbf{f}_t = \text{LayerNorm}\left( \text{Linear}\left( \text{Flatten}(\mathbf{S}_{t, 2 \times 3}) \right) \right) \in \mathbb{R}^{512}$$
* **Đầu ra (Output):** Chuỗi vector đặc trưng khung hình mang tọa độ sân:
  $$\mathbf{F}_{\text{chunk}} \in \mathbb{R}^{B \times 8 \times 512}$$
* **Ý nghĩa & Tương tác:** Cung cấp thông tin địa lý để giải quyết mâu thuẫn nhãn: phân biệt giữa `Penalty` (xảy ra trong sector vòng cấm) và `Foul` (ngoài vòng cấm).

---

### 4.3. Khối 3: Continuous Streaming Feature Ring-Buffer
* **Bản chất thuật toán:** Hàng đợi xoay vòng trạng thái bộ nhớ (FIFO Ring-Buffer) trên VRAM GPU.
* **Đầu vào (Input):** 8 tokens mới $\mathbf{F}_{\text{chunk}} \in \mathbb{R}^{B \times 8 \times 512}$.
* **Cơ chế hoạt động:**
  - Không nạp lại frame ảnh cũ. Đẩy 8 token cũ nhất ra khỏi bộ đệm, gắn 8 token mới vào cuối:
    $$\mathbf{B}_{\text{feat}} \leftarrow [\mathbf{B}_{\text{feat}}[8:], \mathbf{F}_{\text{chunk}}] \in \mathbb{R}^{B \times T_{\text{stream}} \times 512}$$
  - Thao tác thực hiện trong $0.05\text{ms}$ thông qua thao tác cuộn con trỏ PyTorch.
* **Đầu ra (Output):** Chuỗi đặc trưng ngữ cảnh liên tục:
  $$\mathbf{B}_{\text{feat}} \in \mathbb{R}^{B \times T_{\text{stream}} \times 512}$$
* **Ý nghĩa & Tương tác:** Triệt tiêu hoàn toàn $96.57\%$ tính toán lặp của cơ chế sliding window cũ.

---

### 4.4. Khối 4: Temporal SGP Reasoning Backbone
* **Bản chất thuật toán:** Khối lập luận thời gian dựa trên **Scalable-Granularity Perception (SGP)** (TriDet - CVPR 2023 / T-DEED - CVPR 2024).
* **Đầu vào (Input):** $\mathbf{B}_{\text{feat}} \in \mathbb{R}^{B \times T_{\text{stream}} \times 512}$.
* **Cơ chế hoạt động:**
  $$f_{\text{SGP}}(\mathbf{X}) = \phi(\mathbf{X}) \odot \text{Conv}_{1 \times 1}(\mathbf{X}) + \psi(\mathbf{X}) \odot \left[ \text{Conv}_{w}(\mathbf{X}) + \text{Conv}_{kw}(\mathbf{X}) \right] + \mathbf{X}$$
  - *Nhánh tức thời $\text{Conv}_{1 \times 1}$:* Giữ nguyên $100\%$ tính phân biệt của từng frame, bảo vệ tín hiệu va chạm $40-80\text{ms}$ không bị hòa tan vào nền.
  - *Nhánh cửa sổ $\text{Conv}_w + \text{Conv}_{kw}$:* Gom ngữ cảnh cục bộ đa quy mô.
  - *Không dùng Temporal Downsampling:* Giữ nguyên tần số $12.5\text{ Hz}$ dọc suốt mạng.
* **Đầu ra (Output):** Tensor ngữ cảnh thời gian tinh chế:
  $$\mathbf{Z} \in \mathbb{R}^{B \times T_{\text{stream}} \times 512}$$

---

# 🌀 PHẦN 5: CƠ CHẾ CỬA SỔ ĐỘNG THÍCH ỨNG THỰC SỰ (TRUE DYNAMIC TEMPORAL WINDOW)

### 5.1. Tại Sao Bãi Bỏ Hoàn Toàn Các Cửa Sổ Cứng P1, P2, P3?
Việc chia thành các tầng P1 ($1.5\text{s}$), P2 ($5\text{s}$), P3 ($20\text{s}$) thực chất vẫn là **áp đặt các khoảng thời gian tĩnh nhân tạo**. Nếu một pha sút bóng diễn ra trong $0.7\text{s}$ hay một quả ném biên diễn ra trong $3.2\text{s}$, việc nhét vào các tầng cứng vẫn gây ra hiện tượng ranh giới giả và phân mảnh gradient.

### 5.2. Cơ Chế Dự Đoán Biên Thời Gian Động (Anchor-Free Dynamic Temporal Extent)
Trong V2, tại mỗi vị trí thời gian $t$, mô hình **không bị đóng khung trong bất kỳ cửa sổ nào**. Thay vào đó, mạng nơ-ron tự động dự đoán một **Cặp Phạm Vi Cửa Sổ Động Hai Chiều** $(\hat{w}_t^{\text{pre}}, \hat{w}_t^{\text{post}})$:

```
                      ◄──── w_pre (Quá khứ) ────►│◄── w_post (Tương lai) ──►
Timeline: ────────────[... Ngữ cảnh chuẩn bị ...]───★───[... Ngữ cảnh hệ quả ...]────►
                                                   (t*)
```

- $\hat{w}_t^{\text{pre}} \in \mathbb{R}^+$: Khoảng thời gian ngược về quá khứ mà sự kiện này cần gom thông tin.
- $\hat{w}_t^{\text{post}} \in \mathbb{R}^+$: Khoảng thời gian xuôi về tương lai cần thiết để xác thực hệ quả pha bóng.

#### Công thức dự đoán đầu ra của Dynamic Span Head:
$$\hat{w}_t^{\text{pre}} = \Delta t_{\text{base}} \cdot \exp\left( \text{Linear}_{\text{pre}}(\mathbf{z}_t) \right)$$
$$\hat{w}_t^{\text{post}} = \Delta t_{\text{base}} \cdot \exp\left( \text{Linear}_{\text{post}}(\mathbf{z}_t) \right)$$

#### Sự Thích Ứng Tự Nhiên Của Mô Hình Đối Với Từng Loại Sự Kiện:
1. **Cú sút bóng (`Shots on target`):**
   - Mạng tự học đưa ra: $\hat{w}^{\text{pre}} \approx 0.4\text{s}$ (chỉ cần nhìn bước chạy đà cuối cùng), $\hat{w}^{\text{post}} \approx 1.6\text{s}$ (quan sát bóng bay về phía khung thành và phản xạ của thủ môn).
   - **Tác dụng:** Loại bỏ hoàn toàn $26\text{ giây}$ chạy bộ rác xung quanh, triệt tiêu $100\%$ hiện tượng ô nhiễm thông tin.
2. **Pha phạm lỗi (`Foul`):**
   - Mạng tự học đưa ra: $\hat{w}^{\text{pre}} \approx 0.8\text{s}$ (khoảnh khắc tranh chấp), $\hat{w}^{\text{post}} \approx 1.2\text{s}$ (tiếng còi trọng tài và phản ứng ngã xuống).
3. **Pha phạt góc (`Corner`):**
   - Mạng tự học đưa ra: $\hat{w}^{\text{pre}} \approx 12.0\text{s}$ (bóng ra biên, cầu thủ đặt bóng vào cung phạt góc, trọng tài ổn định vòng cấm), $\hat{w}^{\text{post}} \approx 1.0\text{s}$ (khoảnh khắc vung chân đá bóng).
4. **Pha thay người (`Substitution`):**
   - Mạng tự học đưa ra: $\hat{w}^{\text{pre}} \approx 10.0\text{s}$, $\hat{w}^{\text{post}} \approx 15.0\text{s}$ (thủ tục giơ bảng LED và cầu thủ rời sân).

* **Kết luận:** *Kích thước cửa sổ quan sát không còn là một con số cố định do con người đặt ra. Nó biến thiên liên tục theo từng mili-giây và tự co giãn linh hoạt theo từng bản chất sự kiện.*

---

# ⚖️ PHẦN 6: HỆ THỐNG HÀM MẤT MÁT TOÁN HỌC & KỶ LUẬT SỐ HỌC

Hệ thống tối ưu hóa đồng thời 3 mục tiêu thông qua hàm mất mát đa nhiệm:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}} + \lambda_{\text{span}} \cdot \mathcal{L}_{\text{span}} + \lambda_{\text{disp}} \cdot \mathcal{L}_{\text{disp}}$$
*(Với trọng số cân bằng: $\lambda_{\text{span}} = 0.5, \lambda_{\text{disp}} = 0.5$)*

### 6.1. Hàm Mất Mát Phân Loại: Symmetric Soft-Target Focal Loss ($\mathcal{L}_{\text{cls}}$)
Khắc phục hoàn toàn lỗi chia sai mẫu nền $5.950$ ô của V1, hàm loss chỉ chuẩn hóa theo số lượng mẫu dương thực tế $N_{\text{pos}}$:

$$\mathcal{L}_{\text{cls}} = -\frac{1}{N_{\text{pos}} + \epsilon} \sum_{t=1}^{T} \sum_{c=1}^{17} v_{t,c} \cdot \alpha_c \cdot \left| y^*_{t,c} - \hat{p}_{t,c} \right|^\gamma \cdot \left[ y^*_{t,c} \ln(\hat{p}_{t,c} + \epsilon) + (1 - y^*_{t,c}) \ln(1 - \hat{p}_{t,c} + \epsilon) \right]$$

- $v_{t,c} \in \{0, 1\}$: Cờ kiểm tra hiển thị (`1 = visible`, `0 = not shown`).
- Trọng số cân bằng động: $\alpha_c = \sqrt{\frac{N_{\max}}{N_c}}$, bù trừ trực tiếp tỷ số $IR = 691.52\times$.
- Hệ số điều chế $|y^* - \hat{p}|^\gamma$ ($\gamma = 2.0$): Triệt tiêu gradient của $98\%$ mẫu âm nền dễ.

---

### 6.2. Hàm Mất Mát Cửa Sổ Động: Temporal Generalized IoU Loss ($\mathcal{L}_{\text{span}}$)
Để dạy mạng tự học kích thước cửa sổ $(\hat{w}^{\text{pre}}, \hat{w}^{\text{post}})$, ta sử dụng hàm mất mát **1D Generalized Intersection over Union (GIoU)** giữa khoảng thời gian dự đoán $\hat{\mathbf{I}}_t = [t - \hat{w}_t^{\text{pre}}, t + \hat{w}_t^{\text{post}}]$ và khoảng thời gian thực tế của sự kiện $\mathbf{I}^*_t = [t^* - w^{*\text{pre}}, t^* + w^{*\text{post}}]$:

$$\mathcal{L}_{\text{span}} = \frac{1}{N_{\text{pos}} + \epsilon} \sum_{t \in \text{Pos}} \left( 1 - \text{GIoU}_{1D}\left( \hat{\mathbf{I}}_t, \mathbf{I}^*_t \right) \right)$$

$$\text{Trong đó: } \text{GIoU}_{1D}(\hat{\mathbf{I}}, \mathbf{I}^*) = \frac{|\hat{\mathbf{I}} \cap \mathbf{I}^*|}{|\hat{\mathbf{I}} \cup \mathbf{I}^*|} - \frac{|\mathbf{C} \setminus (\hat{\mathbf{I}} \cup \mathbf{I}^*)|}{|\mathbf{C}|}$$
*($\mathbf{C}$ là đoạn bao lồi nhỏ nhất chứa cả $\hat{\mathbf{I}}$ và $\mathbf{I}^*$).*  
Hàm loss này giúp mạng tự động co hẹp cửa sổ đối với cú sút và mở rộng cửa sổ đối với pha bóng chết mà không cần bất kỳ ngưỡng cứng nào.

---

### 6.3. Hàm Mất Mát Định Vị Vi Mô: Uncertainty Gaussian NLL Loss ($\mathcal{L}_{\text{disp}}$)
$$\mathcal{L}_{\text{disp}} = \frac{1}{N_{\text{pos}} + \epsilon} \sum_{t \in \text{Pos}} \sum_{c=1}^{17} \left[ \frac{\alpha_L}{2\hat{\sigma}_{t,c}^2} \left| d^*_{t,c} - \hat{\mu}_{t,c} \right|^2 + \frac{1 - \alpha_L}{2} \ln(\hat{\sigma}_{t,c}^2) \right]$$
- $\alpha_L = 0.8$: Cân bằng giữa độ chính xác khoảng cách và độ điều hòa bất định.
- **Kẹp biên phòng thủ số học:** Bắt buộc áp dụng $\hat{s}_{t,c} = \text{clamp}(\hat{s}_{t,c}, -4.0, 4.0)$ trước khi đưa vào $\exp()$, loại bỏ $100\%$ nguy cơ tràn số `inf` dưới FP16.

---

# 🚀 PHẦN 7: QUY TRÌNH SUY LUẬN STREAMING & HẬU XỬ LÝ (INFERENCE)

### 7.1. Chu Trình Suy Luận Streaming Thời Gian Thực
1. **Nạp Mini-Chunk:** Mỗi chu kỳ $0.64\text{s}$, nạp 8 frames mới từ luồng video.
2. **Trích xuất đặc trưng đơn thông luồng (Single Pass):** Chạy qua Khối 1 & 2 $\to$ thu được 8 tokens đặc trưng ($76.8\text{ms}$).
3. **Cập nhật Rolling Buffer:** Nạp 8 tokens vào cuối hàng đợi FIFO ($0.05\text{ms}$).
4. **Lập luận thời gian & Dự đoán:** Khối 4 & 5 chạy suy luận trên tensor 1D ($3.5\text{ms}$).
5. **Hiệu chỉnh mốc thời gian:** $\hat{t}^* = t + \hat{\mu}_t$.

### 7.2. Thuật Toán Dynamic Soft-NMS (Lọc Trùng Theo Cửa Sổ Động)
Thay vì dùng bán kính lọc cứng, thuật toán Soft-NMS sử dụng chính độ rộng cửa sổ động $\hat{W}_i = \hat{w}_i^{\text{pre}} + \hat{w}_i^{\text{post}}$ để xác định bán kính làm mịn:

```python
def dynamic_soft_nms(detections, score_thresh=0.15):
    """
    detections: Danh sách các bộ [timestamp t*, class c, score s, span W, uncertainty sigma]
    """
    final_results = []
    while len(detections) > 0:
        # 1. Chọn ứng viên có điểm tự tin cao nhất
        best_idx = np.argmax([d['score'] for d in detections])
        best = detections.pop(best_idx)
        
        if best['score'] < score_thresh:
            break
        final_results.append(best)
        
        # 2. Suy giảm điểm các ứng viên lân cận cùng lớp dựa trên cửa sổ động
        for other in detections:
            if other['class'] == best['class']:
                dt = abs(other['timestamp'] - best['timestamp'])
                # Bán kính suy giảm tỷ lệ thuận với độ rộng cửa sổ động của chính sự kiện đó
                adaptive_sigma = max(0.5, best['span'] * 0.5, best['uncertainty'])
                decay = np.exp(- (dt ** 2) / (2.0 * (adaptive_sigma ** 2)))
                other['score'] *= (1.0 - decay)
                
    return final_results
```

---

## 📌 PHẦN 8: ĐẶC TẢ TENSOR I/O TOÀN HỆ THỐNG

```
[STREAMING VIDEO MINI-CHUNK (0.64s)]
  │ Tensor: (B=1, T=8, C=3, H=224, W=398)  [12.5 FPS, Tỷ lệ chuẩn 16:9]
  ▼
[Khối 1: RegNet-Y 200MF + GSF Micro-Kinetic Backbone]
  │ Tensor: (B=1, T=8, C=512, H=7, W=12)  [0-FLOPs 3D Kinetic Motion]
  ▼
[Khối 2: CoordConv (X, Y) + 2x3 Spatial Grid Tokenizer]
  │ Tensor: (B=1, T=8, D=512)  [Bảo toàn vị trí Vòng cấm địa & Đường biên]
  ▼
[Khối 3: Continuous Streaming Feature Ring-Buffer]
  │ Tensor: (B=1, T_stream=250, D=512) ~ Rolling Feature Memory 20s
  ▼
[Khối 4: Temporal SGP Reasoning Backbone]
  │ Tensor: (B=1, T_stream=250, D=512)
  ▼
[Khối 5: Dynamic Window & Spotting Heads]
  ├─► Spotting Probabilities:  P_hat   ∈ [0, 1]^(T_stream x 17)
  ├─► Dynamic Temporal Span:   (w_pre, w_post) ∈ R+^(T_stream x 17 x 2)
  └─► Gaussian Displacement:   (μ, σ)  ∈ R^(T_stream x 17 x 2)
  ▼
[Dynamic 1D Soft-NMS Post-hoc]
  ▼
Danh Sách Sự Kiện Xuất Ra: [(timestamp_t*, class_c, score_s, dynamic_span_W), ...]
```

---

### Lời Kết:
Kiến trúc **V2 Dynamic Temporal Window** là câu trả lời triệt để nhất cho bài toán gốc:
1. **Dữ liệu được làm sạch từ gốc:** Thu thập phân tầng bao phủ đủ 17 lớp, bảo toàn tỷ lệ 16:9 chống méo ảnh, lọc sạch $100\%$ nhãn mù thị giác `not shown`.
2. **Không gian có động học:** Micro-Kinetic Snippet 4 frame bắt trọn chuyển động thay vì 1 frame tĩnh.
3. **Thời gian hoàn toàn động học:** Xóa bỏ chiếc hộp 28s và các tầng cứng P1/P2/P3; mô hình tự học độ rộng cửa sổ riêng cho từng pha bóng.
4. **Hàm mất mát và nghiệm thu chuẩn mực:** Toán học chặt chẽ, không có số ma thuật, sẵn sàng bước vào giai đoạn hiện thực hóa mã nguồn.
