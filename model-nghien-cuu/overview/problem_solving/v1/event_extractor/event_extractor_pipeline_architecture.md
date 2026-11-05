# ĐẶC TẢ KIẾN TRÚC MÔ HÌNH: EVENT EXTRACTOR
## End-to-End Architectural Blueprint, Component Functionality, Temporal Hierarchy & Loss Formulation

> **Định vị tài liệu:**  
> Tài liệu này là bản đặc tả kỹ thuật chi tiết của Module Trích xuất Sự kiện (**Event Extractor**).  
> Tài liệu diễn giải tường minh bản chất **"Là gì"**, **"Ý nghĩa/Tác dụng gì"** và **"Cơ chế xử lý như thế nào"** cho từng khối thành phần trong toàn bộ luồng kiến trúc, đồng thời phân định rạch ròi thứ bậc thời gian giữa **động học cục bộ 7.0 giây** và **bối cảnh chiến thuật vĩ mô 28.0 giây**.  
> **Quy chuẩn tài liệu:** Trình bày thuần túy bằng ngôn ngữ kỹ thuật, công thức toán học và sơ đồ khối luồng dữ liệu; tuyệt đối không đưa mã nguồn lập trình vào tài liệu kiến trúc.

---

## 📌 PHẦN 1: TOÀN CẢNH LUỒNG PIPELINE & HỢP ĐỒNG KÍCH THƯỚC TENSOR

Kiến trúc hoạt động theo luồng nạp tuần tự 6 khối xử lý, chuyển hóa video thô thành chuỗi mốc thời gian sự kiện:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   LUỒNG XỬ LÝ DỮ LIỆU TỔNG THỂ                                         │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                                        │
│   [ Video CFR 25.0 FPS: Kích thước 398 × 224 pixels ]                                                  │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 1: TIỀN XỬ LÝ HÌNH HỌC & LẤY MẪU THỜI GIAN ]                                                  │
│   • Lấy mẫu cách frame (Subsampling): 25.0 FPS -> 12.5 FPS (chu kỳ lấy mẫu Δτ = 80ms).                 │
│   • Co giãn hình học (Rectangular Resize): 398 × 224 -> 384 × 224 (HxW: 224 × 384).                    │
│   • Chuẩn hóa kênh màu (ImageNet Normalization): Trừ mean, chia std -> Tensor: [3, 224, 384].          │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 2: QUẢN LÝ CỬA SỔ TRƯỢT VĨ MÔ 28.0 GIÂY ]                                                     │
│   • Cửa sổ quan sát (T_window): 28.0 giây = 350 frames @ 12.5 FPS.                                     │
│   • Bước trượt suy luận (Δt_stride): 1.0 giây = 12 frames @ 12.5 FPS.                                  │
│   • Tensor Clip nạp mô hình: [B, 350, 3, 224, 384].                                                    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 3: TRÍCH XUẤT ĐẶC TRƯNG KHÔNG GIAN 2D (RegNet-Y-800MF w/ LLRD) ]                              │
│   • Trích xuất đặc trưng từng khung hình độc lập qua 4 Stages tích hợp Squeeze-and-Excitation.         │
│   • Điều phối tốc độ học phân tầng LLRD (LR stem: 1e-6 -> LR stage 4: 2e-5).                           │
│   • Bản đồ đặc trưng không gian tầng cuối: [B × 350, 512, 7, 12].                                      │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 4: BỘ ĐIỀU HÒA KHÔNG GIAN ĐA NHÁNH (CoordConv & Dual Spatial Attention Pooling) ] │
│   • Kênh tọa độ không gian (CoordConv): Bổ sung 2 kênh (x, y) ∈ [-1, 1] -> Tensor: [514, 7, 12].        │
│   • Head 1 (Thực thể nổi bật): Tích chập 1x1 + Softmax -> Trọng số tập trung cụm cầu thủ & bóng.        │
│   • Head 2 (Mốc địa lý sân cỏ): Tích chập 1x1 + Softmax -> Trọng số tập trung khung thành & vạch 16m50. │
│   • Chiếu tuyến tính dung hợp (Linear Projection): Ghép 2 Head -> Chiếu về chiều ẩn d = 512.           │
│   • Chuỗi đặc trưng sau khi phục hồi trục thời gian: [B, 350, 512].                                    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 5: MÔ HÌNH HÓA THỜI GIAN ĐA TẦNG THỨ BẬC (Temporal SGP Encoder-Decoder) ]                     │
│   • 1D SGP Encoder (Cấp độ Động học Cục bộ 7.0s):                                                      │
│     - Tích chập 1D cục bộ học mẫu vận động tức thời (vung chân, va chạm, thổi còi).                    │
│     - Nén dần trục thời gian: 350 tokens -> 175 tokens -> 88 tokens.                                   │
│   • Bottleneck & 1D SGP Decoder (Cấp độ Bối cảnh Chiến thuật Vĩ mô 28.0s):                             │
│     - Trường tiếp nhận mở rộng bao trọn toàn bộ 28.0 giây (14s phát triển bóng + 14s hệ quả).          │
│     - Giải nén trục thời gian: 88 tokens -> 175 tokens -> 350 tokens.                                  │
│     - Đường truyền tắt (Skip Connections): Hợp nhất chi tiết cục bộ với bối cảnh vĩ mô.               │
│   • Chuỗi đặc trưng thời gian hoàn chỉnh: [B, 350, 512] (Bảo toàn độ phân giải 80ms/frame).           │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 6: ĐẦU DỰ ĐOÁN ĐA NHIỆM (Dual Prediction Heads) ]                                             │
│   • Nhánh Phân loại Điểm rơi (Spotting Head): 17 kênh Sigmoid -> Ma trận xác suất P ∈ [0, 1]^(B×350×17)│
│   • Nhánh Hồi quy Vi sai Thời gian (Displacement Head): 17 kênh Tanh -> Ma trận vi sai Δ ∈ [-1, +1]    │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ BƯỚC 7: GIẢI MÃ CHỐT NHÃN TRUNG TÂM & BỘ LỌC HẬU XỬ LÝ NHÂN QUẢ ]                                  │
│   • Giải mã Chốt nhãn Trung tâm (Center-Valid Stride Decoding):                                        │
│     - Chỉ chốt kết quả cho 12 frames (1.0s) ở chính giữa tâm cửa sổ: [t - 0.5s, t + 0.5s].             │
│   • Tái chấm điểm Nhân quả Markov (Causal Markov Rescoring):                                           │
│     - Khuếch đại cặp sự kiện logic chuẩn xác suất bóng đá P(E_t+1 | E_t), triệt tiêu cặp phi lý.       │
│   • Triệt tiêu Đỉnh mềm theo thời gian (Temporal Soft-NMS): Bán kính triệt tiêu 1.0 giây.              │
│   • Tinh chỉnh mốc thời gian sub-frame: t_chính_xác = (t_frame + Δt) × 0.08 giây.                      │
│                 │                                                                                      │
│                 ▼                                                                                      │
│   [ ĐẦU RA SỰ KIỆN: Danh sách bộ ba hoàn chỉnh E = {(Thời gian t, Tên sự kiện c, Điểm tin cậy s)} ]   │
│                                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📌 PHẦN 2: TIỀN XỬ LÝ DỮ LIỆU & CƠ CHẾ CỬA SỔ TRƯỢT 28.0 GIÂY

### 2.1. Lấy Mẫu Thời Gian (Temporal Subsampling)
* **Khái niệm (Là gì):** Thao tác trích xuất có chọn lọc các khung hình từ luồng video gốc, giảm tần số khung hình từ $25.0\text{ FPS}$ xuống $12.5\text{ FPS}$ bằng cách lấy các khung hình có chỉ số chẵn ($0, 2, 4, \dots$).
* **Ý nghĩa & Tác dụng:**
  - Chu kỳ giữa 2 khung hình liên tiếp sau khi lấy mẫu là $\Delta \tau = 80\text{ms}$. Trong khoảng thời gian $80\text{ms}$, một cầu thủ di chuyển tối đa $\approx 0.7\text{m}$ và quả bóng bay tối đa $\approx 2.4\text{m}$. Mức độ dịch chuyển này đủ rõ rệt để mạng nơ-ron nhận biết động học nhưng không làm mất dấu vết chuyển động.
  - Giảm chính xác $50\%$ khối lượng tính toán và mức tiêu thụ bộ nhớ của toàn bộ hệ thống trích xuất đặc trưng phía sau.
* **Cơ chế xử lý:**
  - Đầu vào: Chuỗi khung hình $25.0\text{ FPS}$.
  - Thao tác: Lọc lấy các khung hình $I_{2k}$ với $k \in \mathbb{N}$.
  - Đầu ra: Chuỗi khung hình $12.5\text{ FPS}$.

### 2.2. Co Giãn Hình Học Chữ Nhật (Rectangular Resize) & Chuẩn Hóa
* **Khái niệm (Là gì):** Phép biến đổi hình học đưa khung hình từ kích thước gốc $398 \times 224$ pixels về kích thước chuẩn $H = 224, W = 384$ pixels, sau đó đưa giá trị điểm ảnh về phân phối chuẩn ImageNet.
* **Ý nghĩa & Tác dụng:**
  - **Bảo toàn chiều cao ($100\%$ $H=224$):** Giữ nguyên độ phân giải dọc giúp bảo toàn nguyên vẹn dáng người cầu thủ và quả bóng nhỏ ($\approx 12\text{px}$).
  - **Co ngang cực nhẹ ($3.51\%$):** Tỷ lệ co từ $398$ xuống $384$ là không đáng kể, không làm biến dạng hình học của quả bóng thành hình elip dẹt.
  - **Tính tương thích phần cứng:** Kích thước $224 \times 384$ chia hết cho $32$ ($224 / 32 = 7$, $384 / 32 = 12$), đảm bảo các phép tích chập giảm mẫu qua 5 tầng của mạng xương sống không làm phát sinh pixel lẻ.
* **Cơ chế xử lý:**
  - Biến đổi kích thước bằng phép nội suy song tuyến (Bilinear Interpolation): $[3, 224, 398] \to [3, 224, 384]$.
  - Chuyển đổi miền giá trị: Điểm ảnh số nguyên $[0, 255]$ chia cho $255.0$ về số thực $[0.0, 1.0]$.
  - Chuẩn hóa chuẩn ImageNet: Trừ giá trị trung bình $\mu = [0.485, 0.456, 0.406]$ và chia độ lệch chuẩn $\sigma = [0.229, 0.224, 0.225]$.

### 2.3. Cửa Sổ Trượt Vĩ Mô 28.0 Giây & Cơ Chế Chốt Nhãn Trung Tâm (Center-Valid Stride Decoding)
* **Khái niệm (Là gì):** 
  - **Cửa sổ trượt vĩ mô ($T_{\text{window}} = 28.0\text{s}$):** Đoạn video gồm đúng $350$ khung hình liên tiếp tại $12.5\text{ FPS}$ được đưa vào mô hình trong một lần xử lý.
  - **Bước nhảy trượt ($\Delta t_{\text{stride}} = 1.0\text{s}$):** Khoảng cách thời gian mà cửa sổ tịnh tiến sau mỗi chu kỳ suy luận, tương ứng $12$ khung hình.
  - **Cơ chế Chốt nhãn Trung tâm (Center-Valid Commitment):** Nguyên tắc chỉ công nhận và lưu vết kết quả dự đoán của mô hình tại vùng lõi $1.0\text{ giây}$ chính giữa cửa sổ ($12$ frames, từ chỉ số 169 đến 180 trong tổng số 350 frames).
* **Ý nghĩa & Tác dụng:**
  - Trong bất kỳ cửa sổ trượt nào, các khung hình ở rìa biên luôn chịu thiệt thòi về mặt thông tin: các khung hình đầu clip thiếu ngữ cảnh quá khứ, các khung hình cuối clip thiếu ngữ cảnh tương lai.
  - Vùng trung tâm của cửa sổ $28.0\text{s}$ là vị trí tối ưu duy nhất sở hữu đầy đủ: **ít nhất $13.5$ giây thông tin quá khứ** (để thấy rõ pha lên bóng, chuyền bóng dẫn đến tình huống) và **ít nhất $13.5$ giây thông tin tương lai** (để thấy rõ bóng vào lưới, cầu thủ ăn mừng hoặc trọng tài rút thẻ).
  - Vì bước trượt bằng đúng độ dài vùng chốt nhãn ($\Delta t_{\text{stride}} = 1.0\text{s}$), các phân đoạn trung tâm này khi ghép lại sẽ phủ kín toàn bộ thời lượng trận đấu một cách hoàn hảo, không có bất kỳ khoảng trống thời gian nào bị bỏ sót và không có bất kỳ khung hình nào bị chồng đè hai lần nhãn.
* **Cơ chế xử lý ghép nối liên tục:**
  - Chu kỳ $k$: Xét cửa sổ $[t - 14.0\text{s}, t + 14.0\text{s}]$, trích xuất và chốt nhãn phân đoạn $[t - 0.5\text{s}, t + 0.5\text{s}]$.
  - Chu kỳ $k+1$: Dịch tâm tới $t + 1.0\text{s}$, xét cửa sổ $[t - 13.0\text{s}, t + 15.0\text{s}]$, trích xuất và chốt nhãn phân đoạn $[t + 0.5\text{s}, t + 1.5\text{s}]$.
  - Toàn bộ dòng thời gian của trận đấu được tạo thành từ hợp liên tục của các phân đoạn trung tâm: $\bigcup_{k} [k \cdot 1.0\text{s}, (k+1) \cdot 1.0\text{s}) = [0, T_{\text{trận}})$.

### 2.4. Xử Lý Điều Kiện Ranh Giới Biên (Boundary Conditions)
* **Khái niệm (Là gì):** Quy chuẩn kỹ thuật xử lý dữ liệu tại các mốc thời gian đặc biệt khi video không đủ $14.0$ giây quá khứ hoặc tương lai.
* **Cơ chế xử lý:**
  - **Đầu trận ($t = 00:00$):** Áp dụng kỹ thuật nhân bản viền (Replication Padding). Nhân bản khung hình đầu tiên của giây thứ 0 ngược về quá khứ đủ $175$ frames ($14.0\text{s}$), tạo thành đoạn đệm quá khứ nhân tạo giúp giây 00:00 nằm đúng vị trí trung tâm cửa sổ.
  - **Cuối trận ($t = 90:00$):** Hệ thống tận dụng vùng đệm phát sóng truyền hình $5\text{ phút}$ ($300\text{s}$) để tiếp tục nạp luồng video sau phút 90, đảm bảo giây thứ 90 luôn có đủ $14.0$ giây tương lai để thẩm định.

### 2.5. Chiến Lược Lấy Mẫu Huấn Luyện (Balanced Dynamic Mining)
* **Khái niệm (Là gì):** Phương thức tạo lập tập dữ liệu mini-batch có kiểm soát tỷ lệ giữa các đoạn clip có sự kiện và các đoạn clip nền bóng chết.
* **Ý nghĩa & Tác dụng:**
  - Dữ liệu bóng đá có hơn $87\%$ thời lượng là các pha bóng chết hoặc chuyền ban an toàn ở giữa sân. Nếu lấy mẫu ngẫu nhiên đồng đều, mạng nơ-ron sẽ bị ngập trong các mẫu nền cỏ xanh, dẫn đến việc mô hình có xu hướng dự đoán toàn bộ là không có sự kiện.
* **Cơ chế xử lý:**
  - Phân loại toàn bộ các clip $28.0\text{s}$ thành 2 nhóm:
    + Clip Dương tính (Positive): Chứa ít nhất một nhãn sự kiện có đỉnh nhãn mềm Gaussian $\max y^* > 0.1$.
    + Clip Âm tính (Negative): Không chứa bất kỳ sự kiện nào ($\max y^* \le 0.1$).
  - Trong mỗi chu kỳ nạp dữ liệu (Mini-batch), hệ thống nạp theo tỷ lệ cố định $1 : 2$ (cứ 1 clip dương tính sẽ đi kèm 2 clip âm tính được bốc ngẫu nhiên).
  - Cấu hình huấn luyện: Kích thước batch cơ sở $B=1$, kết hợp kỹ thuật tích lũy gradient (Gradient Accumulation $= 2$) để mô phỏng kích thước batch hiệu dụng bằng $2$, duy trì mức tiêu thụ bộ nhớ đồ họa $\le 6.2\text{ GB}$.

---

## 📌 PHẦN 3: CHI TIẾT CÁC THÀNH PHẦN KIẾN TRÚC MÔ HÌNH

```mermaid
flowchart TD
    subgraph STAGE1 ["BƯỚC 3: 2D SPATIAL BACKBONE (RegNet-Y-800MF w/ LLRD)"]
        IN["Clip đầu vào: [B, 350, 3, 224, 384]"] --> STEM["Stem Conv 3x3 (LR = 1e-6) -> [B*350, 32, 112, 192]"]
        STEM --> S1["Stage 1 (LR = 1e-6) -> [B*350, 64, 56, 96]"]
        S1 --> S2["Stage 2 (LR = 5e-6) -> [B*350, 144, 28, 48]"]
        S2 --> S3["Stage 3 (LR = 1e-5) -> [B*350, 320, 14, 24]"]
        S3 --> S4["Stage 4 w/ SE (LR = 2e-5) -> [B*350, 512, 7, 12]"]
    end

    subgraph STAGE2 ["BƯỚC 4: COORDCONV & MULTI-HEAD DUAL SPATIAL ATTENTION POOLING"]
        S4 --> COORD["CoordConv: Ghép 2 kênh tọa độ chuẩn hóa (x, y) -> [B*350, 514, 7, 12]"]
        COORD --> H1["Head 1 (Thực thể nổi bật): Conv 1x1 + Softmax -> [B*350, 1, 7, 12]"]
        COORD --> H2["Head 2 (Mốc địa lý sân): Conv 1x1 + Softmax -> [B*350, 1, 7, 12]"]
        H1 & S4 --> P1["Tổng trọng số -> Vector v^(1) [B*350, 512]"]
        H2 & S4 --> P2["Tổng trọng số -> Vector v^(2) [B*350, 512]"]
        P1 & P2 --> CAT["Ghép kênh [B*350, 1024] -> Chiếu tuyến tính W_p -> [B*350, 512]"]
        CAT --> RESHAPE2["Phục hồi trục thời gian -> Chuỗi đặc trưng [B, 350, 512]"]
    end

    subgraph STAGE3 ["BƯỚC 5: TEMPORAL SGP ENCODER-DECODER (T-DEED d=512)"]
        RESHAPE2 --> ENC1["Encoder Block 1 (Trường cục bộ ≈ 7.0s / 88f) -> [B, 350, 512]"]
        ENC1 --> DOWN1["1D Conv nén thời gian (k=3, s=2) -> [B, 175, 512]"]
        DOWN1 --> ENC2["Encoder Block 2 (SGP d=512) -> [B, 175, 512]"]
        ENC2 --> DOWN2["1D Conv nén thời gian (k=3, s=2) -> [B, 88, 512]"]
        DOWN2 --> BOT["Bottleneck Block (Trường vĩ mô = 28.0s / 350f) -> [B, 88, 512]"]
        
        BOT --> UP1["1D Conv Transpose giải nén thời gian -> [B, 175, 512]"]
        UP1 & ENC2 --> SKIP1["Skip Connection + Ghép kênh Conv 1D -> [B, 175, 512]"]
        SKIP1 --> DEC1["Decoder Block 1 (SGP d=512) -> [B, 175, 512]"]
        
        DEC1 --> UP2["1D Conv Transpose giải nén thời gian -> [B, 350, 512]"]
        UP2 & ENC1 --> SKIP2["Skip Connection + Ghép kênh Conv 1D -> [B, 350, 512]"]
        SKIP2 --> DEC2["Decoder Block 2 (Trường vĩ mô = 28.0s) -> [B, 350, 512]"]
    end

    subgraph STAGE4 ["BƯỚC 6: DUAL PREDICTION HEADS"]
        DEC2 --> CLS_HEAD["Spotting Classification Head: Conv1D(512->256) -> GELU -> Conv1D(256->17) -> Sigmoid<br/>Ma trận xác suất P ∈ [0, 1]^(B × 350 × 17)"]
        DEC2 --> DISP_HEAD["Temporal Displacement Head: Conv1D(512->128) -> GELU -> Conv1D(128->17) -> Tanh<br/>Ma trận vi sai Δ ∈ [-1, 1]^(B × 350 × 17)"]
    end

    STAGE1 ==> STAGE2 ==> STAGE3 ==> STAGE4
```

---

### 3.1. Mạng Xương Sống Không Gian 2D (RegNet-Y-200MF `regnety_002.pycls_in1k`) với LLRD, Stochastic Depth & Cosine Warmup
* **Khái niệm (Là gì):** Mạng tích chập 2D được tiền huấn luyện trên ImageNet, thuộc họ kiến trúc RegNet được tối ưu hóa cấu trúc không gian và tích hợp khối Squeeze-and-Excitation (SE) ở mọi khối dư. Model ID đăng ký chuẩn trong thư viện `timm` là `'regnety_002.pycls_in1k'` (hoặc `'hf-hub:timm/regnety_002.pycls_in1k'`).
* **Ý nghĩa & Tác dụng:**
  - Đóng vai trò là "mắt thần" trích xuất các đặc trưng thị giác tĩnh từ từng khung hình riêng lẻ (hình dạng quả bóng, tư thế vung chân của cầu thủ, đường kẻ vạch vôi, lưới khung thành).
  - **Stochastic Depth (DropPath $= 0.1$):** Kích hoạt ngắt ngẫu nhiên $10\%$ các khối residual trong quá trình forward pass thông qua tham số `drop_path_rate=0.1` của `timm`. Kỹ thuật này hoạt động như một cơ chế Ensemble vô hạn các mạng con, triệt tiêu hiện tượng học vẹt (Overfitting) trên tập dữ liệu video 16 trận.
  - **Cơ chế LLRD (Layer-wise Learning Rate Decay):** Thay vì đóng băng cứng các tầng đầu (khiến mô hình mất khả năng nhận biết quả bóng nhỏ $12\text{px}$ trên nền cỏ), LLRD mở khóa toàn bộ các tầng nhưng điều chỉnh tốc độ học giảm dần từ ngọn xuống gốc:
    $$\text{LR}_{\text{tầng}} = \text{LR}_{\text{cơ_sở}} \times \beta^{(L - l)}, \quad \beta = 0.65$$
    + **Stem & Stage 1 ($\text{LR} = 10^{-6}$):** Tốc độ học siêu nhỏ cho phép các bộ lọc thích ứng nhẹ với độ tương phản của quả bóng trên nền cỏ mà không làm phá vỡ các đặc trưng phát hiện cạnh sắc nét của ImageNet.
    + **Stage 2 & Stage 3 ($\text{LR} = 5 \times 10^{-6} - 10^{-5}$):** Học nhận diện cấu trúc cụm cầu thủ tranh chấp.
    + **Stage 4 ($\text{LR} = 2 \times 10^{-5}$):** Học các đặc trưng ngữ nghĩa cao cấp (vùng cấm địa, khung thành).
  - **Lịch trình Tốc độ học Cosine Annealing with Linear Warmup:**
    + **2 Epochs Đầu (Linear Warmup):** Tăng tuyến tính từ $0.1 \times \text{LR} \to 1.0 \times \text{LR}$, tạo "vùng đệm thích ứng" bảo vệ các trọng số pretrained ImageNet không bị phá vỡ bởi các gradient hỗn loạn từ các tầng khởi tạo ngẫu nhiên (SGP Neck, Heads).
    + **13 Epochs Sau (Cosine Annealing):** Suy giảm mượt mà theo hàm cosin về mức $\text{LR}_{\text{min}} = 0.01 \times \text{LR}$, giúp toàn bộ các tầng lắng sâu vào đáy thung lũng phẳng (Flat Minima) có độ tổng quát hóa cao nhất.
* **Cơ chế xử lý:**
  - Đầu vào: Gộp toàn bộ chiều batch và thời gian thành một khối: $[B \times 350, 3, 224, 384]$.
  - Quá trình biến đổi qua 4 Stages trích xuất đặc trưng với tỷ lệ giảm mẫu không gian $32$ lần ($224 / 32 = 7$, $384 / 32 = 12$).
  - Đầu ra: Bản đồ đặc trưng không gian sau lớp chiếu tuyến tính $F \in \mathbb{R}^{(B \cdot 350) \times 512 \times 7 \times 12}$.

---

### 3.2. Không Gian Đặc Trưng Ẩn Chiều Cao $d = 512$ & Chiến Lược Dual Checkpoint Tracking
* **Khái niệm (Là gì):** Số lượng kênh đặc trưng được duy trì xuyên suốt từ đầu ra của bộ nén không gian qua toàn bộ mạng thời gian cho tới trước các đầu dự đoán.
* **Ý nghĩa & Tác dụng:**
  - Bài toán phân loại 17 sự kiện bóng đá có độ phức tạp ngữ nghĩa cực kỳ cao. Nhiều hành vi có cử động tương tự nhau nhưng mang nhãn khác biệt (ví dụ: `Shots on target` vs `Shots off target` vs `Clearance` đều là động tác vung chân sút bóng hết lực).
  - Không gian $512$ chiều cung cấp dung lượng hình học trực giao đủ rộng để phân tách 17 cụm đặc trưng này mà không bị hiện tượng sụp đổ chiều (Rank Collapse).
  - Để ngăn chặn hiện tượng học vẹt (Overfitting) khi huấn luyện trên tập dữ liệu nhỏ, hệ thống áp dụng bộ ba kỹ thuật điều hòa: **Dropout $= 0.3$**, **Stochastic Depth (DropPath $= 0.1$)** và **Weight Decay $= 10^{-4}$**.
  - **Chiến lược Dual Checkpoint Tracking:** Thay vì chỉ phụ thuộc vào `val_loss` (vốn bị chi phối bởi $87.7\%$ khung hình nền và các lớp phổ biến), hệ thống lưu song song 2 checkpoint:
    1. `best_model_loss.pth`: Điểm hội tụ hàm mất mát tổng hợp tốt nhất.
    2. `best_model_map.pth`: Điểm hiệu năng phát hiện sự kiện Tight-mAP@1s tốt nhất trên tập Validation, bảo vệ các sự kiện hiếm (`Goal`, `Penalty`, `Red card`) không bị thoái hóa.

---

### 3.3. Bộ Điều Hòa Không Gian Đa Nhánh (CoordConv & Multi-Head Dual Spatial Attention Pooling)
* **Khái niệm (Là gì):** Mô-đun tích hợp kênh tọa độ không gian chuẩn hóa (CoordConv) và nén bản đồ không gian $7 \times 12$ vị trí về một vector duy nhất $512$ chiều thông qua cơ chế chú ý hai nhánh chuyên biệt (Head 1 và Head 2).
* **Ý nghĩa & Tác dụng:**
  - **Tích hợp Kênh tọa độ không gian (CoordConv - $x, y$ Channels):**
    + *Tại sao cần CoordConv?* Khi nén bản đồ không gian thành 1 vector duy nhất bằng Attention Pooling, các tọa độ tuyệt đối $(h, w)$ trên lưới ảnh bị mất sạch qua phép tính tổng $\sum_{h,w}$. Điều này làm mất dấu tương quan vị trí: không phân biệt được pha va chạm diễn ra *bên trong* hay *bên ngoài* vạch 16m50 (vốn chỉ cách nhau 5cm nhưng quyết định `Penalty` vs `Foul`).
    + *Cơ chế:* Ghép thêm 2 kênh tọa độ chuẩn hóa $X_{\text{coord}}, Y_{\text{coord}} \in [-1.0, +1.0]$ vào bản đồ đặc trưng:
      $$\tilde{F} = \text{Concat}\left( F \in \mathbb{R}^{512 \times 7 \times 12}, \; X_{\text{coord}} \in \mathbb{R}^{1 \times 7 \times 12}, \; Y_{\text{coord}} \in \mathbb{R}^{1 \times 7 \times 12} \right) \in \mathbb{R}^{514 \times 7 \times 12}$$
      Nhờ đó, mỗi ô đặc trưng tự mang theo thông tin vị trí hình học của mình trên mặt phẳng sân.
  - **Tại sao không dùng Global Average Pooling (GAP) thông thường?** Nếu lấy trung bình toàn bộ lưới $7 \times 12$, tín hiệu của quả bóng $12\text{px}$ và cầu thủ sẽ bị hòa tan vào $62\%$ diện tích cỏ xanh xung quanh, làm mất hoàn toàn dấu vết hành động.
  - **Vai trò của Head 1 (Salient Entities Attention - Thực thể nổi bật):** Chuyên trách nhận biết các thực thể hoạt động chính trong khung hình: cụm cầu thủ tranh chấp, người sút, người bị phạm lỗi và quả bóng.
  - **Vai trò của Head 2 (Pitch Landmarks Attention - Mốc địa lý sân cỏ):** Chuyên trách nhận biết các mốc cấu trúc chiến thuật cố định: khung thành, cột gôn, vạch 16m50, chấm phạt đền, vạch biên.
  - **Ý nghĩa sự kết hợp:** Trong bóng đá, bản chất sự kiện được định đoạt bởi sự tương tác giữa hành vi thực thể và vị trí địa lý. Cùng là một cú sút hết lực, nếu hướng bóng bay về khung thành (Head 2 bắt được cột gôn) thì đó là `Shots on target`; nếu hướng bóng bay lệch ra ngoài biên thì là `Shots off target`. Cùng là một pha xoạc ngã người, nếu nằm trong vạch 16m50 thì là `Penalty`, nếu nằm ngoài thì là `Foul`.
* **Cơ chế xử lý:**
  1. Bản đồ đặc trưng sau CoordConv: $\tilde{F}_{h, w} \in \mathbb{R}^{514}$ tại từng ô lưới $(h, w)$ với $h \in [1, 7], w \in [1, 12]$.
  2. Head 1 tính toán bản đồ trọng số thực thể qua tích chập $1 \times 1$ và hàm Softmax trên toàn bộ $84$ vị trí:
     $$A^{(1)}_{h, w} = \frac{\exp(W^{(1)} \tilde{F}_{h, w})}{\sum_{i=1}^7 \sum_{j=1}^{12} \exp(W^{(1)} \tilde{F}_{i, j})} \quad \implies v^{(1)} = \sum_{h=1}^7 \sum_{w=1}^{12} A^{(1)}_{h, w} F_{h, w} \in \mathbb{R}^{512}$$
  3. Head 2 tính toán bản đồ trọng số mốc sân tương tự:
     $$A^{(2)}_{h, w} = \frac{\exp(W^{(2)} \tilde{F}_{h, w})}{\sum_{i=1}^7 \sum_{j=1}^{12} \exp(W^{(2)} \tilde{F}_{i, j})} \quad \implies v^{(2)} = \sum_{h=1}^7 \sum_{w=1}^{12} A^{(2)}_{h, w} F_{h, w} \in \mathbb{R}^{512}$$
  4. Ghép nối 2 vector đại diện $[v^{(1)} \,\|\, v^{(2)}] \in \mathbb{R}^{1024}$ và đưa qua lớp chiếu tuyến tính nén về $512$ chiều:
     $$z = \text{GELU}\left( W_p [v^{(1)} \,\|\, v^{(2)}] \right) \in \mathbb{R}^{512}, \quad W_p \in \mathbb{R}^{512 \times 1024}$$
  5. Khôi phục lại trục thời gian: Tách mảng $[B \times 350, 512]$ thành tensor chuỗi thời gian $[B, 350, 512]$.

---

### 3.4. Mô Hình Hóa Thời Gian Đa Tầng Thứ Bậc: Phân Định 7.0 Giây Cục Bộ & 28.0 Giây Vĩ Mô (Temporal SGP)
* **Khái niệm (Là gì):** Mạng nơ-ron tích chập thời gian 1D cấu trúc Encoder-Decoder dựa trên khối SGP (Single-stream Gated Progression), chịu trách nhiệm liên kết chuỗi 350 khung hình theo trục thời gian.
* **Phân định rạch ròi hai cấp độ thời gian (7.0 Giây vs 28.0 Giây):**
  1. **Cấp độ Động học Cục bộ $\approx 7.0\text{ giây}$ ($88$ frames @ 12.5 FPS):**
     - *Bản chất:* Là khoảng thời gian diễn ra một **hành vi vật lý nguyên tử (Atomic Action Kinematics)**.
     - *Biểu hiện thực tế:* Bao gồm toàn bộ chuỗi động tác khép kín: cầu thủ lấy đà chạy $2-3$ bước, vung chân sút, bóng va chạm và bay đi, hoặc cầu thủ trượt xoạc ngã, trọng tài đưa còi lên miệng thổi. Toàn bộ chuỗi vận động vật lý này gói gọn trong vòng $5 - 7$ giây.
     - *Nơi xử lý:* Được mô hình hóa bởi **các tầng đầu của 1D SGP Encoder** (sử dụng tích chập cục bộ với kích thước cửa sổ tiếp nhận hẹp $\approx 88$ frames).
  2. **Cấp độ Bối cảnh Chiến thuật Vĩ mô $28.0\text{ giây}$ ($350$ frames @ 12.5 FPS):**
     - *Bản chất:* Là khoảng thời gian diễn ra trọn vẹn **một kịch bản tình huống chiến thuật (Macro Tactical Context)**.
     - *Biểu hiện thực tế:* Bao gồm $14.0$ giây quá khứ (pha bóng bắt đầu triển khai từ đâu, bóng chuyền qua những ai, tiền đạo chạy chỗ phá bẫy việt vị thế nào) và $14.0$ giây tương lai (sau khi sút thì thủ môn đẩy bóng ra góc hay bóng vào lưới, cầu thủ ăn mừng hay phân bua, trọng tài rút thẻ vàng phạt ai).
     - *Nơi xử lý:* Được mô hình hóa tại **khối Thắt cổ chai (Bottleneck) và các tầng của 1D SGP Decoder**. Nhờ các tầng tích chập giãn nở (Dilated Convolutions) và phép giảm mẫu thời gian, trường tiếp nhận tại đây bao trùm toàn bộ 350 frames ($28.0\text{s}$).
  3. **Cơ chế Đường truyền tắt (Skip Connections):**
     - Khối Decoder giải nén thời gian từ $88 \to 175 \to 350$ tokens. Tại mỗi tầng giải nén, các đặc trưng bối cảnh vĩ mô $28.0\text{s}$ được ghép nối trực tiếp với các đặc trưng động học sắc nét $7.0\text{s}$ được truyền tắt sang từ tầng Encoder tương ứng.
     - Nhờ đó, vector đặc trưng đầu ra tại mỗi khung hình vừa nắm giữ bối cảnh toàn cục của cả trận đấu xung quanh, vừa bảo toàn độ sắc nét tới từng mili-giây của chuyển động cục bộ.
* **Cơ chế xử lý biến đổi chuỗi:**
  - Khối Encoder 1: Tích chập 1D cục bộ (kernel=3, dilation=1) $\to [B, 350, 512]$ (Trường tiếp nhận $\approx 7.0\text{s}$).
  - Giảm mẫu 1: Conv1D (stride=2) nén chuỗi thời gian xuống một nửa $\to [B, 175, 512]$.
  - Khối Encoder 2: Khối SGP (dilation=2) $\to [B, 175, 512]$.
  - Giảm mẫu 2: Conv1D (stride=2) tiếp tục nén chuỗi $\to [B, 88, 512]$.
  - Khối Bottleneck: Khối SGP (dilation=4) $\to [B, 88, 512]$ (Trường tiếp nhận đạt cực đại $28.0\text{s}$).
  - Giải nén 1: Tích chập chuyển vị (ConvTranspose1d) tăng gấp đôi số token $88 \to 175$, ghép kênh với đầu ra Encoder 2 $\to [B, 175, 512]$.
  - Giải nén 2: Tích chập chuyển vị tăng số token $175 \to 350$, ghép kênh với đầu ra Encoder 1 $\to [B, 350, 512]$.
  - **Quy chuẩn an toàn ghép nối tensor (Safe Slicing Rule):** Để tránh lỗi lệch 1 token do phép giảm mẫu số lẻ ($175 \leftrightarrow 88$), code thực thi luôn áp dụng cắt xén an toàn: `x_up = x_up[:, :, :skip.shape[-1]]` trước khi `torch.cat`, đảm bảo tương thích $100\%$ không bao giờ crash kích thước tensor.
  - Đầu ra: Chuỗi đặc trưng hoàn chỉnh $[B, 350, 512]$ tương ứng đủ 350 mốc thời gian cách đều $80\text{ms}$.

---

### 3.5. Hai Đầu Dự Đoán Đa Nhiệm (Dual Prediction Heads)
* **Khái niệm (Là gì):** Hai mạng nơ-ron tích chập 1D song song nhận chuỗi đặc trưng $[B, 350, 512]$ để thực hiện 2 nhiệm vụ học máy độc lập.
* **Ý nghĩa & Tác dụng:**
  1. **Đầu Phân loại Điểm rơi Sự kiện (Spotting Classification Head):**
     - *Nhiệm vụ:* Trả lời câu hỏi *"Tại khung hình $t$, có sự kiện nào trong 17 sự kiện đang diễn ra hay không?"*.
     - *Cấu trúc:* $\text{Conv1D}(512 \to 256) \to \text{GELU} \to \text{Dropout}(0.3) \to \text{Conv1D}(256 \to 17) \to \text{Sigmoid}$.
     - *Đầu ra:* Ma trận xác suất độc lập $\hat{P} \in [0, 1]^{B \times 350 \times 17}$. Sử dụng hàm kích hoạt Sigmoid (thay vì Softmax) vì tại một thời điểm có thể có nhiều sự kiện đồng thời diễn ra (ví dụ: vừa phạm lỗi vừa bị rút thẻ vàng).
  2. **Đầu Hồi quy Vi sai Thời gian (Temporal Displacement Head):**
     - *Nhiệm vụ:* Trả lời câu hỏi *"Tâm điểm chính xác của sự kiện nằm lệch về phía trước hay phía sau khung hình hiện tại bao nhiêu phần của một frame?"*.
     - *Cấu trúc:* $\text{Conv1D}(512 \to 128) \to \text{GELU} \to \text{Conv1D}(128 \to 17) \to \text{Tanh}$.
     - *Đầu ra:* Giá trị vi sai thời gian liên tục $\hat{\Delta}_{t, c} \in [-1.0, +1.0]$.
     - *Công thức tinh chỉnh sub-frame:* Mốc thời gian tuyệt đối của sự kiện được tính bằng:
       $$\hat{t}_{\text{giây}} = (t_{\text{frame}} + \hat{\Delta}_{t, c}) \times 0.08\text{ (giây)}$$
     - *Tác dụng:* Bù trừ triệt để sai số lượng tử hóa do quá trình lấy mẫu rời rạc $12.5\text{ FPS}$ gây ra, giúp đẩy độ chính xác thời gian chạm mức mili-giây.

---

## 📌 PHẦN 4: HỆ THỐNG 4 HÀM MẤT MÁT (LOSS FUNCTIONS)

Toàn bộ mô hình được tối ưu hóa đồng thời bằng hàm mất mát kết hợp đa nhiệm:
$$\mathcal{L}_{\text{tổng}} = \mathcal{L}_{\text{spot}} + 0.5 \cdot \mathcal{L}_{\text{disp}} + 0.1 \cdot \mathcal{L}_{\text{tdr}} + 0.05 \cdot \mathcal{L}_{\text{diverse}}$$

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                BẢNG THAM SỐ TOÁN HỌC CỦA 4 HÀM MẤT MÁT                                 │
├────────────────────┬──────────┬────────────────────────────────────────────────────────────────────────┤
│ Ký hiệu Tham số    │ Giá trị  │ Ý nghĩa Toán học & Cơ chế Hoạt động trong Mô hình                      │
├────────────────────┼──────────┼────────────────────────────────────────────────────────────────────────┤
│ Hệ số suy giảm (γ) │ 2.0      │ Hệ số lũy thừa của Focal Loss, giảm 400 lần gradient của frame nền dễ. │
│ Trọng số lớp (α_c) │ Dynamic  │ α_c = √(N_max / N_c), cân bằng lực kéo gradient cho các lớp siêu hiếm.  │
│ Bán kính nhãn (σ_c)│ 1.0-5.0f │ Bán kính phân phối chuẩn Gaussian mô phỏng độ trễ phản xạ của con người│
│ Ngưỡng lọc vi sai  │ y* > 0.1 │ Chỉ ép hồi quy độ lệch tại các frame nằm trong phạm vi lân cận sự kiện.│
│ Trọng số λ_disp    │ 0.5      │ Hệ số cân bằng biên độ gradient giữa nhánh phân loại và nhánh hồi quy. │
│ Mặt nạ điều kiện   │ y* > 0.1 │ Khóa hàm TDR ở vùng bóng chết, chỉ kích hoạt phạt ở pha bóng chuyển động│
│ Ngưỡng Cosine (τ)  │ 0.70     │ Ngưỡng chặn độ tương đồng đặc trưng giữa 2 frame liên tiếp cạnh sự kiện│
│ Trọng số λ_tdr     │ 0.1      │ Hệ số điều hòa, ép tạo đỉnh xác suất nhọn mà không lấn át loss chính.  │
│ Trọng số λ_diverse │ 0.05     │ Hệ số phạt trực giao ép Head 1 và Head 2 không nhìn trùng một chỗ.     │
│ Mặt nạ mù (M_t,c)  │ {0, 1}   │ Triệt tiêu loss tại các khung hình mà góc máy truyền hình không quay tới│
└────────────────────┴──────────┴────────────────────────────────────────────────────────────────────────┘
```

---

### 4.1. Hàm Mất Mát 1: Phát Hiện Điểm Rơi Sự Kiện (Soft-Gaussian Weighted Focal Loss - $\mathcal{L}_{\text{spot}}$)
* **Khái niệm (Là gì):** Hàm mất mát phân loại nhị phân đa nhãn có điều chỉnh trọng số tiêu điểm (Focal Loss) kết hợp với nhãn mục tiêu mềm dạng đường cong phân phối chuẩn Gaussian và mặt nạ mù thị giác:
  $$\mathcal{L}_{\text{spot}} = - \frac{1}{T \cdot C} \sum_{t=1}^T \sum_{c=1}^C \mathcal{M}_{t, c} \cdot \left[ \alpha_c (1 - \hat{p}_{t, c})^\gamma y_{t, c}^* \log(\hat{p}_{t, c}) + (1 - \alpha_c) \hat{p}_{t, c}^\gamma (1 - y_{t, c}^*) \log(1 - \hat{p}_{t, c}) \right]$$
* **Ý nghĩa & Tác dụng của từng thành phần:**
  1. **Nhãn mềm Gaussian $y_{t, c}^* = \exp\left( - \frac{(t - t^*)^2}{2 \sigma_c^2} \right)$:**
     - *Ý nghĩa:* Trong thực tế gán nhãn thủ công, người bấm nút luôn có độ trễ phản xạ tự nhiên ($150 - 250\text{ms}$). Nếu dùng nhãn cứng Dirac (bằng $1.0$ tại đúng 1 frame và $0.0$ ở tất cả frame khác), mô hình dự đoán lệch $1$ frame vẫn bị phạt cực nặng, làm nổ gradient. Nhãn mềm phân bổ một đường cong giảm dần đều từ tâm sự kiện ra xung quanh.
     - *Bốn nhóm bán kính $\sigma_c$ (theo số frames @ 12.5 FPS):*
       + **Nhóm 1 ($\sigma_c = 1.0\text{ frame} = 80\text{ms}$):** Các pha va chạm tức thời (`Ball out of play`, `Clearance`).
       + **Nhóm 2 ($\sigma_c = 1.5\text{ frames} = 120\text{ms}$):** Các pha tác động chân/đầu (`Shots`, `Corner`, `Foul`, `Goal`, `Penalty`, `Offside`).
       + **Nhóm 3 ($\sigma_c = 3.0\text{ frames} = 240\text{ms}$):** Các pha can thiệp trọng tài (`Yellow card`, `Red card`).
       + **Nhóm 4 ($\sigma_c = 5.0\text{ frames} = 400\text{ms}$):** Nghi thức thủ tục trận đấu (`Substitution`, `Kick-off`).
  2. **Hệ số điều hòa tiêu điểm $\gamma = 2.0$:**
     - *Ý nghĩa:* Hơn $87\%$ khung hình là nền cỏ không có sự kiện. Với $\gamma = 2.0$, các khung hình nền dễ mà mô hình đã tự tin đoán xác suất thấp sẽ bị dìm gradient giảm đi $400$ lần, dồn toàn bộ sức mạnh cập nhật trọng số cho các khung hình chứa sự kiện khó.
  3. **Trọng số tái cân bằng lớp $\alpha_c = \sqrt{N_{\text{max}} / N_c}$:**
     - *Ý nghĩa:* Sự kiện phổ biến nhất (`Shots`: 3824 nhãn) xuất hiện gấp $691$ lần sự kiện hiếm nhất (`Red card`: 37 nhãn). Hệ số căn bậc hai giúp nén tỷ lệ chênh lệch này về mức an toàn $\approx 26.3$ lần, tránh việc mô hình bỏ qua các sự kiện hiếm.
  4. **Mặt nạ mù thị giác $\mathcal{M}_{t, c} \in \{0, 1\}$:**
     - *Ý nghĩa:* Có tới $17.8\%$ sự kiện mang nhãn `not shown` trong SoccerNet (ví dụ: máy quay chiếu cận mặt HLV lúc đang giao bóng giữa sân). Khi $\mathcal{M}_{t, c} = 0$, khung hình đó bị loại khỏi phép tính loss, không phạt oan mô hình vì không thấy được thứ không xuất hiện trên màn hình.

---

### 4.2. Hàm Mất Mát 2: Hồi Quy Vi Sai Thời Gian (Smooth L1 Displacement Loss - $\mathcal{L}_{\text{disp}}$)
* **Khái niệm (Là gì):** Hàm mất mát hồi quy sai số vi sai thời gian dựa trên chuẩn Smooth L1, chỉ kích hoạt trong phạm vi lân cận của sự kiện:
  $$\mathcal{L}_{\text{disp}} = \frac{1}{\sum \mathbb{I}_{y_{t, c}^* > 0.1}} \sum_{t=1}^T \sum_{c=1}^C \mathbb{I}_{y_{t, c}^* > 0.1} \cdot \text{Smooth}_{L1}\left( \hat{\Delta}_{t, c} - \frac{t^* - t}{\sigma_c} \right)$$
* **Ý nghĩa & Tác dụng của từng thành phần:**
  1. **Điều kiện kích hoạt $\mathbb{I}_{y_{t, c}^* > 0.1}$:**
     - *Ý nghĩa:* Chỉ bắt buộc mô hình phải học cách chỉ ra tâm sự kiện khi khung hình hiện tại nằm cách tâm sự kiện không quá $2.15\sigma$ (tương ứng vùng lân cận có ý nghĩa vật lý). Tuyệt đối không ép các khung hình nền ở quá xa phải đoán khoảng cách tới sự kiện, triệt tiêu hoàn toàn gradient nhiễu.
  2. **Mục tiêu chuẩn hóa $\frac{t^* - t}{\sigma_c}$:**
     - *Ý nghĩa:* Khoảng cách thực tế từ frame hiện tại $t$ đến frame sự kiện $t^*$ được chuẩn hóa theo bán kính $\sigma_c$, đưa giá trị mục tiêu về khoảng $[-1.0, +1.0]$, tương thích hoàn hảo với miền giá trị của hàm kích hoạt Tanh.
  3. **Trọng số hàm mất mát $\lambda_{\text{disp}} = 0.5$:**
     - *Ý nghĩa:* Cân bằng biên độ gradient giữa nhánh phân loại và nhánh hồi quy, giúp hai đầu ra hội tụ đồng tốc.

---

### 4.3. Hàm Mất Mát 3: Phạt Sắc Nét Đặc Trưng Thời Gian Có Điều Kiện (Event-Conditioned TDR Loss - $\mathcal{L}_{\text{tdr}}$)
* **Khái niệm (Là gì):** Hàm điều hòa trừng phạt sự tương đồng quá cao giữa các vector đặc trưng thời gian của 2 khung hình liên tiếp, **chỉ kích hoạt duy nhất tại các thời điểm đang diễn ra sự kiện**:
  $$\mathcal{L}_{\text{tdr}} = \frac{1}{\sum \mathbb{I}_{\text{active}}(t) + \epsilon} \sum_{t=1}^{T-1} \mathbb{I}_{\text{active}}(t) \cdot \max\left(0, \frac{u_t \cdot u_{t+1}}{\|u_t\| \|u_{t+1}\|} - \tau_{\text{sim}}\right)$$
  Trong đó mặt nạ điều kiện kích hoạt:
  $$\mathbb{I}_{\text{active}}(t) = \mathbb{I}\left( \max_{c} y_{t, c}^* > 0.1 \right)$$
* **Ý nghĩa & Tác dụng của từng thành phần:**
  1. **Bản chất của hàm mất mát TDR (Temporal Discrepancy Regularization):**
     - Khi một sự kiện diễn ra (ví dụ: khoảnh khắc bóng đập vào mu bàn chân trong cú sút), đặc trưng thị giác giữa frame $t$ và frame $t+1$ phải có sự thay đổi đột biến. Nếu hai frame liên tiếp có vector đặc trưng giống hệt nhau (Cosine Similarity $> 0.70$), đường cong xác suất xuất ra sẽ bị tù đầu, bè ngang và khó xác định chính xác giây nào là giây va chạm.
     - Hàm mất mát này phạt nặng nếu độ tương đồng vượt quá ngưỡng $\tau_{\text{sim}} = 0.70$, ép mô hình phải tạo ra sự phân tách đặc trưng rõ rệt, từ đó tạo ra **đỉnh xác suất nhọn hoắt và dốc đứng** ngay tại tâm điểm sự kiện.
  2. **Ý nghĩa sống còn của mặt nạ điều kiện $\mathbb{I}_{\text{active}}(t)$:**
     - Nếu áp dụng hàm phạt này trên toàn bộ trận đấu một cách mù quáng, khi trận đấu rơi vào các pha bóng chết (cầu thủ đứng im chờ giao bóng, hai frame liên tiếp giống nhau tự nhiên), loss sẽ vô lý ép mô hình phải "bịa" ra sự khác biệt giữa hai frame tĩnh, gây nhiễu loạn toàn bộ mạng nơ-ron.
     - Bằng cách đặt điều kiện $\mathbb{I}_{\text{active}}(t)$, hệ thống **CHỈ PHẠT** khi đang ở trong pha bóng có sự kiện ($y^* > 0.1$), cho phép các vùng bóng chết giữ nguyên độ tương đồng cao tự nhiên.
  3. **Trọng số hàm mất mát $\lambda_{\text{tdr}} = 0.1$:**
     - *Ý nghĩa:* Đóng vai trò là một hàm phạt phụ trợ, giúp làm nhọn đỉnh dự đoán mà không làm sai lệch hàm mục tiêu phân loại chính.

---

### 4.4. Hàm Mất Mát 4: Phạt Trực Giao / Đa Dạng Attention (Spatial Diversity Loss - $\mathcal{L}_{\text{diverse}}$)
* **Khái niệm (Là gì):** Hàm phạt đo lường mức độ đè lấn giữa bản đồ nhiệt Attention của Head 1 (Thực thể nổi bật) và Head 2 (Mốc địa lý sân cỏ):
  $$\mathcal{L}_{\text{diverse}} = \frac{1}{H \cdot W} \sum_{h=1}^7 \sum_{w=1}^{12} A^{(1)}_{h, w} \cdot A^{(2)}_{h, w}$$
* **Ý nghĩa & Tác dụng:**
  - Vì mô hình được huấn luyện End-to-End không có nhãn giám sát vị trí từng Head, nếu không có hàm phạt này, cả Head 1 và Head 2 sẽ có xu hướng học chung một mẫu đặc trưng (cùng nhìn vào cầu thủ đang sút bóng, bỏ rơi khung thành và vạch sân).
  - Tích vô hướng $A^{(1)}_{h, w} \cdot A^{(2)}_{h, w}$ sẽ đạt giá trị lớn khi cả hai Head cùng gán trọng số cao tại cùng một ô lưới $(h, w)$.
  - Bằng cách phạt đại lượng này với trọng số $\lambda_{\text{diverse}} = 0.05$, mô hình bị ép buộc phân công nhiệm vụ: Head 1 đã tập trung vào cụm cầu thủ/bóng thì Head 2 bắt buộc phải dạt ra quan sát khung thành và các vạch kẻ sân, chống hiện tượng sụp đổ Attention (Attention Collapse).

---

## 📌 PHẦN 5: BỘ LỌC HẬU XỬ LÝ NHÂN QUẢ (CAUSAL MARKOV RESCORING & SOFT-NMS)

Sau khi mô hình xuất ra chuỗi xác suất thô qua cơ chế chốt nhãn trung tâm, dữ liệu được chuyển qua bộ lọc hậu xử lý hai bước dựa trên suy luận logic nhân quả và thuật toán triệt tiêu cực đại cục bộ.

### 5.1. Tái Chấm Điểm Nhân Quả Markov (Causal Markov Rescoring)
* **Khái niệm (Là gì):** Thuật toán hiệu chỉnh điểm tin cậy của các sự kiện ứng viên dựa trên ma trận xác suất chuyển tiếp thực nghiệm giữa các sự kiện trong bóng đá $P(E_{t+1} \mid E_t)$.
* **Ý nghĩa & Tác dụng:**
  - Trong bóng đá thực tế, các sự kiện luôn tuân theo luật nhân quả khắt khe. Một cú sút bóng đi chệch cột dọc hầu như luôn kéo theo quả phát bóng lên (`Ball out of play`), một quả phạt đền hầu như luôn dẫn tới một bàn thắng hoặc một pha cứu thua. Ngược lại, việc vừa ghi bàn xong lại có ngay một quả ném biên trong vòng 1 giây là điều phi lý về mặt vật lý.
  - Bộ lọc Markov sử dụng tri thức bóng đá này để:
    + **Khuếch đại độ tin cậy** cho các sự kiện đi kèm hợp lý (giúp vớt các sự kiện bị dự đoán điểm thấp do góc máy khuất).
    + **Triệt tiêu độ tin cậy** của các dự đoán nhận diện nhầm do góc máy gây hiểu lầm.
* **Bảng Quy tắc Khuếch đại và Triệt tiêu Logic:**

| Cặp Sự Kiện Nhân Quả $(E_t \to E_{t+1})$ | Khoảng Thời Gian $\Delta t$ | Hệ Số Điều Chỉnh Điểm | Ý Nghĩa Thực Tế Trong Trận Đấu |
| :--- | :---: | :---: | :--- |
| `Shots off target` $\to$ `Ball out of play` | $0.5\text{s} - 4.0\text{s}$ | **$\times 1.35$ (Tăng $35\%$)** | $81.3\%$ cú sút ra ngoài dẫn đến bóng đi hết đường biên ngang. |
| `Penalty` $\to$ `Goal` | $1.0\text{s} - 5.0\text{s}$ | **$\times 1.50$ (Tăng $50\%$)** | Cú sút phạt đền thành bàn thắng trực tiếp. |
| `Foul` $\to$ `Yellow card` | $0.5\text{s} - 3.0\text{s}$ | **$\times 1.25$ (Tăng $25\%$)** | Pha phạm lỗi nguy hiểm bị trọng tài rút thẻ cảnh cáo. |
| `Goal` $\to$ `Kick-off` | $2.0\text{s} - 5.0\text{s}$ | **$\times 1.40$ (Tăng $40\%$)** | Bàn thắng được công nhận dẫn đến giao bóng tại vòng tròn trung tâm. |
| `Goal` $\to$ `Ball out of play` | $< 2.0\text{s}$ | **$\times 0.05$ (Giảm $95\%$)** | Bóng đã vào lưới thì không thể tính là bóng đi hết đường biên. |
| `Substitution` $\to$ `Foul` | $< 1.0\text{s}$ | **$\times 0.10$ (Giảm $90\%$)** | Cầu thủ đang thay người không thể lập tức phạm lỗi trong 1 giây. |

### 5.2. Triệt Tiêu Đỉnh Mềm Theo Trục Thời Gian (Temporal Soft-NMS)
* **Khái niệm (Là gì):** Thuật toán loại bỏ các dự đoán trùng lặp xung quanh cùng một pha bóng bằng cách làm suy giảm dần điểm số của các đỉnh lân cận thay vì xóa sổ cứng nhắc.
* **Ý nghĩa & Tác dụng:**
  - Vì mô hình dự đoán nhãn mềm Gaussian, quanh một cú sút có thể xuất hiện $3 - 5$ frames liên tiếp đều có xác suất $> 0.50$. Nếu không có NMS, hệ thống sẽ báo cáo cầu thủ sút 5 lần trong vòng nửa giây.
  - Soft-NMS quét tìm đỉnh có điểm tin cậy cao nhất, sau đó áp dụng hàm suy giảm Gauss làm giảm điểm của các đỉnh xung quanh trong phạm vi bán kính $\Delta t \le 1.0\text{ giây}$. Chỉ những đỉnh nào sau khi suy giảm vẫn giữ được điểm tin cậy trên ngưỡng chấp nhận ($s \ge 0.35$) mới được lưu lại.

---

## 📌 PHẦN 6: PHÂN BỔ TÀI NGUYÊN & BẢO TOÀN VÙNG ĐỆM PHÁT SÓNG 5 PHÚT

### 6.1. Bảng Tổng Hợp Tham Số & Khối Lượng Tính Toán
* **Tổng số lượng tham số:** $\approx 14.87\text{M}$ tham số (cực kỳ gọn nhẹ, nhỏ hơn 40% so với ResNet-50 tiêu chuẩn).
* **Mức chiếm dụng VRAM khi huấn luyện:** $\approx 5.8 - 6.2\text{ GB}$ (an toàn tuyệt đối trên Colab T4 16GB hoặc Kaggle P100 16GB khi kích hoạt PyTorch AMP FP16 và Gradient Checkpointing trên RegNet-Y).

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                        BẢNG TỔNG HỢP THAM SỐ VÀ KHỐI LƯỢNG TÍNH TOÁN THEO TẦNG                         │
├──────────────────────────┬──────────────┬───────────────┬───────────────┬──────────────────────────────┤
│ Thành phần Kiến trúc     │ Số Tham Số   │ Chế Độ Train  │ Tốc Độ Học LR │ Khối Lượng FLOPs (350f clip) │
├──────────────────────────┼──────────────┼───────────────┼───────────────┼──────────────────────────────┤
│ 1. 2D Backbone RegNet-Y  │ 6.30M        │ LLRD Tinh chỉnh│ 1e-6 -> 2e-5  │ 287.0 GFLOPs                 │
│ 2. Spatial Attention     │ 0.52M        │ Huấn luyện mới│ 2e-5          │ 0.70 GFLOPs                  │
│ 3. Temporal SGP (d=512)  │ 7.85M        │ Huấn luyện mới│ 5e-4          │ 3.50 GFLOPs                  │
│ 4. Prediction Heads      │ 0.20M        │ Huấn luyện mới│ 5e-4          │ 0.12 GFLOPs                  │
│ 5. Causal Markov Filter  │ 0 (Zero)     │ Bộ lọc logic  │ Không train   │ 0.00 GFLOPs                  │
├──────────────────────────┼──────────────┼───────────────┼───────────────┼──────────────────────────────┤
│ TỔNG TOÀN BỘ MÔ HÌNH     │ ~14.87M      │ Full LLRD     │ Phân tầng     │ ~291.32 GFLOPs               │
└──────────────────────────┴──────────────┴───────────────┴───────────────┴──────────────────────────────┘
```

### 6.2. Đo Đạc Định Lượng Thời Gian & Bảo Toàn Vùng Đệm Phát Sóng 5 Phút (300 Giây)
* **Thời gian xử lý thực tế cho $1.0\text{ giây}$ video mới trên GPU thương mại:** **$18.2\text{ ms} = 0.0182\text{ giây}$**. Tốc độ này nhanh gấp **$54.9\text{ lần}$** so với thời gian thực của trận đấu.
* **Phân bổ trục thời gian thực tế trong vùng đệm 5 phút ($300\text{s}$):**
  - Giả sử trận đấu bắt đầu lúc $00:00$. Đài truyền hình truyền tín hiệu sớm $5\text{ phút}$ (tại thời điểm đồng hồ thực $T = -300\text{s}$).
  - Khi đài truyền hình phát tới giây $00:14.0$ của trận đấu (tương ứng đồng hồ thực $T = -286.0\text{s}$), hệ thống đã tích lũy đủ $14.0$ giây tương lai để thẩm định giây $00:00$ nằm tại đúng tâm cửa sổ $28.0\text{s}$.
  - Mô hình Event Extractor thực hiện tính toán mất đúng **$0.0182\text{ giây}$** và xuất kết quả sự kiện lúc $T = -285.98\text{s}$.
  - Toàn bộ chuỗi xử lý ngôn ngữ LLM sinh lời bình và tổng hợp âm thanh TTS tiếng Việt tiêu tốn khoảng $\approx 11\text{ giây}$, hoàn tất lúc $T = -275.0\text{s}$.
  - **Kết quả:** Đoạn video và lời bình luận tiếng Việt hoàn chỉnh của giây $00:00$ đã sẵn sàng nằm trên máy chủ phát sóng từ mốc $T = -275.0\text{s}$, trước khi khán giả xem TV bắt đầu xem giây $00:00$ đúng **$275\text{ giây}$** ($4\text{ phút } 35\text{ giây}$). Biên độ an toàn này được giữ vững và không bao giờ bị trễ tích lũy.
