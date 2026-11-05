# BẢN TÁI QUY CHIẾU: TỪ PROBLEM FORMULATION SANG ĐỊNH HƯỚNG KIẾN TRÚC V2
## Sự Thức Tỉnh Phương Pháp Luận — Trở Lại Với Bản Chất Action Spotting, Xóa Bỏ Cạm Bẫy Vá Lỗi Triệu Chứng Và Định Hình Lời Giải Bền Vững

> **Vị trí tài liệu:** `overview/problem_solving/v2/event_extractor/v2_problem_reframing_and_formulation_alignment.md`  
> **Dự án:** SoccerCommentator — VNU-Lab  
> **Tài liệu gốc quy chiếu:**  
> - [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md) (Phát biểu bài toán & Giả định vùng đệm 5 phút)  
> - [event_extractor_problem_formulation.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md) (Hệ thống 8 vấn đề trừu tượng FE1 $\to$ FE8)  
> - [7 Báo cáo EDA SoccerNet-v2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/overall_dataset_problems_summary.md)  
> **Mục đích:** Ghi lại toàn bộ tiến trình tư duy bẻ ghi chiến lược: Thừa nhận sự sa đà vào việc vá víu kỹ thuật ở các bản thảo sơ bộ, quay trở lại đối chiếu với từng mệnh đề của Problem Formulation để tìm ra con đường giải quyết tối giản và đúng bản chất nhất.

---

## 📌 PHẦN 1: KHỦNG HOẢNG BẢN SẮC CỦA BẢN THẢO V2 BAN ĐẦU
*(The Identity Crisis of Early V2 Draft)*

Trong quá trình thiết kế V2, nhóm nghiên cứu đã vô thức rơi vào một cái bẫy tâm lý kinh điển: **Càng bị chất vấn thì càng cố gắng phức tạp hóa hệ thống để chống chế.**
- Khi nhận ra con số 28s là cứng nhắc $\to$ Vội vã chia thành 3 tầng kim tự tháp tĩnh P1/P2/P3.
- Khi bị chỉ trích P1/P2/P3 vẫn là cửa sổ tĩnh $\to$ Vội vã đề xuất cơ chế "Dự đoán cửa sổ động bằng hàm 1D GIoU Loss".
- Khi nhận thấy GIoU cần nhãn khoảng $[t_{\text{start}}, t_{\text{end}}]$ mà SoccerNet chỉ có nhãn điểm $t^*$ $\to$ Lại loay hoay tìm cách vá víu cơ chế supervision.

Đó là biểu hiện của sự **mất phương hướng phương pháp luận**: Ta đang cố giải quyết những vấn đề do chính sự phức tạp của mình tạo ra, thay vì giải quyết bài toán mà khách hàng và dữ liệu thực tế đặt ra.

Bản tài liệu này đánh dấu bước **dừng lại dứt khoát**, mở lại bản Problem Formulation để tự vấn: **Đề bài gốc thực chất là gì?**

---

## 🧭 PHẦN 2: BỐN ĐIỂM TÁI QUY CHIẾU CỐT LÕI VỚI PROBLEM FORMULATION

Bằng cách đối chiếu trực tiếp với hệ thống 8 vấn đề trừu tượng (FE1 $\to$ FE8) trong [event_extractor_problem_formulation.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md), 4 sự thật nền tảng được xác lập lại:

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                        4 SỰ THẬT NỀN TẢNG ĐƯỢC XÁC LẬP LẠI TỪ PROBLEM FORMULATION                     │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. BẢN CHẤT BÀI TOÁN LÀ ACTION SPOTTING (ĐIỂM NEO t*), KHÔNG PHẢI ACTION DETECTION (KHOẢNG [s, e]):   │
│    SoccerNet-v2 chỉ có nhãn position (ms). Việc cố gắng dự đoán độ rộng cửa sổ động w_pre/w_post và    │
│    áp dụng GIoU Loss là một sự "ngộ nhận bài toán", tự bịa ra một bài toán không có dữ liệu giám sát.   │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. CỬA SỔ THỜI GIAN LÀ TRƯỜNG TIẾP NHẬN (RECEPTIVE FIELD), KHÔNG PHẢI ĐẦU RA CẦN DỰ ĐOÁN:              │
│    Theo FE3 & FE5, sự kiện đòi hỏi Receptive Field đa thang đo bất đối xứng (quá khứ 15s, tương lai 3s).│
│    Mạng Dilated Temporal ConvNet tự nhiên bao trùm các thang đo này ở các tầng sâu khác nhau. Đầu ra   │
│    vẫn là Dense Point Spotting trên từng frame mà không cần cắt hộp hay đóng khung nhân tạo.           │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. KHÔNG GIAN LÀ MỐC HÌNH HỌC TRÊN SÂN (SEMANTIC LANDMARKS), KHÔNG PHẢI TỌA ĐỘ ẢNH (COORDCONV 2x3):    │
│    Theo FE2, mặt cỏ là Canonical Ground Plane, vạch sân là hệ quy chiếu. Camera truyền hình liên tục   │
│    lia máy (Pan/Tilt/Zoom) làm tọa độ ảnh (x, y) biến thiên hỗn loạn. Không gian phải được học qua sự  │
│    tương quan giữa Cầu thủ và Vạch sân nhìn thấy trên Feature Map, không phải lưới camera an ninh.     │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. MÔ HÌNH HÓA ĐA NHÃN BERNOULLI ĐỘC LẬP (FE1) KẾT HỢP NHÃN MỀM GAUSSIAN (FE4):                       │
│    25% sự kiện dồn dập ≤ 3.6s bắt buộc đầu ra phải là đa nhãn song song. Nhãn huấn luyện là hàm mật độ │
│    xác suất Gaussian liên tục theo 4 nhóm vật lý (va chạm 60ms, ranh giới 80ms, thủ tục 320ms).       │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### 2.1. Tái Quy Chiếu 1: Bản Chất Là Action Spotting (FE1)
- **Đặc tả toán học gốc (Formulation §1.1 & §6.1 FE1):**  
  Ánh xạ từ dòng video liên tục $V = \{f_1, f_2, \dots\}$ sang tập các bộ ba điểm rời rạc:
  $$\mathcal{E} = \{(t_k, c_k, s_k)\}_{k=1}^K$$
- **Nhận thức sai lệch của bản phác thảo cũ:** Cố gắng bắt mô hình dự đoán biên trái $\hat{w}^{\text{pre}}$ và biên phải $\hat{w}^{\text{post}}$ rồi tính hàm loss $\text{GIoU}_{1D}$.
- **Sự thật khách quan:** Trong tập dữ liệu SoccerNet-v2, người gán nhãn chỉ bấm đúng một nút ứng với mốc thời gian xảy ra hành vi (`position`). Không có bất kỳ ai gán nhãn "pha bóng bắt đầu từ giây thứ mấy và kết thúc ở giây thứ mấy".
- **Hành động điều chỉnh:** Bãi bỏ hoàn toàn các nhánh dự đoán khoảng thời gian và hàm GIoU loss. Trả bài toán về đúng **Dense Per-Frame Point Spotting (Paradigm 1A)**: Dự đoán xác suất xuất hiện sự kiện $\hat{p}_{t,c} \in [0, 1]$ tại từng bước thời gian $t$.

---

### 2.2. Tái Quy Chiếu 2: Bản Chất Của "Cửa Sổ" Nằm Ở Receptive Field (FE3 & FE5)
- **Đặc tả toán học gốc (Formulation §6.1 FE3 & FE5):**  
  - Cú sút bóng (`Shots`), Bàn thắng (`Goal`), Phạm lỗi (`Foul`): Tại thời điểm Onset $t_0$, hình ảnh giống hệt nhau (Cosine $0.992$). Thông tin xác thực bắt buộc phải nhìn xuôi về tương lai $\Delta t_{\text{causal}} \in [1.5\text{s}, 3.0\text{s}]$ (được đảm bảo bởi Vùng đệm 5 phút).
  - Phạt góc (`Corner`), Đá phạt (`Free-kick`): Quá trình chuẩn bị nằm ngược về quá khứ $-10\text{s} \to -15\text{s}$.
- **Cơ chế hiện thực hóa đúng đắn:**  
  Không cần phải "cắt clip động" hay "chọn tầng P1/P2/P3". Ta sử dụng một mạng **Dilated Temporal Convolutional Network (TCN)** hoạt động trên dòng vector đặc trưng liên tục:
  - Tầng tích chập nông ($Dilation = 1, 2$): Receptive field hẹp ($0.2\text{s} - 0.5\text{s}$), tập trung bắt chính xác vi sai va chạm cơ học cực ngắn mà không bị pha loãng bởi chuyển động xung quanh.
  - Tầng tích chập sâu ($Dilation = 8, 16, 32$): Receptive field mở rộng bất đối xứng (quá khứ $-15\text{s}$, tương lai $+3\text{s}$), tự động gom đủ ngữ cảnh chuẩn bị bóng chết và ngữ cảnh bóng bay vào lưới.
  - **Kết quả:** Tại mỗi frame $t$, vector đặc trưng $\mathbf{z}_t$ tự nó đã chứa đựng thông tin đa thang đo được tích hợp từ cấu trúc mạng, sẵn sàng đưa vào đầu phân loại điểm neo.

---

### 2.3. Tái Quy Chiếu 3: Không Gian Là Mốc Hình Học Sân Cỏ (FE2)
- **Đặc tả toán học gốc (Formulation §6.1 FE2):**  
  $$\text{Event} = \mathcal{F}\Big(\text{Kinetic Motion}(t) \;\otimes\; \text{Pitch Geometry}(x, y)\Big)$$
- **Nhận thức sai lệch của bản phác thảo cũ:** Chia khung hình ảnh camera thành lưới cố định $2 \times 3$ và coi góc màn hình là vòng cấm địa.
- **Sự thật khách quan:** Camera phát sóng truyền hình liên tục lia máy, góc quay và cự ly zoom thay đổi theo từng giây. Ô góc trái màn hình lúc thì là vòng cấm, lúc thì là vòng tròn giữa sân, lúc thì là khán đài.
- **Hành động điều chỉnh:** 
  - Loại bỏ lưới CoordConv $2 \times 3$ cố định theo tọa độ ảnh camera.
  - Bảo toàn không gian bằng cách **giữ nguyên kích thước Feature Map 2D ($7 \times 12$) của Backbone** thay vì gộp phẳng (Global Sum Pooling).
  - Mạng tích chập tự động học các bộ lọc cạnh và góc để nhận diện: Khi có một cầu thủ bị ngã, xung quanh vị trí đó có sự xuất hiện của vạch sơn trắng $16\text{m}50$ hay không. Mối quan hệ không gian được học **tương đối giữa Cầu thủ và Vạch sân**, hoàn toàn miễn nhiễm với chuyển động lia máy của camera.

---

### 2.4. Tái Quy Chiếu 4: Nhãn Mềm Phân Phối & Tách Rời Mù Thị Giác (FE4, FE6, FE8)
- **FE4 (Physics-Adaptive Soft Target):** Áp dụng hàm mật độ xác suất Gaussian liên tục quanh điểm neo thực tế với bán kính $\sigma_c$ chuẩn hóa theo 4 nhóm vật lý:
  - Va chạm cơ học (Sút, Phạt đền, Phạt góc): $\sigma = 60\text{ms}$ ($1 - 2$ frames).
  - Ranh giới (Bóng hết biên, Bàn thắng): $\sigma = 80\text{ms}$.
  - Thủ tục (Thẻ phạt, Thay người): $\sigma = 320\text{ms}$ ($4 - 8$ frames).
- **FE6 (Symmetric Soft-Target Focal Loss):** Chuẩn hóa chia cho số lượng mẫu dương $N_{\text{pos}}$, sử dụng trọng số nghịch đảo tần suất $\alpha_c = \sqrt{N_{\max}/N_c}$ và hệ số điều chế $|y^* - \hat{p}|^\gamma$ để triệt tiêu gradient của $98\%$ mẫu nền.
- **FE8 (Clean Visual Training):** Đặt trọng số loss $= 0$ cho $100\%$ các sự kiện mang nhãn `visibility: "not shown"`. Mô hình thị giác chỉ học những gì mắt người thực sự nhìn thấy trên màn hình.

---

## 🏗️ PHẦN 3: BỘ KHUNG KIẾN TRÚC V2 ĐÃ ĐƯỢC CHUẨN HÓA

Từ sự quy chiếu nghiêm ngặt trên, kiến trúc V2 được tinh gọn lại thành một hệ thống **4 mắt xích mạch lạc, không thừa thãi**:

```mermaid
flowchart LR
    subgraph M1 ["MẮT XÍCH 1: TRÍCH XUẤT ĐỘNG HỌC KHÔNG GIAN"]
        V["Video 12.5 FPS<br/>398x224 (16:9)"]
        --> BB["<b>2D RegNet-Y + GSM</b><br/>• Single-pass từng frame<br/>• Giữ Spatial Map 7x12<br/>• Trao đổi kênh thời gian ±1 frame"]
    end

    subgraph M2 ["MẮT XÍCH 2: BỘ ĐỆM DÒNG CHẢY STREAMING"]
        BB --> BUF["<b>FIFO Feature Stream Buffer</b><br/>• Lưu 15s quá khứ + 3s nhìn trước<br/>• Chỉ lưu vector đặc trưng nén<br/>• VRAM < 4GB, không OOM"]
    end

    subgraph M3 ["MẮT XÍCH 3: LẬP LUẬN THỜI GIAN ĐA THANG ĐO"]
        BUF --> TCN["<b>Asymmetric Dilated Temporal ConvNet</b><br/>• Dilation lũy tiến: 1, 2, 4, 8, 16<br/>• Tự nhiên mở rộng Receptive Field 0.2s -> 15s<br/>• Bảo toàn 100% độ phân giải 80ms"]
    end

    subgraph M4 ["MẮT XÍCH 4: ĐẦU RA DENSE POINT SPOTTING"]
        TCN --> OUT["<b>Multi-Label Spotting Heads</b><br/>• Xác suất Bernoulli: P_hat(t) ∈ [0, 1]^17<br/>• Tinh chỉnh mốc thời gian vi mô Δt<br/>• Class-Specific Soft-NMS (FE7)"]
    end

    classDef comp fill:#EBF5FB,stroke:#2980B9,stroke-width:2px,color:#1B4F72;
    class M1,M2,M3,M4 comp;
```

---

### Lời Kết:
Văn bản này đánh dấu sự chấm dứt của lối tư duy "thấy lỗi đâu vá đấy" mang tính chắp vá. Bằng việc bám sát 100% các nguyên lý đã được chứng minh trong **Problem Formulation**, kiến trúc V2 đã rũ bỏ được toàn bộ các cơ chế rườm rà nhân tạo, trở về với bản chất thực sự của một hệ thống Action Spotting thời gian thực: **Gọn nhẹ, Đúng dữ liệu, Chuẩn toán học và Khả thi trên phần cứng.**

