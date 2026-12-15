# CẨM NANG RÚT KINH NGHIỆM THIẾT KẾ PIPELINE TRONG NGHIÊN CỨU & KỸ THUẬT AI
## Từ Thất Bại Thực Nghiệm Đến Nguyên Lý Tư Duy Hệ Thống: Các Điểm Mù Nhận Thức, Lỗ Hổng Kiểm Định Và Kỷ Luật Kỹ Thuật

> **Đơn vị ban hành:** SoccerCommentator Research Team — VNU-Lab  
> **Vị trí tài liệu:** `guide/docs/rut_kinh_nghiem_thiet_ke_pipeline.md`  
> **Đối tượng áp dụng:** Kỹ sư AI, Nhà nghiên cứu thị giác máy tính & Xử lý ngôn ngữ tự nhiên  
> **Nguồn gốc thực chứng:** Đúc kết trực tiếp từ sự sụp đổ thực nghiệm của hệ thống Event Extractor V1 (Huấn luyện văng `inf`, mAP đạt $0.00\%$, tốc độ $5.35\text{ FPS}$ dù phần Problem Analysis và Problem Formulation được thực hiện rất công phu).

---

## 📌 LỜI MỞ ĐẦU: NGHỊCH LÝ CỦA SỰ HOÀN HẢO TRÊN GIẤY

Trong nghiên cứu khoa học và kỹ thuật học máy, **nghĩa địa của các dự án thất bại tràn ngập những bản thiết kế trông cực kỳ thông minh trên giấy**.

Một hiện tượng phổ biến và nguy hiểm bậc nhất trong tư duy kỹ thuật là:
> **Một nhóm nghiên cứu có thể làm phần Khai phá Dữ liệu (EDA) đạt điểm 10, viết bản Định hình Bài toán (Problem Formulation) với các công thức toán học và ký hiệu LaTeX vô cùng lộng lẫy, nhưng khi hiện thực hóa thành pipeline thực tế thì hệ thống sụp đổ 100%.**

Thất bại của Event Extractor V1 không phải là một tai nạn ngẫu nhiên, cũng không đơn thuần là vài "bug code" nhỏ lẻ. Nó là triệu chứng của **những lỗ hổng sâu sắc trong phương pháp luận tư duy hệ thống**. Tài liệu này tổng quát hóa toàn bộ các bài học đó thành một khung lý thuyết và quy chuẩn kiểm định bắt buộc cho mọi pipeline AI trong tương lai.

---

## 🧠 PHẦN 1: BỐN ĐIỂM MÙ TƯ DUY TỔNG QUÁT (SYSTEMIC COGNITIVE BLIND SPOTS)

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                      4 ĐIỂM MÙ TƯ DUY KHIẾN PIPELINE SỤP ĐỔ                            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. Nhầm lẫn giữa "Hợp lý về mặt trực giác" (Plausible) và "Khả thi số học" (Feasible)  │
│ 2. Cạm bẫy "Càng nhiều hàm phạt càng kiểm soát tốt" (The Hyper-Constraint Fallacy)     │
│ 3. Hội chứng "Quái vật Frankenstein" — Chắp vá SOTA bỏ qua Giả định Biên              │
│ 4. Đứt gãy giữa Nhận thức Vĩ mô và Kỷ luật Thực thi Vi mô (Cognitive-Code Disconnect)  │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 1.1. Điểm Mù 1: Nhầm Lẫn Giữa "Hợp Lý Trực Giác" (Plausibility) Và "Khả Thi Toán Học" (Feasibility)
* **Bản chất:** Con người có xu hướng bị thuyết phục bởi những lý lẽ nghe rất "xuôi tai" về mặt ngôn từ:
  - *"Hai khung hình cách nhau 80ms giống nhau quá $\implies$ Cần phạt để chúng phân biệt nhau ($\mathcal{L}_{tdr}$). Hợp lý!"*
  - *"Hai attention head không được nhìn vào cùng một chỗ $\implies$ Phạt trực giao để chúng nhìn hai thứ khác nhau ($\mathcal{L}_{diverse}$). Quá logic!"*
* **Lỗ hổng tư duy:** **Một mệnh đề nghe hợp lý trong ngôn ngữ tự nhiên hoàn toàn có thể là một thảm họa phi lý trong không gian vector và giải tích đa biến.**
  - Về mặt vật lý, một hành động diễn ra liên tục theo thời gian; hai frame cách nhau $80\text{ms}$ có nội dung thị giác tương đồng $99\%$ là bản chất khách quan của thế giới thực. Ép Cosine Similarity $< 0.70$ là cưỡng ép mô hình bóp méo không gian biểu diễn liên tục.
  - Về mặt không gian, khi cầu thủ đá phạt góc hoặc phạt đền, cơ thể cầu thủ và vạch sân nằm tại cùng một tọa độ ảnh. Ép hai vector phải trực giao nhau ($< 0.1$) trên cùng một vị trí vật lý là tạo ra hai lực kéo ngược chiều, đẩy gradient vào trạng thái triệt tiêu.
* **Kết luận triết lý:** *Một ràng buộc chỉ thực sự có giá trị khi nó phản ánh đúng quy luật vật lý tự nhiên của dữ liệu, chứ không phải phản ánh mong muốn chủ quan của người thiết kế.*

---

### 1.2. Điểm Mù 2: Cạm Bẫy "Càng Nhiều Ràng Buộc Càng Kiểm Soát Tốt" (The Hyper-Constraint Fallacy)
* **Bản chất:** Khi thấy mô hình chưa đạt yêu cầu, phản xạ tự nhiên của kỹ sư kém là **sáng tạo thêm một hàm loss phạt mới** hoặc thêm một hệ số điều hòa.
* **Lỗ hổng tư duy:** Trong bài toán tối ưu hóa đa mục tiêu (Multi-Objective Optimization):
  $$\min_{\theta} \mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_1 + \lambda_2 \mathcal{L}_2 + \lambda_3 \mathcal{L}_3 + \lambda_4 \mathcal{L}_4$$
  Mỗi hàm loss $\mathcal{L}_i$ xác định một mặt phẳng gradient $\nabla_{\theta} \mathcal{L}_i$. 
  - Nếu không có bằng chứng chứng minh các vector gradient này cùng hướng (đồng thuận Pareto), việc cộng gộp nhiều loss sẽ tạo ra hiện tượng **Gradient Conflict**:
    $$\langle \nabla_{\theta} \mathcal{L}_i, \nabla_{\theta} \mathcal{L}_j \rangle < 0$$
  - Khi hai vector gradient đối đầu trực diện, mô hình không học được gì cả. Trọng số $\theta$ dao động hỗn loạn quanh biên giới tối ưu, gây ra hiện tượng sụp đổ hàm mất mát hoặc vọt lên vô cực (`inf`).
* **Kết luận triết lý:** *Mỗi ràng buộc thêm vào là một bậc tự do bị tước đoạt. Càng nhiều ràng buộc, không gian nghiệm khả dĩ (Feasible Region) càng co về tập rỗng.*

---

### 1.3. Điểm Mù 3: Hội Chứng "Quái Vật Frankenstein" (The Frankenstein Trap)
* **Bản chất:** Bê nguyên xi các module thành công từ các bài báo khoa học danh tiếng ghép lại với nhau mà không kiểm tra **điều kiện môi trường sinh tồn** của chúng.
* **Biểu hiện thực tế:**
  - Lấy thân mạng 1D U-Net từ **Yahoo Research (Quán quân SoccerNet 2022)** nhưng quên mất Yahoo chạy trên **vector đặc trưng 1D trích xuất sẵn offline** (chạy siêu nhanh), còn ta lại bắt nó cõng một 2D Backbone chạy trực tiếp từ pixel thô.
  - Lấy RegNet-Y từ **E2E-Spot (Stanford)** nhưng lại bỏ module GSM (thứ duy nhất biến RegNet thành mạng nhận thức chuyển động).
  - Lấy cơ chế Sliding Window truyền thống nhưng không tính xem cửa sổ 28s trượt 1s sẽ bắt mỗi frame chạy lại qua backbone 29 lần.
* **Kết luận triết lý:** *Không có module nào tốt độc lập; chỉ có module phù hợp với giao diện hệ thống. Việc ghép các mảnh ghép SOTA không tương thích chỉ tạo ra một cỗ máy cồng kềnh, tự bóp nghẹt chính nó.*

---

### 1.4. Điểm Mù 4: Đứt Gãy Giữa Nhận Thức Vĩ Mô Và Kỷ Luật Vi Mô (Cognitive-Execution Disconnect)
* **Bản chất:** Cảm giác thỏa mãn sau khi hoàn thành một bản báo cáo phân tích sâu sắc làm tê liệt sự cảnh giác trong khâu hiện thực hóa code.
* **Biểu hiện thực tế:**
  - Báo cáo EDA phân tích cực kỳ xuất sắc hiện tượng mất cân bằng lớp $IR = 691\times$, nhưng khi vào code thì viết: `alpha_weights = torch.ones(17)`.
  - Phân tích rạch ròi $87.7\%$ là mẫu nền, nhưng trong loss lại chia cho $5.950$ ô nền làm loãng $98\%$ tín hiệu.
  - Đo đạc mô hình chỉ đạt độ tự tin $0.08 - 0.19$, nhưng ở file inference lại gõ cứng `threshold = 0.45`.
* **Kết luận triết lý:** *Hiểu biết bài toán sâu sắc đến mấy cũng hoàn toàn vô nghĩa nếu nó không được phiên dịch chuẩn xác thành từng dòng code và tham số thực thi.*

---

## 🔍 PHẦN 2: NĂM BƯỚC KIỂM TRA BẮT BUỘC ĐÃ BỊ BỎ QUÊN (THE 5 MISSING VERIFICATION PROTOCOLS)

Tại sao một thiết kế nhiều lỗi như V1 lại có thể tồn tại và được đẩy lên GPU chạy suốt 7 tiếng đồng hồ? Bởi vì quy trình đã **thiếu hoàn toàn 5 bước kiểm định khoa học then chốt**:

```mermaid
flowchart TD
    M1["<b>BƯỚC 1: KIỂM TOÁN SỐ HỌC FERMI SƠ BỘ</b><br/>Kiểm tra giới hạn vật lý (FLOPs, Latency, Throughput) bằng phép tính nhẩm 30 giây.<br/><i>Nếu 350 frames x 6.4ms = 2.24s > 1s -> HỦY BỎ NGAY TRÊN GIẤY.</i>"]
    --> M2["<b>BƯỚC 2: KIỂM ĐỊNH TÍNH TƯƠNG THÍCH RÀNG BUỘC</b><br/>Chứng minh các hàm loss không triệt tiêu gradient của nhau (Gradient Direction Test).<br/><i>Kiểm tra góc cosine giữa ∇L_spot, ∇L_tdr, ∇L_diverse.</i>"]
    --> M3["<b>BƯỚC 3: PHÉP THỬ ÉP QUÁ KHỚP TRÊN 1 BATCH (TOY OVERFIT)</b><br/>Ép mô hình overfit hoàn toàn trên đúng 1 mẫu/video trong 50 bước.<br/><i>Nếu loss không về sát 0 hoặc văng inf -> KHÔNG ĐƯỢC PHÉP TRAIN TẬP LỚN.</i>"]
    --> M4["<b>BƯỚC 4: THỬ THÁCH ĐIỂM CỰC TRỊ SỐ HỌC (NUMERICAL STRESS-TEST)</b><br/>Kiểm tra dải biến thiên của exp(), ln(), div() dưới chế độ FP16/BF16.<br/><i>Đặt bẫy assertion và kẹp clamp chặt chẽ mọi log-variance và logit.</i>"]
    --> M5["<b>BƯỚC 5: CÂN BẰNG PHÂN PHỐI HUẤN LUYỆN VÀ SUY LUẬN</b><br/>Khảo sát phân phối điểm confidence thực tế trước khi đặt ngưỡng lọc.<br/><i>Tuyệt đối không áp đặt hard threshold dựa trên phỏng đoán cảm tính.</i>"]

    classDef miss fill:#FDEDEC,stroke:#E74C3C,stroke-width:2px,color:#78281F;
    class M1,M2,M3,M4,M5 miss;
```

---

### Bước 1: Kiểm Toán Số Học Fermi Sơ Bộ (Back-of-the-Envelope Order-of-Magnitude Check)
Trước khi viết bất kỳ dòng code nào, bắt buộc phải làm một phép tính nhẩm cấp số nhân trên phong bì (Fermi Estimation):
$$\text{Chi phí thời gian mỗi giây} = \frac{T_{\text{window}}}{\text{Stride}} \times T_{\text{forward\_per\_frame}}$$
- Ở V1: $\frac{28\text{s}}{1\text{s}} \times (12.5\text{ frames} \times 6.4\text{ ms}) = 28 \times 80\text{ ms} = \mathbf{2.240\text{ ms}} > 1.000\text{ ms}$.
- **Quy tắc:** Nếu một phép tính nhẩm sơ bộ cho thấy chi phí vượt quá ngân sách thời gian thực ($> 1.0\times$), kiến trúc đó **bất khả thi về mặt vật lý**, phải gạch bỏ ngay lập tức mà không cần thử nghiệm.

---

### Bước 2: Kiểm Định Tính Tương Thích Ràng Buộc (Constraint Compatibility & Gradient Alignment)
Khi tích hợp từ 2 hàm loss trở lên, bắt buộc phải trả lời câu hỏi:
> *"Tại điểm cực tiểu của loss này, loss kia có bị kéo về vùng vô cực không?"*

- **Phương pháp thực nghiệm:** Chạy 5 bước gradient trên dữ liệu giả định, in ra góc cosine giữa các vector gradient:
  $$\cos(\theta_{ij}) = \frac{\langle \mathbf{g}_i, \mathbf{g}_j \rangle}{\|\mathbf{g}_i\| \|\mathbf{g}_j\|}$$
- Nếu $\cos(\theta_{ij}) < -0.5$ kéo dài liên tục, hai mục tiêu này đang tiêu diệt lẫn nhau. Bắt buộc phải bỏ bớt ràng buộc hoặc chuyển sang cơ chế giải quyết bằng cấu trúc kiến trúc (như SGP) thay vì phạt loss.

---

### Bước 3: Phép Thử Ép Quá Khớp Trên 1 Batch (Level-0 Single-Batch Toy Overfit)
Đây là **kỷ luật tối thượng của kỹ thuật Deep Learning** mà V1 đã bỏ qua:
- Chọn đúng **1 video clip** chứa đúng 1 sự kiện.
- Huấn luyện mô hình trên duy nhất clip đó trong $50 - 100$ epochs với kích thước mạng đầy đủ.
- **Tiêu chuẩn vượt qua:**
  1. Train Loss bắt buộc phải giảm đơn điệu và tiến về sát $0$ ($\mathcal{L} < 0.01$).
  2. Điểm xác suất của sự kiện thật bắt buộc phải đạt $> 0.95$.
  3. Mốc thời gian dự đoán bắt buộc phải trùng khít với nhãn ($|\Delta t| < 0.05\text{s}$).
- **Nguyên lý:** *Nếu mô hình với hàng triệu tham số không thể ghi nhớ hoàn hảo một mẫu dữ liệu duy nhất, điều đó chứng minh toán học của hàm loss hoặc kiến trúc mạng đã bị lỗi (broken gradient). Đẩy một mô hình trượt bài kiểm tra này lên tập dữ liệu lớn chỉ là hành vi lãng phí điện năng vô nghĩa.*

---

### Bước 4: Thử Thách Điểm Cực Trị Số Học (Numerical Stress-Testing Under Mixed Precision)
Tại sao Epoch 2, 4, 5 lại văng `Train Loss: inf`? Vì mạng chưa từng được kiểm tra phản ứng trước các giá trị cực trị:
- Đặt câu hỏi:
  - Khi $\hat{p} \to 0$, phép tính $\ln(\hat{p})$ có được bảo vệ bằng $\epsilon = 10^{-7}$ không?
  - Khi dự đoán phương sai $\hat{\sigma}^2 = \exp(s)$, nếu $s = 89$ thì $\exp(89) = 2.4 \times 10^{38}$ (tràn số FP32) và $\exp(12) = 162.754$ (tràn số FP16 cực đại là $65.504$)!
- **Kỷ luật:** Mọi hàm phi tuyến nhạy cảm ($\exp, \ln, \div$) bắt buộc phải có cơ chế **kẹp biên (clamp)** cứng trước khi tính toán.

---

### Bước 5: Cân Bằng Phân Phối Giữa Huấn Luyện Và Suy Luận (Calibration & Dynamic Thresholding)
- Không bao giờ được phép copy một ngưỡng cứng từ bài báo khác (như `threshold = 0.45` hay `NMS = 0.35`) áp vào mô hình của mình.
- Sau khi huấn luyện xong, việc đầu tiên phải làm là: **Vẽ biểu đồ phân phối điểm tin cậy (Confidence Histogram) trên tập Validation**:
  - Điểm của sự kiện thật tập trung ở đâu? (Nếu tập trung ở $0.10 - 0.20$ thì ngưỡng lọc phải đặt ở $0.08$).
  - Điểm của mẫu nền tập trung ở đâu? (Nếu tập trung ở $< 0.03$).
- Ngưỡng lọc phải được thiết lập dựa trên thực tế phân phối của chính mô hình, chứ không phải dựa trên kỳ vọng chủ quan.

---

## 📜 PHẦN 3: BẢN TUYÊN NGÔN NGUYÊN TẮC THIẾT KẾ PIPELINE (THE 5 COMMANDMENTS)

Để bảo đảm mọi thế hệ kiến trúc tiếp theo (từ V2 trở đi) luôn vững vàng, toàn bộ nhóm nghiên cứu phải khắc cốt ghi tâm **5 Nguyên Tắc Bất Biến**:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                      5 NGUYÊN TẮC BẤT BIẾN KHI THIẾT KẾ PIPELINE                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 1. NGUYÊN TẮC TỐI GIẢN RÀNG BUỘC (Occam's Constraint Razor):                           │
│    Bắt đầu từ 1 hàm loss duy nhất. Chỉ thêm loss thứ 2 khi chứng minh được sự cần      │
│    thiết và không gian nghiệm của chúng tương thích. Giải quyết bài toán bằng CẤU TRÚC │
│    mạng luôn luôn bền vững hơn giải quyết bằng HÀM LOSS PHẠT.                          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 2. NGUYÊN TẮC BẤT BIẾN VẬT LÝ PHẦN CỨNG (Hardware Invariant):                          │
│    Bất kỳ thiết kế nào vi phạm phép tính nhẩm thời gian thực và băng thông VRAM        │
│    đều bị coi là rác thải kỹ thuật, phải loại bỏ ngay tại bàn vẽ.                     │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 3. NGUYÊN TẮC HIỆN THỰC HÓA THEO THANG BẬC (Phased Bottom-Up):                        │
│    Toy Overfit (1 batch) -> Minimal Baseline -> Thêm từng module đơn lẻ -> Scale up.   │
│    Tuyệt đối cấm đoán cách làm "Big Bang" đẩy toàn bộ hệ thống khổng lồ lên chạy một lần.│
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 4. NGUYÊN TẮC TÁCH RỜI TRÁCH NHIỆM (Architectural Decoupling):                         │
│    Khâu trích xuất đặc trưng không gian nặng nề phải được tách rời khỏi khâu lập luận  │
│    thời gian. Mỗi pixel chỉ đi qua mạng nặng đúng 1 lần duy nhất ($O(1)$).             │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ 5. NGUYÊN TẮC KHẮC KỶ SỐ HỌC (Numerical Stoicism):                                     │
│    Luôn giả định rằng gradient sẽ tìm cách phá hủy mô hình. Luôn có epsilon, luôn kẹp  │
│    clamp dải biến thiên, luôn clip gradient và kiểm tra assertion bẫy NaN/Inf ở từng   │
│    bước cập nhật.                                                                      │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## ✅ PHẦN 4: BẢNG KIỂM TRA SÁT HẠCH TRƯỚC KHI BẤM CHẠY HUẤN LUYỆN (PRE-FLIGHT CHECKLIST)

Trước khi kích hoạt bất kỳ lệnh huấn luyện chính thức nào trên GPU, kỹ sư chịu trách nhiệm bắt buộc phải tích đủ **10 điểm kiểm tra** sau:

| STT | Câu hỏi sát hạch | Bằng chứng bắt buộc phải xuất trình | Đạt / Không |
| :---: | :--- | :--- | :---: |
| **1** | Đã làm phép tính Fermi về tốc độ suy luận (FPS) chưa? | Bảng tính số phép tính forward/giây $\times$ thời gian trễ $< 1.000\text{ms}$. | [ ] |
| **2** | Đã chạy thử nghiệm Level-0 Overfit trên 1 batch chưa? | Biểu đồ Train Loss chạm đáy $\le 0.01$ trong 50 epochs trên 1 video mẫu. | [ ] |
| **3** | Các hàm loss có mâu thuẫn vật lý hoặc xung đột gradient không? | Bằng chứng chứng minh các loss cùng pha, hoặc các mục tiêu đã được giải bằng cấu trúc. | [ ] |
| **4** | Phép chia trong hàm loss có bị loãng bởi mẫu âm không? | Mẫu số chuẩn hóa là $N_{\text{pos}}$ thay vì $N_{\text{total}}$. | [ ] |
| **5** | Đã cấu hình trọng số bù trừ mất cân bằng lớp chưa? | Vector $\alpha_c$ được tính toán động từ phân phối thực tế thay vì mảng số 1. | [ ] |
| **6** | Các hàm $\exp()$ và $\ln()$ có bị nguy cơ tràn số FP16 không? | Đã kẹp `clamp(-4, 4)` cho log-variance và cộng $\epsilon = 10^{-7}$ cho logit. | [ ] |
| **7** | Đã kích hoạt Gradient Clipping chưa? | Mã nguồn có `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`. | [ ] |
| **8** | Có đoạn code nào làm mất thông tin tọa độ không gian không? | Đã có cơ chế bảo toàn bố cục sân (Spatial Grid / CoordConv) thay vì sum pooling mù quáng. | [ ] |
| **9** | Có cơ chế bẫy dừng khẩn cấp khi gặp `NaN` hoặc `Inf` không? | Có assertion `torch.isfinite(loss).all()` ngắt ngay lập tức ở step đầu tiên. | [ ] |
| **10** | Ngưỡng suy luận (Inference Threshold) có được hiệu chuẩn sau train không? | Cam kết không hardcode threshold; chỉ chọn threshold sau khi soi histogram validation. | [ ] |

---

### Lời Kết:
Thất bại của Event Extractor V1 là một bài học đắt giá nhưng vô cùng quý báu. Nó giúp dự án `SoccerCommentator` chuyển mình từ lối tư duy **"chắp vá lý thuyết cảm tính"** sang phong cách **"kỹ thuật thực chứng khắc kỷ"**. Toàn bộ tài liệu này sẽ là kim chỉ nam bất biến cho việc hiện thực hóa và kiểm chứng thế hệ kiến trúc V2.

