# TÀI LIỆU XÁC ĐỊNH VẤN ĐỀ CỐT LÕI (PROBLEM FORMULATION) V5
## BÁO CÁO GIẢI PHẪU SỰ SỤP ĐỔ CỦA HỆ THỐNG V5 (DELTALAB + E2E-SPOT) & ĐỊNH HƯỚNG BƯỚC CHUYỂN DỊCH V6
**Dự án:** Soccer Dense Video Captioning (SDVC) – VNU-Lab  
**Đối tượng phân tích:** Hệ thống v5 (`05_DeLTA_E2ESpot_V5_Clean_Architecture`)  
**Tài liệu đối soát:** `loss.md`, `KIENTRUC_LOGIC_DELTALAB_E2ESPOT_V5.md`, Paper 2207 (`2207.10213v1.md`), EDA `soccernet_caption_all_annotations`  
**Ngày lập:** 20/11/2026  

---

## MỤC LỤC
1. [Hiện trạng thực nghiệm: Thảm họa suy sụp chỉ số của v5](#1-hiện-trạng-thực-nghiệm-thảm-họa-suy-sụp-chỉ-số-của-v5)
2. [Giải mã "Vách đá NMS" (The NMS Cliff): Tại sao mô hình không thể vượt qua ngưỡng 0.50?](#2-giải-mã-vách-đá-nms-the-nms-cliff)
3. [Khám nghiệm tử thi kiến trúc: Tội đồ mang tên "Temporal Pooling"](#3-khám-nghiệm-tử-thi-kiến-trúc-tội-đồ-mang-tên-temporal-pooling)
4. [Sự khác biệt bản chất: Tại sao Baidu sống sót với Q-Former còn E2E-Spot lại chết?](#4-sự-khác-biệt-bản-chất-baidu-vs-e2e-spot-features)
5. [Mổ xẻ sụp đổ ngôn ngữ: Tại sao Beam Search + Repetition Penalty vẫn Mode Collapse?](#5-mổ-xẻ-sụp-đổ-ngôn-ngữ-mode-collapse)
6. [Thực tế Ground Truth chú giải và Nguy cơ từ các giả định sai lầm](#6-thực-tế-ground-truth-chú-giải)
7. [Kết luận khoa học & Yêu cầu tiên quyết cho Kiến trúc v6](#7-kết-luận-khoa-học--yêu-cầu-cho-v6)

---

## 1. HIỆN TRẠNG THỰC NGHIỆM: THẢM HỌA SUY SỤP CHỈ SỐ CỦA V5

Sau khi hệ thống v4 bộc lộ các khiếm khuyết nghiêm trọng (Spotting bùng nổ 152 pha/trận, 96.7% câu bị co cụm vào 2 mẫu câu còi hết hiệp và thay người), phiên bản v5 đã được thiết kế với kỳ vọng khắc phục triệt để bằng cách:
- Đưa vào khối **Q-Former (8 Learnable Query Tokens)** để nén chuỗi 60 frames (30s @ 2 FPS).
- Triển khai **Two-Stage Pre-training** (Pre-train Visual Adapter + Q-Former trên Spotting trước khi chuyển sang Captioning).
- Thay thế Greedy Decoding bằng **Beam Search ($k=3$) + Repetition Penalty (1.2)**.

Tuy nhiên, kết quả đánh giá chính thức trên tập kiểm thử độc lập cho thấy **v5 không những không cải thiện mà còn suy sụp toàn diện ("siêu siêu nát")**, đặc biệt ở chất lượng ngôn ngữ sinh ra:

| Hệ thống / Chỉ số | Spotting mAP@5s | Precision@30s | Recall@30s | SDVC BLEU-4 | SDVC CIDEr | SDVC METEOR | Mức độ trùng lặp văn bản |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline SoccerNet (2304)** | 4.46% | -- | -- | **25.75%** | **0.3728** | 25.10% | Phân tán tự nhiên |
| **DeLTA Lab Gốc (Baidu)** | 9.09% | 61.20% | 64.50% | **25.06%** | **0.3775** | **25.66%** | Đa dạng cao |
| **E2E-Spot v4 (Clean)** | 10.50% | 45.07% | 77.81% | 14.04% | 0.2398 | 21.05% | 96.7% co vào 2 câu |
| **E2E-Spot v5 (Clean)** | **8.12%** | **35.86%** | **56.52%** | **2.97%** ⚠️ | **0.0624** ⚠️ | 20.14% | **76.8% sinh đúng 1 câu duy nhất** (126/164 lần) |

> ⚠️ **Nghịch lý nghiêm trọng:** Dù quá trình huấn luyện đã kéo dài tới 15–20 epochs và Loss hội tụ rất sâu (Stage 2 Captioning Train Loss = $0.3160$, Val Loss = $0.4200$; Stage 3 Spotting Train Loss = $0.3870$, Val Loss = $0.3993$ trong `loss.md`), điểm CIDEr lại rơi tự do từ $0.2398$ xuống mức gần bằng 0 ($0.0624$), và BLEU-4 chạm đáy $2.97\%$.

---

## 2. GIẢI MÃ "VÁCH ĐÁ NMS" (THE NMS CLIFF)

Trong nhật ký kiểm thử quét ngưỡng NMS của v5 (`loss.md`, dòng 113–131), một hiện tượng bất thường mang tính cấu trúc đã xuất hiện:

```text
========================================================================================
Ngưỡng (Threshold)   | Precision@30s    | Recall@30s       | F1-Score       | Số pha/trận 
========================================================================================
tau = 0.20           | 26.12          % | 95.50          % | 41.02        % | 293.8     
tau = 0.35           | 27.00          % | 94.79          % | 42.03        % | 282.2     
tau = 0.45           | 30.92          % | 71.49          % | 43.17        % | 185.8     
tau = 0.46           | 32.83          % | 65.55          % | 43.75        % | 160.5     
tau = 0.47           | 35.86          % | 56.52          % | 43.88        % | 126.7     <-- [Điểm cắt tự nhiên v5]
tau = 0.48           | 41.45          % | 42.58          % | 42.00        % | 82.6      
---------------------------------------------------------------------------------------- [VÁCH ĐÁ NMS]
tau = 0.49           | 50.86          % | 7.20           % | 12.61        % | 11.4      
tau = 0.50           | 53.74          % | 1.07           % | 2.10         % | 1.6       <-- [SỤP ĐỔ HOÀN TOÀN]
tau = 0.55           | 57.58          % | 0.51           % | 1.02         % | 0.7       
tau = 0.60           | 60.00          % | 0.16           % | 0.32         % | 0.2       
tau = 0.70           | 0.00           % | 0.00           % | 0.00         % | 0.0       
========================================================================================
```

### Phân tích hiện tượng:
1. **Biên độ tự tin bị bóp nghẹt dưới 0.48:**
   - Tại $\tau = 0.47$, mô hình cho F1 cực đại ($43.88\%$), nhưng sinh tới **126.7 pha bóng/trận** (gấp hơn 3 lần số pha bóng thực tế ~40 pha).
   - Chỉ cần tăng ngưỡng thêm đúng $0.03$ (từ $0.47$ lên $0.50$), **Recall sụp đổ 53 lần** (từ $56.52\%$ rơi tự do xuống $1.07\%$), và số pha bóng còn lại đúng $1.6$ pha/trận!
   - Tại các ngưỡng chuẩn mực thông thường ($\tau \ge 0.60$), Recall tiệm cận về 0.

2. **Bản chất của vách đá:**
   - Mô hình hoàn toàn **bất lực trong việc đưa ra xác suất $> 0.50$ cho các hành động thực tế**.
   - Mọi logit phân loại của hành động dương tính đều bị kẹp chặt trong khoảng hẹp $[0.45, 0.48]$.
   - Đây **không phải lỗi điều chỉnh tham số (hyperparameter tuning)**, mà là bằng chứng thép cho thấy: **Đặc trưng đưa vào đầu phân loại đã bị triệt tiêu năng lượng, mất tính phân tách giữa nền và hành động.**

---

## 3. KHÁM NGHIỆM TỬ THI KIẾN TRÚC: TỘI ĐỒ MANG TÊN "TEMPORAL POOLING"

### 3.1. Đối chiếu trực tiếp với Paper 2207 (E2E-Spot)
Trong bài báo nền tảng của E2E-Spot (*"End-to-End Action Spotting with Modern Recurrent Architectures"*, ECCV 2022, Section 3.1 & 3.2), các tác giả đã phát biểu nguyên lý thiết kế tối thượng:

> *"**Omission of temporal pooling:** Existing methods apply temporal pooling (e.g., temporal convolution with stride > 1, max pooling, average pooling, or attention pooling) to reduce the temporal dimension before classification. However, we argue that **temporal pooling blurs the exact boundary and destroys the temporal resolution** required for precise action spotting. Our model produces predictions at the exact frame rate without any temporal downsampling or pooling."*

### 3.2. Sai lầm chí mạng trong thiết kế v5:
Bất chấp cảnh báo rõ ràng từ Paper 2207, hệ thống v5 đã áp dụng kiến trúc:
$$\text{Input: } X \in \mathbb{R}^{60 \times 736} \xrightarrow{\text{Adapter}} \mathbb{R}^{60 \times 768} \xrightarrow{\text{Q-Former (8 Queries)}} \bar{Z} \in \mathbb{R}^{8 \times 768}$$

Cơ chế này thực chất là một dạng **Temporal Attention Pooling** (Gộp đặc trưng thời gian qua trọng số chú ý). Hậu quả vật lý:
- Trong một cửa sổ 30 giây (60 frames @ 2 FPS), thời điểm tác động thực sự của một pha bóng (cú sút, pha xoạc, đánh đầu) **chỉ diễn ra chớp nhoáng trong 1 đến 2 frames**.
- **58 frames còn lại** là khoảng thời gian tĩnh: cầu thủ chạy đà, đi bộ, nhìn bóng, hoặc sân cỏ trống.
- Khi 8 Query Tokens của Q-Former thực hiện Cross-Attention trên toàn bộ 60 frames:
  $$\text{Query}_j = \sum_{t=1}^{60} \alpha_{j, t} \cdot \text{Frame}_t$$
- Dù phân phối trọng số $\alpha$ có cố gắng tập trung đến đâu, 8 Query Tokens vẫn bị cưỡng bức hấp thụ nhiễu từ 58 frames nền.
- **Hệ quả "Bộ lọc thông thấp" (Low-pass Filter):** Cú va chạm sắc nhọn (sharp kinematic spike) tại frame $t^*$ bị hòa tan hoàn toàn vào nền cỏ. Năng lượng đặc trưng bị pha loãng (feature dilution).
- Vì đặc trưng bị cào phẳng, đầu phân loại Spotting không thể đẩy logit lên cao $\implies$ Tạo ra Vách đá NMS tại $\tau = 0.48$.

---

## 4. SỰ KHÁC BIỆT BẢN CHẤT: BAIDU VS. E2E-SPOT FEATURES

Một câu hỏi lớn được đặt ra: *Tại sao DeLTA Lab gốc sử dụng Q-Former trên Baidu features thì thành công (BLEU-4 25.06%, CIDEr 0.3775), còn áp dụng lên E2E-Spot lại sụp đổ?*

Bảng so sánh cơ chế dưới đây vạch trần sự xung đột kiến trúc:

| Tiêu chí so sánh | Baidu Features (DeLTA Lab Gốc) | E2E-Spot Features (Hệ thống v5) |
| :--- | :--- | :--- |
| **Bản chất biểu diễn** | **Global Semantic Embedding** (8.576d). Kết hợp ResNet tĩnh (chứa rõ áo đấu, cờ góc, khung thành) + TSN + VGGish âm thanh. | **Kinematic Motion Derivative** (736d). Trích xuất từ RegNet + GSM + Bi-GRU. Không có thực thể tĩnh, không có âm thanh. |
| **Cơ chế thời gian** | Được trích xuất độc lập theo từng giây (1 FPS). Các vector rời rạc, chưa có liên kết thời gian dài hạn. | **Bản thân Bi-GRU đã nén toàn bộ thời gian!** Vector tại frame $t$ ($f_t = [h_t^f, h_t^b]$) đã mang sẵn ngữ cảnh quá khứ ($1 \to t$) và tương lai ($t \to T$). |
| **Tác động của Q-Former** | **Hợp lý**: 8 Queries giúp gom các thực thể rời rạc từ 30 vector thành bối cảnh hoàn chỉnh. | **Dư thừa & Phá hoại**: Ép một chuỗi đã nén ngữ cảnh thời gian qua thêm một tầng gộp thời gian nữa $\to$ Nhiễu chồng nhiễu, xóa sổ xung lực cực trị. |
| **Tín hiệu cung cấp cho GPT-2** | Cung cấp tên sự kiện, bối cảnh sân cỏ, tiếng còi $\implies$ GPT-2 có đủ "manh mối thị giác" để phân biệt các pha bóng. | Cung cấp một vector trung bình nhạt nhòa $\implies$ Mọi pha bóng từ sút đến phạm lỗi đều biến thành cùng một mẫu vector giống nhau. |

---

## 5. MỔ XẺ SỤP ĐỔ NGÔN NGỮ: TẠI SAO BEAM SEARCH VẪN MODE COLLAPSE?

Ở v5, nhóm nghiên cứu kỳ vọng Beam Search ($k=3$) và Repetition Penalty ($1.2$) sẽ dập tắt hiện tượng Mode Collapse của v4. Nhưng thực tế:
- **76.8% số câu sinh ra** (126 trên 164 dự đoán) bị đông cứng vào một khuôn mẫu duy nhất:  
  > *"[PLAYER] ([TEAM]) attempts to find his teammate with a pass, but the opposition's defence is alert to the danger and makes a clearance."*

### Nguyên nhân khoa học:
1. **Sự sụp đổ liên kết điều kiện thị giác (Visual Conditioning Collapse):**
   - Khi Q-Former phát ra các vector $\bar{Z}$ gần như đồng nhất giữa clip này và clip khác (do bị pha loãng thời gian), điều kiện thị giác đưa vào GPT-2 trở nên vô giá trị ($p(W \mid Z) \approx p(W)$).
   - GPT-2 rơi vào trạng thái "mù thị giác". Trong quá trình Cross-Entropy Loss giảm từ $1.47 \to 0.31$, mô hình thực chất chỉ đang học thuộc phân phối xác suất tiền nghiệm của tập văn bản (Language Prior Shortcut).
2. **Ảo tưởng về Beam Search:**
   - Beam Search và Repetition Penalty chỉ có tác dụng ngăn chặn **việc lặp từ trong nội bộ một câu** (Intra-sentence repetition).
   - Nếu điều kiện đầu vào $Z$ không mang thông tin phân biệt, điểm số xác suất tích lũy của câu mẫu phổ biến nhất trong kho ngữ liệu vẫn luôn cao nhất ở mọi chùm tìm kiếm $\implies$ **Inter-sample Mode Collapse** (Toàn bộ các clip khác nhau đều hội tụ về cùng một câu văn có tần suất cao nhất).

---

## 6. THỰC TẾ GROUND TRUTH CHÚ GIẢI VÀ NGUY CƠ TỪ CÁC GIẢI PHÁP SAI LẦM

Khi phân tích tập chú giải `soccernet_caption_all_annotations` (Ground Truth chính thức của SoccerNet-Caption), chúng tôi rút ra các đặc tính sống còn:

1. **Độ trễ chú giải (Annotation Latency):**
   - Người bình luận gõ câu bình luận sau khi tình huống bóng diễn ra từ **2 đến 5 giây**.
   - Mốc thời gian $t_{\text{gt}}$ trong file chú giải không bao giờ trùng khít tuyệt đối với khoảnh khắc chân chạm bóng.
2. **Cấu trúc ngôn ngữ tự nhiên:**
   - Độ dài câu biến thiên từ 5 đến 93 từ (trung vị **19 từ/câu**).
   - Khoảng cách thời gian $\Delta t$ giữa các câu có trung vị là **27 giây** (25% các câu xuất hiện cách nhau $\le 13$ giây).
   - Đây là các dòng tự sự tự nhiên của bình luận viên thể thao, **hoàn toàn không tuân theo cấu trúc 4-khuôn mẫu cứng nhắc** `[Subject] [Action] [Object] [Outcome]`.
3. **Cạm bẫy "Bơm nhãn cứng vào Prompt" (Hard Semantic Prompting):**
   - Đề xuất bơm nhãn dự đoán từ Spotting vào Prompt GPT-2 (ví dụ: `Action: Corner -> [PLAYER]...`) là một sai lầm chết người.
   - Khi Spotting có Precision chỉ đạt $35.86\%$, việc bơm nhãn sai sẽ gây ra hiện tượng **Ảo giác dây chuyền (Cascading Hallucination)**: Video là một pha xoạc bóng nhưng mô hình lại bình luận về quả đá phạt góc chỉ vì nhãn bị gán sai!
   - Ngoài ra, $62.7\%$ các câu trong thực tế là các tình huống mở (open play, chuyền bóng, kiểm soát) không nằm trong 17 nhãn cứng của Spotting.

---

## 7. KẾT LUẬN KHOA HỌC & YÊU CẦU TIÊN QUYẾT CHO KIẾN TRÚC V6

### 7.1. Kết luận dứt khoát
> **Kiến trúc v5 (dùng Q-Former gom cửa sổ 60 frames của E2E-Spot) là SAI VỀ MẶT BẢN CHẤT LÝ THUYẾT.**  
> Không thể vá víu v5 bằng cách tinh chỉnh learning rate hay thay đổi hàm loss, bởi vì thao tác Temporal Pooling trực tiếp phá hủy bản chất xung lực cực trị của vector E2E-Spot.

### 7.2. Tuyên ngôn thiết kế cho Hệ thống v6 (Pure Frame-wise Pipeline)

1. **XÓA BỎ HOÀN TOÀN TEMPORAL POOLING (Zero Temporal Pooling):**
   - Trả lại nguyên bản Paper 2207: Khâu Spotting phải dự đoán trực tiếp trên từng frame đơn lẻ qua Linear Head ($W \cdot f_t + b$), không trượt cửa sổ nén, không gộp thời gian.
2. **ĐỊNH VỊ ĐƠN ĐIỂM (Single Anchor Extraction):**
   - Không đưa cả cửa sổ 60 frames vào khâu sinh bình luận.
   - Khi Spotting định vị được đỉnh sóng tại frame $t^*$ (hoặc lấy mốc $t^*$ từ Ground Truth khi huấn luyện), **chỉ trích xuất duy nhất 1 vector $f_{t^*} \in \mathbb{R}^{736}$ tại khoảnh khắc xung lực cực đại**.
3. **CHIẾU KHÔNG GIAN ĐIỂM (Point-wise Spatial Expansion Projector):**
   - Vấn đề chuyển tiếp sang GPT-2 là bài toán khỏa lấp khoảng cách biểu diễn (Modality Gap), không phải bài toán thời gian.
   - Sử dụng một mạng MLP 2 tầng độc lập để chiếu không gian từ $1 \text{ vector } (736d)$ thành $M$ tokens tiền tố thị giác ($M \times 768d$) đưa thẳng vào GPT-2.
4. **BẢO TOÀN TÍNH ĐA DẠNG NGÔN NGỮ TỰ NHIÊN:**
   - Loại bỏ các khuôn mẫu nhãn cứng; huấn luyện bộ chuyển đổi thị giác trực tiếp trên phân phối từ vựng tự nhiên của bình luận bóng đá.
   - Giải mã với cơ chế cân bằng giữa tính chọn lọc và độ ngẫu nhiên có kiểm soát.