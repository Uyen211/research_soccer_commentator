# 📑 BÁO CÁO TỔNG QUAN KIẾN TRÚC & PHÂN TÍCH CHUYÊN SÂU CÁC THẤT BẠI THỰC NGHIỆM TỪ V3 ĐẾN V6
## DỰ ÁN: SOCCER DENSE VIDEO CAPTIONING (E2E-SPOT + GPT-2)

> [!WARNING]
> **LƯU Ý QUAN TRỌNG VỀ GIÁ TRỊ THAM KHẢO (LỊCH SỬ):**  
> Toàn bộ các thực nghiệm từ **v3 đến v6** dưới đây đều chạy trên **bộ đặc trưng E2E-Spot cũ bị trích xuất sai** (gắn nhầm GSM tại `conv2` làm rớt `169/415` tensors = `40.7%` trọng số, làm tròn `FPS=2.0` gây trôi `108s` cuối hiệp, và không gối đầu 50%). Do đó, **kết quả định lượng của v3–v6 chỉ có mức độ tham khảo rất thấp** (chỉ dùng để rút kinh nghiệm về pipeline/NMS/ánh xạ nhãn), **không phản ánh năng lực thực sự của E2E-Spot chuẩn** sau khi đã trích xuất lại.

> **Mục đích tài liệu:** Tổng kết toàn diện hành trình phát triển kiến trúc mô hình từ phiên bản v3, v4, v5 đến v6; giải phẫu bản chất từng thất bại thực nghiệm (Failure Modes), chu trình "sửa lỗi $\to$ cải tiến $\to$ sụp đổ mới", cùng bảng ma trận đối chiếu định lượng và bài học khoa học rút ra cho phân hệ E2E-Spot.

---

## I. TỔNG QUAN KIẾN TRÚC TỪNG PHIÊN BẢN (V3 $\to$ V6)

```text
       ┌───────────┐         ┌───────────┐         ┌───────────┐         ┌───────────┐
       │ Version 3 │         │ Version 4 │         │ Version 5 │         │ Version 6 │
       └─────┬─────┘         └─────┬─────┘         └─────┬─────┘         └─────┬─────┘
             │                     │                     │                     │
┌────────────┴──────────┐ ┌────────┴───────────┐ ┌───────┴───────────┐ ┌───────┴───────────┐
│ • Linear Adapter      │ │ • Linear Adapter   │ │ • Two-Stage Train │ │ • Pure Frame-wise │
│ • Q-Former (8 queries)│ │ • Q-Former         │ │   (From Scratch)  │ │   (No Temp Pooling)│
│ • CrossEntropyLoss    │ │ • MultiClass Focal │ │ • Gaussian NMS    │ │ • Single Anchor   │
│ • LoRA / GPT-2 Medium │ │ • Full GPT-2 Base  │ │ • Clean 17 Actions│ │ • Channel Query    │
│ • Stride = 30s        │ │ • Greedy Decoding  │ │ • Beam Search k=3 │ │   Resampler (M=4) │
│                       │ │ • Stride = 4s/30s  │ │ • Repetition Pen. │ │ • 2-Phase Training│
└───────────────────────┘ └────────────────────┘ └───────────────────┘ └───────────────────┘
```

### 1. Kiến trúc Version 3 (`03_DeLTA_Lab_E2ESpot_FullGrid_LoRA_Benchmark`)
* **Mục tiêu**: Thử nghiệm tích hợp đặc trưng E2E-Spot ($736d$, 2 FPS) vào mô hình DeLTA Lab gốc nguyên bản.
* **Đầu vào**: Cửa sổ 30 giây ($60 \text{ frames} \times 736d$).
* **Nhánh Spotting**: Head phân loại 17 lớp hành động thể thao + 1 lớp Background, huấn luyện bằng hàm mất mát chuẩn `CrossEntropyLoss`.
* **Nhánh Captioning**:
  - Khối thích ứng thị giác: `Linear(736, 768) + LayerNorm + GELU`.
  - Bộ gộp thời gian: Q-Former 4 tầng Transformer Decoder với 8 Query Tokens học được.
  - Mô hình ngôn ngữ: `gpt2-medium` (355M tham số) áp dụng kỹ thuật tinh chỉnh tham số hiệu quả **LoRA** (Low-Rank Adaptation) trên các tầng Attention.
* **Bộ giải mã**: Beam Search.

### 2. Kiến trúc Version 4 Clean (`04_DeLTA_E2ESpot_Clean_Architecture`)
* **Mục tiêu**: Xây dựng kiến trúc "Clean Architecture", giải quyết triệt để lỗi mất cân bằng dữ liệu của lớp Background và ánh xạ nhãn.
* **Nhánh Spotting**:
  - Thay `CrossEntropyLoss` bằng `MultiClassFocalLoss` ($\gamma=2.0, \alpha_0=0.25$) để triệt tiêu 99% gradient của các khung hình nền (Background).
  - Đầu phân loại Two-Stage MLP Head: `Linear(6144, 512) -> LayerNorm -> GELU -> Dropout -> Linear(512, 18)`.
  - Quét tìm cực trị: Dùng `torch.nn.functional.max_pool1d` tìm mọi cực đại địa phương trên xác suất có hành động $1 - p_0 > 0.60$.
* **Nhánh Captioning**:
  - Bỏ LoRA, chuyển sang **Full Finetuning GPT-2 Base** (124M tham số). Cấy chuyển 100% trọng số ngôn ngữ đã học từ checkpoint Baidu `deltalab-result2`.
  - Bộ giải mã: **Greedy Decoding (`top_k=1`)**.
* **Đo lường**: Tích hợp module PrecisionTimer đo đạc độ trễ toàn trình chuẩn hóa $M_0 \to M_5$.

### 3. Kiến trúc Version 5 Clean (`05_DeLTA_E2ESpot_Clean_TwoStage_v5`)
* **Mục tiêu**: Tự chủ và độc lập 100% (huấn luyện từ đầu - from scratch, không dùng bất kỳ checkpoint nạp sẵn nào của Baidu), giải phẫu và tái lập chuẩn xác mã nguồn vô địch của DeLTA Lab.
* **Thanh lọc dữ liệu**: Loại bỏ 100% các câu mô tả bóng chết rỗng nhãn trong `Labels-caption.json`, chỉ nạp các cặp video - text thuộc danh mục 17 hành động bóng đá chính quy.
* **Huấn luyện Two-Stage Pre-training**:
  - *Stage 1 (Pre-training Visual)*: Huấn luyện Adapter + Q-Former trên tác vụ Spotting với 17 lớp để 8 queries học gom tụ cử động.
  - *Stage 2 (Captioning)*: Chuyển giao toàn bộ trọng số Visual Encoder đã hội tụ sang GPT-2, huấn luyện phân tầng tốc độ học ($10^{-4}$ cho Visual, $10^{-5}$ cho GPT-2).
* **Suy luận Spotting & NMS**:
  - Bước trượt mịn `stride=1` (0.5s), `off=15s` (bảo đảm mốc $t$ luôn ở giữa cửa sổ 30s).
  - Làm mịn đường cong xác suất bằng **Temporal Gaussian Smoothing Kernel**.
  - Thuật toán **Greedy Peak Suppression NMS** (`while max >= thresh` gán `-1` cho toàn bộ vùng $\pm 15s$) dựa trên xác suất lớp thực $p_{\text{class}} = \max_{c \in \{1..17\}} p_c$.
* **Giải mã Captioning**: Thay Greedy Decoding bằng **Beam Search ($k=3$)** kết hợp **Repetition Penalty ($1.2$)** và **No-repeat n-gram ($3$)**.

### 4. Kiến trúc Version 6 Module 2 (`06_Colab_E2ESpot_Module2_ChannelResampler_Captioning`)
* **Mục tiêu**: Đột phá triệt để — Loại bỏ hoàn toàn Temporal Pooling / Q-Former vì nhận định Bi-GRU của E2E-Spot đã tự mang ngữ cảnh thời gian toàn trận.
* **Single Anchor Representation**: Không dùng cửa sổ 30s; chỉ trích xuất **duy nhất 1 vector $f_{t^*} \in \mathbb{R}^{736}$** tại frame cực trị va chạm.
* **Channel-wise Query Resampler (Module 2)**:
  - Khởi tạo $M=4$ Learnable Queries tương tác với đúng 1 vector $f_{t^*}$ thông qua Multi-Head Cross-Attention và Multi-Head Self-Attention trên kênh đặc trưng (mô phỏng kiến trúc Perceiver Resampler / Flamingo).
  - Sinh ra $M$ visual pseudo-tokens: $Z_{\text{vis}} \in \mathbb{R}^{M \times 768}$.
* **Hàm mất mát kép (Dual Optimization Objective)**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + 0.5 \cdot \mathcal{L}_{\text{orth}}$$
  với $\mathcal{L}_{\text{orth}}$ là Orthogonal Query Loss ép góc Cosine giữa các query tokens tiến về 0 (vuông góc 90 độ), chống hiện tượng Query Degeneracy.
* **Chiến lược huấn luyện 2 Pha Decoupled**:
  - *Pha 2A (Frozen GPT-2 Warmup)*: Khóa cứng 100% GPT-2, chỉ huấn luyện Module 2 bằng nguồn giám sát văn bản + ràng buộc trực giao để Module 2 học "nói ngôn ngữ của GPT-2".
  - *Pha 2B (Joint Differential Finetuning)*: Mở khóa finetune toàn mạng với tốc độ học phân tầng ($10^{-4}$ cho Module 2, $10^{-5}$ cho GPT-2).
* **Đánh giá**: Thực hiện ở chế độ **Oracle Captioning** (đo lường chất lượng sinh câu trực tiếp trên các mốc thời gian sự kiện chuẩn Ground Truth).

---

## II. GIẢI PHẪU CHI TIẾT LÝ DO THẤT BẠI CỦA TỪNG PHIÊN BẢN

```
[v3] Lệch nhãn âm thầm (Silent Drop), mất >80% mẫu dương
  │
  ├─► CẢI TIẾN Ở v4: Map nhãn 100% + Focal Loss + Greedy Decoding
  │
[v4] THẤT BẠI: Bùng nổ 152 events/trận + Mode Collapse 96.7% (chỉ ra 2 câu còi & thay người)
  │
  ├─► CẢI TIẾN Ở v5: Two-Stage from scratch + Gaussian NMS + Beam Search k=3 + Repetition Pen.
  │
[v5] THẤT BẠI: "Vách đá NMS" (Recall rơi 53 lần tại tau=0.5) + Mode Collapse 76.8% (Bleu-4 còn 2.97%)
  │
  ├─► CẢI TIẾN Ở v6: Bỏ Q-Former, Single Anchor 1 frame + Channel Resampler + Orthogonal Loss + 2 Pha
  │
[v6] THẤT BẠI: Distinct-2 chỉ 1.46%, Bleu-4 kẹt cứng ở 2.86%, văn bản vẫn lặp lại các câu chuyền bóng!
```

### 1. Version 3: Thất bại vì "Lỗi lệch nhãn âm thầm" (Silent Drop)
* **Bản chất lỗi**:
  - File chú thích `Labels-caption.json` chứa các icon tag viết thường ngắn gọn: `['y-card', 'r-card', 'soccer-ball', 'corner', 'substitution', 'penalty', '']`.
  - Code v3 định nghĩa từ điển ánh xạ dạng Title Case: `EVENT_DICT = {"Yellow card": 0, "Red card": 1, "Goal": 2, ...}` và chuyển về chữ thường dạng `"yellow card"`, `"red card"`, `"goal"`.
  - Khi so khớp: `"y-card" != "yellow card"`, `"r-card" != "red card"`, `"soccer-ball" != "goal"` $\implies$ Toàn bộ bị bỏ qua (`continue`).
* **Hậu quả hệ thống**:
  - Hơn **80% số lượng nhãn dương thực tế bị xóa sổ âm thầm**. Mô hình chỉ học được đúng 3 nhãn: `corner`, `substitution`, `penalty`. Mạng hoàn toàn không biết bàn thắng hay thẻ phạt là gì.
  - Do vẫn còn 3 nhãn khớp được và dùng `CrossEntropyLoss` thông thường, Loss vẫn hiển thị giảm từ $0.25 \to 0.15$, che mắt lập trình viên.
  - Kết quả DVC: Recall@30s chỉ đạt $45.09\%$ (DeLTA Baidu là $78.47\%$), BLEU-4 chỉ đạt $15.03\%$.

### 2. Version 4: Thất bại vì "Bùng nổ False Alarms" & "Mode Collapse 96.7%"
* **Cải tiến đưa vào**: Xây dựng bảng ánh xạ `CAPTION_EVENT_MAP` bao phủ 100% icon tags; dùng `MultiClassFocalLoss` ($\gamma=2.0$) để trị lớp Background.
* **Lỗi 1: Bùng nổ 152 sự kiện/trận (False Positives)**:
  - V4 sử dụng `torch.nn.functional.max_pool1d` để quét cực đại địa phương trên xác suất hành động $1 - p_0 > 0.60$.
  - Mạng nơ-ron chưa qua pre-train vững chắc luôn tạo ra các gợn sóng nhiễu vi mô (micro side-lobes). Hàm `max_pool1d` nhặt sạch mọi đỉnh nhiễu cách nhau 30s.
  - Số sự kiện bị thổi phồng lên **152 sự kiện/trận** (gấp 3.8 lần thực tế ~40 pha bóng). Hơn một nửa số sự kiện chuyển sang Captioning rơi vào vùng bóng chết, cầu thủ đi bộ, trọng tài giải thích luật.
* **Lỗi 2: Sụp đổ đa dạng ngôn ngữ kinh hoàng (Mode Collapse 96.7%)**:
  - V4 sử dụng giải mã tham lam **Greedy Decoding (`top_k=1`)**.
  - Vector visual prefix 8 tokens từ E2E-Spot sau khi train không đủ độ phân biệt để "lái" xác suất của GPT-2 ra khỏi phân phối tiên nghiệm (prior) của ngôn ngữ.
  - Khi gặp các đoạn video bóng chết (chiếm đa số trong 152 sự kiện), GPT-2 tự động trôi dạt về 2 mẫu câu có tần suất cao nhất trong tập dữ liệu:
    - 70 lần câu còi kết thúc hiệp: *"The referee blows his whistle for half-time, bringing to a close the first 45 minutes of the match."*
    - 67 lần câu dừng trận thay người: *"The referee stops play so that a substitution can be made and [PLAYER] ([TEAM]) replaces [PLAYER]."*
  - **96.7% số câu sinh ra toàn trận (137/152 câu) bị hút chặt vào đúng 2 câu này!** Toàn trận chỉ có 7 câu khác nhau (tỉ lệ đa dạng từ vựng vỏn vẹn 4.6%).

### 3. Version 5: Thất bại vì "Vách đá NMS" & "Sụp đổ Captioning chạm đáy"
* **Cải tiến đưa vào**:
  - Thanh lọc bỏ 100% bóng chết rỗng nhãn; huấn luyện Two-Stage from scratch (Stage 1 Spot $\to$ Stage 2 Cap); thay `max_pool1d` bằng Greedy NMS dập tắt vùng $\pm 15s$ gán `-1` kết hợp Gaussian Smoothing; chuyển sang Beam Search ($k=3$) + Repetition Penalty ($1.2$).
* **Lỗi 1: Vách đá NMS (The NMS Cliff)**:
  - Chuỗi 60 frames (30s) bị ép qua Q-Former (8 Queries). Xung lực va chạm thể thao sắc nhọn chỉ diễn ra trong 1-2 frames đã bị **hòa tan hoàn toàn vào 58 frames nền cỏ tĩnh**.
  - Các logits xác suất của mạng bị nén chặt trong dải hẹp $[0.45, 0.48]$.
  - Khi quét ngưỡng $\tau$:
    - Tại $\tau = 0.47$: Cho ra 126 sự kiện/trận, Recall đạt $56.52\%$.
    - Nhưng tại $\tau = 0.50$: **Recall sụp đổ 53 lần, rơi tự do xuống $1.07\%$ (chỉ còn 1.6 sự kiện/trận)**.
    - Hoàn toàn không thể tìm được bất kỳ ngưỡng cắt $\tau$ nào để cân bằng giữa Precision và Recall.
* **Lỗi 2: Sụp đổ điều kiện thị giác & Mode Collapse 76.8%**:
  - Q-Former gom 60 frames tạo ra các visual tokens mờ nhòe và tương đồng giữa các clip khác nhau. GPT-2 bị "mù thị giác" hoàn toàn và chọn đường tắt học thuộc prior văn bản.
  - Dù đã dùng Beam Search ($k=3$) và Repetition Penalty ($1.2$), 126 trên 164 câu dự đoán vẫn trùng khớp một khuôn mẫu câu chuyền bóng duy nhất (`[PLAYER] ([TEAM]) attempts to find his teammate with a pass...`).
  - **BLEU-4 rơi thẳng đứng xuống 2.97%**, và **CIDEr chạm đáy lịch sử 0.0624** (so với DeLTA Baidu là BLEU-4 25.06% và CIDEr 0.4950).

### 4. Version 6: Thất bại vì "Vocabulary Collapse" & Bế tắc khép kín End-to-End
* **Cải tiến đưa vào**:
  - Loại bỏ hoàn toàn Temporal Pooling / Q-Former; chỉ trích xuất **duy nhất 1 vector $f_{t^*} \in \mathbb{R}^{736}$** tại frame cực đại động học.
  - Xây dựng `ChannelQueryResampler` (Module 2) với $M=4$ Learnable Queries + Hàm phạt trực giao $\mathcal{L}_{\text{orth}}$.
  - Huấn luyện 2 pha: Khóa cứng GPT-2 (Pha 2A) để căn chỉnh thị giác, sau đó mới finetune toàn mạng (Pha 2B).
* **Lỗi 1: Sự sụp đổ vốn từ (Vocabulary Collapse)**:
  - Khi kiểm chứng ở chế độ Oracle Captioning (nạp trực tiếp mốc thời gian Ground Truth chuẩn xác):
    - **Distinct-1 chỉ đạt $0.0047$ ($0.47\%$)** và **Distinct-2 chỉ đạt $0.0146$ ($1.46\%$)** (tiêu chuẩn chấp nhận được cho sinh ngôn ngữ phong phú phải $> 45\%$).
    - **BLEU-4 vẫn kẹt cứng ở đáy: 2.86%** ($0.02859$), hoàn toàn không cải thiện so với mức đáy $2.97\%$ của v5.
    - Trong file `results_oracle_captioning.json`, hầu hết các câu sinh ra vẫn lặp đi lặp lại 2-3 biến thể câu chuyền bóng/tạt bóng:
      *"[PLAYER] ([TEAM]) attempts to find his teammate with a pass from outside the box, but the opposition's defence is quick to react and thwarts the attack"*
      *"[PLAYER] ([TEAM]) sends a cross into the box, but the opposition's defence quickly intercepts the ball..."*
* **Lỗi 2: Hiện tượng "Ảo giác điểm số CIDEr" (Metric Illusion)**:
  - Điểm CIDEr v6 hiển thị cao ($1.037$) thực chất là do notebook v6 sử dụng **công thức cosine TF-IDF tự viết** trong Cell 10:
    ```python
    cider_approx = float((tfidf_g.multiply(tfidf_p)).sum(axis=1).mean() * 10.0) # Nhân 10.0
    ```
    Đây không phải điểm CIDEr chính thức từ bộ công cụ `pycocoevalcap` hay `nlg-eval`, tạo ra ảo giác rằng mô hình đã khắc phục được lỗi của v5.
* **Lỗi 3: Chưa khép kín được Pipeline End-to-End**:
  - Do nhánh sinh ngôn ngữ (Module 2 + GPT-2) ở chế độ mốc chuẩn (Oracle) vẫn bị kẹt trong bẫy lặp từ và sụp đổ vốn từ, hệ thống v6 **chưa thể chạy ghép nối End-to-End (Spotting + Captioning)** trên toàn bộ 98 trận Test mà mới chỉ dừng lại ở bài đánh giá Oracle trên mốc GT.

---

## III. BẢNG MA TRẬN ĐỐI CHIẾU TOÀN DIỆN V3, V4, V5, V6 VÀ BAIDU

| Tiêu chí so sánh | Version 3 (`build_03`) | Version 4 Clean (`build_04`) | Version 5 Clean (`build_05`) | Version 6 Module 2 (`build_06`) | DeLTA Lab (Baidu Baseline) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Backbone / Feature** | E2E-Spot ($736d$, 2 FPS) | E2E-Spot ($736d$, 2 FPS) | E2E-Spot ($736d$, 2 FPS) | **E2E-Spot ($736d$, 2 FPS)** | Baidu ($8.576d$, 1 FPS) |
| **Độ dài đầu vào thị giác** | 30s ($60 \text{ frames}$) | 30s ($60 \text{ frames}$) | 30s ($60 \text{ frames}$) | **Duy nhất 1 frame đỉnh $t^*$** | 30s ($30 \text{ frames}$) |
| **Cầu nối thị giác (Connector)** | Q-Former (8 queries) | Q-Former (8 queries) | Two-stage Q-Former (8 queries) | **Channel Resampler (M=4 queries)** | Q-Former (8 queries) |
| **Mô hình ngôn ngữ (LLM)** | GPT-2 Medium + LoRA | Full GPT-2 Base (124M) | Full GPT-2 Base (124M) | Full GPT-2 Base (124M) | NanoGPT (GPT-2 Base) |
| **Chiến lược huấn luyện** | Đồng thời | Nạp weights Baidu $\to$ Train Cap | Two-Stage from scratch (Spot $\to$ Cap) | **2 Pha (Frozen LLM Warmup $\to$ Joint)** | Two-Stage Pre-training |
| **Hàm mất mát Spotting** | `CrossEntropyLoss` | `MultiClassFocalLoss` ($\gamma=2.0$) | Focal Loss + Class-Confidence | Pure Frame-wise `Linear(736 -> 18)` | Multi-class Softmax CrossEntropy |
| **Thuật toán NMS Spotting** | Greedy NMS thô | `max_pool1d` cực đại địa phương | Greedy Peak NMS + Gaussian Smoothing | 1D Peak NMS ($w = \pm 2$ frames) | Greedy Peak Suppression |
| **Thuật toán giải mã** | Beam Search | **Greedy Decoding (`top_k=1`)** | Beam Search ($k=3$) + Rep. Penalty | Beam Search ($k=3$) + Rep. Penalty ($1.2$) | Greedy / Top-k Decoding |
| **Bản chất thất bại cốt lõi** | **Lệch nhãn âm thầm** (mất 80% nhãn positive) | **Bùng nổ 152 events/trận**; **Mode Collapse 96.7%** | **Vách đá NMS**; **Mode Collapse 76.8%** | **Vocabulary Collapse** (Distinct-2: 1.46%); Chưa E2E | Không bị (nhờ OCR & Audio phụ trợ) |
| **Số sự kiện phát hiện / trận** | $\sim 35 - 40$ | **152 sự kiện** (quá tải) | $\tau=0.47$: 126 pha; $\tau=0.50$: 1.6 pha | Không chạy toàn trận (chỉ Oracle) | **$\approx 10 - 20$ sự kiện** (rất chuẩn) |
| **Spotting mAP@5s** | $12.98\%$ | $10.50\%$ | Chưa đo mAP chính thức | Chưa đo mAP chính thức | $9.09\%$ |
| **DVC Recall@30s** | $45.09\%$ | $75.95\%$ | $55.15\%$ (ở $\tau=0.47$) | Chưa đánh giá DVC toàn trận | **$78.47\%$** |
| **DVC Precision@30s** | $53.08\%$ | $43.80\%$ | $35.63\%$ (ở $\tau=0.47$) | Chưa đánh giá DVC toàn trận | **$45.11\%$** |
| **BLEU-4** | $15.03\%$ | $14.04\%$ | **$2.97\%$** (sụp đổ) | **$2.86\%$** (vẫn kẹt ở đáy) | **$25.06\%$** |
| **METEOR** | $0.2758$ | $0.2397$ | $0.2014$ | $0.2234$ (Oracle) | **$0.2566$** |
| **CIDEr** | $0.2627$ | $0.2398$ | **$0.0624$** (chạm đáy) | $1.037$ *(Xấp xỉ TF-IDF tự tính)* | **$0.3775$ - $0.4950$** (Official) |
| **Độ đa dạng từ vựng (Distinct-2)** | Chưa ghi nhận | $4.6\%$ (7 câu / 152 lần) | Chưa ghi nhận | **$0.0146$ ($1.46\%$)** (cực thấp) | Cao ($> 50\%$) |

---

## IV. BẢN CHẤT KHOA HỌC: TẠI SAO E2E-SPOT KHI GHÉP NỐI VỚI LLM LUÔN BỊ "MODE COLLAPSE"?

Từ toàn bộ chuỗi thực nghiệm thất bại, chúng ta đúc kết được 2 bài học khoa học mang tính quy luật:

1. **Sự bất cân xứng giữa Dung lượng biểu diễn và Không gian ngôn ngữ**:
   - Vector E2E-Spot ($736d$) được tối ưu hóa cho bài toán **phát hiện hành động** (tức chỉ quan tâm đến việc có va chạm hay không). Nó không được huấn luyện theo cơ chế căn chỉnh đa phương thức thị giác - ngôn ngữ (như CLIP hay SigLIP).
   - Do đó, vector $736d$ của E2E-Spot mang **entropy thông tin ngữ nghĩa thấp** hơn rất nhiều so với vector $8.576d$ của Baidu (vốn đã chứa cả audio tiếng reo hò và OCR đồ họa truyền hình).
2. **Hiện tượng "Mù thị giác" của LLM (Conditioning Vanishing)**:
   - Khi đưa một visual prefix yếu vào GPT-2, trong quá trình tính Cross-Entropy Loss, hàm mất mát ngôn ngữ sẽ chọn con đường tối ưu dễ dàng nhất: **phớt lờ tiền tố thị giác và học thuộc lòng các mẫu câu phổ biến nhất trong tập dữ liệu** (Text Prior Overfitting).
   - Dù dùng LoRA (v3), Q-Former (v4, v5) hay Channel Resampler (v6), nếu cầu nối thị giác chưa được căn chỉnh trên không gian ngôn ngữ phong phú, GPT-2 vẫn sẽ trôi dạt về việc sinh ra các mẫu câu an toàn lặp đi lặp lại.
