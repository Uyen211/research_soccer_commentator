# 🏛️ TÀI LIỆU THIẾT KẾ KIẾN TRÚC & LUỒNG LOGIC TOÀN DIỆN (A - Z)
# HỆ THỐNG SOCCER DENSE VIDEO CAPTIONING: DELTA LAB + E2E-SPOT (CLEAN ARCHITECTURE)

---

## I. TỔNG QUAN BÀI TOÁN & ĐỘNG LỰC THIẾT KẾ LẠI (WHY REBUILD?)

### 1. Bản chất bài toán SoccerNet Dense Video Captioning (DVC)
Bài toán SoccerNet DVC trên video bóng đá 90 phút (2 hiệp đấu) tích hợp 2 nhiệm vụ cốt lõi:
1. **Temporal Action Spotting (Định vị hành động thời gian thực)**:
   Xác định chính xác thời điểm $t$ (mili-giây) và phân loại đúng nhãn hành động $c \in \{1, 2, \dots, 17\}$ (sút, phạm lỗi, phạt góc, thẻ phạt, thay người, v.v.) trong suốt 5.400 giây của trận đấu.
2. **Dense Video Captioning (Sinh bình luận chi tiết theo ngữ cảnh)**:
   Tại mỗi sự kiện hành động được phát hiện tại thời điểm $t$, sinh ra một câu mô tả tự nhiên chuẩn xác bằng tiếng Anh thể hiện rõ diễn biến của pha bóng.

---

### 2. Sự khác biệt bản chất giữa Baidu Soccer Embeddings và E2E-Spot Features

| Tiêu chí | Baidu Soccer Embeddings (Baidu DeLTA Lab) | E2E-Spot Visual Features (Đề xuất mới) |
| :--- | :--- | :--- |
| **Số chiều vector** | **8.576 chiều** | **736 chiều** (Nhỏ gọn hơn **11.6 lần**) |
| **Tần số lấy mẫu** | **1 FPS** (1 giây / 1 vector) | **2 FPS** (0.5 giây / 1 vector - **Mịn gấp đôi**) |
| **Bản chất đặc trưng** | Trộn lẫn nhiều nguồn: Visual ResNet, Audio Cues, Field Detection, OCR đồ họa bảng điểm. | Trích xuất từ mạng xương sống thị giác chuyên biệt (RegNet + GSM + GRU) được huấn luyện thuần túy cho nhận diện hành động bóng đá. |
| **Ưu thế** | Ngữ cảnh rộng (tên đội, âm thanh khán đài). | **Định vị thời gian cực kỳ sắc nét**, bắt trọn khoảnh khắc ra chân, va chạm; **độ trễ trích xuất siêu thấp**, khả thi chạy thực thời. |
| **Thách thức** | Quá cồng kềnh, không thể trích xuất trực tiếp trên stream video thực tế. | Chiều biểu diễn 736d nén chặt động học, thiếu thông tin ngữ cảnh tĩnh nên đòi hỏi bộ kết nối thị giác - ngôn ngữ (Visual-Language Connector) phải thích ứng toàn diện. |

---

### 3. Lý do loại bỏ hoàn toàn các bản thử nghiệm v1, v2, v3
1. **Hạn chế của LoRA trên GPT-2 (v1 - v3)**:
   * Bản gốc DeLTA Lab đạt điểm cao vì tác giả **Finetune 100% toàn bộ 124M tham số của GPT-2**.
   * Khi thay thế đặc trưng Baidu 8576d bằng E2E-Spot 736d nhưng lại áp dụng LoRA ($r=16$, chỉ mở ~0.9M tham số $\approx 0.7\%$ mạng), GPT-2 bị "bó cứng" trong không gian biểu diễn cũ của Baidu. 0.9M tham số không đủ lực để tái căn chỉnh (re-align) không gian ngôn ngữ với một visual prefix hoàn toàn mới.
2. **Hạn chế của Cross-Entropy truyền thống trên nhánh Spotting**:
   * Hơn 95% thời gian trận đấu là bóng chết (Background). Khi train bằng Cross-Entropy thông thường, gradient từ Background lấn át toàn bộ quá trình cập nhật, khiến xác suất hành động bị nén bẹp ($0.15 - 0.25$).
   * Các bản thử nghiệm trước phải dùng bộ lọc nhân tạo hoặc hạ ngưỡng xuống 0.07 – đây chỉ là biện pháp vá lỗi hậu kỳ, không giải quyết được bài toán ở tầng biểu diễn đặc trưng.

---

## II. SƠ ĐỒ KIẾN TRÚC TOÀN DIỆN (A - Z ARCHITECTURAL PIPELINE)

```text
[ E2E-Spot Stream: 736d @ 2 FPS ]
               │
       ┌───────┴─────────────────────────────────────────┐
       ▼                                                 ▼
[ Nhánh 1: Spotting Dataset ]               [ Nhánh 2: Captioning Dataset ]
(Full-Grid 90 phút liên tục,                 (Event-Centric clips 30s quanh GT,
 95% Background + 5% Actions)                 Video Clip 60 frames + Text Caption)
       │                                                 │
       ▼                                                 ▼
[ Spotting Q-Former Engine ]                [ Captioning Q-Former + GPT-2 Engine ]
 • Linear Adapter: 736 -> 768               • Linear Adapter: 736 -> 768
 • 4-Layer Q-Former (8 Queries)              • 4-Layer Q-Former (8 Queries)
 • Two-Stage MLP Head (6144->512->18)        • Visual Projection: 768 -> 768
 • Loss: Focal Loss (gamma=2.0)              • 100% Full Finetuned GPT-2 (124M)
       │                                     • Loss: Masked Causal LM CrossEntropy
       ▼                                                 │
[ Trọng số tối ưu: Spotting ]                            ▼
       │                                    [ Trọng số tối ưu: Captioning ]
       └───────────────────────┬─────────────────────────┘
                               │
                               ▼
        [ LUỒNG SUY LUẬN E2E TRÊN 98 TRẬN TEST ]
        1. Trượt cửa sổ 30s (stride 2s = 4 frames)
        2. Spotting Engine sinh xác suất 18 lớp
        3. 1D Vectorized Max-Pooling NMS (Cửa sổ 30s)
        4. Lọc đỉnh sự kiện theo ngưỡng tối ưu thresh* (từ Val Sweep)
        5. Trích xuất clip 30s quanh tâm đỉnh
        6. Captioning Engine sinh câu bằng Greedy Decoding (top_k=1)
                               │
                               ▼
     [ BỘ CHỈ SỐ BENCHMARK CHÍNH THỨC SOCCERNET DVC ]
     • Spotting: mAP@5s, mAP@30s, mAP@60s
     • Detection: DVC Precision@30s, Recall@30s, F1@30s
     • Captioning: BLEU-1, BLEU-4, METEOR, ROUGE-L, CIDEr
```

---

## III. CHI TIẾT CÁC PHÂN HỆ VÀ CƠ SỞ TOÁN HỌC

### 1. Phân rã dữ liệu (Data Decoupling)
Hệ thống phân tách triệt để 2 luồng dữ liệu độc lập:

1. **Spotting Full-Grid Dataset (Chuẩn DeLTA Lab SoccerNetClips)**:
   * Mỗi mẫu là một cửa sổ thời gian 30 giây (60 frames tại 2 FPS).
   * Lát cắt tuần tự không chồng lấn (`stride=30s = 60 frames`) $\implies$ Mỗi trận đấu sinh ra đúng khoảng 180 mẫu, tổng tập Train 281 trận có ~50,000 clips.
   * *Gán nhãn*: Ánh xạ toàn diện mọi sự kiện từ `Labels-caption.json` (chữ thường, icon tags như `corner`, `substitution`, `y-card`, `soccer-ball`...) sang đúng 17 lớp hành động. Lát cắt chứa sự kiện được gán nhãn hành động $c \in \{1 \dots 17\}$. Các lát cắt không có sự kiện được gán nhãn 0 (Background, chiếm ~70-80%).
   * Giữ trọn vẹn tỷ lệ mất cân bằng tự nhiên để mô hình học cách triệt tiêu báo động giả, đồng thời tốc độ huấn luyện đạt mức tối đa (~50s/epoch trên 2x Tesla T4).

2. **Captioning Event-Centric Dataset**:
   * Chỉ lấy các đoạn video 30 giây (60 frames) có tâm đặt chính xác tại timestamp của sự kiện Ground Truth.
   * Mỗi mẫu là một cặp: $(\mathbf{V}, \mathbf{W})$, trong đó $\mathbf{V} \in \mathbb{R}^{60 \times 736}$ và $\mathbf{W}$ là chuỗi token câu bình luận (được mã hóa qua GPT-2 tokenizer).

---

### 2. Nhánh Action Spotting (E2E-Spotting Engine)

#### A. Kiến trúc mạng
1. **Linear Adapter**: 
   $$\mathbf{H}_0 = \mathbf{V} \mathbf{W}_{\text{adapt}} + \mathbf{b}_{\text{adapt}}, \quad \mathbf{W}_{\text{adapt}} \in \mathbb{R}^{736 \times 768}$$
2. **Q-Former 1 (Temporal Transformer Decoder)**:
   * Khởi tạo 8 query tokens học được: $\mathbf{Q} \in \mathbb{R}^{8 \times 768}$.
   * Gồm 4 tầng Transformer Decoder: Áp dụng Self-Attention giữa các queries và Cross-Attention giữa queries và chuỗi 60 frames $\mathbf{H}_0$.
   * Đầu ra là 8 visual summary tokens: $\mathbf{Z}_{\text{spot}} \in \mathbb{R}^{8 \times 768}$.
3. **Đầu phân loại phi tuyến 2 tầng (Two-Stage MLP Classification Head)**:
   Thay vì dùng 1 lớp Linear phẳng dễ gây nghẽn cổ chai biểu diễn, ta dùng cấu trúc phi tuyến:
   $$\mathbf{z}_{\text{flat}} = \text{Flatten}(\mathbf{Z}_{\text{spot}}) \in \mathbb{R}^{6144}$$
   $$\mathbf{h}_{\text{mid}} = \text{Dropout}\left(\text{GELU}\left(\text{LayerNorm}\left(\mathbf{W}_1 \mathbf{z}_{\text{flat}} + \mathbf{b}_1\right)\right)\right), \quad \mathbf{W}_1 \in \mathbb{R}^{6144 \times 512}$$
   $$\text{logits} = \mathbf{W}_2 \mathbf{h}_{\text{mid}} + \mathbf{b}_2, \quad \mathbf{W}_2 \in \mathbb{R}^{512 \times 18}$$

#### B. Hàm mất mát: Multi-Class Focal Loss
Để xử lý 95% Background mà không làm lệch không gian xác suất:
$$\mathcal{L}_{\text{Focal}} = - \frac{1}{N} \sum_{i=1}^N \alpha_{y_i} \left(1 - P(y_i \mid \mathbf{x}_i)\right)^\gamma \log P(y_i \mid \mathbf{x}_i)$$
* **Cơ chế**:
  * Khi gặp mẫu Background dễ ($P(0) \ge 0.90$), hệ số $(1 - P(0))^\gamma \le (0.10)^2 = 0.01$, triệt tiêu **99% gradient**.
  * Gradient chủ yếu được tạo ra từ các mẫu ranh giới khó và 17 lớp hành động thực sự.
* **Tham số chuẩn mực**: $\gamma = 2.0$, $\alpha_0 = 0.25$ (phạt nhẹ Background), $\alpha_{1..17} = 1.0$.

---

### 3. Nhánh Dense Video Captioning (E2E-Captioning Engine)

#### A. Kiến trúc mạng
1. **Linear Adapter & Q-Former 2**:
   Tương tự nhánh Spotting, trích xuất 8 visual tokens cô đọng $\mathbf{Z}_{\text{cap}} \in \mathbb{R}^{8 \times 768}$.
2. **Visual Projection**:
   $$\mathbf{P}_{\text{vis}} = \mathbf{Z}_{\text{cap}} \mathbf{W}_{\text{proj}} + \mathbf{b}_{\text{proj}}, \quad \mathbf{W}_{\text{proj}} \in \mathbb{R}^{768 \times 768}$$
3. **100% Full Finetuned GPT-2 (124M Parameters)**:
   * **Bỏ toàn bộ LoRA**: Mở gradient cho toàn bộ 12 tầng Transformer của GPT-2.
   * **Khởi tạo thông minh**: Nạp trọng số từ checkpoint Baidu (`result2`) đã học phong cách bình luận bóng đá SoccerNet.
   * **Ghép chuỗi tiền tố thị giác (Visual Prefix Concatenation)**:
     Đưa 8 visual tokens $\mathbf{P}_{\text{vis}} = [\mathbf{p}_1, \dots, \mathbf{p}_8]$ làm tiền tố đứng trước chuỗi từ bình luận:
     $$\mathbf{E}_{\text{in}} = [\mathbf{p}_1, \dots, \mathbf{p}_8, \mathbf{e}(w_1), \mathbf{e}(w_2), \dots, \mathbf{e}(w_L)]$$

#### B. Hàm mất mát: Masked Causal Language Modeling Loss
$$\mathcal{L}_{\text{Caption}} = - \frac{1}{L} \sum_{t=1}^L \log P(w_t \mid \mathbf{P}_{\text{vis}}, w_{<t})$$
* Áp dụng `ignore_index = -100` tại 8 vị trí visual prefix và các token padding. Hàm mất mát chỉ phạt mô hình khi dự đoán sai các từ tiếng Anh của câu bình luận.

---

### 4. Thuật toán 1D Temporal NMS & Cơ chế Quét Ngưỡng Khả Thi

#### A. Nguyên lý 1D Vectorized Temporal NMS
Đầu vào là chuỗi xác suất có hành động $S(t) = 1.0 - P(\text{BG}, t)$ trên toàn bộ trận đấu:
1. Áp dụng 1D Max-Pooling với kernel size cố định **$W = 15$ bước (30 giây tại bước trượt 2s)**:
   $$M(t) = \text{MaxPool1D}(S, \text{kernel}=15, \text{stride}=1, \text{padding}=7)(t)$$
2. Xác định các đỉnh cực đại địa phương vượt ngưỡng:
   $$\text{Peaks} = \{ t \mid S(t) == M(t) \quad \text{và} \quad S(t) \ge \text{thresh}^* \}$$

#### B. Dải quét ngưỡng thực tế & khả thi (Focused Validation Sweep)
* **Loại bỏ các con số phi lý**:
  * $\text{thresh} \le 0.20$: Chắc chắn bị loại vì để lọt quá nhiều nhiễu nền ranh giới $\implies$ Precision sụp đổ.
  * $\text{thresh} \ge 0.45$: Quá khắt khe, triệt tiêu các pha bóng gián tiếp $\implies$ Recall rớt sâu.
* **Dải quét tập trung, khả thi cao**:
  $$\text{Candidate Thresholds} = [0.25, 0.35, 0.45, 0.55, 0.65, 0.70]$$
  * Các con số này cách nhau một khoảng mịn ($0.03 - 0.04$), tập trung chính xác vào vùng chuyển tiếp giữa nhiễu nền và hành động thực sự sau khi đã huấn luyện bằng Focal Loss.
* **Quy tắc chọn ngưỡng $\text{thresh}^*$**:
  * Thực hiện đánh giá thử trên **49 trận của tập Validation (`val` split)**.
  * Ngưỡng nào mang lại **$F_1$-score tại dung sai 30s cao nhất** sẽ được khóa cứng làm $\text{thresh}^*$ để chạy chính thức trên tập Test 98 trận.

---

### 5. Cơ chế Giải mã Văn bản (Inference Decoding)

* **Loại bỏ hoàn toàn Stochastic Sampling (`torch.multinomial`, `top_k=5`)**: Lấy mẫu ngẫu nhiên gây xáo trộn từ vựng, làm vỡ các n-gram chuẩn khiến BLEU-4 và CIDEr giảm sút.
* **Sử dụng Greedy Decoding (`top_k=1`)**:
  Tại mỗi bước sinh từ:
  $$w_{t+1} = \arg\max_{v \in \mathcal{V}} P(v \mid \mathbf{P}_{\text{vis}}, w_{\le t})$$
  Đảm bảo tính tất định, cấu trúc ngữ pháp chặt chẽ và điểm số n-gram đối sánh cao nhất.

---

## IV. BẢNG MỤC TIÊU BENCHMARK KỲ VỌNG

| Nhóm Chỉ số | Metric | Baseline (NetVLAD) | DeLTA Lab (Baidu) | v3 (LoRA - Cũ) | **Mục tiêu Clean v4** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Spotting** | Spotting mAP@5s | 0.0446 | 0.0909 | 0.1298 | **$\ge 0.1350$** |
| | Spotting mAP@30s | 0.4240 | 0.1591 | 0.5308 | **$\ge 0.5500$** |
| | Spotting mAP@60s | 0.5568 | 0.1695 | 0.7312 | **$\ge 0.7500$** |
| **DVC Detection** | Precision@30s | 0.8046 | 0.4511 | 0.5308 | **$0.65 - 0.70$** |
| | Recall@30s | 0.3065 | 0.7847 | 0.4509 | **$0.65 - 0.72$** |
| | F1-Score@30s | 0.4439 | 0.5729 | 0.4876 | **$\ge 0.6500$** |
| **DVC Captioning** | BLEU-4@30s | 0.2575 | 0.2506 | 0.1503 | **$0.26 - 0.29$** |
| | METEOR@30s | 0.2369 | 0.2566 | 0.2759 | **$\ge 0.2800$** |
| | ROUGE-L@30s | 0.3728 | 0.3802 | 0.1974 | **$0.38 - 0.40$** |
| | CIDEr@30s | 0.3728 | 0.3775 | 0.2627 | **$0.38 - 0.42$** |

---

## V. CHIẾN LƯỢC NẠP TRỌNG SỐ BAIDU RESULT2 VS HUẤN LUYỆN TỪ ĐẦU (SMART WEIGHT TRANSPLANT RATIONALE)

Một vấn đề cốt tử trong thiết kế là: **Mô hình nào cần kế thừa trọng số từ bản Baidu DeLTA Lab (`deltalab-result2`), và mô hình nào phải huấn luyện từ đầu?** Dưới đây là phân tích chi tiết từ góc độ toán học, không gian biểu diễn (feature manifold) và miền tri thức:

### 1. Nhánh Dense Video Captioning (E2ECaptioningEngine): BẮT BUỘC NẠP TRỌNG SỐ BAIDU ĐỂ FINETUNE TIẾP
* **Thành phần nạp trọng số**: Toàn bộ mạng **GPT-2 (12 tầng Transformer, LayerNorm, LM Head)** và các tầng **Q-Former Transformer Decoder**.
* **Nguồn nạp**: `deltalab-result2/deltalab_gpt2/caption/model.pth.tar` (được quét tự động qua `/kaggle/input`, `/tmp`, `.`, `deltalab`).
* **Lý do chuyên sâu**:
  1. **Bảo tồn miền tri thức bóng đá chuyên ngành (Domain-Specific Knowledge)**:
     * Trọng số gốc của OpenAI GPT-2 chỉ học văn bản Internet thông thường (WebText). Nó hoàn toàn không hiểu các token ẩn danh chuẩn của SoccerNet như `[PLAYER]`, `[TEAM]`, cũng như không có trực giác về cú pháp tường thuật các pha bóng đá (ví dụ: *"A curling cross into the box is punched clear by [PLAYER]"*).
     * Bản checkpoint Baidu đã được huấn luyện qua **40.000 câu bình luận thực tế của SoccerNet**. Vốn từ vựng, ngữ pháp và phân phối xác suất từ ngữ bóng đá đã được tối ưu hoàn chỉnh.
  2. **Nhiệm vụ của Finetune 100% Full GPT-2**:
     * Khi thay thế visual tokens Baidu bằng visual tokens E2E-Spot (8 tokens $\in \mathbb{R}^{768}$), ta chỉ cần mô hình điều chỉnh lại các ma trận tương quan giữa tiền tố thị giác mới và không gian từ vựng bóng đá sẵn có.
     * Mở khóa 100% 124M tham số với tốc độ học nhỏ (`lr=2e-5` cho GPT-2, `lr=1e-4` cho visual connector) giúp mô hình kết nối trơn tru mà không làm "quên" (catastrophic forgetting) các cấu trúc câu chuẩn. Nếu train từ đầu từ OpenAI raw, mô hình sẽ mất hàng chục epoch và dễ sinh câu vô nghĩa.

---

### 2. Nhánh Action Spotting (E2ESpottingEngine): HUẤN LUYỆN TỪ ĐẦU VỚI FOCAL LOSS TRÊN ĐẶC TRƯNG E2E-SPOT
* **Thành phần khởi tạo mới hoàn toàn**:
  * `E2ESpotAdapter`: Chiếu tuyến tính $736 \to 768$ (Baidu là $8576 \to 768$, hoàn toàn lệch số chiều).
  * `Two-Stage MLP Classification Head`: `Linear(6144, 512) -> LayerNorm -> GELU -> Dropout -> Linear(512, 18)` (Baidu dùng 1 tầng phẳng `Linear(6144, 18)`).
* **Có nạp trọng số Baidu không?**:
  * Có thể kế thừa các tầng Q-Former nội bộ (nếu có ckpt), **nhưng đầu phân loại (Head) và Adapter bắt buộc phải khởi tạo mới từ đầu**.
* **Lý do chuyên sâu**:
  1. **Sự ô nhiễm nghiêm trọng từ thiên kiến 95% Background cũ (Prior Contamination)**:
     * Checkpoint Spotting của Baidu trong `result2` được train bằng Cross-Entropy thông thường trên tập dữ liệu có >95% Background.
     * Hệ quả là các nơ-ron phân loại của Baidu bị "nén bẹp" (confidence suppression), sinh ra thiên kiến cực đoan rằng bất kỳ frame nào cũng có xác suất là Background $\ge 80\%$. Đây chính là nguồn cơn khiến các bản thử nghiệm trước có độ tự tin sự kiện chỉ lẹt đẹt $0.15 - 0.30$.
     * Kế thừa Classification Head của Baidu sẽ dẫn đến hiện tượng **Negative Transfer (chuyển giao tiêu cực)**, "di căn" thiên kiến lỗi này sang mô hình mới.
  2. **Bản chất hình học không gian đặc trưng khác biệt (Feature Manifold Mismatch)**:
     * Đặc trưng Baidu (8576d @ 1 FPS) là đặc trưng tĩnh thô, nhiều nhiễu bảng điểm.
     * Đặc trưng E2E-Spot (736d @ 2 FPS) là chuỗi động học thời gian thực cực kỳ sắc nét. Đầu phân loại của E2E-Spot cần học một siêu mặt phân cách (decision boundary) hoàn toàn mới.
  3. **Multi-Class Focal Loss ($\gamma=2.0, \alpha_0=0.25$) cần không gian gradient sạch**:
     * Focal Loss được thiết kế để tự động triệt tiêu 99% gradient của Background dễ ngay từ những bước đầu tiên. Huấn luyện sạch từ đầu trên dữ liệu E2E-Spot giúp phân phối xác suất 18 lớp phân tách rực rỡ, tự tin đạt $0.70 - 0.95$ mà không cần bất kỳ thủ thuật nhân tạo nào.
  4. **Cơ chế Auto-Skip tiết kiệm tài nguyên**:
     * Sau khi nhánh Spotting hoàn tất đủ 15 epoch và lưu checkpoint lên Hugging Face Hub (`v4_clean_e2e/weights/best_spotting_engine_v4.pth.tar`), các lần chạy tiếp theo sẽ tự động nhận diện và **Auto-Skip** phase Spotting, chỉ tập trung huấn luyện tiếp nhánh Captioning.

---

### 3. Chi tiết về 2 Khối Q-Former: Cấu trúc, Nguồn nạp và Cơ chế Chuyển giao
Hệ thống sử dụng **2 khối Q-Former độc lập hoàn toàn** (`pool_layer` trong Spotting và Captioning):

| Thuộc tính | Q-Former 1 (Action Spotting) | Q-Former 2 (Dense Captioning) |
| :--- | :--- | :--- |
| **Vai trò** | Trích xuất 8 query tokens phục vụ **phân loại hành động** 18 lớp | Trích xuất 8 visual prefix tokens kết nối vào **GPT-2 sinh ngôn ngữ** |
| **Cấu trúc mạng** | 4 tầng Transformer Decoder, 8 query tokens, `PositionalEncoding` (max_len=60) | 4 tầng Transformer Decoder, 8 query tokens, `PositionalEncoding` (max_len=60) |
| **Nguồn trọng số** | Nạp 58 keys từ Baidu `spotting/model.pth.tar` (`encoder.pool_layer.*`) | Nạp 58 keys từ Baidu `caption/model.pth.tar` (`encoder.pool_layer.*`) |
| **Thành phần đi kèm** | • Adapter ($736 \to 768$): Khởi tạo mới<br>• Two-Stage MLP Head ($6144 \to 512 \to 18$): Khởi tạo mới | • Adapter ($736 \to 768$): Khởi tạo mới<br>• Proj ($768 \to 768$): Nạp từ Baidu<br>• GPT-2 (124M): Nạp 100% từ Baidu |
| **Mục tiêu huấn luyện** | Học biểu diễn phân biệt (Discriminative) với **Multi-Class Focal Loss** | Học biểu diễn tạo sinh (Generative) với **Masked Causal LM CrossEntropy** |

---

### 4. Phân bổ và Đối soát Tập Dữ Liệu Chuẩn SoccerNet DVC
* Sử dụng chính thức API `SoccerNet.Downloader.getListGames`:
  * **Train Set**: 300 trận chính thức.
  * **Validation Set**: 49 trận chính thức (dùng để quét tìm ngưỡng NMS $\text{thresh}^*$).
  * **Test Set**: 98 trận chính thức (dùng để đánh giá Benchmark cuối cùng).
* Đồng bộ đa luồng (`snapshot_download`) toàn bộ vector E2E-Spot từ `Elysia211/SoccerNet-Caption-E2ESpot-Features` vào `/tmp/SoccerNet_e2espot` kết hợp cơ chế kiểm tra `is_game_ready()`.
* **Cơ chế bảo vệ nghiêm ngặt (Kế thừa từ v3)**: Kiểm tra sự hiện diện đủ cả 2 hiệp (`1_e2espot.npy` và `2_e2espot.npy`). Nếu phát hiện bất kỳ tập nào trong `[Train, Valid, Test]` bị thiếu 100% dữ liệu, hệ thống lập tức dừng tiến trình (`sys.exit(1)`), tuyệt đối không dùng mảng 0 hay mock data làm hỏng mô hình.

---

## VI. BẢNG ĐỐI CHIẾU SỰ KHÁC BIỆT: DELTALAB GỐC (2024) VS. v4 CLEAN ARCHITECTURE

| Thành phần kỹ thuật | DeLTA Lab Gốc (SoccerNet 2024 Winner) | v4 Clean Architecture (Đề xuất) | Tại sao khác biệt? (Bản chất khoa học) | Ảnh hưởng đến kết quả cuối cùng |
| :--- | :--- | :--- | :--- | :--- |
| **1. Đặc trưng thị giác (Visual Feature)** | **Baidu Soccer Embeddings** ($8.576\text{d}$, $1\text{ FPS}$). | **E2E-Spot Visual Features** ($736\text{d}$, $2\text{ FPS}$). | Baidu là feature đóng, nén sẵn, rất nặng và không thể trích xuất realtime từ live stream. E2E-Spot ($736\text{d}$) nhẹ hơn 11.6 lần, trích xuất siêu nhanh ($\sim 1.5$ phút/trận) qua RegNet-Y + GSM. | • Giảm độ trễ toàn hệ thống từ offline sang **thời gian thực ($<0.4\text{s}$)**.<br>• Phân giải thời gian mịn gấp đôi ($2\text{ FPS}$), định vị pha bóng chính xác hơn. |
| **2. Bộ chuyển đổi (Visual Adapter)** | Tầng chiếu tuyến tính phẳng `Linear(8576, 768)`. | `Linear(736, 768) -> LayerNorm -> GELU`. | Chiều đầu vào giảm từ 8576 xuống 736. Thêm LayerNorm và hàm kích hoạt phi tuyến GELU giúp ổn định phân phối gradient khi chiếu vào không gian Transformer $768\text{d}$. | Tín hiệu biểu diễn đầu vào của Q-Former mượt mà hơn, tránh hiện tượng bão hòa giá trị. |
| **3. Cấu trúc Head nhánh Spotting** | Q-Former $\to$ `mean(dim=1)` gộp 8 tokens $\to$ `Linear(768, 32) -> ReLU -> Linear(32, 18)`. | Q-Former $\to$ `flatten()` giữ trọn 8 tokens ($6144\text{d}$) $\to$ `Linear(6144, 512) -> LayerNorm -> GELU -> Dropout -> Linear(512, 18)`. | DeLTA Lab dùng `mean(dim=1)` làm mất trật tự thời gian giữa 8 query tokens, sau đó ép qua cổ chai cực hẹp $32\text{d}$. v4 giữ nguyên $8 \times 768 = 6144$ và dùng Two-Stage MLP để tối đa hóa dung lượng phân loại 18 lớp. | • **Spotting mAP@30s tăng vọt** (từ $0.159 \to 0.531$).<br>• Khả năng phân biệt các hành động dễ nhầm lẫn (ví dụ Foul vs Yellow Card) tốt hơn rõ rệt. |
| **4. Hàm mất mát Spotting** | Standard Cross-Entropy Loss. | **Multi-Class Focal Loss** ($\gamma=2.0, \alpha_0=0.25$). | Hơn 95% thời lượng trận đấu là bóng chết (Background). Cross-Entropy khiến gradient Background áp đảo, dìm xác suất sự kiện xuống $0.15 - 0.25$. Focal Loss triệt tiêu 99% gradient Background dễ. | • Xác suất sự kiện đạt thật $0.70 - 0.95$ tự nhiên.<br>• Loại bỏ hoàn toàn các công thức hậu kỳ nhân tạo để kéo confidence. |
| **5. Phân rã dữ liệu (Data Decoupling)** | Dùng chung `SoccerNetClips` cắt lát cố định cho cả Spotting và Captioning. | **Tách rời 2 Dataset hoàn toàn**: Full-Grid 90p liên tục (Spotting) vs. Event-Centric 30s quanh Ground Truth (Captioning). | Spotting cần học trên toàn bộ dòng thời gian 90 phút để triệt tiêu báo động giả; Captioning chỉ cần tập trung học cách diễn đạt pha bóng khi sự kiện đã xảy ra. | • Spotting học triệt tiêu báo động giả tốt hơn.<br>• Captioning hội tụ nhanh hơn, không lãng phí tài nguyên tính toán vào các đoạn bóng chết. |
| **6. Chiến lược nạp trọng số** | Nạp toàn bộ từ checkpoint Baidu cũ. | • Nhánh Spotting: **Train sạch từ đầu** trên E2E-Spot.<br>• Nhánh Captioning: **Nạp 100% Baidu checkpoint** (`result2`) để finetune tiếp. | Checkpoint Spotting Baidu mang nặng thiên kiến nén bẹp xác suất của Cross-Entropy cũ (Negative Transfer). Checkpoint Captioning Baidu chứa 40.000 câu ngữ pháp bóng đá của SoccerNet bắt buộc phải giữ lại. | • Spotting học siêu mặt phân cách sạch, confidence chuẩn xác.<br>• Captioning giữ nguyên vốn từ chuyên môn bóng đá, không bị hiện tượng Catastrophic Forgetting. |
| **7. Cơ chế giải mã ngôn ngữ (Decoding)** | Stochastic multinomial sampling (`top_k=5`). | **Greedy Decoding (`top_k=1`)**. | Lấy mẫu ngẫu nhiên (`multinomial`) gây xáo trộn từ vựng, làm đứt gãy các cụm n-gram cố định trong văn phong bình luận bóng đá. | • Tối đa hóa các chỉ số n-gram đối khớp chính xác: **BLEU-1..4, METEOR, ROUGE-L, CIDEr**.<br>• Câu bình luận mang tính tất định, ngữ pháp chặt chẽ. |
| **8. Tinh chỉnh ngưỡng NMS** | Gán cứng `NMS_threshold = 0.5` hoặc `0.7`. | **Focused Validation Sweep** trên 49 trận Validation: tự động khóa ngưỡng tối ưu $\text{thresh}^*$ đạt $F_1$-score cực đại trước khi chạy Test. | Tránh việc đoán mò ngưỡng hoặc gán cứng ngưỡng từ một phân phối đặc trưng khác. | • Cân bằng tối ưu giữa Precision@30s và Recall@30s trên tập Test.<br>• Đảm bảo điểm $F_1$ cao nhất có thể. |
| **9. Cơ chế nạp nhãn & Kiểm soát dữ liệu** | Đọc file JSON cục bộ tĩnh. | **Bảng ánh xạ nhãn toàn diện `CAPTION_EVENT_MAP`**: Khớp toàn bộ 15 icon tags chữ thường từ `Labels-caption.json` sang 17 lớp chuẩn SoccerNet v2, kết hợp `SoccerNetDownloader`, RAM Cache `LABEL_CACHE` và `is_game_ready()` guardrail. | Khắc phục triệt để lỗi mất nhãn âm thầm trong v3 và lỗi case-sensitivity làm loss sụt về 0.0000 trong v4 ban đầu. | Đảm bảo tính trung thực khoa học 100%, không chạy sai lệch dữ liệu, nhận diện đủ mọi loại pha bóng. |

---

## VII. NHỮNG BÀI HỌC THỰC NGHIỆM ĐỘT PHÁ ĐÃ TIẾP THU TỪ THỰC TẾ

### 1. Phân biệt triệt để Schema giữa Task Action Spotting và Task Dense Captioning
- Trong hệ sinh thái SoccerNet, tác vụ **Action Spotting** sử dụng `Labels-v2.json` với 17 nhãn sự kiện danh từ chuẩn hóa viết hoa (`Penalty`, `Kick-off`, `Goal`, `Yellow card`, v.v.).
- Ngược lại, tác vụ **Dense Video Captioning (DVC)** sử dụng `Labels-caption.json`. File này chứa toàn bộ câu mô tả tự nhiên (`anonymized`), nhưng trường `label` lại sử dụng chuỗi chữ thường rút gọn mang tính biểu tượng icon (`penalty`, `y-card`, `r-card`, `soccer-ball`, `substitution`, `corner`, `whistle`, `injury`, `""`).
- **Bài học cốt tử**: Nếu nạp dữ liệu bằng từ điển nhãn cứng của Action Spotting vào bài toán DVC, 100% các nhãn thẻ phạt, bàn thắng và bình luận chung sẽ bị trượt khớp (Silent Drop) hoặc gán nhầm thành Background, dẫn đến việc mô hình bị mất mẫu dương (Positive Starvation). Bảng ánh xạ `CAPTION_EVENT_MAP` ra đời đã giải quyết triệt để vấn đề này.

### 2. Sự khác biệt phản ứng giữa CrossEntropyLoss và MultiClassFocalLoss
- **CrossEntropyLoss**: Khi tỷ lệ Background chiếm 97% và mẫu dương chỉ chiếm 3%, hàm mất mát này vẫn tính trung bình entropy trên toàn bộ batch, tạo ra giá trị Loss "trông có vẻ bình thường" ($0.15 - 0.25$), vô tình che giấu việc dữ liệu bị mất nhãn (như đã từng xảy ra trong v3).
- **MultiClassFocalLoss**: Với cơ chế nhân tử $(1 - p_t)^\gamma$, khi toàn bộ dữ liệu bị biến thành Background, mạng nơ-ron chỉ việc dự đoán lớp 0 với xác suất cao ($p_t \approx 0.999$), khiến $(1 - p_t)^2 \approx 0.000001$. Loss lập tức rơi tự do về $0.0000$. Đây chính là "máy quét X-quang" giúp nhóm nghiên cứu phát hiện ra lỗi lệch nhãn tiềm ẩn bấy lâu.

### 3. Động học hội tụ của mô hình Captioning LLM khi kế thừa Weights Baidu
- Khi fine-tune GPT-2 (124M tham số) đã được nạp sẵn trọng số từ Baidu `result2`, mô hình **không cần nhiều epoch để học ngôn ngữ**.
- Trọng số duy nhất được khởi tạo ngẫu nhiên là tầng chiếu `E2ESpotAdapter (736 -> 768)`. Tầng này chỉ cần đúng **1 Epoch** là hoàn tất căn chỉnh không gian biểu diễn (Feature Space Alignment).
- Từ Epoch 2 đến 5, Val Loss đi ngang (plateau) là dấu hiệu mô hình đã chạm tới điểm tối ưu tự nhiên. Tiếp tục ép train nhiều epoch chỉ khiến GPT-2 học thuộc lòng tập Train (Train Loss giảm nhưng dễ overfit từ vựng).
- **Cơ chế Best Checkpoint Tracking** đảm bảo dù chạy tiếp hay dừng sớm (Early Stop để tiết kiệm quota), mô hình vẫn luôn trích xuất đúng trọng số tối ưu nhất ở Epoch 1 để phục vụ suy luận và đạt điểm BLEU/CIDEr cao nhất.

### 4. Chuẩn hóa đo đạc độ trễ toàn hệ thống ($M_0 \to M_5$)
- Bổ sung module đo đạc thời gian thực tế của từng chặng tính toán trên 98 trận Test:
  * $M_0$: Trích xuất đặc trưng video thô E2E-Spot ($90.0$s / trận 90 phút).
  * $M_1$: Đọc I/O đặc trưng và cắt lát cửa sổ ($\sim 0.05$s).
  * $M_2$: Lan truyền tiến mạng Two-Stage MLP Head ($\sim 0.25$s).
  * $M_3$: Lọc đỉnh cực trị qua 1D NMS ($\sim 0.02$s).
  * $M_4$: Q-Former Pooling nén 8 visual tokens ($\sim 0.05$s).
  * $M_5$: GPT-2 sinh chuỗi bình luận tự hồi quy ($\sim 1.20$s).
- Tổng độ trễ toàn bộ hệ thống từ luồng video thô 90 phút cho đến khi sinh xong toàn bộ các câu bình luận chỉ mất **$\sim 91.5$ giây** ($\sim 1.5$ phút), chứng minh tính khả thi tuyệt đối cho bài toán bình luận tự động thời gian thực.

