# KHUNG PHƯƠNG PHÁP LUẬN ĐỌC BÁO NGHIÊN CỨU KHOA HỌC: ĐỘ RỘNG & ĐỘ SÂU
## Literature Review Methodology: Breadth-Depth Exploration Framework for SoccerCommentator

> **Tôn chỉ phương pháp luận:**  
> Đọc báo trong nghiên cứu khoa học kỹ thuật **không phải là đọc văn học**, và cũng **không phải là đọc tóm tắt đại khái để ghi chép lại các con số SOTA của tác giả**.  
> Đọc báo là một **cuộc điều tra có chủ đích (Targeted Scientific Investigation)**: Ta cầm sẵn bản [Problem Formulation](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/guide/tuduy/problem_formulation.md) làm "kính hiển vi" và hệ quy chiếu để chất vấn, giải phẫu bài báo.  
> Mục tiêu tối thượng là: Tìm ra **những cơ chế toán học, hàm mất mát, thủ thuật kiến trúc nào có thể giải quyết các cạm bẫy thực tế của dự án**, đồng thời nhận diện sớm **những giả định sai lầm hoặc tử huyệt của các bài báo để không đi vào vết xe đổ**.

---

## 🧭 PHẦN 1: CHIỀU RỘNG (BREADTH) — ĐỊNH VỊ BÀI BÁO TRÊN BẢN ĐỒ TIẾN HÓA

Trước khi đi sâu vào chi tiết công thức, nhà nghiên cứu bắt buộc phải có cái nhìn toàn cảnh để xác định bài báo nằm ở tọa độ nào trong không gian khoa học:

```mermaid
flowchart TD
    subgraph BREADTH ["CHIỀU RỘNG: ĐỊNH VỊ TOÀN CẢNH (TAXONOMY & LINEAGE)"]
        P1["<b>1. Phân loại Paradigm</b><br/>• Dense Per-Frame vs Clip-Window vs Point Process Query?<br/>• Two-Phase (Feature-based) vs End-to-End (Raw Pixels)?<br/>• Symbolic Template vs Constrained Neural vs RAG?"]
        
        P2["<b>2. Quan hệ phả hệ & Động lực (Lineage)</b><br/>• Bài báo sinh ra để sửa chữa khiếm khuyết của bài nào?<br/>• Những bài báo sau này đã chỉ trích / khắc phục bài báo này ở đâu?<br/>• Động lực lý thuyết thực sự là gì?"]
        
        P3["<b>3. Hệ sinh thái kiểm chuẩn (Benchmark Alignment)</b><br/>• Đánh giá trên tập nào: SoccerNet-v1, v2, FineGym, Multi-Sports?<br/>• Metric sử dụng: Loose mAP (60s), Tight mAP (1-5s), CIDEr, METEOR?<br/>• Có sử dụng thêm modality phụ trợ (Audio, OCR, Text)?"]
    end
```

### 1. Phân loại Paradigm đối chiếu với Problem Formulation:
Mỗi bài báo phải được gắn nhãn ngay vào các Paradigm trừu tượng mà ta đã xác lập:
* **Đối với Action Spotting (Event Extractor):**
  * *Paradigm 1A: Dense Per-Frame Point Spotting* (ví dụ: E2E-Spot, NetVLAD++).
  * *Paradigm 1B: Temporal Window / Clip-based Proposal* (ví dụ: Soares 1D U-Net, T-DEED).
  * *Paradigm 1C: Continuous Temporal Point Process / Query-based* (ví dụ: ASTRA, TadTR).
  * *Quy trình huấn luyện:* Two-Phase (trích xuất feature offline rồi mới train temporal head) hay End-to-End (học trực tiếp từ pixel thô)?
* **Đối với Commentary Generation:**
  * *Paradigm 6A: Symbolic Slot-Filling & Template Grammar.*
  * *Paradigm 6B: Constrained Neural Decoding with Entity Masking* (ví dụ: SoccerNet-Caption, BLIP-2 DVC).
  * *Paradigm 6C: Retrieval-Augmented Generation (RAG).*

### 2. Truy vết phả hệ kỹ thuật (Lineage Tracking):
* Đặt bài báo vào dòng chảy thời gian ($2018 \to 2025$): 
  * Thế hệ 1 ($2018 - 2020$): Dùng feature 3D CNN đóng băng + NetVLAD $\to$ Độ phân giải thời gian quá thấp ($1-2$ FPS), mAP dưới $40\%$.
  * Thế hệ 2 ($2021 - 2022$): Dense Anchors + End-to-End lightweight (RegNet-Y + GSM) $\to$ Đột phá mAP chặt ($1-5\text{s}$) lên $>60\%$.
  * Thế hệ 3 ($2023 - 2024$): Multimodal Audio-Visual (ASTRA) + Ball interaction (T-DEED) + Dense Video Captioning (SoccerNet-Caption).
  * Thế hệ 4 ($2024 - 2025+$): Sa bàn tác chiến 2D (GSR) + Đọc số áo VLM (LLaMA-Vision).

---

## 🔬 PHẦN 2: CHIỀU SÂU (DEPTH) — 6 LỚP TRUY VẤN CỐT LÕI CHO DỰ ÁN

Khi đi sâu vào bài báo, ta áp dụng **6 Lớp Câu Hỏi Truy Vấn Thực Chiến** để giải phẫu tường tận tính khả thi đối với bài toán SoccerCommentator:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        6 LỚP CÂU HỎI TRUY VẤN CHIỀU SÂU (DEPTH)                        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  Lớp 1: Cặp ánh xạ toán học & Đơn vị quan sát (Data Granularity & Tensor Specs)         │
│  Lớp 2: Cơ chế hóa giải các cạm bẫy vật lý bóng đá (Soccer Domain Physics & Ambiguity) │
│  Lớp 3: Thiết kế kiến trúc & Hàm mất mát (Receptive Field & Trilemma Loss Formulation)  │
│  Lớp 4: Chi phí tài nguyên & Khả năng vận hành thời gian thực (Constraints C1, C2)     │
│  Lớp 5: Khả năng chuyển giao & Finetune trên Subset (Transferability & Data Budget)     │
│  Lớp 6: Giao diện kết nối chuỗi giữa các module (Downstream Pipeline Interface)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Lớp 1: Cặp ánh xạ toán học & Đơn vị quan sát (Tensor Specifications)
* **Quy cách đầu vào ($\mathcal{X}$):** 
  * Mô hình nhận tensor video thô $(B, C, T, H, W)$ hay nhận vector đặc trưng $(B, T, D)$?
  * Tần số lấy mẫu là bao nhiêu? ($25$ FPS hay bị downsample xuống $1-2$ FPS)?
  * *Chất vấn:* Nếu mô hình chỉ nhận feature ở $1$ FPS hoặc $2$ FPS, nó sẽ hoàn toàn bỏ lỡ các vi chuyển động tiếp xúc bóng chớp nhoáng ($40 - 80\text{ms}$).
* **Cấu trúc phân phối đầu ra ($\mathcal{Y}$):**
  * Tác giả dùng **Softmax** hay **Sigmoid (Binary Multi-label)**?
  * *Chất vấn:* Nếu dùng Softmax $(K+1)$ classes (như nguyên bản E2E-Spot), mô hình sẽ vi phạm [Ràng buộc C3](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L475) vì bóng đá thực tế có chùm biến cố dồn dập ($25\% \le 3.6\text{s}$) và $1\%$ trùng nhãn.

### Lớp 2: Cơ chế hóa giải các cạm bẫy vật lý bóng đá (Soccer Domain Physics)
Đối chiếu giải pháp của bài báo với các vấn đề bản chất từ EDA:
1. **Thảm cỏ xanh $>62\%$ và quả bóng $<0.04\%$:**  
   * Làm thế nào bài báo tránh hiện tượng sụp đổ biểu diễn (Cosine Similarity $>0.98$)?
   * Có cơ chế học sai phân chuyển động cục bộ (GSM, TSM, Optical Flow, Cross-Attention) hay chỉ nén thô qua Global Average Pooling?
2. **Cặp đôi Không - Thời gian (Spatiotemporal Landmarks - [FE2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L285)):**  
   * Bài báo phân biệt `Penalty` vs `Foul` (ranh giới 16m50), `Goal-kick` vs `Free-kick` (vạch 5m50) ra sao? 
   * Có giữ lại cấu trúc không gian ($H' \times W'$) hay làm bẹp thành vector 1D?
3. **Bất đối xứng thông tin nhân quả (Temporal Horizon - [FE3](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L306)):**  
   * Để phân biệt `Goal` vs `Shots off target`, mô hình nhìn trước tương lai bao xa? 
   * Cửa sổ tương lai $\Delta t_{\text{causal}} \in [1.5\text{s}, 3.0\text{s}]$ được tích hợp trong Receptive Field của mạng hay xử lý ở khâu hậu xử lý?
4. **Mù thị giác do đạo diễn truyền hình (`not shown` $17.81\%$ - [FE8](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L405)):**  
   * Khi camera chiếu Replay hoặc cận cảnh HLV, bài báo xử lý mẫu `not shown` thế nào? Ép học mù (nhiễm độc gradient) hay có modality âm thanh / còi bổ trợ?

### Lớp 3: Thiết kế kiến trúc & Hàm mất mát (Trilemma Loss Formulation)
* **Trường tiếp nhận thời gian (Temporal Receptive Field - [FE5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L351)):**  
  * Kiến trúc dùng TCN, Dilated Conv, Bi-GRU, Transformer Encoder-Decoder hay Mamba?
  * Receptive Field có đạt tối thiểu $\ge 15\text{s}$ để bao trọn giai đoạn chuẩn bị phạt góc và bùng nổ ăn mừng bàn thắng không?
* **Hàm mất mát hóa giải tam giác mâu thuẫn ([FE6](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L366)):**  
  * Tác giả dùng hàm phạt Dirac Delta cứng hay hàm mục tiêu làm mềm liên tục (Gaussian Soft Target - [FE4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L327))?
  * Giải quyết Imbalance $691:1$ và Background $87.7\%$ bằng kỹ thuật gì: Focal Loss, Asymmetric Loss, Balanced Mixup, hay Negative Mining?
* **Hậu xử lý ([FE7](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md#L386)):**  
  * NMS bán kính cố định hay NMS theo lớp? Có mô hình hóa ma trận Markov $P(E_{t+1} \mid E_t)$ không?

### Lớp 4: Chi phí tài nguyên & Khả năng vận hành thời gian thực (Ràng buộc C1, C2)
* **Throughput suy luận (FPS):**  
  * Tốc độ xử lý của mô hình là bao nhiêu FPS trên GPU nào? 
  * Có thỏa mãn **$\ge 25$ FPS** trên toàn trận để duy trì vùng đệm an toàn không?
* **Bộ nhớ (VRAM) & Số tham số (Parameters):**  
  * Kích thước mô hình có $\le 50\text{M}$ tham số không? 
  * Có chạy vừa vặn trên **1 GPU thương mại** (RTX 3060/4060, VRAM $12-16\text{GB}$) và để lại tài nguyên cho Module Commentary và TTS cùng chạy không?

### Lớp 5: Khả năng chuyển giao & Finetune trên Subset dữ liệu
* **Sự phụ thuộc vào dữ liệu lớn (Data Appetite):**  
  * Mô hình có bắt buộc phải train-from-scratch trên 500 trận bóng đá không? 
  * Hay họ cung cấp Pretrained Checkpoint và cho phép finetune nhanh trên một subset nhỏ ($30 - 50$ trận) với tài nguyên phòng lab?
* **Độ mở của mã nguồn:** Checkpoint, mã nguồn PyTorch và scripts huấn luyện có sẵn sàng không?

### Lớp 6: Giao diện kết nối chuỗi giữa các module (Pipeline Coupling)
* Đầu ra của Event Extractor có cung cấp đủ tuple $(t_k, c_k, s_k, \text{zone}_k, \text{vis}_k)$ cho Commentary Generation không?
* Đối với Commentary: Mô hình sinh câu có đảm bảo **Zero Hallucination (D2)**, **Speaking Budget (D1)** và **Anti-Spoil Sync (D3)** không?

---

## 📋 PHẦN 3: MA TRẬN ĐỐI CHIẾU TRUY VẤN VỚI 17 VẤN ĐỀ PROBLEM FORMULATION

Bảng tra cứu nhanh tiêu chí "soi" bài báo ứng với từng vấn đề trừu tượng đã được định hình:

| Mã Vấn Đề | Tên Vấn Đề Bản Chất Trong Project | Câu Hỏi Truy Vấn Trọng Tâm Khi Đọc Báo |
| :---: | :--- | :--- |
| **FE1** | Đơn vị quan sát & Ánh xạ toán học | Bài báo dùng Per-frame, Clip, hay Query? Dùng Softmax (loại trừ) hay Sigmoid Multi-label? |
| **FE2** | Cặp đôi Không - Thời gian & Sa bàn | Mạng có cơ chế giữ cấu trúc không gian 2D và vạch kẻ sân (16m50, 5m50) không? |
| **FE3** | Temporal Horizon trễ nhân quả | Mô hình có nhìn trước tương lai $[t_0, t_0 + \Delta t]$ ($1.5-3\text{s}$) để phân biệt Goal vs Shot không? |
| **FE4** | Nhãn mềm 4 nhóm vật lý | Dùng nhãn cứng Dirac hay hàm mật độ Gaussian? Có mô hình hóa độ rung sai số (Jitter) không? |
| **FE5** | Receptive Field bất đối xứng | Receptive field dài bao nhiêu giây? Có phân biệt Pre-event (chuẩn bị) vs Post-event (ăn mừng)? |
| **FE6** | Hàm loss Trilemma (Imbalance - Sparse) | Dùng hàm loss nào để triệt tiêu gradient từ $87.7\%$ Background và kéo lớp hiếm (Red card, Penalty)? |
| **FE7** | Hậu xử lý gom chùm & Markov | Dùng NMS cứng hay NMS theo lớp? Có ràng buộc luật bóng đá chuyển tiếp trạng thái không? |
| **FE8** | Tách rời Mù thị giác (`not shown`) | Xử lý các pha camera quay Replay/HLV ra sao? Có dùng tín hiệu âm thanh còi để phát hiện không? |
| **FG1** | Lọc ưu tiên & Bão hòa tần suất | Có cơ chế lọc bỏ sự kiện rác (Ball out, Throw-in) để chống ô nhiễm phát thanh không? |
| **FG2** | Dung hợp tự sự nhân quả Markov | Các sự kiện kề nhau $\le 3.6\text{s}$ được gộp thành một câu tự sự hay sinh rời rạc đè lấn nhau? |
| **FG3** | Ngân sách thời gian phát âm | Có kiểm soát độ dài câu sinh ra $N_{\max} \le \lfloor \Delta t \times 2.5 \rfloor$ từ không? |
| **FG4** | Im lặng chủ động vs Gap-filling | Có phân biệt bóng sống (cần im lặng) vs bóng chết (cần câu nối) không? |
| **FG5** | Điều phối phát thanh Anti-Spoil | Có cơ chế neo mốc $t_{\text{speak}}$ sau khi bóng qua vạch vôi để không làm lộ kết quả trước mắt khán giả? |
| **FG6** | Kiểm soát ảo giác tuyệt đối | Dùng template cứng, constrained decoding hay sinh tự do? Đo lường tỷ lệ ảo giác ra sao? |
| **FG7** | Hiệu chuẩn cảm xúc đa chiều | Có tính toán vector cảm xúc từ năng lượng chuyển động video và độ kịch tính trận đấu không? |
| **FG8** | Tự sự cho sự kiện `not shown` | Khi camera quay mặt HLV, câu bình luận miêu tả hành vi dưới sân hay thông báo chuyển trạng thái? |
| **FG9** | Quản trị Ký ức Diễn ngôn & Tự sự | Mô hình sinh câu độc lập từng clip hay có bộ nhớ các câu bình luận trước đó? Có giải quyết đại từ thay thế (Coreference), chống lặp từ và nhớ thẻ phạt tích lũy không? |

---

## 📝 PHẦN 4: MẪU PHIẾU GIẢI PHẪU BÀI BÁO (STANDARDIZED PAPER DIGEST TEMPLATE)

Khi đọc bất kỳ công trình nào, thông tin bóc tách phải được điền vào phiếu chuẩn hóa sau:

```markdown
# [PAPER DIGEST]: <TÊN MÔ HÌNH / MÃ ARXIV> — <TIÊU ĐỀ BÀI BÁO>

> **Tác giả & Đơn vị:**  
> **Năm & Hội nghị:**  
> **Mã nguồn & Checkpoints:**  

### 1. Định vị Paradigm & Động lực cốt lõi (Breadth)
* **Paradigm:** (Per-frame / Clip-based / Point-process / Two-phase / End-to-End)
* **Động lực kỹ thuật:** Bài báo giải quyết lỗ hổng cụ thể nào của các công trình đi trước?

### 2. Cặp ánh xạ toán học & Đặc tả Tensor (Depth: Layer 1)
* Input $\mathcal{X}$: (Kích thước tensor, frame rate, đặc trưng raw hay pre-extracted).
* Output $\mathcal{Y}$: (Số kênh nhãn, Softmax hay Sigmoid Multi-label, độ phân giải thời gian).

### 3. Giải phẫu cơ chế kỹ thuật theo 16 Vấn đề Problem Formulation (Depth: Layers 2-3)
* **Cơ chế thị giác & động học (FE1 - FE3):** Cách xử lý bóng nhỏ, cỏ xanh, sa bàn sân và khoảng trễ tương lai.
* **Cơ chế tối ưu hóa & nhãn (FE4 - FE6):** Dạng nhãn (Dirac hay Gaussian), cấu trúc hàm Loss hóa giải mất cân bằng.
* **Hậu xử lý & Che khuất (FE7 - FE8):** Chiến lược NMS, lọc Replay, xử lý âm thanh.
* **Khía cạnh ngôn ngữ & âm học (FG1 - FG8 - nếu là bài về Captioning/Commentary):** Ngân sách từ vựng, kiểm soát ảo giác, đồng bộ thời gian.

### 4. Đánh giá tính khả thi đối với dự án SoccerCommentator (Depth: Layers 4-6)
* **Thông số tài nguyên (Ràng buộc C1, C2):** FPS suy luận, VRAM tiêu thụ, số tham số mô hình.
* **Khả năng chuyển giao (Transferability):** Checkpoint có sẵn không? Có finetune được trên subset không?
* **Điểm sáng đột phá có thể kế thừa:**
* **Tử huyệt / Giả định sai lầm cần né tránh:**

### 5. Kết luận phân loại hành động:
- [ ] **CHỌN LÀM ỨNG VIÊN CỐT LÕI (CORE CANDIDATE):** Đáp ứng trọn vẹn Problem Formulation và thỏa mãn C1/C2.
- [ ] **KẾ THỪA Ý TƯỞNG CỤ THỂ (MODULE REUSE):** Chỉ trích xuất một cơ chế (Loss/Head/Feature) để ghép vào pipeline lai.
- [ ] **LOẠI BỎ (REJECT):** Vi phạm ràng buộc cứng (quá nặng, Softmax đơn nhãn, hoặc ảo giác cao).
```
