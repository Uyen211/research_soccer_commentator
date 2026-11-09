# Phân Tích & Sơ Đồ Kiến Trúc Mô Hình OPPO (SoccerNet 2023 Winner)

> **Tài liệu nguồn:**
> - Technical Report: *Technical Report for Soccernet 2023 - Dense Video Captioning* ([`2411.00882v1.md`](../raw-paper/paper-md/Nhom_1_Dense_Video_Captioning_DVC_SDVC/2411.00882v1.md) / [`2411.00882v1.pdf`](../raw-paper/paper-pdf/Nhom_1_Dense_Video_Captioning_DVC_SDVC/2411.00882v1.pdf)).
> - Challenge Summary: *SoccerNet 2023 Challenges Results* ([`2309.06006v1.md`](../raw-paper/paper-md/Nhom_3_Bao_Cao_Ky_Yeu_SoccerNet/2309.06006v1.md), Section 4: Dense Video Captioning, Đội D1 - OPPO).
> - Triết lý thiết kế: [`tuduykientrucmohinh.md`](tuduykientrucmohinh.md) (Đối xứng cấu trúc, bám sát triển khai thực tế).

---

## 1. Phân Tích 6 Bước Kiến Trúc (Architectural Analysis)

### 1.1. Problem Decomposition (Phân rã bài toán)
* **Bối cảnh:** SoccerNet 2023 là mùa giải đầu tiên khởi xướng bài toán **Dense Video Captioning (DVC)** trên bóng đá.
* **Đầu vào (Input):** Video trận đấu bóng đá nguyên bản dài 90 phút (Untrimmed Video, 720p @ 25 fps) và câu lệnh gợi ý (Text / Prompt: `"Describe the soccer action:"`).
* **Đầu ra (Output):** Các cặp `(Timestamp, Generated Caption)` mô tả chi tiết, sinh động các pha bóng (ví dụ: `[PLAYER] ([TEAM]) sends a long ball across the pitch, but it misses its target`).
* **Thách thức cốt lõi mà OPPO giải quyết:**
  1. *Thích ứng từ mô hình ảnh 2D sang video chuỗi thời gian:* BLIP gốc chỉ nhận 1 ảnh tĩnh 2D. OPPO phải bổ sung cơ chế học thứ tự thời gian trên chuỗi 32 khung hình.
  2. *Nút thắt bùng nổ token (Token Explosion):* 32 frames qua ViT sinh ra tới $32 \times 256 = 8192$ visual tokens. Nếu đưa thẳng vào LLM/Decoder sẽ gây quá tải bộ nhớ và loãng thông tin.
  3. *Lọc nhiễu hậu cảnh và sự kiện trùng lặp (Dense False Positives):* Quét cửa sổ trượt sinh ra hàng nghìn câu bình luận rác ở các giây không có bàn thắng hay lỗi.
  4. *Hợp nhất ngữ nghĩa đa mô hình (Multi-Model Semantic Fusion):* Kết hợp nhiều mô hình (BLIP, BLIP-2, Flamingo) mà không làm mất các chi tiết bổ trợ lẫn nhau (ví dụ: một mô hình nhận ra "phạt góc", mô hình kia nhận ra "thay người").

---

### 1.2. Functional Decomposition (Phân rã chức năng)

Hệ thống được tổ chức thành 2 nhánh chính hoạt động tương hỗ theo quy trình 2 giai đoạn (Two-Stage Pipeline):

#### Nhánh 01 · Temporal Proposal Localization & Dual Filtering (Định vị & Lọc kép)
1. **Multi-size Sliding Windows:** Quét qua toàn bộ 90 phút (chu kỳ 10 giây chọn 1 mốc, cắt cửa sổ 32 giây xung quanh: 16s trước và 16s sau, lấy 1 frame/giây $\rightarrow$ 32 frames).
2. **Dense Candidate Generator:** Chạy mô hình Video-Adapted BLIP sinh câu bình luận ứng viên sơ bộ kèm điểm số tự tin (Confidence Score).
3. **Central De-duplication (Khử trùng lặp trung tâm):** Đếm số câu bình luận giống nhau ở các giây liền kề, chọn mốc thời gian ở chính giữa (median timestamp) làm đại diện, loại bỏ các đỉnh trùng lặp.
4. **VideoCLIP Background Information Filtering (Lọc hậu cảnh):** Huấn luyện 3 mô hình VideoCLIP (chỉ patch embedding, chỉ position embedding, và kết hợp cả hai) để phân biệt tiền cảnh (có pha bóng) vs hậu cảnh (pha bóng chết/đi bộ). Tính điểm trung bình có trọng số.
5. **High-Confidence Threshold Filtering:** Đặt ngưỡng lọc nghiêm ngặt **$\ge 0.875$** $\rightarrow$ loại bỏ toàn bộ ứng viên điểm thấp, giúp điểm số METEOR tăng vọt $+6.124\%$.
6. **Temporal Proposals:** Xuất ra danh sách mốc thời gian neo tin cậy ($t_0, t_1, ..., t_n$).

#### Nhánh 02 · Perceiver-Resampler BLIP Captioning & LLM Fusion (Sinh thuyết minh & Hợp nhất LLM)
1. **Proposal-centered Context Windows:** Lấy mốc thời gian neo $t_i$ làm tâm, trích xuất chuỗi 32 khung hình $[t_i - 16s, t_i + 16s]$ được crop ngẫu nhiên $256 \times 256$ và lật ngang tăng cường dữ liệu.
2. **Vision Encoder $E$ (ViT + Temporal Embedding Layer):**
   * Sử dụng Vision Transformer (ViT-Base hoặc ViT-Large) trích xuất 256 spatial tokens trên mỗi frame.
   * Bổ sung **Temporal Embedding Layer** để mô hình học được mối quan hệ nhân quả và dòng chảy thời gian giữa 32 frames.
3. **Temporal Aggregator $A$ (Perceiver Resampler - Flamingo style):**
   * Khởi tạo tập hợp các **Learned Latent Queries** có chiều dài cố định.
   * Thực hiện **Cross-Attention**: Các Latent Queries đóng vai trò là bên truy vấn, quét qua toàn bộ $8192$ tokens không gian-thời gian từ ViT để chắt lọc thành tập vector latent cô đọng có kích thước cố định.
4. **Text Encoder (BERT):** Trích xuất đặc trưng ngôn ngữ hai chiều từ câu prompt văn bản.
5. **Image-Grounded Text Decoder (BLIP):** Kết hợp đặc trưng thị giác từ Perceiver Resampler và đặc trưng văn bản từ BERT qua Cross-Attention để sinh câu bình luận tự hồi quy.
6. **Vicuna-7B LLM Semantic Fusion:** Nhận các câu dự đoán từ các mô hình thành phần (BLIP Base/Large, BLIP-2, Flamingo) tại cùng một mốc thời gian, dùng LLM Vicuna-7B để tổng hợp, hợp nhất và tinh chỉnh thành một câu hoàn chỉnh, giàu ngữ nghĩa nhất.

---

### 1.3. Data Flow Analysis & Tensor Tracing (Truy vết luồng dữ liệu)

| Chặng xử lý | Tensor đầu vào | Phép toán / Module | Tensor đầu ra | Ý nghĩa ngữ nghĩa |
| :--- | :---: | :---: | :---: | :--- |
| **Video Sampling** | Video 90 min ($25$ fps) | Lấy 16s trước & 16s sau ($1$ fps) | $[B, 32, 3, 256, 256]$ | Cửa sổ 32 khung hình video cục bộ |
| **ViT Patch Projection** | $[B, 32, 3, 256, 256]$ | ViT Patch Embedding ($16 \times 16$) | $[B \times 32, 256, D_{vit}]$ | 256 spatial tokens cho mỗi frame |
| **Temporal Embedding** | $[B \times 32, 256, D_{vit}]$ | Reshape $+$ Temporal Position Embedding | $[B, 32 \times 256, D_{vit}]$ | Vector đặc trưng không gian - thời gian ($8192$ tokens) |
| **Perceiver Resampler** | Queries: $[B, N_q, D]$<br/>Keys/Values: $[B, 8192, D_{vit}]$ | Multi-Head Cross-Attention (Queries ➔ Video) | $[B, N_q, D]$ | Nén $8192$ tokens thành $N_q$ latent queries cố định |
| **Text Encoder (BERT)** | Text Prompt: `"Describe action:"` | Bidirectional Self-Attention | $[B, L_{text}, D_{bert}]$ | Biểu diễn ngữ nghĩa câu lệnh gợi ý |
| **Image-Grounded Decoder** | Latent Visual Queries $+$ Text Tokens | Causal Masked Self-Attn $+$ Cross-Attn | $[B, L_{gen}, Vocab]$ | Phân phối xác suất từ kế tiếp |
| **Central De-duplication** | Dense Candidates dọc trận | Gom cụm câu lặp lân cận $\rightarrow$ chọn trung vị | Filtered Proposals | Xóa bỏ các mốc thời gian trùng lặp |
| **VideoCLIP & Threshold** | Candidate Captions & Scores | Weighted Mean $+$ Ngưỡng $\ge 0.875$ | Verified Anchors $t_i$ | Loại bỏ triệt để các pha bóng rác |
| **Vicuna-7B Fusion** | Multi-model sentences | Prompt LLM tinh chỉnh ngữ nghĩa | Single Final Caption | Câu bình luận tổng hợp đầy đủ chi tiết |

---

### 1.4. Bảng So Sánh Hiệu Quả Cải Tiến (Theo Báo Cáo Gốc Của OPPO)

| Phương pháp | Bộ lọc (Filter) | CIDEr@30 | METEOR@30 | Ghi chú kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **Flamingo** | - | 23.028 | 20.908 | Baseline so sánh |
| **BLIP-2** | - | 22.427 | 21.558 | Baseline so sánh |
| **BLIP gốc (ViT-Large)** | - | 23.107 | 21.131 | Chưa có Perceiver Resampler |
| **BLIP + Perceiver Resampler** | - | 25.563 | 21.708 | $+0.66\%$ METEOR, $+2.45$ CIDEr nhờ nén latent |
| **BLIP + Perceiver Resampler** | Threshold = 0.870 | 66.902 | 26.412 | Lọc hậu cảnh sơ bộ |
| **BLIP + Perceiver Resampler** | **Threshold = 0.875** | **70.116** | **26.832** | **Cấu hình tối ưu nhất (+6.124% METEOR)** |
| **BLIP + Perceiver Resampler** | Threshold = 0.880 | 75.682 | 26.808 | CIDEr cao nhất nhưng METEOR giảm nhẹ |

---

## 2. Sơ Đồ Kiến Trúc Chi Tiết (Mermaid Syntax)

```mermaid
flowchart TB

    %% ==========================================
    %% GLOBAL INPUT
    %% ==========================================
    V["Soccer Broadcast Video<br/>Untrimmed Match · 90 Minutes · 720p @ 25 fps<br/>(32-frame Context Window Sampling · 1 fps)"]

    %% ==========================================
    %% SPOTTING BRANCH
    %% ==========================================
    subgraph SP["01 · TEMPORAL PROPOSAL LOCALIZATION & DUAL FILTERING"]
        direction LR

        VCLIP["Sliding Video Windows<br/>Multi-size Sliding Windows (32s)<br/>Step = 10s · 32 Frames [B, 32, 3, 256, 256]"]

        GEN_S["Dense Candidate Generator<br/>Video-Adapted BLIP Captioner<br/>Generate Candidate Captions + Scores"]

        DEDUP["Central De-duplication<br/>Neighbor Duplicate Sentence Counting<br/>Select Central Median Timestamp"]

        VCLIP_FILT["VideoCLIP Background Filter<br/>3 Ensemble Models (Patch & Position Emb)<br/>Weighted Mean Foreground Scoring"]

        CONF["Confidence Thresholding<br/>Threshold Filter: Score ≥ 0.875<br/>(+6.12% METEOR / CIDEr: 70.12)"]

        TOP1["Multi-Model Candidate Scorer<br/>BLIP, BLIP-2, Flamingo Weighted Rank<br/>Select Top-1 High-Confidence Score"]

        PROP["Verified Anchor Proposals<br/>Timestamps: t₀, t₁, ..., tₙ<br/>(Background-filtered Action Spots)"]

        VCLIP --> GEN_S --> DEDUP --> VCLIP_FILT --> CONF --> TOP1 --> PROP
    end

    V --> VCLIP

    %% ==========================================
    %% CAPTIONING BRANCH
    %% ==========================================
    subgraph CP["02 · PERCEIVER-RESAMPLER BLIP CAPTIONING & LLM FUSION"]
        direction LR

        CCLIP["Proposal-centered Clips<br/>32-second Context Window<br/>[tᵢ - 16s, tᵢ + 16s] · 32 Frames"]

        EV["Vision Encoder E (ViT)<br/>Visual Transformer (Base / Large)<br/>Patch Projection: [B × 32, 256, D]"]

        TE["Temporal Embedding Layer<br/>Learn Temporal Video Order<br/>Tensor: [B, 32 × 256, D]"]

        %% Subgraph: Perceiver Resampler
        subgraph RESAMPLER["TEMPORAL AGGREGATOR A · PERCEIVER RESAMPLER"]
            direction TB
            QTOK["Learned Latent Queries<br/>Fixed-length Latent Query Tokens<br/>Tensor: [B, N_query, D]"]
            ATTN_RES["Multi-Head Cross-Attention<br/>Queries ➔ Spatiotemporal Video<br/>Compress 8192 tokens → N_query"]
            LATENT_OUT["Unified Visual Latents<br/>Compact Spatiotemporal Bottleneck<br/>Tensor: [B, N_query, D]"]

            QTOK --> ATTN_RES --> LATENT_OUT
        end

        %% Subgraph: Text Encoder
        subgraph TEXT_BLOCK["TEXT ENCODER & PROMPT"]
            direction TB
            PROMPT["Text Prompt Input<br/>'Describe the soccer action:'"]
            BERT["Text Encoder (BERT)<br/>Bidirectional Self-Attention<br/>Language Feature Tokens"]
            PROMPT --> BERT
        end

        %% Subgraph: Text Decoder & LLM Fusion
        subgraph DECODER["IMAGE-GROUNDED TEXT DECODER & LLM REFINEMENT"]
            direction TB

            CROSS_ATTN["Visual Cross-Attention<br/>Text Tokens ➔ Latent Visual Queries<br/>Grounding on Perceiver Output"]

            CAUSAL_DEC["Causal Transformer Decoder<br/>Autoregressive Masked Generation<br/>Feedforward & LayerNorm"]

            VICUNA["Vicuna-7B LLM Semantic Fusion<br/>Merge Multi-Model Complementary Sentences<br/>(e.g., Substitution + Corner Kick Refine)"]

            PRED["Next Word / Sentence Prediction<br/>Confidence-Weighted Generation"]

            GT["Ground-truth Training Targets<br/>AdamW (lr=2e-4, Cosine Decay, Warmup 200)"]

            CROSS_ATTN --> CAUSAL_DEC --> VICUNA --> PRED
            GT -->|"Teacher Forcing"| CAUSAL_DEC
            PRED -->|"Autoregressive Loop"| CROSS_ATTN
        end

        OUT["Generated Soccer Commentary<br/>Caption + Timestamp<br/><i>[PLAYER] ([TEAM]) sends a long ball...</i>"]

        CCLIP --> EV --> TE
        TE -->|"Spatiotemporal video tokens [B, 32×256, D]"| ATTN_RES
        LATENT_OUT --> CROSS_ATTN
        BERT --> CROSS_ATTN
        PRED --> OUT
    end

    %% ==========================================
    %% CROSS-BRANCH DATA DEPENDENCY
    %% ==========================================
    PROP -->|"Anchor timestamps tᵢ"| CCLIP

    %% ==========================================
    %% PARAMETER & ARCHITECTURAL RELATIONSHIPS
    %% ==========================================
    GEN_S -.->|"Candidate generation powered by identical BLIP architecture"| DECODER

    %% ==========================================
    %% VISUAL STYLES (Matching 2304.drawio & deltalab.drawio)
    %% ==========================================
    classDef input fill:#E2E8F0,stroke:#64748B,color:#1E293B,strokeWidth:1.5px
    classDef feature fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,strokeWidth:1.5px
    classDef spot fill:#DCFCE7,stroke:#16A34A,color:#14532D,strokeWidth:1.5px
    classDef caption fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95,strokeWidth:1.5px
    classDef proposal fill:#FEF3C7,stroke:#D97706,color:#78350F,strokeWidth:1.5px,font-weight:bold
    classDef decoder fill:#F3E8FF,stroke:#9333EA,color:#581C87,strokeWidth:1.5px

    class V,VCLIP,CCLIP,PROMPT input
    class EV,TE,BERT feature
    class GEN_S,DEDUP,VCLIP_FILT,CONF,TOP1 spot
    class PROP,OUT proposal
    class QTOK,ATTN_RES,LATENT_OUT,CROSS_ATTN,CAUSAL_DEC caption
    class VICUNA,PRED,GT decoder
```

