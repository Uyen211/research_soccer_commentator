# Phân Tích & Sơ Đồ Kiến Trúc Mô Hình DeLTA Lab (SoccerNet 2024 Winner)
> **Tài liệu nguồn:**
> - Paper: *SoccerNet 2024 Challenges Results* (`2409.10587v1.pdf`, Section 3: Dense Video Captioning - DVC-1 Winner).
> - Codebase: `deltalab/soccernet-caption-deltalab/` (`main.py`, `model.py`, `model_gpt.py`, `gpt.py`, `netvlad.py`, `spotting.py`, `captioning.py`, `classifying.py`).
> - Triết lý thiết kế: [`tuduykientrucmohinh.md`](tuduykientrucmohinh.md) (Đối xứng hoàn hảo với [`2304.drawio`](2304.drawio)).

---

## 1. Phân Tích Kỹ Thuật Chi Tiết & Đối Soát Mã Nguồn

### 1.1. Bản chất dữ liệu đầu vào (Input Data)
* **Không sử dụng video thô:** Hệ thống **hoàn toàn không decode video `.mp4`/`.mkv`** ở cả pha huấn luyện lẫn suy luận.
* **Đặc trưng thị giác Baidu:** Dữ liệu đầu vào là các file mảng nhị phân `1_baidu_soccer_embeddings.npy` và `2_baidu_soccer_embeddings.npy` (do Baidu trích xuất sẵn từ video 720p ở tốc độ $1\text{ fps}$).
* **Kích thước vector:** Mỗi frame tương ứng với vector **$8576$ chiều**.

### 1.2. Tính xác thực về phép biến đổi số chiều ($8576\text{-d} \rightarrow 768\text{-d}$)
* Trong `model.py` (`VideoEncoder.__init__`):
  ```python
  if not self.input_size == proj_size:
      self.feature_extractor = nn.Linear(self.input_size, proj_size)
      input_size = proj_size
      self.input_size = proj_size
  ```
* Trong `captioning.py`, `spotting.py`, `classifying.py`:
  - `args.feature_dim` được đọc tự động từ file `.npy` là `8576`.
  - `proj_size` được đặt theo LLM (`gpt2` là `768`, `gpt2-medium` là `1024`).
* Do đó, lớp Feature Encoder $E$ chính là phép chiếu tuyến tính:
  $$\mathbf{x} \in \mathbb{R}^{B \times 30 \times 8576} \xrightarrow{\text{Linear}(8576, 768)} \mathbf{z} \in \mathbb{R}^{B \times 30 \times 768}$$

### 1.3. Tính đối xứng cấu trúc giữa 2 nhánh (Spotting và Captioning)
Tương tự như kiến trúc nền tảng `2304.drawio`:
1. **Nhánh 01 · Commentary Spotting:**
   * `VCLIP`: Cửa sổ trượt $30$s trên mảng Baidu Features $[B, 30, 8576]$.
   * `ES`: Feature Encoder $E_s$ (`Linear(8576, 768)`).
   * `AS`: Temporal Aggregator $A_s$ (Q-Former Pooling).
   * `SH`: Spotting Head $S$ (Linear Classifier cho 17 lớp hành động + 1 Background).
   * `PROB`: Xác suất phân loại qua hàm **Multi-Class Softmax**.
   * `LOC`: Bộ lọc thời gian **High-Confidence NMS** (ngưỡng cắt $\ge 0.7$, cửa sổ $30$s).
   * `PROP`: Danh sách các mốc thời gian neo ($t_0, t_1, ..., t_n$).
2. **Nhánh 02 · Commentary Captioning:**
   * `CCLIP`: Cửa sổ $30$s trích xuất xung quanh mốc thời gian $t_i$ ($[B, 30, 8576]$).
   * `EC`: Feature Encoder $E_c$ (`Linear(8576, 768)` - chia sẻ kiến trúc với $E_s$).
   * `AC`: Temporal Aggregator $A_c$ (Q-Former Pooling gồm 8 Trainable Query Tokens tương tác Cross-Attention với 30 frames video).
   * `PROJECTION`: Video-to-Language Adapter (`Linear(768, 768)`) $\rightarrow$ Visual Prefix Tokens.
   * `DECODER`: Autoregressive GPT-2 Decoder với cơ chế **Visual Prefix Concatenation** và huấn luyện **End-to-End**.
   * `OUT`: Câu bình luận hoàn chỉnh neo theo mốc thời gian $t_i$.

---

## 2. Sơ Đồ Kiến Trúc (Mermaid Flowchart)

```mermaid
flowchart TB

    %% ==========================================
    %% GLOBAL INPUT
    %% ==========================================
    FEAT["Pre-extracted Baidu Video Features<br/>Untrimmed Match · 1 fps · 8576-d<br/>(baidu_soccer_embeddings.npy)"]

    %% ==========================================
    %% SPOTTING BRANCH
    %% ==========================================
    subgraph SP["01 · MULTI-CLASS COMMENTARY SPOTTING & FILTERING"]
        direction LR

        VCLIP["Sliding Feature Windows<br/>30-second Windows · 1 fps<br/>Tensor: [B, 30, 8576]"]

        ES["Feature Encoder Eₛ<br/>Linear Projection (8576-d → 768-d)<br/>Frame Features · [B, 30, 768]"]

        AS["Temporal Aggregator Aₛ<br/>Q-Former Pooling (Pre-trained)<br/>8 Queries · [B, 8, 768]"]

        SH["Spotting Head S<br/>Linear Classifier Head<br/>17 Classes + 1 Background"]

        PROB["Multi-Class Probabilities<br/>Softmax Normalization<br/>Action Confidences"]

        LOC["Temporal Localization<br/>High-confidence NMS ≥ 0.7<br/>Window = 30 seconds"]

        PROP["Temporal Proposals<br/>Verified Anchors: t₀, t₁, ..., tₙ"]

        VCLIP --> ES --> AS --> SH --> PROB --> LOC --> PROP
    end

    FEAT --> VCLIP

    %% ==========================================
    %% CAPTIONING BRANCH
    %% ==========================================
    subgraph CP["02 · BLIP-2 Q-FORMER & END-TO-END GPT-2 CAPTIONING"]
        direction LR

        CCLIP["Proposal-centered Clips<br/>30-second Context Window<br/>[B, 30, 8576] · Centered at tᵢ"]

        EC["Feature Encoder E꜀<br/>Linear Projection (8576-d → 768-d)<br/>Frame Features · [B, 30, 768]"]

        AC["Temporal Aggregator A꜀<br/>Q-Former (BLIP-2)<br/>8 Queries · [B, 8, 768]<br/>Cross-Attn (Queries ➔ Video)"]

        subgraph PROJECTION["VIDEO-TO-LANGUAGE PROJECTION"]
            direction TB
            PROJ_LLM["Linear Adapter Layer<br/>Linear(768, 768)<br/>Matches LLM Token Space"]
            PREFIX["Visual Prefix Tokens<br/>8 Latent Soft Prompts<br/>Tensor: [B, 8, 768]"]
            PROJ_LLM --> PREFIX
        end

        subgraph DECODER["AUTOREGRESSIVE GPT-2 DECODER (END-TO-END)"]
            direction TB

            PRMPT["Prompt & Text Tokens<br/>Prefix ':' + tiktoken BPE tokens"]
            WTE["Word Token Embedding (wte)<br/>Vocab 50,257 → 768-d"]

            CAT["Multimodal Prefix Concat<br/>torch.cat([Visual, Text], dim=1)<br/>Length: [B, 8 + L_text, 768]"]

            WPE["Learned Position Emb (wpe)<br/>Context Length 1024"]

            TRANS["12 Transformer Decoder Blocks<br/>Causal Self-Attention + MLP<br/><b>🔥 End-to-End Fine-Tuned (AdamW)</b>"]

            GT["Ground-truth Previous Token<br/>(Teacher Forcing · End-to-End)"]

            LM_HEAD["Language Model Head<br/>Linear(768, 50257) · Weight Tied"]

            PRED["Next Token Prediction<br/>Autoregressive Sampling (top-k=1)"]

            PRMPT --> WTE --> CAT --> WPE --> TRANS --> LM_HEAD --> PRED
            GT -->|"Teacher Forcing"| LM_HEAD
            PRED -->|"Predicted Token · Inference"| PRMPT
        end

        OUT["Generated Commentary<br/>Caption + Anchor Timestamp<br/><i>[PLAYER] plays a terrific cross...</i>"]

        CCLIP --> EC --> AC --> PROJ_LLM
        PREFIX --> CAT
        PRED --> OUT
    end

    %% ==========================================
    %% CROSS-BRANCH DATA DEPENDENCY
    %% ==========================================
    PROP -->|"Anchor timestamps tᵢ"| CCLIP

    %% ==========================================
    %% PARAMETER RELATIONSHIPS & WEIGHT TRANSFER
    %% ==========================================
    ES -.->|"Shared encoder parameters<br/>(Linear 8576-d → 768-d)"| EC

    AS -.->|"Aggregator weight transfer<br/>(Pre-trained on classifying.py)"| AC

    %% ==========================================
    %% VISUAL STYLES (Matching 2304.drawio)
    %% ==========================================
    classDef input fill:#E2E8F0,stroke:#64748B,color:#1E293B,strokeWidth:1.5px
    classDef feature fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,strokeWidth:1.5px
    classDef spot fill:#DCFCE7,stroke:#16A34A,color:#14532D,strokeWidth:1.5px
    classDef caption fill:#EDE9FE,stroke:#8B5CF6,color:#4C1D95,strokeWidth:1.5px
    classDef proposal fill:#FEF3C7,stroke:#D97706,color:#78350F,strokeWidth:1.5px,font-weight:bold
    classDef decoder fill:#F3E8FF,stroke:#9333EA,color:#581C87,strokeWidth:1.5px

    class FEAT,VCLIP,CCLIP input
    class ES,EC feature
    class AS,SH,PROB,LOC spot
    class PROP,OUT proposal
    class AC,PROJ_LLM,PREFIX caption
    class PRMPT,WTE,CAT,WPE,TRANS,LM_HEAD,PRED,GT decoder
```
