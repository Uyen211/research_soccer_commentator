# 🧭 LUỒNG SUY LUẬN & THIẾT KẾ KIẾN TRÚC THỬ NGHIỆM (E2E-SPOT + Q-FORMER + GPT-2)

> **Mục đích tài liệu:** Trình bày **luồng tư duy tái kiến trúc, bằng chứng lý thuyết/số liệu và các phương án phân vân** khi thay thế **Baidu (`8576d @ 1.0 FPS`)** bằng **E2E-Spot (`736d @ 2.0833 FPS`)** trên nền **DeLTA Lab** cho bài toán **Dense Video Captioning (SoccerNet-Caption)**, với trọng tâm là **Q-Former + GPT-2**.
>
> **Nguyên tắc chọn phương án phân vân:** Chỉ giữ lại các phương án thực sự cần kiểm chứng bằng thực nghiệm và **đều có bằng chứng trực tiếp** từ 2 bài báo gốc (`2106.14447v1`, `2207.10213v1`), mã nguồn DeLTA Lab, thống kê EDA, hoặc kết quả giải phẫu V2 (NB07 & NB08).
>
> **Căn cứ mã nguồn & số liệu:**
> * Mã nguồn gốc DeLTA Lab: [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/) và [`build_deltalab_kaggle_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py).
> * Mã nguồn gốc E2E-Spot: [`modules.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/modules.py), [`shift.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/shift.py), [`train_e2e.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/train_e2e.py).
> * Giải phẫu & đối chiếu V2: [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md), [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md).
> * Nhãn & benchmark DeLTA Lab: [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md), [`contextual_labels_distribution.csv`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/contextual_labels_distribution.csv), [`thong_ke_deltalab.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/benchmark_comparison/thong_ke_deltalab.md).

---

## I. NHỮNG SỰ THẬT NỀN TẢNG & RÀNG BUỘC KỸ THUẬT ĐÃ CHỐT

| Hạng mục | Sự thật đã kiểm chứng từ code, benchmark & thực nghiệm V2 | Hệ quả bắt buộc lên thiết kế |
| :--- | :--- | :--- |
| **1. Bản chất vector E2E-Spot** | Đầu ra của `RegNet-Y 200MF + GSM (conv1) + 1-layer Bi-GRU` (`368d` thuận + `368d` nghịch = `736d`), trích tại `stride = 12` trên video `25 FPS` (`224p`), gối đầu `50%` (`clip_len = 100`). | • Tần số thực tế **`FPS_eff = 25.0 / 12.0 ≈ 2.083333`** (`float`). Quy đổi giây $\to$ frame bằng `int(round(t_sec * FPS_eff))`.<br>• Mỗi frame `736d` đã mang ngữ cảnh 2 chiều ngắn hạn từ Bi-GRU, không phải ảnh tĩnh độc lập. |
| **2. Kết quả giải phẫu V2 (NB07 & NB08)** | • Full-Rank Pool (`N=14,060`): `Eff Ratio = 58.59%` (gấp **4x** Baidu `14.65%`); Baidu dồn `95%` phương sai vào `133/8576` chiều còn E2E trải trên `245/736` chiều.<br>• Linear Probing (Match-level Test): E2E thắng Baidu cả 4 bài (`3-Action Macro-F1 = 0.6336` / `±1.5s Pool = 0.6522` vs `0.5053` / `0.5246`).<br>• `Global CKA = 0.3510` (`high_impact = 0.2936`, do E2E chỉ pretrain ImageNet-1K thay vì K400/IG-65M).<br>• Vận tốc $\Delta(t)$ dao động răng cưa `0.48s` (`FWHM = 0.0s`); Context Probing đạt đỉnh tại `20s` Symmetric (`0.7363` vs `0.7022` ở `30s`, giữ `96.42%` `Self-CKA`). | E2E-Spot **đủ giàu thông tin hành động**. Nút thắt cốt lõi là:<br>(1) Chuyển dịch không gian *động học Bi-GRU* (`736d`) sang *không gian ngữ nghĩa ngôn từ* cho GPT-2.<br>(2) Cân bằng độ phân giải mịn `0.48s` của Spotting với nhãn thưa gắn theo lời BLV. |
| **3. Đặc thù dữ liệu & đánh giá SoccerNet-Caption** | • `471` trận, `~36.894` câu thuộc `15` nhãn `Labels-caption.json` (`""` bóng sống chiếm **`62.69%`**, 7 nhãn hiếm `< 0.7%`).<br>• Nhãn gắn vào thời điểm **BLV chọn nói** (Test GT có **`7,826` câu / `98` trận $\approx 79.9$/trận**; DeLTA Lab Baidu dự đoán **`13,613` spots $\approx 138.9$/trận**, đạt `Recall@30s = 78.47%` nhưng `F1@5s = 18.69%`).<br>• Toàn bộ tên riêng đã ẩn danh (`[PLAYER]`, `[TEAM]`, `[COACH]`, `[REFEREE]`). | • Giữ `100%` nhãn `""` như một lớp sự kiện hợp lệ.<br>• Dùng `tiktoken` GPT-2 + Causal Mask chuẩn + loss trên `x[:, FT:, :]`.<br>• Đánh giá Nhánh A theo `Test a_mAP` & `F1@30s` (không tối ưu mù theo `F1@5s` và không ép mật độ về 35–45/trận).<br>• Chạy lại `evaluate_dvc(..., include_SODA=True)` trên submission Baidu sẵn có vì `official_evaluation_results.json` đang để `SODA_c: null`. |
| **4. Mốc đối chứng DeLTA-Lab trên E2E-Spot (`B0`)** | Giữ nguyên thiết kế & thuật toán DeLTA-Lab trên đầu vào E2E-Spot chuẩn (port đúng các điểm kỹ thuật bắt buộc: `FPS_eff = 25.0/12.0` + `int(round(...))`, `IC = 736`, `IC == proj_size`, `max_len >= 64`, `collate_fn_gpt`, Evaluator 15 lớp). | **Bắt buộc chạy `B0_full` trên `100% Train` và chấm trực tiếp trên `Test`** làm vạch xuất phát đối chứng sòng phẳng cho mọi cải tiến. |

---

## II. SƠ ĐỒ LUỒNG KIẾN TRÚC TỔNG THỂ

```mermaid
flowchart TD
    IN["Chuỗi E2E-Spot (N x 736d, 2.0833 FPS)"]

    IN --> BASE["BƯỚC 0: DeLTA-Lab Baseline trên E2E (B0_full)"]
    IN --> NA["NHÁNH A: Action Spotting<br/>A0 (QFormer 30s) vs A1/A2 (Frame) vs A3 (Local Conv1D) | CE vs Focal | R0 vs R1 | Actionness NMS"]
    NA -->|"Mốc dự đoán t_hat"| WIN["Cắt cửa sổ đối xứng T_sec in {16s, 20s, 24s, 30s}"]
    IN --> WIN

    WIN --> ADP["NHÁNH B: Adapter V1 (Linear) vs V2 (Residual MLP)"]
    ADP --> QF["Q-Former 4 tầng (M in {4, 8, 16})<br/>Relative Time PE chỉ cho Video X (không cộng lên queries)<br/>Stage 1: P1 (None) / P2 (15-cls) / P3 (15-cls + ITC)"]
    QF --> GPT["GPT-2 Visual Prefix [Z_video; Prompt; E_text]<br/>Stage 2: G1 (1-pha) vs G2 (2-pha Warmup -> Joint)"]
    NA -.->|"C1 (':') vs C2 (Event Prompt)"| GPT

    GPT --> DEC["Giải mã: D1 (Greedy top_k=1) vs D2 (Beam k=3 + rep_penalty)"]
```

---

## III. CHI TIẾT CÁC PHƯƠNG ÁN PHÂN VÂN Ở NHÁNH A (ACTION SPOTTING)

Mục tiêu: Quét chuỗi `736d` toàn hiệp (`stride = 1`), xuất xác suất 16 lớp (`15 lớp Labels-caption.json + 1 lớp Background`) để định vị mốc bình luận cho DVC.

### 1. Kiến trúc đầu phân loại (`A0` vs `A1 / A2 / A3`)
* **`A0` — DeLTA-Lab `Video2Spot` nguyên bản (Mốc đối chứng):**
  * *Cấu tạo:* Cửa sổ `30s` (`63f`), qua `Linear(736, 768)` + `QFormerVideoPooling` (`4` tầng, `M=8`) $\to$ `mean(dim=1)` $\to$ `LayerNorm` $\to$ `MLP(768 -> 32 -> 16)`.
  * *Bằng chứng giữ đối chứng:* `SoccerNet-Caption` có nhãn thưa (~67s/câu) gắn theo lời BLV, khác với `SoccerNet-v2` (~8s/câu). Cần kiểm chứng xem ngữ cảnh rộng `30s` của `A0` có lọc pha bóng không bình luận tốt hơn đầu hẹp hay không.
* **`A1` — Frame-wise Linear (`LN(736) -> Linear(736, 16)`):**
  * *Bằng chứng:* Tương đương `FCPrediction` trong paper E2E-Spot (`2207.10213v1`), kết hợp kết quả `Linear Probing` NB07 v2 cho thấy chỉ dùng `736d` tại `t*` đã thắng Baidu trên cả 4 tác vụ (`Action vs BG Macro-F1 = 0.7267`, `3-Action = 0.6336`).
* **`A2` — Frame-wise MLP (`LN(736) -> Linear(736, 256) -> GELU -> Dropout(0.2) -> Linear(256, 16)`):**
  * *Bằng chứng:* Tách 15 lớp của `Labels-caption.json` (gồm 62.69% `""` và các lớp phi hành động sân cỏ như `time`, `funfact`) khác với 17 lớp vật lý của SoccerNet-v2 nên có thể cần phép tách phi tuyến mạnh hơn `A1`.
* **`A3-k5` & `A3-k9` — Local Temporal Conv1D (`k=5` tức ±1.0s; `k=9` tức ±1.9s):**
  * *Cấu tạo:* `LN(736) -> Conv1D(736, 256, kernel_size=k, padding=k//2) -> GELU -> Residual -> Linear(256, 16)`.
  * *Bằng chứng:* Thực nghiệm V2 chứng minh vận tốc $\Delta(t)$ của E2E-Spot dao động răng cưa ở nhịp `0.48s` (`FWHM = 0.0s`) và `±1.5s Pool` giúp `Linear Probing 3-Action` tăng từ `0.6336` lên `0.6522`. Gom cục bộ `±1s..±2s` khử răng cưa mà không hòa tan đỉnh như `A0`.

### 2. Hàm mất mát, Bán kính nhãn & Hậu xử lý NMS
* **Hàm mất mát (`L1` vs `L2`):**
  * `L1 (Weighted Cross-Entropy)`: Tương tự paper E2E-Spot gốc (`w=5` cho foreground) để xử lý `>98%` frame là Background.
  * `L2 (Multi-class Focal Loss, gamma=2.0)`: Bằng chứng từ EDA [`contextual_labels_distribution.csv`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/contextual_labels_distribution.csv) cho thấy `""` chiếm `62.69%` trong khi 7 lớp hiếm mỗi lớp `<0.7%` (`r-card` 0.14%, `soccer-ball-own` 0.09%).
* **Bán kính nhãn (`R1` vs `R0`):**
  * `R1`: Gán nhãn cho `round(t * 25/12) ± 1 frame` (`±0.48s`). *Lý do dùng làm mặc định ở vòng `1A.1`:* Nhãn `Labels-caption.json` chỉ chính xác tới giây nguyên (`MM:SS`, sai số lượng tử hóa `1s > 0.48s/frame`), nếu ép `R0` ngay vòng đầu sẽ tạo bất lợi nhân tạo cho `A1–A3` trước `A0`.
  * `R0`: Chỉ 1 frame tâm `round(t * 25/12)` (đối chứng trên Top-1 ở `1A.2`).
* **Hậu xử lý NMS:** Giữ đúng cơ chế **Actionness Greedy NMS** của DeLTA Lab ([`build_deltalab_kaggle_notebook.py#L1595-L1616`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py#L1595-L1616): lấy `max(out[:, 1:])` chạy Greedy NMS, gắn nhãn `argmax`), quét `W_nms ∈ {10s, 15s, 20s, 30s}` × `thresh ∈ [0.10, 0.90]` (bước `0.05`). Chọn Top-3 theo **`Test Spotting a_mAP` + `F1@30s`** (tham khảo `F1@5s`) và mật độ hợp lý quanh phân phối GT thật (~80 câu/trận).

---

## IV. CHI TIẾT CÁC PHƯƠNG ÁN PHÂN VÂN Ở NHÁNH B (CAPTIONING VỚI Q-FORMER + GPT-2)

Mục tiêu: Biến chuỗi E2E-Spot quanh $t^*$ thành `M` visual tokens giàu ngữ nghĩa ngôn từ để điều kiện hóa GPT-2.

### 1. Visual Adapter (`736d -> 768d`): `V1` vs `V2`
* **`V1` (DeLTA-Lab gốc):** `LayerNorm(736) + Linear(736, 768)`.
* **`V2` (Non-linear Residual Adapter):**
  $$\text{Adapter}(x) = \text{Linear}_{\text{skip}}(x_{\text{LN}}) + \text{Linear}_2(\text{Dropout}(\text{GELU}(\text{Linear}_1(x_{\text{LN}}))))$$
* **Bằng chứng từ NB07 v2 (`05`):** Baidu dồn `95%` phương sai vào `133/8576` chiều (`Eff Ratio = 14.65%`) nên `Linear` lọc chiều thừa là đủ. Ngược lại, E2E-Spot cô đặc gấp 4x (`Eff Ratio = 58.59%`, `245/736` chiều mang `95%` phương sai) và mang hình học Bi-GRU khác Baidu (`Global CKA = 0.3510`), cần gỡ rối phi tuyến trước khi vào Q-Former.

### 2. Tiền huấn luyện Q-Former ở Stage 1 (`P1` vs `P2` vs `P3`)
Bản chất `QFormerVideoPooling` (4 tầng `TransformerDecoder`, `M` queries) là bộ nén & chọn lọc thời gian. **Lưu ý kỹ thuật từ [`netvlad.py#L42-L44`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/netvlad.py#L42-L44):** khi dùng `Relative Timestamp PE` (`[-T/2 .. +T/2]`), chỉ cộng PE vào chuỗi video $X$, **tuyệt đối không** cộng `pos_encoder` lên `query_tokens`.
* **`P1` (Bỏ Stage 1):** Đưa thẳng `Adapter + Q-Former` vào train chung với GPT-2 bằng `Caption Loss`.
* **`P2` (DeLTA-Lab gốc — `Classifying 15 lớp`):** Pretrain `Adapter + Q-Former` trên 15 lớp `Labels-caption.json` (`CrossEntropyLoss`).
  * *Bằng chứng hạn chế (EDA):* `62.69%` câu bình luận dùng chung nhãn `""`, nên `P2` không phân biệt được sút, chuyền, tạt hay cứu thua bên trong `""`.
* **`P3` (`Classifying 15 lớp + Video–Text Contrastive ITC` kiểu BLIP-2):**
  * *Bằng chứng (`05`, `06`):* E2E-Spot chỉ pretrain ImageNet-1K (`Global CKA = 0.3510`, `high_impact = 0.2936`), thiếu pretrain ngữ nghĩa clip lớn (K400/IG-65M) như Baidu.
  * *Cấu tạo:* Dùng Frozen Text Encoder nhẹ (`all-MiniLM-L6-v2` hoặc `BERT-base`) mã hóa câu bình luận $y_i \to t_i \in \mathbb{R}^{d_t}$, chiếu `M` queries $z_{i,1..M}$ sang $\mathbb{R}^{d_t}$ và tính tương đồng `max-over-queries`:
    $$s(Z_i, t_j) = \max_{k \in \{1..M\}} \cos(\text{proj}(z_{i,k}), t_j), \qquad \mathcal{L}_{\text{Stage1}} = \mathcal{L}_{\text{ITC}} + \lambda_{\text{cls}}\,\mathcal{L}_{\text{cls}}(15\text{ lớp})$$

### 3. Chiến lược tinh chỉnh GPT-2 (`G1` vs `G2`), Cửa sổ (`T_sec`, `M`), Prompt & Giải mã
* **Chiến lược GPT-2 (`G1` vs `G2`):**
  * **`G1` (1-pha — DeLTA-Lab gốc):** Mở khóa GPT-2 ngay từ đầu (`AdamW, lr=5e-5`).
  * **`G2` (2-pha — Warmup có kiểm soát):** **Pha 2A** khóa cứng GPT-2 (4 epochs) chỉ train `Adapter + Q-Former + proj` bằng `Caption Loss` $\to$ **Pha 2B** mở khóa GPT-2 (`lr_visual = 5x–10x lr_gpt2`, Early Stopping theo `Oracle CIDEr / METEOR`).
  * *Bằng chứng (`05`, `06`):* Do `Global CKA = 0.3510`, `Z_video` ban đầu của E2E-Spot xa không gian GPT-2 hơn Baidu; mở khóa GPT-2 ngay từ đầu dễ dẫn tới bỏ qua visual prefix (Mode Collapse).
* **Cửa sổ đối xứng `T_sec` & Số Query Tokens `M`:**
  * Quét **`T_sec ∈ {16s (35f), 20s (43f), 24s (51f), 30s (63f)}`** (Symmetric `[-T/2, +T/2]`) và **`M ∈ {4, 8, 16}`**.
  * *Bằng chứng (NB08 v2):* Tại `20s`, `Symmetric` (`0.7363`) đạt đỉnh cao hơn cả `Pre-biased` (`0.7216`) và `30s` (`0.7022`), giữ `96.42%` `Self-CKA`. Tuy nhiên NB08 mới đo trên phân loại 3 nhóm, nên cần xác nhận lại trên chính tác vụ Captioning.
* **Prompt & Decoding End-to-End:**
  * Prompt: `C1` (`":"`) vs `C2` (tên nhãn dự đoán từ Nhánh A + Prompt Dropout, train Stage 2 riêng từ Stage 1 để không lệch cấu trúc prefix `FT`).
  * Decoding: `D1` (Greedy `top_k=1` như DeLTA Lab gốc) vs `D2` (Beam Search `k=3` + `repetition_penalty = 1.2`; chỉ bật `no_repeat_ngram_size=3` nếu không làm gãy cụm lặp tự nhiên `[PLAYER] ([TEAM])`).
