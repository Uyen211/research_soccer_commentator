# 🧭 LUỒNG SUY LUẬN & KẾ HOẠCH THỰC NGHIỆM CHỌN KIẾN TRÚC (E2E-SPOT + GPT-2)

> **Tính chất tài liệu:** Đây là tài liệu **phân tích luồng suy luận và thiết lập ma trận thử nghiệm (Ablation Plan)** để kiểm chứng từng giả thuyết khi chuyển từ **Baidu (`8576d`)** sang **E2E-Spot (`736d`)** trên nền baseline **DeLTA Lab**. **Chưa chốt kiến trúc cuối cùng** cho đến khi có kết quả định lượng trên tập Validation.
>
> **Căn cứ mã nguồn & số liệu:**
> * Baseline gốc DeLTA Lab: [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/) (`main.py`, `classifying.py`, `captioning.py`, `spotting.py`, `model.py`, `model_gpt.py`, `netvlad.py`, `dataset.py`, `train.py`, `gpt.py`).
> * Kiến trúc E2E-Spot gốc: [`modules.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/modules.py), [`shift.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/shift.py), [`train_e2e.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/train_e2e.py).
> * Số liệu giải phẫu & nhãn: [`BAO_CAO_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/BAO_CAO_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md), [`optimal_temporal_window_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results/optimal_temporal_window_report.json), [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md).

---

## I. NHỮNG SỰ THẬT NỀN TẢNG ĐÃ CHỐT (KHÔNG TRANH CÃI)

| Hạng mục | Sự thật đã kiểm chứng từ code & số liệu | Hệ quả bắt buộc |
| :--- | :--- | :--- |
| **Đặc trưng E2E-Spot** | `RegNet-Y 200MF + GSM (conv1) + Bi-GRU 1 tầng` (`nn.GRU(368, 368, bidirectional=True)`), trích tại `stride = 12` trên video `25 FPS` (`224p`). | Tần số thực tế **`FPS_eff = 25.0 / 12.0 ≈ 2,0833`** (`float`). Quy đổi mốc giây bằng `round(t * FPS_eff)`. |
| **Định lượng E2E vs Baidu** | E2E `736d` có Effective Ratio **`32,20%`** (Baidu `2,23%`), đỉnh vận tốc tại **`+0,7s`** (Baidu `+5,5s`), Linear Probing 1 frame đạt Macro-F1 **`0,6995`** (Baidu `0,4664`), CKA với Baidu = **`0,3949`**. | **Không dùng Q-Former cho Spotting** (làm nhòe xung `+0,7s`). Tách thành 2 nhánh: Nhánh A (Spotting ở mức frame) & Nhánh B (Captioning). |
| **Dữ liệu SoccerNet-Caption** | 471 trận, 36.894 câu thuộc 15 nhãn `Labels-caption.json`, trong đó nhãn rỗng `""` (pha bóng sống) chiếm **`62,69%`**; câu văn bản ẩn danh (`[PLAYER]`, `[TEAM]`...). | Giữ 100% nhãn `""`. Dùng `tiktoken` GPT-2 nguyên bản + **Causal Mask chuẩn** + loss chỉ tính trên token văn bản (theo `dataset.py` & `gpt.py`). |
| **Kiểm soát hội tụ** | Chưa biết trước số epoch tối ưu khi đổi sang E2E-Spot. | **Không chốt cứng số epoch** (`10`, `15`...); dùng `max_epochs` rộng + **Early Stopping** trên tập Val và lưu Best Checkpoint. |

---

## II. SƠ ĐỒ LUỒNG SUY LUẬN TỔNG THỂ (CÁC ĐIỂM CẦN THỬ NGHIỆM)

```mermaid
flowchart TD
    IN["E2E-Spot Sequence (T x 736 chieu, 2.0833 FPS)"]

    IN --> NA["NHANH A: Action Spotting Head (Can test kien truc, loss, NMS)"]
    NA -->|"Moc thoi gian t* va nhan du doan"| WIN["Cat cua so ngu canh (Can test T trong 10s, 16s, 20s, 30s)"]
    IN --> WIN

    WIN --> ADP["NHANH B: Visual Adapter + 1 PosEnc (Can test Linear vs MLP, 736d vs 368+368)"]
    ADP --> QF["Q-Former 4 tang + Proj (Can test M trong 4, 8, 12, 16 va Pretrain P1, P2, P3)"]
    QF --> GPT["GPT-2 (Can test 1-pha vs 2-pha, Prompt co dieu kien, LR, Greedy vs Beam)"]
    NA -.->|"Tuy chon: Nhan su kien lam Prompt"| GPT

    GPT --> EVAL["Danh gia Validation -> Chot kien truc chinh thuc"]
```

---

## III. NHÁNH A (ACTION SPOTTING): CÁC PHƯƠNG ÁN PHÂN VÂN & LÝ DO ĐỀ XUẤT

Mục tiêu của Nhánh A là quét toàn bộ chuỗi `736d` theo từng khung hình (`stride = 1`) để tìm chính xác mốc sự kiện $t^*$ và loại sự kiện (`15 lớp Labels-caption.json + 1 lớp Background`).

| Điểm phân vân | Baseline DeLTA Lab gốc | Các phương án đề xuất thử nghiệm | Tại sao đề xuất thử nghiệm các phương án này? | Tiêu chí chọn |
| :--- | :--- | :--- | :--- | :--- |
| **1. Kiến trúc đầu phân loại & Ngữ cảnh cục bộ** | Dùng `QFormer` gộp cửa sổ `30s` rồi `mean` qua 8 queries (`Video2Spot`), train trên lưới `30s`. | **• A1:** `Frame-wise Linear` (`736 -> 16`, giống `FCPrediction` của E2E-Spot gốc).<br>**• A2:** `Frame-wise MLP` (2 tầng phi tuyến + Dropout).<br>**• A3:** `Local Conv1D` hẹp `k ∈ {3, 5, 7}` frames (`±0,48s` đến `±1,44s`) + Residual. | • Bỏ `QFormer` 30s vì đã có bằng chứng làm nhòe xung `+0,7s`.<br>• **A1** là điểm chuẩn sát nhất với thí nghiệm Linear Probing (`Macro-F1 = 0,6995`).<br>• **A2** kiểm tra xem ranh giới 15 lớp nhãn caption có cần biểu diễn phi tuyến hơn 18 lớp spotting gốc hay không.<br>• **A3** kiểm tra xem gom thêm vài frame sát cạnh có giúp triệt gợn sóng nhiễu ở sườn dốc Bi-GRU mà không làm bẹt đỉnh hay không. | `F1@5s`, `F1@30s`, `mAP` trên Val |
| **2. Chuẩn hóa đầu vào (`736d` vs `368+368`)** | Không có (dùng `LayerNorm` sau Q-Former). | **• N1:** `LayerNorm(736)` chung toàn vector.<br>**• N2:** `Split LayerNorm` tách riêng `368d thuận` và `368d nghịch`. | • Code `modules.py` chứng minh `736d` là ghép nối `368d thuận + 368d nghịch` của Bi-GRU.<br>• Tuy nhiên trước Bi-GRU đã có `GSM` trộn hai chiều và bản gốc E2E-Spot không tách đôi. Cần thực nghiệm **N1 vs N2** để xem tách có thực sự cải thiện hay thừa. | `F1@5s` & Val Loss |
| **3. Xử lý mất cân bằng & Bán kính nhãn** | `CrossEntropyLoss` đều trên lưới 30s (`SoccerNetClips`). | **• L1:** `Weighted Cross-Entropy` (giống `fg_weight` của `train_e2e.py` hoặc nghịch đảo tần suất).<br>**• L2:** `Focal Loss` ($\gamma$ và trọng số lớp $\alpha_c$ tune trên Val).<br>**• Bán kính nhãn:** `0` frame (1 điểm) vs `±1` frame. | • Trên toàn hiệp (~5.600 frames), số frame nền áp đảo >100 lần số sự kiện; đồng thời lớp `""` chiếm `62,69%` trong khi nhiều lớp khác `< 0,7%`.<br>• Quy đổi từ giây (`round(t * 25 / 12)`) có thể lệch ±0,5s (±1 frame), nên cần kiểm chứng xem mở rộng nhãn `±1` frame giúp hội tụ tốt hơn hay làm mờ đỉnh. | `F1@5s` trên cả lớp phổ biến & lớp hiếm |
| **4. Tham số Greedy NMS & Ngưỡng lọc** | Gom xác suất 17 lớp thành **1 cột Actionness (`max`)** rồi chạy Greedy NMS với `window = 30s`, `thresh = 0.7` (`train.py`). | Giữ cơ chế **Actionness Greedy NMS** (chống 1 pha bóng nổ 2–3 đỉnh ở các lớp gần nhau), nhưng **Grid Search** trên Val:<br>• `W_nms ∈ {10s, 15s, 20s, 30s}`<br>• `thresh ∈ [0.1, 0.9]` | • `30s / 0.7` được thiết kế cho Baidu vốn bị trễ `+5,5s` và mượt thời gian.<br>• E2E-Spot sắc nét tại `+0,7s`; trong bóng đá nhiều pha nối tiếp nhau (ví dụ phạt góc → đánh đầu ghi bàn) chỉ cách 5–12s, nên cần thử các `W_nms` ngắn hơn `30s`. | `F1@5s`, `F1@30s`, số sự kiện/trận (~35–45) |

---

## IV. NHÁNH B (VIDEO CAPTIONING): CÁC PHƯƠNG ÁN PHÂN VÂN & LÝ DO ĐỀ XUẤT

Mục tiêu của Nhánh B là biến cửa sổ đặc trưng E2E-Spot quanh mốc $t^*$ thành câu bình luận tự nhiên qua **Visual Connector + GPT-2**.

| Điểm phân vân | Baseline DeLTA Lab gốc | Các phương án đề xuất thử nghiệm | Tại sao đề xuất thử nghiệm các phương án này? | Tiêu chí chọn |
| :--- | :--- | :--- | :--- | :--- |
| **1. Độ dài cửa sổ ngữ cảnh ($T_{\text{sec}}$)** | `30s` (`30 frames` @ 1 FPS), `PositionalEncoding max_len = 60`. | Nâng `max_len >= 128`, giữ **1 bộ `PositionalEncoding` chuẩn** (không cộng thêm `AnchorEmb` để tránh dư thừa và nhiễu vector gốc), và thử nghiệm toàn bộ:<br>**`T_sec ∈ {10s, 16s, 20s, 30s}`** (`21, 35, 43, 63` frames). | • Khảo sát quỹ đạo cho thấy `1 frame` mất `>96%` năng lượng, còn `16s–20s` đạt `92,75%–95,65%` CKA so với Baidu 30s.<br>• Tuy nhiên, CKA với Baidu chỉ là thước đo hình học gián tiếp; chưa có bằng chứng `16s` thắng `20s` hay `30s` trên tác vụ sinh câu nên phải thử cả 4 mốc. | `Oracle BLEU-4`, `METEOR`, `CIDEr` |
| **2. Kiến trúc Visual Adapter (`736d -> 768d`)** | `nn.Linear(8576, 768)` chiếu thẳng (vì Baidu dư 97,77% chiều rác). | **• V1:** `LayerNorm + Linear(736, 768)`.<br>**• V2:** `LayerNorm + MLP 2 tầng phi tuyến (GELU/Dropout)`.<br>**• V3:** Biến thể `Split LayerNorm (368+368)` + MLP. | • E2E-Spot cô đặc gấp `14,4` lần Baidu (`32,20%` hiệu dụng) và khác hình học không gian (`CKA = 0,3949`). Phép chiếu tuyến tính đơn thuần có thể không đủ uốn không gian động học sang không gian ngôn ngữ GPT-2. | `Oracle METEOR`, `CIDEr` |
| **3. Số lượng Visual Tokens (`M`) trong Q-Former** | `QFormerVideoPooling` 4 tầng Decoder, **`M = 8` queries**, không phạt trực giao, qua `Linear(768, 768)`. | Giữ khung `QFormer` 4 tầng + `Linear` proj (không ép trực giao cứng để tránh lệch phân phối không gian từ vựng GPT-2), thử nghiệm:<br>**`M ∈ {4, 8, 12, 16}`**. | • Với cửa sổ dài `21–63` frames, quá ít token (`M=4`) có thể thiếu dung lượng hoặc bị GPT-2 phớt lờ; quá nhiều (`M=16`) có thể gây loãng attention trên các câu bình luận ngắn. | `Oracle CIDEr`, `Distinct-1/2` |
| **4. Tiền huấn luyện Q-Former trước GPT-2 (`classifying`)** | Chạy `classifying.py` **10 epochs trên 15 lớp sự kiện (KHÔNG có lớp Background)** để Q-Former phân tách loại sự kiện trước khi ghép GPT-2. | So sánh 3 phương án:<br>**• P1:** Bỏ `classifying`, đi thẳng vào train với GPT-2.<br>**• P2:** Giữ `classifying` 15 lớp không Background (gộp toàn bộ $M$ queries qua Attention/Mean Pool).<br>**• P3:** `classifying` + Soft Text-Similarity Alignment (dùng độ tương đồng câu bình luận làm target mềm, không dùng InfoNCE cứng). | • **Lý do giữ (`P2`):** E2E-Spot chưa từng học qua Kinetics-400/clip 5s như Baidu nên Q-Former khởi đầu mù ngữ nghĩa nhãn.<br>• **Lý do nghi ngờ (`P1`, `P3`):** Tới **`62,69%` câu bình luận nằm chung dưới 1 nhãn `""`**, nên `classifying` 15 lớp không phân biệt được sút vs chuyền vs cứu thua bên trong `""`. Dùng chính văn bản (`P1`) hoặc căn chỉnh mềm theo câu (`P3`) có thể vượt trội hơn. | `Oracle BLEU-4`, `METEOR`, `CIDEr` |
| **5. Chiến lược tinh chỉnh GPT-2 & Learning Rate** | **1 pha Unfrozen GPT-2** từ đầu (`AdamW, LR = 5e-5, CosineAnnealingLR`). | So sánh (đều dùng **Early Stopping** + **LR sweep** quanh mốc `5e-5`):<br>**• G1:** 1 pha mở khóa GPT-2 ngay từ đầu.<br>**• G2:** 2 pha (**Pha A khóa cứng GPT-2** làm nóng `Adapter + Q-Former` $\rightarrow$ **Pha B mở khóa GPT-2** với `lr_visual > lr_gpt2`). | • Khi `Adapter + Q-Former` chưa nói được "ngôn ngữ" của GPT-2, mở khóa GPT-2 ngay (`G1`) dễ khiến LLM chọn đường tắt học thuộc mẫu câu phổ biến (Mode Collapse). **G2** ép cầu nối thị giác phải tự thích nghi trước khi tinh chỉnh văn phong ở Pha B. | `Val Loss`, `Oracle CIDEr`, `Distinct-2` |
| **6. Điều kiện hóa bằng nhãn từ Nhánh A (Prompt)** | Chỉ dùng dấu hai chấm `":"` làm mồi khởi đầu (`dataset.py`, `model_gpt.py`). | **• C1:** Prompt rỗng `":"` (thuần thị giác).<br>**• C2:** **Event-Conditioned Prompt** (đưa tên sự kiện từ Nhánh A làm prompt, kèm **Prompt Dropout** lúc train). | • E2E-Spot 224p thiếu thông tin văn bản/âm thanh gián tiếp để phân biệt rõ `time`, `injury`, `whistle`, `y-card`. Nhưng nếu Nhánh A đoán sai nhãn có thể kéo sai câu bình luận $\rightarrow$ cần đo trực tiếp lợi/hại trên luồng End-to-End. | `End-to-End DVC CIDEr`, `SODA_c` |
| **7. Bộ giải mã văn bản (Decoding)** | `top_k = 1` (Greedy) hoặc `top_k = 5` (`model_gpt.py`). | **• D1:** Greedy (`top_k = 1`).<br>**• D2:** Beam Search (`k = 3`) + `repetition_penalty` + `no_repeat_ngram_size = 3`.<br>*(Cả hai đều đặt `min_new_tokens = 1`, không ép tối thiểu 8–10 từ).* | • Greedy dễ lặp khuôn mẫu câu; Beam Search giúp tránh lặp nhưng có thể thiên về câu an toàn. Không ép `min_length` cao để tránh ép GPT-2 bịa chữ trên các câu ngắn chuẩn (phạt góc, thẻ vàng, còi). | `CIDEr`, `METEOR`, `Distinct-1/2`, tỷ lệ lặp câu |

---

## V. LỘ TRÌNH THỰC NGHIỆM 4 BƯỚC ĐỂ CHỐT KIẾN TRÚC

Để tránh thử nghiệm tổ hợp bùng nổ và không trộn lẫn sai số giữa các nhánh, thứ tự chạy kiểm chứng được tách tuần tự như sau:

1. **Bước 1 — Chốt Nhánh A (Spotting độc lập):** Cố định tần số `25/12 FPS` và `Actionness Greedy NMS`, chạy so sánh bảng Mục III (`A1/A2/A3`, `N1/N2`, `L1/L2`, bán kính nhãn, LR sweep, Grid Search `(W_nms, thresh)`) $\rightarrow$ Chốt kiến trúc Spotting đạt `F1@5s` & `mAP` cao nhất trên Validation.
2. **Bước 2 — Chốt lõi Nhánh B ở chế độ Oracle (dùng mốc GT $t^*$):** Tạm giữ prompt `":"` và Greedy decoding, chạy lần lượt các ablation bảng Mục IV:
   * Tìm cặp `(T_sec, M)` và `Adapter (V1/V2/V3)` tốt nhất.
   * So sánh `Pretraining (P1 vs P2 vs P3)` và `GPT-2 Schedule (G1 vs G2)` kèm quét LR.
3. **Bước 3 — Ghép End-to-End DVC (Nhánh A + Nhánh B):** Thử nghiệm `Prompt (C1 vs C2)` và `Decoding (D1 vs D2)` trên dự đoán thực tế của Nhánh A $\rightarrow$ Đo đầy đủ `BLEU-1..4`, `METEOR`, `ROUGE-L`, `CIDEr`, `SODA_c`, `Distinct-1/2` (bỏ SPICE).
4. **Bước 4 — Chốt kiến trúc chính thức:** Chỉ sau khi có bảng kết quả định lượng từ Bước 1–3 trên Validation (và kiểm định cuối trên 98 trận Test), mới đóng băng cấu hình tối ưu thành tài liệu **Thiết kế Kiến trúc Chính thức**.
