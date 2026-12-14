# 📊 BÁO CÁO KẾT LUẬN THỰC NGHIỆM & CHỐT MÔ HÌNH CUỐI CÙNG (E2E-SPOT + Q-FORMER + GPT-2)

> **Nguồn dữ liệu kiểm chứng:** Kho kết quả thực nghiệm [Uyen211/SoccerNet-DeLTA-E2ESpot-Models](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models.git) (`step0_b0_full`, `step1_branch_a_spotting`, `step2_branch_b_captioning`, `step3_cross_dvc_3x3`) và mã nguồn xây dựng tại [build_nb1_baseline_branch_a.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb1_baseline_branch_a.py), [build_nb2_branch_b_cross_dvc.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb2_branch_b_cross_dvc.py).
>
> **Đầu vào chuẩn hóa:** Đặc trưng **E2E-Spot** (`RegNet-Y 200MF + GSM tại conv1 + 1-layer Bi-GRU`, **`736` chiều** tại **`25/12 ≈ 2.0833 FPS`**), chia theo chuẩn SoccerNet-Caption (`281` trận Train / `92` trận Valid / `98` trận Test với `7,826` câu Ground Truth).

---

## I. TÓM TẮT KẾT LUẬN CHỐT MÔ HÌNH TỐT NHẤT

### 1. Nhánh A — Mô hình phát hiện sự kiện (Action Spotting) tốt nhất: `1A1_A3k9_conv1d_L1_R1` (`A_top1`)

* **Kiến trúc mạng (Local Temporal 1D-CNN với kết nối dư — mã `A3_k9`):**
  * **Đầu vào:** Chuỗi vector đặc trưng E2E-Spot kích thước `[Batch, T, 736]` ở tần số `25/12 ≈ 2.0833 FPS` (`0.48 giây/frame`).
  * **Chuẩn hóa & Chiếu chiều:** Đi qua lớp chuẩn hóa `LayerNorm(736)` rồi chiếu tuyến tính `Linear(736 → 256)` để nén thông tin thành biểu diễn ẩn `h`.
  * **Khối tích chập thời gian cục bộ (Local Conv1D):** Đi qua lớp tích chập 1 chiều đối xứng `Conv1d(256 → 256, kernel_size=9, padding=4)` → hàm kích hoạt phi tuyến `GELU` → `Dropout(0.2)`, sau đó cộng kết nối dư (`h + c`). Với `kernel_size = 9`, mô hình nhìn tổng cộng `9 × 0.48s = 4.32 giây` (`±1.92 giây` quanh tâm `t`), giúp làm mượt dao động răng cưa `0.48s` của E2E-Spot mà vẫn giữ độ nét đỉnh sự kiện.
  * **Đầu phân loại:** Lớp `Linear(256 → 16)` dự đoán xác suất cho **16 lớp** (lớp `0` là Background nền và `1..15` là 15 nhãn sự kiện của `Labels-caption.json`, bao gồm cả nhãn bóng sống `""`).
* **Hàm mất mát & Cách gán nhãn:**
  * **Hàm mất mát có trọng số (`L1_WCE`):** `WeightedSequenceCELoss` đặt trọng số phạt `10.0` cho 15 lớp sự kiện (so với `1.0` của lớp nền Background) để cân bằng tỷ lệ nền áp đảo (~48:1).
  * **Bán kính nhãn (`R1`):** Gán nhãn dương cho **3 khung hình liên tiếp** `[t_center - 1, t_center, t_center + 1]` (tức `±0.48 giây` quanh mốc bình luận) nhằm bù sai số làm tròn đến từng giây (`MM:SS`) của nhãn gốc.
* **Siêu tham số huấn luyện & Learning Rate (LR):**
  * **Optimizer:** `AdamW` với **`lr = 3e-4` (`0.0003`)** và **`weight_decay = 1e-2` (`0.01`)**.
  * **Lịch trình LR (Scheduler):** Warmup tuyến tính trong 1 epoch đầu, sau đó giảm theo đường cong Cosine (`CosineAnnealing` về tối thiểu `5%` LR gốc) trên tối đa `25` epochs (Early Stopping `patience = 5` theo `Val a_mAP`).
  * **Batch & Chunk:** Huấn luyện trên đoạn chuỗi `256` frames (trượt gối đầu `64` frames), `batch_size = 64` (`32` mẫu/GPU trên 2× T4).
* **Hậu xử lý suy luận (NMS):**
  * Chế độ **`actionness` Greedy NMS**: lấy cực đại xác suất các lớp hành động `max(P[:, 1:])`, quét cửa sổ triệt tiêu **`W_nms = 30s`** với ngưỡng **`thresh = 0.20`**.
* **Thành tích thực nghiệm:**
  * Trên `Valid` (92 trận): `Val a_mAP = 0.2314`, `Val F1@30s = 0.5373`.
  * Trên `Test` (98 trận): **`Test a_mAP = 0.2011`**, `Test a_mAP_30 = 0.2145`, `Test a_mAP_tight = 0.0317`, **`Test F1@30s = 0.5320`**, **`Test F1@5s = 0.1637`**, mật độ **`95.4` sự kiện/trận** (rất sát mật độ Ground Truth `79.9` câu/trận).
  * Vượt mốc đối chứng `B0_full` (`A0`: `a_mAP = 0.1648`, `a_mAP_tight = 0.0162`) tới **`+3.63%` `a_mAP`** và gấp đôi độ chính xác chặt (`a_mAP_tight`).

---

### 2. Nhánh B — Mô hình sinh bình luận (Captioning) tốt nhất: `2B2_V2_P3_G1_T30_M16` (`B_top1`) và bản Event Prompt `B_top1_C2`

* **Kiến trúc mạng đầy đủ:**
  * **Bộ chuyển đổi thị giác phi tuyến có kết nối dư (Visual Adapter `V2`):** Nhận lát cắt video dài `T = 30 giây` (`63` khung hình `736` chiều), đi qua `LayerNorm(736)` thành `x_ln`, rồi cộng song song nhánh tuyến tính `Linear(736 → 768)` với nhánh phi tuyến `Linear(736 → 768) → GELU → Dropout(0.1) → Linear(768 → 768)`. Khối này giúp gỡ rối phân phối ẩn của Bi-GRU trước khi đưa vào Transformer.
  * **Bộ nén & căn chỉnh thời gian (Q-Former Video Pooling):** Gồm **4 tầng `TransformerDecoderLayer`** (`d_model = 768`, `8` attention heads, `dropout = 0.1`), sử dụng **`M = 16` learnable query tokens** để nén `63` khung hình của cửa sổ `30s` thành `16` vector thị giác cô đọng. Mã hóa vị trí theo thời gian vật lý thực (`RelativeTimePositionalEncoding` trong `[-15s .. +15s]`) **chỉ cộng lên chuỗi video `X`**, không cộng lên các `query_tokens`.
  * **Tiền huấn luyện ngữ nghĩa đa phương thức ở Stage 1 (`P3`):** Trước khi nối với GPT-2, cặp `Visual Adapter V2 + Q-Former` được tiền huấn luyện **12 epochs** (`batch_size = 64`) với hàm mất mát kết hợp:
    1. **Video–Text Contrastive (`ITC` max-over-queries):** Chiếu `16` query tokens qua `Linear(768 → 384)` để kéo lại gần embedding `384` chiều của câu bình luận thật (tạo bởi `all-MiniLM-L6-v2`), dùng multi-positive mask cho các câu giống nhau trong batch.
    2. **Phân loại 15 lớp sự kiện (`0.5 × CrossEntropy`):** Tính trên trung bình `16` query tokens.
  * **Bộ sinh ngôn ngữ ở Stage 2 (`GPT-2 124M` + Visual Prefix):** Chiếu `16` query tokens qua `proj Linear(768 → 768)`, ghép làm **tiền tố hình ảnh (`16` tokens)** đứng trước chuỗi token văn bản (`[Z_vis ; Prompt ; Text_Tokens]`), sau đó truyền qua **GPT-2 (`124M` tham số, mở khóa toàn bộ)** và chỉ tính `CrossEntropyLoss` trên phần token văn bản (bỏ qua phần tiền tố hình ảnh và prompt).
* **Siêu tham số huấn luyện & Learning Rate (LR):**
  * **Stage 1 (`P3`):** `AdamW` với **`lr = 1e-4` (`0.0001`)**, `12` epochs, `batch_size = 64` (`32`/GPU).
  * **Stage 2 — Lịch trình 1 pha (`G1`):** Mở khóa toàn bộ `Visual Adapter V2 + Q-Former + proj + GPT-2` ngay từ đầu (`batch_size = 32`, `16`/GPU):
    * **Learning Rate phần thị giác (`lr_vis`):** **`5e-5` (`0.00005`)** cho `Adapter + Q-Former + proj`.
    * **Learning Rate phần ngôn ngữ (`lr_gpt`):** **`5e-5` (`0.00005`)** cho `GPT-2`.
    * **Weight Decay & Smoothing:** `weight_decay = 0.01`, `label_smoothing = 0.0`.
    * **Scheduler:** Warmup tuyến tính `5%` tổng số bước, sau đó giảm theo đường cong Cosine (`CosineAnnealing` về tối thiểu `5%` LR gốc) tối đa `25` epochs (Early Stopping `patience = 5` theo `Val Loss`).
* **Hai biến thể Prompt đầu vào & Thành tích Oracle Captioning (trên mốc thời gian GT `t*`):**
  * **Biến thể Prompt rỗng `C1` (`":"`) — `B_top1`:**
    * `Valid` (92 trận): `CIDEr = 0.3769`, `METEOR = 0.2435`, `Distinct_2 = 0.0179`.
    * `Test` (98 trận): **`CIDEr = 0.3642`**, `METEOR = 0.2405`, `Bleu_4 = 0.0813`, `Distinct_2 = 0.0169`, `Max_Rep_Rate = 0.0473` (thấp nhất toàn bộ các thử nghiệm, hết hẳn Mode Collapse của `B0_full` vốn chỉ đạt `CIDEr = 0.3122`, `Distinct_2 = 0.0074`).
  * **Biến thể Event Prompt `C2` (`"[event_label]:"` + `prompt_dropout = 0.2`) — `B_top1_C2`** *(dùng chung kiến trúc & LR `5e-5 / 5e-5` như `B_top1`, chỉ đổi đầu vào có tên nhãn sự kiện)*:
    * `Valid` (92 trận): **`CIDEr = 0.4691`**, `METEOR = 0.2595`, `Distinct_2 = 0.0179`.
    * `Test` (98 trận): **`CIDEr = 0.5110`**, **`METEOR = 0.2607`**, **`Bleu_4 = 0.0997`**, `Distinct_2 = 0.0174`, `Max_Rep_Rate = 0.0624` (tăng **`+0.1468` CIDEr** so với `C1`).

---

### 3. Kết quả ghép chéo End-to-End DVC tốt nhất hiện có (`A_top1 × B_top1`, `C1`, `D2`)

* Khi ghép mốc dự đoán thực tế từ **`A_top1` (`1A1_A3k9_conv1d_L1_R1`)** vào **`B_top1` (`2B2_V2_P3_G1_T30_M16`)** với giải mã **Beam Search `D2` (`num_beams = 3`, `repetition_penalty = 1.2`)**:
  * Đạt **`CIDEr@30 = 0.3818`**, `METEOR@30 = 0.2384`, `Bleu_4@30 = 0.2334`, `Distinct_2 = 0.0157`, `Max_Rep_Rate = 0.0355` — vượt xa mốc `B0_full` End-to-End DVC (`CIDEr@30 = 0.3074`, `Distinct_2 = 0.0050`, `Max_Rep_Rate = 0.0972`).

---

## II. MỐC ĐỐI CHỨNG BAN ĐẦU (`B0_full` — DeLTA Lab Chuẩn Gốc Trên E2E-Spot)

`B0_full` giữ nguyên thiết kế của quán quân DeLTA Lab (chỉ đổi đầu vào từ Baidu 8576d sang E2E-Spot 736d tại `25/12 FPS`):
* **Kiến trúc:** `Linear(736→768)` + `QFormerVideoPooling` (`4` tầng, `8` heads, `M = 8` queries, `Absolute PositionalEncoding`, cửa sổ `30s = 63 frames`) → Stage 1 (`Classifying` 15 lớp) → Stage 2 (`GPT-2 124M` unfrozen, `G1`, `C1 ":"`, Greedy `top_k=1`) & Stage 3 (`Video2Spot` + `Actionness Greedy NMS`, quét `[0.40..0.55]` trên Valid chọn `thresh* = 0.55`).
* **Kết quả Test (98 trận):**
  * **Spotting (`A0`):** `a_mAP = 0.1648`, `a_mAP_30 = 0.1701`, `a_mAP_tight = 0.0162`, `F1@30s = 0.5177`, `F1@5s = 0.1285`, `Spots/G = 112.8`.
  * **Oracle Captioning (`B0`):** `CIDEr = 0.3122`, `METEOR = 0.2357`, `Bleu_4 = 0.0618`, `Distinct_2 = 0.0074`, `Max_Rep_Rate = 0.0857` (bị **Mode Collapse** nặng: câu lặp khuôn mẫu nhiều).
  * **End-to-End DVC:** `CIDEr@30 = 0.3074`, `METEOR@30 = 0.2335`, `Bleu_4@30 = 0.2489`, `ROUGE_L@30 = 0.3281`, `Distinct_2 = 0.0050`.

---

## III. PHÂN TÍCH CHI TIẾT NHÁNH A — ACTION SPOTTING (`09_NB1`)

### 1. Giải thích các kiến trúc & thành phần thử nghiệm
Mục tiêu của Nhánh A là nhận chuỗi đặc trưng E2E-Spot `[B, T, 736]` và xuất ra xác suất **16 lớp** (`0`: Background, `1..15`: 15 lớp sự kiện `Labels-caption.json` bao gồm nhãn bóng sống `""`).

* **Kiến trúc đầu phân loại (`A`):**
  * **`A1` (`A1_FrameLinear`):** `LayerNorm(736) → Linear(736 → 16)`. Đánh giá từng frame độc lập (~0.48s/frame), tương đương `FCPrediction` trong paper E2E-Spot gốc.
  * **`A2` (`A2_FrameMLP`):** `LayerNorm(736) → Linear(736 → 256) → GELU → Dropout(0.2) → Linear(256 → 16)`. Tăng khả năng tách phi tuyến trên từng frame đơn lẻ.
  * **`A3_k5` (`A3_LocalConv1D, kernel=5`):** `LayerNorm(736) → Linear(736 → 256)` thành `h`, rồi qua nhánh tích chập 1D đối xứng `Conv1d(256→256, kernel_size=5, padding=2) → GELU → Dropout(0.2)` cộng dư `h + c`, cuối cùng `Linear(256 → 16)`. Kernel `5` nhìn tổng cộng `5 × 0.48s = 2.40s` (**`±0.96s` quanh tâm**) để triệt tiêu dao động răng cưa `0.48s` của E2E-Spot.
  * **`A3_k9` (`A3_LocalConv1D, kernel=9`):** Cấu trúc giống `A3_k5` nhưng `kernel_size=9, padding=4`, nhìn tổng cộng `9 × 0.48s = 4.32s` (**`±1.92s` quanh tâm**).
* **Hàm mất mát (`L`):**
  * **`L1` (`WeightedSequenceCELoss`):** Cross-Entropy có trọng số phạt `fg_weight = 10.0` cho 15 lớp foreground (so với `1.0` của Background) để chống mất cân bằng nền (~48:1).
  * **`L2` (`MultiClassFocalLoss`):** Focal Loss (`gamma = 2.0`, `alpha_bg = 0.25`, `alpha_fg = 1.0`) giảm gradient từ các frame nền dễ đoán.
* **Bán kính nhãn (`R`):**
  * **`R0`:** Chỉ gán nhãn cho đúng 1 frame tâm `round(t * 25/12)`.
  * **`R1`:** Gán nhãn cho 3 frames `[center - 1, center, center + 1]` (`±0.48s`), bù sai số lượng tử hóa `1s` của nhãn `MM:SS`.
* **Chế độ NMS hậu xử lý:**
  * **`actionness`:** Chạy Greedy NMS (`W_nms`, `thresh`) trên `max(P[:, 1:])` (xác suất lớp hành động cao nhất).
  * **`fg_actionness`:** Chạy Greedy NMS trên tổng xác suất foreground `1.0 - P[:, 0]` (tránh trường hợp xác suất bị chia đôi giữa hai lớp hành động gần nhau).

### 2. Bảng kết quả toàn bộ 10 cấu hình Nhánh A (`A0` + 9 models)

| Đợt | `exp_id` | Kiến trúc / Loss / Bán kính | `Val a_mAP` | `Val F1@30s` | `Test a_mAP` | `Test a_mAP_30` | `Test F1@30s` | `Test F1@5s` | `Spots/G` | NMS tối ưu |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0` | `A0_B0_full` | `QFormer_30s` / `CE` / `R0` | — | `0.5224` | `0.1648` | `0.1701` | `0.5177` | `0.1285` | `112.8` | `W=30s, th=0.55` |
| `1A1` | `1A1_A1_linear_L1_R1` | `A1` / `L1` / `R1` | `0.2018` | `0.5255` | `0.1890` | `0.2077` | `0.5156` | `0.1579` | `116.2` | `W=30s, th=0.15, act` |
| `1A1` | `1A1_A2_mlp_L1_R1` | `A2` / `L1` / `R1` | `0.2076` | `0.5328` | `0.1877` | `0.1974` | `0.5228` | `0.1568` | `108.4` | `W=30s, th=0.20, act` |
| `1A1` | **`1A1_A3k5_conv1d_L1_R1`** *(Top-3)* | `A3_k5` / `L1` / `R1` | `0.2177` | **`0.5377`** | `0.1843` | `0.1969` | `0.5290` | `0.1611` | `93.5` | `W=30s, th=0.25, fg` |
| `1A1` | **`1A1_A3k9_conv1d_L1_R1`** *(Top-1)* | `A3_k9` / `L1` / `R1` | **`0.2314`** | `0.5373` | `0.2011` | `0.2145` | **`0.5320`** | **`0.1637`** | `95.4` | `W=30s, th=0.20, act` |
| `1A2` | `1A2_A3_k9_L2_R1` | `A3_k9` / `L2 Focal` / `R1` | `0.2135` | `0.4864` | **`0.2201`** | **`0.2349`** | `0.4851` | `0.1371` | `127.5` | `W=30s, th=0.30, act` |
| `1A2` | `1A2_A3_k5_L2_R1` | `A3_k5` / `L2 Focal` / `R1` | `0.2065` | `0.5267` | `0.2029` | `0.2125` | `0.5168` | `0.1559` | `132.4` | `W=30s, th=0.30, fg` |
| `1A2` | `1A2_A3_k9_L1_R0` | `A3_k9` / `L1` / `R0` | `0.1987` | `0.5366` | `0.1771` | `0.1905` | `0.5304` | `0.1506` | `99.7` | `W=30s, th=0.15, fg` |
| `1A3` | `1A3_A3_k9_lr1e4_wd1e2` | `A3_k9` / `L1` / `R1` (`1e-4, 1e-2`) | `0.2050` | `0.5326` | `0.1874` | `0.2067` | `0.5252` | `0.1603` | `112.0` | `W=30s, th=0.20, act` |
| `1A3` | **`1A3_A3_k9_lr1e3_wd1e3`** *(Top-2)* | `A3_k9` / `L1` / `R1` (`1e-3, 1e-3`) | `0.2197` | `0.5304` | `0.1964` | `0.2076` | `0.5282` | `0.1632` | `120.1` | `W=30s, th=0.20, fg` |

### 3. Đánh giá từng yếu tố & Chốt Nhánh A
1. **Kiến trúc (`1A1`):** Gộp ngữ cảnh cục bộ ngắn (`A3_k9`, `±1.92s`) thắng áp đảo cả `A0` (Q-Former `30s` quá rộng làm mờ đỉnh) lẫn `A1/A2` (1 frame `0.48s` bị răng cưa). `A3_k9` đạt `Val a_mAP = 0.2314` so với `A3_k5` (`0.2169–0.2177`), `A2` (`0.2076`) và `A1` (`0.2018`).
2. **Bán kính nhãn (`R1` vs `R0`):** Ép nhãn 1 frame đơn `R0` làm `Val a_mAP` của `A3_k9` rớt từ `0.2314` xuống `0.1987` (và `Test a_mAP` từ `0.2011` xuống `0.1771`), xác nhận `R1 (±0.48s)` là bắt buộc để khớp sai số lượng tử hóa `1s` của `Labels-caption.json`.
3. **Loss (`L1` vs `L2 Focal`):** `L2_Focal` (`1A2_A3_k9_L2_R1`) đẩy `Test a_mAP` lên đỉnh `0.2201`, nhưng bị giảm `F1@30s` (`0.4851` vs `0.5320`) và `Val a_mAP` (`0.2135`) thấp hơn `L1`, nên không lọt Top-3 theo tiêu chí chọn trên Valid.
4. **Chốt Top-3 Nhánh A:** **`A_top1 = 1A1_A3k9_conv1d_L1_R1`**, `A_top2 = 1A3_A3_k9_lr1e3_wd1e3`, `A_top3 = 1A1_A3k5_conv1d_L1_R1`.

---

## IV. PHÂN TÍCH CHI TIẾT NHÁNH B — CAPTIONING (`10_NB2`)

### 1. Giải thích các kiến trúc & thành phần thử nghiệm
* **Visual Adapter (`736d → 768d`):**
  * **`V1` (`VisualAdapterV1`):** `LayerNorm(736) → Linear(736, 768)`. Chiếu tuyến tính giống DeLTA Lab gốc.
  * **`V2` (`VisualAdapterV2`):** `x_ln = LayerNorm(736)(x)`, đầu ra `Linear_skip(736, 768)(x_ln) + Linear2(Dropout(0.1)(GELU(Linear1(736, 768)(x_ln))))`. Gỡ rối phi tuyến các chiều dày đặc của Bi-GRU trước khi qua Cross-Attention.
* **Q-Former (`QFormerVideoPooling`):** `4` tầng `TransformerDecoderLayer` (`d_model=768`, `nhead=8`, `dropout=0.1`), `M ∈ {4, 8, 16}` learnable query tokens. Dùng `RelativeTimePositionalEncoding` mã hóa tọa độ thực `[-T_sec/2 .. +T_sec/2]` **chỉ cộng lên chuỗi video `X`**, không cộng lên `query_tokens`.
* **Stage 1 Pretraining (`P`):**
  * **`P1`:** Không pretrain Stage 1 (train thẳng Stage 2).
  * **`P2`:** Tiền huấn luyện `Adapter + Q-Former` phân loại 15 lớp sự kiện (`CrossEntropyLoss` trên `z_vis.mean(dim=1)`).
  * **`P3`:** Tiền huấn luyện đồng thời 15-class CE (`0.5 * loss_cls`) + **Video–Text Contrastive (`ITC`)**: dùng `vis_proj Linear(768→384)` tính tương đồng cosine `max-over-queries` với embedding câu bình luận từ `all-MiniLM-L6-v2` (384d, có multi-positive mask cho các câu trùng lặp trong batch).
* **Lịch trình Stage 2 (`G`):**
  * **`G1`:** Huấn luyện 1 pha toàn mạng (`Adapter + Q-Former + proj + GPT-2`, `lr = 5e-5`).
  * **`G2`:** Huấn luyện 2 pha: Pha 2A khóa cứng GPT-2 (`4` epochs, `lr_vis = 1e-4`) ép `Adapter + Q-Former` khớp không gian GPT-2; Pha 2B mở khóa toàn mạng (`lr_vis = 5e-5`, `lr_gpt = 1e-5`).

### 2. Bảng kết quả toàn bộ 15 cấu hình Nhánh B + `B_top1_C2` (Oracle GT)

| Đợt | `exp_id` | `V` / `P` / `G` | `T` / `M` | `Val CIDEr` | `Val Dist_2` | `Test CIDEr` | `Test METEOR` | `Test Bleu_4` | `Test Dist_2` | `Max_Rep` | Cổng `Dist2>=0.015` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2B1` | `2B1_1_V1_P2_G2` *(Top-5)* | `V1 / P2 / G2` | `30s / 8` | `0.3064` | `0.0207` | `0.3479` | `0.2394` | `0.0748` | `0.0196` | `0.0579` | Đạt |
| `2B1` | **`2B1_2_V2_P2_G1`** *(B_top2)* | `V2 / P2 / G1` | `30s / 8` | `0.3438` | `0.0166` | `0.3572` | `0.2414` | `0.0771` | `0.0154` | `0.0858` | **Đạt (Top-2)** |
| `2B1` | `2B1_3_V2_P2_G2` | `V2 / P2 / G2` | `30s / 8` | `0.3273` | `0.0130` | `0.3593` | `0.2418` | `0.0780` | `0.0123` | `0.0663` | Loại |
| `2B1` | `2B1_4_V2_P1_G1` | `V2 / P1 / G1` | `30s / 8` | `0.3209` | `0.0092` | `0.3575` | `0.2435` | `0.0803` | `0.0084` | `0.1284` | Loại |
| `2B1` | `2B1_5_V2_P3_G1` | `V2 / P3 / G1` | `30s / 8` | `0.3656` | `0.0146` | `0.3722` | `0.2434` | `0.0791` | `0.0133` | `0.0738` | Loại |
| `2B1` | **`2B1_6_V2_P3_G2`** *(B_top3)* | `V2 / P3 / G2` | `30s / 8` | `0.3411` | **`0.0201`** | `0.3719` | `0.2420` | `0.0796` | **`0.0178`** | `0.0705` | **Đạt (Top-3)** |
| `2B2` | `2B2_V2_P3_G1_T16_M8` | `V2 / P3 / G1` | `16s / 8` | `0.3411` | `0.0146` | `0.3750` | `0.2406` | `0.0797` | `0.0135` | `0.0721` | Loại |
| `2B2` | `2B2_V2_P3_G1_T20_M8` | `V2 / P3 / G1` | `20s / 8` | `0.3220` | `0.0143` | `0.3387` | `0.2422` | `0.0756` | `0.0133` | `0.0718` | Loại |
| `2B2` | `2B2_V2_P3_G1_T24_M8` *(Top-4)* | `V2 / P3 / G1` | `24s / 8` | `0.3373` | `0.0173` | `0.3698` | `0.2411` | `0.0791` | `0.0170` | `0.0567` | Đạt |
| `2B2` | **`2B2_V2_P3_G1_T30_M16`** *(B_top1)* | `V2 / P3 / G1` | `30s / 16` | **`0.3769`** | `0.0179` | `0.3642` | `0.2405` | `0.0813` | `0.0169` | **`0.0473`** | **Đạt (Top-1)** |
| `2B2` | `2B2_V2_P3_G1_T30_M4` | `V2 / P3 / G1` | `30s / 4` | `0.3743` | `0.0140` | `0.3575` | `0.2411` | `0.0787` | `0.0129` | `0.0681` | Loại |
| `2B3` | `2B3_R1_V2_P3_G1_T30_M16_HP1` | `V2 / P3 / G1` (`HP1`) | `30s / 16` | `0.3436` | `0.0133` | `0.3244` | `0.2377` | `0.0729` | `0.0115` | `0.0771` | Loại |
| `2B3` | `2B3_R1_V2_P3_G1_T30_M16_HP2` | `V2 / P3 / G1` (`HP2`) | `30s / 16` | **`0.3948`** | `0.0119` | `0.3715` | `0.2354` | `0.0763` | `0.0114` | `0.0797` | Loại |
| `2B3` | `2B3_R2_V2_P3_G1_T30_M4_HP1` | `V2 / P3 / G1` (`HP1`) | `30s / 4` | `0.3286` | `0.0106` | `0.3454` | `0.2382` | `0.0771` | `0.0109` | `0.0623` | Loại |
| `2B3` | `2B3_R2_V2_P3_G1_T30_M4_HP2` | `V2 / P3 / G1` (`HP2`) | `30s / 4` | `0.3716` | `0.0113` | **`0.3813`** | `0.2392` | `0.0813` | `0.0111` | `0.0747` | Loại |
| `Bước 3` | **`B_top1_C2`** *(Event Prompt `C2`)* | `V2 / P3 / G1` | `30s / 16` | **`0.4691`** | **`0.0179`** | **`0.5110`** | **`0.2607`** | **`0.0997`** | **`0.0174`** | `0.0624` | **Vượt trội** |

### 3. Đánh giá từng yếu tố & Lý do `2B3` không lọt Top-3
1. **Adapter `V2` vs `V1`:** `V2` vượt `V1` trên `Val CIDEr` (`0.3273–0.3438` vs `0.3064`) và `Test CIDEr` (`0.3572–0.3593` vs `0.3479`), chứng minh cần bước gỡ rối phi tuyến cho không gian Bi-GRU 736d.
2. **Stage 1 `P3` (`15-cls + ITC`) vs `P2` vs `P1`:**
   * Bỏ Stage 1 (`P1`) làm `Distinct_2` sập xuống `0.0084` và `Max_Rep_Rate` vọt lên `12.84%` (Mode Collapse).
   * Bổ sung Video–Text Contrastive (`P3`) giúp `Val CIDEr` tăng từ `0.3438` (`P2`) lên `0.3656`, `Test CIDEr` lên `0.3722` (và `B_top3` đạt tới `1,207` unique captions).
3. **Cửa sổ `T` & Số queries `M` (`2B2`):** Trên tác vụ sinh ngôn ngữ thực tế với `Q-Former`, `T = 30s` kèm **`M = 16` queries** (`Val CIDEr = 0.3769`, `Val Distinct_2 = 0.0179`, `Max_Rep_Rate = 0.0473` thấp nhất toàn bảng) giữ sự cân bằng tốt nhất giữa độ chính xác và độ đa dạng từ vựng.
4. **Vì sao cả 4 model `2B3` bị loại khỏi `branch_b_leaderboard.json`?**
   * `2B3` đã chạy đủ 4 cấu hình trên Top-2 (`T30_M16` và `T30_M4`) với `HP1` (`lr_vis=1e-4, lr_gpt=2e-5, ls=0.05`) và `HP2` (`lr_vis=2e-4, lr_gpt=5e-5, ls=0.10`).
   * Tuy `HP2` đẩy `CIDEr` lên (`Val 0.3948` ở `M16`, `Test 0.3813` ở `M4`), việc tăng `lr_vis` gấp 2–4× và thêm `label_smoothing` khiến **độ đa dạng từ vựng `Distinct_2` của cả 4 model `2B3` tụt xuống `0.0106 – 0.0133` (`< 0.015`)**, rớt cổng lọc chống Mode Collapse (`CFG.MIN_DISTINCT_2 = 0.015`). Vì vậy, **`2B2_V2_P3_G1_T30_M16`** giữ vị trí **`B_top1`**.
5. **Chi tiết thử nghiệm Prompt đầu vào GPT-2 (`C1` vs `C2`) & Tác động đột phá của `B_top1_C2`:**
   * **Cấu trúc đầu vào GPT-2:** Chuỗi embedding đi vào GPT-2 có dạng `[16 visual tokens ; Prompt ; Text_Tokens]`, trong đó phần `Prompt` được xử lý bởi `format_event_prompt` ([build_nb2_branch_b_cross_dvc.py#L818-L824](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb2_branch_b_cross_dvc.py#L818-L824)) với 2 chế độ:
     * **`C1` (Prompt rỗng chuẩn DeLTA Lab gốc):** Luôn truyền đúng 1 ký tự `":"` (token ID `[25]`). Toàn bộ 15 model của `2B1–2B3` và `B0_full` đều dùng `C1`, buộc GPT-2 tự suy luận hoàn toàn từ `16` visual tokens.
     * **`C2` (Event Prompt — mồi tên sự kiện + Prompt Dropout `0.2`):** Truyền nhãn sự kiện ở dạng **`"[<label>]:"`** (ví dụ `"[corner]:"`, `"[y-card]:"`, `"[soccer-ball]:"`; riêng nhãn bóng sống rỗng `""` được chuẩn hóa thành **`"[open-play]:"`**). Khi huấn luyện `B_top1_C2`, bật **`prompt_dropout = 0.2`** (20% xác suất rơi ngẫu nhiên về `":"`) để GPT-2 không ỷ lại hoàn toàn vào chữ nhãn mà vẫn phải bám sát đặc trưng video; khi suy luận tắt dropout (`0.0`).
   * **Kết quả & Lưu ý quan trọng:** Trên bài chấm Oracle GT (dùng nhãn thật `Labels-caption.json`), `C2` giúp `Test CIDEr` tăng vọt **`+0.1468`** (`0.3642 → 0.5110`), `METEOR` đạt `0.2607`, `Bleu_4` đạt `0.0997` mà vẫn giữ `Distinct_2 = 0.0174`. Tuy nhiên, ở bài toán End-to-End DVC thật, `C2` sẽ nhận **nhãn dự đoán từ Nhánh A (`A_top1`)** thay vì nhãn GT, nên cần chạy kiểm chứng cặp `A_top1 × B_top1_C2` để xác nhận mức độ giữ vững ưu thế khi có sai số phân loại từ Nhánh A.

---

## V. KẾT QUẢ GHÉP CHÉO END-TO-END DVC HIỆN CÓ (`step3_cross_dvc_3x3`) & KHUYẾN NGHỊ

Hiện tại đã chạy xong **3 / 24** tổ hợp trong `combinations/`:

| Tổ hợp End-to-End (`Spotting × Captioning × Prompt × Decode`) | `n_captions` | `CIDEr@30` | `METEOR@30` | `Bleu_4@30` | `ROUGE_L@30` | `Precision` | `Recall` | `Distinct_2` | `Max_Rep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_full` *(Baseline đối chứng)* | — | `0.3074` | `0.2335` | `0.2489` | `0.3281` | `0.7090` | `0.8012` | `0.0050` | `0.0972` |
| `A_top1 × B_top1 (C1, D1 Greedy)` | `9,351` | `0.3658` | **`0.2416`** | **`0.2406`** | **`0.3353`** | **`0.7067`** | `0.7915` | `0.0131` | `0.0513` |
| **`A_top1 × B_top1 (C1, D2 Beam k=3)`** | `9,351` | **`0.3818`** | `0.2384` | `0.2334` | `0.3274` | **`0.7067`** | `0.7915` | **`0.0157`** | **`0.0355`** |
| `A_top2 × B_top1 (C1, D1 Greedy)` | `11,768` | `0.3426` | `0.2373` | `0.2341` | `0.3256` | `0.6909` | **`0.8355`** | `0.0112` | `0.0509` |

### Khuyến nghị bước tiếp theo
1. **Kết luận mô hình tốt nhất từng nhánh đã hoàn toàn chắc chắn:** Nhánh A là **`1A1_A3k9_conv1d_L1_R1`**, Nhánh B là **`2B2_V2_P3_G1_T30_M16`** (và phiên bản có Event Prompt **`B_top1_C2`**).
2. **Nên chạy bổ sung tối thiểu 1 cặp (`~40 phút`):** Chạy **`A_top1 × B_top1_C2`** với cả `D1` và `D2` để kiểm chứng xem `B_top1_C2` (vốn đạt `0.5110` ở Oracle GT) khi nhận nhãn dự đoán từ `A_top1` có đạt đỉnh End-to-End DVC mới vượt qua mốc DeLTA Lab Baidu (`CIDEr = 0.495`, `METEOR = 0.259`) hay không.
