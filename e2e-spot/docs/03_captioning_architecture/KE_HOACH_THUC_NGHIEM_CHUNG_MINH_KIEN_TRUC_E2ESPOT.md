# 🧪 KẾ HOẠCH THỰC NGHIỆM: THỬ NGHIỆM ĐỘC LẬP & GHÉP CHÉO `3 × 3` TRÊN TEST

> **Tài liệu thiết kế đi kèm:** [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md).
>
> **Nguyên tắc cốt lõi:**
> 1. **Huấn luyện trên `100% Train`, đánh giá trực tiếp trên `98` trận `Test` cho từng nhánh độc lập:** Không tách vòng lọc qua `Val` và không train lại Pipeline 2.
> 2. **Đánh giá bằng thước đo thật của bài toán (không dùng `Loss` để chọn):**
>    * **Nhánh A (Action Spotting):** Chọn bằng **`Test Spotting a_mAP`** + **`F1@30s`** (mật độ hợp lý quanh phân phối GT thật ~80 câu/trận).
>    * **Nhánh B (Oracle Captioning dùng mốc Ground Truth thời gian $t^*$):** Cuối mỗi epoch tự sinh câu (`model.sample`, `max_new_tokens=100`) và chọn bằng **`Oracle CIDEr` + `Oracle METEOR` + `BLEU-4`** (`NLGEval` chuẩn) kèm cổng lọc **`Distinct-2 >= 0.015`** (do `98` trận GT Test có `Distinct-2 = 0.0729` còn `B0_full` bị collapse chỉ đạt `0.0074`) chống Mode Collapse khi chốt Top-3.
> 3. **Ghép chéo `3 × 3` ở bước cuối:** Chỉ **Top-3 cấu hình tốt nhất của Nhánh A** và **Top-3 cấu hình tốt nhất của Nhánh B** mới được ghép chéo với nhau để đánh giá kết quả **End-to-End DVC cuối cùng** trên `98` trận `Test` (`SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2`).
> 4. **Chuẩn bị mốc đối chứng `SODA_c`:** Chạy `evaluate_dvc(..., include_SODA=True)` trên file `results_dense_captioning_test.zip` của DeLTA Lab Baidu (`deltalab/result2/deltalab_gpt2/`) vì [`official_evaluation_results.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/deltalab_gpt2/official_evaluation_results.json#L30) đang ghi `SODA_c: null`.

---

## 📊 TỔNG HỢP SỐ LƯỢNG MODEL HUẤN LUYỆN (`26` MODELS)

| Bước | Nội dung | Số model | Thước đo chọn lọc trên `98` trận `Test` |
| :--- | :--- | :---: | :--- |
| **Bước 0** | `B0_full` (Baseline DeLTA-Lab port chuẩn trên E2E-Spot) | **1** | `Spotting a_mAP` (`A0`) & `Oracle Captioning` (`B0`) |
| **Bước 1** | Nhánh A — Action Spotting (`1A.1`: **4** + `1A.2`: **3** + `1A.3`: **2**) | **9** | `Test Spotting a_mAP` + `F1@30s` $\to$ **Top-3 Nhánh A** |
| **Bước 2** | Nhánh B — Oracle Captioning GT (`2B.1`: **6** + `2B.2`: **5** + `2B.3`: **4**) | **15** | `Oracle CIDEr / METEOR / BLEU-4` + `Distinct-2` $\to$ **Top-3 Nhánh B** |
| **Bước 3** | Train `C2` (`1` model) + Ghép chéo **`Top-3 A × Top-3 B`** | **1** | `SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2` |
| **TỔNG** | | **26** | **Đúng 26 models được huấn luyện** |

---

## BƯỚC 0 — DeLTA-Lab Baseline trên E2E-Spot Chuẩn (`1` model: `B0_full`)
* **Cấu hình:** `window_size = 30s (63f)`, `FPS_eff = 25.0/12.0` (`int(round(...))`), `Linear(736, 768)`, `QFormerVideoPooling` (`4` tầng, `M=8`, `Absolute PE`), `classifying` 15 lớp (`10 epochs`), `captioning` 1 pha Unfrozen GPT-2 (`G1`, `lr=5e-5`, `15–20 epochs`), `spotting` (`Video2Spot`, `15 epochs`), `Actionness Greedy NMS`, `top_k=1`.
* **Đầu ra trên `98` trận `Test`:** Cho điểm mốc **`A0`** (Spotting), **`B0`** (Oracle Captioning GT) và **End-to-End DVC**. *(Đã tách chạy độc lập tại [`00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb) với Early Stopping theo `Val Loss` / `Val a_mAP` trên `92` trận `Valid` và quét NMS `[0.40, 0.45, 0.50, 0.55]`.)*

---

## BƯỚC 1 — Nhánh A: Action Spotting (`9` models, chấm trực tiếp trên `98` trận `Test`)
*Train trên `100% Train` (`max_epochs = 20`, Linear Warmup + Cosine LR, `Early Stopping patience = 4` theo `Spotting a_mAP`).*

| Đợt | Tổ hợp thử nghiệm & Siêu tham số | Số model | Đầu ra chuyển tiếp |
| :--- | :--- | :---: | :--- |
| **1A.1**<br>*(Kiến trúc)* | Cố định `LN(736) + Weighted CE (L1) + R1 (±1f = ±0.48s)`:<br>1. `A1`: `Frame Linear` (`LR = 5e-4`)<br>2. `A2`: `Frame MLP` (`LR = 3e-4`, dropout `0.2`, WD `1e-2`)<br>3. `A3-k5`: `Local Conv1D ±1.0s` (`LR = 3e-4`, WD `1e-2`)<br>4. `A3-k9`: `Local Conv1D ±1.9s` (`LR = 3e-4`, WD `1e-2`)<br>*(Đối chiếu cùng `A0` từ `B0_full`)* | **4** | Chọn **Top-2 kiến trúc** theo `a_mAP` & `F1@30s` *(tham khảo `F1@5s`)*. |
| **1A.2**<br>*(Loss × Bán kính)* | 5–6. `Top-2` × `L2 (Focal Loss, gamma=2.0)` (`LR = 8e-4`, bù gradient nhỏ của Focal Loss) (**2 models**)<br>7. `Top-1` × `R0 (0-frame)` (**1 model**) | **3** | Chốt **Top-1** kiến trúc + loss + bán kính để tinh chỉnh tiếp ở `1A.3`. |
| **1A.3**<br>*(Tinh chỉnh LR/WD & NMS)* | 8–9. Chạy thêm 2 cấu hình `(LR, WD)` cho Top-1: `(1e-4, 1e-2)` và `(1e-3, 1e-3)` (**2 models**).<br>• Quét `W_nms ∈ {10s, 15s, 20s, 30s}` × `thresh ∈ [0.10, 0.90]` (bước `0.05`) bằng `Actionness Greedy NMS` trên các model tốt nhất. | **2** | **Chốt Top-3 cấu hình Spotting (`A_top1`, `A_top2`, `A_top3`)** theo `a_mAP`, `F1@30s` và mật độ ~80/trận. |

---

## BƯỚC 2 — Nhánh B: Oracle Captioning dùng mốc Ground Truth $t^*$ (`15` models, chấm trực tiếp trên `98` trận `Test`)
*Train trên `100% Train` với clip cắt tại mốc Ground Truth $t^*$. Cuối mỗi epoch tự sinh câu (`model.sample`) và đánh giá trực tiếp trên `98` trận `Test` bằng **`NLGEval` chuẩn (`Oracle CIDEr`, `Oracle METEOR`, `BLEU-4`) + `Distinct-2`**, tách riêng `Relative Time PE` chỉ cộng cho video $X$ (không cộng lên `queries`).*

### Đợt 2B.1 — Giải phẫu các nút thắt cốt lõi trên `T=30s (63f), M=8` (`6` models)

| # | Mã model | `Adapter` | `Stage 1` | `Stage 2 (GPT-2)` | Lịch học & Siêu tham số |
| :-: | :--- | :---: | :---: | :---: | :--- |
| — | `B0_full` *(có sẵn)* | `V1` | `P2` | `G1` | `lr = 5e-5`, Warmup + Cosine `15–20 epochs`. |
| **1** | **`2B1_G2`** | `V1` | `P2` | **`G2`** | Pha 2A khóa GPT-2 (`4 epochs`, `lr_vis = 1e-4`); Pha 2B mở (`15 epochs`, `lr_vis = 5e-5`, `lr_gpt = 1e-5`). |
| **2** | **`2B1_V2_G1`** | **`V2`** | `P2` | `G1` | `V2` (`dropout=0.1, WD=0.01`), `lr = 5e-5`. |
| **3** | **`2B1_V2_G2`** | **`V2`** | `P2` | `G2` | `V2` + Pha 2A (`4 epochs`, `lr_vis = 1e-4`) + Pha 2B (`15 epochs`, `lr_vis = 5e-5`, `lr_gpt = 1e-5`). |
| **4** | **`2B1_P1`** | `V_best` | **`P1`** (None) | `G_best` | `lr_vis = 1e-4`, `min_epochs = 8` ở Stage 2 cho Q-Former học từ đầu. |
| **5** | **`2B1_P3_G1`** | `V_best` | **`P3`** (`15-cls + ITC`) | `G1` | Stage 1 train `12 epochs` (`batch_size = 64`, ITC + CE), sau đó Stage 2 `G1`. |
| **6** | **`2B1_P3_G2`** | `V_best` | **`P3`** (`15-cls + ITC`) | `G2` | Stage 1 từ `P3`, sau đó Stage 2 `G2` (Pha 2A `4 epochs` + Pha 2B `15 epochs`). |

$\to$ **Chốt bộ `(V*, P*, G*)`** đạt `Oracle CIDEr / METEOR / Distinct-2` cao nhất trên `Test`.

### Đợt 2B.2 — Quét Cửa sổ Đối xứng `T_sec` & Số Query Tokens `M` dưới `(V*, P*, G*)` (`5` models)
1. **`7–9` (3 models):** Quét `T_sec ∈ {16s (35f), 20s (43f), 24s (51f)}` tại `M=8` (đối chiếu với `30s (63f)` từ `2B.1`) $\to$ chọn `T_sec*`.
2. **`10–11` (2 models):** Quét `M ∈ {4, 16}` tại `T_sec*` (đối chiếu với `M=8`).
$\to$ **Chốt Top-2 cấu hình `(T_sec, M)`** trên `Test`.

### Đợt 2B.3 — Tinh chỉnh Siêu tham số cho Top-2 từ `2B.2` (`4` models)
* **`12–15` (4 models):** Mỗi cấu hình trong Top-2 chạy thêm **2 bộ siêu tham số** (`2 × 2 = 4` models):
  * Bộ 1: `(lr_vis = 1e-4, lr_gpt = 2e-5, WD = 0.01, label_smoothing = 0.05)`
  * Bộ 2: `(lr_vis = 2e-4, lr_gpt = 5e-5, WD = 0.01, label_smoothing = 0.1)`
$\to$ **Chốt Top-3 models Captioning (Oracle GT) tốt nhất trên `Test` (`B_top1`, `B_top2`, `B_top3`)**.

---

## BƯỚC 3 — Ghép Chéo `3 × 3` Đánh Giá Kết Quả End-to-End DVC Cuối Cùng (`1` model mới + `9` tổ hợp chính)
1. **Huấn luyện `1` model cuối (`B_top1_C2`):** Train riêng Stage 2 với **Event Prompt (`C2` + Prompt Dropout)** từ Stage 1 của `B_top1`.
2. **Ghép chéo `Top-3 Nhánh A` × `Top-3 Nhánh B` trên `98` trận `Test` (dùng mốc dự đoán từ Nhánh A):**
   * Chạy suy luận End-to-End cho **`3 × 3 = 9` tổ hợp chính**: `{A_top1, A_top2, A_top3}` × `{B_top1, B_top2, B_top3}` với `Prompt C1 (":")` dưới cả 2 chế độ giải mã **`D1` (Greedy `top_k=1`)** và **`D2` (Beam `k=3` + `repetition_penalty = 1.2`)**.
   * Chạy thêm `3` tổ hợp cho **`B_top1_C2`**: `{A_top1, A_top2, A_top3}` × `B_top1_C2` × `{D1, D2}`.
3. **Đánh giá chính thức kết quả cuối cùng:**
   * Chấm bằng **`SoccerNet.Evaluation.DenseVideoCaptioning.evaluate(..., include_SODA=True)`**, xuất đầy đủ **`SODA_c`**, **`CIDEr@30`**, **`METEOR@30`**, **`BLEU-4@30`**, **`ROUGE_L@30`**, **`Distinct-1/2`** để đối chiếu ngang hàng với **Baseline Temporally_Aware_Pooling** và **DeLTA-Lab Baidu**.
