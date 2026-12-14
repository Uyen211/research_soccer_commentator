# Bảng Ký Hiệu & Luồng Thực Nghiệm Nhánh A (09_NB1) và Nhánh B (10_NB2)

Tài liệu tra cứu nhanh toàn bộ ký hiệu cấu hình và thứ tự thực nghiệm trong `09_NB1_E2ESpot_Baseline_and_BranchA.ipynb` và `10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`.

---

## 1. Nhánh A — Action Spotting (`09_NB1`, 9 models)

**Mục tiêu:** Từ chuỗi feature E2E-Spot (`736d`, `2.0833 FPS`), dự đoán **thời điểm** và **loại sự kiện** (15 class sự kiện + 1 Background).

### Bảng ký hiệu mảnh ghép
| Nhóm | Ký hiệu | Ý nghĩa chi tiết |
| :--- | :--- | :--- |
| **Kiến trúc (`A`)** | `A1` (`linear`) | 1 lớp `Linear(736 → 16)` nhìn đúng **1 frame đơn lẻ** (~0.48s). |
| | `A2` (`mlp`) | MLP 2 lớp (`736 → 256 → 16`) nhìn **1 frame đơn lẻ**. |
| | `A3_k5` (`conv1d`) | `Conv1D` với **kernel = 5 frames** (~2.4s ngữ cảnh xung quanh). |
| | `A3_k9` (`conv1d`) | `Conv1D` với **kernel = 9 frames** (~4.3s ngữ cảnh xung quanh). |
| **Hàm mất mát (`L`)** | `L1` (`L1_WCE`) | `WeightedSequenceCELoss` với `fg_weight = 10.0`. |
| | `L2` (`L2_Focal`) | `MultiClassFocalLoss` (`gamma = 2.0`, giảm trọng số frame background dễ). |
| **Bán kính nhãn (`R`)** | `R0` | Chỉ gán nhãn sự kiện cho đúng **1 frame tâm** (`±0`). |
| | `R1` | Gán nhãn sự kiện cho **3 frames** quanh tâm (`±1` frame ≈ `±0.48s`). |

### Luồng 3 đợt thí nghiệm
1. **`1A1` (4 models):** Đấu 4 kiến trúc `A1, A2, A3_k5, A3_k9` dưới `L1 + R1` → chọn Top-2 kiến trúc trên Valid.
2. **`1A2` (3 models):** Lấy Top-2 thử `L2_Focal`, và lấy Top-1 thử `R0` → chốt bộ `(arch*, loss*, R*)`.
3. **`1A3` (2 models):** Tinh chỉnh `(lr, wd)` cho bộ thắng cuộc ở `1A2`.
4. **NMS Grid Search & Xuất bản:** Quét `W_nms ∈ {10, 15, 20, 30}s`, ngưỡng `th ∈ [0.05..0.90]`, và 3 chế độ NMS (`actionness`, `fg_actionness = 1 - P(BG)`, `classwise`) trên 92 trận Valid → chốt **Top-3 (`A_top1`, `A_top2`, `A_top3`)**.

---

## 2. Nhánh B — Captioning & Cross-DVC (`10_NB2`, 15 models + `B_top1_C2`)

**Mục tiêu:** Sinh câu bình luận tự nhiên cho từng sự kiện (tránh Mode Collapse), sau đó ghép chéo với Top-3 Nhánh A để đánh giá End-to-End DVC.

### Bảng ký hiệu mảnh ghép
| Nhóm | Ký hiệu | Ý nghĩa chi tiết |
| :--- | :--- | :--- |
| **Visual Adapter (`V`)** | `V1` | `LayerNorm + Linear(736 → 768)` (tuyến tính). |
| | `V2` | Non-linear Residual Adapter (`Linear + GELU + Skip`). |
| **Stage 1 Pretraining (`P`)** | `P1` | Không pretrain Stage 1 (train thẳng Stage 2). |
| | `P2` | Pretrain Stage 1 bằng phân loại 15 class (Cross-Entropy). |
| | `P3` | Pretrain Stage 1 bằng 15-class CE + **Contrastive Video-Text (ITC)** với `all-MiniLM-L6-v2`. |
| **Lịch trình Stage 2 (`G`)** | `G1` | Train thẳng 1 pha cả Visual/Q-Former + GPT-2. |
| | `G2` | Train **2 pha** (Pha 2A khóa GPT-2 chỉ train Visual/Q-Former → Pha 2B mở khóa GPT-2 với LR nhỏ). |
| **Cửa sổ thời gian (`T`)** | `T16`, `T20`, `T24`, `T30` | Độ dài clip đối xứng quanh tâm sự kiện: 16s, 20s, 24s, 30s. |
| **Số Query Tokens (`M`)** | `M4`, `M8`, `M16` | Số vector thị giác mà Q-Former nén ra để đưa vào GPT-2. |
| **Hyperparameters (`HP`)** | `HP1`, `HP2` | Tinh chỉnh `lr_vis`, `lr_gpt`, `label_smoothing`. |
| **Event Prompt (`C`)** | `C1` | Prompt rỗng `":"`. |
| | `C2` | Prompt có tên sự kiện từ Nhánh A (vd `"[corner]:"`) + prompt dropout `0.2`. |
| **Decode (`D`)** | `D1` | Greedy decoding (`num_beams=1`). |
| | `D2` | Beam search (`num_beams=3`, `repetition_penalty=1.2`). |

### Luồng 3 đợt thí nghiệm & Cross-DVC 3×3
1. **`2B1` (6 models trên `T30, M8`):** So `V1 vs V2`, `G1 vs G2`, `P1 vs P2 vs P3` → chốt `(V*, P*, G*)`.
2. **`2B2` (5 models):** Quét `T ∈ {16, 20, 24}` rồi quét `M ∈ {4, 16}` → chọn Top-2 `(T, M)`.
3. **`2B3` (4 models):** Thử `HP1, HP2` trên Top-2 `(T, M)` → xếp hạng chốt **Top-3 (`B_top1`, `B_top2`, `B_top3`)**.
4. **Bước 3 (`C2` & Cross-DVC 3×3):** Train thêm `B_top1_C2` (dùng prompt `C2`), rồi ghép chéo **`A_top{1,2,3}` × `{B_top1, B_top2, B_top3, B_top1_C2}` × `{D1, D2}`** để chấm End-to-End DVC (`SODA_c`, `CIDEr@30`, `METEOR@30`, `Distinct-2`).
