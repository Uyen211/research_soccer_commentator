# 🚀 KẾ HOẠCH HUẤN LUYỆN ĐẦY ĐỦ (50 EPOCHS) & ĐÁNH GIÁ DVC + ĐO ĐỘ TRỄ CHI TIẾT (E2E-SPOT)

> **Mục tiêu:** Chuyển từ giai đoạn thử nghiệm chọn kiến trúc (`09_NB1`, `10_NB2`) sang **huấn luyện chính thức đầy đủ từ A–Z (Full Training)** cho **2 kiến trúc chiến thắng** của Nhánh A và Nhánh B (`max_epochs = 50`, `Early Stopping patience = 10`), kiểm soát chặt chẽ giao diện kết nối giữa A và B, sau đó chạy **End-to-End DVC trên 98 trận Test** kèm **đo độ trễ chi tiết (`min`, `max`, `mean`, `p95`)** cho từng chặng.
>
> **Tài liệu nền tảng tham chiếu:**
> * Kết luận chốt mô hình: [KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md)
> * Chuẩn tối ưu Kaggle: [KAGGLE_PIPELINE_REPORT.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md)
> * Mã nguồn gốc DeLTA Lab: [main.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/main.py), [spotting.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/spotting.py), [captioning.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/captioning.py)
> * Kho lưu trữ kết quả & checkpoints: GitHub `Uyen211/SoccerNet-DeLTA-E2ESpot-Models` (`main` + GitHub Releases).

---

## I. KIẾN TRÚC CHI TIẾT HAI MÔ HÌNH CHÍNH THỨC

### 1. Nhánh A — Mô hình Action Spotting: `A3_k9` (`Local Temporal Conv1D`)
* **Đầu vào:** Chuỗi đặc trưng E2E-Spot `[Batch, T, 736]` ở tần số thực **`FPS_E2E = 25.0 / 12.0 ≈ 2.083333 FPS`** (`0.48 giây/frame`).
* **Kiến trúc chi tiết từng tầng:**
  1. `LayerNorm(736)` chuẩn hóa biên độ 736 chiều ẩn của Bi-GRU.
  2. `Linear(736 → 256)` tạo biểu diễn ẩn `h`.
  3. Nhánh tích chập thời gian cục bộ: `Conv1d(256 → 256, kernel_size=9, padding=4)` → `GELU` → `Dropout(0.2)` tạo `c`. Với `kernel_size = 9`, mô hình quan sát cửa sổ đối xứng `±4 frames` (`±1.92 giây`, tổng `4.32 giây`), khử nhiễu răng cưa `0.48s` của E2E-Spot.
  4. Kết nối dư: `h + c` → `Linear(256 → 16)` xuất logits cho **16 lớp** (`0`: Background, `1..15`: 15 lớp của `Labels-caption.json`, giữ nguyên nhãn bóng sống `""`).
* **Hàm mất mát & Nhãn:** `WeightedSequenceCELoss` (`fg_weight = 10.0`, `bg_weight = 1.0`) với bán kính nhãn **`R1` (`[center_f - 1, center_f, center_f + 1]`)**.

### 2. Nhánh B — Mô hình Captioning: `V2 + Q-Former (T=30s, M=16) + P3 + GPT-2`
* **Đầu vào:** Lát cắt video đối xứng dài **`T = 30s` (`63 frames` kích thước `[Batch, 63, 736]`)** quanh tâm sự kiện `center_f` (đệm biên `edge` nếu chạm đầu/cuối hiệp).
* **Kiến trúc chi tiết từng tầng:**
  1. **Visual Adapter `V2` (Non-linear Residual MLP):** `x_ln = LayerNorm(736)(x)`, sau đó tính `Linear_skip(736 → 768)(x_ln) + Linear2(Dropout(0.1)(GELU(Linear1(736 → 768)(x_ln))))`.
  2. **Q-Former Video Pooling:**
     * `RelativeTimePositionalEncoding`: mã hóa tọa độ thời gian vật lý thực `[-15.0s .. +15.0s]` theo `sin/cos` và **chỉ cộng lên chuỗi video `X`** (tuyệt đối không cộng lên `query_tokens`).
     * `4` tầng `TransformerDecoderLayer` (`d_model = 768`, `nhead = 8`, `dropout = 0.1`) với **`M = 16` learnable query tokens** nén `63` frames thành `16` vector thị giác `[Batch, 16, 768]`.
  3. **Stage 1 Pretraining (`P3`):** Tiền huấn luyện `VisualAdapterV2 + QFormer` trên `15` lớp `Labels-caption.json` kết hợp **Video–Text Contrastive (`ITC` max-over-queries)** với embedding `384d` từ `all-MiniLM-L6-v2` (`vis_proj Linear(768→384)`, loss = `loss_itc + 0.5 * loss_cls`).
  4. **Stage 2 Language Model (`GPT-2 124M` + Visual Prefix):** Chiếu `16` visual tokens qua `proj Linear(768 → 768)`, ghép làm tiền tố trước chuỗi prompt và text (`[16 visual tokens ; Prompt ; Text_Tokens]`), truyền qua `GPT2LMHeadModel("gpt2")` (mở khóa toàn bộ) và chỉ tính `CrossEntropyLoss` trên phần `Text_Tokens`.
* **Chế độ Prompt (huấn luyện cả 2 bản để đối chiếu End-to-End):**
  * **`Final_B_C1`:** Prompt rỗng `":"` (không phụ thuộc nhãn dự đoán của Nhánh A).
  * **`Final_B_C2`:** Event Prompt `"[<label>]:"` (nhãn rỗng `""` đổi thành `"[open-play]:"`), huấn luyện kèm **`prompt_dropout = 0.2`** để chống phụ thuộc cứng vào nhãn dự đoán từ Nhánh A.

---

## II. KIỂM SOÁT GIAO DIỆN KẾT NỐI GIỮA NHÁNH A VÀ NHÁNH B (KHÁC BIỆT SO VỚI DELTALAB GỐC)

Trong DeLTA Lab gốc (`deltalab/soccernet-caption-deltalab/main.py`), cả `spotting` và `captioning` dùng chung một bộ `VideoEncoder` (`Q-Former 30s`) tiền huấn luyện từ `classifying`. Ngược lại, hệ thống tối ưu mới dùng **2 kiến trúc tách biệt hoàn toàn** (`A3_k9` Conv1D cho Nhánh A và `V2 + Q-Former` cho Nhánh B). Do đó, khi kết nối **Đầu ra Nhánh A → Đầu vào Nhánh B** trong End-to-End DVC, bắt buộc khóa chặt 4 hợp đồng kỹ thuật sau:

| Điểm kết nối | Đầu ra của Nhánh A (`A3_k9`) | Đầu vào của Nhánh B (`V2 + Q-Former + GPT-2`) | Kiểm soát chống sai lệch bắt buộc |
| :--- | :--- | :--- | :--- |
| **1. Quy đổi thời gian (`FPS_E2E`)** | Xuất xác suất theo frame `P [T_half, 16]`, chạy Greedy NMS thu được `frame_idx`. Quy đổi sang giây: `t_sec = frame_idx * (12.0 / 25.0)`, lưu `position = int(round(t_sec * 1000))` và `gameTime = f"{half} - {mm:02d}:{ss:02d}"`. | Đọc `position` (ms) từ `results_spotting.json`, quy đổi ngược lại frame: `center_f = int(round((position / 1000.0) * (25.0 / 12.0)))`. | **Tuyệt đối không** dùng `FPS = 2.0`. Dùng chung hằng số `CFG.FPS_E2E = 25.0 / 12.0` và `sec_total = int(round(t_sec))` ở cả 2 nhánh. |
| **2. Cắt cửa sổ đối xứng** | Nhánh A quét toàn hiệp theo chunk `1024` frames gối đầu `16` frames (`Conv1D k=9` cần `4` frames biên mỗi phía). | Nhánh B cắt đối xứng `63` frames quanh `center_f`: `start = center_f - 32`, `end = center_f + 31` (`l_pad = 32, r_pad = 31`), dùng `np.pad(..., mode="edge")` khi chạm biên hiệp `[0, T_half]`. | Bảo đảm `sl.shape == (63, 736)` khớp chính xác `RelativeTimePositionalEncoding(window_sec=30.0)`. |
| **3. Đồng bộ từ điển nhãn `DICT_EVENT`** | Nhánh A ánh xạ `cls_0_14 = argmax(probs[t, 1:])` → `label = INV_DICT_EVENT[cls_0_14]` (15 lớp gồm `""`). | Với `C1`: bỏ qua `label`, dùng `":"`.<br>Với `C2`: đọc `pred["label"]`, nếu `""` chuyển thành `"[open-play]:"`, ngược lại `f"[{label}]:"`. | Cả 2 nhánh phải dựng `DICT_EVENT` bằng cùng 1 hàm chuẩn theo thứ tự keys của `getMetaDataTask("caption", "SoccerNet", 2)` kèm `assert len(set(DICT_EVENT.values())) == 15`. |
| **4. Tính toàn vẹn file DVC** | Xuất `results_spotting.json` theo từng trận `<league>/<season>/<game>/`. | Giữ nguyên `half`, `gameTime`, `position`, `confidence` của từng spot từ Nhánh A, gắn `caption` sinh ra (fallback `"[PLAYER] controls the ball."` nếu chuỗi rỗng) vào `results_dense_captioning.json`. | Chấm bằng `SoccerNet.Evaluation.DenseVideoCaptioning.evaluate(..., window_size=30, include_SODA=True)` trên đủ 98 trận Test. |

---

## III. KẾ HOẠCH HUẤN LUYỆN CHÍNH THỨC (`50` EPOCHS, `PATIENCE = 10`)

Tham khảo chiến lược `AdamW + CosineAnnealingLR` và `patience = 10` của DeLTA Lab gốc ([spotting.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/spotting.py), [captioning.py](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/captioning.py)), kết hợp các phát hiện từ thử nghiệm `NB09/NB10`:

| Giai đoạn | Mô hình | `Max Epochs` | `Early Stopping` | `Optimizer` & `Learning Rate` | `Scheduler` | Lưu ý căn chỉnh từ thực nghiệm trước |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **1. Nhánh A (Spotting)** | `Final_A_A3k9` | **`50`** | **`patience = 15`** theo **`Val a_mAP`** (92 trận Valid) | `AdamW`: **`lr = 3e-4`**, `wd = 1e-2`, `bs = 64` | Linear Warmup `2` epochs → **`ReduceLROnPlateau(mode="max", factor=0.5, patience=4, min_lr=1e-6)`** theo `Val a_mAP` | Giữ `lr = 3e-4` đã thắng ở `1A1`. Trong `2` epochs warmup **không** gọi `plateau.step()` để tránh đếm nhầm `bad_epochs`. Sau khi dừng, quét lưới NMS trên **`Valid`** (`W ∈ {15, 20, 30}s`, `th ∈ [0.05..0.90]` bước `0.05`, `mode ∈ {actionness, fg_actionness, classwise}`), lọc vùng mật độ hợp lý `40 <= spots/game <= 160` để chốt `(W*, th*, mode*)` theo `Val F1@30s` rồi mới chấm `Test`. |
| **2. Nhánh B — Stage 1** | `Final_B_Stage1_P3` | **`20`** | `patience = 6` theo **`Val Stage1 Loss`** | `AdamW`: **`lr = 1e-4`**, `wd = 1e-2`, `bs = 64` | Linear Warmup `1` epoch → **`ReduceLROnPlateau(mode="min", factor=0.5, patience=3, min_lr=1e-6)`** theo `Val Stage1 Loss` | Tăng tối đa `20` epochs để Contrastive `ITC` (`all-MiniLM-L6-v2`) căn chỉnh sâu `V2 + Q-Former (M=16)` trước khi nối GPT-2; giảm đôi LR nếu `Val Stage1 Loss` chững `3` epochs. |
| **3. Nhánh B — Stage 2 (`C1` & `C2`)** | `Final_B_C1` & `Final_B_C2` | **`50`** | **`patience = 10`** theo **`Val Loss`** (92 trận Valid) | `AdamW` phân tầng (`bs = 32`):<br>• **`lr_vis = 5e-5`** (`V2+QFormer+proj`)<br>• **`lr_gpt = 2.5e-5`** (`GPT-2`)<br>• `wd = 0.01`, **`label_smoothing = 0.0`** | Linear Warmup `1` epoch → **`ReduceLROnPlateau(mode="min", factor=0.5, patience=4, min_lr=1e-6)`** theo `Val Loss` | **Căn chỉnh quan trọng:** Giảm `lr_gpt` xuống `2.5e-5` (1/2 `lr_vis`) để GPT-2 giữ tri thức ngôn ngữ; giữ `label_smoothing = 0.0` tránh sập `Distinct_2` như `2B3`. Khi `Val Loss` chững `4` epochs, tự cắt đôi đồng thời cả `lr_vis` và `lr_gpt` để tinh chỉnh sâu trước khi chạm `Early Stopping patience = 10`. |

---

## IV. KẾ HOẠCH ĐO ĐỘ TRỄ (LATENCY PROFILING) TRÊN 98 TRẬN TEST

Tại bước đánh giá DVC cuối cùng, toàn bộ **98 trận Test** sẽ được chạy tuần tự từng trận (với `torch.cuda.synchronize()` trước và sau mỗi khối GPU) để ghi nhận chính xác **`min`, `max`, `mean`, `median`, `p95`, `std`** (đơn vị `ms` và `giây/trận`):

1. **Độ trễ Nhánh A (`T_A_total` — cho 1 trận 2 hiệp):**
   * `T_A_io`: Thời gian nạp 2 file `.npy` qua `mmap` và chuyển tensor lên GPU.
   * `T_A_forward`: Thời gian chạy `A3_k9` qua toàn bộ 2 hiệp (`chunk=1024, overlap=16`).
   * `T_A_nms`: Thời gian chạy Greedy NMS trên CPU + đóng gói danh sách spots.
2. **Độ trễ Nhánh B (`T_B_total` — cho toàn bộ `K` spots của trận đó, đo riêng `D1 Greedy` & `D2 Beam k=3`):**
   * `T_B_slice`: Thời gian cắt `K` lát cắt `[63, 736]` từ `.npy` + tạo prompt (`C1`/`C2`).
   * `T_B_visual`: Thời gian qua `VisualAdapterV2 + QFormerVideoPooling + proj`.
   * `T_B_gpt_gen`: Thời gian `GPT-2` tự hồi quy sinh `K` câu bình luận (ghi thêm chỉ số chuẩn hóa **`ms / caption`**).
3. **Độ trễ DVC Tổng (`T_DVC_total`):**
   * `T_DVC_total = T_A_total + T_B_total + T_pack` (thời gian xuất `results_dense_captioning.json`).
   * Xuất bảng thống kê đầy đủ ra file `final_full_50ep/latency_benchmark_98_games.json` và so sánh với thời lượng thực tế trung bình 1 trận (`~5,400s`) để chứng minh khả năng **suy luận thời gian thực (Real-time Factor)**.

---

### 4. Điểm kiểm chứng & vá lỗi từ rà soát mã nguồn `NB09/NB10`
1. **Vá lỗi `SODA_c: null` khi chấm `evaluate_dvc`:** Hàm `SoccerNet.Evaluation.DenseVideoCaptioning.evaluate(..., include_SODA=True)` trả về các key `SODA_METEOR_f1`, `SODA_Bleu_1_f1`, `SODA_Bleu_4_f1`, `SODA_ROUGE_L_f1`, `SODA_CIDEr_f1` (không có key `"SODA_c"`). Notebook mới sẽ lưu **toàn bộ `SODA_*` keys** và gán `SODA_c = res_dvc.get("SODA_c") or res_dvc.get("SODA_METEOR_f1")`.
2. **Tương tác Warmup + `ReduceLROnPlateau` + Auto-Resume:** Không gọi `plateau.step()` trong các epoch Warmup; lưu cả `optimizer`, `plateau_scheduler` và `scaler` trong `opt_resume.pt` để khi resume giữa chừng không bị mất bộ đếm `num_bad_epochs`.
3. **Định tuyến `CloudSyncManager` đúng Release:** Đăng ký thêm prefix `final_full_50ep/` $\to$ GitHub Release `final-full-50ep` để checkpoint nặng không rơi vào release fallback `misc-checkpoints` và không upload đúp file `best.pth.tar`.
4. **Đo độ trễ sạch trên 1 GPU (`cuda:0`):** Chạy tuần tự từng trận trên 1 GPU với `2` trận warmup bỏ qua khỏi thống kê và `torch.cuda.synchronize()`, nhóm batch theo `prompt_str` ngay trong từng trận để hỗ trợ chính xác `C2`.

---

## V. KẾ HOẠCH TRIỂN KHAI NOTEBOOK CELL-BY-CELL (11 CELLS — KAGGLE `2× T4` & GITHUB SYNC)

Tuân thủ 100% quy chuẩn của [KAGGLE_PIPELINE_REPORT.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md): mọi dữ liệu/cache/checkpoint tạm đặt trong `/tmp/` (>73 GB), giữ `/kaggle/working/ = 0.00 MB`, `LRUFeatureMmapPool(max_open=1024)`, `num_workers=0`, monkey-patch Python 3.13 & `NLGEval` bỏ `SPICE`, `tqdm` ra `sys.stdout`, và đồng bộ phân tầng lên GitHub **`Uyen211/SoccerNet-DeLTA-E2ESpot-Models`** (`main` cho JSON/logs nhẹ; GitHub Release **`final-full-50ep`** cho checkpoints `.pth.tar` mỗi 5 epochs / cuối / Early Stopping, hỗ trợ Auto-Resume & Auto-Skip).

| Cell | Loại | Nhiệm vụ chi tiết |
| :---: | :---: | :--- |
| **0** | Markdown | **Manifesto:** Mô tả kiến trúc `A3_k9` & `V2+QFormer(M=16)+P3+GPT2`, lịch train `50` epochs (`patience=10`), hợp đồng kết nối A→B và đo độ trễ DVC. |
| **1** | Code | **Môi trường, Secrets & GitHub Sync:** Routing `/tmp/`, cài gói thiếu (`SoccerNet`, `tiktoken`, `nlg-eval`), monkey-patch Python 3.13 & `NLGEval` (bỏ `SPICE`, có cờ idempotent), nạp `GITHUB_TOKEN` (bắt buộc) & `HF_TOKEN` (tùy chọn), khởi tạo `CloudSyncManager` trỏ Release `final-full-50ep`. |
| **2** | Code | **Dual GPU `2× T4`, Seed & `BalancedLossDataParallel`:** `set_deterministic_seed(42)`, định nghĩa `BalancedLossDataParallel` tính loss ngay trên từng GPU chống OOM GPU:0. |
| **3** | Code | **Cấu hình `CFG` tập trung:** `FPS_E2E = 25.0/12.0`, `SPOT_MAX_EPOCHS = 50, SPOT_PATIENCE = 15, SPOT_LR = 3e-4`, `S1_EPOCHS = 20, S1_LR = 1e-4`, `CAP_MAX_EPOCHS = 50, CAP_PATIENCE = 10, LR_VIS = 5e-5, LR_GPT = 2.5e-5`, `LR_FACTOR = 0.5, LR_PATIENCE = 4, MIN_LR = 1e-6`, `RUN_FILTER` để chạy tách phiên 12h nếu cần. |
| **4** | Code | **Data Staging & Kiểm tra `281 / 92 / 98` trận:** Tải `SN-Labels` và `E2ESpot-Features` vào `/tmp/`, dựng `DICT_EVENT` chuẩn 15 lớp (`assert` 15 ID duy nhất), pre-compute `TEXT_EMBED_MAP` (`all-MiniLM-L6-v2` 384d) cho `P3`. |
| **5** | Code | **Datasets (`mmap_mode='r'`) & `format_event_prompt`:** `LRUFeatureMmapPool(max_open=1024)`, `E2ESpotSpottingSequenceDataset` (`R1`), `E2ESpotSpottingTestDataset`, `E2ESpotStage1Dataset`, `E2ESpotCaptionDataset` (`C1` & `C2` với `prompt_dropout=0.2`), `E2ESpotPredictionCaptionDataset`. |
| **6** | Code | **Định nghĩa Mô hình & Evaluators:** `A3_LocalConv1D(k=9)`, `WeightedSequenceCELoss(fg=10.0)`, `VisualAdapterV2`, `RelativeTimePositionalEncoding`, `QFormerVideoPooling(M=16)`, `Stage1PretrainModel(P3)`, `Stage2CaptionGPT2`, `actionness_greedy_nms`, `evaluate_spotting_from_probs`, `evaluate_oracle_captioning`. |
| **7** | Code | **Huấn luyện Nhánh A Full (`50` epochs, `patience = 15`):** Train `Final_A_A3k9` trên `281` trận Train, Early Stopping theo `Val a_mAP`, quét NMS trên `92` trận `Valid`, khóa `(W*, th*, mode*)` để chấm `98` trận `Test` và xuất `results_spotting_test.zip` lên `final_full_50ep/branch_a/`. |
| **8** | Code | **Huấn luyện Nhánh B Stage 1 `P3` (`20` epochs) & Stage 2 `Final_B_C1` (`50` epochs, `patience = 10`):** Train Stage 1 `P3`, nạp trọng số vào Stage 2 (`lr_vis=5e-5, lr_gpt=2.5e-5`), Early Stopping theo `Val Loss`, chấm Oracle GT trên `Valid` & `Test`, sync lên `final_full_50ep/branch_b_c1/`. |
| **9** | Code | **Huấn luyện Nhánh B Stage 2 `Final_B_C2` (`50` epochs, `patience = 10`):** Tái sử dụng Stage 1 `P3`, train với Event Prompt `C2` (`prompt_dropout = 0.2`), Early Stopping theo `Val Loss`, chấm Oracle GT trên `Valid` & `Test`, sync lên `final_full_50ep/branch_b_c2/`. |
| **10** | Code | **End-to-End DVC Test (98 trận) + Đo Độ Trễ Chi Tiết & Kiểm tra Zero-Disk:** Chạy suy luận tuần tự từng trận trên 98 trận Test cho `Final_A × {Final_B_C1, Final_B_C2} × {D1, D2}` với `torch.cuda.synchronize()`, đo `min/max/mean/p95` cho `T_A` (`io, forward, nms`), `T_B` (`slice, visual, gpt_gen, ms/caption`) và `T_DVC_total`; chấm `evaluate_dvc(include_SODA=True)` + `Distinct-1/2`; đẩy `final_summary.json` + `latency_benchmark_98_games.json` lên GitHub và xác nhận `/kaggle/working/ = 0.00 MB`. |
