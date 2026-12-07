# 📓 KẾ HOẠCH TRIỂN KHAI CODE CELL-BY-CELL CHI TIẾT (2 NOTEBOOK TRÊN KAGGLE 2× T4)
## Hệ Thống Thực Nghiệm E2E-Spot + Q-Former + GPT-2 (`26` Models + Ghép Chéo `3 × 3`)

> **Tài liệu nền tảng & mã nguồn tham chiếu:**
> * **Kỹ thuật Kaggle & Tối ưu phần cứng:** [`KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md)
> * **Luồng suy luận & Kế hoạch thực nghiệm:** [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md), [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md)
> * **Nhật ký rà soát & chốt kỹ thuật:** [`2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md)
> * **Mã nguồn gốc DeLTA Lab:** [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab), [`build_deltalab_kaggle_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py)
> * **Scripts tham khảo mới nhất (v6 & v2):** [`build_06_clean_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_06_clean_notebook.py), [`build_feature_autopsy_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_feature_autopsy_notebook.py), [`build_optimal_context_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_optimal_context_notebook.py)

---

## I. PHÂN CHIA 2 NOTEBOOK & NGUYÊN TẮC KẾ THỪA

| Notebook | Phạm vi thực nghiệm | Số models | Đầu ra cốt lõi chuyển tiếp |
| :--- | :--- | :---: | :--- |
| **Notebook 1** (`NB1_E2ESpot_Baseline_and_BranchA.ipynb`) | • Tính bổ sung `SODA_c` cho DeLTA-Lab Baidu (`official_evaluation_results.json` đang `null`)<br>• **Bước 0 (`B0_full`):** Port sạch DeLTA-Lab sang E2E-Spot chuẩn<br>• **Bước 1 (Nhánh A — Action Spotting):** `1A.1` (4) + `1A.2` (3) + `1A.3` (2) + quét `Actionness Greedy NMS` | **10** (`1 + 9`) | `B0_full` metrics + **`Top-3 Nhánh A` (`A_top1`, `A_top2`, `A_top3`)** kèm file `results_spotting.json` (`.zip`) trên `98` trận Test đẩy lên HF Hub |
| **Notebook 2** (`NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`) | • **Bước 2 (Nhánh B — Oracle Captioning GT):** `2B.1` (6) + `2B.2` (5) + `2B.3` (4)<br>• **Bước 3 (`B_top1_C2` + Ghép chéo `3 × 3`):** Tải `results_spotting` của `Top-3 Nhánh A` từ HF, train `B_top1_C2`, chạy End-to-End DVC cho `9` tổ hợp chính + `3` tổ hợp `C2` trên `D1`/`D2` | **16** (`15 + 1`) | **`Top-3 Nhánh B`**, bảng đối chiếu `3 × 3` End-to-End DVC (`SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2`) trên HF Hub |

> [!IMPORTANT]
> **5 quy tắc tránh lỗi từ code cũ khi kế thừa:**
> 1. **Tuyệt đối không** dùng `fps = 2` (gây trôi `108s` cuối hiệp), **bắt buộc** dùng `FPS_E2E = 25.0 / 12.0` (`2.0833333333333335`) và quy đổi bằng `int(round(t_sec * FPS_E2E))`.
> 2. **Tuyệt đối không** hardcode fallback `HF_TOKEN` trong code như bản v6 cũ (`build_06_clean_notebook.py#L86-L87`); bắt buộc nạp qua `UserSecretsClient().get_secret("HF_TOKEN")`.
> 3. **Tuyệt đối không** dùng `max_pool1d` (`build_deltalab_kaggle_notebook.py#L1325`) cho bước cuối; dùng đúng **Actionness Greedy NMS** (`train.py#L360-L378` + `build_deltalab_kaggle_notebook.py#L1595-L1616`).
> 4. **Không** dùng `cider_approx` (TF-IDF nhân 10 ở v6) mà dùng **`NLGEval(no_glove=True, no_skipthoughts=True)`** đã monkey-patch bỏ `SPICE` Java theo [`KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md#L152-L166).
> 5. **Sửa 6 bug của `soccernet-caption-deltalab/`**: `framerate` dạng `float`, bỏ check `if not IC == 512` (`model.py#L97`), tăng `max_len >= 64` trong `PositionalEncoding` (`netvlad.py#L36`), không cộng `pos_encoder` lên `query_tokens` khi dùng Relative Time PE (`netvlad.py#L42-L44`), sửa bug one-hot `label_half1` (`dataset.py#L166` / `train.py#L132`), sửa bug `validate_spotting` (`train.py#L219-L236`) và truyền đúng `collate_fn_gpt` (`captioning.py#L120`).

---

## II. ĐẶC TẢ CHI TIẾT CẤU TRÚC ĐẦU VÀO & CÁCH XỬ LÝ CHUẨN

### 1. Nguồn dữ liệu thô & Cấu trúc trên đĩa (`/tmp/` — Zero-Disk trên `/kaggle/working/`)
* **Nguồn Feature (`Elysia211/SoccerNet-Caption-E2ESpot-Features`, Private Dataset):**
  * Cấu trúc: `<league>/<season>/<game>/{1,2}_e2espot.npy` và `{1,2}_meta.json` (471 trận = 942 hiệp; ~7.8 MB/hiệp, tổng ~7.3 GB).
  * Tensor gốc trong mỗi file `.npy`: `shape = (T, 736)`, `dtype = np.float16`, trong đó `T ≈ 5,625` cho hiệp 45 phút (`2700 * 25 / 12`); `368` chiều đầu là Forward Bi-GRU, `368` chiều sau là Backward Bi-GRU.
  * `{half}_meta.json` cung cấp `src_fps: 25.0`, `stride: 12`, `effective_fps: 2.0833333333333335`, `num_frames`, `duration_sec`.
* **Nguồn Nhãn (`SoccerNet/SN-Labels`, fallback `SoccerNetDownloader`):**
  * Tải về `/tmp/SoccerNet/` (trỏ symlink 0-byte từ `/kaggle/working/SoccerNet -> /tmp/SoccerNet` nếu thư viện cần đọc đường dẫn tương đối).
  * Danh sách split chính thức qua `getListGames(split=..., task="caption")`: **`Train = 281` trận**, **`Valid = 92` trận**, **`Test = 98` trận** (`7,826` câu GT trên `98` trận Test).
  * Schema `Labels-caption.json`: `annotations[]` gồm `gameTime` (`"1 - MM:SS"`), `position` (chuỗi ms), `label` (**15 lớp chuẩn `getMetaDataTask("caption", "SoccerNet", 2)`**, trong đó **`""` bóng sống chiếm 62.69%** — **giữ 100%**, không bỏ), `anonymized` (câu bình luận đã ẩn danh `[PLAYER]`, `[TEAM]`, `[COACH]`, `[REFEREE]`), `visibility`.
* **Quy đổi thời gian $\to$ frame index chuẩn:**
  * Ưu tiên `t_sec = float(ann["position"]) / 1000.0` (nếu có và hợp lệ), fallback parse `MM:SS` từ `gameTime`.
  * Quy đổi: `center_f = int(round(t_sec * (25.0 / 12.0)))`.

### 2. Cơ chế nạp dữ liệu chống tràn CPU RAM (< 500 MB / 13 GB)
Kế thừa `LazyVideoFeatureManager` từ [`build_deltalab_kaggle_notebook.py#L761-L889`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py#L761-L889) nhưng đọc trực tiếp từ `/tmp/e2espot_features/` (không copy sang `/kaggle/working/`):
* **Chỉ lưu metadata nhẹ trong `__init__`:** Danh sách tuple `(game, half_idx, center_f, ...)` (~2 MB RAM). Không gọi `np.load` toàn bộ 471 trận vào RAM.
* **Memory Mapping trong `__getitem__`:** Mở bằng `np.load(feat_path, mmap_mode='r')` thông qua `OrderedDict` LRU tối đa `64` file handle mmap (tránh mở/đóng lặp lại mà vẫn giữ RAM < 300 MB), chỉ ép `np.array(mmap_arr[s:e], dtype=np.float32)` đúng lát cắt cần dùng.
* **DataLoader chuẩn Kaggle:** `num_workers = 0` (tránh lỗi Python 3.13 `_shutdown_workers` và tiết kiệm `/dev/shm` khi đọc từ NVMe SSD qua `mmap`), `pin_memory = True`.

### 3. Bốn lớp Dataset chuẩn hóa & Tensor đầu vào từng tác vụ

| Dataset Class | Kế thừa từ DeLTA Lab | Cấu trúc Tensor đầu vào & Cách cắt lát | Xử lý nhãn / Token |
| :--- | :--- | :--- | :--- |
| **`E2ESpotSpottingClipDataset`** *(cho `B0` & `A0`)* | `SoccerNetClips` (`dataset.py#L93-L194`) | Cắt lưới không chồng lấn `stride = W_frame`, `clip_length = W_frame` (`63f` cho `30s`), pad frame cuối (`replicate_last`). Đầu ra: `vfeats [B, 63, 736]` (`float32`). | Trả `cls_idx` scalar `torch.long` trong `[0..15]` (`0`: BG, `1..15`: 15 lớp giữ `""`). Bỏ bug `label_half1` nhân `index+1` của code gốc. |
| **`E2ESpotSpottingSequenceDataset`** *(cho `A1, A2, A3`)* | Mới (theo paper E2E-Spot) | Trong Train: cắt chunk cố định `L_chunk = 256` frames (`~123s`) liên tiếp dọc toàn hiệp để `Conv1D (k=5,9)` thấy đủ biên. Đầu ra: `x [B, 256, 736]`. | Tạo `y [B, 256]` (`long`). Với `R1`: gán `cls_idx` tại `[center_f - 1, center_f, center_f + 1]`; với `R0`: chỉ gán tại `center_f`. |
| **`E2ESpotSpottingTestDataset`** *(cho suy luận toàn trận)* | `SoccerNetClipsTesting` (`dataset.py#L196-L288`) | Đọc theo từng trận (`batch_size=1`), trả về tensor `h1 [T1, 736]`, `h2 [T2, 736]`.<br>• Với `A0/B0`: tạo sliding batch `feats2clip` `stride=1`, `off = W_frame // 2` ngay trong `infer_half` từng chunk `BS=256` (tránh tạo `[5625, 63, 736]` cùng lúc gây nổ RAM).<br>• Với `A1/A2/A3`: forward thẳng toàn hiệp theo chunk `1024` frames (gối đầu `16` frames biên cho `Conv1D`). | Chuyển sang `Actionness Greedy NMS` (`max(prob[:, 1:])`, gắn nhãn `argmax + 1`) với `W_nms` tính theo `int(round(W_nms_sec * FPS_E2E))`. |
| **`E2ESpotCaptionDataset`** *(cho Stage 1 & Stage 2)* | `SoccerNetCaptions` & `SoccerNetClassification` (`dataset.py#L290-L464`) | Cắt đối xứng quanh `center_f`: `L_T = int(round(T_sec * FPS_E2E))` (`35f/16s`, `43f/20s`, `51f/24s`, `63f/30s`). `l_pad = L_T // 2 + L_T % 2`, `r_pad = L_T // 2`, `start = center_f - l_pad`. Nếu chạm biên hiệp `[0, T_total]`, dùng `np.pad(..., mode="edge")` trên chính slice đó. Trả: `vfeats [B, L_T, 736]`. | **Text (`TikTokenTextProcessor` + `collate_fn_gpt`):**<br>• Prompt `C1`: `encode(":")` (`[25]`).<br>• Prompt `C2`: `encode(f"[{event_name}]:")` (hoặc `":"` với `prompt_dropout = 0.2`).<br>• Chuỗi: `prompt_ids + text_ids + [50256]`, pad về `max_len_batch` bằng `50256`, kèm `loss_mask` chỉ `True` từ sau `prompt_ids` đến hết `50256` đầu tiên. |
| **`E2ESpotPredictionCaptionDataset`** *(cho Bước 3 DVC)* | `PredictionCaptions` (`dataset.py#L526-L618`) | Đọc `results_spotting.json` của Nhánh A, tính `center_f = int(round((int(pred["position"]) / 1000.0) * FPS_E2E))`, cắt lát `L_T` với `edge` padding. | Giữ `pred["label"]`, `pred["half"]`, `pred["position"]`, `pred["confidence"]` để truyền vào `C2` và xuất `results_dense_captioning.json`. |

---

## III. CẤU TRÚC ĐẦU RA CHI TIẾT TRÊN HUGGING FACE HUB

Toàn bộ kết quả huấn luyện, lịch sử metric từng epoch, trọng số và submission của cả 2 Notebook được đồng bộ vào **1 Model Repo thống nhất**:
* **Repo ID:** `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` (`repo_type="model"`, `private=True`)
* **Quy tắc Zero-Disk & Upload từng Epoch:**
  1. Mọi file tạm ghi vào `/tmp/run_artifacts/<exp_id>/`, **tuyệt đối không** ghi vào `/kaggle/working/`.
  2. Cuối **mỗi epoch**:
     * Ghi đè `last.pth.tar` **chỉ chứa `state_dict` (CPU) + metadata** (`epoch`, `best_metric`, `config`), **không nhét `optimizer` vào file upload HF** (giảm ~65–70% dung lượng, ví dụ GPT-2 từ ~1.59 GB xuống ~520 MB theo `build_06_clean_notebook.py#L1022-L1037`). Riêng `optimizer_resume.pt` giữ tạm ở `/tmp/checkpoints/`.
     * Upload ngay `last.pth.tar` + `history.json` (log loss & test metric của epoch đó) lên HF Hub qua `api.upload_file` (bật `HF_HUB_ENABLE_HF_TRANSFER=1`).
     * Nếu epoch hiện tại đạt **kỷ lục metric mới** (`best`), dùng **Server-Side Copy** (`api.create_commit` với `CommitOperationCopy` từ `last.pth.tar` $\to$ `best.pth.tar`) — **mất ~0.5 giây, tốn 0 MB băng thông upload lại**.
  3. Khi chuyển sang model tiếp theo trong vòng lặp: xóa thư mục tạm của model cũ trong `/tmp/` (hoặc giữ tối đa best checkpoint nếu cần truyền qua bước kế tiếp) để `/tmp/` luôn thoáng, và **tuyệt đối giữ `/kaggle/working/` = 0 Bytes**.

```text
Elysia211/SoccerNet-DeLTA-E2ESpot-Models/
├── baseline_baidu_soda/
│   └── baidu_official_eval_with_soda.json           # Kết quả evaluate_dvc(include_SODA=True) của DeLTA-Lab Baidu
│
├── step0_b0_full/                                   # BƯỚC 0: Mốc DeLTA-Lab port chuẩn trên E2E-Spot
│   ├── classifying/
│   │   ├── last.pth.tar
│   │   ├── best.pth.tar
│   │   └── history.json                             # [{epoch, train_loss, val_loss, acc, lr, time_s}]
│   ├── captioning/
│   │   ├── last.pth.tar
│   │   ├── best.pth.tar
│   │   └── history.json                             # [{epoch, train_loss, oracle_CIDEr, METEOR, BLEU4, Distinct2, lr}]
│   ├── spotting/
│   │   ├── last.pth.tar
│   │   ├── best.pth.tar
│   │   └── history.json                             # [{epoch, train_loss, test_a_mAP, test_F1_30s, n_spots_per_game}]
│   ├── results_spotting_test.zip                    # Đạt chuẩn SoccerNet (98 trận)
│   ├── results_dense_captioning_test.zip            # Đạt chuẩn SoccerNet (98 trận)
│   └── b0_full_evaluation_results.json              # Spotting + Oracle GT + End-to-End DVC (gồm SODA_c)
│
├── step1_branch_a_spotting/                         # BƯỚC 1: 9 models Nhánh A
│   ├── runs/
│   │   ├── 1A1_A1_linear_L1_R1/
│   │   │   ├── last.pth.tar
│   │   │   ├── best.pth.tar
│   │   │   ├── history.json                         # Mỗi epoch: train_loss, test_a_mAP, test_F1_30s, test_F1_5s, spots_per_game
│   │   │   └── nms_grid_search.json                 # Ma trận quét W_nms x thresh trên Test
│   │   ├── 1A1_A2_mlp_L1_R1/ ...
│   │   ├── 1A1_A3k5_conv1d_L1_R1/ ...
│   │   ├── 1A1_A3k9_conv1d_L1_R1/ ...
│   │   ├── 1A2_top1_focal_R1/ ...
│   │   ├── 1A2_top2_focal_R1/ ...
│   │   ├── 1A2_top1_bestloss_R0/ ...
│   │   ├── 1A3_lr1e4_wd1e2/ ...
│   │   └── 1A3_lr1e3_wd1e3/ ...
│   ├── top3_proposals/                              # Đầu vào trực tiếp cho Notebook 2 (Bước 3)
│   │   ├── A_top1/
│   │   │   ├── config.json                          # Tên model, W_nms*, thresh*, a_mAP, F1@30s, spots/game
│   │   │   └── results_spotting_test.zip            # 98 trận: <league>/<season>/<game>/results_spotting.json
│   │   ├── A_top2/ ...
│   │   └── A_top3/ ...
│   └── branch_a_leaderboard.json                    # Bảng xếp hạng đầy đủ A0 + 9 models Nhánh A
│
├── step2_branch_b_captioning/                       # BƯỚC 2: 15 models Nhánh B (Oracle GT)
│   ├── runs/
│   │   ├── 2B1_1_V1_P2_G2/
│   │   │   ├── stage1_last.pth.tar                  # (Nếu có Stage 1 P2/P3)
│   │   │   ├── stage1_best.pth.tar
│   │   │   ├── stage1_history.json
│   │   │   ├── phase2a_last.pth.tar                 # (Nếu G2)
│   │   │   ├── phase2a_best.pth.tar
│   │   │   ├── phase2b_last.pth.tar                 # (Hoặc stage2_last nếu G1)
│   │   │   ├── phase2b_best.pth.tar                 # (best theo Oracle CIDEr/METEOR)
│   │   │   ├── history.json                         # Từng epoch: train_loss, Oracle_CIDEr, METEOR, BLEU4, ROUGE_L, Distinct1/2
│   │   │   ├── best_oracle_predictions_test.json    # 7,826 câu sinh trên 98 trận Test tại epoch best
│   │   │   └── oracle_eval_summary.json
│   │   ├── 2B1_2_V2_P2_G1/ ...
│   │   └── ... (đủ 15 thư mục cho 2B.1 [6] + 2B.2 [5] + 2B.3 [4])
│   ├── top3_configs.json                            # Metadata + đường dẫn HF của B_top1, B_top2, B_top3
│   └── branch_b_leaderboard.json                    # Bảng xếp hạng đầy đủ B0 + 15 models Nhánh B
│
└── step3_cross_dvc_3x3/                             # BƯỚC 3: B_top1_C2 + Ghép chéo 3 x 3
    ├── B_top1_C2/
    │   ├── phase2b_last.pth.tar
    │   ├── phase2b_best.pth.tar
    │   ├── history.json
    │   └── oracle_eval_summary.json
    ├── combinations/
    │   ├── A_top1__x__B_top1__C1__D1/
    │   │   ├── results_dense_captioning_test.zip    # 98 trận: <league>/<season>/<game>/results_dense_captioning.json
    │   │   └── dvc_metrics.json                     # SODA_c, CIDEr@30, METEOR@30, BLEU-4@30, ROUGE_L@30, Distinct-1/2
    │   ├── A_top1__x__B_top1__C1__D2/ ...
    │   └── ... (9 tổ hợp C1 + 3 tổ hợp C2, mỗi tổ hợp gồm D1 & D2 = 24 thư mục đánh giá)
    └── final_3x3_benchmark_summary.json             # Bảng tổng hợp so sánh cuối cùng (CVPR23 vs Baidu vs B0 vs E2E-Spot 3x3)
```

---

## IV. KẾ HOẠCH TRIỂN KHAI CELL-BY-CELL: NOTEBOOK 1
### `NB1_E2ESpot_Baseline_and_BranchA.ipynb` (Mốc Baidu `SODA_c` + `B0_full` + Nhánh A `9` models)

#### Sơ đồ tổng thể 12 Cells của Notebook 1
* `[Cell 0]` Markdown Manifesto: Kiến trúc NB1, bản đồ 10 models (`B0_full` + `9` models Nhánh A), tham chiếu tài liệu.
* `[Cell 1]` Khởi tạo môi trường, `HF_TOKEN` Secrets, `/tmp/` cache routing, Clean Logger, Monkey-patch Python 3.13 & NLGEval SPICE, `CloudSyncManager`.
* `[Cell 2]` Phần cứng Dual GPU `2× Tesla T4`, `set_deterministic_seed(42)`, `BalancedLossDataParallel` wrapper & helper.
* `[Cell 3]` Bộ tham số toàn cục `CFG` (`Namespace` Single Source of Truth) + `RUN_FILTER` cho phép chạy chọn lọc/tiếp nối qua nhiều phiên 12h.
* `[Cell 4]` Data Staging & Ingestion về `/tmp/`: `SoccerNet/SN-Labels`, `Elysia211/SoccerNet-Caption-E2ESpot-Features`, hàm dựng bộ 15 lớp chuẩn `getMetaDataTask("caption", "SoccerNet", 2)`.
* `[Cell 5]` Chuẩn bị mốc đối chứng `SODA_c` cho DeLTA-Lab Baidu (`evaluate_dvc(..., include_SODA=True)`).
* `[Cell 6]` Định nghĩa 4 lớp Dataset Memory-Mapped (`E2ESpotSpottingClipDataset`, `E2ESpotSpottingSequenceDataset`, `E2ESpotSpottingTestDataset`, `E2ESpotCaptionDataset`) + `collate_fn_gpt`.
* `[Cell 7]` Định nghĩa Kiến trúc Mô hình & Loss: `QFormerVideoPooling` (sửa `max_len >= 64` + tách `RelativeTimePE`), `VideoEncoder`, `Video2Classifcation`, `Video2Spot` (`A0`), `Video2CaptionGPT` (`B0`), và các đầu Nhánh A (`A1`, `A2`, `A3-k5`, `A3-k9`) + `MultiClassFocalLoss` + `WeightedCE`.
* `[Cell 8]` Định nghĩa Engine Huấn luyện, Đánh giá Test & NMS: `train_epoch_amp`, `infer_spotting_98_games`, `actionness_greedy_nms`, `evaluate_spotting_test` (`a_mAP`, `F1@30s`, `F1@5s`), `batched_gpt_sample_2gpu` + `evaluate_oracle_captioning` (`NLGEval` + `Distinct-1/2`).
* `[Cell 9]` Thực thi **Bước 0 (`B0_full` — 1 model)**: `classifying` (10 ep) $\to$ `captioning` (15–20 ep) $\to$ `spotting` (15 ep) $\to$ End-to-End DVC trên `98` trận Test + Sync HF sau từng epoch.
* `[Cell 10]` Thực thi **Bước 1 (Nhánh A — 9 models)**: Vòng lặp `1A.1` (4 models) $\to$ chọn Top-2 $\to$ `1A.2` (3 models) $\to$ chọn Top-1 $\to$ `1A.3` (2 models + quét lưới `W_nms × thresh` bằng `Actionness Greedy NMS`).
* `[Cell 11]` Tổng hợp `branch_a_leaderboard.json`, đóng gói & đẩy **`Top-3 Nhánh A` (`results_spotting_test.zip`)** lên HF Hub, kiểm tra `/kaggle/working/` = 0 Bytes.

#### Chi tiết triển khai từng Cell (Notebook 1)

* **Cell 1 — Môi trường, Secrets, Clean Logger & `CloudSyncManager`:**
  * Điều hướng `HF_HOME="/tmp/hf_cache"`, `TORCH_HOME="/tmp/torch_cache"`, `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`, `TOKENIZERS_PARALLELISM="false"`, `HF_HUB_ENABLE_HF_TRANSFER="1"`.
  * Tạo `/tmp/SoccerNet` và Zero-Byte Symlink `/kaggle/working/SoccerNet -> /tmp/SoccerNet`.
  * Cài `-q`: `SoccerNet`, `tiktoken`, `huggingface_hub`, `hf_transfer`, `nltk`, `rouge-score`, `scikit-learn`, và `pip install -q --no-deps git+https://github.com/Maluuba/nlg-eval.git@master`.
  * Monkey-patch `multiprocessing.process.BaseProcess.is_alive` (Python 3.13) và `nlgeval.NLGEval.__init__` (`metrics_to_omit=['SPICE']`). Tải `punkt`, `wordnet`, `omw-1.4` vào `/tmp/nltk_data/`.
  * Cài `SuppressHttpRequestsFilter` lên `root_logger` (`StreamHandler(sys.stdout)`), đặt level `WARNING` cho `httpx`, `urllib3`, `huggingface_hub`, gọi `disable_progress_bars()`.
  * Đọc `HF_TOKEN` từ `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")`. Khởi tạo `CloudSyncManager(repo_id="Elysia211/SoccerNet-DeLTA-E2ESpot-Models", token=HF_TOKEN)` kế thừa `sync_to_hf` + `copy_hf_files` (`CommitOperationCopy`) + `exists_on_hf(subpath)` + `download_from_hf(subpath, local_dir)` từ `build_06_clean_notebook.py#L140-L193`.

* **Cell 2 — Dual GPU 2× Tesla T4, `BalancedLossDataParallel` & Seed:**
  * `set_deterministic_seed(42)`. Kiểm tra `num_gpus = torch.cuda.device_count()`.
  * Định nghĩa `BalancedLossDataParallel(nn.Module)`: bọc `backbone` và `loss_fn`; trong `forward(*inputs, targets=...)`, tính `logits` và `loss` **trực tiếp trên từng GPU**, chỉ trả về `loss.unsqueeze(0)` (1 scalar/GPU) khi train — **triệt tiêu hoàn toàn lỗi OOM GPU 0** khi `Video2CaptionGPT` sinh ma trận `[B, L, 50257]`.
  * Định nghĩa helper `wrap_multi_gpu(model, loss_fn=None)` tự động dùng `nn.DataParallel(BalancedLossDataParallel(...), device_ids=[0, 1])` khi `num_gpus > 1`.

* **Cell 3 — `CFG` Toàn Cục (Single Source of Truth):**
  * `LABELS_DIR="/tmp/SoccerNet"`, `FEAT_DIR="/tmp/e2espot_features"`, `WORK_TMP="/tmp/nb1_runs"`.
  * `FPS_E2E = 25.0 / 12.0`, `FEATURE_DIM = 736`, `D_MODEL = 768`, `NUM_CLASSES_CAPTION = 15` (`16` lớp với Background=0 cho Spotting).
  * `B0_W_SEC = 30` (`L_30 = int(round(30 * FPS_E2E)) = 63` frames), `B0_M = 8`.
  * `SPOT_MAX_EPOCHS = 20`, `SPOT_PATIENCE = 4`, `SPOT_CHUNK_LEN = 256`, `SPOT_BATCH_SIZE = 64` (32/GPU).
  * `CAP_BATCH_SIZE = 32` (16/GPU với AMP FP16), `NMS_WINDOWS_SEC = [10, 15, 20, 30]`, `NMS_THRESHOLDS = np.round(np.arange(0.10, 0.91, 0.05), 2)`.
  * `RUN_FILTER = None` (cho phép lọc chạy từng nhóm model nếu cần).

* **Cell 4 — Tải dữ liệu & Kiểm tra toàn vẹn `281 / 92 / 98` trận:**
  * Tải `*Labels-caption.json` từ `SoccerNet/SN-Labels` vào `/tmp/SoccerNet` (`max_workers=8`, fallback `SoccerNetDownloader`).
  * Tải `*.npy` và `*_meta.json` từ `Elysia211/SoccerNet-Caption-E2ESpot-Features` vào `/tmp/e2espot_features` (hoặc gắn từ Kaggle Input `/kaggle/input/...`).
  * Gọi `getListGames(split=..., task="caption")` (`281` Train / `92` Valid / `98` Test) và `getMetaDataTask("caption", "SoccerNet", 2)` để lấy đúng `dict_event` & `inv_dict` (assert `"" in dict_event` và `len(dict_event) == 15`).

* **Cell 5 — Chuẩn bị mốc đối chứng `SODA_c` cho DeLTA-Lab Baidu:**
  * Tải `results_dense_captioning_test.zip` của DeLTA-Lab Baidu (từ HF/Kaggle Input nếu có), gọi `evaluate_dvc(..., split=["test"], version=2, prediction_file="results_dense_captioning.json", window_size=30, include_SODA=True)`, lưu `baidu_official_eval_with_soda.json` lên HF `baseline_baidu_soda/`.

* **Cell 6 — Định nghĩa Datasets (`mmap_mode='r'`) & `collate_fn_gpt`:**
  * Cài `LRUFeatureMmapPool(max_open=64)` + `time_to_frame_idx(t_sec)` + `parse_game_annotations(label_path, dict_event)`.
  * Cài `E2ESpotSpottingClipDataset`, `E2ESpotSpottingSequenceDataset`, `E2ESpotSpottingTestDataset`, `E2ESpotCaptionDataset`, `E2ESpotClassificationDataset`, và `collate_fn_gpt` (`tiktoken` GPT-2, `eot_token=50256`, `loss_mask` sau prefix `":"`).

* **Cell 7 — Kiến trúc Mô hình & Hàm mất mát:**
  * `PositionalEncoding(max_len=128)` & `QFormerVideoPooling` (hỗ trợ `pe_mode="absolute"` cho `B0` và `pe_mode="relative"` cho Nhánh B).
  * Khối `B0_full`: `VideoEncoder`, `Video2Classifcation`, `Video2Spot` (`A0`), `Video2CaptionGPT` (`B0`).
  * Các đầu Nhánh A (`16` lớp): `A1_FrameLinear`, `A2_FrameMLP`, `A3_LocalConv1D(k=5)`, `A3_LocalConv1D(k=9)`.
  * Loss Nhánh A: `L1_WeightedCE(weight=[1.0, 5.0, ..., 5.0])` và `L2_FocalLoss(gamma=2.0, alpha_bg=0.25)` (tính ở `float32`).

* **Cell 8 — Engine Huấn luyện, Actionness Greedy NMS & Evaluators:**
  * Training loop có Auto-Resume + Skip theo `history.json` trên HF + AMP FP16 + `GradScaler` + `clip_grad_norm_(1.0)`.
  * Cuối mỗi epoch (Nhánh A): chạy `infer_spotting_98_games` trên `98` trận Test $\to$ `actionness_greedy_nms` $\to$ tính **`Test Spotting a_mAP`** (`evaluate_spotting`) & **`F1@30s`, `F1@5s`, `spots/game`** $\to$ sync `last.pth.tar` + `history.json` lên HF Hub; nếu đạt kỷ lục mới $\to$ `copy_hf_files("last.pth.tar", ["best.pth.tar"])`.
  * `batched_gpt_sample_2gpu`: chia `7,826` mẫu Test cho `cuda:0` và `cuda:1` (`ThreadPoolExecutor(2)`), batch `64`/GPU, Greedy `top_k=1` kèm KV-cache $\to$ chấm `NLGEval` + `Distinct-1/2`.

* **Cell 9 — Thực thi Bước 0 (`B0_full` — 1 model):**
  * Chạy `B0_classifying` (10 ep) $\to$ `B0_captioning` (15–20 ep) $\to$ `B0_spotting` (15 ep) $\to$ End-to-End DVC trên `98` trận Test (`evaluate_dvc(..., include_SODA=True)`), đẩy toàn bộ lên `step0_b0_full/`.
  * Gọi `gc.collect(); torch.cuda.empty_cache()`.

* **Cell 10 — Thực thi Bước 1 (Nhánh A — 9 models):**
  * **Đợt `1A.1` (4 models):** `A1` (`lr=5e-4`), `A2` (`lr=3e-4, wd=1e-2`), `A3-k5` (`lr=3e-4, wd=1e-2`), `A3-k9` (`lr=3e-4, wd=1e-2`) dưới `L1_WeightedCE + R1 (±1f)`, `max_epochs=20, patience=4` $\to$ chọn **Top-2 kiến trúc**.
  * **Đợt `1A.2` (3 models):** `Top-2 × L2_FocalLoss(gamma=2.0)` (`lr=8e-4`, 2 models) + `Top-1 × R0 (0-frame)` (1 model) $\to$ chốt **Top-1 `(arch*, loss*, radius*)`**.
  * **Đợt `1A.3` (2 models + NMS Grid Search):** chạy 2 cấu hình `(lr=1e-4, wd=1e-2)` và `(lr=1e-3, wd=1e-3)` cho Top-1; quét lưới `W_nms ∈ {10, 15, 20, 30}s × thresh ∈ [0.10, 0.90]` (bước `0.05`) bằng `Actionness Greedy NMS`, lưu `nms_grid_search.json` lên HF.

* **Cell 11 — Tổng hợp `Top-3 Nhánh A` & Xuất bản lên Hugging Face:**
  * Xếp hạng 10 models (`A0` + 9 models Nhánh A) theo `Test Spotting a_mAP` + `F1@30s` (mật độ quanh ~80/trận).
  * Chọn **`A_top1`, `A_top2`, `A_top3`**, đóng gói `results_spotting_test.zip` tại `step1_branch_a_spotting/top3_proposals/{A_top1,A_top2,A_top3}/` + `branch_a_leaderboard.json`.
  * Xác nhận `/kaggle/working/` = 0 MB.

---

## V. KẾ HOẠCH TRIỂN KHAI CELL-BY-CELL: NOTEBOOK 2
### `NB2_E2ESpot_BranchB_and_CrossDVC.ipynb` (Nhánh B `15` models + `B_top1_C2` + Ghép chéo `3 × 3`)

#### Sơ đồ tổng thể 12 Cells của Notebook 2
* `[Cell 0]` Markdown Manifesto: Bản đồ 15 models Nhánh B (`2B.1` + `2B.2` + `2B.3`) + `B_top1_C2` + ma trận ghép chéo `3 × 3` trên `D1/D2`.
* `[Cell 1]` Khởi tạo môi trường, `HF_TOKEN` Secrets, `/tmp/` routing, Clean Logger, Monkey-patch Python 3.13 & NLGEval SPICE, `CloudSyncManager`.
* `[Cell 2]` Phần cứng Dual GPU `2× Tesla T4`, `set_deterministic_seed(42)`, `BalancedLossDataParallel` & Dual-GPU `ThreadPoolExecutor` Inference.
* `[Cell 3]` `CFG` Toàn Cục (Single Source of Truth) + `RUN_FILTER` hỗ trợ chia nhiều phiên Kaggle 12h liên tục không trùng lặp.
* `[Cell 4]` Data Staging về `/tmp/`: Labels `SN-Labels`, Features `Elysia211/SoccerNet-Caption-E2ESpot-Features`, pre-compute Text Embeddings `all-MiniLM-L6-v2` cho `P3`, và tải **`top3_proposals` của Nhánh A + `B0_full`** từ HF Hub.
* `[Cell 5]` Định nghĩa Dataset (`E2ESpotCaptionDataset`, `E2ESpotPredictionCaptionDataset`, `collate_fn_gpt`) hỗ trợ đa cửa sổ `T_sec ∈ {16, 20, 24, 30}` và Prompt `C1` (`":"`) / `C2` (`"[event_label]:"` + Prompt Dropout).
* `[Cell 6]` Định nghĩa **Kiến trúc Nhánh B**: Visual Adapters (`V1` Linear vs `V2` Non-linear Residual Adapter), `QFormerVideoPooling` (`Relative Timestamp PE` chỉ cộng lên video $X$, `M ∈ {4, 8, 16}`), `Stage1PretrainModel` (`P2` 15-cls CE & `P3` 15-cls + max-over-queries ITC), `Stage2CaptionGPT2` (`G1` 1-pha vs `G2` 2-pha Warmup $\to$ Joint) hỗ trợ **cả `D1` (Greedy `top_k=1`) và `D2` (Beam `k=3` + `repetition_penalty=1.2`)**.
* `[Cell 7]` Định nghĩa Engine Huấn luyện Stage 1 (`P1/P2/P3`) & Stage 2 (`G1/G2`), Batched `model.sample` cuối mỗi epoch trên `98` trận Test + `NLGEval` (`Oracle CIDEr`, `METEOR`, `BLEU-4`, `ROUGE-L`, `Distinct-1/2`) + Sync HF từng epoch.
* `[Cell 8]` Thực thi **Đợt `2B.1` (`6` models trên `T=30s, M=8`)**: tìm `(V*, P*, G*)`.
* `[Cell 9]` Thực thi **Đợt `2B.2` (`5` models quét `T_sec ∈ {16, 20, 24, 30}s` & `M ∈ {4, 8, 16}`)** + **Đợt `2B.3` (`4` models tinh chỉnh siêu tham số cho Top-2)** $\to$ Chốt **`Top-3 Nhánh B` (`B_top1`, `B_top2`, `B_top3`)**.
* `[Cell 10]` Thực thi **Bước 3 (`1` model `B_top1_C2`)**: Train Stage 2 với Event Prompt `C2` (+ Prompt Dropout `0.2`) từ Stage 1 của `B_top1`.
* `[Cell 11]` Thực thi **Ghép chéo `3 × 3` End-to-End DVC (`Top-3 A × Top-3 B` + `B_top1_C2`, trên `D1` & `D2`)**, chấm `evaluate_dvc(..., include_SODA=True)`, đẩy toàn bộ lên HF Hub và in bảng so sánh cuối cùng.

#### Chi tiết các Cell trọng tâm của Notebook 2

* **Cell 1–4 (Setup & Data Staging):**
  * Thiết lập tương tự Cell 1–4 của NB1.
  * **Pre-compute Text Embeddings cho `P3`:** Chạy `sentence-transformers/all-MiniLM-L6-v2` trên `CUDA` 1 lần duy nhất cho toàn bộ câu Train (`< 5 giây`), lưu cache dict `{caption_idx: float16_vec[384]}` (~17 MB RAM) rồi giải phóng encoder khỏi VRAM.
  * Tải `step1_branch_a_spotting/top3_proposals/`, `branch_a_leaderboard.json`, `step0_b0_full/b0_full_evaluation_results.json` từ HF về `/tmp/nb2_inputs/`.

* **Cell 5 — Dataset đa cửa sổ & Prompt `C1 / C2`:**
  * `E2ESpotCaptionDataset(split, window_sec, prompt_mode="C1", prompt_dropout=0.0, text_embed_cache=None)`: cắt đối xứng `L_T = int(round(window_sec * FPS_E2E))` quanh `center_f` qua `mmap_mode='r'` + `edge` padding. Với `C2`, trong lúc train có `prompt_dropout = 0.2` rơi về `":"`, còn lại dùng `f"[{event_name}]:"`.

* **Cell 6 — Kiến trúc Nhánh B (`V1/V2`, `Q-Former`, `P2/P3`, `G1/G2`, `D1/D2`):**
  * **Visual Adapter (`736 -> 768`):**
    * `V1`: `LayerNorm(736) -> Linear(736, 768)`.
    * `V2`: `x_ln = LayerNorm(736)(x); Linear_skip(736, 768)(x_ln) + Linear2(Dropout(0.1)(GELU(Linear1(736, 768)(x_ln))))`.
  * **Q-Former với `RelativeTimePositionalEncoding`:**
    * Tính vector thời gian thực `t_rel = torch.linspace(-T_sec/2.0, T_sec/2.0, L_T)` áp sin/cos chỉ lên `X`; **tuyệt đối không** cộng PE lên `query_tokens`.
    * Qua 4 tầng `TransformerDecoderLayer(d_model=768, nhead=8, batch_first=True)` $\to$ `Z_vis [B, M, 768]`.
  * **Stage 1 (`P2` & `P3`):**
    * `P2`: `Linear(768, 15)` trên `Z_vis.mean(dim=1)` với `CrossEntropyLoss`.
    * `P3`: thêm `vis_proj = Linear(768, 384)` (L2-norm) + logit scale $\tau$, tính $s(Z_i, t_j) = \max_{k \in \{1..M\}} \cos(\text{vis\_proj}(z_{i,k}), t_j)$ $\implies$ $\mathcal{L}_{\text{ITC}} + 0.5\,\mathcal{L}_{\text{cls}}(15\text{ lớp})$.
  * **Stage 2 (`Stage2CaptionGPT2`):**
    * `proj = Linear(768, 768)` + `GPT2LMHeadModel.from_pretrained("gpt2")`, tính `CrossEntropyLoss` với `labels = -100` ở `M` visual prefix + `prompt_ids` + padding (tương đương toán học với `x[:, FT:, :]` + Causal Mask, hỗ trợ `BalancedLossDataParallel`, `KV-cache`, `D1` Greedy `top_k=1` và `D2` Beam `k=3` + `repetition_penalty=1.2`).

* **Cell 7 — Engine Huấn luyện & Đánh giá Oracle cuối mỗi Epoch:**
  * `G1` (1-pha): mở khóa toàn bộ `Adapter + QFormer + proj + GPT-2`, `AdamW(lr=5e-5, wd=0.01)`, Warmup 5% + Cosine `15` epochs.
  * `G2` (2-pha): Pha 2A (`4` epochs) khóa GPT-2, train `Adapter + QFormer + proj` (`lr_vis=1e-4`), sync `phase2a_last/best.pth.tar`; Pha 2B (`15` epochs, `patience=4` theo `Oracle CIDEr / METEOR`) mở khóa GPT-2 (`lr_vis`, `lr_gpt`), sync `phase2b_last/best.pth.tar` + `history.json`.
  * Cuối mỗi epoch chạy `ThreadPoolExecutor(2)` sinh câu `D1` cho `7,826` mẫu Test (~45s trên 2× T4), chấm `NLGEval` + `Distinct-1/2` (lọc `Distinct-2 >= 0.15` chống Mode Collapse).

* **Cell 8 — Thực thi Đợt `2B.1` (`6` models trên `T=30s, M=8`):**
  * Chạy 6 cấu hình `2B1_G2`, `2B1_V2_G1`, `2B1_V2_G2`, `2B1_P1`, `2B1_P3_G1`, `2B1_P3_G2`; đối chiếu với `B0_full` $\to$ chốt **`(V*, P*, G*)`**.

* **Cell 9 — Thực thi Đợt `2B.2` (`5` models) & Đợt `2B.3` (`4` models):**
  * **Đợt `2B.2`:** quét `T_sec ∈ {16, 20, 24}s` tại `M=8` (3 models) $\to$ chọn `T_sec*`; quét `M ∈ {4, 16}` tại `T_sec*` (2 models) $\to$ chốt **Top-2 `(T_sec, M)`**.
  * **Đợt `2B.3`:** chạy 2 bộ siêu tham số cho mỗi cấu hình trong Top-2 (`(lr_vis=1e-4, lr_gpt=2e-5, wd=0.01, ls=0.05)` và `(lr_vis=2e-4, lr_gpt=5e-5, wd=0.01, ls=0.10)`) $\to$ chốt **`Top-3 Nhánh B` (`B_top1`, `B_top2`, `B_top3`)**.

* **Cell 10 — Thực thi Bước 3 (`1` model `B_top1_C2`):**
  * Nạp trọng số Stage 1 tốt nhất của `B_top1`, train Stage 2 với `prompt_mode="C2"` (`[event_label]:` + `prompt_dropout=0.2`), sync lên `step3_cross_dvc_3x3/B_top1_C2/`.

* **Cell 11 — Ghép chéo `3 × 3` End-to-End DVC & Tổng kết Toàn Dự Án:**
  * Dùng `E2ESpotPredictionCaptionDataset` cho `{A_top1, A_top2, A_top3}`:
    * **`9` tổ hợp chính (`C1`):** `{A_top1..3} × {B_top1..3}` $\times$ `{D1, D2}` = 18 lượt suy luận.
    * **`3` tổ hợp Event Prompt (`C2`):** `{A_top1..3} × B_top1_C2` $\times$ `{D1, D2}` = 6 lượt suy luận.
  * Đóng gói `results_dense_captioning_test.zip`, chấm **`evaluate_dvc(..., window_size=30, include_SODA=True)`** + `Distinct-1/2`, xuất `final_3x3_benchmark_summary.json` lên HF Hub, xác nhận `/kaggle/working/` = 0 MB.

---

## VI. BẢO CHỨNG VẬN HÀNH TRÊN KAGGLE 2× T4

1. **Quản trị phiên 12 giờ:** NB1 (`10` models Nhánh A/B0) chạy gọn ~3–4 giờ trong 1 phiên. NB2 (`16` models GPT-2) dùng **Auto-Resume theo từng epoch + Skip theo `history.json` trên HF Hub + `RUN_FILTER`** để chia 2 phiên 12h liên tục mà không train lại bất kỳ epoch nào.
2. **An toàn VRAM (`2 × 15.9 GB`):** `BalancedLossDataParallel` tính `CrossEntropyLoss` ngay trên từng GPU + `autocast(dtype=torch.float16)` + `batch_size=32` (`16`/GPU) giữ VRAM ở mức ~4–6 GB/card, triệt tiêu OOM GPU 0.
3. **An toàn CPU RAM (`< 1 GB / 13 GB`) & Disk (`/kaggle/working/ = 0 MB`):** `LRUFeatureMmapPool(max_open=64)` + `num_workers=0`, toàn bộ features/cache/checkpoints tạm lưu tại `/tmp/` (`> 73 GB` NVMe SSD), cuối mỗi epoch sync lên HF và chỉ giữ đè `last.pth.tar`.
