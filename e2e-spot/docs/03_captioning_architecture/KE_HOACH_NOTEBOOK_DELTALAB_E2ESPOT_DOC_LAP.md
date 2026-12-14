# 📓 KẾ HOẠCH TRIỂN KHAI CELL-BY-CELL: NOTEBOOK ĐỘC LẬP DELTALAB + E2E-SPOT CHUẨN GỐC
## Tách `B0_full` ra khỏi `09_NB1`, Huấn luyện Nhiều Epoch + Early Stopping & Chọn Ngưỡng NMS trên Valid

> **Tài liệu tham chiếu chuẩn:**
> * **Kỹ thuật Kaggle 2× T4 & Zero-Disk:** [`KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md)
> * **Mã nguồn gốc DeLTA Lab:** [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab) & [`build_deltalab_kaggle_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py)
> * **Giải mã nhãn & BUG cần tránh:** [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md) & [`2026-12-07_sua_loi_notebook_09_10_va_kiem_thu_b0.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-12-07_sua_loi_notebook_09_10_va_kiem_thu_b0.md)

---

## 1. MỤC TIÊU & PHẠM VI THAY ĐỔI

1. **Tách `B0_full` khỏi `09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`:**
   * Notebook `09_NB1` sẽ chỉ tập trung vào **Bổ sung `SODA_c` cho Baidu** và **Nhánh A Action Spotting (9 models + Top-3 proposals)**.
   * Tạo **1 Notebook độc lập mới**: `e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb` (biên dịch bởi `e2e-spot/scripts/build_b0_deltalab_e2espot_notebook.py`).
   * **Tương thích ngược HF Hub:** Vẫn đồng bộ kết quả lên `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` tại thư mục `step0_b0_full/` để Notebook `10_NB2` đọc `b0_full_evaluation_results.json` bình thường.

2. **Chuẩn 100% DeLTA Lab Gốc (chỉ thay Input Feature bằng E2E-Spot `736d @ 25/12 FPS`):**
   * **Input & Window:** `FPS_E2E = 25.0 / 12.0` (`2.0833 FPS`), `window_size = 30s` $\to$ `W_FRAMES = int(round(30 * FPS_E2E)) = 63 frames`.
   * **Kiến trúc gốc:** `Linear(736, 768)` $\to$ `QFormerVideoPooling` (`4` layers, `8` heads, `num_tokens = 8`, **Absolute `PositionalEncoding`** `max_len=128`) $\to$
     * Stage 1 (`Video2Classification`): `mean(dim=1)` $\to$ `Linear(768, NUM_CLASSES)`.
     * Stage 2 (`Video2CaptionGPT`): Nạp `encoder.*` từ Stage 1, `proj = Linear(768, 768)`, `GPT-2 (124M)` unfrozen, prompt `":"`, giải mã **Greedy (`top_k=1`)**.
     * Stage 3 (`Video2Spot`): Nạp `encoder.*` từ Stage 1, `head` phân loại `NUM_CLASSES + 1` (0 = Background, 1..N = Event), **Actionness Greedy NMS** (`window = 30s`).
   * **Sửa các bug port của code DeLTA gốc:** `framerate` dạng `float`, bỏ check `IC == 512`, `DICT_EVENT` đánh số `0..N-1` theo thứ tự keys (tránh lỗi `getMetaDataTask` trả value toàn `0`), sửa bug `label_half1`, sửa `gameTime` rounding (`sec_total = int(round(t_sec))`).

3. **Nâng cấp Huấn luyện (Nhiều Epoch + Early Stopping) & Chọn Ngưỡng NMS trên `Valid`:**
   * **Stage 1 (`Classifying`):** `MAX_EPOCHS = 30`, `EarlyStopping(patience=5)` theo `Val Loss`.
   * **Stage 2 (`Captioning`):** `MAX_EPOCHS = 40`, `EarlyStopping(patience=6)` theo **`Val` Oracle Composite Score** (`CIDEr + 0.5 * METEOR` kèm `Distinct_2 >= 0.12`, fallback `Val Loss` ở các epoch đầu nếu chưa eval).
   * **Stage 3 (`Spotting`):** `MAX_EPOCHS = 40`, `EarlyStopping(patience=6)` theo **`Val a_mAP`** (hoặc `Val Loss` + `Val a_mAP` mỗi epoch trên 92 trận `Valid`).
   * **Chọn ngưỡng NMS chuẩn khoa học trên `Valid` (92 trận):** Quét **4 ngưỡng loanh quanh 0.5**: **`[0.40, 0.45, 0.50, 0.55]`** trên tập `Valid` với `W_nms = 30s`, chọn `thresh*` tối ưu `Val F1@30s` (ưu tiên mật độ dự đoán hợp lý, không bùng nổ hoặc rỗng), sau đó mới khóa `thresh*` để chấm **1 lần duy nhất** trên `Test` (98 trận) cho cả **Spotting** và **End-to-End DVC**.

---

## 2. TUÂN THỦ KỸ THUẬT KAGGLE (`KAGGLE_PIPELINE_REPORT.md`)

1. **Zero-Disk Footprint (`/kaggle/working/` = 0 Bytes):** Mọi dataset, feature, `HF_HOME`, `TORCH_HOME`, checkpoint tạm đều đặt tại `/tmp/` (> 73 GB). Cuối notebook kiểm tra dung lượng `/kaggle/working/` = `0.00 MB`.
2. **Bảo mật Secret:** Nạp `HF_TOKEN` từ `UserSecretsClient().get_secret("HF_TOKEN")`, không hardcode token.
3. **Chống tràn CPU RAM (< 500 MB / 13 GB):** `LRUFeatureMmapPool(max_open=1024)` với `np.load(..., mmap_mode='r')`, `DataLoader(..., num_workers=0, pin_memory=True)`.
4. **An toàn môi trường Kaggle:** Monkey-patch `NLGEval` bỏ `SPICE` Java; monkey-patch `multiprocessing.process.BaseProcess.is_alive` cho Python 3.13; `tqdm` xuất ra `sys.stdout` (`leave=False`); không in bảng Markdown trong runtime.
5. **Tối ưu Dual GPU 2× Tesla T4:** Dùng `BalancedLossDataParallel` khi train và `ThreadPoolExecutor(max_workers=2)` khi inference/eval.
6. **Auto-Resume & Auto-Skip từng Epoch:** Upload `last.pth.tar` (chỉ `state_dict` CPU) + `history.json` lên HF mỗi epoch; dùng `CommitOperationCopy` tạo `best.pth.tar` (0 MB băng thông). Điều kiện skip stage kiểm tra `completed == True` trong `history.json` (khi Early Stopping kích hoạt hoặc đạt `MAX_EPOCHS`).

---

## 3. KIẾN TRÚC CHI TIẾT CELL-BY-CELL (11 CELLS)

| Cell | Loại | Tên & Nhiệm vụ chi tiết |
| :---: | :---: | :--- |
| **0** | Markdown | **Manifesto & Sơ đồ Pipeline:** Giới thiệu mục tiêu tái lập chuẩn 100% DeLTA Lab trên E2E-Spot (`736d @ 25/12 FPS`), tóm tắt 3 Stage + Early Stopping + Chọn NMS trên `Valid` (`[0.40, 0.45, 0.50, 0.55]`) + Chấm `Test`. |
| **1** | Code | **Environment, `/tmp/` Routing, Monkey-Patch & `CloudSyncManager`:**<br>• Cài thư viện còn thiếu (`SoccerNet`, `tiktoken`, `nlg-eval` nếu chưa có).<br>• Đặt `HF_HOME=/tmp/hf_cache`, `TORCH_HOME=/tmp/torch_cache`, `HF_HUB_ENABLE_HF_TRANSFER=1`.<br>• Monkey-patch `BaseProcess.is_alive` và `NLGEval.__init__` (`metrics_to_omit=['SPICE']`).<br>• Nạp `HF_TOKEN` từ `UserSecretsClient`, khởi tạo `CloudSyncManager("Elysia211/SoccerNet-DeLTA-E2ESpot-Models")`. |
| **2** | Code | **Dual GPU 2× T4 Setup, Deterministic Seed & `BalancedLossDataParallel`:**<br>• `set_deterministic_seed(42)`, kiểm tra số GPU (`NUM_GPUS`).<br>• Định nghĩa `BalancedLossDataParallel`, `wrap_train_model`, `unwrap_net`, `free_gpu()`. |
| **3** | Code | **Cấu hình toàn cục `CFG` (`SimpleNamespace`):**<br>• `FPS_E2E = 25.0 / 12.0`, `W_SEC = 30`, `W_FRAMES = 63`, `M = 8`, `FEATURE_DIM = 736`, `D_MODEL = 768`.<br>• `CLS_MAX_EPOCHS = 30, CLS_PATIENCE = 5`.<br>• `CAP_MAX_EPOCHS = 40, CAP_PATIENCE = 6` (Eval `Valid` mỗi 2 epoch ở giai đoạn đầu `{1, 3, 5, 7, 9}` và **mỗi epoch từ Epoch 10 trở đi** để Early Stopping chính xác).<br>• `SPOT_MAX_EPOCHS = 40, SPOT_PATIENCE = 6` (Eval `Val a_mAP` mỗi epoch).<br>• `NMS_WINDOW_SEC = 30`, `NMS_VAL_THRESHOLDS = [0.40, 0.45, 0.50, 0.55]`.<br>• `LR = 5e-5`, `BATCH_SIZE = 32`, `RUN_FILTER = None` (hoặc `{"CLS", "CAP", "SPOT", "DVC"}`). |
| **4** | Code | **Data Staging về `/tmp/` & Kiểm tra toàn vẹn (281 / 92 / 98):**<br>• Tải labels về `/tmp/SoccerNet/` + features về `/tmp/e2espot_features/`.<br>• Gọi `getMetaDataTask("caption", "SoccerNet", 2)`, xây dựng `DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}` kèm `assert` không trùng ID.<br>• Lọc `TRAIN_GAMES` (281), `VALID_GAMES` (92), `TEST_GAMES` (98). |
| **5** | Code | **`LRUFeatureMmapPool(max_open=1024)` & Các lớp Dataset chuẩn DeLTA Lab:**<br>• `parse_game_annotations` (ưu tiên `position` ms, giữ 100% nhãn `""` bóng sống).<br>• `E2ESpotClassificationDataset`, `E2ESpotCaptionDataset` + `collate_fn_gpt`, `E2ESpotSpottingClipDataset` (non-overlapping grid 63f), `E2ESpotSpottingTestDataset` (cho cả `Valid` & `Test`), `E2ESpotPredictionCaptionDataset`. |
| **6** | Code | **Kiến trúc chuẩn DeLTA Lab (`PositionalEncoding`, `QFormerVideoPooling`, `VideoEncoder`, `Video2Classification`, `Video2CaptionGPT`, `Video2Spot`):**<br>• Đảm bảo 100% giống DeLTA Lab gốc (chỉ thay `input_size=736`, `max_len=128`, bỏ check `IC==512`). |
| **7** | Code | **Các hàm Đánh giá (`Actionness Greedy NMS`, `average_mAP`, `NLGEval`, `batched_gpt_sample_2gpu`, `infer_spotting_probs_games`):**<br>• Sửa chuẩn `gameTime` rounding (`sec_total = int(round(t_sec))`).<br>• Hỗ trợ chạy inference trên cả `VAL_SPOT_DS` (92 trận) và `TEST_SPOT_DS` (98 trận). |
| **8** | Code | **Stage 1 (`Classifying`) & Stage 2 (`Captioning`) + Early Stopping:**<br>• **Stage 1:** Train tối đa `30` epochs, `patience=5` theo `Val Loss`. Lưu `step0_b0_full/classifying/best.pth.tar`.<br>• **Stage 2:** Nạp `encoder.*` từ Stage 1, train tối đa `40` epochs, `patience=6` theo `Val` Oracle (`CIDEr + 0.5*METEOR`, yêu cầu `Distinct_2 >= 0.12`). Sau khi xong/dừng, tải `best.pth.tar` để chấm **1 lần trên `Test` (98 trận)** (`oracle_summary.json`). |
| **9** | Code | **Stage 3 (`Spotting`) + Early Stopping & Quét Ngưỡng NMS trên `Valid`:**<br>• Nạp `encoder.*` từ Stage 1, train tối đa `40` epochs, `patience=6` theo `Val a_mAP` (92 trận `Valid`).<br>• Tải `best.pth.tar`, suy luận xác suất trên `Valid` (92 trận), quét **`NMS_VAL_THRESHOLDS = [0.40, 0.45, 0.50, 0.55]`** với `W_nms = 30s`.<br>• Chọn `best_thresh` tối ưu `Val F1@30s` (lưu `nms_val_sweep.json` lên HF).<br>• Khóa `best_thresh` để chấm `Test` (98 trận) và xuất `results_spotting_test.zip` lên HF (`step0_b0_full/results_spotting_test.zip`). |
| **10** | Code | **End-to-End DVC trên `Test` (98 trận), Đánh giá `SODA_c` & Kiểm tra Zero-Disk:**<br>• Dùng `results_spotting` của Stage 3 + `best.pth.tar` của Stage 2 để sinh caption (`top_k=1`, prompt `":"`).<br>• Đóng gói `results_dense_captioning_test.zip` và chấm `evaluate_dvc(..., window_size=30, include_SODA=True)` + `Distinct-1/2`.<br>• Lưu `b0_full_evaluation_results.json` lên `step0_b0_full/`, dọn `/tmp/` và xác nhận `/kaggle/working/` = `0.00 MB`. |

---

## 4. TÁC ĐỘNG ĐẾN CÁC FILE HIỆN CÓ (KHI TRIỂN KHAI)

1. **Tạo mới:** `e2e-spot/scripts/build_b0_deltalab_e2espot_notebook.py` $\to$ sinh `e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`.
2. **Cập nhật `09_NB1` (`build_nb1_baseline_branch_a.py`):** Gỡ bỏ Cell 9 (`B0_full` training), giữ lại Cell `BAIDU` (`SODA_c`) + Nhánh A (`1A.1`, `1A.2`, `1A.3`, `9` models) + Cell Publish `Top-3 Nhánh A` (và đọc `step0_b0_full/b0_full_evaluation_results.json` từ HF nếu đã có để hiển thị đối chứng `A0`).
3. **Cập nhật tài liệu:** Cập nhật `e2e-spot/docs/README.md` và `KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md` phản ánh kiến trúc 3 Notebook (`00_B0` + `09_NB1` + `10_NB2`).
