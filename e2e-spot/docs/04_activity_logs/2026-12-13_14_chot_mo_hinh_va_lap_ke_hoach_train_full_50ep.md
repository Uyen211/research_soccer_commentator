# 📝 NHẬT KÝ HOẠT ĐỘNG: CHỐT MÔ HÌNH, LẬP KẾ HOẠCH TRAIN FULL 50 EPOCHS & BIÊN DỊCH NOTEBOOK 11 (13–14/12/2026)

* **Thời gian:** `2026-12-13` $\to$ `2026-12-14`
* **Phạm vi:** Tổng hợp kết quả thực nghiệm từ repo `Uyen211/SoccerNet-DeLTA-E2ESpot-Models`, chốt 2 kiến trúc tốt nhất Nhánh A & Nhánh B, rà soát lỗi tiềm ẩn, biên dịch Notebook huấn luyện chính thức `50` epochs + đo độ trễ DVC (`11_Final_Full_50Ep_E2ESpot_DVC.ipynb`), và cập nhật `KAGGLE_PIPELINE_REPORT.md`.

---

## 1. Tổng hợp & đối chiếu kết quả thực nghiệm (`Uyen211/SoccerNet-DeLTA-E2ESpot-Models`)

1. **Bước 0 (`step0_b0_full/`):** Hoàn tất 100% — Spotting `A0` (`Test a_mAP = 0.1648`, `F1@30s = 0.5177`), Oracle GT (`CIDEr = 0.3122`, `Distinct_2 = 0.0074`), DVC (`CIDEr = 0.3074`, `Distinct_2 = 0.0050`).
2. **Bước 1 (`step1_branch_a_spotting/` — `09_NB1`):** Hoàn tất 100% (bao gồm Cell 11 xuất bản `top3_proposals/`). Chốt **`A_top1 = 1A1_A3k9_conv1d_L1_R1`** (`Val a_mAP = 0.2314`, `Test a_mAP = 0.2011`, `a_mAP_30 = 0.2145`, `a_mAP_tight = 0.0317`, `F1@30s = 0.5320`, `F1@5s = 0.1637`, `95.4` spots/trận với `W=30s, th=0.20, actionness`).
3. **Bước 2 (`step2_branch_b_captioning/` — `10_NB2`):** Hoàn tất 15/15 models + `B_top1_C2`.
   * Cổng lọc `Distinct_2 >= 0.015` trên `Valid` giữ lại 5/15 models (4 model `2B3` bị loại do tăng `lr_vis` + `label_smoothing` làm `Distinct_2` tụt xuống `0.0106–0.0133`).
   * Chốt **`B_top1 = 2B2_V2_P3_G1_T30_M16`** (`Val CIDEr = 0.3769`, `Test CIDEr = 0.3642`, `METEOR = 0.2405`, `Distinct_2 = 0.0169`, `Max_Rep_Rate = 0.0473`).
   * **`B_top1_C2`** (Event Prompt `"[<label>]:"` + `prompt_dropout = 0.2`): `Val CIDEr = 0.4691`, **`Test Oracle CIDEr = 0.5110`**, **`METEOR = 0.2607`**, `Bleu_4 = 0.0997`, `Distinct_2 = 0.0174`.
4. **Bước 3 (`step3_cross_dvc_3x3/`):** Đã chạy 3/24 tổ hợp, nổi bật là `A_top1 × B_top1 (C1, D2 Beam k=3)` đạt `CIDEr@30 = 0.3818`, `Distinct_2 = 0.0157`, `Max_Rep_Rate = 0.0355`.

---

## 2. Chốt mô hình & Lập kế hoạch Train Full (`50` Epochs)

* **Tạo mới báo cáo kết luận:** [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md) — giải thích chi tiết từng lớp kiến trúc, siêu tham số/LR, cơ chế Prompt `C1` vs `C2` (`""` → `"[open-play]:"`), và bảng đối chiếu toàn bộ các đợt thử nghiệm.
* **Tạo mới kế hoạch Train Full A–Z:** [`KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md):
  * Kiểm soát 4 hợp đồng kết nối giữa 2 kiến trúc tách biệt **Nhánh A (`A3_k9`) $\to$ Nhánh B (`V2 + QFormer(T=30s, M=16) + P3 + GPT-2`)**: `FPS_E2E = 25/12`, lát cắt đối xứng `63` frames, từ điển `DICT_EVENT` 15 lớp dùng chung, và schema `results_dense_captioning.json`.
  * Chuyển Scheduler của cả 2 nhánh sang **Linear Warmup + `ReduceLROnPlateau` (`factor=0.5`, `min_lr=1e-6`)**:
    * Nhánh A: `50` epochs, `SPOT_PATIENCE = 15` (cập nhật từ `10` sau khi chạy thực tế dừng sớm tại Epoch 23), `lr = 3e-4`, `ReduceLROnPlateau(mode="max", patience=4)` theo `Val a_mAP`, quét NMS `162` cấu hình trên `Valid`.
    * Nhánh B Stage 1 (`P3`): `20` epochs, `patience = 6`, `lr = 1e-4`, `ReduceLROnPlateau(mode="min", patience=3)`.
    * Nhánh B Stage 2 (`C1` & `C2`): `50` epochs, `CAP_PATIENCE = 10`, Differential LR (`lr_vis = 5e-5`, `lr_gpt = 2.5e-5`, `label_smoothing = 0.0`), `ReduceLROnPlateau(mode="min", patience=4)` theo `Val Loss`.

---

## 3. Biên dịch Notebook 11 & Các bản vá lỗi từ rà soát mã nguồn

* **Tạo mới:** [`build_final_full_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_final_full_notebook.py) $\to$ sinh [`11_Final_Full_50Ep_E2ESpot_DVC.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/11_Final_Full_50Ep_E2ESpot_DVC.ipynb) (`11` cells, `10` code cells pass `ast.parse`).
* **Các lỗi đã phát hiện & vá triệt để:**
  1. **Vá lỗi `SODA_c: null` trong `evaluate_dvc`:** Lưu đủ `SODA_METEOR_f1`, `SODA_Bleu_4_f1`, `SODA_ROUGE_L_f1` và ánh xạ `SODA_c = res_dvc.get("SODA_c") or res_dvc.get("SODA_METEOR_f1")`.
  2. **Tương tác Warmup + `ReduceLROnPlateau` + Auto-Resume:** Không gọi `sched.step()` trong các epoch Warmup; lưu đủ `optimizer`, `scheduler`, `scaler` vào `opt_resume.pt`.
  3. **Định tuyến GitHub Release:** Thêm `("final_full_50ep/", "final-full-50ep", ...)` vào `CloudSyncManager.RELEASE_GROUPS` và tránh upload đúp checkpoint.
  4. **Tận dụng song song `2× Tesla T4` + Đo độ trễ DVC (`min/max/mean/median/p95`) + Thread-safety:**
     * Bổ sung `threading.Lock()` vào `LRUFeatureMmapPool._get_mmap` khi chạy `ThreadPoolExecutor(max_workers=2)`.
     * Chạy song song 2 GPU ở Cell 10 (`cuda:0` trận chẵn, `cuda:1` trận lẻ), dùng `torch.cuda.synchronize(dev)` trên từng GPU (loại `1` trận warmup/GPU) để đo chính xác `T_A` (`io`, `forward`, `nms`), `T_B` (`slice`, `visual`, `gpt_gen`, `ms/caption`), và `T_DVC_total`.
  5. **Chặn log rác `PTBTokenizer tokenized ...`:** Bọc `NLG_SCORER.compute_metrics` và `evaluate_dvc` bằng `quiet_call` (`contextlib.redirect_stdout/stderr`).

---

## 4. Cập nhật Cẩm nang Kaggle

* Cập nhật [`KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/KAGGLE_PIPELINE_REPORT.md) (Mục 5.2 & Mục 6): bổ sung release `final-full-50ep` và các kinh nghiệm thực chiến về `threading.Lock()` cho `LRUFeatureMmapPool`, `quiet_call` chặn `PTBTokenizer`, `tqdm` ra `sys.stdout`, idempotent monkey-patch, bẫy key `SODA_c`, và bảo toàn `ReduceLROnPlateau` khi Auto-Resume.
