# 📝 NHẬT KÝ HOẠT ĐỘNG: THIẾT KẾ, TRIỂN KHAI & SỬA LỖI FULL DVC V2 + GAP-FILL V2 + DEMO (16–17/12/2026)

* **Thời gian:** `2026-12-16` $\to$ `2026-12-17`
* **Phạm vi:** Kiểm toán hạn chế bản `50ep` / `Gap-Fill V1`, chốt kế hoạch **Phương án B (1 mô hình sạch V2)**, biên dịch notebook Kaggle `01_v2_full_dvc_clean_gapfill_demo.ipynb` (`12 cells`), chuẩn hóa tài liệu nhãn `13` lớp vs `15` nhãn thô, và xử lý các lỗi phát sinh khi chạy thực nghiệm trên Kaggle `2× Tesla T4`.

---

## 1. Kiểm toán Bản V1 & Chốt Kế hoạch Full DVC V2 (Phương án B)
* **Tài liệu kiểm toán & kế hoạch đã cập nhật:**
  * [`KIEM_TOAN_HAN_CHE_FULL_DVC_VA_GAP_FILL_V1.md`](../04_architecture_and_eval/03_final_reports_and_reviews/KIEM_TOAN_HAN_CHE_FULL_DVC_VA_GAP_FILL_V1.md): Tổng hợp kiểm toán `Final_A` (`9,921` spots, `906` FP ở `H1 0–10m`, `Exact Precision` từng lớp) và các lỗi lặp/mật độ của `Gap-Fill V1`.
  * [`KE_HOACH_GIAI_PHAP_TOI_UU_E2ESPOT_DVC_V2.md`](../04_architecture_and_eval/01_reasoning_and_logic_plans/KE_HOACH_GIAI_PHAP_TOI_UU_E2ESPOT_DVC_V2.md) & [`KE_HOACH_NOTEBOOK_FULL_DVC_V2_MEMORY_GAPFILL_DEMO_KAGGLE.md`](../04_architecture_and_eval/02_code_plans_kaggle/KE_HOACH_NOTEBOOK_FULL_DVC_V2_MEMORY_GAPFILL_DEMO_KAGGLE.md): Chốt **Phương án B** (1 mô hình duy nhất vừa khớp quota `4h30` Kaggle):
    * **Nhánh A (`A3_k9 V2`):** `LambdaLR` (Warmup `2` ep + Cosine `T_max=22`, sàn `0.05`, `45ep`, `patience=10`), quét lưới Valid `actionness` NMS có `compute_amap=True`, chặn còi đầu H1 (`half==1, t<=25s, whistle`), hiệu chuẩn **Event Gating** (`Exact Precision@30s >= 0.65`, `support >= 5`).
    * **Nhánh B (`Stage 1 P3` + `Stage 2 B_V2_C2`):** Giữ nguyên `16` Q-Former tokens; `Stage 1 P3` (`25ep`, `patience=6`); `Stage 2` (`30ep`, `patience=7`, `C2_PROMPT_DROPOUT=0.35`, chọn `best.pth.tar` từ Ep `6` theo `Val Oracle Greedy CIDEr` + cổng `Distinct_2 >= 0.015`).
    * **Đánh giá & Demo:** So sánh `{C1_always, C2_raw, C2_gated}` trên `92` Valid để chốt 1 cấu hình chấm `98` Test (đủ chuẩn DeLTA Lab `@30s`, `@5s`, `SODA_*`); chạy **Gap-Fill V2** (`PAUSE_SEC = WAIT_SEC = 4.5s`, `H1_FILL_START_SEC = 15.0s`, dedup `300s`); đo **Latency streaming 1 trận** (`Major + Gap-Fill`) và dựng **Video Demo `.mp4`** (`edge-tts` + `.ass` + `ffmpeg`).

---

## 2. Chuẩn hóa Hiểu biết Nhãn `13` lớp (`getMetaDataTask`) vs. `15` nhãn JSON thô
* Kiểm tra toàn bộ `471` file `Labels-caption.json` trong [`soccernet_caption_all_annotations`](../../03_experiments_and_results/01_eda/soccernet_caption/soccernet_caption_all_annotations) (`36,894` mẫu, `15` chuỗi nhãn thô) đối chiếu với [`dataset.py`](../../01_baselines/02_deltalab_baidu/soccernet-caption-deltalab/dataset.py#L104-L155) của DeLTA Lab gốc:
  * Hàm `getMetaDataTask("caption", "SoccerNet", 2)` giữ đúng **13 lớp** (`11` lớp sự kiện + `""` [idx `11`] + placeholder `'comments'` [idx `12`]), chủ động loại `3` nhãn phi thị giác (`time` `732`, `funfact` `247`, `attendance` `223` — `3.26%`).
* Đã cập nhật ghi chú đối chiếu rõ ràng vào [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](../01_problem_and_eda/label_decoding/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md#L22-L26), 2 file kế hoạch V2 và giá trị mặc định `NUM_CLASSES_CAPTION=13` trong [`build_v2_full_dvc_notebook.py`](../../02_e2e_spot_dvc/scripts/05_v2_clean_dvc/build_v2_full_dvc_notebook.py#L548-L549).

---

## 3. Biên dịch & Sửa lỗi Thực chiến Notebook V2 (`01_v2_full_dvc_clean_gapfill_demo.ipynb`)
* **File nguồn & sản phẩm:** [`build_v2_full_dvc_notebook.py`](../../02_e2e_spot_dvc/scripts/05_v2_clean_dvc/build_v2_full_dvc_notebook.py) $\to$ [`01_v2_full_dvc_clean_gapfill_demo.ipynb`](../../02_e2e_spot_dvc/notebooks/05_v2_clean_dvc/01_v2_full_dvc_clean_gapfill_demo.ipynb) (`12 cells, AST 100% PASS`).
* **Các lỗi môi trường & vận hành đã xử lý:**
  1. **Cài đặt `nlgeval` & cache:** Đổi sang `git+https://github.com/Maluuba/nlg-eval.git@master --no-deps`, định tuyến `nltk_data` $\to$ `/tmp/nltk_data`, dùng `HF_XET_HIGH_PERFORMANCE=1` thay biến cũ.
  2. **`DataParallel` & Early Stopping:** Thêm `eval_loss_safe` xử lý batch cuối `< NUM_GPUS`; tích hợp Early Stopping cho cả 3 chặng (`patience = 10 / 6 / 7`) kèm lưu `no_improve` để Auto-Resume không reset; sửa Stage 2 Ep `1..5` cập nhật `best.pth.tar` dự phòng theo `ValLoss` nhỏ nhất trước khi chuyển sang `Val CIDEr` từ Ep `6+`.
  3. **Tối ưu Upload GitHub Release Stage 2:** Đổi chu kỳ upload từ `ep % 2 == 0` $\to$ **`ep % 5 == 0`** (giống `NB2` / `50ep`) để tránh nghẽn >2 GB mỗi 2 epoch, đồng thời ưu tiên resume từ `/tmp/` local trước khi tải từ GitHub.
  4. **Tối ưu & sửa lỗi Cell 10 (Gap-Fill V2):** Tăng batch size riêng lên `FILLER_BATCH_PER_GPU = 64` (`128` trên `2× T4`), thêm log theo từng wave `active_pool`, và sửa lỗi `NotImplementedError: Cannot copy out of meta tensor` bằng `low_cpu_mem_usage=False` + `tie_weights()` trong `Stage2CaptionGPT2V2` kèm kiểm tra `is_meta` trước `load_state_dict`.
