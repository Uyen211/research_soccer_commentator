# 📝 NHẬT KÝ HOẠT ĐỘNG: TÁCH NOTEBOOK `B0_full` ĐỘC LẬP & RÀ SOÁT `09_NB1` / `10_NB2` (2026-12-07 → 2026-12-12)

> **Phạm vi:** Đồng bộ Git, bổ sung cảnh báo lỗi code/logic cho các phiên bản thử nghiệm đầu (`v3–v6`), rà soát `09_NB1` / `10_NB2`, và tách `B0_full` (DeLTA Lab chuẩn gốc trên E2E-Spot) thành một Kaggle Notebook độc lập.

---

## 1. Đồng bộ Git & Bổ sung cảnh báo tài liệu `v3–v6`
* **Git:** Đã thực hiện `git add .`, `git commit` (`7460198`, 79 files changed) và `git push` lên nhánh `main`.
* **Bổ sung cảnh báo lỗi code & logic (`v3–v6`):** Cập nhật cảnh báo ngắn gọn, trọng tâm (nêu rõ lỗi trích xuất `conv2`/`FPS=2.0` và lỗi code: `v3` silent label drop, `v4` `max_pool1d` 152 events/trận & Mode Collapse 96.7%, `v5` vách đá NMS & Mode Collapse 76.8%, `v6` Vocabulary Collapse & TF-IDF `* 10.0` giả CIDEr) vào:
  * [`readme.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/readme.md)
  * [`e2e-spot/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/README.md)
  * [`HUONG_DAN_DOC_DU_AN.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/HUONG_DAN_DOC_DU_AN.md)
  * [`07_luu_tru_phan_tich_cu_v4.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/07_luu_tru_phan_tich_cu_v4.md)

---

## 2. Rà soát & Sửa lỗi `09_NB1` và `10_NB2`
* **`build_nb1_baseline_branch_a.py`:** Sửa lỗi làm tròn `gameTime` trong `evaluate_spotting_from_probs` (`sec_total = int(round(t_sec)); minute = sec_total // 60; sec = sec_total % 60`) tránh format nhầm `59.8s` thành `00:00`.
* **`build_nb2_branch_b_cross_dvc.py`:** Bổ sung điều kiện lọc đúng `(adapter, stage1, schedule) == (V_STAR, P_STAR, G_STAR)` khi chọn `tm_candidates` ở Đợt `2B.2`.

---

## 3. Tách `B0_full` thành Notebook độc lập (`00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`)
* **Kế hoạch chi tiết:** Lưu tại [`KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md).
* **Tạo mới:** [`build_b0_deltalab_e2espot_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_b0_deltalab_e2espot_notebook.py) $\to$ sinh [`00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb) (11 cells, pass `ast.parse`):
  * **Chuẩn 100% DeLTA Lab gốc trên E2E-Spot (`736d @ 25/12 FPS`):** `window=30s (63f)`, `QFormerVideoPooling` (4 tầng, 8 heads, `M=8`, Absolute `PositionalEncoding`), `GPT-2 124M` unfrozen (`":"`, `top_k=1`), `Video2Spot` + `Actionness Greedy NMS`.
  * **Nhiều epoch + Early Stopping trên `Valid` (92 trận):**
    * Stage 1 (`Classifying`): `max 30`, `patience=5` theo `Val Loss`.
    * Stage 2 (`Captioning`): Ban đầu thử chấm `Val Oracle` kèm ngưỡng `Distinct_2 >= 0.12` (gây lỗi chọn `[*BEST*]` theo `Dist2` đến tận Epoch 38 dù `Val CIDEr` đạt đỉnh `0.3483` ở Epoch 21); **đã sửa về chuẩn 100% DeLTA Lab gốc**: `max 40`, `patience=6` theo **`Val Loss`** (~5s/epoch), sau khi dừng mới chấm **1 lần** trên `Test` (98 trận).
    * Stage 3 (`Spotting`): `max 40`, `patience=6` theo **`Val a_mAP`**, sau đó quét 4 ngưỡng `[0.40, 0.45, 0.50, 0.55]` trên `Valid` để chọn `thresh*` tối ưu `Val F1@30s` rồi chấm `Test`.
  * **An toàn Kaggle & Tự động ngắt phiên:**
    * Sửa lỗi `RecursionError` khi chạy lại Cell 1 trên cùng kernel bằng cờ `_is_patched` cho `NLGEval.__init__`.
    * Bổ sung tự động ngắt kernel (`do_shutdown(restart=False)` / `os._exit(0)`) ở cuối Cell 10 sau khi kiểm tra `/kaggle/working/` = `0.00 MB`.
* **Cập nhật `09_NB1`:** Gỡ phần train `B0_full` khỏi [`build_nb1_baseline_branch_a.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb1_baseline_branch_a.py) và biên dịch lại [`09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb) (giữ `BAIDU` `SODA_c` + 9 models Nhánh A + đọc `step0_b0_full/b0_full_evaluation_results.json` từ HF nếu có).
