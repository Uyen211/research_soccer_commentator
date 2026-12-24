# 📝 NHẬT KÝ HOẠT ĐỘNG: PHÂN TÍCH SÂU, ĐÁNH GIÁ GAP-FILL TEST & TỔNG HỢP 3 PIPELINE (15–16/12/2026)

* **Thời gian:** `2026-12-15` $\to$ `2026-12-16`
* **Phạm vi:** Hoàn thiện phân tích đối chiếu đặc trưng–thực nghiệm, lưu Q&A ôn tập, tải & phân tích chất lượng `results_dense_captioning_filled_test.zip` (`98` trận Test từ Release `gap-fill-baseline-v1`), và lập bảng tổng hợp 3 pipeline chính.

---

## 1. Cập nhật Tài liệu Phân tích & Ôn tập Kiến thức (15/12/2026)
* **[`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](../03_feature_analysis/03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md) (Mục 2.2):** Bổ sung giải phẫu toán học từ [`build_feature_autopsy_notebook.py#L719-L760`](../../02_e2e_spot_dvc/scripts/01_feature_engineering/build_feature_autopsy_notebook.py#L719-L760) giải thích sự khác biệt giữa `Linear CKA = 0.3510` (trừ tâm, Gram matrix $395 \times 395$) và `RidgeCV Mean Cosine = 0.8576` (học $W + b$, uncentered Cosine).
* **[`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](../04_architecture_and_eval/03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md) (Mục VI):** Bổ sung phân tích chi tiết, dễ hiểu giữa đặc trưng khai phá (`NB07/08`) và kết quả thực nghiệm (`NB09–NB11`) — gồm điểm khớp (`A3_k9` khử răng cưa `0.48s`, `V2+P3` hết Mode Collapse), 4 điểm bất ngờ (`T=30s, M=16` thắng `20s`, `G1` thắng `G2`, `Focal` cao `a_mAP` nhưng thua `F1@30s`, `2B3` sập `Distinct-2`), và 3 góc nhìn mới cho bước tiếp theo.
* **[`RESEARCH_ROADMAP.md`](../00_onboarding/RESEARCH_ROADMAP.md):** Viết lại thành dòng thời gian 7 giai đoạn thực hiện dự án gắn link trực tiếp tới từng file bằng chứng.
* **[`QA_TONG_HOP_DAC_TRUNG_VA_KIEN_TRUC_E2E_DVC.md`](../00_onboarding/QA_TONG_HOP_DAC_TRUNG_VA_KIEN_TRUC_E2E_DVC.md):** Tạo mới tài liệu Q&A ôn tập sự khác biệt E2E-Spot vs. Baidu và 2 phần lý do (thực nghiệm + logic) của kiến trúc cuối cùng.

---

## 2. Tải & Phân tích Chất lượng Gap-Fill Baseline V1 trên `98` Trận Test (15/12/2026)
* **Tài nguyên đã tải & giải nén:** [`results_dense_captioning_filled_test.zip`](../../03_experiments_and_results/05_models_and_dvc_evals/gap_fill_baseline_v1/results_dense_captioning_filled_test.zip) (`2.07 MB`, `98` trận Test) từ GitHub Release `gap-fill-baseline-v1`.
* **Thống kê tổng thể (`52,920` câu = `9,921` Major + `42,999` Filler):**
  * Khoảng lặng `> 60s` giảm từ **`26.85%` xuống `0.00%`** (`Mean`: `47.87s → 3.84s`, `Median`: `28.05s → 2.14s`).
  * An toàn kỹ thuật: `0.00%` câu cắt cụt, `0.01%` overlap (`3/52,724`), lặp nguyên văn liền kề giảm từ `5.26% → 0.38%`.
  * Độ đa dạng Filler: `1,038 / 42,999` câu độc nhất (`2.41%`), `Distinct-2 = 0.0043`, Top-20 câu Filler chiếm `46.93%` (`Per-match Distinct-2`: `0.4015 → 0.1611`).
* **Kiểm tra 15 phút liên tục (`Man Utd 1 - 1 Arsenal`, Hiệp 2 `00:00–15:00`, `87` câu):**
  * Phát hiện 4 hạn chế thực tế: (1) lặp ý kiểu paraphrase lách bộ lọc (`injury scare`, `offside`, `keeping possession`); (2) bịa chuỗi phạt góc liên hoàn (`04:46–05:30`); (3) mật độ nói dày (`5.8` câu/phút, nghỉ `2.14s`) gây ngộp và gối đầu ~75% cửa sổ `30s`; (4) lệch phân phối do `branch_b_c2` chỉ học câu biến cố của `SoccerNet-Caption` (dẫn đến đúng ý tổng thể nhưng sai chi tiết hoặc tự bịa `foul`/`injury scare` ở khoảng lặng).

---

## 3. Bảng Tổng hợp 3 Pipeline Chính & Giải thích Beam Search (16/12/2026)
* **[`BANG_TONG_HOP_KET_QUA_CAC_MO_HINH.md`](../04_architecture_and_eval/03_final_reports_and_reviews/BANG_TONG_HOP_KET_QUA_CAC_MO_HINH.md):** Tổng hợp 3 bảng đối chiếu (`Action Spotting`, `Captioning Oracle GT`, `DVC Full`) cho **DeLTA Lab Baidu gốc**, **DeLTA Lab E2E gốc (`B0_full`)**, và **DeLTA E2E Full DVC mới nhất (`final_full_50ep`)**; tách rạch ròi `mAP@5/30/60` của Baidu với `a_mAP / a_mAP_tight` của E2E-Spot.
* Đối chiếu rõ cơ chế chọn câu từ Beam Search giữa DVC chính (`num_beams=3`, lấy Top-1) và Gap-Fill (`num_beams=2, num_return=2`, lọc độ dài + `Jaccard < 0.50` + `MiniLM < 0.85`).
