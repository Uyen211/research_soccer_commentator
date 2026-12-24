# 🧭 TIẾN TRÌNH NGHIÊN CỨU THEO DÒNG THỜI GIAN & BẰNG CHỨNG LIÊN KẾT (SOCCERCOMMENTATOR)

Tài liệu này ghi lại **toàn bộ tiến trình thực hiện dự án theo trình tự thời gian thực tế** — từ ý tưởng khởi đầu, những lần thử nghiệm thất bại và kinh nghiệm rút ra, quá trình quay lại kiểm tra gốc rễ, đến các thực nghiệm kiểm chứng và mở rộng hiện tại — kèm **link trực tiếp tới từng file bằng chứng** tương ứng.

---

## ⏳ DÒNG THỜI GIAN 7 GIAI ĐOẠN CỦA DỰ ÁN

### Giai đoạn 1: Thiết lập Baseline & Khởi nguồn Ý tưởng Thay thế Baidu bằng E2E-Spot
* **Bối cảnh & Động lực:**
  * Triển khai các mốc chuẩn `SoccerNet-Caption`: [`01_temporally_aware_pooling/`](../../01_baselines/01_temporally_aware_pooling/README.md) (CVPR 2023) và [`02_deltalab_baidu/`](../../01_baselines/02_deltalab_baidu/README.md) (Quán quân SoccerNet 2024: `Baidu 8576d @ 1 FPS` + `Q-Former` + `GPT-2`, đạt `METEOR = 0.259`, `CIDEr = 0.495`).
  * **Vấn đề của Baidu:** Ghép nối 5 mạng video 3D/ViT lớn (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`), kích thước `8576` chiều rất nặng và độ trễ trích xuất cao, khó triển khai thời gian thực.
  * **Lựa chọn thay thế:** Chọn **E2E-Spot** (`RegNet-Y 200MF + GSM + 1-layer Bi-GRU`, chỉ ~4.5M tham số) vì nhẹ, tốc độ cao và từng chứng minh vượt Baidu ở độ chính xác định vị chặt trên `SoccerNet-v2` (`Tight avg-mAP = 66.73%` vs `49.56%`).
* **Bằng chứng liên kết:**
  * [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](../03_feature_analysis/01_theory_and_reasoning/02_so_sanh_2_paper_baidu_vs_e2espot.md) — Đối chiếu kiến trúc & thành tích từ 2 paper gốc (`2106.14447v1` vs `2207.10213v1`).
  * [`GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md`](../01_problem_and_eda/label_decoding/GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md) — Giải phẫu mã nguồn gốc DeLTA Lab.

---

### Giai đoạn 2: Thử nghiệm `v1–v6` Thất bại, Truy vết Lỗi Code Trích xuất & Rút kinh nghiệm Sâu sắc
* **Việc đã làm:** Dùng trọng số pretrained của E2E-Spot để trích xuất embedding cho `SoccerNet-Caption` và thử nghiệm liên tiếp từ `v1` đến `v6` (`LoRA`, `Clean Arch`, `Two-Stage`, `Channel Resampler`).
* **Vấn đề phát sinh:** Kết quả Spotting & Captioning liên tục sụp đổ (`Mode Collapse 76.8%–96.7%`, `Distinct-2 = 1.46%`, `Bleu-4 ~2.8–2.9%`).
* **Quay lại rà soát từ gốc & Phát hiện then chốt:**
  1. **Code trích xuất E2E-Spot bị sai nghiêm trọng:** Gắn nhầm `GSM` vào `conv2` làm rớt **`169/415` tensors (`40.7%` trọng số)**; làm tròn **`FPS = 2.0`** thay vì `25/12 ≈ 2.0833 FPS` gây **trôi `108` giây** ở cuối hiệp; cắt clip `100` frames không gối đầu làm đứt `Bi-GRU`.
  2. **Kinh nghiệm sống còn rút ra từ các lỗi code/logic `v3–v6`:**
     * *Nhãn `""` (62.69%):* Không phải "bóng chết vô nghĩa" như lầm tưởng ở `v5`, mà là **các pha bóng sống đặc sắc nhất** (sút xa, chọc khe, cứu thua) không gắn icon.
     * *Ánh xạ nhãn (`v3`):* `Labels-caption.json` dùng tag ngắn (`"y-card"`, `"soccer-ball"`), sai tên sẽ drop âm thầm `>80%` mẫu dương.
     * *NMS (`v4`, `v5`):* `max_pool1d` gây bùng nổ `152` events/trận; cần **Class-wise / Actionness Greedy NMS** thay vì nén ngưỡng cứng.
     * *Metric chuẩn (`v6`):* Tuyệt đối dùng `NLGEval`/`pycocoevalcap` chuẩn, tránh công thức tự chế (`TF-IDF * 10.0`).
* **Bằng chứng liên kết:**
  * [`99_archive/e2espot_v1_v6_legacy/README.md`](../../99_archive/e2espot_v1_v6_legacy/README.md) — Danh sách đầy đủ các phiên bản lỗi `v1–v6` (mỗi thư mục con đều có note lỗi riêng).
  * [`TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md`](../../99_archive/e2espot_v1_v6_legacy/error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) & [`TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md`](../../99_archive/e2espot_v1_v6_legacy/error_reports/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md).
  * [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](../01_problem_and_eda/label_decoding/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md).

---

### Giai đoạn 3: Sửa Trích xuất Chuẩn & Khai phá Đối chứng E2E-Spot vs. Baidu (`NB07 v2` & `NB08 v2`)
* **Việc đã làm:**
  * Viết lại pipeline trích xuất chuẩn `100%` logic tác giả (**`GSM` tại `conv1` khớp `415/415` tensors, `FPS_eff = 25/12`, `50%` overlap, Zero-Disk trên Kaggle**), đồng bộ lên Hugging Face `Elysia211/SoccerNet-Caption-E2ESpot-Features` và kiểm toán toàn vẹn.
  * Chạy 2 thực nghiệm giải phẫu định lượng V2 (`NB07 v2` & `NB08 v2`) so sánh trực diện E2E-Spot (`736d`) và Baidu (`8576d`) trên tập mẫu kiểm soát (`395` sự kiện / `37` trận + `395` True BG + `14,060` Full-Rank Pool).
* **Phát hiện chính:**
  * **Mật độ thông tin:** E2E-Spot có `Eff Ratio = 58.59%` (gấp **4×** Baidu `14.65%`), giảm `91.4%` kích thước lưu trữ.
  * **Tách lớp hành động:** E2E-Spot thắng Baidu trên cả 4 bài Linear Probing (`3-Action Macro-F1 = 0.6336` / `±1.5s Pool = 0.6522` vs `0.5053` / `0.5246`).
  * **Hình học & Ngữ nghĩa:** `RidgeCV` tái dựng Baidu đạt `Cosine = 0.8576` (chứng minh thông tin nền/hướng chính tồn tại trong `736d`), nhưng `Linear CKA = 0.3510` (riêng `high_impact = 0.2936`) chứng minh cấu trúc phân biệt từng sự kiện lệch hình học so với Baidu.
  * **Động lực học thời gian:** Baidu mượt theo snippet `5s` (`FWHM = 4.0s`), còn E2E-Spot nhạy ngắn hạn từng `0.48s` (`FWHM = 0.0s`, dao động răng cưa; `open_play` thiên Pre-Event $\alpha = +0.0711$; `Context Probing` đạt đỉnh `0.7363` ở `20s`).
* **Bằng chứng liên kết:**
  * Kế hoạch trích xuất & Notebook: [`01_ke_hoach_trich_xuat_e2espot.md`](../03_feature_analysis/02_experiment_and_code_plans/01_ke_hoach_trich_xuat_e2espot.md) & [`00_extract_e2espot_features.ipynb`](../../02_e2e_spot_dvc/notebooks/01_feature_engineering/00_extract_e2espot_features.ipynb).
  * Báo cáo & Số liệu V2: [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](../03_feature_analysis/03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md), [`feature_autopsy_full_report.json`](../../03_experiments_and_results/02_feature_autopsy_v2/feature_autopsy_full_report.json), [`optimal_temporal_window_report.json`](../../03_experiments_and_results/03_optimal_context_window_v2/optimal_temporal_window_report.json).
  * Cầu nối kiến trúc: [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](../03_feature_analysis/01_theory_and_reasoning/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md).

---

### Giai đoạn 4: Tái Kiến trúc & Thực nghiệm So sánh Có Kiểm soát (`NB00`, `NB09`, `NB10`)
* **Việc đã làm:**
  * Port chuẩn mốc đối chứng `B0_full` (`00_baseline_b0_deltalab_on_e2espot.ipynb`).
  * Thiết kế ma trận thực nghiệm `26` models chia 2 nhánh độc lập trên `98` trận Test: **Nhánh A (`01_branch_a_spotting.ipynb`, 9 models)** và **Nhánh B (`02_branch_b_captioning_and_cross_dvc.ipynb`, 15 models + `B_top1_C2` + Cross-DVC 3×3)**.
  * Chuyển hệ thống đồng bộ từ Hugging Face (bị giới hạn `429`) sang GitHub Releases `Uyen211/SoccerNet-DeLTA-E2ESpot-Models`.
* **Kết quả & Phát hiện chính:**
  * Chốt **Nhánh A:** `1A1_A3k9_conv1d_L1_R1` (`Test a_mAP = 0.2011`, `F1@30s = 0.5320`, `95.4` spots/trận).
  * Chốt **Nhánh B:** `2B2_V2_P3_G1_T30_M16` (`Adapter V2 + Q-Former M=16, T=30s + Stage 1 P3 (15-cls + ITC) + GPT-2`): `Oracle CIDEr = 0.3642` (với `C1`), **`0.5110`** (với Event Prompt `C2`).
  * **Cross-DVC:** `A_top1 × B_top1 (C1, D2 Beam k=3)` đạt **`CIDEr@30 = 0.3818`** (vượt DeLTA Lab Baidu `0.3775`, hết hẳn Mode Collapse).
* **Bằng chứng liên kết:**
  * Suy luận & Kế hoạch: [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](../04_architecture_and_eval/01_reasoning_and_logic_plans/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md), [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](../04_architecture_and_eval/01_reasoning_and_logic_plans/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md).
  * Báo cáo Chốt mô hình & Đối chiếu đặc trưng–thực nghiệm: [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](../04_architecture_and_eval/03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md).
  * Nhật ký sửa lỗi & đồng bộ: [`2026-11-26_27_...md`](../05_activity_logs/2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md), [`2026-12-07_...md`](../05_activity_logs/2026-12-07_sua_loi_notebook_09_10_va_kiem_thu_b0.md), [`2026-12-12_chuyen_luu_tru...md`](../05_activity_logs/2026-12-12_chuyen_luu_tru_github_va_toi_uu_spotting_nb09_nb10.md).

---

### Giai đoạn 5: Huấn luyện Chính thức `50 Epochs` (`NB11` — `final-full-50ep`) & Chẩn đoán Sụt giảm
* **Việc đã làm:** Huấn luyện dài hạn `50` epochs cho cấu hình thắng cuộc (`Final_A` + `Stage1_P3` + `branch_b_c2`, riêng `branch_b_c1` dừng ở Ep 1) và đo độ trễ trên 98 trận Test.
* **Kết quả & Nguyên nhân chẩn đoán:**
  * Giải quyết triệt để Mode Collapse toàn cục (`Vocab = 1,055` gấp `2.68×` Baidu, `Distinct-2 = 0.0163`, `F1@30s = 0.6157`), nhưng điểm `CIDEr@30 = 0.3485` (`Oracle = 0.4551`) thấp hơn `step1/step3` do: (1) đổi sang `ReduceLROnPlateau` giữ phẳng LR suốt `8–17` epochs đầu + hạ `lr_gpt = 2.5e-5`; (2) lỗi lưới NMS trên Valid chỉ tối ưu `F1@30s` (`compute_amap=False`) chọn `fg_actionness th=0.30`; (3) sai số phân loại của `Final_A` (`Prec@30s = 46.55%`) lan truyền vào Event Prompt `C2`.
* **Bằng chứng liên kết:**
  * Notebook & Kế hoạch: [`01_final_full_50ep_dvc.ipynb`](../../02_e2e_spot_dvc/notebooks/03_production_50ep/01_final_full_50ep_dvc.ipynb), [`KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md`](../04_architecture_and_eval/01_reasoning_and_logic_plans/KE_HOACH_TRAIN_FULL_VA_DVC_CHINH_THUC_E2ESPOT.md).
  * Phân tích chuyên sâu: [`NHAN_XET_FULL_DVC_E2E_V1.md`](../04_architecture_and_eval/03_final_reports_and_reviews/NHAN_XET_FULL_DVC_E2E_V1.md) & [`final_dvc_summary.json`](../../03_experiments_and_results/05_models_and_dvc_evals/final_full_50ep/dvc_eval/final_dvc_summary.json).

---

### Giai đoạn 6: Mở rộng Điền Khoảng Trống Bình Luận Zero-Retrain (`NB12` — `Gap-Fill Baseline V1`)
* **Việc đã làm:** Khảo sát 10 bài báo điền khoảng trống và thiết kế pipeline **Pause-Aware Sequential Filling** (không train lại) để xử lý `29.82%` khoảng lặng `> 60s` trên 98 trận Test, kèm dựng Video Demo `.mkv → .mp4` có phụ đề phân biệt `[EVENT - <LABEL>]` vs `[BO SUNG]` và giọng đọc `edge-tts`.
* **Cơ chế cốt lõi:** Tái sử dụng `9,921` câu chính + checkpoint `branch_b_c2`, chèn câu bồi theo quy tắc **padding 2 phía `2.14s`**, tốc độ đọc dự phòng `SPEAK_RATE_WPS = 3.0` từ/s, prompt cố định `"[open-play]:"`, `Beam Search`, lọc `2-gram Jaccard < 0.50` & `MiniLM cosine < 0.85`, chạy tối ưu **Cross-Game Wave-Batched** trên `2× T4`.
* **Bằng chứng liên kết:**
  * Khảo sát & Logic: [`BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md`](../02_literature_review/papers_gap_fill/BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md), [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](../04_architecture_and_eval/01_reasoning_and_logic_plans/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md).
  * Kế hoạch code & Notebook: [`KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md`](../04_architecture_and_eval/02_code_plans_kaggle/KE_HOACH_NOTEBOOK_GAP_FILL_BASELINE_VA_DEMO_KAGGLE.md), [`01_gap_fill_baseline_and_videodemo.ipynb`](../../02_e2e_spot_dvc/notebooks/04_gap_fill_and_demo/01_gap_fill_baseline_and_videodemo.ipynb), [`2026-12-14_phan_tich_final_full...md`](../05_activity_logs/2026-12-14_phan_tich_final_full_va_pipeline_gap_fill_baseline.md).

---

### Giai đoạn 7: Tái Cấu Trúc Toàn Bộ Kho Lưu Trữ (`00 → 99`)
* **Việc đã làm:** Sắp xếp lại toàn bộ repo theo trật tự tuần tự (`00_docs`, `01_baselines`, `02_e2e_spot_dvc`, `03_experiments_and_results`, `99_archive`), đưa nhật ký lên cấp dự án (`00_docs/05_activity_logs/`), tách riêng di sản lỗi `v1–v6` có `README.md` cảnh báo ở từng thư mục con, và chuyển toàn bộ link sang dạng tương đối.
* **Bằng chứng liên kết:** [`2026-12-15_tai_cau_truc_toan_bo_du_an.md`](../05_activity_logs/2026-12-15_tai_cau_truc_toan_bo_du_an.md).

---

### Giai đoạn 8: Đánh Giá Toàn Diện Full DVC V2, Vẽ Sơ Đồ Kiến Trúc & Tổng Kết Báo Cáo
* **Việc đã làm:** Đồng bộ kết quả từ GitHub Release `v2-full-dvc` (`98` trận Test, `1` trận streaming full), kiểm toán chi tiết chất lượng Spotting, Captioning, Gap-Fill V2 và độ trễ; vẽ sơ đồ kiến trúc đối chiếu giữa **DeLTA Lab gốc** và **Full DVC V2**; tổng hợp báo cáo ngắn gọn (~2 trang) và xuất bản `.docx`.
* **Bằng chứng liên kết:**
  * Báo cáo tổng kết: [`BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md`](../04_architecture_and_eval/03_final_reports_and_reviews/BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md) ([`.docx`](../04_architecture_and_eval/03_final_reports_and_reviews/BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.docx))
  * Sơ đồ kiến trúc: [`deltalab_original_architecture.png`](../04_architecture_and_eval/03_final_reports_and_reviews/deltalab_original_architecture.png), [`full_dvc_v2_architecture.png`](../04_architecture_and_eval/03_final_reports_and_reviews/full_dvc_v2_architecture.png)
  * Nhật ký: [`2026-12-18_tong_ket_bao_cao_va_so_do_kien_truc_v2.md`](../05_activity_logs/2026-12-18_tong_ket_bao_cao_va_so_do_kien_truc_v2.md).
