# 📝 NHẬT KÝ HOẠT ĐỘNG: TÁI CẤU TRÚC TOÀN BỘ KHO LƯU TRỮ SOCCERCOMMENTATOR (15/12/2026)

* **Thời gian:** `2026-12-15`
* **Phạm vi:** Tái cấu trúc toàn bộ thư mục dự án `SoccerCommentator` theo trật tự tuần tự (`00 → 99`), phân nhánh rõ ràng `notebooks/` & `scripts/`, tách biệt hoàn toàn di sản lỗi `v1–v6` kèm cảnh báo riêng từng thư mục, và chuẩn hóa toàn bộ link Markdown sang dạng tương đối (relative links).

---

## 1. Cấu trúc mới sau tái cấu trúc

* **`00_docs/`** — Trung tâm tài liệu, khảo cứu & nhật ký tiến trình toàn dự án:
  * `00_onboarding/` (`READING_GUIDE.md`, `RESEARCH_ROADMAP.md`, `KAGGLE_SOP.md`)
  * `01_problem_and_eda/` (Phát biểu bài toán, EDA notebooks, giải mã `62.69%` nhãn `""`)
  * `02_literature_review/` (Gộp 85+ bài báo nền tảng, alignment, gap-fill và sơ đồ kiến trúc)
  * `03_feature_analysis/` (`01..06`: Trích xuất chuẩn, NB07/NB08 v2, đối chiếu Baidu vs E2E-Spot)
  * `04_architecture_and_eval/` (Suy luận kiến trúc, kế hoạch, chốt mô hình, đánh giá `50ep` & Gap-Fill V1)
  * `05_activity_logs/` (**Đưa từ `e2e-spot/docs/04_activity_logs/` lên cấp dự án**)
* **`01_baselines/`** — Các phân hệ đối chứng gốc (`01_temporally_aware_pooling/`, `02_deltalab_baidu/`).
* **`02_e2e_spot_dvc/`** — Phân hệ E2E-Spot chuẩn hiện hành (`spot_backbone/`, `pretrained_weights/`), trong đó `notebooks/` và `scripts/` được phân nhánh đối xứng 1-1 thành 4 giai đoạn:
  * `01_feature_engineering/` (`00_extract` $\to$ `03_optimal_context_window_v2`)
  * `02_model_experiments/` (`00_baseline_b0` $\to$ `02_branch_b_captioning_and_cross_dvc`)
  * `03_production_50ep/` (`01_final_full_50ep_dvc`)
  * `04_gap_fill_and_demo/` (`01_gap_fill_baseline_and_videodemo`)
  * *(Cộng thêm `scripts/github_sync/` cho các công cụ đồng bộ GitHub Releases.)*
* **`03_experiments_and_results/`** — Toàn bộ kết quả định lượng (`01_eda/`, `02_feature_autopsy_v2/`, `03_optimal_context_window_v2/`, `04_match_case_studies/`, `05_models_and_dvc_evals/`).
* **`99_archive/`** — Khu vực lưu trữ lịch sử không tái sử dụng:
  * `e2espot_v1_v6_legacy/` được chia nhỏ theo từng phiên bản (`v1_v2_early_feature_and_latency/`, `v3_lora_grid/`, `v4_clean_arch/`, `v5_two_stage/`, `v6_channel_resampler/`, `error_reports/`), **mỗi thư mục đều có `README.md` ghi rõ danh sách lỗi và link trực tiếp tới báo cáo chi tiết**.
  * `model_nghien_cuu_legacy/` và `scratch_notes/`.

---

## 2. Kiểm tra toàn vẹn kỹ thuật
1. **Giữ lịch sử Git:** Thực hiện bằng `git mv` cho toàn bộ các tệp và thư mục được theo dõi.
2. **Cập nhật Build Scripts:** Đã cập nhật đường dẫn xuất `.ipynb` trong toàn bộ `9` build scripts thuộc `02_e2e_spot_dvc/scripts/` và `01_baselines/02_deltalab_baidu/build_deltalab_kaggle_notebook.py`.
3. **Kiểm tra cú pháp (AST):** `ast.parse` đạt **0 lỗi** trên toàn bộ scripts Python và code cells của các notebook chuẩn.
4. **Chuẩn hóa Link Markdown:** Đã chuyển toàn bộ link nội bộ sang **đường dẫn tương đối** để hoạt động đồng nhất trên cả IDE cục bộ và giao diện web GitHub.
