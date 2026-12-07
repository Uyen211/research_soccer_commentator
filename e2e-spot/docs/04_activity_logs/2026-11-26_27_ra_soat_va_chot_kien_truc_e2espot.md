# 📝 NHẬT KÝ HOẠT ĐỘNG: RÀ SOÁT & CHỐT KIẾN TRÚC E2E-SPOT (26–27/11/2026)

* **Thời gian:** `2026-11-26` $\to$ `2026-11-27`
* **Phạm vi:** Đọc hiểu toàn dự án, kiểm chứng `01_feature_analysis/` với mã nguồn gốc DeLTA Lab, rà soát và chốt lại 2 tài liệu trong [`03_captioning_architecture/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture).

---

## 1. Nguồn tài liệu & mã nguồn đã kiểm chứng

* **Tổng quan & Lộ trình:** [`readme.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/readme.md), [`HUONG_DAN_DOC_DU_AN.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/HUONG_DAN_DOC_DU_AN.md), [`e2e-spot/docs/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/README.md), [`deltalab/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/README.md).
* **Phân tích đặc trưng (`01_feature_analysis/`):** [`01_ke_hoach_trich_xuat_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/01_ke_hoach_trich_xuat_e2espot.md), [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/02_so_sanh_2_paper_baidu_vs_e2espot.md), [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md), [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md).
* **Baseline, Nhãn & Mã nguồn gốc:** [`02_deltalab_baseline/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline), [`deltalab/soccernet-caption-deltalab/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/) (`main.py`, `model.py`, `netvlad.py`, `dataset.py`, `classifying.py`, `captioning.py`, `spotting.py`, `train.py`, `model_gpt.py`, `gpt.py`, `utils.py`), [`build_deltalab_kaggle_notebook.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/build_deltalab_kaggle_notebook.py), [`official_evaluation_results.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/result2/deltalab_gpt2/official_evaluation_results.json), [`thong_ke_deltalab.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/benchmark_comparison/thong_ke_deltalab.md), [`contextual_labels_distribution.csv`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/contextual_labels_distribution.csv), [`modules.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/modules.py).

---

## 2. Các phát hiện & quyết định sửa đổi trọng tâm

### A. Sửa các sai lệch kỹ thuật so với mã nguồn DeLTA Lab & Benchmark thật
1. **Port sạch mốc `B0_full`:** Sửa nhận định "chỉ cần sửa 3 chỗ" vì code gốc `soccernet-caption-deltalab/` bị lỗi khi `framerate` là `float` (`25.0/12.0` ở `model.py#L24`, `dataset.py#L102,L151,L300,L318`), hardcode `IC == 512` (`model.py#L97`), `max_len=60` (`netvlad.py#L36`), bug one-hot `label_half1` (`dataset.py#L166`, `train.py#L132`), bug Evaluator khi `num_classes > 1` (`train.py#L219-L236,L345,L388`) và truyền nhầm `collate_fn_padd` (`captioning.py#L120`).
2. **Sửa bug `QFormerVideoPooling` (`netvlad.py#L42-L44`):** Khi chuyển sang `Relative Timestamp PE`, chỉ cộng PE lên chuỗi video $X$, **tuyệt đối không** cộng `pos_encoder` lên `query_tokens`.
3. **Chuẩn hóa mốc NMS & `SODA_c`:** Xác nhận DeLTA Lab thực tế dùng `Actionness Greedy NMS` (`build_deltalab_kaggle_notebook.py#L1595-L1616`), mật độ GT Test thực tế là **`7,826` câu / `98` trận (~79.9 câu/trận)** (không ép về 35–45/trận), và cần chạy lại `evaluate_dvc(..., include_SODA=True)` cho DeLTA Lab Baidu vì `official_evaluation_results.json` đang ghi `SODA_c: null`.

### B. Thanh lọc các phương án phân vân (chỉ giữ phương án có bằng chứng)
* **Loại bỏ** các phương án tự suy diễn thiếu bằng chứng thực tiễn/số liệu (`A4`, `L3`, `N2 Split-LN`, `V3`, `Pre-biased window` vốn thua `Symmetric` tại `20s` trong NB08 v2, các chi tiết tự chế trong `P3`).
* **Giữ nguyên bộ phương án phân vân có bằng chứng trực tiếp:**
  * **Nhánh A:** `A0` (`QFormer 30s`) vs `A1/A2` (paper E2E-Spot + Linear Probing NB07 v2) vs `A3-k5/k9` (răng cưa `0.48s` & `±1.5s Pool` NB07/NB08 v2); `Weighted CE` vs `Focal Loss` (EDA `62.69%` `""`, 7 lớp `<0.7%`); `R1 (±1f)` mặc định vòng đầu vs `R0` (sai số lượng tử hóa `1s` của `MM:SS`).
  * **Nhánh B:** `V1` vs `V2` (`Eff Ratio = 58.59%`, `CKA = 0.3510`); `P1` vs `P2` vs `P3` (`62.69%` `""` + `CKA = 0.3510`); `G1` vs `G2` (warmup chống Mode Collapse); `T_sec ∈ {16s, 20s, 24s, 30s}` Symmetric + `M ∈ {4, 8, 16}` (NB08 v2 đạt đỉnh `20s`); `C1` vs `C2` & `D1` vs `D2`.

### C. Chốt quy trình thực nghiệm thuần logic (`26` models + ghép chéo `3 × 3`)
* Loại bỏ hoàn toàn chi tiết phần cứng/môi trường (`CPU/GPU/VRAM/AMP`) và bỏ bước lọc trung gian qua `Val` cũng như `50% Train`.
* **Giao thức chốt cứng (`26` models train trên `100% Train`):**
  1. **Bước 0 (`1` model):** `B0_full`.
  2. **Bước 1 (`9` models — Nhánh A):** Chấm trực tiếp trên `98` trận `Test` bằng **`Test Spotting a_mAP` + `F1@30s`** (không dùng `Loss`) $\to$ chọn **Top-3 Nhánh A (`A_top1`, `A_top2`, `A_top3`)**.
  3. **Bước 2 (`15` models — Nhánh B):** Dùng mốc Ground Truth thời gian $t^*$, cuối mỗi epoch tự sinh câu (`model.sample`) và chấm trực tiếp trên `98` trận `Test` bằng **`Oracle CIDEr / METEOR / BLEU-4` + `Distinct-2`** (không dùng `Loss`) $\to$ chọn **Top-3 Nhánh B (`B_top1`, `B_top2`, `B_top3`)**.
  4. **Bước 3 (`1` model `B_top1_C2` + ghép chéo `3 × 3`):** Ghép **`Top-3 Nhánh A × Top-3 Nhánh B`** (kèm `B_top1_C2`, `D1/D2`) đánh giá End-to-End DVC cuối cùng trên `98` trận `Test` (`SODA_c`, `CIDEr@30`, `METEOR@30`, `BLEU-4@30`, `Distinct-1/2`).

---

## 3. Các tệp đã cập nhật & tạo mới

* Cập nhật: [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md)
* Cập nhật: [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md)
* Cập nhật: [`e2e-spot/docs/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/README.md)
* Tạo mới: [`2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md)
