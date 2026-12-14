# 📚 Tài Liệu Kỹ Thuật Phân Hệ E2E-Spot (`e2e-spot/docs`)

Thư mục này được sắp xếp thành 4 nhóm theo mức độ tin cậy và vai trò trong nghiên cứu:

---

## 1. [`01_feature_analysis/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis) — Phân Tích Đặc Trưng Chuẩn Hóa & Bằng Chứng Gốc
Đây là nhóm tài liệu **tin cậy cao**, dựa trên bộ E2E-Spot đã trích xuất chuẩn 100% theo paper ECCV 2022 (`2207.10213v1`) và đối chiếu trực tiếp với paper Baidu (`2106.14447v1`):
* [`01_ke_hoach_trich_xuat_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/01_ke_hoach_trich_xuat_e2espot.md): Kế hoạch trích xuất chuẩn tác giả (GSM tại `conv1`, `415/415` tensors, `stride=12`, overlap 50%, Zero-Disk).
* [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/02_so_sanh_2_paper_baidu_vs_e2espot.md): Đối chiếu lý thuyết từ 2 bài báo gốc (`2106.14447v1` vs `2207.10213v1`).
* [`03_ke_hoach_giai_phau_feature_nb07.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/03_ke_hoach_giai_phau_feature_nb07.md): Kế hoạch giải phẫu định lượng Notebook 07.
* [`04_ke_hoach_cua_so_thoi_gian_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/04_ke_hoach_cua_so_thoi_gian_nb08.md): Kế hoạch khảo sát cửa sổ thời gian tối ưu Notebook 08.
* [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md): Báo cáo kết quả thực nghiệm V2 đầy đủ cho cả Notebook 07 v2 (Effective Rank, CKA, PBR, Linear Probing) và Notebook 08 v2 (Temporal Window Sweep, Context Probing).
* [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md): Đối chiếu chi tiết từng thành phần kiến trúc gốc DeLTA Lab (cho Baidu) với các điều chỉnh cần thiết cho E2E-Spot dựa trên 2 paper gốc và thực nghiệm V2.
* [`07_luu_tru_phan_tich_cu_v4.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/07_luu_tru_phan_tich_cu_v4.md): *(Lưu trữ cũ trước khi trích lại feature — không dùng số liệu từ bản này để ra quyết định mới).*

---

## 2. [`02_deltalab_baseline/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline) — Giải Mã Baseline DeLTA Lab & Nhãn SoccerNet-Caption
* [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md): Phân tích 15 nhãn `Labels-caption.json` (vai trò sống còn của 62.69% nhãn bóng sống `""`) và cơ chế Class-wise NMS của DeLTA Lab.
* [`GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md): Giải phẫu mã nguồn gốc `deltalab/soccernet-caption-deltalab/`.

---

## 3. [`archive_v3_v6/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6) — Lưu Trữ Các Thử Nghiệm Cũ (v3 – v6)

> [!WARNING]
> **Mức độ tham khảo thấp:** Toàn bộ các kiến trúc và kết quả đánh giá từ **v3 đến v6** trong thư mục này đều được huấn luyện trên **bộ E2E-Spot feature cũ bị trích xuất sai** (gắn nhầm GSM vào `conv2` làm rớt 40.7% trọng số, làm tròn FPS=2.0 gây trôi 108s cuối hiệp, và cắt clip không gối đầu). Do đó, không dùng các thất bại/điểm số của v3–v6 để kết luận năng lực của E2E-Spot chuẩn hiện tại.

---

## 4. [`03_captioning_architecture/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture) — Luồng Suy Luận & Thử Nghiệm Kiến Trúc Cho E2E-Spot Chuẩn
* [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md): Luồng tư duy tái kiến trúc DeLTA Lab cho E2E-Spot chuẩn và các phương án phân vân có bằng chứng.
* [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md): Kế hoạch thực nghiệm thuần logic (`26` models) chấm trực tiếp từng nhánh trên `Test` và ghép chéo `3 × 3` End-to-End DVC.
* [`KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md): Kế hoạch triển khai chi tiết cell-by-cell cho 2 Notebook Kaggle Dual T4 GPU (`09_NB1` Nhánh A & `10_NB2` Nhánh B + Cross-DVC 3×3).
* [`KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_NOTEBOOK_DELTALAB_E2ESPOT_DOC_LAP.md): Kế hoạch tách riêng `B0_full` (DeLTA Lab chuẩn gốc trên E2E-Spot) sang [`00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb) với Early Stopping & quét ngưỡng NMS trên tập Valid (`[0.40, 0.45, 0.50, 0.55]`).

---

## 5. [`04_activity_logs/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs) — Nhật Ký Hoạt Động Nghiên Cứu
* [`2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-11-26_27_ra_soat_va_chot_kien_truc_e2espot.md): Nhật ký rà soát mã nguồn DeLTA Lab, thanh lọc phương án phân vân và chốt kế hoạch `26` models + ghép chéo `3 × 3`.
* [`2026-11-28_bien_dich_2_notebook_kaggle_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-11-28_bien_dich_2_notebook_kaggle_e2espot.md): Nhật ký phiên lập kế hoạch cell-by-cell và biên dịch thành công 2 Kaggle Notebook chuẩn cho E2E-Spot Captioning trên Dual T4 GPU.