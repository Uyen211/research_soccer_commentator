# ⚠️ LEGACY `v1–v2`: PHÂN TÍCH ĐẶC TRƯNG & BENCHMARK ĐỘ TRỄ SƠ KHỞI

> [!CAUTION]
> **Không sử dụng số liệu tại đây để đánh giá E2E-Spot.** Phiên bản chuẩn thay thế nằm ở [`02_e2e_spot_dvc/notebooks/01_feature_engineering/`](../../../02_e2e_spot_dvc/notebooks/01_feature_engineering) (`02_feature_autopsy_v2.ipynb` và `03_optimal_context_window_v2.ipynb`).

## 🐛 Các lỗi nghiêm trọng trong thư mục này
1. **Feature trích xuất sai (`conv2`, `FPS=2.0`, non-overlap):**
   * Gắn nhầm GSM vào `conv2` làm rớt `169/415` tensors (`40.7%` trọng số pretrained).
   * Làm tròn `FPS = 2.0` thay vì `25/12 ≈ 2.0833 FPS` gây trôi **`108` giây** ở cuối hiệp.
   * Cắt clip `100` frames không gối đầu làm đứt gãy hidden state `Bi-GRU`.
2. **Lỗi phương pháp thống kê V1 (`01_Feature_Similarity_Analysis`):**
   * PCA chỉ tính trên ma trận cắt trần `100` chiều (tạo ảo giác phương sai giả), không có tập **True Non-Event Background**, và chưa dùng **Match-Demeaned CKA**.

## 📄 Tài liệu đối chiếu & sửa lỗi chi tiết
* [Kế hoạch trích xuất chuẩn tác giả (`conv1`, `25/12 FPS`)](../../../00_docs/03_feature_analysis/02_experiment_and_code_plans/01_ke_hoach_trich_xuat_e2espot.md)
* [Lưu trữ phân tích cũ V4 (ghi nhận các sai lệch V1)](../v4_clean_arch/07_luu_tru_phan_tich_cu_v4.md)
* [Báo cáo thực nghiệm V2 đã sửa toàn bộ lỗi (`NB07 v2` & `NB08 v2`)](../../../00_docs/03_feature_analysis/03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md)
