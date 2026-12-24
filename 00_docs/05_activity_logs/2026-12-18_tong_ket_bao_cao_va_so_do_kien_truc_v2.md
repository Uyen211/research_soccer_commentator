# Nhật ký làm việc — 2026-12-18: Vẽ sơ đồ kiến trúc & Tổng kết báo cáo nghiên cứu

## 1. Công việc đã thực hiện
1. **Thiết kế và chuẩn hóa sơ đồ kiến trúc (HTML/CSS/SVG $\to$ PNG):**
   * Hoàn thiện sơ đồ kiến trúc **Full DVC V2** ([`full_dvc_v2_architecture.png`](../04_architecture_and_eval/03_final_reports_and_reviews/full_dvc_v2_architecture.png)) theo phong cách bài báo khoa học, tách rõ đầu vào `9-Frame Window (~4.3s)` cho Nhánh A và `30-Second Clip (62 Frames)` cho Nhánh B, bỏ tên biến nội bộ code.
   * Vẽ bổ sung sơ đồ kiến trúc **DeLTA Lab gốc** ([`deltalab_original_architecture.png`](../04_architecture_and_eval/03_final_reports_and_reviews/deltalab_original_architecture.png)) để đối chiếu trực diện với Full DVC V2.
2. **Viết báo cáo tổng kết ngắn gọn (~2 trang) và xuất `.docx`:**
   * Biên soạn [`BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md`](../04_architecture_and_eval/03_final_reports_and_reviews/BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md) theo văn phong học thuật (`write-skill.md`), tổng hợp đầy đủ: trích xuất E2E-Spot (`736-d @ 25/12 FPS`), đối chiếu E2E-Spot vs. Baidu (`Effective Rank Ratio`, `Linear CKA`, `RidgeCV`, `Linear Probing` 3 & 4 nhóm), bảng thử nghiệm Nhánh A & Nhánh B (chỉ giữ kết quả Test), bảng so sánh 3 mô hình trên 98 trận Test, nhận xét khách quan và 4 hạn chế của Gap-Fill.
   * Chuyển đổi sang [`BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.docx`](../04_architecture_and_eval/03_final_reports_and_reviews/BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.docx) bằng `pandoc`.
3. **Cập nhật lộ trình nghiên cứu:** Bổ sung Giai đoạn 8 vào [`RESEARCH_ROADMAP.md`](../00_onboarding/RESEARCH_ROADMAP.md).
