# 📚 Tài Liệu Kỹ Thuật Phân Hệ E2E-Spot (`e2e-spot/docs`)

Thư mục này được sắp xếp thành 3 nhóm theo mức độ tin cậy và vai trò trong nghiên cứu:

---

## 1. [`01_feature_analysis/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis) — Phân Tích Đặc Trưng Chuẩn Hóa & Bằng Chứng Gốc
Đây là nhóm tài liệu **tin cậy cao**, dựa trên bộ E2E-Spot đã trích xuất chuẩn 100% theo paper ECCV 2022 (`2207.10213v1`) và đối chiếu trực tiếp với Baidu (`2106.14447v1`):
* [`E2E_SPOT_FEATURE_EXTRACTION_PLAN.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/E2E_SPOT_FEATURE_EXTRACTION_PLAN.md): Kế hoạch trích xuất chuẩn tác giả (GSM tại `conv1`, `415/415` tensors, `stride=12`, overlap 50%, Zero-Disk).
* [`KE_HOACH_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/KE_HOACH_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md): Kế hoạch giải phẫu định lượng 400 sự kiện phân tầng.
* [`BAO_CAO_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/BAO_CAO_GIAI_PHAU_FEATURE_E2ESPOT_VS_BAIDU.md): Báo cáo giải phẫu định lượng đầy đủ (Effective Rank, CKA, PBR, Linear Probing, Khảo sát Temporal Window & Đối chiếu Paper gốc 2106 / 2207).
* [`KE_HOACH_KHAO_SAT_TEMPORAL_WINDOW_E2E_VS_BAIDU.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/KE_HOACH_KHAO_SAT_TEMPORAL_WINDOW_E2E_VS_BAIDU.md): Kế hoạch khảo sát cửa sổ thời gian tối ưu cho Captioning.
* *(Tham khảo cũ trước khi trích lại feature)*: `PHAN_TICH_SO_SANH_BAIDU_VS_E2ESPOT_FEATURES.md`, `so sanh baidu vs e2e.md`.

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
* [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md): Đối chiếu mã nguồn gốc DeLTA Lab với E2E-Spot chuẩn (không code), kẻ bảng chi tiết các phương án đang phân vân ở Nhánh A (Spotting) và Nhánh B (Captioning) kèm lý do đề xuất.
* [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md): Phân loại các điểm phân vân thành Loại 1 (Val/Triển khai) và Loại 2 (Chứng minh trước pipeline cuối), thiết kế kế hoạch thực nghiệm có kiểm tra tương tác chéo giữa các phương án.
