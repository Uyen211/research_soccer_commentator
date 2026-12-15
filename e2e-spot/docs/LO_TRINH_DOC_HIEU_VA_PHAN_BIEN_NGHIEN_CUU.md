# 🧭 LỘ TRÌNH ĐỌC HIỂU & PHẢN BIỆN NGHIÊN CỨU (SOCCERCOMMENTATOR — E2E-SPOT DVC)

> **Mục tiêu:** Làm chủ **cơ sở lý thuyết, bằng chứng thực nghiệm và chuỗi suy luận thiết kế** đằng sau việc thay thế đặc trưng **Baidu (`8576d @ 1.0 FPS`)** bằng **E2E-Spot (`736d @ 2.0833 FPS`)** cho bài toán **Dense Video Captioning (SoccerNet-Caption)**.
>
> **Nguyên tắc đọc hiểu:**
> 1. **Phân biệt 3 tầng tri thức:** *(a) Bằng chứng thực nghiệm* (số liệu đo được trước khi thiết kế) vs. *(b) Giả thuyết nghiên cứu* (phán đoán có cơ sở cần kiểm chứng) vs. *(c) Suy luận bổ sung* (diễn giải cơ chế sau khi có kết quả).
> 2. **Không hợp lý hóa ngược:** Giữ đúng dòng thời gian nhận thức — hiểu rõ *tại sao* tại thời điểm đó ta đặt giả thuyết X, và *tại sao* thực nghiệm sau đó lại xác nhận hay bác bỏ X.

---

## 🗺️ SƠ ĐỒ CHUỖI SUY LUẬN NGHIÊN CỨU (TỪ BẢN CHẤT ĐẾN KIẾN TRÚC)

```text
[1] Bản chất bài toán DVC (SoccerNet-Caption) & Baseline DeLTA Lab
        │  (Nhãn thưa ~60s/câu gắn theo lời BLV; 62.69% nhãn "" là bóng sống)
        ▼
[2] Lý thuyết 2 Paper gốc + Trích xuất chuẩn + THỰC NGHIỆM GIẢI PHẪU (NB07 v2 & NB08 v2)
        │  (Đo thực nghiệm trực tiếp: Eff Ratio, CKA, R(tau), Delta(t), Linear Probing, Context Sweep)
        ▼
[3] CẦU NỐI TƯ DUY (06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md)
        │  • Tại sao DeLTA Lab thiết kế (30s, Linear, Q-Former, Classifying, Unfrozen GPT-2) lại HỢP với Baidu?
        │  • Từ khác biệt thực nghiệm NB07/NB08 của E2E-Spot, tại sao kiến trúc đó KHÔNG CÒN HỢP nguyên xi?
        ▼
[4] Hình thành Giả thuyết & Thiết kế Ma trận Thực nghiệm So sánh (NB00, NB09, NB10)
        │  (Thanh lọc phương án có bằng chứng; thử nghiệm độc lập Nhánh A & Nhánh B + ghép chéo 3x3)
        ▼
[5] Đánh giá Bản Train Chính thức 50 Epochs (NB11 — final-full-50ep)
        │  (Chẩn đoán ReduceLROnPlateau, bẫy NMS F1@30s, lan truyền lỗi Nhánh A -> C2)
        ▼
[6] Mở rộng Bài toán: Điền Khoảng Trống Bình Luận Zero-Retrain (NB12 — Gap-Fill Baseline V1)
```

---

## 📚 LỘ TRÌNH 6 PHẦN CHI TIẾT

| Phần | Chủ đề trọng tâm | Câu hỏi nghiên cứu cần trả lời | Tài liệu cốt lõi |
| :---: | :--- | :--- | :--- |
| **Phần 1** | **Bản chất Bài toán & Baseline DeLTA Lab** | Dữ liệu `SoccerNet-Caption` khác gì `SoccerNet-v2`? Vì sao `62.69%` nhãn `""` là sống còn? DeLTA Lab vận hành ra sao? | [`GIAI_MA_NHAN...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md), [`GIAI_PHAU_DELTALAB_GOC...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md), [`deltalab/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/README.md) |
| **Phần 2** | **Baidu vs. E2E-Spot: Từ Lý thuyết Paper đến Thực nghiệm Giải phẫu (NB07 & NB08)** | Hai feature khác nhau thế nào về cách tạo? Thực nghiệm NB07 v2 & NB08 v2 chứng minh điều gì về mật độ thông tin, hình học (CKA), động lực học thời gian và năng lực tách hành động? | [`02_so_sanh_2_paper...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/02_so_sanh_2_paper_baidu_vs_e2espot.md), [`01_ke_hoach_trich_xuat...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/01_ke_hoach_trich_xuat_e2espot.md), [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md) |
| **Phần 3** | **Cầu nối Tư duy: Vì sao DeLTA Lab hợp Baidu & Phải đổi gì cho E2E-Spot?** | Từ kết quả NB07/NB08 + bản chất DVC, vì sao từng khối của DeLTA Lab phù hợp với Baidu? Từ đó hình thành giả thuyết kiến trúc nào cho E2E-Spot (kèm bài học `v3–v6`)? | [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md), [`LUONG_SUY_LUAN...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md), [`TONG_QUAN_..._V3_V4_V5_V6.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) |
| **Phần 4** | **Thiết kế Thực nghiệm So sánh & Chốt Kiến trúc (`NB00`, `NB09`, `NB10`)** | Tại sao thiết kế 26 models + ghép chéo `3×3`? Cơ sở toán học của `A3_k9`, `Adapter V2`, `Q-Former + P3 ITC`, `C1` vs `C2`, `Beam D2`? Vì sao `T=30s, M=16` thắng `20s`, và vì sao `2B3` bị loại? | [`KE_HOACH_THUC_NGHIEM...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md), [`KET_LUAN_THUC_NGHIEM...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md), [`2026-12-12_chuyen_luu_tru...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-12-12_chuyen_luu_tru_github_va_toi_uu_spotting_nb09_nb10.md) |
| **Phần 5** | **Phân tích Bản Chính thức `50 Epochs` (`NB11`)** | Vì sao kết quả `50ep` thấp hơn `step1/step3`? Chẩn đoán `ReduceLROnPlateau`, bẫy NMS `F1@30s`, lan truyền lỗi sang `C2`, và mức độ giải quyết Mode Collapse. | [`NHAN_XET_FULL_DVC_E2E_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/NHAN_XET_FULL_DVC_E2E_V1.md), [`2026-12-13_14_chot_mo_hinh...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-12-13_14_chot_mo_hinh_va_lap_ke_hoach_train_full_50ep.md) |
| **Phần 6** | **Mở rộng: Gap-Fill Baseline V1 & Video Demo (`NB12`)** | Tại sao có khoảng lặng `> 60s`? Cơ chế **Pause-Aware (padding 2 phía `2.14s`)** giải quyết thế nào mà không cần train lại? | [`BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/research/nghien_cuu_dien_khoang_trong_captioning/BAO_CAO_PHAN_TICH_SO_SANH_DIEN_KHOANG_TRONG.md), [`PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/PIPELINE_BASELINE_DIEN_KHOANG_TRONG_V1.md), [`2026-12-14_phan_tich_final_full...md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/04_activity_logs/2026-12-14_phan_tich_final_full_va_pipeline_gap_fill_baseline.md) |
