# ⚠️ LEGACY `v6`: SINGLE-FRAME CHANNEL RESAMPLER (VOCAB COLLAPSE + FAKE CIDEr)

> [!CAUTION]
> **Thử nghiệm thất bại — Không tái sử dụng.**

## 🐛 Các lỗi nghiêm trọng trong thư mục này
1. **Vocabulary Collapse (`Distinct-2 = 1.46%`, `Bleu-4 = 2.86%`):** Chỉ lấy **1 frame đơn lẻ** ($f_{t^*}$) bỏ hoàn toàn ngữ cảnh chuỗi thời gian $\implies$ thiếu thông tin diễn biến trước/sau pha bóng nên câu bị lặp khuôn mẫu chuyền bóng.
2. **Ảo giác điểm `CIDEr = 1.037`:** Không dùng bộ chấm chuẩn `NLGEval` / `pycocoevalcap` mà tự viết công thức TF-IDF `* 10.0`, tạo ra con số cao giả tạo không thể so sánh với benchmark SoccerNet.
3. **Lỗi Feature đầu vào:** Dùng bộ feature E2E-Spot cũ trích xuất sai (`conv2` rớt 40.7% trọng số, `FPS = 2.0` trôi 108s cuối hiệp).

## 📄 Tài liệu phân tích lỗi chi tiết
* [Báo cáo tổng quan thất bại v3–v6 (Mục II.4: Version 6)](../error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md)
