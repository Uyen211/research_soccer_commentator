# ⚠️ LEGACY `v3`: LORA + GPT-2 MEDIUM (SILENT LABEL DROP)

> [!CAUTION]
> **Thử nghiệm thất bại — Không tái sử dụng.**

## 🐛 Các lỗi nghiêm trọng trong thư mục này
1. **Lỗi Silent Label Drop (`EVENT_DICT` sai tên nhãn):**
   * File `Labels-caption.json` dùng nhãn viết thường dạng rút gọn (`"y-card"`, `"r-card"`, `"soccer-ball"`), nhưng code v3 ánh xạ theo `"yellow card"`, `"red card"`, `"goal"` $\implies$ bỏ qua âm thầm **`>80%` mẫu dương** khi tạo dữ liệu huấn luyện.
2. **Lỗi Feature đầu vào:** Dùng bộ feature E2E-Spot cũ trích xuất sai (`conv2` rớt 40.7% trọng số, `FPS = 2.0` trôi 108s cuối hiệp).

## 📄 Tài liệu phân tích lỗi chi tiết
* [Báo cáo tổng quan thất bại v3–v6 (Mục II.1: Version 3)](../error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md)
* [Tổng hợp lỗi v3–v4 và bài học kinh nghiệm](../error_reports/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md)
