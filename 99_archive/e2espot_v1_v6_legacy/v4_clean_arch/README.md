# ⚠️ LEGACY `v4`: CLEAN ARCHITECTURE (MAX_POOL1D + MODE COLLAPSE 96.7%)

> [!CAUTION]
> **Thử nghiệm thất bại — Không tái sử dụng.**

## 🐛 Các lỗi nghiêm trọng trong thư mục này
1. **Bùng nổ Spotting (`152` events/trận):** Dùng `torch.nn.functional.max_pool1d` thay cho **Class-wise Greedy NMS**, tạo ra quá nhiều đỉnh nhiễu liên tiếp.
2. **Mode Collapse `96.7%`:** Mở khóa full `GPT-2 Base` với Greedy Decoding (`top_k=1`) trên feature chưa được căn chỉnh $\implies$ mô hình chỉ lặp đi lặp lại **2 câu khuôn mẫu** về còi và thay người.
3. **Lỗi Feature đầu vào:** Dùng bộ feature E2E-Spot cũ trích xuất sai (`conv2` rớt 40.7% trọng số, `FPS = 2.0` trôi 108s cuối hiệp).

## 📄 Tài liệu phân tích lỗi chi tiết
* [Báo cáo tổng quan thất bại v3–v6 (Mục II.2: Version 4)](../error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md)
* [Tổng hợp lỗi v3–v4 và bài học kinh nghiệm](../error_reports/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md)
* [Lưu trữ phân tích đặc trưng cũ (trước khi trích lại chuẩn)](./07_luu_tru_phan_tich_cu_v4.md)
