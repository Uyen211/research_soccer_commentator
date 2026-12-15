# ⚠️ LEGACY `v5`: TWO-STAGE FROM SCRATCH (XÓA NHÃN `""` + VÁCH ĐÁ NMS)

> [!CAUTION]
> **Thử nghiệm thất bại — Không tái sử dụng.**

## 🐛 Các lỗi nghiêm trọng trong thư mục này
1. **Xóa nhầm `62.69%` dữ liệu bóng sống:** Loại bỏ toàn bộ các câu có nhãn rỗng `""` trong `Labels-caption.json` vì tưởng là "bóng chết vô nghĩa", khiến mô hình mất hơn `23,128` câu mô tả các pha sút, chuyền, cứu thua.
2. **"Vách đá NMS" (`Recall` sập 53 lần ở $\tau = 0.50$):** Q-Former cửa sổ `30s` làm mờ xung sự kiện dẫn tới phân phối xác suất dẹt, cộng thêm dùng sai ngưỡng NMS.
3. **Mode Collapse `76.8%`:** `Bleu-4` rớt xuống `2.97%` dù đã bật Beam Search `k=3` và `repetition_penalty`.
4. **Lỗi Feature đầu vào:** Dùng bộ feature E2E-Spot cũ trích xuất sai (`conv2` rớt 40.7% trọng số, `FPS = 2.0` trôi 108s cuối hiệp).

## 📄 Tài liệu phân tích lỗi chi tiết
* [Báo cáo tổng quan thất bại v3–v6 (Mục II.3: Version 5)](../error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md)
* [Báo cáo giải mã bản chất nhãn `""` và DeLTA Lab gốc](../../../00_docs/01_problem_and_eda/label_decoding/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md)
