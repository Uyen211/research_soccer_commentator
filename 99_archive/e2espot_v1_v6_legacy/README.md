# ⚠️ LƯU TRỮ THỬ NGHIỆM LỖI `E2E-SPOT v1 – v6` (KHÔNG TÁI SỬ DỤNG)

> [!WARNING]
> Toàn bộ mã nguồn, notebook và kết quả trong thư mục này đều chạy trên **bộ đặc trưng E2E-Spot cũ trích xuất sai** và tồn tại các **lỗi code/logic nghiêm trọng**. Không dùng kết quả ở đây để đánh giá năng lực của E2E-Spot chuẩn hiện tại.

## 📋 Bảng Tóm Tắt Lỗi Theo Từng Phiên Bản

| Thư mục | Lỗi Đặc trưng Đầu vào | Lỗi Code & Logic Cốt lõi | Báo cáo Chi tiết |
| :--- | :--- | :--- | :--- |
| [`v1_v2_early_feature_and_latency/`](./v1_v2_early_feature_and_latency/README.md) | `conv2` (mất 40.7% trọng số), `FPS=2.0` (trôi `108s`), non-overlap `100f` | Thống kê V1 lỗi (PCA cắt trần `100` chiều, không có True BG, không Match-demeaning) | [Lưu trữ v4](./v4_clean_arch/07_luu_tru_phan_tich_cu_v4.md) · [Kế hoạch trích xuất chuẩn](../../00_docs/03_feature_analysis/02_experiment_and_code_plans/01_ke_hoach_trich_xuat_e2espot.md) |
| [`v3_lora_grid/`](./v3_lora_grid/README.md) | Nt (`conv2`, `FPS=2.0`) | **Silent Label Drop:** `"y-card"`, `"soccer-ball"` không khớp `"yellow card"`, `"goal"` $\implies$ mất `>80%` mẫu dương | [Tổng quan thất bại v3–v6](./error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) · [Tổng hợp lỗi v3–v4](./error_reports/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md) |
| [`v4_clean_arch/`](./v4_clean_arch/README.md) | Nt (`conv2`, `FPS=2.0`) | Dùng `max_pool1d` gây bùng nổ **`152` events/trận** + **Mode Collapse `96.7%`** (chỉ lặp 2 câu) | [Tổng quan thất bại v3–v6](./error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) · [Tổng hợp lỗi v3–v4](./error_reports/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md) |
| [`v5_two_stage/`](./v5_two_stage/README.md) | Nt (`conv2`, `FPS=2.0`) | Xóa sạch `62.69%` nhãn `""` (bóng sống); Q-Former 30s gây **"vách đá NMS"** (Recall rơi 53 lần ở $\tau=0.50$) + Mode Collapse `76.8%` | [Tổng quan thất bại v3–v6](./error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) · [Giải mã nhãn SoccerNet](../../00_docs/01_problem_and_eda/label_decoding/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md) |
| [`v6_channel_resampler/`](./v6_channel_resampler/README.md) | Nt (`conv2`, `FPS=2.0`) | Single-frame gây **Vocabulary Collapse** (`Distinct-2 = 1.46%`) và tính CIDEr bằng công thức **TF-IDF `* 10.0` tự chế** (`1.037` ảo giác) | [Tổng quan thất bại v3–v6](./error_reports/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) |
