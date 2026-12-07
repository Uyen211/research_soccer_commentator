# 🧭 HƯỚNG DẪN ĐỌC & TÌM HIỂU DỰ ÁN (DÀNH CHO NGƯỜI MỚI)
## SoccerCommentator — Đặc biệt tập trung vào phân hệ E2E-Spot

Tài liệu này giúp một người mới hoàn toàn nắm bắt nhanh bản chất bài toán, cấu trúc thư mục và **thứ tự đọc tài liệu chuẩn xác nhất** để hiểu đúng dự án — tránh bị lạc vào các thử nghiệm cũ hoặc hiểu nhầm nguyên nhân thất bại trước đây.

---

## 🗺️ Sơ Đồ Tổng Quan Các Thư Mục Trong Dự Án

```text
SoccerCommentator/
├── README.md                      # Tổng quan toàn bộ 5 phân hệ của dự án
├── HUONG_DAN_DOC_DU_AN.md         # File này — Lộ trình đọc cho người mới
├── model-nghien-cuu/              # Kho bài báo gốc (PDF/Markdown), phân tích dữ liệu (EDA)
├── Temporally_Aware_Pooling/      # Baseline CVPR 2023 (NetVLAD++ + LSTM)
├── deltalab/                      # Baseline mạnh nhất: Quán quân SoccerNet 2024 (Baidu + Q-Former + GPT-2)
├── benchmark_comparison/          # Đối chiếu chéo kết quả 98 trận Test giữa Baseline & DeLTA Lab
└── e2e-spot/                      # ⭐ TRỌNG TÂM HIỆN TẠI: Thay thế Baidu bằng E2E-Spot thời gian thực
    ├── docs/
    │   ├── README.md                  # Mục lục phân loại tài liệu E2E-Spot
    │   ├── 01_feature_analysis/       # Trích xuất chuẩn, Giải phẫu Feature & Temporal Window
    │   ├── 02_deltalab_baseline/      # Giải mã nhãn SoccerNet-Caption & code gốc DeLTA Lab
    │   ├── 03_captioning_architecture/# ⭐ Thiết kế kiến trúc logic Captioning mới nhất cho E2E-Spot
    │   ├── 04_activity_logs/          # Nhật ký làm việc, rà soát lỗi & tiến độ thực nghiệm
    │   └── archive_v3_v6/             # Lưu trữ thử nghiệm cũ (chỉ tham khảo hạn chế)
    ├── notebooks/                     # Các Jupyter Notebook thực nghiệm (trích xuất, phân tích...)
    ├── scripts/                       # Script Python tự động sinh & kiểm tra cú pháp Notebook
    ├── spot/                          # Mã nguồn kiến trúc gốc E2E-Spot (RegNet-Y + GSM + Bi-GRU)
    └── result_comparison/             # Kết quả định lượng (Autopsy, Optimal Context Window...)
```

---

## 📚 LỘ TRÌNH ĐỌC 5 CHẶNG (TỪ TỔNG QUAN ĐẾN CHUYÊN SÂU)

### Chặng 1: Nắm bức tranh toàn cảnh (10 phút)
Bắt đầu từ tài liệu gốc của repo để hiểu dự án giải quyết bài toán gì (**Action Spotting** + **Dense Video Captioning** trên bộ dữ liệu bóng đá **SoccerNet-Caption**) và vai trò của từng phân hệ:
1. Đọc [`README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/README.md) ở thư mục gốc.
2. Đọc [`e2e-spot/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/README.md) và [`e2e-spot/docs/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/README.md) để nắm cấu trúc riêng của phân hệ E2E-Spot.

---

### Chặng 2: Hiểu 2 bài báo gốc & Baseline DeLTA Lab (30 phút)
Trước khi xem code cải tiến, cần hiểu **Baidu feature** và **E2E-Spot feature** được tạo ra như thế nào ở cấp độ bài báo khoa học, đồng thời hiểu cách DeLTA Lab (Quán quân 2024) giải bài toán:
1. **Bài báo gốc Baidu (`2106.14447v1`):** [`2106.14447v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2106.14447v1.md)  
   * *Điểm cần nắm:* Baidu (8.576 chiều, 1 FPS) thực chất là ghép nối 5 mô hình nhận diện hành động thị giác cỡ lớn (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`) tiền huấn luyện trên Kinetics-400/IG-65M/OmniSource và tinh chỉnh trên clip 5 giây.
2. **Bài báo gốc E2E-Spot (`2207.10213v1`):** [`2207.10213v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2207.10213v1.md)  
   * *Điểm cần nắm:* E2E-Spot (`RegNet-Y 200MF + GSM + 1-layer Bi-GRU`, chỉ ~4,5M tham số) bỏ hoàn toàn gộp thời gian để định vị chính xác từng khung hình.
3. **Hiểu Baseline DeLTA Lab & Nhãn SoccerNet-Caption:**
   * [`deltalab/README.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/README.md) — Kiến trúc Q-Former + GPT-2 và 12 chỉ số đánh giá.
   * [`GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md) — Giải thích vì sao 62,69% nhãn rỗng `""` là **bóng sống** (không được phép xóa!) và cơ chế Class-wise NMS.
   * [`GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/02_deltalab_baseline/GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md) — Chi tiết mã nguồn gốc [`main.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/main.py), [`model_gpt.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/model_gpt.py), [`netvlad.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/netvlad.py) và [`gpt.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/deltalab/soccernet-caption-deltalab/gpt.py).

---

### Chặng 3: Đi sâu vào E2E-Spot — Trích xuất chuẩn, Giải phẫu V2 & Đối chiếu Kiến trúc (30 phút)
Đây là phần chứng minh **chất lượng thực sự** của đặc trưng E2E-Spot sau khi đã khắc phục toàn bộ lỗi trích xuất cũ và sửa toàn bộ phương pháp thống kê (V2):
1. **Quy trình trích xuất chuẩn tác giả & Zero-Disk trên Kaggle:**  
   Đọc [`01_ke_hoach_trich_xuat_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/01_ke_hoach_trich_xuat_e2espot.md) (và xem [`E2E_Spot_Feature_Extractor_Kaggle.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/E2E_Spot_Feature_Extractor_Kaggle.ipynb)).  
   * *Điểm sống còn:* Gắn GSM đúng tại `conv1` (khớp `415/415` tensors), giữ tần số thực tế **`25/12 ≈ 2.0833 FPS`** (`stride = 12`), và dùng cửa sổ trượt gối đầu 50%.
2. **So sánh lý thuyết 2 bài báo gốc (`2106.14447v1` vs `2207.10213v1`):**  
   Đọc [`02_so_sanh_2_paper_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/02_so_sanh_2_paper_baidu_vs_e2espot.md).
3. **Giải phẫu định lượng & Khảo sát cửa sổ thời gian tối ưu (V2 — Notebook 07 & 08):**  
   Đọc [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md) (kế hoạch chi tiết tại [`03_ke_hoach_giai_phau_feature_nb07.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/03_ke_hoach_giai_phau_feature_nb07.md) và [`04_ke_hoach_cua_so_thoi_gian_nb08.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/04_ke_hoach_cua_so_thoi_gian_nb08.md); số liệu gốc tại [`feature_autopsy_full_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/feature_autopsy_results_v2/feature_autopsy_full_report.json) và [`optimal_temporal_window_report.json`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/result_comparison/optimal_context_window_results_v2/optimal_temporal_window_report.json)).  
   * *Điểm cần nắm:* Trên Full-Rank Pool (`N=14,060`), E2E-Spot có mật độ thông tin hữu hiệu gấp **4 lần** Baidu (`Eff Ratio = 58.59%` vs `14.65%`), thắng Baidu trên cả 4 bài Linear Probing (`3-Action Macro-F1 = 0.6336` / `±1.5s Pool`: `0.6522` vs `0.5053` / `0.5246`), nhưng khác cấu trúc hình học (`CKA = 0.3510`, `high_impact = 0.2936`). Cửa sổ tối ưu cho E2E-Spot là **`T* = 20s` (`43 frames`, `[-10s, +10s]`)** đạt đỉnh `Context Probing Macro-F1 = 0.7363` (so với `0.7022` ở `30s`) và giữ `96.42%` `Match-Demeaned Self-CKA`.
4. **Đối chiếu từng thành phần kiến trúc DeLTA Lab (Baidu) vs Đổi mới cho E2E-Spot:**  
   Đọc [`06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/06_doi_chieu_kien_truc_deltalab_baidu_vs_e2espot.md) — giải thích chi tiết *vì sao* bản chất của Baidu hợp với kiến trúc gốc DeLTA Lab, và *vì sao* bản chất của E2E-Spot buộc phải sửa `framerate` (`2.0833`), cửa sổ (`20s`), Adapter phi tuyến, Q-Former căn chỉnh ngữ nghĩa, nhánh Spotting và warmup 2 pha cho GPT-2. *(Tài liệu cũ trước khi trích lại feature được lưu tại [`07_luu_tru_phan_tich_cu_v4.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/01_feature_analysis/07_luu_tru_phan_tich_cu_v4.md)).*

---

### Chặng 4: Đọc Luồng Suy Luận & Kế Hoạch Thực Nghiệm Kiến Trúc Captioning (20 phút)
Sau khi hiểu hết dữ liệu và bài toán, đây là **2 tài liệu trọng tâm hiện tại** trình bày các phương án kiến trúc đang cân nhắc và kế hoạch thực nghiệm để chứng minh trước khi chốt mô hình:
* Đọc [`LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/LUONG_SUY_LUAN_VA_THU_NGHIEM_KIEN_TRUC_E2ESPOT.md) — Kẻ bảng đối chiếu mã nguồn gốc DeLTA Lab với E2E-Spot, liệt kê toàn bộ các phương án đang phân vân ở Nhánh A & Nhánh B kèm lý do đề xuất.
* Đọc [`KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_THUC_NGHIEM_CHUNG_MINH_KIEN_TRUC_E2ESPOT.md) — Phân loại thí nghiệm **Loại 1** (chứng minh khi triển khai trên Val) vs. **Loại 2** (chứng minh trước khi train pipeline cuối) kèm ma trận kiểm tra tương tác chéo giữa các phương án.

---

### Chặng 5: Thư mục lưu trữ cũ (`archive_v3_v6/`) — Đọc có chọn lọc
> [!WARNING]
> Toàn bộ các phiên bản **v3 đến v6** trong [`e2e-spot/docs/archive_v3_v6/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6) được thực nghiệm trên **bộ E2E-Spot feature cũ bị trích xuất sai** (rớt 40,7% trọng số do gắn nhầm `conv2`, lệch 108 giây cuối hiệp do làm tròn `FPS = 2.0`).

* Chỉ nên đọc lướt [`TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md) để rút kinh nghiệm về kỹ thuật lập trình (lỗi ánh xạ nhãn, lỗi `max_pool1d` vs Greedy NMS, lỗi đo CIDEr không chuẩn), **tuyệt đối không dùng điểm số của v3–v6 để đánh giá năng lực của bộ E2E-Spot chuẩn hiện tại**.
