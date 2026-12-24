# ⚽ Nghiên Cứu & Phát Triển Hệ Thống Bình Luận Bóng Đá Tự Động (SoccerCommentator)

> **Nghiên cứu Bài toán Dense Video Captioning cho Phát thanh Bóng đá (SoccerNet-Caption)** — Thay thế đặc trưng video nặng `Baidu (8,576-d)` bằng đặc trưng hành động gọn nhẹ **`E2E-Spot (736-d @ 25/12 FPS)`** hướng tới bình luận thời gian thực.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-SoccerNet--Caption-green.svg)](https://www.soccer-net.org/)
[![Hardware](https://img.shields.io/badge/Kaggle-2x%20Tesla%20T4-orange.svg)](#7-hướng-dẫn-thực-thi-mã-nguồn-quick-start-guide)
[![Models Storage](https://img.shields.io/badge/Models%20%26%20Results-SoccerNet--DeLTA--E2ESpot--Models-purple.svg)](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](https://opensource.org/licenses/MIT)

---

## 📌 1. Tổng Quan Đề Tài & Câu Hỏi Nghiên Cứu

* **Kho lưu trữ chính (Repository hiện tại):** [`https://github.com/Uyen211/research_soccer_commentator`](https://github.com/Uyen211/research_soccer_commentator) — Lưu trữ toàn bộ **tài liệu khảo cứu, tiến trình nghiên cứu, nhật ký thực nghiệm, mã nguồn xử lý đặc trưng và notebooks huấn luyện/đánh giá**.
* **Kho lưu trữ phụ trợ (Trọng số & Kết quả nặng):** [`https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models`](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models) — Được tách riêng (gắn tại `03_experiments_and_results/05_models_and_dvc_evals/`) để lưu các tệp kết quả JSON/CSV và toàn bộ checkpoint nhị phân nặng (`.pth.tar`, `.pt`, `.pth`, gói `.zip`, video `.mp4` qua GitHub Releases), giữ cho kho nghiên cứu chính luôn gọn nhẹ.
* **Bối cảnh & Động lực:**
  Trên bộ dữ liệu **SoccerNet-Caption** (`471` trận đấu: `281` Train / `92` Valid / `98` Test với `7,826` câu bình luận chuẩn), mô hình vô địch **DeLTA Lab** (SoccerNet 2024) sử dụng đặc trưng **Baidu (`8,576` chiều)** ghép từ `5` mạng video lớn (`TPN`, `GTA`, `VTN`, `irCSN`, `I3D-Slow`), đòi hỏi dung lượng lưu trữ lớn và độ trễ trích xuất cao nên khó triển khai trực tiếp ở tốc độ thời gian thực. Trong khi đó, bộ trích xuất hành động **E2E-Spot** (`RegNet-Y 200MF + GSM + Bi-GRU 1 tầng`) chỉ xuất vector **`736` chiều tại tần số `25/12 FPS` (`~2.0833 Hz`)**, giảm **`91.4%`** dung lượng nhưng có đặc tính hình học và động lực học thời gian hoàn toàn khác biệt.
* **Câu hỏi Nghiên cứu Cốt lõi:**
  > 💡 *"Liệu khi thay thế hoàn toàn đặc trưng Baidu (8,576 chiều) bằng đặc trưng gọn nhẹ E2E-Spot (736 chiều), đồng thời tái thiết kế kiến trúc phát hiện sự kiện và sinh câu cho phù hợp với tín hiệu 0.48 giây, hệ thống có đạt được chất lượng bình luận ngang bằng hoặc vượt mốc vô địch DeLTA Lab trong khi chạy nhanh hơn thời gian thực trên GPU phổ thông hay không?"*

---

## 🏆 2. Các Điểm Nổi Bật Của Dự Án (Key Highlights)

1. **Chuẩn Hóa Trích Xuất & Giải Phẫu Định Lượng Đặc Trưng (`E2E-Spot 736-d` vs. `Baidu 8,576-d`):** Chứng minh đặc trưng E2E-Spot có mật độ thông tin hữu hiệu (**Effective Rank Ratio**) gấp **`4×`** Baidu (`58.59%` vs. `14.65%`) và vượt Baidu khi phân loại `3` nhóm hành động sân cỏ (`+12.8%` Macro-F1) lẫn `4` nhóm có bình luận bối cảnh ngoài sân (`+7.6%`). Đồng thời chỉ ra nút thắt thực sự nằm ở sự lệch hình học sang không gian ngôn ngữ (`Linear CKA = 0.3510`, trong khi `RidgeCV Cosine = 0.8576`).
2. **Thiết Kế Kiến Trúc Hai Nhánh Tách Biệt Cho Tín Hiệu `0.48s` (Full DVC V2):**
   * **Nhánh A — Phát hiện sự kiện (Action Spotting):** Thay thế `Q-Former 30s` của DeLTA Lab gốc (vốn làm mờ đỉnh sự kiện) bằng **mạng tích chập 1D trượt cục bộ `9` khung hình (`~4.3s`)**, kết hợp hàm mất mát **Weighted Cross-Entropy**, bán kính gán nhãn mở rộng `±0.48s` (`3` khung hình liên tiếp), hậu xử lý **NMS `30s` + lọc còi `25s` đầu Hiệp 1 + lọc độ tự tin từng lớp**.
   * **Nhánh B — Sinh lời bình sự kiện (Event Captioning):** Thay phép chiếu tuyến tính bằng **Adapter phi tuyến (Linear + GELU có nhánh cộng thẳng)** kèm **Mã hóa thời gian thực tương đối (`[-15s, +15s]`)**, **tiền huấn luyện đối chiếu tương đồng video–văn bản (`Contrastive Learning`)** trước khi nối **`Q-Former` (`16` queries, `4` layers)** vào **`GPT-2`** với **Prompt tên sự kiện có Dropout**, loại bỏ triệt để tình trạng sập lặp câu (`Mode Collapse`).
3. **Mở Rộng Lấp Khoảng Trống Bình Luận (`Silence Gap-Filling`):** Tái sử dụng trực tiếp mô hình Nhánh B với prompt trung tính `":"` để tự động chèn mô tả bóng lăn vào các khoảng lặng dài hơn `4.5s`, kèm bộ lọc khử trùng lặp ngữ nghĩa `300s`.
4. **Hiệu Năng Real-Time Trên `1` GPU Tesla T4:** Toàn bộ quy trình End-to-End (Nhánh A + Nhánh B + Gap-Fill) xử lý trọn vẹn `1` trận đấu `95.7` phút chỉ trong **`3.45` phút** (**`27.8×` thời gian thực**).

---

## 🔄 3. Kiến Trúc Hệ Thống Đề Xuất (Full DVC V2)

Dưới đây là sơ đồ luồng xử lý tổng thể của hệ thống **Full DVC V2** từ video trận đấu đầu vào đến dòng thời gian bình luận hoàn chỉnh:

![Kiến trúc hệ thống Full DVC V2](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/full_dvc_v2_architecture.png)

* **Nguyên lý vận hành:** Video hai hiệp đấu (`25/12 FPS`) đi qua xương sống đóng băng **E2E-Spot** tạo thành chuỗi `T × 736-d` $\rightarrow$ **Nhánh A** quét cửa sổ trượt `9` khung hình (`~4.3s`) qua chiếu tuyến tính `736→256`, khối tích chập 1D (`k=9`) và bộ phân loại `14` lớp (`13` lớp theo chuẩn SoccerNet SDK + `1` lớp nền), rồi qua lọc đỉnh `NMS` để xuất các mốc `{t_i, label_i}` $\rightarrow$ **Nhánh B** cắt đoạn `30s` (`62` khung hình) quanh mỗi mốc `t_i`, đưa qua Adapter phi tuyến + Q-Former (`16` queries) và `GPT-2` để sinh câu bình luận sự kiện chính $\rightarrow$ **Silence Gap-Filling** xử lý các khoảng lặng `> 4.5s` còn lại.
* 📖 *Đối chiếu trực tiếp với kiến trúc gốc của DeLTA Lab:* [`deltalab_original_architecture.png`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/deltalab_original_architecture.png) và bảng so sánh chi tiết từng lớp tại [`SO_SANH_KIEN_TRUC_DELTALAB_GOC_VA_FULL_DVC_V2.md`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/SO_SANH_KIEN_TRUC_DELTALAB_GOC_VA_FULL_DVC_V2.md).

---

## 🗺️ 4. Cấu Trúc Thư Mục Dự Án & Liên Kết Tài Liệu Quan Trọng

Hệ thống thư mục được đánh số tuần tự `00 → 99`, phân tách rõ ràng giữa tài liệu nghiên cứu (`00_docs/`), mô hình đối chứng (`01_baselines/`), phân hệ đề xuất (`02_e2e_spot_dvc/`), kết quả thực nghiệm (`03_experiments_and_results/`) và lưu trữ lịch sử (`99_archive/`):

```text
SoccerCommentator/
│
├── 📄 README.md                                  # [HIỆN TẠI] Trang chủ tổng quan & Bản đồ dự án
├── 📄 .gitignore                                 # Chặn tệp nặng (.pth, .pt, .pth.tar, .zip, dataset thô)
│
├── 📚 00_docs/                                   # TRUNG TÂM TÀI LIỆU, KHẢO CỨU & NHẬT KÝ TOÀN DỰ ÁN
│   ├── 📄 README.md                              # Mục lục toàn bộ hệ thống tài liệu
│   ├── 📁 00_onboarding/                         # TÀI LIỆU ĐỌC NHANH CHO NGƯỜI TIẾP QUẢN
│   │   ├── 📄 READING_GUIDE.md                   # Thứ tự đọc hiểu nhanh dự án
│   │   ├── 📄 RESEARCH_ROADMAP.md                # Dòng thời gian 8 giai đoạn & bằng chứng liên kết
│   │   ├── 📄 QA_TONG_HOP_DAC_TRUNG_VA_KIEN_TRUC_E2E_DVC.md # Hỏi đáp cốt lõi về đặc trưng & kiến trúc
│   │   └── 📄 KAGGLE_SOP.md                      # Cẩm nang chạy Kaggle 2× T4 (Zero-Disk /tmp/, mmap_mode='r')
│   ├── 📁 01_problem_and_eda/                    # PHÁT BIỂU BÀI TOÁN, EDA & GIẢI MÃ NHÃN
│   │   ├── 📁 label_decoding/
│   │   │   ├── 📄 GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md # Bản chất nhãn "" (62.69%) & quy ước 13/15 lớp
│   │   │   └── 📄 GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md # Giải phẫu code DeLTA Lab gốc
│   │   └── 📁 eda_notebooks/                     # Notebooks EDA SoccerNet-v2 & SoccerNet-Caption
│   ├── 📁 02_literature_review/                  # TỔNG HỢP 85+ BÀI BÁO KHOA HỌC (DVC, Spotting, Alignment, Memory, Gap-Fill)
│   ├── 📁 03_feature_analysis/                   # GIẢI PHẪU ĐẶC TRƯNG E2E-SPOT VS. BAIDU
│   │   └── 📁 03_reports_and_findings/
│   │       └── 📄 05_bao_cao_thuc_nghiem_v2_nb07_nb08.md # Báo cáo giải phẫu feature & cửa sổ thời gian
│   ├── 📁 04_architecture_and_eval/              # KẾ HOẠCH KIẾN TRÚC & BÁO CÁO ĐÁNH GIÁ
│   │   └── 📁 03_final_reports_and_reviews/
│   │       ├── 📄 BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md   # Báo cáo tổng kết cô đọng (~2 trang)
│   │       ├── 📄 BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.docx # Bản Word xuất từ Pandoc (kèm sơ đồ)
│   │       ├── 📄 KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md # Báo cáo chọn lọc 26 cấu hình Nhánh A/B
│   │       ├── 📄 BANG_TONG_HOP_KET_QUA_CAC_MO_HINH.md         # Bảng đối chiếu 3 pipeline chính & Latency
│   │       ├── 📄 DANH_GIA_CHI_TIET_FULL_DVC_V2_VA_GAP_FILL_V2.md # Kiểm toán toàn diện V2 & Gap-Fill V2
│   │       ├── 📄 SO_SANH_KIEN_TRUC_DELTALAB_GOC_VA_FULL_DVC_V2.md # Đối chiếu chi tiết từng lớp mạng
│   │       ├── 🖼️ deltalab_original_architecture.png          # Sơ đồ kiến trúc DeLTA Lab gốc
│   │       └── 🖼️ full_dvc_v2_architecture.png                # Sơ đồ kiến trúc Full DVC V2 đề xuất
│   └── 📁 05_activity_logs/                      # NHẬT KÝ TIẾN TRÌNH THEO NGÀY
│
├── 🏛️ 01_baselines/                              # MÃ NGUỒN BASELINE ĐỐI CHỨNG GỐC
│   ├── 📁 01_temporally_aware_pooling/           # Baseline CVPR 2023 (done-baseline.ipynb, NetVLAD++ + LSTM)
│   └── 📁 02_deltalab_baidu/                     # Baseline Quán quân 2024 (DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb)
│
├── ⚡ 02_e2e_spot_dvc/                           # PHÂN HỆ CHÍNH: E2E-SPOT DVC & GAP-FILL
│   ├── 📁 spot_backbone/                         # Mã nguồn trích xuất E2E-Spot (RegNet-Y 200MF + GSM + Bi-GRU)
│   ├── 📁 pretrained_weights/                    # Cấu hình backbone (trọng số .pt lưu trên Releases kho phụ)
│   ├── 📁 notebooks/                             # Notebooks thực nghiệm chuẩn qua 5 giai đoạn:
│   │   ├── 📁 01_feature_engineering/            # 00_extract_e2espot_features, 01_audit_labels, 02_autopsy, 03_context
│   │   ├── 📁 02_model_experiments/              # 00_b0, 01_branch_a_spotting (9 models), 02_branch_b_captioning (15 models)
│   │   ├── 📁 03_production_50ep/                # Huấn luyện dài hạn 50 epochs (chẩn đoán bước đệm)
│   │   ├── 📁 04_gap_fill_and_demo/              # Thử nghiệm Gap-Fill & Demo video đầu tiên
│   │   └── 📁 05_v2_clean_dvc/                   # 01_v2_full_dvc_clean_gapfill_demo.ipynb (Pipeline Full DVC V2 hoàn chỉnh)
│   └── 📁 scripts/                               # Scripts biên dịch notebook tương ứng & công cụ sync GitHub Releases
│
├── 📊 03_experiments_and_results/                # KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG
│   ├── 📁 01_eda/                                # Số liệu & biểu đồ EDA SoccerNet-v2 / Caption
│   ├── 📁 02_feature_autopsy_v2/                 # JSON/CSV/Plots giải phẫu đặc trưng E2E-Spot vs. Baidu
│   ├── 📁 03_optimal_context_window_v2/          # JSON/CSV/Plots khảo sát cửa sổ thời gian
│   ├── 📁 04_match_case_studies/                 # Đối chiếu từng câu trên trận Man Utd 1-1 Arsenal
│   └── 🔗 05_models_and_dvc_evals/               # Submodule trỏ tới kho phụ Uyen211/SoccerNet-DeLTA-E2ESpot-Models
│
└── 🗄️ 99_archive/                                # LƯU TRỮ LỊCH SỬ / BẢN NHÁP LỖI CŨ (CHỈ THAM KHẢO)
```

> [!NOTE]
> **Liên kết kho lưu trữ kết quả & tệp nặng phụ trợ:** Toàn bộ trọng số mô hình đã huấn luyện (`.pth.tar`, `.pt`, `.pth`), tệp submission dự đoán `98` trận Test (`.zip`), video demo (`demo_match_v2_filled.mp4`) và các JSON log chi tiết được lưu tại kho phụ **[`Uyen211/SoccerNet-DeLTA-E2ESpot-Models`](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models)** (gắn dưới dạng submodule tại `03_experiments_and_results/05_models_and_dvc_evals/`). Danh sách các bản phát hành chính gồm `v2-full-dvc`, `pretrained-e2espot-backbones`, `baseline-deltalab-baidu`, `baseline-temporally-aware-pooling`, cùng các đợt thử nghiệm `step0-b0-full` $\rightarrow$ `step3-cross-dvc`.

---

## 🔬 5. Tiến Trình Thực Nghiệm & Lựa Chọn Mô Hình

### 5.1. Giải Phẫu Đối Chứng Đặc Trưng (`E2E-Spot 736-d` vs. `Baidu 8,576-d`)
Thực nghiệm đối chứng thực hiện trên tập mẫu tách biệt hoàn toàn theo trận đấu (`255` sự kiện huấn luyện / `140` sự kiện kiểm thử và `14,060` khung hình ngẫu nhiên) tại [`05_bao_cao_thuc_nghiem_v2_nb07_nb08.md`](./00_docs/03_feature_analysis/03_reports_and_findings/05_bao_cao_thuc_nghiem_v2_nb07_nb08.md):

| Tiêu chí đối chiếu | Baidu (`8,576-d`) | E2E-Spot (`736-d`) | Ý nghĩa rút ra |
| :--- | :---: | :---: | :--- |
| **Mật độ thông tin (`Effective Rank Ratio`)** | `14.65%` | **`58.59%`** | Nhẹ hơn `91.4%`, mật độ thông tin hữu hiệu mỗi chiều gấp `4×`. |
| **Tương đồng cấu trúc sự kiện (`Linear CKA`)** | Tham chiếu | `0.3510` | Cách sắp xếp khoảng cách giữa các pha bóng lệch hình học so với Baidu. |
| **Khả năng tái dựng tuyến tính (`RidgeCV Cosine`)** | Tham chiếu | `0.8576` | Thông tin nền vẫn hiện diện trong `736-d`, cần Adapter phi tuyến sang GPT-2. |
| **Phân loại `3` nhóm hành động sân cỏ (`±1.5s`) / `4` nhóm có bối cảnh (`Anchor`)** | `0.5246` / `0.4311` | **`0.6522` / `0.5072`** | E2E-Spot phân tách rõ nét tình huống hơn Baidu trên cả hai phép thử. |

### 5.2. Sàng Lọc Kiến Trúc Hai Nhánh (`98` Trận Test, Ground Truth = `79.86` sự kiện/trận)
Chi tiết toàn bộ quá trình thử nghiệm xem tại [`KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/KET_LUAN_THUC_NGHIEM_VA_CHOT_MO_HINH_E2ESPOT.md):

* **Nhánh A (Action Spotting):** Thử nghiệm từ `Q-Former 30s` (`Test a_mAP = 0.1648`, `F1@30s = 0.5177`), chiếu tuyến tính/MLP đơn khung hình (`0.1890` / `0.1877`), đến tích chập 1D trượt cục bộ `k=5` và `k=9` với nhãn mở rộng `±0.48s`. Cấu hình **`Conv1D 9 khung hình (~4.3s) + Weighted CE`** được chọn (`Test a_mAP = 0.2011`, **`Test F1@30s = 0.5320`**, `95.4` sự kiện/trận) thay vì `Focal Loss` (dù `Focal Loss` có `a_mAP = 0.2201` nhưng sinh tới `127.5` điểm/trận làm tụt `F1@30s` xuống `0.4851`). Ở bản hoàn chỉnh `13` lớp chuẩn SDK, Nhánh A đạt **`Test a_mAP = 0.2059`** và **`a_mAP_tight = 0.0372`** (`87.82` sự kiện/trận).
* **Nhánh B (Oracle Event Captioning):** So sánh giữa chiếu tuyến tính vs. Adapter phi tuyến, bỏ qua vs. tiền huấn luyện đối chiếu tương đồng video–văn bản (`Contrastive Learning`), thay đổi cửa sổ (`16s / 20s / 24s / 30s`) và số queries (`4 / 8 / 16`). Cấu hình **`Adapter phi tuyến + Q-Former (30s, 16 queries) + Tiền huấn luyện đối lập + Prompt tên sự kiện có Dropout`** đạt đỉnh **`Oracle Test CIDEr = 0.5019–0.5110`**, **`METEOR = 0.2577–0.2607`**, **`Distinct-2 = 0.0174–0.0200`**.

---

## 📊 6. Kết Quả Nghiên Cứu & Phân Tích Hạn Chế

### 6.1. Bảng So Sánh 3 Pipeline Chính Trên `98` Trận Test (`7,826` Câu Ground Truth)

| Tác vụ & Chỉ số đánh giá | DeLTA Lab Baidu gốc (`8,576-d`) | DeLTA Lab E2E gốc (`736-d`) | Full DVC V2 (`736-d`, đề xuất) |
| :--- | :---: | :---: | :---: |
| **Spotting — Số điểm dự đoán / trận** *(GT = `79.86`)* | `17.36` | `112.76` | **`87.82`** |
| **Spotting — `mAP@30` / `a_mAP@30`** | `0.1591` | `0.1701` | **`0.2198`** |
| **Spotting — `a_mAP` (`5..60s`) / `a_mAP_tight` (`1..5s`)** | — / — (`mAP@5 = 0.0909`) | `0.1648` / `0.0162` | **`0.2059`** / **`0.0372`** |
| **Captioning (Oracle GT) — `Bleu-4` / `METEOR` / `CIDEr`** | `0.0609` / `0.2333` / `0.2970` | `0.0618` / `0.2357` / `0.3122` | **`0.0946`** / **`0.2577`** / **`0.5019`** |
| **DVC Full — `CIDEr@30` / `METEOR@30` / `ROUGE_L@30`** | **`0.3775`** / **`0.2566`** / **`0.3802`** | `0.3074` / `0.2335` / `0.3281` | `0.3758` / `0.2402` / `0.3351` |
| **Độ trễ End-to-End Streaming (`1× T4` + Gap-Fill)** | — | — | **`3.45 phút`/trận** (`27.8×` real-time) |

### 6.2. Nhận Xét Khách Quan & Hạn Chế Hiện Tại
* **Chất lượng Spotting & Captioning:** Định vị chặt tăng hơn gấp đôi (`a_mAP_tight = 0.0372`) với mật độ sát thực tế (`87.82`/trận) và hết hiện tượng lặp toàn cục (`Distinct-2 = 0.0200`), song Nhánh A chỉ mới phân loại chính xác ở ba lớp rõ nét (`whistle 63.4%`, `y-card 58.1%`, `substitution 48.7%`, còn `~40%` báo động giả) và Nhánh B vẫn thiếu trí nhớ trạng thái trận đấu (dễ đọc sai tỉ số hoặc nhầm `70` lần còi hết trận Hiệp 2 thành hết Hiệp 1).
* **Nguyên nhân Gap-Fill tạo cảm giác lệch trên video thực tế:** (1) Cửa sổ `30s` cho khoảng trống gần bàn thắng cắt lấn sang cảnh ghi bàn khiến câu lấp trống đọc nhầm tỉ số `1:0` / `0:1` (`~103` lần); (2) Lỗi lọc trùng một chiều (`ts <= t_c`) làm sót `2,468` câu lặp trong `300s` (`8.81%`); (3) Bộ lọc chặn lặp kết hợp Beam Search đẩy tỷ lệ ảo giác chấn thương (`injury scare`) lên `9.92%`; và (4) `28,007` câu lấp trống (`76.5%` tổng số câu) làm loãng chuỗi bình luận sự kiện thật. Chi tiết kiểm toán đầy đủ xem tại [`BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/BAO_CAO_TONG_KET_NGHIEN_CUU_E2ESPOT_DVC.md) và [`DANH_GIA_CHI_TIET_FULL_DVC_V2_VA_GAP_FILL_V2.md`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/DANH_GIA_CHI_TIET_FULL_DVC_V2_VA_GAP_FILL_V2.md).

---

## 🚀 7. Hướng Dẫn Thực Thi Mã Nguồn (Quick Start Guide)

### 7.1. Đồng Bộ Hai Kho Lưu Trữ & Tải Trọng Số
1. Clone mã nguồn kèm submodule kho kết quả phụ trợ:
   ```bash
   git clone --recursive https://github.com/Uyen211/research_soccer_commentator.git
   ```
2. Khi cần tải trọng số (không bắt buộc nếu chỉ đọc tài liệu/số liệu):
   * Tải trọng số trích xuất đặc trưng E2E-Spot từ Release [`pretrained-e2espot-backbones`](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models/releases/tag/pretrained-e2espot-backbones) vào `02_e2e_spot_dvc/pretrained_weights/`.
   * Hoặc tải bộ trọng số hoàn chỉnh của mô hình đề xuất từ Release [`v2-full-dvc`](https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models/releases/tag/v2-full-dvc).

### 7.2. Chạy Huấn Luyện & Đánh Giá Trên Kaggle (`2× Tesla T4`)
1. Đọc kỹ quy chuẩn **Zero-Disk (`/tmp/` > 73 GB)**, `mmap_mode='r'` và cơ chế tự động đồng bộ checkpoint tại [`00_docs/00_onboarding/KAGGLE_SOP.md`](./00_docs/00_onboarding/KAGGLE_SOP.md).
2. Mở notebook chính thức mới nhất [`02_e2e_spot_dvc/notebooks/05_v2_clean_dvc/01_v2_full_dvc_clean_gapfill_demo.ipynb`](./02_e2e_spot_dvc/notebooks/05_v2_clean_dvc/01_v2_full_dvc_clean_gapfill_demo.ipynb) (được biên dịch từ [`build_v2_full_dvc_notebook.py`](./02_e2e_spot_dvc/scripts/05_v2_clean_dvc/build_v2_full_dvc_notebook.py)), bật `GPU T4 x2` và Internet, thiết lập `GITHUB_TOKEN` (tùy chọn lưu Release) rồi chạy **Run All**.

---

## 📖 8. Tài Liệu Tham Khảo Nổi Bật

* **[SoccerNet-Caption]** Mkhallati, H., et al. *"SoccerNet-Caption: Dense Video Captioning for Soccer Broadcasts Commentaries."* CVPRW (2023). [[Link]](https://www.soccer-net.org/)
* **[sn-caption]** *"Temporally-Aware Pooling (NetVLAD++ + LSTM) Baseline for SoccerNet-Caption."* CVPRW (2023). [[GitHub]](https://github.com/SoccerNet/sn-caption)
* **[DeLTA Lab]** *"Winning Solution for SoccerNet Dense Video Captioning Challenge 2024 (Baidu 8576-d + Q-Former + GPT-2)."* (2024). [[GitHub]](https://github.com/gladuz/soccernet-caption-deltalab)
* **[E2E-Spot]** Hong, J., et al. *"Spotting Temporally Precise, Fine-Grained Events in Video."* ECCV (2022). [[arXiv:2207.10213]](https://arxiv.org/abs/2207.10213)
* **[Echoes / Match-Aware]** Kho tổng hợp hơn 85 bài báo nền tảng, alignment, memory và gap-fill được lưu tại [`00_docs/02_literature_review/`](./00_docs/02_literature_review/).

---

<p align="center">
  <i>Dự án Nghiên cứu Dense Video Captioning cho Bóng đá — VNU-Lab</i><br>
  <b><a href="https://github.com/Uyen211/research_soccer_commentator">research_soccer_commentator</a> · <a href="https://github.com/Uyen211/SoccerNet-DeLTA-E2ESpot-Models">SoccerNet-DeLTA-E2ESpot-Models (Weights & Results)</a></b>
</p>
