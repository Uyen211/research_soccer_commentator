# SoccerNet-v2 EDA Full Artifacts Directory Index

Thư mục này chứa toàn bộ kết quả đầu ra thực nghiệm được sinh ra từ quy trình Khai Phá Dữ Liệu (EDA) chuyên sâu của bài toán **Action Spotting trên tập dữ liệu SoccerNet-v2** (`src/eda/soccernet_v2_eda.ipynb`).

---

## 🗂 Cấu Trúc Thư Mục Tổng Quan

```
soccernet_v2_eda_full_artifacts/
├── README.md                           # Bản mục lục điều hướng và mô tả chi tiết toàn bộ artifacts
├── extracted_reports/                  # Báo cáo manifest danh mục bằng chứng thị giác
│   └── extracted_evidence_manifest.md  # File mô tả danh mục ảnh cắt và hướng dẫn soi trực quan
├── tables/                             # Bảng số liệu định lượng đã đo đạc (CSV, JSON)
│   ├── class_distribution.csv          # Tần số & % xuất hiện của 17 nhãn trên 500 trận
│   ├── delta_t_percentiles.csv         # Phân vị khoảng cách thời gian giữa 2 sự kiện liên tiếp
│   ├── visibility_by_class.csv         # Tỷ lệ sự kiện bị che khuất ('not shown' vs 'visible')
│   ├── markov_transition_matrix.csv    # Ma trận xác suất chuyển dịch chuỗi sự kiện 17x17
│   ├── selected_matches.json           # Thông tin chi tiết 2 trận đấu mẫu tối ưu được chọn
│   ├── video_technical_profiles.csv    # Thông số kỹ thuật số video (FPS, Resolution, Size, Mode)
│   ├── timeline_drift_analysis.csv     # Độ lệch tiếng còi khai cuộc và độ trôi thời gian
│   ├── object_scale_statistics_yolo.csv# Kích thước pixel và % diện tích của bóng & cầu thủ (YOLOv8)
│   ├── motion_displacement_by_fps.csv  # Độ dịch chuyển Optical Flow cực đại theo 4 mức FPS
│   ├── intra_class_variance_scores.csv # Điểm số phân tán nội lớp (biến thiên động học TSM)
│   └── class_cosine_similarity_matrix.csv # Ma trận tương đồng không - thời gian 17x17 (TSM-ResNet18)
├── figures/                            # Biểu đồ và đồ thị trực quan hóa kết quả phân tích
│   ├── 1_class_distribution.png        # Phân phối 17 lớp (Linear scale & Log scale)
│   ├── 2_temporal_density_90min.png    # Mật độ phân bổ sự kiện trong 90 phút (Hiệp 1 vs Hiệp 2)
│   ├── 3_delta_t_distribution.png      # Phân phối thời gian giữa 2 sự kiện liên tiếp (Delta-t <= 60s)
│   ├── 4_unshown_ratio_by_class.png    # Biểu đồ cột tỷ lệ sự kiện bị che khuất ('not shown' %)
│   ├── 5_markov_heatmap.png            # Bản đồ nhiệt ma trận chuyển dịch Markov kèm tỷ lệ số %
│   ├── 6_spatial_distribution_heatmap.png # Bản đồ nhiệt không gian phân bố cầu thủ & bóng trên sân
│   ├── 8_motion_magnitude_vs_fps.png   # Độ dịch chuyển pixel theo 4 mức FPS (25, 12.5, 8.33, 6.25)
│   ├── 9_cosine_similarity_heatmap.png # Bản đồ nhiệt độ tương đồng động học TSM-ResNet18 17x17
│   ├── 11_temporal_motion_signatures_17_events.png # Đồ thị đường cong năng lượng chuyển động +-15s của 17 lớp
│   ├── anchor_strip_21f_*.png          # 17 ảnh dải 21 frames liên tiếp (40ms) soi điểm neo vật lý
│   └── span_30s_*.png                  # 17 ảnh dải 31 frames (+-15s, step 1s) đo diễn tiến pha bóng
└── visual_evidence/                    # Thư mục ảnh thô phục vụ thẩm định thị giác trực tiếp
    ├── 1_anchor_strips/                # Dải 21 frames liên tiếp (-10f đến +10f @ 25 FPS) từng sự kiện
    ├── 2_action_spans_30s/             # Dải 31 frames (+-15s, step 1.0s = 25 frames) từng sự kiện
    ├── 3_resolution_tests/             # Ảnh so sánh độ phân giải gốc vs 224x224 vs 112x112 vs Random Crop
    ├── 4_unshown_inspect/              # Dải frame khảo sát các ca bị che khuất (Replay, cận cảnh HLV)
    └── 5_class_galleries/              # Thư viện ảnh đối chiếu các cặp nhãn có độ tương đồng cao nhất
```

---

## 📋 Chi Tiết Nội Dung Từng Thư Mục

### 1. `tables/` (Dữ Liệu Thống Kê Định Lượng)
Toàn bộ các con số thực nghiệm được xuất ra file định dạng CSV/JSON chuẩn để phục vụ tính toán trọng số loss và tham số hóa pipeline:
* `class_distribution.csv`: Thống kê tổng 110.458 sự kiện trên 500 trận, tỷ số mất cân bằng lớp cực đại đạt **691.52x**.
* `delta_t_percentiles.csv`: Các mốc phân vị thời gian giữa 2 biến cố kế tiếp; 25% biến cố diễn ra trong vòng $\le 3.61$s.
* `visibility_by_class.csv`: Tỷ lệ bị che khuất thực tế trong video; nhãn *Kick-off* bị che khuất tới 72.60%, *Clearance* 54.53%, trong khi *Goal* và *Penalty* gần như 100% hiển thị trực tiếp.
* `markov_transition_matrix.csv`: Bảng xác suất có điều kiện $P(E_{t+1} \mid E_t)$ giữa 17 nhãn.
* `video_technical_profiles.csv`: Đo đạc độ phân giải thực tế ($398 \times 224$ và $1280 \times 720$), chuẩn CFR cố định 25.0 FPS, không bị drop frame.
* `timeline_drift_analysis.csv`: Đo độ lệch tiếng còi khai cuộc (offset $\approx 0.0$s đến $0.015$s), xác nhận video bắt đầu đúng lúc giao bóng.
* `object_scale_statistics_yolo.csv`: Cầu thủ chiếm $\approx 0.3\%$ diện tích khung hình; quả bóng chỉ chiếm $\approx 0.01\% - 0.04\%$ diện tích; nền cỏ xanh chiếm $60\% - 75\%$.
* `motion_displacement_by_fps.csv`: Đo Farneback Optical Flow; ở 12.5 FPS độ dịch chuyển vẫn mượt mà, nhưng xuống dưới 8.33 FPS bóng bị nhảy cóc vệt lớn.
* `intra_class_variance_scores.csv`: Đo độ phân tán nội lớp qua TSM-ResNet18.
* `class_cosine_similarity_matrix.csv`: Đo mức độ tương đồng động học không - thời gian giữa 17 class prototypes.

### 2. `figures/` (Biểu Đồ Trực Quan Hóa)
* Các đồ thị tổng quan vĩ mô từ `1_class_distribution.png` đến `11_temporal_motion_signatures_17_events.png`.
* 17 tệp `anchor_strip_21f_<class>.png`: Dải 21 khung hình ghép ngang với khung trung tâm viền đỏ nổi bật.
* 17 tệp `span_30s_<class>.png`: Lưới ảnh $5 \times 7$ bao quát toàn bộ 30 giây diễn tiến quanh sự kiện.

### 3. `visual_evidence/` (Bằng Chứng Cắt Frame Thực Tế)
* `1_anchor_strips/`: Chứa các thư mục con theo từng class, lưu từng file `.jpg` riêng lẻ của dải 21 frames liên tiếp (bước nhảy 40ms) để mở ra soi điểm neo vật lý và đo sai lệch frame $\sigma_{\text{jitter}}$.
* `2_action_spans_30s/`: Chứa các thư mục con theo từng class, lưu từng file `.jpg` riêng lẻ cách nhau đúng 1.0 giây để xác định mốc bắt đầu $t_{\text{onset}}$ và kết thúc $t_{\text{offset}}$.
* `3_resolution_tests/`: Chứa ảnh so sánh trực quan hiệu ứng mất bóng ở 112p và hiệu ứng mất biên sân khi dùng Random Crop.
* `4_unshown_inspect/`: Dải ảnh chứng minh các pha `not shown` đang bị che bởi đạo diễn hình ảnh (chiếu khán giả, HLV, hoặc pha quay chậm pha bóng trước).
* `5_class_galleries/`: Ảnh đối sánh trực quan 2 sự kiện thuộc 2 nhãn có độ tương đồng Cosine cao nhất.
