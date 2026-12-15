# ⚽ SoccerCommentator: Hệ Thống Tự Động Bình Luận Bóng Đá Thời Gian Thực

> **Nghiên cứu & Phát triển tại:** VNU-Lab  
> **Tài liệu Phát biểu Bài toán & Mục tiêu:** [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md)  
> **Bộ dữ liệu nghiên cứu:** SoccerNet-v2 (Action Spotting) & SoccerNet-Caption

---

## 📌 1. Giới Thiệu & Bản Chất Bài Toán

**SoccerCommentator** là dự án nghiên cứu và phát triển hệ thống trí tuệ nhân tạo có khả năng **tiếp nhận luồng video trận đấu bóng đá theo thời gian thực và tự động sinh ra lời bình luận (văn bản / giọng nói) sống động, kịp thời, chuẩn xác và đồng bộ nhịp nhàng với diễn biến trên sân**.

Xét về bản chất, đây là bài toán giao thoa giữa **Thị giác Máy tính đa khung hình (Video Understanding)** và **Xử lý Ngôn ngữ Tự nhiên thích ứng dòng sự kiện (Streaming Event-to-Text / Audio NLP)**:
* Liên tục quan sát khung cảnh trận đấu qua luồng video.
* Nhận diện các hành động, biến cố then chốt (bàn thắng, sút bóng, phạm lỗi, thẻ phạt, phạt góc...).
* Quyết định **khi nào nên nói**, **nói cái gì** và **nói trong bao lâu** để phục vụ người nghe đúng nhịp điệu trận đấu.

---

## ⏱️ 2. Giả Định Vận Hành Then Chốt & Bộ 3 Mục Tiêu

### Giả định Vận hành: Vùng Đệm Phát Sóng 5 Phút (5-Minute Broadcast Buffer)
Hệ thống được thiết kế dựa trên một giả định vận hành thực tế:
> **Hệ thống AI nhận được luồng video trước khi video được phát tới người xem một khoảng thời gian là 5 phút ($T_{buffer} = 5$ phút).**
> * Tại thời điểm $t = -5$ phút, hệ thống bắt đầu nhận tín hiệu video từ phút $0$.
> * Đến mốc $t = 0$, hệ thống đã nhận xong 5 phút video đầu tiên, và lúc này màn hình người xem mới bắt đầu phát sóng từ phút $0$.

*   **Độ trễ cảm nhận bằng 0 (Zero Perceived Latency):** Có đủ cửa sổ thời gian để xử lý, sinh câu và tổng hợp giọng nói, căn chỉnh thời điểm (timestamp alignment) khớp từng mili-giây với lúc hình ảnh xuất hiện trước mắt người xem.
*   **Nhìn trước cục bộ (Local Lookahead) để triệt tiêu ảo giác:** Có thể quan sát tiếp 1–3 giây sau pha bóng để xác thực kết quả (bóng có vào lưới không, trọng tài có rút thẻ không) trước khi phát câu bình luận tương ứng cho người xem.
*   **Quy tắc duy trì vùng đệm:** Tốc độ xử lý của toàn bộ hệ thống bắt buộc phải **$\ge 1.0\times$ thời gian thực (tối thiểu 25–30 FPS)**. Nếu xử lý chậm hơn $1.0\times$, vùng đệm 5 phút sẽ cạn kiệt (buffer underrun) và hệ thống sẽ bị trễ dây chuyền.

### Bộ 3 Mục Tiêu Kỹ Thuật Cốt Lõi
1. **Mô hình Gọn nhẹ (Lightweight Model):** Thiết kế kiến trúc tinh gọn số lượng tham số, tối ưu hóa suy luận, vận hành mượt mà trên phần cứng giới hạn (**1 GPU thương mại**).
2. **Tốc độ Xử lý Nhanh & Đồng bộ Tuyệt đối (Fast Throughput & Perfect Sync):** Đạt tốc độ $\ge 25-30$ FPS để duy trì ổn định vùng đệm 5 phút trong suốt 90+ phút trận đấu.
3. **Độ chính xác Cao & Không Ảo giác (High Accuracy & Zero Hallucination):** Bắt đúng sự kiện then chốt, thông tin phản ánh đúng sự thật.

### Ranh Giới Phạm Vi (Scope Boundary)
*   **Tập trung:** **Bình luận diễn biến (Play-by-play)** các pha bóng nóng và **Lấp khoảng trống tự nhiên (Gap-filling)** bằng các câu nối ngắn gọn lúc bóng chết để duy trì không khí.
*   **Dứt khoát KHÔNG làm:** **Phân tích chiến thuật chuyên sâu (Deep Tactical Analysis)**. Hệ thống không tham vọng tracking 22 cầu thủ, dựng bản đồ 2D toàn sân hay phân tích cấu trúc pressing vĩ mô do chi phí tính toán quá lớn và không khả thi cho thời gian thực gọn nhẹ.

---

## 📂 3. Cấu Trúc Thư Mục Repository

Dự án được phân cấp rõ ràng theo các nhóm chức năng: phát biểu bài toán, khảo sát nghiên cứu, phân tích dữ liệu (EDA), cẩm nang phương pháp và mã nguồn thực thi:

```text
SoccerCommentator/
├── README.md                                  # Tài liệu tổng quan dự án (file này)
├── .gitignore                                 # Cấu hình bỏ qua tệp môi trường bí mật và artifacts lớn
│
├── overview/                                  # TÀI LIỆU ĐẶC TẢ BÀI TOÁN & DỮ LIỆU
│   ├── information_goal/                      # BƯỚC SỐ 0: PHÁT BIỂU BÀI TOÁN & MỤC TIÊU CỐT LÕI
│   │   └── phatbieubaitoan_and_goals.md       # Bản phát biểu bài toán, giả định đệm 5 phút & mục tiêu
│   │
│   ├── data/                                  # NGHIÊN CỨU & KHAI PHÁ DỮ LIỆU (DATA & EDA)
│   │   ├── overview/                          # Đặc tả tổng quan các bộ dữ liệu
│   │   │   ├── data-selection.md              # Cơ sở và tiêu chí lựa chọn dataset
│   │   │   ├── soccer_net_v2.md               # Đặc tả kỹ thuật bộ dữ liệu SoccerNet-v2 (Action Spotting)
│   │   │   └── soccer_net_caption.md          # Đặc tả kỹ thuật bộ dữ liệu SoccerNet-Caption
│   │   │
│   │   └── eda/                               # Báo cáo và kết quả Khai phá dữ liệu (EDA)
│   │       ├── eda_principles_and_lessons_learned.md # Nguyên tắc EDA và bài học rút ra
│   │       ├── initial_eda_notes.md           # Ghi chú định hướng khai phá ban đầu
│   │       ├── soccernet_caption/             # Khai phá dữ liệu SoccerNet-Caption
│   │       │   ├── soccernet_caption_eda_plan.md     # Kế hoạch EDA cho SoccerNet-Caption
│   │       │   └── soccernet_caption_eda_report.md   # Báo cáo kết quả phân tích caption
│   │       │
│   │       └── soccernet_v2/                  # Khai phá dữ liệu SoccerNet-v2 chuyên sâu
│   │           ├── soccernet_v2_eda_plan.md   # Kế hoạch và các câu hỏi trọng tâm EDA v2
│   │           ├── data_information.md        # Thống kê tổng quan và thông số kỹ thuật dataset
│   │           ├── ambiguity.md               # Phân tích sự bất định nhãn (Label ambiguity / Jitter)
│   │           └── result/                    # 7 Báo cáo phân tích chuyên đề số liệu thực nghiệm:
│   │               ├── 1_class_distribution_and_imbalance.md # Mất cân bằng lớp (IR = 691x)
│   │               ├── 2_temporal_and_delta_t_distribution.md # Phân phối thời gian & Delta-t
│   │               ├── 3_visibility_and_unshown_analysis.md   # Tỷ lệ sự kiện bị che khuất
│   │               ├── 4_markov_transition_matrix.md         # Ma trận chuyển dịch trạng thái 17x17
│   │               ├── 5_video_technical_profiles.md         # Khảo sát thông số video (25 FPS, CBR)
│   │               ├── 6_spot_anchor_visual_inspection.md    # Kiểm chứng trực quan điểm neo nhãn
│   │               └── 7_overall_dataset_problems_summary.md # Tổng kết toàn bộ vấn đề dataset
│   │
│   ├── problem_formulation/                   # ĐỊNH HÌNH TOÁN HỌC & RÀNG BUỘC PHÂN HỆ
│   │   ├── event_extractor_problem_formulation.md      # Định hình bài toán trích xuất sự kiện
│   │   └── commentary_generation_problem_formulation.md # Định hình bài toán sinh bình luận
│   │
│   ├── problem_solving/                       # THIẾT KẾ GIẢI PHÁP & KIẾN TRÚC PIPELINE
│   │   ├── v1/                                # Giải pháp thế hệ 1 (Kiến trúc trượt 28s + RegNet-Y + 1D U-Net - Thất bại)
│   │   │   └── event_extractor/
│   │   │       ├── event_extractor_pipeline_architecture.md
│   │   │       ├── event_extractor_problem_solving.md
│   │   │       └── event_extractor_colab_implementation_plan.md
│   │   ├── v2/                                # Giải pháp thế hệ 2 (Bản phác thảo cửa sổ động & chẩn đoán sai lệch)
│   │   │   └── event_extractor/
│   │   │       ├── v2_problem_reframing_and_formulation_alignment.md # Tái quy chiếu Problem Formulation sang V2
│   │   │       └── event_extractor_pipeline_architecture_v2.md # Kiến trúc phác thảo thế hệ V2
│   │   └── v3/                                # Giải pháp thế hệ 3 (Streaming Point Spotting + Asymmetric TCN + GW-ASL)
│   │       └── event_extractor/
│   │           └── event_extractor_pipeline_architecture_v3.md # Bản thiết kế kiến trúc chuẩn thế hệ V3
│   │
│   ├── result-analyst/                        # BÁO CÁO PHÂN TÍCH THỰC NGHIỆM & CHẨN ĐOÁN
│   │   ├── v1/
│   │   │   └── event_extractor_v1_problem_analysis.md # Khám nghiệm thất bại & chẩn đoán lỗi V1
│   │   └── v2/                                # Khám nghiệm phản biện thiết kế V2
│   │       └── v2_draft_component_failure_and_cognitive_audit.md # Mổ xẻ nguyên nhân sai từng khối V2 & điểm mù tư duy
│   │
│   └── pipeline/                              # KIẾN TRÚC BASELINE CŨ (THAM KHẢO / DEPRECATED)
│       ├── pipeline.md                        # Tài liệu baseline pipeline cũ (tham khảo)
│       ├── data.md                            # Cấu trúc I/O dữ liệu tham khảo
│       ├── soccernet_v2_processing.md         # Tiền xử lý dữ liệu baseline cũ
│       └── yeucau.md                          # Bản yêu cầu nghiệp vụ ban đầu
│
├── literature_review/                         # KHẢO SÁT TÀI LIỆU & BÀI BÁO KHOA HỌC
│   ├── group.md                               # Phân nhóm các phương pháp và bài báo
│   ├── khao_sat_giai_phap_cho_yeu_cau_pipeline.md # Khảo sát giải pháp theo từng phân hệ
│   ├── paper_summaries/                       # Tóm tắt phân tích các bài báo tiêu biểu
│   └── raw_paper/                             # Bản dịch / ghi chú chi tiết từ paper gốc (E2E-Spot...)
│
├── guide/                                     # HƯỚNG DẪN KỸ THUẬT & PHƯƠNG PHÁP TƯ DUY
│   ├── kaggle.md                              # Sổ tay Kaggle CLI, đẩy kernel ngầm & kéo output
│   ├── tuduy/
│   │   ├── problem_formulation.md             # Phương pháp luận và tư duy định hình bài toán
│   │   └── problem_solving.md                 # Cẩm nang tư duy giải quyết vấn đề khoa học
│   └── docs/                                  # ĐÚC KẾT KINH NGHIỆM THỰC CHỨNG & BÁO CÁO
│       ├── rut_kinh_nghiem_thiet_ke_pipeline.md # Bài học tư duy thiết kế pipeline & cạm bẫy ràng buộc
│       └── rut_kinh_nghiem_trien_khai_code.md   # Bài học tư duy triển khai mã nguồn & kỷ luật số học
│
└── src/                                       # MÃ NGUỒN THỰC THI & ARTIFACTS
    ├── .env                                   # Biến môi trường bí mật (HuggingFace token, API keys)
    ├── eda/                                   # Pipeline thực thi khai phá dữ liệu
    │   ├── soccernet_v2_eda.ipynb             # Notebook khai phá dữ liệu (chạy trên Colab & Kaggle)
    │   ├── kaggle_runner.py                   # Script tự động đẩy notebook lên Kaggle chạy nền
    │   ├── kernel-metadata.json               # Cấu hình môi trường kernel Kaggle
    │   └── output/                            # Thư mục lưu kết quả xuất ra (bảng csv, biểu đồ png)
    │       └── soccernet_v2_eda_results/
    │
    └── event_extractor/                       # PIPELINE HUẤN LUYỆN & KHÁM NGHIỆM EVENT EXTRACTOR
        └── event_extractor_training_pipeline.ipynb # Notebook huấn luyện toàn diện 15 epochs & chẩn đoán sai số thị giác (Colab / Kaggle)
```

---

## 📊 4. Tóm Tắt Phát Hiện Lớn Từ Khai Phá Dữ Liệu (EDA Highlights)

Quá trình quét và phân tích trên **500 trận đấu (110.458 nhãn sự kiện)** thuộc SoccerNet-v2 mang lại những kết luận định lượng then chốt cho thiết kế mô hình:

| Đặc tính / Chỉ số | Giá trị thực nghiệm | Tác động thiết kế mô hình |
| :--- | :---: | :--- |
| **Tổng số sự kiện** | **110.458 nhãn** | Mật độ trung bình 220,9 sự kiện/trận (~24,4s / sự kiện). Trận đấu phân bổ liên tục. |
| **Mất cân bằng lớp (IR)** | **691,52 lần** | *Ball out of play* (28,80%) vs *Yellow $\to$ Red card* (0,04%). Bắt buộc sử dụng hàm mất mát cân bằng như **Focal Loss** ($\gamma \ge 2.0$). |
| **Trung vị khoảng cách ($\Delta t$)** | **8,74 giây** | 50% sự kiện xảy ra cách nhau dưới 8,74s. Cửa sổ quan sát video lý tưởng nằm trong khoảng **$8 - 12\text{ giây}$**. |
| **Cụm sự kiện dồn dập ($\le 5\text{s}$)** | **32,62%** | Cứ 3 sự kiện có 1 sự kiện rơi vào cụm dồn dập. Bắt buộc mô hình phải hỗ trợ **Temporal Multi-label Spotting** (nhiều sự kiện trong một cửa sổ). |
| **Sự kiện bị ẩn (`"not shown"`)** | **17,49% toàn giải** | *Kick-off* (72,6% bị ẩn), *Clearance* (54,5%), *Indirect free-kick* (45,5%). **Bắt buộc lọc khỏi tập Train** để tránh phạt mô hình khi hình ảnh không xuất hiện hành động. |
| **Chuẩn hóa Video** | **25.000 FPS (CBR)** | Tỷ lệ $Frame = \text{round}(Position/1000 \times 25)$ khớp tuyệt đối với video thô. Điểm neo $Position$ phản ánh đúng khoảnh khắc bóng lăn qua vạch hoặc tiếp xúc chân. |
| **Bất định điểm neo (Label Jitter)** | **$\pm 0.5 - 1.5\text{s}$** | Có độ lệch ngẫu nhiên giữa các người gán nhãn khác nhau. Cần áp dụng **Gaussian Label Smoothing** quanh điểm neo thay vì nhãn One-hot cứng. |

👉 *Đọc toàn bộ báo cáo tổng hợp tại:* [overall_dataset_problems_summary.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/7_overall_dataset_problems_summary.md)

---

## 🚀 5. Hướng Dẫn Chạy Pipeline EDA (Quickstart)

File notebook **`src/eda/soccernet_v2_eda.ipynb`** được thiết kế chạy độc lập trên cả Google Colab và Kaggle:

### Cách 1: Chạy trên Google Colab
1. Mở [Google Colab](https://colab.research.google.com/) $\rightarrow$ Chọn **Upload notebook** $\rightarrow$ Tải file `src/eda/soccernet_v2_eda.ipynb`.
2. **Cấu hình Hugging Face Token:**
   * Chọn biểu tượng **Chiếc chìa khóa 🔑 (Secrets)** bên thanh công cụ trái.
   * Thêm secret: **Name:** `HF_TOKEN`, **Value:** Token HuggingFace của bạn, gạt bật **Notebook access**.
3. **Cấp quyền truy cập Gated Repo:** Truy cập [SoccerNet/SoccerNet_raw_HQ](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ) và bấm **"Agree and access repository"**.
4. Chọn **Runtime** $\rightarrow$ **Run all**. Khi hoàn tất, file nén `soccernet_v2_eda_results.zip` sẽ tự động tải về.

### Cách 2: Chạy ngầm qua Kaggle CLI
1. Mở terminal tại thư mục gốc dự án:
   ```powershell
   # 1. Đặt API token
   $env:KAGGLE_API_TOKEN = "KGAT_..."

   # 2. Đẩy code lên Kaggle tự động chạy ngầm
   python src/eda/kaggle_runner.py
   ```
2. Theo dõi trạng thái tiến trình:
   ```powershell
   kaggle kernels status <username>/soccernet-v2-event-extraction-eda
   ```
3. Kéo toàn bộ artifacts kết quả về máy:
   ```powershell
   kaggle kernels output <username>/soccernet-v2-event-extraction-eda -p ./src/eda/output/soccernet_v2_eda_results
   ```

---

## 📑 6. Mục Lục Tài Liệu Then Chốt Trong Dự Án

* **Phát biểu Bài toán & Định hướng:**
  * [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md): Bản phát biểu bài toán từ bước số 0, giả định đệm 5 phút và bộ 3 mục tiêu cốt lõi.
  * [problem_formulation.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/guide/tuduy/problem_formulation.md): Phương pháp luận tư duy 6 thành phần cốt lõi định hình bài toán.
* **Khai phá Dữ liệu (EDA Reports):**
  * [soccernet_v2_eda_plan.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/soccernet_v2_eda_plan.md): Kế hoạch và phương pháp luận khai phá SoccerNet-v2.
  * [overall_dataset_problems_summary.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/7_overall_dataset_problems_summary.md): Báo cáo tổng kết 7 phát hiện cốt lõi từ dữ liệu thực tế.
  * [ambiguity.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md): Báo cáo phân tích sự bất định điểm neo nhãn.
* **Thiết kế Giải pháp & Kiến trúc:**
  * [event_extractor_pipeline_architecture_v3.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_solving/v3/event_extractor/event_extractor_pipeline_architecture_v3.md): Bản thiết kế kiến trúc chuẩn thế hệ V3 (Streaming Point Spotting + Asymmetric TCN + GW-ASL).
* **Khảo sát Tài liệu:**
  * [khao_sat_giai_phap_cho_yeu_cau_pipeline.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/literature_review/khao_sat_giai_phap_cho_yeu_cau_pipeline.md): Khảo sát các kiến trúc mô hình thị giác và NLP trong bóng đá.
