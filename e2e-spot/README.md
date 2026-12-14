# ⚡ Phân Hệ E2E-Spot & Khảo Sát Đặc Trưng Thực Thời

Phân hệ này tập trung vào nghiên cứu, trích xuất và tích hợp các đặc trưng thị giác từ mô hình **E2E-Spot** (End-to-End Action Spotting - *Spotting Temporally Precise, Fine-Grained Events in Video*, ECCV 2022) thay thế cho bộ đặc trưng đóng Baidu Soccer Embeddings, hướng tới mục tiêu bình luận bóng đá thời gian thực.

> [!WARNING]
> **Cảnh báo về các phiên bản thử nghiệm đầu (`v1–v6` trong `archive_v3_v6/` và `notebooks/01–06`):**
> Các phiên bản đầu này dùng **feature trích xuất lỗi** (gắn nhầm GSM tại `conv2` mất 40.7% trọng số, làm tròn `FPS=2.0` trôi 108s cuối hiệp) và chứa nhiều **lỗi code/logic nghiêm trọng** (v3 lệch ánh xạ nhãn mất >80% mẫu dương; v4 dùng `max_pool1d` gây 152 events/trận & Mode Collapse 96.7%; v5 vách đá NMS & Mode Collapse 76.8%; v6 tính CIDEr bằng TF-IDF `* 10.0` tự chế & Vocabulary Collapse). **Không dùng làm tham khảo code/kết quả** — hãy dùng chuẩn mới tại [`docs/03_captioning_architecture/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture) và [`09_NB1`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb) / [`10_NB2`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb).

---

## 📂 Cấu Trúc Thư Mục

```text
e2e-spot/
├── 📄 README.md                                    # Tài liệu tổng quan phân hệ E2E-Spot (tài liệu này)
│
├── 📁 docs/                                        # Toàn bộ tài liệu kỹ thuật, kiến trúc & kế hoạch chi tiết
│   ├── 📄 KIENTRUC_LOGIC_DELTALAB_E2ESPOT_V6.md        # [CHUẨN V6] Thiết kế Module 2 Channel-Cross-Attention Resampler + GPT-2
│   ├── 📄 KE_HOACH_NOTEBOOK_V6_MODULE2_CELL_BY_CELL.md # [CHUẨN V6] Kế hoạch 10 cells Colab T4 / Kaggle 2x T4
│   ├── 📄 KIENTRUC_LOGIC_DELTALAB_E2ESPOT_V5.md        # [CHUẨN V5] Thiết kế kiến trúc & luồng logic Two-Stage From Scratch
│   ├── 📄 KE_HOACH_NOTEBOOK_V5_CELL_BY_CELL.md         # [CHUẨN V5] Kế hoạch chi tiết 10 cells tối ưu Kaggle 2x T4
│   ├── 📄 KIENTRUC_LOGIC_DELTALAB_E2ESPOT.md          # Thiết kế kiến trúc & luồng logic v4
│   ├── 📄 KE_HOACH_NOTEBOOK_CELL_BY_CELL.md           # Kế hoạch chi tiết notebook v4
│   ├── 📄 GIAI_MA_NHAN_SOCCERNET_CAPTION_VA_DELTALAB_GOC.md # Giải phẫu nhãn SoccerNet và logic DeLTA gốc
│   ├── 📄 GIAI_PHAU_DELTALAB_GOC_VA_DANH_GIA_CHO_E2ESPOT_V5.md # Đánh giá DeLTA gốc cho E2E-Spot v5
│   ├── 📄 TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md # Tổng hợp lỗi dữ liệu v3-v4, giải phẫu NMS & bài học
│   ├── 📄 PHAN_TICH_SO_SANH_BAIDU_VS_E2ESPOT_FEATURES.md # Báo cáo chuyên sâu đối sánh đặc trưng Baidu vs E2E-Spot
│   └── 📄 E2E_SPOT_FEATURE_EXTRACTION_PLAN.md          # Kế hoạch & nguyên lý trích xuất Zero-Disk Footprint
│
├── 📁 notebooks/                                   # Toàn bộ Jupyter Notebooks theo từng phiên bản (v1 -> v6)
│   ├── 📓 06_Colab_E2ESpot_Module2_ChannelResampler_Captioning.ipynb # [PHIÊN BẢN CHÍNH THỨC v6 - Colab] Channel-Resampler + GPT-2
│   ├── 📓 06_E2ESpot_Module2_ChannelResampler_Captioning.ipynb       # [PHIÊN BẢN CHÍNH THỨC v6 - Kaggle Dual-GPU]
│   ├── 📓 06_Check_SoccerNet_Label_Distribution.ipynb                # Kiểm tra phân phối nhãn sự kiện SoccerNet
│   ├── 📓 05_DeLTA_E2ESpot_Clean_TwoStage_v5.ipynb     # [Bản thử nghiệm v5] Two-Stage From Scratch, Gaussian NMS
│   ├── 📓 04_DeLTA_E2ESpot_Clean_Architecture.ipynb    # [Bản thử nghiệm v4] Clean Architecture, Full GPT-2, Focal Loss
│   ├── 📓 03_DeLTA_Lab_E2ESpot_FullGrid_LoRA_Benchmark.ipynb # Đánh giá Full Grid Search LoRA visual adapter (v3)
│   ├── 📓 02_DeLTA_Lab_E2ESpot_Latency_and_Benchmark.ipynb   # Đánh giá độ trễ (latency), FLOPs & benchmark DVC (v2)
│   ├── 📓 01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb # Phân tích tương quan Cosine/CKA Baidu vs E2E-Spot (v1)
│   └── 📓 E2E_Spot_Feature_Extractor_Kaggle.ipynb      # Notebook trích xuất đặc trưng E2E-Spot từ video thô 224p
│
├── 📁 scripts/                                     # Scripts tự động sinh & kiểm tra AST cho Notebooks
│   ├── 🐍 build_06_colab_notebook.py                   # [SCRIPT V6 COLAB] Tự động biên dịch Notebook v6 Colab
│   ├── 🐍 build_06_clean_notebook.py                   # [SCRIPT V6 KAGGLE] Tự động biên dịch Notebook v6 Kaggle
│   ├── 🐍 build_05_clean_notebook.py                   # [SCRIPT V5] Tự động biên dịch & AST test Notebook v5
│   ├── 🐍 build_04_clean_notebook.py                   # Script sinh notebook Clean Architecture v4
│   ├── 🐍 build_03_optimized_notebook.py               # Script sinh notebook benchmark LoRA tối ưu v3
│   ├── 🐍 build_deltalab_e2espot_notebook.py           # Script sinh notebook benchmark latency & pipeline v2
│   ├── 🐍 build_e2espot_kaggle_notebook.py             # Script sinh notebook trích xuất đặc trưng
│   ├── 🐍 build_label_audit_notebook.py                # Script sinh notebook kiểm tra phân phối nhãn
│   └── 🐍 build_similarity_notebook.py                 # Script sinh notebook phân tích tương quan đặc trưng v1
│
├── 📁 spot/                                        # Định nghĩa kiến trúc E2E-Spot (RegNet-Y, GSM, Bi-GRU)
├── 📁 e2e-spot-models/                             # Checkpoint tiền huấn luyện (soccer_rny002gsm_gru_rgb)
├── 📁 research/                                    # Bài báo học thuật (PDF) & tài liệu khảo cứu độc lập
└── 📁 result_comparison/                           # Kết quả thực nghiệm tương quan, độ trễ và bảng điểm DVC (v4, v5, v6)
```
```

---

## 🧠 Các Hướng Nghiên Cứu Chính

1. **Zero Disk Footprint Pipeline:**
   * Cơ chế Stream từ Hugging Face $\rightarrow$ Trích xuất trên GPU Kaggle $\rightarrow$ Sync trực tiếp về Hugging Face Hub (`Elysia211/SoccerNet-Caption-E2ESpot-Features`) $\rightarrow$ Xóa ngay video cục bộ. Giữ dung lượng ổ đĩa Kaggle cố định ở mức an toàn.

2. **Phân Tích Tương Quan Baidu vs E2E-Spot:**
   * So sánh biểu diễn không gian giữa Baidu Embeddings (8576 chiều) và E2E-Spot features (736 chiều).
   * Đo lường độ trễ trích xuất: E2E-Spot đạt tốc độ cao gấp nhiều lần, khả thi cho bài toán suy luận trực tiếp từ stream video thực tế.

3. **Tích Hợp Downstream Với DeLTA Lab (Q-Former + GPT-2):**
   * Huấn luyện visual adapter / LoRA để thích ứng đặc trưng 736 chiều của E2E-Spot với không gian ngôn ngữ của LLM.
   * Đánh giá toàn diện độ trễ từng chặng (Feature Extraction $\rightarrow$ Action Spotting $\rightarrow$ Q-Former Pooling $\rightarrow$ GPT-2 Generation).
