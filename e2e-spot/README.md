# ⚡ Phân Hệ E2E-Spot & Khảo Sát Đặc Trưng Thực Thời

Phân hệ này tập trung vào nghiên cứu, trích xuất và tích hợp các đặc trưng thị giác từ mô hình **E2E-Spot** (End-to-End Action Spotting - *Spotting Temporally Precise, Fine-Grained Events in Video*, ECCV 2022) thay thế cho bộ đặc trưng đóng Baidu Soccer Embeddings, hướng tới mục tiêu bình luận bóng đá thời gian thực.

---

## 📂 Cấu Trúc Thư Mục

```text
e2e-spot/
├── 📄 README.md                                    # Tài liệu tổng quan phân hệ E2E-Spot (tài liệu này)
├── 📄 E2E_SPOT_FEATURE_EXTRACTION_PLAN.md          # Kế hoạch & nguyên lý trích xuất Zero-Disk Footprint
│
├── 📓 E2E_Spot_Feature_Extractor_Kaggle.ipynb      # Notebook trích xuất đặc trưng E2E-Spot từ video thô 224p
├── 📓 01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb # Phân tích tương quan Cosine/CKA Baidu vs E2E-Spot
├── 📓 02_DeLTA_Lab_E2ESpot_Latency_and_Benchmark.ipynb      # Đánh giá độ trễ (latency), FLOPs & benchmark DVC
├── 📓 03_DeLTA_Lab_E2ESpot_FullGrid_LoRA_Benchmark.ipynb   # Đánh giá Full Grid Search LoRA visual adapter
│
├── 🐍 build_e2espot_kaggle_notebook.py             # Script sinh notebook trích xuất đặc trưng
├── 🐍 build_similarity_notebook.py                 # Script sinh notebook phân tích tương quan đặc trưng
├── 🐍 build_deltalab_e2espot_notebook.py           # Script sinh notebook benchmark latency & pipeline
├── 🐍 build_03_optimized_notebook.py               # Script sinh notebook benchmark LoRA tối ưu
│
├── 📁 spot/                                        # Định nghĩa kiến trúc E2E-Spot (RegNet-Y, GSM, Bi-GRU)
├── 📁 e2e-spot-models/                             # Checkpoint tiền huấn luyện (soccer_rny002gsm_gru_rgb)
└── 📁 result_comparison/                           # Kết quả thực nghiệm tương quan, độ trễ và bảng điểm DVC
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
