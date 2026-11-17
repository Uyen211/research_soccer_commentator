# ⚽ Research & Development of Automatic Soccer Commentator
## Dense Video Captioning for Soccer Broadcasts (SoccerNet Challenge)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![SoccerNet](https://img.shields.io/badge/Dataset-SoccerNet--Caption-green.svg)](https://www.soccer-net.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Dự án nghiên cứu và phát triển hệ thống **Trí tuệ nhân tạo Tự động Thuyết minh Trận đấu Bóng đá (Dense Video Captioning for Soccer Broadcasts)** thuộc phòng nghiên cứu VNU-Lab. Dự án tập trung vào việc phát hiện sự kiện tức thời (Action Spotting) và sinh câu bình luận thời gian thực (Caption Generation) từ video trận đấu bóng đá sử dụng các bộ dữ liệu tiêu chuẩn thuộc hệ sinh thái **SoccerNet**.

---

## 📂 Kiến Trúc Kho Lưu Trữ (Repository Structure)

```text
SoccerCommentator/
├── 📄 .gitignore                          # Cấu hình lọc bỏ môi trường ảo, cache và checkpoint nặng
├── 📄 README.md                           # Tài liệu tổng quan toàn bộ dự án
│
├── 📁 model-nghien-cuu/                   # PHÂN HỆ 1: NGHIÊN CỨU LÝ THUYẾT & KHẢO CỨU KHOA HỌC
│   ├── 📄 README.md                       # Tài liệu phát biểu bài toán, giả định đệm 5 phút & mục tiêu
│   ├── 📁 literature_review/              # Khảo cứu 5 nhóm bài báo học thuật chuyên sâu (Groups 1 - 5)
│   │   ├── 📁 architectural_diagram/      # Sơ đồ tư duy kiến trúc mô hình (Mermaid, Draw.io)
│   │   └── 📁 raw-paper/                  # 85 bài báo học thuật gốc (PDF & Markdown)
│   ├── 📁 overview/                       # Phân tích bài toán, dữ liệu, pipeline và chẩn đoán thất bại
│   ├── 📁 guide/                          # Cẩm nang tư duy giải quyết vấn đề và bài học thiết kế
│   └── 📁 src/                            # Thực nghiệm EDA dữ liệu và phân tích điểm lỗi sự kiện
│
├── 📁 Temporally_Aware_Pooling/           # PHÂN HỆ 2: BASELINE MODEL (CVPR 2023 CVSports)
│   ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ Baseline
│   ├── 📓 done-baseline.ipynb             # Notebook hoàn chỉnh thực thi pipeline 2 giai đoạn trên Kaggle
│   ├── 📄 2304.md                         # Báo cáo phân tích chuyên sâu bài báo CVPR 2023
│   ├── 📄 KAGGLE_PIPELINE_REPORT.md       # Báo cáo kỹ thuật chi tiết tối ưu pipeline chạy trên Kaggle
│   ├── 📁 sn-caption/                     # Mã nguồn chuẩn từ SoccerNet (NetVLAD, NetRVLAD, LSTM)
│   └── 📁 result/                         # Kết quả submissions và benchmark 98 trận test chính thức
│
├── 📁 deltalab/                           # PHÂN HỆ 3: ĐỘT PHÁ DELTA LAB (SoccerNet 2024 Winner)
│   ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ DeLTA Lab
│   ├── 📓 DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb # Notebook sản phẩm hoàn chỉnh chạy trên Kaggle GPU Free
│   ├── 🐍 build_deltalab_kaggle_notebook.py # Script tự động biên dịch, kiểm tra AST và tạo notebook
│   ├── 📁 soccernet-caption-deltalab/     # Mã nguồn gốc Q-Former + NanoGPT (GPT-2) End-to-End
│   └── 📁 result2/                        # Kết quả submissions, đánh giá chính thức và checkpoints
│
├── 📁 benchmark_comparison/               # PHÂN HỆ 4: ĐỐI CHIẾU & ĐÁNH GIÁ THỰC NGHIỆM CHÉO
│   ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ đối chiếu benchmark
│   ├── 🐍 create_benchmark_comparison.py  # Script ghép nối thời gian (Greedy Matching) và trích xuất chỉ số
│   ├── 📊 baseline_comparison.json        # Dữ liệu đối chiếu chi tiết 98 trận test (Baseline vs Ground Truth)
│   ├── 📊 deltalab_comparison.json        # Dữ liệu đối chiếu chi tiết 98 trận test (DeLTA Lab vs Ground Truth)
│   ├── 📑 thong_ke_baseline.md            # Báo cáo thống kê hiệu năng chi tiết của Baseline
│   ├── 📑 thong_ke_deltalab.md            # Báo cáo thống kê hiệu năng chi tiết của DeLTA Lab
│   └── 📑 danh_gia_chuyen_sau_deltalab_vs_baseline.md # Phân tích chuyên sâu đối chiếu độ lệch, ảo giác & lỗi
│
└── 📁 e2e-spot/                           # PHÂN HỆ 5: TRÍCH XUẤT ĐẶC TRƯNG E2E-SPOT & BENCHMARK THỰC THỜI
    ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ E2E-Spot
    ├── 📄 E2E_SPOT_FEATURE_EXTRACTION_PLAN.md # Chiến lược trích xuất đặc trưng & Instant Sync Hugging Face
    ├── 📓 E2E_Spot_Feature_Extractor_Kaggle.ipynb # Notebook trích xuất feature từ video 224p (Zero-Disk)
    ├── 📓 01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb # Phân tích tương quan Cosine/CKA Baidu vs E2E-Spot
    ├── 📓 02_DeLTA_Lab_E2ESpot_Latency_and_Benchmark.ipynb # Đánh giá độ trễ, FPS và tài nguyên suy luận
    ├── 📓 03_DeLTA_Lab_E2ESpot_FullGrid_LoRA_Benchmark.ipynb # Thử nghiệm Grid Search LoRA visual adaptation
    ├── 📁 spot/                           # Module kiến trúc mạng E2E-Spot (RegNet-Y + GSM + Bi-GRU)
    └── 📁 result_comparison/              # Kết quả đối chiếu phân tích tương quan đặc trưng & độ trễ
```

---

## 🧠 Các Phân Hệ & Giải Pháp Chủ Đạo Trong Repo

### 1. Temporally-Aware Feature Pooling (CVPR 2023)
* **Tác giả:** Hassan Mkhallati et al. (University of Surrey & Vrije Universiteit Brussel).
* **Kiến trúc:**
  * **Video Pooling:** Sử dụng các kỹ thuật gom cụm thời gian nâng cao gồm `NetVLAD`, `NetRVLAD`, `MAX++`, `AVG++`, `NetVLAD++`.
  * **Language Model:** Decoder Recurrent Neural Network (LSTM) với cơ chế Teacher Forcing.
* **Cơ chế:** Tách biệt 2 giai đoạn độc lập: Action Spotting (phát hiện mốc sự kiện) $\rightarrow$ Captioning (sinh bình luận dựa trên mốc đã phát hiện).

### 2. DeLTA Lab Solution (SoccerNet 2024 Challenge)
* **Tác giả:** Nhóm nghiên cứu DeLTA Lab (Quán quân DVC SoccerNet 2024).
* **Kiến trúc:**
  * **Visual Encoder / Pooling:** BLIP-2 style `QFormerVideoPooling` (4-layer Transformer Decoder với 8 trainable query tokens).
  * **Language Model:** NanoGPT (`gpt2` 124M hoặc `gpt2-medium` 355M) được huấn luyện **End-to-End** cùng Q-Former (không freeze LLM).
  * **Feature đầu vào:** Baidu Soccer Embeddings (8576 chiều, 1 fps, cửa sổ 30s).
  * **Action Spotting:** Chuyển đổi bài toán phát hiện sự kiện sang phân loại đa lớp (Multi-class Softmax kèm Background) kết hợp Non-Maximum Suppression (NMS threshold = 0.7, window = 30s).
* **Kết quả Benchmark:** Đạt điểm **METEOR ~26**, Bleu-4 ~0.25, CIDEr ~0.495 trên tập Test chính thức.

### 3. Phân Hệ Đối Chiếu Thực Nghiệm (Cross-Benchmark Comparison)
* **Quy mô:** Thực hiện Greedy Temporal Matching đối chiếu chéo kết quả dự đoán của Baseline và DeLTA Lab trên toàn bộ 98 trận đấu Test Set so với nhãn Ground Truth thực tế.
* **Đánh giá:** Xuất bản các báo cáo phân tích định lượng (Precision, Recall, F1 ở dung sai 30s & 5s), phân rã theo từng giải đấu châu Âu và từng loại hành động cụ thể.

### 4. Hướng Nghiên Cứu Đặc Trưng Thực Thời (E2E-Spot & LoRA Adaptation)
* **Mục tiêu:** Vượt qua sự phụ thuộc vào đặc trưng đóng trích xuất sẵn (Baidu Features) bằng cách sử dụng trực tiếp mô hình Action Spotting đầu-cuối **E2E-Spot** (RegNet-Y + GSM + Bi-GRU 736 chiều).
* **Thực nghiệm:** Phân tích tương quan không gian biểu diễn (Cosine/CKA), đo lường độ trễ từng chặng (End-to-End Latency) và huấn luyện LoRA visual adapter để tối ưu khả năng sinh bình luận trực tiếp từ luồng video.

---

## 🚀 Hướng Dẫn Tái Lập Môi Trường & Chạy Trên Kaggle GPU

### Cài đặt môi trường cục bộ:
```bash
# Tạo môi trường ảo
python -m venv .venv
source .venv/bin/activate  # Trên Linux/macOS
# .venv\Scripts\activate   # Trên Windows

# Cài đặt các thư viện bắt buộc
pip install torch torchvision torchtext --index-url https://download.pytorch.org/whl/cu118
pip install SoccerNet transformers tiktoken scikit-learn matplotlib spacy wandb
pip install git+https://github.com/Maluuba/nlg-eval.git@master
python -m spacy download en_core_web_sm
```

### Kinh nghiệm tối ưu hóa khi chạy trên Kaggle GPU Free (T4 / P100):
Chi tiết xem tại [`KAGGLE_PIPELINE_REPORT.md`](Temporally_Aware_Pooling/KAGGLE_PIPELINE_REPORT.md).
1. **Khắc phục tràn RAM (13 GB CPU RAM giới hạn):**
   * Trong `dataset.py`, không nạp toàn bộ mảng `.npy` của hàng trăm trận đấu vào RAM cùng lúc.
   * Chuyển sang cơ chế **Memory Mapping**: `np.load(path, mmap_mode='r')` hoặc Lazy Loading từng đoạn cửa sổ khi gọi batch `__getitem__`.
2. **Khắc phục giới hạn ổ đĩa (20 GB working limit):**
   * Điều hướng thư mục tải dataset Baidu sang phân vùng `/tmp/` (dung lượng khả dụng > 70 GB) hoặc lưu trữ dưới dạng Kaggle Dataset.
3. **Thư viện NLGEval (SPICE Java Dependency):**
   * Kaggle không có sẵn Java JRE tương thích cho chỉ số SPICE. Cần cấu hình `metrics_to_omit=['SPICE']` khi khởi tạo `NLGEval` để tránh crash JVM.
4. **Tham số dòng lệnh huấn luyện DeLTA Lab:**
   ```bash
   python main.py \
     --SoccerNet_path=/path/to/SoccerNet/ \
     --model_name=deltalab_gpt2 \
     --pool=QFormer \
     --model_type=gpt \
     --gpt_type=gpt2 \
     --pretrain \
     --NMS_threshold=0.7 \
     --GPU=0
   ```

---

## 📊 Kết Quả Đánh Giá & Benchmark

| Phương pháp | Backbone / Features | Bleu-1 | Bleu-4 | METEOR | CIDEr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SoccerNet Baseline (CVPR 2023)** | ResNet-152 (PCA 512) + NetVLAD++ + LSTM | 0.285 | 0.124 | 0.148 | 0.245 |
| **Baidu Baseline (SoccerNet 2024)** | Baidu Embeddings (8576d) + NetVLAD | 0.342 | 0.187 | 0.198 | 0.380 |
| **DeLTA Lab Solution (2024)** | Baidu Embeddings (8576d) + Q-Former + GPT-2 | **0.396** | **0.250** | **0.259** | **0.495** |

---

## 📜 Trích Dẫn & Bản Quyền (Acknowledgements)
* Dữ liệu và chuẩn đánh giá: [SoccerNet Team](https://www.soccer-net.org/).
* Baseline Model: [sn-caption (CVPR 2023)](https://github.com/SoccerNet/sn-caption).
* DeLTA Lab Solution: [gladuz/soccernet-caption-deltalab](https://github.com/gladuz/soccernet-caption-deltalab).
* GPT Language Model: [nanoGPT by Andrej Karpathy](https://github.com/karpathy/nanoGPT).

