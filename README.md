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
├── 📁 model-nghien-cuu/                   # Phân hệ Nghiên cứu Lý thuyết & Khảo cứu Khoa học
│   ├── 📁 literature_review/              # Khảo cứu các nhóm bài báo (Groups 1 - 5), tổng hợp phương pháp
│   │   ├── 📁 architectural_diagram/      # Sơ đồ tư duy kiến trúc mô hình (Mermaid, Draw.io)
│   │   └── 📁 raw-paper/                  # Tài liệu và tóm tắt paper học thuật
│   ├── 📁 overview/                       # Phân tích bài toán, mục tiêu, và EDA dữ liệu SoccerNet-v2
│   ├── 📁 guide/                          # Hướng dẫn tư duy giải quyết vấn đề và tài liệu triển khai
│   └── 📁 src/                            # Mã nguồn thực nghiệm Event Extractor ban đầu
│
├── 📁 Temporally_Aware_Pooling/           # Phân hệ Baseline (CVPR 2023 CVSports)
│   ├── 📄 KAGGLE_PIPELINE_REPORT.md       # Báo cáo kỹ thuật chi tiết tối ưu pipeline chạy trên Kaggle
│   ├── 📄 notebook41657efc28.ipynb        # Kaggle Notebook thực thi toàn bộ pipeline 2 giai đoạn
│   ├── 📄 2304.md                         # Báo cáo phân tích chuyên sâu bài báo gốc
│   ├── 📁 sn-caption/                     # Mã nguồn chuẩn từ SoccerNet (NetVLAD, NetRVLAD, LSTM)
│   └── 📁 SoccerNet_DVC_Submission_and_Results1/ # Kết quả submissions và benchmark chính thức
│
└── 📁 deltalab/                           # Phân hệ Giải pháp DeLTA Lab (SoccerNet Challenge 2024)
    └── 📁 soccernet-caption-deltalab/     # Pipeline Q-Former + NanoGPT (GPT-2) End-to-End
        ├── 📄 main.py                     # Entry point điều phối 4 giai đoạn
        ├── 📄 classifying.py              # Pretrain visual encoder phân loại sự kiện
        ├── 📄 captioning.py               # Huấn luyện mô hình sinh bình luận & DVC inference
        ├── 📄 spotting.py                 # Action Spotting với Multi-class Softmax & NMS
        ├── 📄 model_gpt.py & gpt.py       # Tích hợp NanoGPT với VideoEncoder
        └── 📄 dataset.py                  # Bộ nạp dữ liệu SoccerNet 2024 (Baidu Embeddings 8576d)
```

---

## 🧠 Tổng Quan 2 Giải Pháp Nổi Bật Trong Repo

### 1. Temporally-Aware Feature Pooling (CVPR 2023)
* **Tác giả:** Hassan Mkhallati et al. (University of Surrey & Vrije Universiteit Brussel).
* **Kiến trúc:**
  * **Video Pooling:** Sử dụng các kỹ thuật gom cụm thời gian nâng cao gồm `NetVLAD`, `NetRVLAD`, `MAX++`, `AVG++`, `NetVLAD++`.
  * **Language Model:** Decoder Recurrent Neural Network (LSTM) với cơ chế Teacher Forcing.
* **Cơ chế:** Tách biệt 2 giai đoạn độc lập: Action Spotting (phát hiện mốc sự kiện) $\rightarrow$ Captioning (sinh bình luận dựa trên mốc đã phát hiện).

### 2. DeLTA Lab Solution (SoccerNet 2024 Challenge)
* **Tác giả:** Nhóm nghiên cứu DeLTA Lab.
* **Kiến trúc:**
  * **Visual Encoder / Pooling:** BLIP-2 style `QFormerVideoPooling` (4-layer Transformer Decoder với 8 trainable query tokens).
  * **Language Model:** NanoGPT (`gpt2` 124M hoặc `gpt2-medium` 355M) được huấn luyện **End-to-End** cùng Q-Former (không freeze LLM).
  * **Feature đầu vào:** Baidu Soccer Embeddings (8576 chiều, 1 fps, cửa sổ 30s).
  * **Action Spotting:** Chuyển đổi bài toán phát hiện sự kiện sang phân loại đa lớp (Multi-class Softmax kèm Background) kết hợp Non-Maximum Suppression (NMS threshold = 0.7, window = 30s).
* **Kết quả Benchmark:** Đạt điểm **METEOR ~26**, Bleu-4 ~0.25, CIDEr ~0.495 trên tập Test chính thức.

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

