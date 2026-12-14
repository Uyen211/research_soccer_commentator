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
└── 📁 e2e-spot/                           # PHÂN HỆ 5: E2E-SPOT CHUẨN, FULL 50-EPOCH DVC & GAP-FILL BASELINE
    ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ E2E-Spot
    │
    ├── 📁 docs/                           # Tài liệu kỹ thuật, kiến trúc, đánh giá & nhật ký
    │   ├── 📁 01_feature_analysis/        # Trích xuất chuẩn (`conv1`, `25/12 FPS`), Giải phẫu V2 & Cửa sổ thời gian
    │   ├── 📁 02_deltalab_baseline/       # Giải mã nhãn SoccerNet-Caption & phân tích code gốc DeLTA Lab
    │   ├── 📁 03_captioning_architecture/ # Thiết kế kiến trúc, đánh giá `final-full-50ep` & Pipeline Gap-Fill Baseline V1
    │   ├── 📁 04_activity_logs/           # Nhật ký làm việc, rà soát lỗi & tối ưu thực nghiệm theo ngày
    │   └── 📁 archive_v3_v6/              # Lưu trữ thử nghiệm cũ (chỉ tham khảo hạn chế)
    │
    ├── 📁 notebooks/                      # Jupyter Notebooks thực nghiệm & triển khai Kaggle (2x T4)
    │   ├── 📓 12_GapFill_Baseline_Test_and_VideoDemo.ipynb # [MỚI] Điền khoảng trống 98 trận Test & Render Video Demo (.mp4)
    │   ├── 📓 11_Final_Full_50Ep_E2ESpot_DVC.ipynb         # [CHÍNH THỨC] Train Full 50 epochs + End-to-End DVC + Latency Benchmark
    │   ├── 📓 09_NB1_E2ESpot_Baseline_and_BranchA.ipynb    # Baseline B0_full + Nhánh A Action Spotting (9 models)
    │   ├── 📓 10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb    # Nhánh B Captioning + Cross-DVC Integration (3x3)
    │   ├── 📓 00_DeLTA_Lab_E2ESpot_Original_Baseline.ipynb # Mốc đối chứng B0_full
    │   └── 📓 E2E_Spot_Feature_Extractor_Kaggle.ipynb      # Notebook trích xuất feature chuẩn từ video 224p (Zero-Disk)
    │
    ├── 📁 scripts/                        # Scripts tự động sinh & kiểm tra AST cho Notebooks
    │   ├── 🐍 build_gap_fill_baseline_notebook.py # Biên dịch Notebook 12 (Gap-Fill Baseline + Video Demo)
    │   ├── 🐍 build_final_full_notebook.py        # Biên dịch Notebook 11 (Final Full 50-Epoch + DVC)
    │   └── 🐍 ... (build_nb1, build_nb2, build_b0, build_deltalab, build_e2espot)
    │
    ├── 📁 spot/                           # Module kiến trúc mạng E2E-Spot (RegNet-Y + GSM + Bi-GRU)
    ├── 📁 e2e-spot-models/                # Checkpoint tiền huấn luyện (soccer_rny002gsm_gru_rgb)
    ├── 📁 research/                       # Bài báo học thuật (PDF) & nghiên cứu điền khoảng trống (`nghien_cuu_dien_khoang_trong_captioning/`)
    └── 📁 result_comparison/              # Kết quả đối chiếu tương quan đặc trưng, độ trễ & mô hình `SoccerNet-DeLTA-E2ESpot-Models`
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

### 4. Thử Nghiệm Tích Hợp DeLTA Lab + E2E-Spot (Các phiên bản đầu v3–v6 & Chuẩn hóa mới)

> [!WARNING]
> **Cảnh báo tham khảo (v3–v6 là các bản thử nghiệm cũ chứa nhiều lỗi code & logic):**
> Các phiên bản `v3` đến `v6` (lưu tại [`e2e-spot/docs/archive_v3_v6/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/archive_v3_v6)) đều chạy trên **feature trích xuất sai** (gắn nhầm GSM tại `conv2` rớt 40.7% trọng số, làm tròn `FPS=2.0` gây trôi 108s cuối hiệp) và tồn tại các **lỗi code/logic nghiêm trọng**:
> - **v3:** Lệch ánh xạ nhãn âm thầm (`"y-card"`, `"soccer-ball"` bị bỏ qua), mất >80% mẫu dương.
> - **v4:** Dùng `max_pool1d` gây bùng nổ 152 sự kiện/trận + Mode Collapse 96.7% (chỉ lặp 2 câu).
> - **v5:** Q-Former 30s làm mờ xung va chạm gây "vách đá NMS" (Recall rơi 53 lần ở $\tau=0.50$) + Mode Collapse 76.8%.
> - **v6:** Dùng 1 frame đơn lẻ gây Vocabulary Collapse (`Distinct-2 = 1.46%`) và dùng công thức TF-IDF `* 10.0` tự viết gây ảo giác điểm CIDEr (`1.037`).
>
> **Không tái sử dụng code/kết quả v3–v6.** Hệ thống chuẩn hiện tại sử dụng feature trích xuất đúng (`conv1`, `25/12 FPS`), tài liệu kiến trúc tại [`e2e-spot/docs/03_captioning_architecture/`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture) và chuỗi notebook [`09_NB1`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb) $\to$ [`10_NB2`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb) $\to$ [`11_Final_Full_50Ep`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/11_Final_Full_50Ep_E2ESpot_DVC.ipynb) $\to$ [`12_GapFill_Baseline_Test_and_VideoDemo`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/12_GapFill_Baseline_Test_and_VideoDemo.ipynb). Chi tiết lộ trình đọc xem tại [`HUONG_DAN_DOC_DU_AN.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/HUONG_DAN_DOC_DU_AN.md).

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

