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
└── 📁 e2e-spot/                           # PHÂN HỆ 5: TRÍCH XUẤT ĐẶC TRƯNG E2E-SPOT & KIẾN TRÚC V5/V6
    ├── 📄 README.md                       # Hướng dẫn chi tiết phân hệ E2E-Spot
    │
    ├── 📁 docs/                           # Tài liệu kỹ thuật, kiến trúc & kế hoạch chi tiết
    │   ├── 📄 KIENTRUC_LOGIC_DELTALAB_E2ESPOT_V6.md        # [CHUẨN V6] Thiết kế Module 2 Channel-Cross-Attention Resampler + GPT-2
    │   ├── 📄 KE_HOACH_NOTEBOOK_V6_MODULE2_CELL_BY_CELL.md # [CHUẨN V6] Kế hoạch 10 cells Colab T4 / Kaggle 2x T4
    │   ├── 📄 KIENTRUC_LOGIC_DELTALAB_E2ESPOT_V5.md        # [CHUẨN V5] Thiết kế kiến trúc & luồng logic Two-Stage From Scratch
    │   ├── 📄 KE_HOACH_NOTEBOOK_V5_CELL_BY_CELL.md         # [CHUẨN V5] Kế hoạch chi tiết 10 cells tối ưu Kaggle 2x T4
    │   ├── 📄 TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md # Tổng hợp lỗi hệ thống v3-v4, giải phẫu NMS & bài học
    │   ├── 📄 PHAN_TICH_SO_SANH_BAIDU_VS_E2ESPOT_FEATURES.md # Báo cáo chuyên sâu đối sánh đặc trưng Baidu vs E2E-Spot
    │   └── 📄 E2E_SPOT_FEATURE_EXTRACTION_PLAN.md          # Kế hoạch & nguyên lý trích xuất Zero-Disk Footprint
    │
    ├── 📁 notebooks/                      # Jupyter Notebooks thực nghiệm theo từng phiên bản (v1 -> v6, NB1-NB2)
    │   ├── 📓 09_NB1_E2ESpot_Baseline_and_BranchA.ipynb # [THỰC NGHIỆM MỚI] Baseline B0_full + Nhánh A Action Spotting (9 models)
    │   ├── 📓 10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb # [THỰC NGHIỆM MỚI] Nhánh B Captioning + Cross-DVC Integration
    │   ├── 📓 06_Colab_E2ESpot_Module2_ChannelResampler_Captioning.ipynb # [PHIÊN BẢN CŨ v6 - Colab] Channel-Resampler + GPT-2
    │   ├── 📓 06_E2ESpot_Module2_ChannelResampler_Captioning.ipynb       # [PHIÊN BẢN CHÍNH THỨC v6 - Kaggle Dual-GPU]
    │   ├── 📓 06_Check_SoccerNet_Label_Distribution.ipynb                # Kiểm tra phân phối nhãn sự kiện SoccerNet
    │   ├── 📓 05_DeLTA_E2ESpot_Clean_TwoStage_v5.ipynb     # [Bản thử nghiệm v5] Two-Stage From Scratch, Gaussian NMS
    │   ├── 📓 04_DeLTA_E2ESpot_Clean_Architecture.ipynb    # [Bản thử nghiệm v4] Clean Architecture, Full GPT-2, Focal Loss
    │   ├── 📓 03_DeLTA_Lab_E2ESpot_FullGrid_LoRA_Benchmark.ipynb # Thử nghiệm Grid Search LoRA visual adaptation (v3)
    │   ├── 📓 02_DeLTA_Lab_E2ESpot_Latency_and_Benchmark.ipynb   # Đánh giá độ trễ, FPS và tài nguyên suy luận (v2)
    │   ├── 📓 01_Feature_Similarity_Analysis_Baidu_vs_E2ESpot.ipynb # Phân tích tương quan Cosine/CKA Baidu vs E2E-Spot (v1)
    │   └── 📓 E2E_Spot_Feature_Extractor_Kaggle.ipynb      # Notebook trích xuất feature từ video 224p (Zero-Disk)
    │
    ├── 📁 scripts/                        # Scripts tự động sinh & kiểm tra AST cho Notebooks
    │   ├── 🐍 build_06_colab_notebook.py  # [SCRIPT V6 COLAB] Tự động biên dịch Notebook v6 Colab
    │   ├── 🐍 build_06_clean_notebook.py  # [SCRIPT V6 KAGGLE] Tự động biên dịch Notebook v6 Kaggle
    │   ├── 🐍 build_05_clean_notebook.py  # [SCRIPT V5] Tự động biên dịch & AST test Notebook v5
    │   └── 🐍 ... (build_04, build_03, build_deltalab, build_label_audit, build_similarity, build_e2espot)
    │
    ├── 📁 spot/                           # Module kiến trúc mạng E2E-Spot (RegNet-Y + GSM + Bi-GRU)
    ├── 📁 e2e-spot-models/                # Checkpoint tiền huấn luyện (soccer_rny002gsm_gru_rgb)
    ├── 📁 research/                       # Bài báo học thuật (PDF) & tài liệu khảo cứu độc lập
    └── 📁 result_comparison/              # Kết quả đối chiếu tương quan đặc trưng, độ trễ và các đợt benchmark (v4, v5, v6)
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

### 4. Đột Phá Kiến Trúc v4 Clean & Đặc Trưng Thực Thời (DeLTA Lab + E2E-Spot)
* **Mục tiêu:** Thoát khỏi sự phụ thuộc vào đặc trưng đóng trích xuất sẵn (Baidu Embeddings 8576d) bằng việc tích hợp đặc trưng thời gian thực **E2E-Spot (736d, 2 FPS)**, hướng tới hệ thống bình luận trực tiếp từ stream video thực tế.
* **Các đột phá và bài học cốt lõi trong phiên bản v4 Clean:**
  * **Giải quyết tận gốc lỗi lệch nhãn (Data Alignment)**: Xây dựng bảng ánh xạ `CAPTION_EVENT_MAP` bao phủ 100% các icon tag chữ thường trong `Labels-caption.json` (`corner`, `y-card`, `r-card`, `soccer-ball`, `penalty`, `substitution`, `""`), khắc phục hoàn toàn lỗi bỏ sót nhãn âm thầm trong v3 và lỗi case-sensitivity làm sụt Loss về 0.0000.
  * **Tối ưu hóa Full Video Grid Slicing 30s**: Lát cắt 30s không chồng lấn (`stride=30s = 60 frames`), tạo ra ~50,000 clips tập Train (~780 batches ở batch 64), rút ngắn thời gian huấn luyện từ 8 phút/epoch xuống còn **~50 giây/epoch** trên 2x Tesla T4 GPUs.
  * **Đầu phân loại Two-Stage MLP Head & Focal Loss**: `Linear(6144, 512) -> LayerNorm -> GELU -> Dropout -> Linear(512, 18)` kết hợp `MultiClassFocalLoss(gamma=2.0, alpha_0=0.25)` triệt tiêu 99% gradient của Background dễ, nâng cao khả năng định vị sự kiện khó.
  * **Full Finetuned GPT-2 không LoRA**: Nạp 100% trọng số ngôn ngữ từ Baidu `result2` (40.000 câu bình luận). Khối `E2ESpotAdapter` đạt điểm hội tụ tự nhiên ngay từ Epoch 1-2; lưu vết an toàn bằng cơ chế **Best Checkpoint Tracking** kết hợp giải mã **Greedy Decoding (`top_k=1`)** để đạt điểm số BLEU-4, METEOR, CIDEr cao nhất.
  * **Đo độ trễ thực nghiệm minh bạch ($M_0 \to M_5$)**: Đo đạc chính xác thời gian thực thi từng module trên tập Test, cộng $M_0 = 90.0$s (giới hạn trích xuất vector từ video thô trên 1 trận 90 phút), cho ra tổng độ trễ toàn hệ thống chỉ **~91.5 giây** (~1.5 phút / trận 90 phút).
* **Tài liệu tham khảo chuyên sâu**: Xem chi tiết tại [TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/TONG_HOP_LOI_V3_V4_VA_BAI_HOC_KINH_NGHIEM.md) và [KIENTRUC_LOGIC_DELTALAB_E2ESPOT.md](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/KIENTRUC_LOGIC_DELTALAB_E2ESPOT.md).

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

