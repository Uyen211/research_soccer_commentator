# 🏆 Phân Hệ DeLTA Lab (SoccerNet 2024 DVC-1 Winner)

Thư mục này chứa toàn bộ mã nguồn, tài liệu, kịch bản tạo notebook tự động và kết quả thực nghiệm của giải pháp **DeLTA Lab** — mô hình đạt thành tích xuất sắc tại cuộc thi **SoccerNet 2024 Challenge (Dense Video Captioning Task)**.

---

## 📂 Cấu Trúc Thư Mục

```text
deltalab/
├── 📄 README.md                                    # Hướng dẫn chi tiết phân hệ DeLTA Lab (tài liệu này)
│
├── 📓 DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb     # Notebook Jupyter hoàn chỉnh chạy trực tiếp trên Kaggle GPU Free
├── 🐍 build_deltalab_kaggle_notebook.py            # Script tự động tạo, kiểm tra AST và đồng bộ notebook Kaggle
│
├── 📁 soccernet-caption-deltalab/                  # Mã nguồn gốc từ GitHub của nhóm tác giả DeLTA Lab
│   ├── 📄 main.py                                  # Entry point điều phối 4 giai đoạn
│   ├── 📄 classifying.py                           # Huấn luyện phân loại sự kiện (Giai đoạn 1)
│   ├── 📄 captioning.py                            # Huấn luyện End-to-End Captioning & DVC Inference
│   ├── 📄 spotting.py                              # Huấn luyện Action Spotting đa lớp & NMS
│   ├── 📄 model.py & model_gpt.py                  # Kiến trúc VideoEncoder, Video2Spot, Video2CaptionGPT
│   ├── 📄 gpt.py                                   # Kiến trúc NanoGPT tích hợp Visual Prefix Concatenation
│   ├── 📄 netvlad.py                               # Các khối pooling: QFormerVideoPooling, NetVLAD
│   └── 📄 dataset.py                               # Dataloaders cho SoccerNet-Caption (Baidu Embeddings 8576d)
│
└── 📁 result2/                                      # Kết quả submission và đánh giá chính thức
    └── 📁 deltalab_gpt2/
        ├── 📄 official_evaluation_results.json     # Bảng điểm chính thức 12 chỉ số của pipeline
        ├── 📁 outputs/                             # Chi tiết dự đoán Spotting & Captioning (98 trận test)
        ├── 📦 results_spotting_test.zip            # File nén nộp bài nhánh Spotting
        └── 📦 results_dense_captioning_test.zip    # File nén nộp bài nhánh DVC hoàn chỉnh
```

---

## 🧠 Điểm Đột Phá Trong Kiến Trúc DeLTA Lab

1. **Q-Former Video Pooling (BLIP-2 Style):**
   * Sử dụng 4 lớp `TransformerDecoderLayer` ($D = 512$, 8 attention heads) với **8 learnable query tokens**.
   * Nén đặc trưng video Baidu Embeddings ($30 \times 8576$) thành 8 visual tokens cô đọng đại diện cho toàn bộ cửa sổ 30 giây.
2. **Visual Prefix Concatenation & End-to-End Fine-Tuning:**
   * 8 visual query tokens được chiếu qua một tầng tuyến tính lên chiều không gian embedding của GPT-2 ($D = 768$) và ghép trực tiếp làm tiền tố chuỗi (Visual Prefix) trước chuỗi token văn bản:
     $$\text{Input Embedding} = [\text{Visual Query Tokens}_{1..8} \, ; \, \text{Text Tokens}_{1..L}]$$
   * Không đóng băng LLM (Unfrozen GPT-2), toàn bộ mạng được cập nhật đồng thời qua hàm mất mát Cross-Entropy.
3. **Multi-class Softmax Action Spotting & High-Confidence NMS:**
   * Chuyển đổi bài toán phát hiện sự kiện từ phân loại nhị phân độc lập sang **Softmax 18 lớp** (Lớp 0: Nền/Background, Lớp 1..17: Sự kiện bóng đá).
   * Áp dụng thuật toán Non-Maximum Suppression (NMS) với ngưỡng độ tự tin cao $\ge 0.7$ trong cửa sổ 30 giây, loại bỏ triệt để các đề xuất nhiễu và bóng chết.

---

## 🚀 Hướng Dẫn Sử Dụng Notebook Trên Kaggle GPU Free

### Cách 1: Tải trực tiếp notebook lên Kaggle
1. Tải tệp [DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/deltalab/DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb) lên Kaggle Notebooks.
2. Cấu hình Accelerator: **GPU P100** hoặc **GPU T4 x 2**.
3. Bật kết nối Internet (để tải thư viện và pretrained weights GPT-2 từ Hugging Face).
4. Nhấn **Run All**. Toàn bộ 18 cells sẽ tự động:
   * Cài đặt môi trường, cấu hình bộ đệm staging.
   * Xử lý dữ liệu On-Demand với bộ nhớ RAM cố định $< 300$ MB.
   * Tự động lưu và phục hồi **Best Checkpoint** sau mỗi giai đoạn.
   * Xuất bản bảng điểm chính thức đúng chuẩn 12 chỉ số của SoccerNet Benchmark.

### Cách 2: Tự động tái tạo notebook từ script generator
Nếu bạn có thay đổi về kiến trúc hoặc tham số trong mã nguồn:
```bash
# Chạy script generator để biên dịch lại notebook và kiểm tra cú pháp AST tự động:
python deltalab/build_deltalab_kaggle_notebook.py
```
Script sẽ tự động kiểm tra cú pháp, loại bỏ code trùng lặp, tối ưu hóa các chuỗi ký tự thoát và xuất xưởng file notebook hoàn chỉnh.

---

## 📊 12 Chỉ Số Đánh Giá Chuẩn Xuất Bản Tại Cell 17

$$\begin{array}{|l|l|c|}
\hline
\textbf{Phân Hệ / Nhánh Đánh Giá} & \textbf{Chỉ Số Đánh Giá (Metric)} & \textbf{Ký Hiệu Chuẩn} \\
\hline
\text{[1] Action Spotting (Độc lập, NMS} \ge 0.7\text{)} & \text{Spotting mAP@5 (\%)} & \text{mAP@5} \\
& \text{Spotting mAP@30 (\%)} & \text{mAP@30} \\
& \text{Spotting mAP@60 (\%)} & \text{mAP@60} \\
\hline
\text{[2] Captioning trên Ground-Truth spots} & \text{Captioning B@4 (GT)} & \text{Bleu\_4} \\
& \text{Captioning M (GT)} & \text{METEOR} \\
& \text{Captioning R (GT)} & \text{ROUGE\_L} \\
& \text{Captioning C (GT)} & \text{CIDEr} \\
\hline
\text{[3] Single-Anchored DVC Pipeline (@ 30s)} & \text{SDVC B@4@30} & \text{Bleu\_4@30} \\
& \text{SDVC M@30} & \text{METEOR@30} \\
& \text{SDVC R@30} & \text{ROUGE\_L@30} \\
& \text{SDVC C@30} & \text{CIDEr@30} \\
& \text{SODA\_c} & \text{SODA\_c} \\
\hline
\end{array}$$

