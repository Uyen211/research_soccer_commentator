# ⏱️ Phân Hệ Baseline: Temporally-Aware Feature Pooling (CVPR 2023)

Thư mục này chứa mã nguồn, tài liệu khảo cứu chuyên sâu và notebook tái hiện giải pháp Baseline chuẩn của bài toán **Dense Video Captioning for Soccer Broadcasts** được công bố tại hội nghị CVPR 2023 (CVSports Workshop).

* **Bài báo gốc:** *Temporally-Aware Feature Pooling for Dense Video Captioning* (Hassan Mkhallati et al.)
* **Mã nguồn gốc:** [SoccerNet/sn-caption](https://github.com/SoccerNet/sn-caption)

---

## 📂 Cấu Trúc Thư Mục

```text
Temporally_Aware_Pooling/
├── 📄 README.md                            # Hướng dẫn chi tiết phân hệ Baseline (tài liệu này)
├── 📄 2304.md                              # Báo cáo phân tích chuyên sâu nội dung bài báo khoa học CVPR 2023
├── 📄 KAGGLE_PIPELINE_REPORT.md            # Báo cáo kỹ thuật chi tiết các giải pháp tối ưu chạy trên Kaggle GPU Free
├── 📓 done-baseline.ipynb                  # Notebook hoàn chỉnh đã thực thi toàn bộ pipeline và lưu kết quả
│
├── 📁 sn-caption/                          # Clone mã nguồn chính thức từ ban tổ chức SoccerNet
│   ├── 📁 Benchmarks/                      # Mã nguồn Temporal Pooling, Action Spotting, Captioning
│   ├── 📁 Evaluation/                      # Thư viện đánh giá chính thức (ActionSpotting, DVC)
│   └── 📄 README.md                        # Hướng dẫn gốc của SoccerNet
│
└── 📁 result/                              # Toàn bộ kết quả thực nghiệm và submission chính thức
    ├── 📄 extract_all_submissions.py       # Script giải nén các tệp zip submission ra từng trận đấu
    ├── 📁 SoccerNet_DVC_Submission_and_Results/           # Thư mục chứa trọng số và các file nén nộp bài
    └── 📁 SoccerNet_DVC_baidu-NetVlad-scratch_Full_Submission/ # Kết quả dự đoán chi tiết từng trận đấu
```

---

## 🧠 Tóm Tắt Phương Pháp Của Bài Báo

1. **Khái niệm Temporally-Aware Pooling:**
   * Thay vì chỉ gom trung bình (Average Pooling) hoặc lấy giá trị lớn nhất (Max Pooling) đơn giản trên cửa sổ thời gian, nhóm tác giả đề xuất sử dụng **NetVLAD** và **NetRVLAD** để gom cụm các đặc trưng hình ảnh theo không gian đặc trưng (Feature Descriptors).
   * Cơ chế chia đôi cửa sổ (`++`): Tách cửa sổ thời gian 15s/30s thành nửa trước (before) và nửa sau (after) điểm neo sự kiện để bắt trọn động học biến đổi của pha bóng (`MAX++`, `AVG++`, `NetVLAD++`, `NetRVLAD++`).
2. **Kiến trúc Mô hình:**
   * **Action Spotting:** `Video2Spot` phân loại nhị phân độc lập cho từng loại sự kiện.
   * **Captioning:** `Video2Caption` sử dụng LSTM Decoder 2 tầng kết hợp Teacher Forcing.
   * **Visual Feature:** Trích xuất từ mạng tiền huấn luyện (ResNet-152 hoặc Baidu Soccer Embeddings).

---

## 🚀 Hướng Dẫn Sử Dụng Notebook `done-baseline.ipynb`

Tệp [done-baseline.ipynb](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/done-baseline.ipynb) là bản notebook đã được tối ưu hóa toàn diện để chạy mượt mà trên môi trường **Kaggle GPU Free (P100 / T4)** mà không bị tràn 13 GB RAM hay vượt quá 20 GB ổ đĩa `/kaggle/working`.

Các giải pháp tối ưu áp dụng:
1. **Memory Mapping (`mmap_mode='r'`):** Giảm dung lượng RAM nạp dataset từ 16 GB xuống dưới 500 MB.
2. **Phân vùng lưu trữ `/tmp/`:** Điều hướng các file đặc trưng nặng sang `/tmp/` (dung lượng khả dụng > 73 GB).
3. **Bypass Stanford SPICE Java:** Vượt qua lỗi thiếu Java JRE trên Kaggle mà vẫn tính toán đầy đủ các chỉ số BLEU-1..4, METEOR, ROUGE-L, CIDEr.

