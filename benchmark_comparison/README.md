# 📊 Phân Hệ Đối Chiếu & Đánh Giá Thực Nghiệm (Benchmark Comparison)

Thư mục này chịu trách nhiệm **đối chiếu, so sánh chéo và phân tích chuyên sâu hiệu năng thực tế** giữa hai giải pháp chủ đạo trong dự án so với nhãn chuẩn thực tế (Ground Truth) trên toàn bộ **98 trận đấu kiểm thử (Test Set)** của SoccerNet-Caption:
1. **Mô hình Baseline:** Temporally-Aware Feature Pooling (CVPR 2023 CVSports) — Kiến trúc Baidu Embeddings (8576d) + NetVLAD + LSTM Decoder.
2. **Mô hình DeLTA Lab:** Giải pháp Quán quân SoccerNet 2024 DVC-1 — Kiến trúc Baidu Embeddings (8576d) + BLIP-2 Q-Former + End-to-End NanoGPT-2.

---

## 📂 Cấu Trúc Thư Mục

```text
benchmark_comparison/
├── 📄 README.md                        # Hướng dẫn chi tiết phân hệ đối chiếu benchmark (tài liệu này)
├── 📄 create_benchmark_comparison.py   # Script trích xuất, ghép nối (greedy temporal matching) và tính chỉ số
├── 📊 baseline_comparison.json         # Dữ liệu đối chiếu chi tiết 98 trận test của mô hình Baseline
├── 📊 deltalab_comparison.json         # Dữ liệu đối chiếu chi tiết 98 trận test của mô hình DeLTA Lab
├── 📑 thong_ke_baseline.md             # Báo cáo thống kê toàn diện hiệu năng mô hình Baseline
└── 📑 thong_ke_deltalab.md             # Báo cáo thống kê toàn diện hiệu năng mô hình DeLTA Lab
```

---

## 🔍 Ý Nghĩa Của Từng Tệp Tin

### 1. `create_benchmark_comparison.py`
Script tự động hóa thực hiện thuật toán **Greedy Temporal Matching** trong cùng một hiệp đấu (Half) với hai ngưỡng dung sai thời gian:
* **Dung sai 30 giây ($\le 30$s):** Ngưỡng đánh giá lỏng chuẩn của bài toán Dense Video Captioning (SoccerNet Benchmark).
* **Dung sai 5 giây ($\le 5$s):** Ngưỡng thời gian khắt khe kiểm tra khả năng định vị tức thời của Action Spotting.

Script đọc kết quả dự đoán từ thư mục submission của từng mô hình, ghép nối với Ground Truth từ `model-nghien-cuu/src/eda/output/soccernet_caption/soccernet_caption_all_annotations/`, sau đó kết xuất đồng thời dữ liệu JSON và báo cáo tóm tắt Markdown.

**Cách chạy lại script:**
```bash
# Chạy từ thư mục gốc của repository:
python benchmark_comparison/create_benchmark_comparison.py

# Hoặc chạy trực tiếp từ thư mục benchmark_comparison:
cd benchmark_comparison
python create_benchmark_comparison.py
```

### 2. `baseline_comparison.json` & `deltalab_comparison.json`
Mỗi file JSON có kích thước ~4.8 MB – 5.0 MB, cấu trúc bao gồm:
* `overall_metrics`: Tổng số sự kiện thực tế, tổng dự đoán, số lượng khớp, Precision, Recall, F1-Score tại mốc 30s và 5s.
* `by_league`: Phân rã hiệu năng theo 5 giải đấu châu Âu (Anh, Pháp, Đức, Ý, Tây Ban Nha + Cúp C1).
* `by_event_type`: Thống kê khả năng bắt trúng từng loại sự kiện bóng đá (`penalty`, `corner`, `yellow card`, `red card`, `substitution`, `goal`...).
* `matches`: Danh sách chi tiết toàn bộ 98 trận đấu test. Với mỗi trận đấu, các sự kiện được phân loại rõ ràng thành:
  * `matched_events`: Ghép khớp thành công (True Positive) kèm độ lệch thời gian, câu dự đoán và câu Ground Truth.
  * `missed_events`: Sự kiện thực tế bị mô hình bỏ sót (False Negative).
  * `false_alarms`: Sự kiện mô hình dự đoán sai hoặc hallucinate (False Positive).

### 3. `thong_ke_baseline.md` & `thong_ke_deltalab.md`
Hai bản báo cáo khoa học trực quan định dạng Markdown tổng kết toàn bộ số liệu:
* Bảng chỉ số toàn cục (Precision, Recall, F1-Score).
* Bảng phân bổ theo giải đấu lớn.
* Khả năng bao phủ từng loại hành động trên sân.
* Các ví dụ đối chiếu trực quan sinh động giữa dự đoán và nhãn thực tế.

---

## 📈 Tóm Tắt So Sánh Nhanh Hiệu Năng 2 Mô Hình

| Tiêu chí Đánh giá | Baseline (NetVLAD + LSTM) | DeLTA Lab (Q-Former + GPT-2) | Nhận xét Khoa học |
| :--- | :---: | :---: | :--- |
| **Tổng số sự kiện dự đoán** | 22,175 đề xuất | 12,234 đề xuất | DeLTA Lab lọc NMS $\ge 0.7$ giúp giảm hơn 45% dự đoán rác |
| **Precision@30s** | 22.14% | **38.74%** | DeLTA Lab có độ tin cậy của phát hiện vượt trội (+16.6%) |
| **Recall@30s** | **83.17%** | 80.61% | Cả 2 mô hình đều bao phủ trên 80% sự kiện thực tế |
| **F1-Score@30s** | 35.00% | **52.33%** | DeLTA Lab cân bằng vượt bậc giữa độ chính xác và độ phủ (+17.33%) |
| **Chất lượng sinh câu (BLEU-4)** | ~0.10 | **~0.25** | GPT-2 tạo câu bình luận bóng đá tự nhiên, cấu trúc mượt mà hơn LSTM |
| **Chỉ số METEOR** | ~0.17 | **~0.26** | DeLTA Lab đạt điểm số hàng đầu giải đấu SoccerNet 2024 |

