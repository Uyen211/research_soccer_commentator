# ⚽ Research & Development of Automatic Soccer Commentator
## Dense Video Captioning for Soccer Broadcasts (SoccerNet Challenge)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![SoccerNet](https://img.shields.io/badge/Dataset-SoccerNet--Caption-green.svg)](https://www.soccer-net.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Dự án nghiên cứu và phát triển hệ thống **Trí tuệ nhân tạo Tự động Thuyết minh Trận đấu Bóng đá (Dense Video Captioning for Soccer Broadcasts)** thuộc phòng nghiên cứu VNU-Lab. Dự án tập trung vào **Action Spotting** và **Caption Generation** thời gian thực trên hệ sinh thái **SoccerNet-Caption** (`471` trận: `281` Train / `92` Valid / `98` Test).

---

## 📂 Kiến Trúc Kho Lưu Trữ (Đánh Số Tuần Tự `00 → 99`)

```text
SoccerCommentator/
├── README.md                                  # Trang chủ tổng quan dự án
├── .gitignore
│
├── 00_docs/                                   # 📚 TRUNG TÂM TÀI LIỆU, KHẢO CỨU & NHẬT KÝ TOÀN DỰ ÁN
│   ├── README.md                              # Mục lục toàn bộ hệ thống tài liệu
│   ├── 00_onboarding/                         # Lộ trình đọc (READING_GUIDE), tư duy phản biện (RESEARCH_ROADMAP) & KAGGLE_SOP
│   ├── 01_problem_and_eda/                    # Phát biểu bài toán, EDA dữ liệu & giải mã 15 nhãn Labels-caption.json
│   ├── 02_literature_review/                  # 85+ bài báo nền tảng, alignment, gap-fill & sơ đồ kiến trúc (Draw.io/Mermaid)
│   ├── 03_feature_analysis/                   # Trích xuất chuẩn E2E-Spot, Giải phẫu định lượng V2 (NB07/NB08) & Đối chiếu Baidu vs E2E
│   ├── 04_architecture_and_eval/              # Suy luận kiến trúc, kế hoạch thực nghiệm, đánh giá 50ep & Gap-Fill Baseline V1
│   └── 05_activity_logs/                      # ⭐ Nhật ký tiến trình toàn dự án theo ngày
│
├── 01_baselines/                              # 🏛️ CÁC PHÂN HỆ ĐỐI CHỨNG GỐC (ĐÃ ĐÓNG BĂNG)
│   ├── 01_temporally_aware_pooling/           # Baseline CVPR 2023 (ResNet-152/Baidu + NetVLAD++ + LSTM)
│   └── 02_deltalab_baidu/                     # Quán quân SoccerNet 2024 (Baidu 8576d + Q-Former + GPT-2 End-to-End)
│
├── 02_e2e_spot_dvc/                           # ⚡ TRỌNG TÂM HIỆN TẠI: E2E-SPOT (736D @ 25/12 FPS) + Q-FORMER + GPT-2
│   ├── README.md                              # Hướng dẫn chi tiết phân hệ E2E-Spot DVC
│   ├── spot_backbone/                         # Mã nguồn gốc E2E-Spot (RegNet-Y 200MF + GSM + 1-layer Bi-GRU)
│   ├── pretrained_weights/                    # Trọng số tiền huấn luyện (soccer_rny002gsm_gru_rgb)
│   ├── notebooks/                             # Notebooks CHUẨN phân nhánh theo 4 giai đoạn (01 → 04)
│   └── scripts/                               # Build scripts (1-1 với notebooks/) + github_sync/
│
├── 03_experiments_and_results/                # 📊 KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG & MÔ HÌNH ĐÃ TRAIN
│   ├── 01_eda/                                # Bảng & biểu đồ thống kê EDA SoccerNet
│   ├── 02_feature_autopsy_v2/                 # Số liệu & biểu đồ giải phẫu feature V2 (Effective Rank, CKA, Linear Probing)
│   ├── 03_optimal_context_window_v2/          # Số liệu & biểu đồ khảo sát cửa sổ thời gian tối ưu V2
│   ├── 04_match_case_studies/                 # Đối chiếu chi tiết từng câu trên trận Man Utd 1-1 Arsenal
│   └── 05_models_and_dvc_evals/               # Submodule Uyen211/SoccerNet-DeLTA-E2ESpot-Models (step0..step3, final_full_50ep)
│
└── 99_archive/                                # 🗄️ LƯU TRỮ LỊCH SỬ / THỬ NGHIỆM LỖI (CHỈ ĐỌC THAM KHẢO)
    ├── README.md
    ├── e2espot_v1_v6_legacy/                  # Toàn bộ v1–v6 lỗi (có README cảnh báo lỗi riêng trong từng thư mục con)
    ├── model_nghien_cuu_legacy/               # Nháp khảo cứu ban đầu v1–v3 & event_extractor thử nghiệm
    └── scratch_notes/                         # Ghi chú nháp rời rạc
```

---

## 🧭 Bắt Đầu Nhanh (Dành Cho Người Mới)
1. **Đọc lộ trình chuẩn:** [`00_docs/00_onboarding/READING_GUIDE.md`](./00_docs/00_onboarding/READING_GUIDE.md) và [`00_docs/00_onboarding/RESEARCH_ROADMAP.md`](./00_docs/00_onboarding/RESEARCH_ROADMAP.md).
2. **Nắm kỹ thuật chạy Kaggle 2× T4 (Zero-Disk `/tmp/`, mmap, Auto-Resume):** [`00_docs/00_onboarding/KAGGLE_SOP.md`](./00_docs/00_onboarding/KAGGLE_SOP.md).
3. **Xem tiến trình & thay đổi mới nhất:** [`00_docs/05_activity_logs/`](./00_docs/05_activity_logs/).

> [!WARNING]
> **Không tái sử dụng code hoặc số liệu trong [`99_archive/e2espot_v1_v6_legacy/`](./99_archive/e2espot_v1_v6_legacy/README.md):**
> Các bản `v1–v6` chạy trên **feature trích xuất lỗi** (`conv2` mất 40.7% trọng số, làm tròn `FPS = 2.0` trôi 108s cuối hiệp) và dính các lỗi code/logic nghiêm trọng (silent label drop, `max_pool1d` 152 events/trận, xóa nhãn `""`, TF-IDF `* 10.0` giả CIDEr). Mỗi thư mục con trong `99_archive/e2espot_v1_v6_legacy/` đều có `README.md` ghi rõ lỗi và link đến báo cáo chi tiết.

---

## 📊 Tóm Tắt Kết Quả Benchmark Chính (98 Trận Test SoccerNet-Caption)

| Phương pháp | Đặc trưng & Kiến trúc | `CIDEr@30` | `METEOR@30` | `Bleu-4@30` | `Distinct-2` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **DeLTA Lab Gốc (Baidu)** | Baidu `8576d @ 1 FPS` + Q-Former (`M=8`) + GPT-2 (`th=0.70`, `1,701` câu) | `0.3775` | **`0.2566`** | **`0.2506`** | `0.0236` |
| **`B0_full` (DeLTA port E2E)** | E2E-Spot `736d @ 25/12 FPS` + Q-Former (`M=8`) + GPT-2 (`th=0.55`, `11,050` câu) | `0.3074` | `0.2335` | `0.2489` | `0.0050` |
| **`A_top1 × B_top1 (step3)`** | `A3_k9` (`W=30s, th=0.20`) + `Adapter V2 + Q-Former(M=16, P3) + GPT-2` (`C1, Beam k=3`, `9,351` câu) | **`0.3818`** | `0.2384` | `0.2334` | `0.0157` |
| **`Final E2E (50ep, C2+D2)`** | `Final_A` (`fg_act th=0.30`) + `branch_b_c2` (`Event Prompt`, `9,921` câu) | `0.3485` | `0.2344` | `0.2317` | **`0.0163`** |

*(Ghi chú: Trên bài chấm Oracle GT, `B_top1_C2` đạt **`CIDEr = 0.5110`**, `METEOR = 0.2607`. Chi tiết đánh giá `50ep` và nguyên nhân sai lệch xem tại [`NHAN_XET_FULL_DVC_E2E_V1.md`](./00_docs/04_architecture_and_eval/03_final_reports_and_reviews/NHAN_XET_FULL_DVC_E2E_V1.md).)*

---

## 📜 Trích Dẫn & Nguồn Tham Chiếu
* Dữ liệu và chuẩn đánh giá: [SoccerNet Team](https://www.soccer-net.org/).
* Baseline Model: [sn-caption (CVPR 2023)](https://github.com/SoccerNet/sn-caption).
* DeLTA Lab Solution: [gladuz/soccernet-caption-deltalab](https://github.com/gladuz/soccernet-caption-deltalab).
* Backbone hành động thời gian thực: [E2E-Spot (ECCV 2022)](https://arxiv.org/abs/2207.10213).
