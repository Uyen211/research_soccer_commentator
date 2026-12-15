# ⚡ Phân Hệ E2E-Spot DVC (`02_e2e_spot_dvc/`)

Phân hệ này thay thế đặc trưng **Baidu Soccer Embeddings (`8576d @ 1 FPS`)** bằng **E2E-Spot (`736d @ 25/12 FPS`)** (`RegNet-Y 200MF + GSM tại conv1 + 1-layer Bi-GRU`), kết hợp **Visual Adapter V2 + Q-Former (`M=16`, Stage 1 `P3`) + GPT-2** và **Pause-Aware Gap-Fill Baseline V1**.

---

## 📂 Cấu Trúc Gọn Sạch (Chỉ Chứa Mã Nguồn Chuẩn)

```text
02_e2e_spot_dvc/
├── README.md                          # Tài liệu này
├── spot_backbone/                     # Mã nguồn kiến trúc gốc E2E-Spot (ECCV 2022)
├── pretrained_weights/                # Trọng số tiền huấn luyện (soccer_rny002gsm_gru_rgb)
├── notebooks/                         # Chuỗi Notebooks CHUẨN chia theo 4 giai đoạn (01 -> 04)
│   ├── 01_feature_engineering/        # Trích xuất, kiểm tra nhãn, Giải phẫu V2, Cửa sổ tối ưu V2
│   ├── 02_model_experiments/          # Baseline B0_full, Nhánh A (9 models), Nhánh B (15 models + C2 + 3x3 DVC)
│   ├── 03_production_50ep/            # Train chính thức 50 epochs + đo độ trễ
│   └── 04_gap_fill_and_demo/          # Điền khoảng trống Pause-Aware trên 98 trận Test & Video Demo .mp4
└── scripts/                           # Script biên dịch .py (đối xứng 1-1 với notebooks/) + github_sync/
```

* **Tài liệu thiết kế & phân tích kết quả:** Xem tại [`../00_docs/03_feature_analysis/`](../00_docs/03_feature_analysis/) và [`../00_docs/04_architecture_and_eval/`](../00_docs/04_architecture_and_eval/).
* **Kết quả định lượng & mô hình đã huấn luyện:** Xem tại [`../03_experiments_and_results/`](../03_experiments_and_results/).
* **Các thử nghiệm cũ bị lỗi (`v1–v6`):** Đã tách riêng hoàn toàn sang [`../99_archive/e2espot_v1_v6_legacy/`](../99_archive/e2espot_v1_v6_legacy/README.md).
