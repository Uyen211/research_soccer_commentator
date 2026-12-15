# 📓 Chuỗi Notebooks Chuẩn E2E-Spot DVC (`02_e2e_spot_dvc/notebooks/`)

Toàn bộ các thử nghiệm cũ bị lỗi (`v1–v6`) đã được tách riêng sang [`99_archive/e2espot_v1_v6_legacy/`](../../99_archive/e2espot_v1_v6_legacy/README.md). Thư mục này **chỉ chứa các notebook chuẩn hiện hành**, chia làm 4 phân nhánh tuần tự:

| Phân nhánh | File hiện hành | Tên cũ (trong nhật ký) | Vai trò |
| :--- | :--- | :--- | :--- |
| **`01_feature_engineering/`** | [`00_extract_e2espot_features.ipynb`](./01_feature_engineering/00_extract_e2espot_features.ipynb) | `E2E_Spot_Feature_Extractor_Kaggle` | Trích xuất feature chuẩn `conv1`, `25/12 FPS`, 50% overlap (Zero-Disk) |
| | [`01_audit_labels.ipynb`](./01_feature_engineering/01_audit_labels.ipynb) | `06_Check_SoccerNet_Label_Distribution` | Kiểm tra phân phối 15 nhãn `Labels-caption.json` |
| | [`02_feature_autopsy_v2.ipynb`](./01_feature_engineering/02_feature_autopsy_v2.ipynb) | `07_Feature_Autopsy_E2ESpot_vs_Baidu` | Giải phẫu V2: Effective Rank, CKA, `R(tau)`, Linear Probing |
| | [`03_optimal_context_window_v2.ipynb`](./01_feature_engineering/03_optimal_context_window_v2.ipynb) | `08_Optimal_E2E_Temporal_Context_Window` | Khảo sát cửa sổ thời gian tối ưu V2 (`T* = 20s` Probing) |
| **`02_model_experiments/`** | [`00_baseline_b0_deltalab_on_e2espot.ipynb`](./02_model_experiments/00_baseline_b0_deltalab_on_e2espot.ipynb) | `00_DeLTA_Lab_E2ESpot_Original_Baseline` | Mốc đối chứng `B0_full` (DeLTA Lab gốc port sang E2E-Spot) |
| | [`01_branch_a_spotting.ipynb`](./02_model_experiments/01_branch_a_spotting.ipynb) | `09_NB1_E2ESpot_Baseline_and_BranchA` | Huấn luyện 9 models Nhánh A (Action Spotting) & chọn Top-3 |
| | [`02_branch_b_captioning_and_cross_dvc.ipynb`](./02_model_experiments/02_branch_b_captioning_and_cross_dvc.ipynb) | `10_NB2_E2ESpot_BranchB_and_CrossDVC` | Huấn luyện 15 models Nhánh B + `B_top1_C2` & Cross-DVC 3×3 |
| **`03_production_50ep/`** | [`01_final_full_50ep_dvc.ipynb`](./03_production_50ep/01_final_full_50ep_dvc.ipynb) | `11_Final_Full_50Ep_E2ESpot_DVC` | Train chính thức `50` epochs (`Final_A` + `P3` + `C1/C2`) + đo độ trễ |
| **`04_gap_fill_and_demo/`** | [`01_gap_fill_baseline_and_videodemo.ipynb`](./04_gap_fill_and_demo/01_gap_fill_baseline_and_videodemo.ipynb) | `12_GapFill_Baseline_Test_and_VideoDemo` | Điền khoảng trống `Pause-Aware` trên 98 trận Test & render Video Demo `.mp4` |
