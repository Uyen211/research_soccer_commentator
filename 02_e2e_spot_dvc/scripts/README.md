# 🛠️ Scripts Biên Dịch Notebook & Đồng Bộ GitHub (`02_e2e_spot_dvc/scripts/`)

Mọi chỉnh sửa logic notebook phải thực hiện trên các script `.py` tại đây rồi chạy lại script để tự động sinh `.ipynb` và kiểm tra AST (không sửa trực tiếp file `.ipynb`).

Cấu trúc đối xứng 1-1 với [`../notebooks/`](../notebooks/README.md):

* [`01_feature_engineering/`](./01_feature_engineering/): `build_e2espot_kaggle_notebook.py`, `build_label_audit_notebook.py`, `build_feature_autopsy_notebook.py`, `build_optimal_context_notebook.py`
* [`02_model_experiments/`](./02_model_experiments/): `build_b0_deltalab_e2espot_notebook.py`, `build_nb1_baseline_branch_a.py`, `build_nb2_branch_b_cross_dvc.py`
* [`03_production_50ep/`](./03_production_50ep/): `build_final_full_notebook.py`
* [`04_gap_fill_and_demo/`](./04_gap_fill_and_demo/): `build_gap_fill_baseline_notebook.py`
* [`github_sync/`](./github_sync/): `migrate_hf_to_github.py`, `reorganize_github_releases.py`, `reset_github_branch_a.py`

> **Lưu ý:** Các script cũ thuộc `v1–v6` (`build_03..06`, `build_similarity`, `build_deltalab_e2espot`) đã được lưu trữ riêng tại [`99_archive/e2espot_v1_v6_legacy/`](../../99_archive/e2espot_v1_v6_legacy/README.md).
