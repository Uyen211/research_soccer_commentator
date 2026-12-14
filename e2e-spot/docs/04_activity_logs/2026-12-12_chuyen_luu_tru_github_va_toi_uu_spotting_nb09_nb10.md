# Nhật Ký Làm Việc — Ngày 12/12/2026 (Chuyển Lưu Trữ GitHub & Tối Ưu NB09 / NB10)

## 1. Bối cảnh & Vấn đề phát sinh
1. **Giới hạn Hugging Face Hub (`429 Too Many Requests`):**
   - Trong quá trình chạy `09_NB1`, việc gọi `upload_file` cho từng file/epoch chạm ngưỡng **128 commits/giờ** của Hugging Face Hub (gói miễn phí).
2. **Phân tích log chạy thử `1A1_A1_linear_L1_R1` (Epoch 1–13):**
   - `Test a_mAP = 0.1728` (`Val a_mAP` đạt đỉnh `0.1881` ở Epoch 11) — đã vượt cả `deltalab_gpt2` gốc (`0.1591`) và `B0_full` (`0.1648`), với `a_mAP_tight = 0.0293` (gấp 1.8× `B0_full`).
   - Tuy nhiên `F1@30s = 0.2904` và `Spots/G = 24.4` bị thấp giả tạo (Precision `0.6035` rất cao nhưng Recall chỉ `0.1912`) do 3 nguyên nhân trong code:
     1. `th_probe` lúc train chỉ dò `[0.30, 0.50, 0.70]` — quá cao so với xác suất sequence `BG:FG ≈ 48:1` (`fg_weight = 5.0`).
     2. `cur_score = val_ep_res["a_mAP"] + 0.15 * val_ep_res["F1_30s"]` bị nhiễu bởi `F1@30s` ở ngưỡng mép `0.30`, chọn nhầm Epoch 8 (`Val a_mAP = 0.1796`) thay vì Epoch 11 (`0.1881`).
     3. `actionness_greedy_nms` chỉ lấy `max(probs[:, 1:])`, bỏ qua tổng xác suất foreground `1 - P(BG)` khi xác suất bị chia đôi giữa các class.
3. **Lỗi `RecursionError` khi chạy lại Cell 1 trong cùng kernel:**
   - Monkey-patch `_patched_nlgeval_init` và `_safe_is_alive` chưa kiểm tra cờ idempotent nên tự bọc đệ quy khi chạy lại Cell 1.

---

## 2. Các thay đổi đã thực hiện

### A. Chuyển toàn bộ đồng bộ lưu trữ sang GitHub Repo + GitHub Releases
- **Repo đích:** `Uyen211/SoccerNet-DeLTA-E2ESpot-Models` (xác thực qua `GITHUB_TOKEN` từ `os.environ` / Kaggle Secrets / Colab Secrets).
- **Cơ chế phân tầng lưu trữ trong `CloudSyncManager`:**
  - **Git Repo (`main`):** Lưu toàn bộ file nhẹ (`< 45 MB`: `history.json`, `oracle_eval_summary.json`, `nms_grid_search.json`, leaderboard, logs).
  - **GitHub Releases (tách theo từng giai đoạn/nhánh, hỗ trợ tới `2 GB/file`):**
    - `step0-b0-full` (`Step 0: B0_full Baseline`)
    - `step1-branch-a` (`Step 1: Branch A Spotting`)
    - `step2-branch-b-stage1` (`Step 2: Branch B Stage 1`)
    - `step2-branch-b` (`Step 2: Branch B Captioning`)
    - `step3-cross-dvc` (`Step 3: Cross DVC 3x3`)
- **Tối ưu tần suất upload checkpoint:** Chỉ đẩy `last.pth.tar`, `opt_resume.pt`, `best.pth.tar` lên GitHub Release mỗi **5 epochs**, ở **epoch cuối**, hoặc khi **Early Stopping** (riêng `history.json` vẫn sync lên Git Repo theo từng epoch).
- `HF_TOKEN` chuyển sang tùy chọn (chỉ dùng nếu có khi tải public dataset `Elysia211/SoccerNet-Caption-E2ESpot-Features`).

### B. Rà soát & Sửa lỗi NB09 (`build_nb1_baseline_branch_a.py`) và NB10 (`build_nb2_branch_b_cross_dvc.py`)
1. **`09_NB1`:**
   - Mở rộng `th_probe` thành `[0.08, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]` và `CFG.NMS_THRESHOLDS` từ `0.05` → `0.90`.
   - Đổi `cur_score = val_ep_res["a_mAP"]` (Early Stopping thuần theo `Val a_mAP`, chuẩn `B0_full`).
   - Tăng `fg_weight` của `WeightedSequenceCELoss` từ `5.0` → `10.0`.
   - Bổ sung `fg_actionness_greedy_nms` (`1.0 - probs[:, 0]`) vào `run_nms_by_mode` và Cell 10 NMS Grid Search.
2. **`10_NB2`:**
   - Vá lỗi resume trong `ensure_stage1_weights`: nếu resume Stage 1 mà không vượt lại `best_val_loss` của phiên trước, tự tải `best.pth.tar` từ GitHub về `best_local` (fallback `last_local`) trước khi trả về cho Stage 2.
3. **Idempotent Monkey-patch (NB09 & NB10):**
   - Thêm cờ `_safe_is_alive_patched` và `_spice_patched` để chạy lại Cell 1 nhiều lần không bị `RecursionError`.

### C. Script hỗ trợ quản lý GitHub
- `e2e-spot/scripts/migrate_hf_to_github.py`: Chuyển dữ liệu từ HF sang GitHub Repo + Releases.
- `e2e-spot/scripts/reorganize_github_releases.py`: Phân tách release `checkpoints` gộp cũ thành các release theo từng nhánh.
- `e2e-spot/scripts/reset_github_branch_a.py`: Dọn sạch các run cũ của `step1`, `step2`, `step3` trên GitHub để train lại từ đầu, **giữ nguyên `step0_b0_full`**.

---

## 3. Kiểm tra
- Đã build lại `09_NB1_E2ESpot_Baseline_and_BranchA.ipynb` (12 cells) và `10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb` (12 cells).
- Toàn bộ code cells và các script Python đều đã qua kiểm tra cú pháp AST (`AST OK`).
