# Nhật ký hoạt động: Rà soát, sửa lỗi logic Notebook 09/10 & Kiểm thử thực nghiệm Baseline B0 (2026-11-28 → 2026-12-07)

> **Phạm vi:** Rà soát và sửa lỗi nghiêm trọng trong `build_nb1_baseline_branch_a.py` (`09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`) và `build_nb2_branch_b_cross_dvc.py` (`10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`) khi chạy thực nghiệm trên Kaggle 2x Tesla T4.

---

## 1. Các lỗi nghiêm trọng đã phát hiện và khắc phục

### 1.1. Lỗi ánh xạ nhãn `getMetaDataTask("caption", "SoccerNet", 2)` (Gây `ValLoss = 0.0000`, `ValAcc = 1.0000` ở Epoch 1)
- **Hiện tượng:** Khi chạy `B0_Classifying` trên Kaggle, ngay Epoch 1 xuất hiện:
  `Epoch [01/10] | B0_Classifying | TrLoss: 0.0064 | ValLoss: 0.0000 | ValAcc: 1.0000`
- **Nguyên nhân gốc rễ:**
  - Hàm `getMetaDataTask("caption", "SoccerNet", 2)` trả về `DICT_EVENT` có **13 keys** (`'corner'`, `'substitution'`, ..., `''`, `'comments'`), nhưng **toàn bộ 13 values đều bằng `0`**.
  - Trong mã nguồn gốc `DeLTA_Lab_SoccerNet_Caption_Kaggle.ipynb` (Cell 7), tác giả dùng `self.class_labels.index(event)` thay vì `self.dict_event[event]`.
  - Code port ban đầu trong `build_nb1` và `build_nb2` dùng `int(DICT_EVENT[event])`, khiến 100% mẫu Train/Val bị gán `cls_idx = 0`, làm mô hình hội tụ giả tạo về loss `0.0000` ngay từ Epoch 1.
- **Cách khắc phục:**
  - Tạo lại từ điển ánh xạ chuẩn theo thứ tự `EVENT_NAMES = list(_RAW_DICT_EVENT.keys())`:
    `DICT_EVENT = {ev: i for i, ev in enumerate(EVENT_NAMES)}` và `INV_DICT_EVENT = {i: ev for i, ev in enumerate(EVENT_NAMES)}`.
  - Thêm `assert len(set(DICT_EVENT.values())) == len(EVENT_NAMES)` để chặn lỗi trùng ID ngay tại Cell 4.

### 1.2. Lỗi điều kiện Auto-Skip cho các Stage của `B0_full` (Nhảy cóc Captioning ở Epoch 4 sang Spotting)
- **Hiện tượng:** Khi dừng `B0_Captioning` ở Epoch 4 và chạy lại notebook, hệ thống bỏ qua Epoch 5–15 của Captioning và nhảy thẳng sang `B0_Spotting(A0)`.
- **Nguyên nhân:** Điều kiện skip cũ chỉ kiểm tra sự tồn tại của `best.pth.tar` và `oracle_summary.json` (vốn được tạo ngay từ Epoch 1), không kiểm tra số epoch đã hoàn thành.
- **Cách khắc phục:** Sửa điều kiện skip cho cả 3 stage (`Classifying`, `Captioning`, `Spotting`) của `B0_full` trong `build_nb1_baseline_branch_a.py` thành kiểm tra `len(history) >= MAX_EPOCHS` trong `history.json` trên Hugging Face. Nếu chưa đủ số epoch, tự động tải `last.pth.tar` và resume tiếp từ epoch dở dang.

### 1.3. Lỗi ghi `0.0000` giả tạo vào `history.json` khi bỏ qua Eval ở các epoch trung gian
- **Hiện tượng:** Các epoch không chạy Oracle Eval (Epoch 2, 3, 4, 6, 7...) vẫn in `Oracle CIDEr: 0.0000 | METEOR: 0.0000` và lưu các giá trị `0.0` này vào `history.json`.
- **Cách khắc phục:** Chỉ ghi và in các chỉ số NLG (`CIDEr`, `METEOR`, `Bleu_4`, `Distinct_2`) ở các epoch có chạy eval (`{1, 5, 10, 12, 13, 14, 15}`). Các epoch chỉ train chỉ in `[Eval skipped - train only]` và lưu `epoch`, `train_loss`.

### 1.4. Tối ưu hiệu năng I/O (`LRUFeatureMmapPool`) và `tqdm` trên Kaggle
- **Vấn đề 1 (`Error displaying widget: model not found`):** `from tqdm.auto import tqdm` tự chọn `tqdm.notebook` gây lỗi widget trên Kaggle. Đổi sang `from tqdm import tqdm` xuất thẳng ra `sys.stdout`.
- **Vấn đề 2 (Nghẽn I/O `np.load(..., mmap_mode="r")`):** `max_open=64` quá nhỏ so với 562 file hiệp đấu Train (`281 * 2`) khi `shuffle=True`, gây đóng/mở header `.npy` liên tục. Tăng `max_open=1024` trong cả `build_nb1` và `build_nb2`.

---

## 2. Kết quả kiểm tra thực nghiệm `B0_Captioning` (Epoch 5)
- Quan sát log chạy thực tế trên Kaggle 2x T4:
  `Epoch [05/15] | B0_Captioning | TrLoss: 0.3706 | Oracle CIDEr: 0.2932 | METEOR: 0.2380 | B4: 0.0656 | Dist2: 0.0037 | 299.9s`
- **Chẩn đoán:** Không có rò rỉ dữ liệu Train/Test (`281` Train / `98` Test độc lập từ `getListGames`), nhưng `B0_Captioning` bị **Mode Collapse (lặp câu khuôn mẫu)**: `Max_Rep_Rate = 30.3%` và `Distinct_2 = 0.0036`. Đây là bằng chứng định lượng quan trọng cho thấy hạn chế của Baseline `B0` (Q-Former thuần + GPT-2 greedy) làm cơ sở đối chiếu với các cải tiến ở Nhánh B.
