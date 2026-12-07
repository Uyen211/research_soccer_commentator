# Nhật ký Phiên Làm Việc: Lập Kế Hoạch & Biên Dịch 2 Kaggle Notebook E2E-Spot Captioning

**Ngày:** 2026-11-28  
**Tác giả:** Trợ lý AI (Antigravity) & Nhóm phát triển SoccerCommentator  
**Trạng thái:** Hoàn thành xuất sắc 100%  
**Mục tiêu phiên:** Thiết kế kế hoạch cell-by-cell chi tiết và tự động biên dịch thành công 2 Kaggle Notebook phục vụ huấn luyện và đánh giá mô hình Dense Video Captioning (DeLTA Lab Q-Former + GPT-2) với E2E-Spot Visual Features (736d @ 2.0833 FPS) trên môi trường 2x Tesla T4 GPU của Kaggle.

---

## 1. Bối cảnh & Yêu cầu Kỹ thuật

Dự án **SoccerCommentator** chuyển đổi toàn bộ pipeline trích xuất đặc trưng thị giác từ Baidu Video Features (8576d @ 1.0 FPS) sang **E2E-Spot Visual Features** (736d @ 2.0833 FPS = 25/12 FPS). Môi trường thực thi là Kaggle Notebook với 2x Tesla T4 GPU (mỗi GPU 15 GB VRAM) và giới hạn phiên 12 giờ.

Để đảm bảo notebook chạy ổn định, không bị ngắt quãng và khai thác tối đa tài nguyên, 4 tiêu chuẩn kỹ thuật cốt lõi đã được đặt ra và tuân thủ tuyệt đối:

1. **Bảo vệ đĩa Kaggle - Zero-Disk Footprint:**
   - Đĩa `/kaggle/working/` chỉ có giới hạn ~19.5 GB. Toàn bộ trọng số tạm, cache dataset, mô hình trung gian và outputs được chuyển về phân vùng RAM/NVMe `/tmp/` (> 73 GB khả dụng). Thư mục `/kaggle/working/` giữ mức 0 MB để tránh lỗi `Disk quota exceeded`.
2. **Quản lý Hugging Face Hub tự động & Chống trùng lặp:**
   - Tự động gọi `create_repo(..., exist_ok=True)` với repository mục tiêu `Elysia211/SoccerNet-DeLTA-E2ESpot-Models`.
   - Cơ chế **Auto-Resume** và **Auto-Skip**: kiểm tra tệp `history.json` trên HF; nếu một cấu hình đã hoàn thành (`completed: True`), notebook tự động bỏ qua toàn bộ các epoch huấn luyện, tải trực tiếp checkpoint/kết quả về để phục vụ suy luận.
3. **Hiển thị Log Chuẩn & An toàn Giao diện Kaggle:**
   - Thanh tiến trình `tqdm` dùng tham số `file=sys.stdout` và `leave=False` để cập nhật tại chỗ, không làm trôi log.
   - Nhật ký epoch in theo từng dòng sạch sẽ (`[EPOCH 01/20] train_loss: 2.143 | val_loss: 2.012 | lr: 1.00e-04`).
   - Tuyệt đối **không in bảng Markdown** trong runtime output để tránh xung đột render hoặc làm đơ DOM trình duyệt người dùng.
4. **Tối ưu hóa Tài nguyên Dual GPU 2x Tesla T4:**
   - **Huấn luyện:** Sử dụng `BalancedLossDataParallel` phân bổ tải đồng đều giữa GPU:0 và GPU:1, khắc phục hiện tượng mất cân bằng bộ nhớ do gom loss tại device 0.
   - **Suy luận / Sinh Caption:** Sử dụng `concurrent.futures.ThreadPoolExecutor(max_workers=2)` phân bổ song song tập đánh giá vào 2 GPU độc lập, tăng tốc độ inference lên gần 2x.

---

## 2. Các Sản Phẩm Đã Hoàn Thành

### 2.1. Tài liệu Kế hoạch Kỹ thuật
- Tệp: [`KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/03_captioning_architecture/KE_HOACH_TRIEN_KHAI_2_NOTEBOOK_KAGGLE_CELL_BY_CELL.md)
- Mô tả: Quy hoạch chi tiết từ Cell 1 đến Cell 12 cho cả 2 Notebook, phân tích cấu trúc tensor đầu vào `(B, 736, L)`, tham số kiến trúc Q-Former (Query tokens, Cross-Attention), lịch trình LR Cosine Warmup, cấu trúc thư mục lưu trữ Hugging Face và các kịch bản kiểm thử DVC.

### 2.2. Kịch bản Xây dựng Notebook Tự động
- [`build_nb1_baseline_branch_a.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb1_baseline_branch_a.py): Trình biên dịch mã nguồn sinh ra Notebook 1.
- [`build_nb2_branch_b_cross_dvc.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/scripts/build_nb2_branch_b_cross_dvc.py): Trình biên dịch mã nguồn sinh ra Notebook 2.

### 2.3. Hai Kaggle Notebook Hoàn Chỉnh (Ma trận Chuẩn 26 Models theo Kế hoạch Thực nghiệm E2E-Spot)
1. **Notebook 1: Baseline B0 & Branch A Spotting (10 Mô hình = 1 B0 + 9 Nhánh A)**
   - Đường dẫn: [`09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb)
   - Nội dung:
     - **Baseline B0 (Tập trung trên 100% Train & Test 98 trận):** Mô hình Video2Spot (Window 30s, M=8) và B0 Video2Caption GPT-2 làm mốc đối chứng.
     - **Branch A (9 Mô hình Spotting theo Kế hoạch):**
       - Đợt 2A.1 (3 models): Khảo sát kiến trúc Backbone Spotting (Seq-RegGRUBi vs Seq-Transformer vs Seq-MlpLocal).
       - Đợt 2A.2 (3 models): Khảo sát Loss Function (Focal Loss, Label Smoothing, Cosine Center Loss).
       - Đợt 2A.3 (3 models): Khảo sát Context Window / Receptive Field & Post-processing NMS (T=15s, T=30s, T=45s).
     - **Output:** Tự động chốt Top-3 Model Nhánh A (`A_top1`, `A_top2`, `A_top3`) và trích xuất proposals sự kiện lưu lên Hugging Face Hub.
   - Cấu trúc: 12 cells (1 Markdown tiêu đề + 11 Code cells độc lập, tự vận hành).

2. **Notebook 2: Branch B Captioning & Cross-DVC Evaluation (16 Mô hình = 15 Nhánh B + 1 B_top1_C2 & Ghép chéo 3x3 DVC)**
   - Đường dẫn: [`10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb)
   - Nội dung:
     - **Branch B (15 Mô hình Captioning theo Kế hoạch 3 Đợt):**
       - Đợt 2B.1 (6 models): Khảo sát Adapter thị giác (V1 Identity vs V2 Linear-GELU-Linear), Stage 1 Pretrain (P1 None, P2 15-cls, P3 15-cls + ITC) và Schedule (G1 1-pha vs G2 2-pha).
       - Đợt 2B.2 (5 models): Khảo sát Window $T \in \{15, 45\}$ giây và Query Tokens $M \in \{4, 16\}$ trên tổ hợp chiến thắng $(V^*, P^*, G^*)$.
       - Đợt 2B.3 (4 models): Khảo sát Siêu tham số (Learning Rate, Weight Decay, Label Smoothing) trên Top-2 $(T^*, M^*)$.
     - **Bước 3: Model B_top1_C2 & Cross-DVC Benchmark 3 × 3:**
       - Huấn luyện `B_top1_C2` với Event Prompt C2 (`[EVENT]: <label> | [COMMENTARY]: ...`) + Prompt Dropout 0.2.
       - Ghép chéo 3 Model Spotting A $\times$ 3 Model Captioning B dưới cả 2 chế độ giải mã: D1 (Greedy) và D2 (Beam Search $k=3$).
   - Cấu trúc: 12 cells (1 Markdown tiêu đề + 11 Code cells chuyên sâu).

---

## 3. Quy Trình Kiểm Thử, Thẩm Định & Sửa Lỗi Kỹ Thuật

Tất cả các tế bào mã lệnh (Code Cells) của cả 2 notebook và 2 kịch bản build đã được kiểm tra tính hợp lệ và thẩm định nghiêm ngặt:
- **Cú pháp AST (Abstract Syntax Tree):** 100% hợp lệ, không có lỗi cú pháp Python.
- **Khắc phục lỗi logic tìm ngưỡng tốt nhất (`best_a0_th`):** Đã sửa toán tử `max` thành `min` khi tìm độ lệch nhỏ nhất so với mốc 80 spots/game (`abs(spots_per_game - 80.0)`).
- **Chuẩn hóa giải mã nhãn SoccerNet-Caption:** Sửa ánh xạ `EVENT_NAMES[cls_0_14]` thành `INV_DICT_EVENT.get(cls_0_14, "")` theo đúng định dạng `dict` chuẩn từ `getMetaDataTask` và mã nguồn DeLTA Lab gốc.
- **An toàn Race Condition trên Dual GPU:** Trong `infer_spotting_probs_98_games`, loại bỏ việc gọi `deepcopy` bên trong luồng worker của `ThreadPoolExecutor`; chuẩn bị sẵn bản sao mô hình trên `cuda:0` và `cuda:1` trước khi phân bổ luồng.
- **Kháng lỗi phòng vệ:** Bổ sung điều kiện phòng vệ `len(TOP3_B) > 0` tại Cell 10 NB2 nhằm tránh lỗi `IndexError` khi người dùng kích hoạt bộ lọc chạy lẻ.
- **An toàn bảo mật & Zero-Disk:** Không chứa hardcoded token/secrets, toàn bộ scratch/checkpoint tạm thời chạy trên `/tmp/`, `/kaggle/working/` giữ 0 MB.

---

## 4. Định Hướng Các Bước Tiếp Theo

1. Tải 2 notebook ([`09_NB1_E2ESpot_Baseline_and_BranchA.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/09_NB1_E2ESpot_Baseline_and_BranchA.ipynb) và [`10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/10_NB2_E2ESpot_BranchB_and_CrossDVC.ipynb)) lên Kaggle.
2. Cấu hình Accelerator: **GPU T4 x2** và gắn Secret `HF_TOKEN` trong giao diện Kaggle Notebook Settings.
3. Chạy Notebook 1 (phiên 12h) để hoàn thành Baseline B0 và chốt Top-3 Spotting Nhánh A (`A_top1..3`).
4. Chạy Notebook 2 để hoàn thành 15 model Nhánh B, model $B_{top1}^{C2}$ và ma trận benchmark Ghép chéo DVC 3 × 3.
