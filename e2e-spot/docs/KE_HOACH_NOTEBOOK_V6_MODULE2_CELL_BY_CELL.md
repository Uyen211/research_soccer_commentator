# 📓 KẾ HOẠCH CELL-BY-CELL NOTEBOOK V6: HUẤN LUYỆN & KIỂM ĐỊNH MODULE 2
# NOTEBOOK: `06_E2ESpot_Module2_ChannelResampler_Captioning.ipynb`
## TẬP TRUNG CHUYÊN BIỆT: CHANNEL-WISE QUERY RESAMPLER + GPT-2 ORACLE CAPTIONING
## CHUẨN ĐÁNH GIÁ: SOCCERNET DVC BENCHMARK (ORACLE CAPTIONING GT)
## TỐI ƯU HÓA CHO KAGGLE DUAL GPU 2X TESLA T4 & QUY TẮC ZERO-DISK FOOTPRINT

---

## I. TỔNG QUAN MỤC TIÊU & PHẠM VI THỰC NGHIỆM

Theo định hướng kiến trúc v6, chúng ta **tách rời hoàn toàn bài toán Action Spotting và Captioning**. Trước khi tiến hành ghép nối toàn bộ luồng E2E trên 90 phút, bước đi khoa học chuẩn mực là **huấn luyện và kiểm định độc lập nhánh Captioning (Module 2 + GPT-2)** trên các mốc thời gian sự kiện chuẩn (Ground-Truth Timestamps / Oracle Evaluation).

### Các mục tiêu cốt lõi của Notebook này:
1. **Kiểm chứng thực nghiệm Module 2 (`ChannelQueryResampler`)**:
   - Khởi tạo $M$ Learnable Query Tokens với Multi-Head Cross-Attention và Self-Attention trên kênh.
   - Thử nghiệm và kiểm định thực nghiệm các cấu hình $M \in \{1, 2, 4, 8\}$ để tìm ra $M^*$ tối ưu.
2. **Quy trình Huấn luyện 2 Pha không học vẹt (Staged Alignment)**:
   - **Pha 2A (Frozen GPT-2 Warmup · Max 15 Epochs, Early Stopping Patience = 4)**: Khóa cứng GPT-2, huấn luyện Module 2 bằng Hàm mất mát Kép:
     $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + 0.5 \cdot \mathcal{L}_{\text{orth}}$$
     Tự động dừng sớm nếu Val Loss không cải thiện trong 4 epochs liên tiếp.
   - **Pha 2B (Joint Differential Finetuning · Max 30 Epochs, Early Stopping Patience = 6)**: Mở khóa GPT-2 với phân tầng tốc độ học ($10^{-4}$ vs $10^{-5}$), bộ lập lịch Cosine Annealing suy giảm về min LR, và Early Stopping dựa trên Val Loss/CIDEr.
3. **Thu thập và Lưu trữ Đầy đủ Artifacts**:
   - **Lịch sử huấn luyện (Loss History Log)**: Ghi lại từng epoch Train Loss, Val Loss, $\mathcal{L}_{\text{cap}}$, $\mathcal{L}_{\text{orth}}$, LR, VRAM tiêu thụ vào `loss_history.json` và bảng `loss.md`.
   - **Trọng số mô hình (Model Weights)**: Lưu cả `best_captioning_module2_v6.pth.tar` (dựa trên Val CIDEr / Val Loss) và `last_captioning_module2_v6.pth.tar`.
   - **Câu bình luận sinh ra chuẩn định dạng**: Xuất file `results_oracle_captioning.json` chứa dict cấu trúc các trận đấu và mốc thời gian chuẩn bị sẵn sàng cho chấm điểm SoccerNet.
   - **Chỉ số đánh giá đầy đủ (Official Metrics)**: Tính toán chính xác toàn bộ các chỉ số của phân hệ `oracle_captioning_gt` theo chuẩn [official_evaluation_results.json](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/result/SoccerNet_DVC_Submission_and_Results/official_evaluation_results.json): **BLEU-1, BLEU-2, BLEU-3, BLEU-4, METEOR, ROUGE-L, CIDEr**, kết hợp với **Distinct-1, Distinct-2, và Orthogonality Score ($S_{\text{orth}}$)**.
4. **Tuân thủ Tuyệt đối Kỹ thuật Kaggle từ `KAGGLE_PIPELINE_REPORT.md`**:
   - Zero-Disk Footprint (toàn bộ cache, feature, dataset nằm tại `/tmp/` > 73 GB; `/kaggle/working/` chỉ chứa kết quả đồng bộ).
   - Đồng bộ thời gian thực lên Hugging Face Hub qua `HfApi.upload_file`.
   - Tối ưu Dual GPU 2x Tesla T4 với Mixed Precision FP16 (`torch.cuda.amp.autocast`) và phân bổ VRAM chống OOM trên GPU_0.
   - Bộ nhớ CPU RAM luôn dưới 1 GB nhờ kỹ thuật Lazy Loading (`mmap_mode='r'`).

---

## II. BẢNG ĐỐI CHIẾU THIẾT KẾ KỸ THUẬT: V5 VS. V6 MODULE 2

| Thành phần kỹ thuật | Phiên bản v5 (Thất bại / Mode Collapse) | Phiên bản v6 Module 2 (Kế hoạch mới) |
| :--- | :--- | :--- |
| **Đặc trưng thị giác đầu vào** | 60 frames (30s) cào bằng qua Q-Former | **Chính xác duy nhất 1 frame $f_{t^*} \in \mathbb{R}^{736}$ tại khoảnh khắc đỉnh** |
| **Bản chất cầu nối thị giác** | Temporal Pooling làm nhòe tín hiệu | **Channel-wise Query Resampler** (không gộp thời gian) |
| **Mục tiêu tiền huấn luyện** | Ép Q-Former phân loại 11 lớp hành động | **Bỏ Action Classification**; căn chỉnh trực tiếp bằng ngôn ngữ tự nhiên |
| **Cơ chế chống suy thoái Query** | Không có $\implies$ 8 queries học cùng 1 thông tin | **Hàm phạt trực giao $\mathcal{L}_{\text{orth}}$** ép $M$ queries phải vuông góc |
| **Khởi động với GPT-2** | Finetune GPT-2 ngay từ Epoch 1 $\to$ Overfit | **Pha 2A: Đóng băng GPT-2 hoàn toàn** (Max 15 epochs, Early Stopping Patience = 4) |
| **Tốc độ học (Learning Rate)** | Visual $1\text{e-}4$, GPT-2 $1\text{e-}5$ (không có Frozen phase) | Pha 2A: Module 2 $2\text{e-}4 \to 1\text{e-}5$; Pha 2B: Module 2 $1\text{e-}4 \to 1\text{e-}6$, GPT-2 $1\text{e-}5 \to 5\text{e-}7$ kèm Cosine Warmup |
| **Số Epochs & Dừng sớm** | Cố định 10-15 epochs, không có Early Stopping | **Tăng mạnh số Epochs**: Pha 2A (Max 15) + Pha 2B (Max 30), kiểm soát bởi **Early Stopping kép** |
| **Độ dài câu bình luận** | Max seq length = 100, giải mã Beam Search | Max new tokens = 35 (trung vị ground truth = 19 từ) |

---

## III. KẾ HOẠCH CHI TIẾT TỪNG CELL (CELL-BY-CELL SPECIFICATION)

```text
====================================================================================================
           SƠ ĐỒ PHÂN BỔ 11 CELL NOTEBOOK: V6 MODULE 2 ORACLE CAPTIONING TRAINING
====================================================================================================

[ CELL 1 ] ──► Môi trường, Kaggle Secrets, Điều hướng Cache NVMe /tmp/, Zero-Disk & Clean Logger
[ CELL 2 ] ──► Cấu hình Dual GPU 2x Tesla T4, Seed tất định, Quản trị VRAM & expandable_segments
[ CELL 3 ] ──► Tải Dataset SoccerNet-Caption, Vector E2E-Spot & Khởi tạo Lazy Dataset (mmap_mode='r')
[ CELL 4 ] ──► Định nghĩa Kiến trúc Mạng: ChannelQueryResampler (Module 2) + Prefix GPT-2 Model
[ CELL 5 ] ──► Định nghĩa Hàm mất mát kép: Masked Autoregressive Loss + OrthogonalQueryLoss
[ CELL 6 ] ──► GIAI ĐOẠN 2A: Huấn luyện Căn chỉnh với Frozen GPT-2 (Max 15 Epochs, Early Stopping Patience = 4)
[ CELL 7 ] ──► GIAI ĐOẠN 2B: Tinh chỉnh Đồng thời Phân tầng (Max 30 Epochs, Early Stopping Patience = 6, Cosine Warmup)
[ CELL 8 ] ──► Tự động Lưu Checkpoints (best & last) và Lập Bảng Nhật ký Huấn luyện (loss.md)
[ CELL 9 ] ──► Suy luận Oracle Captioning trên Tập Validation (Beam Search k=3, Xuất File Chuẩn JSON)
[ CELL 10] ──► Đánh giá Toàn diện Bộ Chỉ số Chuẩn Benchmark (BLEU-1..4, METEOR, ROUGE-L, CIDEr, Distinct)
[ CELL 11] ──► Đóng gói Artifacts, Xuất bản Báo cáo Đối chiếu & Đồng bộ Toàn diện lên Hugging Face Hub
====================================================================================================
```

---

### CELL 1: MÔI TRƯỜNG, KAGGLE SECRETS, ĐIỀU HƯỚNG CACHE NVME /TMP/ & ZERO-DISK STORAGE
* **Mục tiêu**: Thiết lập môi trường sạch, nạp khóa bảo mật từ Kaggle Secrets, triệt tiêu log HTTP rác, và chuyển toàn bộ cache về phân vùng `/tmp/` (> 73 GB NVMe).
* **Đầu vào (Inputs)**:
  * Kaggle Secret: `HF_TOKEN`.
  * Hugging Face Feature Repo: `Elysia211/SoccerNet-Caption-E2ESpot-Features`.
  * Hugging Face Model Output Repo: `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` (Nhánh con: `v6_module2_captioning/`).
* **Thao tác xử lý (Operations)**:
  1. Cài đặt các thư viện cần thiết ở chế độ im lặng (`-q`): `tiktoken`, `rouge-score`, `nltk`, `SoccerNet`, `huggingface_hub`, `hf_transfer`.
  2. Bật biến môi trường tăng tốc tải file: `os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"`.
  3. Nạp `HF_TOKEN` an toàn qua `kaggle_secrets.UserSecretsClient()`.
  4. Điều hướng toàn bộ cache toàn cục vào `/tmp/`:
     ```python
     os.environ["TORCH_HOME"] = "/tmp/torch_cache"
     os.environ["HF_HOME"] = "/tmp/hf_cache"
     os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
     ```
  5. Thiết lập thư mục lưu trữ `/tmp/checkpoints/` và `/tmp/output_v6/`.
  6. Kích hoạt lớp lọc log `SuppressHttpRequestsFilter` để dập tắt 100% spam HTTP requests từ Hugging Face.
  7. Tải âm thầm các gói ngôn ngữ cần thiết của NLTK (`punkt`, `wordnet`, `omw-1.4`) vào `/tmp/nltk_data/`.
* **Đầu ra (Outputs)**:
  * Thông báo xác nhận môi trường phần mềm sẵn sàng, xác thực Hugging Face thành công, ổ đĩa `/tmp/` hoạt động tốt.

---

### CELL 2: CẤU HÌNH DUAL GPU 2X TESLA T4, SEED TẤT ĐỊNH & KIỂM SOÁT VRAM
* **Mục tiêu**: Kích hoạt song song 2 GPU Tesla T4 (31.8 GB VRAM tổng), thiết lập tính tái lập thực nghiệm và cấu hình chống phân mảnh bộ nhớ đồ họa.
* **Đầu vào (Inputs)**:
  * Trạng thái phần cứng qua `torch.cuda`.
* **Thao tác xử lý (Operations)**:
  1. Khóa hạt giống ngẫu nhiên (Deterministic Seed = 42) trên Python, Numpy, PyTorch, cuDNN:
     ```python
     torch.manual_seed(42)
     torch.cuda.manual_seed_all(42)
     np.random.seed(42)
     random.seed(42)
     torch.backends.cudnn.deterministic = True
     torch.backends.cudnn.benchmark = False
     ```
  2. Cấu hình biến môi trường chống phân mảnh VRAM:
     ```python
     os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
     ```
  3. Định nghĩa hàm `get_vram_status()` để in chi tiết dung lượng VRAM đã cấp phát (Allocated) và dự trữ (Reserved) trên cả GPU_0 và GPU_1.
  4. Cấu hình thiết bị: `device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")`.
* **Đầu ra (Outputs)**:
  * Bảng thông số chi tiết của 2 card Tesla T4 với ~15.9 GB VRAM khả dụng mỗi card.

---

### CELL 3: TẢI DATASET SOCCERNET-CAPTION, VECTOR E2E-SPOT & KHỞI TẠO LAZY DATASET
* **Mục tiêu**: Nạp dữ liệu chú giải chính quy, tải hoặc liên kết các file vector E2E-Spot 736d, và xây dựng lớp `Dataset` nạp dữ liệu lười (Lazy Loading) chống tràn RAM.
* **Đầu vào (Inputs)**:
  * File chú giải Ground Truth: `Labels-caption.json` (tập Train và Validation).
  * Thư mục vector E2E-Spot chứa các file `.npy` (kích thước $T \times 736$ @ 2 FPS).
* **Phân tích kỹ thuật chống tràn CPU RAM**:
  * Trận đấu 90 phút có $10.800$ frames $\times 736 \times 4$ bytes $\approx 31.8$ MB/trận.
  * Toàn bộ 471 trận có dung lượng $\approx 15$ GB. Nếu dùng `np.load()` nạp hết vào RAM sẽ gây sập Kernel ngay lập tức (**Error Code 137: Out of Memory**).
  * **Giải pháp bắt buộc**: Sử dụng `np.load(path, mmap_mode='r')`. File chỉ được đọc đúng duy nhất 1 frame tại vị trí $t^*$ khi một batch được DataLoader gọi đến!
* **Thao tác xử lý (Operations)**:
  1. Trích xuất danh sách các mẫu chú giải hợp lệ:
     - Với mỗi chú giải: lấy thời gian $t_{\text{gt}}$ (giây), câu bình luận $w$, tên trận đấu, và hiệp đấu (1 hoặc 2).
     - Tính chỉ số frame tương ứng: $idx_{\text{frame}} = \text{round}(t_{\text{gt}} \times 2)$.
     - Áp dụng bù trễ (Latency Compensation): nếu cần, có thể lấy mốc đỉnh trong khoảng $[idx_{\text{frame}} - 6, idx_{\text{frame}}]$ (khoảng trễ 3s của BLV).
  2. Xây dựng lớp `SoccerNetOracleCaptionDataset`:
     - Nhận vào danh sách annotations và đường dẫn thư mục feature.
     - Hàm `__getitem__(i)`: Mở file `.npy` bằng `mmap_mode='r'`, rút trích đúng **duy nhất 1 vector** $f_{t^*} \in \mathbb{R}^{736}$, token hóa câu văn bản thành `input_ids` và `labels` qua GPT-2 Tokenizer (đệm pad về max length = 40).
  3. Khởi tạo `DataLoader` với `batch_size = 32`, `num_workers = 2`, `pin_memory = True`.
* **Đầu ra (Outputs)**:
  * Số lượng mẫu hợp lệ: Tập Train (~25.000 mẫu), Tập Validation (~4.500 mẫu). RAM tiêu thụ duy trì ở mức **< 600 MB**.

---

### CELL 4: ĐỊNH NGHĨA KIẾN TRÚC MẠNG (MODULE 2 CHANNEL QUERY RESAMPLER + GPT-2)
* **Mục tiêu**: Cài đặt lớp `ChannelQueryResampler` (Perceiver/Flamingo Style) và lớp bao bọc `E2ESpotCaptioningModel` tích hợp với GPT-2 Base.
* **Đầu vào (Inputs)**:
  * Kích thước đặc trưng E2E-Spot: $d_{\text{in}} = 736$.
  * Kích thước embedding GPT-2: $d_{\text{model}} = 768$.
  * Số lượng queries có thể học: $M \in \{1, 2, 4, 8\}$ (Mặc định chọn $M=4$ làm cấu hình chuẩn).
  * Số đầu Attention: $nheads = 8$.
* **Thao tác xử lý (Operations)**:
  1. Xây dựng lớp `ChannelQueryResampler`:
     - Tầng chiếu tuyến tính $Key$ và $Value$: `Linear(736, 768)` kèm `LayerNorm`.
     - Tham số có thể học: `queries = nn.Parameter(torch.randn(M, 768) * 0.02)`.
     - Multi-Head Cross-Attention: Queries hỏi vector $f_{t^*}$.
     - Multi-Head Self-Attention: Các queries tương tác với nhau để phân rã góc nhìn.
     - Feed-Forward Network: `Linear(768, 2048) -> GELU -> Linear(2048, 768)`.
  2. Xây dựng lớp `E2ESpotCaptioningModel`:
     - Nạp mô hình gốc `GPT2LMHeadModel.from_pretrained("gpt2")`.
     - Phương thức ghép nối: Biến đổi $f_{t^*} \to Z_{\text{vis}} \in \mathbb{R}^{B \times M \times 768}$.
     - Chèn $Z_{\text{vis}}$ vào trước chuỗi từ khóa `"Commentary:"` và các tokens của câu bình luận.
     - Tùy chỉnh `forward()` để chỉ tính toán loss tự hồi quy trên các token văn bản mục tiêu.
* **Đầu ra (Outputs)**:
  * Khởi tạo mô hình thành công, in tổng số tham số: Module 2 (~2.8M params), GPT-2 (~124.4M params).

---

### CELL 5: ĐỊNH NGHĨA HÀM MẤT MÁT KÉP (DUAL LOSS OBJECTIVE)
* **Mục tiêu**: Xây dựng lớp tính hàm mất mát kép kết hợp giữa Cross-Entropy tự hồi quy và Phạt trực giao nhằm triệt tiêu hiện tượng Query Degeneracy.
* **Công thức Toán học**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + \lambda_{\text{orth}} \cdot \mathcal{L}_{\text{orth}}$$
* **Thao tác xử lý (Operations)**:
  1. Cài đặt lớp `OrthogonalQueryLoss`:
     ```python
     class OrthogonalQueryLoss(nn.Module):
         def __init__(self, eps=1e-8):
             super().__init__()
             self.eps = eps
             
         def forward(self, z_vis):
             B, M, d = z_vis.shape
             if M <= 1:
                 return torch.tensor(0.0, device=z_vis.device)
             z_norm = F.normalize(z_vis, p=2, dim=-1, eps=self.eps)
             sim_matrix = torch.bmm(z_norm, z_norm.transpose(1, 2))
             diag_mask = torch.eye(M, device=z_vis.device, dtype=torch.bool).unsqueeze(0).expand(B, -1, -1)
             sim_off_diag = sim_matrix.masked_select(~diag_mask).view(B, M * (M - 1))
             return torch.mean(sim_off_diag ** 2)
     ```
  2. Thiết lập hệ số điều hòa: `lambda_orth = 0.5`.
* **Đầu ra (Outputs)**:
  * Khởi tạo thành công hàm mất mát kép, sẵn sàng cho vòng lặp huấn luyện.

---

### CELL 6: GIAI ĐOẠN 2A - HUẤN LUYỆN CĂN CHỈNH VỚI FROZEN GPT-2 (WARMUP · MAX 15 EPOCHS, EARLY STOPPING PATIENCE = 4)
* **Mục tiêu**: Khóa cứng GPT-2, chỉ huấn luyện Module 2 để ép các truy vấn thị giác tự uốn nắn theo không gian từ vựng của GPT-2 mà không để LLM học vẹt đường tắt. Tăng số epochs lên tối đa 15 và kiểm soát tự động bằng Early Stopping.
* **Cấu hình Huấn luyện & Learning Rate**:
  - **Số epochs tối đa**: `max_epochs = 15`.
  - **Trạng thái GPT-2**: `gpt2.eval()`, `param.requires_grad = False` cho toàn bộ GPT-2.
  - **Trạng thái Module 2**: `param.requires_grad = True`.
  - **Bộ tối ưu & Tốc độ học (Learning Rate)**:
    - Base LR: `lr_module2 = 2e-4`, `weight_decay = 0.01`.
    - Warmup: 1 epoch đầu tăng tuyến tính từ `1e-5` lên `2e-4`.
    - Scheduler: `CosineAnnealingLR` suy giảm mượt mà từ `2e-4` về `1e-5` (`eta_min = 1e-5`).
  - **Tăng tốc phần cứng**: Sử dụng `torch.cuda.amp.autocast(dtype=torch.float16)` và `torch.nn.DataParallel` trên 2x Tesla T4.
* **Cơ chế Dừng sớm (Early Stopping)**:
  - Giám sát: `val_loss` (tổng $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cap}} + 0.5 \cdot \mathcal{L}_{\text{orth}}$).
  - Ngưỡng kiên nhẫn: `patience = 4` epochs liên tiếp không giảm tối thiểu `min_delta = 0.002`.
  - Tự động khôi phục trọng số tốt nhất (`restore_best_weights = True`) trước khi chuyển giao sang Pha 2B.
* **Vòng lặp Huấn luyện & Đánh giá**:
  1. Chạy qua tập Train: Tính $\mathcal{L}_{\text{cap}}$ và $\mathcal{L}_{\text{orth}}$. Cập nhật trọng số của Module 2.
  2. Chạy qua tập Validation: Tính Val Loss và Orthogonality Score $S_{\text{orth}}$.
  3. Ghi nhận log chi tiết từng epoch (Train Loss, Val Loss, L_cap, L_orth, VRAM GPU_0/GPU_1).
  4. Lưu checkpoint trung gian: `/tmp/checkpoints/module2_warmup_phase2a.pth.tar`.
* **Đầu ra (Outputs)**:
  * Bảng tiến trình huấn luyện Pha 2A; tự động dừng khi hội tụ tối ưu; xác nhận Module 2 giảm loss nhịp nhàng và $S_{\text{orth}} \ge 0.70$.

---

### CELL 7: GIAI ĐOẠN 2B - TINH CHỈNH ĐỒNG THỜI PHÂN TẦNG (JOINT DIFFERENTIAL FINETUNING · MAX 30 EPOCHS, EARLY STOPPING PATIENCE = 6)
* **Mục tiêu**: Mở khóa toàn bộ GPT-2 để tinh chỉnh hài hòa cả thị giác và ngôn ngữ với phân tầng Learning Rate 10x. Tăng số epochs lên tối đa 30 epochs để mô hình hội tụ sâu, kết hợp Early Stopping để phòng chống Overfitting.
* **Cấu hình Huấn luyện & Phân tầng Tốc độ học (Differential Learning Rates)**:
  - **Số epochs tối đa**: `max_epochs = 30`.
  - **Trạng thái GPT-2**: `param.requires_grad = True`.
  - **Bộ tối ưu & Tốc độ học**:
    ```python
    optimizer = torch.optim.AdamW([
        {'params': model.module.resampler.parameters(), 'lr': 1e-4, 'weight_decay': 0.01},
        {'params': model.module.gpt2.parameters(),      'lr': 1e-5, 'weight_decay': 0.01}  # Nhỏ hơn 10x!
    ])
    ```
  - **Lập lịch suy giảm (LR Scheduler)**:
    - Warmup tuyến tính: 5% tổng số bước huấn luyện (~1 epoch).
    - Cosine Annealing: Suy giảm nhịp nhàng:
      - `lr_resampler`: từ `1e-4` về `1e-6` (`eta_min = 1e-6`).
      - `lr_gpt2`: từ `1e-5` về `5e-7` (`eta_min = 5e-7`).
  - **Kiểm soát độ dốc (Gradient Clipping)**: `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
* **Cơ chế Dừng sớm Toàn diện (Early Stopping Class)**:
  ```python
  class EarlyStopping:
      def __init__(self, patience=6, min_delta=0.001, mode='min'):
          self.patience = patience
          self.min_delta = min_delta
          self.mode = mode
          self.counter = 0
          self.best_score = float('inf') if mode == 'min' else -float('inf')
          self.early_stop = False
          self.best_weights = None

      def __call__(self, current_score, model):
          improved = (current_score < self.best_score - self.min_delta) if self.mode == 'min' \
                     else (current_score > self.best_score + self.min_delta)
          if improved:
              self.best_score = current_score
              self.counter = 0
              self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
              return True  # Cải thiện -> Lưu checkpoint
          else:
              self.counter += 1
              if self.counter >= self.patience:
                  self.early_stop = True
              return False
  ```
  - `patience = 6`: Cho phép mạng thử nghiệm trong 6 epochs trước khi kích hoạt dừng, đủ kiên nhẫn để vượt qua các vùng yên ngựa (saddle points).
  - Tự động nạp lại `self.best_weights` khi vòng lặp dừng.
* **Cơ chế Lưu Checkpoints Kép (Best & Last)**:
  - Nếu `improved == True`:
    - Lưu: `/tmp/checkpoints/best_captioning_module2_v6.pth.tar`.
    - Tự động tải lên Hugging Face Hub qua `api.upload_file()`.
  - Kết thúc mỗi epoch:
    - Lưu: `/tmp/checkpoints/last_captioning_module2_v6.pth.tar`.
* **Đầu ra (Outputs)**:
  * Nhật ký huấn luyện hoàn tất; checkpoint tốt nhất và checkpoint cuối cùng được bảo toàn an toàn trên cả đĩa NVMe và Hugging Face Hub.

---

### CELL 8: TỔNG HỢP NHẬT KÝ HUẤN LUYỆN (LOSS HISTORY & LOSS.MD)
* **Mục tiêu**: Thu thập toàn bộ dữ liệu lịch sử huấn luyện từ Pha 2A và Pha 2B, xuất ra định dạng JSON và tệp Markdown trực quan.
* **Thao tác xử lý (Operations)**:
  1. Gom dữ liệu các epochs: `epoch`, `phase`, `train_loss`, `val_loss`, `l_cap`, `l_orth`, `orth_score`, `lr_resampler`, `lr_gpt2`, `time_sec`, `vram_mb`.
  2. Xuất file: `/tmp/output_v6/loss_history.json`.
  3. Tạo bảng Markdown `loss.md` hiển thị trực quan các đường cong suy giảm loss và mức độ trực giao hóa của các query tokens.
  4. Đẩy file `loss.md` lên Hugging Face Hub để lưu trữ lâu dài.
* **Đầu ra (Outputs)**:
  * Bảng tổng hợp Loss hoàn chỉnh được in trực tiếp trên giao diện Notebook.

---

### CELL 9: SUY LUẬN ORACLE CAPTIONING TRÊN TẬP VALIDATION (BEAM SEARCH K=3)
* **Mục tiêu**: Sử dụng checkpoint tốt nhất (`best_captioning_module2_v6.pth.tar`) để sinh câu bình luận cho toàn bộ các mốc sự kiện Ground Truth trong tập Validation.
* **Cấu hình Giải mã (Decoding Parameters)**:
  - `num_beams`: 3
  - `repetition_penalty`: 1.2
  - `no_repeat_ngram_size`: 3
  - `max_new_tokens`: 35
  - `min_length`: 10
* **Quy trình Thực thi**:
  1. Nạp trọng số tốt nhất vào mô hình ở chế độ `eval()`.
  2. Lặp qua từng trận đấu trong tập Validation:
     - Tại mỗi mốc $t_{\text{gt}}$, lấy đúng 1 vector $f_{t^*} \in \mathbb{R}^{736}$.
     - Đưa qua `ChannelQueryResampler` $\to Z_{\text{vis}} \in \mathbb{R}^{1 \times M \times 768}$.
     - GPT-2 sinh câu bình luận tiếng Anh hoàn chỉnh.
  3. Gom các câu dự đoán theo đúng định dạng SoccerNet Official Submission:
     ```json
     {
       "predictions": {
         "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley": [
           {
             "gameTime": "1 - 14:20",
             "label": "",
             "position": "860000",
             "description": "[PLAYER] ([TEAM]) sends a lovely cross into the penalty area, but the defender clears."
           }
         ]
       }
     }
     ```
  4. Lưu kết quả ra file: `/tmp/output_v6/results_oracle_captioning.json`.
* **Đầu ra (Outputs)**:
  * File kết quả dự đoán hoàn chỉnh cho toàn bộ các trận đấu Validation.

---

### CELL 10: TÍNH TOÁN BỘ CHỈ SỐ CHUẨN BENCHMARK (ORACLE CAPTIONING GT)
* **Mục tiêu**: Thực thi script đánh giá NLP chuẩn mực, tính toán chính xác 100% các chỉ số so khớp với file [official_evaluation_results.json](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/result/SoccerNet_DVC_Submission_and_Results/official_evaluation_results.json).
* **Các chỉ số được đo lường**:
  1. **Chỉ số Ngôn ngữ SoccerNet Benchmark**:
     - **Bleu_1, Bleu_2, Bleu_3, Bleu_4**
     - **METEOR**
     - **ROUGE_L**
     - **CIDEr** (Thước đo quan trọng nhất phạt nặng câu trùng lặp)
  2. **Chỉ số Đa dạng & Chống Mode Collapse**:
     - **Distinct-1**: Tỷ lệ unigram độc nhất / tổng số từ.
     - **Distinct-2**: Tỷ lệ bigram độc nhất / tổng số cụm 2 từ.
     - **Tỷ lệ trùng lặp câu cực đại (Max Repetition Rate)**: Số lần câu phổ biến nhất xuất hiện / tổng số dự đoán.
* **Thao tác xử lý (Operations)**:
  1. Nạp file kết quả dự đoán và file Ground Truth `Labels-caption.json`.
  2. Sử dụng thư viện đánh giá chuẩn SoccerNet-Caption (kế thừa từ `pycocoevalcap` & `nltk`).
  3. Xuất file kết quả đánh giá: `/tmp/output_v6/oracle_evaluation_results.json`.
  4. Hiển thị bảng so sánh đối đầu toàn diện:
     - Baseline SoccerNet (CVPR 2023)
     - DeLTA Lab Gốc (Baidu Features)
     - E2E-Spot v4 Clean
     - E2E-Spot v5 Clean
     - **E2E-Spot v6 Module 2 (Thực nghiệm mới)**
* **Đầu ra (Outputs)**:
  * Bảng điểm chính thức khẳng định mức độ hồi sinh của chất lượng ngôn ngữ (BLEU-4 tăng trưởng, CIDEr vượt bậc, Distinct-2 $\ge 0.45$).

---

### CELL 11: ĐÓNG GÓI ARTIFACTS, XUẤT BẢN BÁO CÁO & ĐỒNG BỘ LÊN HUGGING FACE HUB
* **Mục tiêu**: Đóng gói toàn bộ kết quả, đồng bộ vĩnh viễn lên Hugging Face Hub, dọn dẹp các tệp tạm thời và đảm bảo thư mục `/kaggle/working/` duy trì chuẩn Zero-Disk Footprint.
* **Danh mục Artifacts cần đồng bộ**:
  1. Trọng số mô hình: `best_captioning_module2_v6.pth.tar` & `last_captioning_module2_v6.pth.tar`.
  2. Nhật ký & Lịch sử Loss: `loss_history.json` & `loss.md`.
  3. Kết quả sinh câu bình luận từng trận: `results_oracle_captioning.json`.
  4. Báo cáo chỉ số chính thức: `oracle_evaluation_results.json`.
* **Thao tác xử lý (Operations)**:
  1. Đồng bộ từng artifact lên repo: `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` tại thư mục con `v6_module2_captioning/` bằng hàm an toàn có retry:
     ```python
     def upload_with_retry(api, local_path, repo_id, subfolder, max_retries=3):
         filename = os.path.basename(local_path)
         path_in_repo = f"{subfolder}/{filename}"
         for attempt in range(max_retries):
             try:
                 api.upload_file(
                     path_or_fileobj=local_path,
                     path_in_repo=path_in_repo,
                     repo_id=repo_id,
                     repo_type="model"
                 )
                 print(f"✅ Đã tải lên thành công: {path_in_repo}")
                 return True
             except Exception as e:
                 print(f"⚠️ Thử lại {attempt+1}/{max_retries} do lỗi: {e}")
                 time.sleep(3)
         return False
     ```
  2. Kiểm tra dung lượng thư mục `/kaggle/working/`: xác nhận không có file rác vượt quá giới hạn 19.6 GB.
  3. Hoàn tất phiên chạy, in thông điệp tổng kết và đường dẫn truy cập Artifacts trên Hugging Face.
* **Đầu ra (Outputs)**:
  * Toàn bộ tài nguyên được lưu trữ vĩnh viễn trên đám mây; phiên làm việc kết thúc sạch sẽ và an toàn 100%.

---

## IV. BẢNG CHECKLIST PHÒNG VỆ CÁC LỖI KINH ĐIỂN TRÊN KAGGLE

| Tình huống rủi ro trên Kaggle | Nguyên nhân kỹ thuật | Biện pháp phòng vệ chủ động trong Notebook V6 |
| :--- | :--- | :--- |
| **Kernel sập bất ngờ (Code 137 - OOM)** | `np.load` toàn bộ 471 file `.npy` vào RAM cùng lúc. | Bắt buộc mở file bằng `mmap_mode='r'`, chỉ nạp đúng 1 vector $736d$ khi batch gọi. RAM luôn $< 600$ MB. |
| **GPU Out of Memory (CUDA OOM)** | Bị phân mảnh VRAM hoặc gradient tích lũy không giải phóng. | Bật `expandable_segments:True`, dùng Mixed Precision FP16 (`autocast`), dọn bộ nhớ bằng `torch.cuda.empty_cache()` sau mỗi epoch. |
| **Lệch tải VRAM giữa GPU_0 và GPU_1** | GPU_0 phải gánh master overhead của `DataParallel` khi gom logits. | Chia batch size đều cho 2 GPU ($16 \times 2 = 32$); độ dài chuỗi tối đa khống chế ở mức 40 tokens. |
| **Đĩa đầy (Disk Quota 19.6 GB Exceeded)** | Lưu cache Hugging Face, Torch hoặc checkpoints trong `/kaggle/working/`. | Điều hướng 100% cache và checkpoints sang phân vùng `/tmp/` (> 73 GB NVMe). Thư mục `/kaggle/working/` duy trì 0 Bytes rác. |
| **Mất kết nối mạng (Network Disconnect)** | Phiên chạy ngắt giữa chừng khiến mất toàn bộ checkpoints. | Cơ chế Auto-Sync: Sau mỗi lần đạt Best Val Loss, file `.pth.tar` được đẩy ngay lập tức lên Hugging Face Hub. |
| **Lỗi thư viện NLTK / SPICE thiếu data** | Kaggle không có sẵn wordnet hoặc punkt trong môi trường offline. | Tải âm thầm các gói NLTK vào `/tmp/nltk_data/` ngay tại Cell 1 và thêm vào `nltk.data.path`. |
| **LLM sinh lặp vô tận (Mode Collapse)** | Giải mã tham lam (Greedy) trên mô hình bị overfit văn bản. | Beam Search ($k=3$), Repetition Penalty ($1.2$), No-repeat 3-gram, kết hợp hàm phạt trực giao $\mathcal{L}_{\text{orth}}$. |
| **Trùng lặp Query (Query Degeneracy)** | $M$ queries trong Module 2 học cùng một thông tin giống nhau. | Áp dụng Hàm phạt trực giao $\mathcal{L}_{\text{orth}}$ ép góc Cosine giữa các cặp visual tokens tiến về 0. |
| **Overfitting khi tăng số Epochs** | Huấn luyện quá dài khiến Val Loss bật tăng sau khi hội tụ sâu. | Áp dụng **Early Stopping (Patience = 6)** tự động dừng và khôi phục trọng số tốt nhất (`best_weights`). |
| **Sốc gradient & Phân kỳ trọng số (Divergence)** | Learning Rate cố định quá cao hoặc không có giai đoạn khởi động. | Lập lịch **Cosine Annealing với Warmup 5%**, hạ dần về $\text{min LR} = 1\text{e-}6$ và kẹp gradient `max_norm = 1.0`. |