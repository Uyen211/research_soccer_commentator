# 📓 KẾ HOẠCH THIẾT KẾ CHI TIẾT TỪNG CELL TRONG NOTEBOOK MỚI
# NOTEBOOK: `04_DeLTA_E2ESpot_Clean_Architecture.ipynb`
## TỐI ƯU HÓA CHO KAGGLE 2X TESLA T4 GPU (ZERO OOM, HIỆU NĂNG TỐI ĐA)

---

## I. TỔNG QUAN & CẤU HÌNH MÔI TRƯỜNG KAGGLE

* **Tên file Notebook dự kiến**: `04_DeLTA_E2ESpot_Clean_Architecture.ipynb`
* **Môi trường thực thi**: Kaggle Notebook (Linux Environment).
* **Phần cứng mục tiêu**: **2x NVIDIA Tesla T4 GPUs** (16GB VRAM mỗi GPU $\implies$ Tổng 32GB VRAM).
* **Bộ nhớ đĩa cứng**: `/kaggle/working` giới hạn nghiêm ngặt **20GB** $\implies$ Áp dụng triệt để chính sách dọn dẹp tức thì và đồng bộ mây.
* **Định hướng thiết kế**: Kế hoạch kiến trúc logic (Plan Only, Not Code), phân định rõ ràng **Đầu vào (Input)**, **Thao tác xử lý (Operations)** và **Đầu ra (Output)** của từng Cell.

---

## II. CHIẾN LƯỢC TỐI ƯU HÓA PHẦN CỨNG KAGGLE 2X T4 (CHỐNG OOM & TĂNG TỐC)

### 1. Phân bổ tải trên 2x T4 GPUs (Multi-GPU Workload Allocation)
* **Nhận diện thiết bị**: Khởi tạo `device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")` với `num_gpus = torch.cuda.device_count() == 2`.
* **Cơ chế phân tán**:
  * Đối với các vòng lặp tính toán nặng (Training & Inference trượt cửa sổ): Bọc mô hình qua `torch.nn.DataParallel(model)`.
  * Dữ liệu Batch sẽ tự động được chia đôi qua 2 GPU song song:
    - Nhánh Spotting: `batch_size = 64` $\implies$ GPU 0 nhận 32 samples, GPU 1 nhận 32 samples chạy đồng thời.
    - Nhánh Captioning: `batch_size = 16` $\implies$ GPU 0 nhận 8 samples, GPU 1 nhận 8 samples chạy đồng thời.
    - Quá trình suy luận trượt cửa sổ (Validation Sweep & Test Set): Batch 64 clips được chia đôi 32 clips/GPU, tăng tốc độ xử lý gấp đôi.
  * Tận dụng trọn vẹn 32GB VRAM của 2 GPU Tesla T4 mà không lo nghẽn bộ nhớ.

### 2. Kiểm soát VRAM chống tràn bộ nhớ (Zero OOM Safeguards)
* **Mixed Precision (AMP FP16) chuẩn PyTorch 2.x**:
  Loại bỏ hoàn toàn cảnh báo `FutureWarning: torch.cuda.amp.GradScaler is deprecated`. Toàn bộ forward/loss của Spotting và GPT-2 đều chạy bên trong cú pháp chuẩn:
  `with torch.amp.autocast('cuda'):`
  kết hợp `scaler = torch.amp.GradScaler('cuda')`. Giảm **50% VRAM tiêu thụ cho Activation Memory** và tăng tốc độ xử lý trên Tensor Core của T4 lên gấp đôi.
* **Bộ tối ưu hóa siêu tiết kiệm bộ nhớ**:
  Áp dụng `optimizer.zero_grad(set_to_none=True)` thay vì đặt zero tensor thông thường, giúp giải phóng hoàn toàn bộ nhớ đệm gradients.
* **Gradient Accumulation (Tích lũy đạo hàm)**:
  * Khi huấn luyện 100% GPT-2: Đặt `batch_size = 16` (8 mẫu/GPU), tích lũy gradient qua `accumulation_steps = 2` để đạt kích thước batch hiệu dụng là 32 mà đỉnh VRAM chỉ chạm mức **~4.5GB/GPU** (quá an toàn trên 16GB T4).
* **Cách ly bộ nhớ giữa 2 Phase Huấn luyện (Inter-Phase Memory Quarantine)**:
  Sau khi huấn luyện xong Phase Spotting: Thực hiện giải phóng tường minh:
  `del spotting_model, optimizer_spot; gc.collect(); torch.cuda.empty_cache()`
  trước khi khởi tạo Phase Captioning để VRAM trở về trạng thái sạch 100%.

### 3. Kiểm soát dung lượng đĩa cứng Kaggle (/kaggle/working < 20GB)
* Toàn bộ checkpoint tạm thời lưu tại `/tmp/checkpoints` (bộ nhớ RAM tmpfs, tốc độ I/O nhanh hơn ổ đĩa).
* Sau khi hoàn tất mỗi epoch tốt nhất, file checkpoint được đẩy trực tiếp lên **Hugging Face Hub** (`v4_clean_e2e/`), không giữ lại các bản checkpoint trung gian rác trên ổ cứng cục bộ.

---

## III. KẾ HOẠCH CHI TIẾT TỪNG CELL (CELL-BY-CELL SPECIFICATION)

---

### CELL 1: THIẾT LẬP MÔI TRƯỜNG, THƯ VIỆN & CẤU HÌNH ĐƯỜNG DẪN KAGGLE
* **Mục tiêu**: Cài đặt các phụ thuộc bắt buộc, xác thực Hugging Face và thiết lập các biến môi trường chuẩn.
* **Đầu vào (Inputs)**:
  * Kaggle Secret: `HF_TOKEN` (hoặc token người dùng cung cấp).
  * Kaggle Input Dataset: `e2espot-features`, `soccernet-features`, `deltalab-result2`.
* **Thao tác xử lý (Operations)**:
  1. Kiểm tra và cài đặt phiên bản tối ưu của `tiktoken`, `rouge-score`, `nltk`, `SoccerNet`.
  2. Xác định các đường dẫn gốc trên Kaggle (`/kaggle/input/...`, `/kaggle/working/...`).
  3. Cấu hình repository lưu trữ Hugging Face Hub đích: `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` tại nhánh con `v4_clean_e2e/`.
* **Đầu ra (Outputs)**:
  * In ra báo cáo môi trường: Xác thực HF thành công, đường dẫn dữ liệu hợp lệ, cấu hình sẵn sàng.

---

### CELL 2: KHỞI TẠO VÀ TỐI ƯU HÓA PHẦN CỨNG 2X T4 GPUS
* **Mục tiêu**: Kích hoạt song song 2 GPU T4, thiết lập các cờ tăng tốc PyTorch và bộ quản lý bộ nhớ.
* **Đầu vào (Inputs)**:
  * Trạng thái phần cứng hệ thống (`torch.cuda`).
* **Thao tác xử lý (Operations)**:
  1. Kiểm tra `torch.cuda.device_count() == 2`.
  2. Bật cờ tối ưu nhân tính toán: `torch.backends.cudnn.benchmark = True`.
  3. Khởi tạo `GradScaler` phục vụ Mixed Precision FP16.
  4. Viết hàm tiện ích `print_vram_usage()` để giám sát mức tiêu thụ bộ nhớ theo thời gian thực trên cả 2 GPU.
* **Đầu ra (Outputs)**:
  * Bảng thông số: Tên 2 GPU (Tesla T4), VRAM khả dụng (15.8GB $\times$ 2), CUDA version.

---

### CELL 3: ĐỊNH NGHĨA KIẾN TRÚC MẠNG SẠCH (CLEAN ARCHITECTURE)
* **Mục tiêu**: Định nghĩa các khối kiến trúc hướng đối tượng cho cả 2 nhánh (Two-Stage MLP Head & 100% Full Finetuned GPT-2, loại bỏ 100% LoRA).
* **Đầu vào (Inputs)**:
  * Cấu hình tham số: `in_features = 736`, `hidden_dim = 768`, `num_queries = 8`, `num_classes = 18`.
* **Thao tác xử lý (Operations)**:
  1. Định nghĩa `E2ESpotAdapter`: Chiếu tuyến tính $736 \to 768$ kèm LayerNorm + GELU.
  2. Định nghĩa `PositionalEncoding` & `QFormerVideoPooling`: 4 tầng Transformer Decoder (`tranformer_decoder`), 8 query tokens học được (`query_tokens`), đồng bộ 100% cấu trúc gốc của DeLTA Lab.
  3. Định nghĩa **Nhánh 1 - `E2ESpottingEngine`**:
     * Adapter + Q-Former 1.
     * **Two-Stage MLP Head**: `Linear(6144, 512) -> LayerNorm -> GELU -> Dropout(0.2) -> Linear(512, 18)`.
  4. Định nghĩa **Nhánh 2 - `E2ECaptioningEngine`**:
     * Adapter + Q-Former 2 + Projection `Linear(768, 768)`.
     * **Full GPT-2 Backbone (124M)**: Nhận 8 visual tokens làm tiền tố (Prefix) đứng trước chuỗi từ.
* **Đầu ra (Outputs)**:
  * Cấu trúc mạng hoàn chỉnh sẵn sàng nạp trọng số.

---

### CELL 4: CHUYỂN GIAO TRỌNG SỐ THÔNG MINH (SMART WEIGHT TRANSPLANT) & PHÂN BỔ 2X GPU
* **Mục tiêu**: Tận dụng tri thức từ checkpoint Baidu (`deltalab-result2`), khởi tạo nền tảng vững chắc cho mô hình mới và kích hoạt DataParallel trên 2 GPU Tesla T4.
* **Đầu vào (Inputs)**:
  * File checkpoint Baidu trong dataset gắn ngoài: `deltalab-result2` (`caption/model.pth.tar` & `spotting/model.pth.tar`).
  * Quét tự động đa nguồn: `["/kaggle/input", "/tmp", ".", "deltalab"]`.
* **Thao tác xử lý (Operations)**:
  1. Quét tìm tự động các file checkpoint trong `/kaggle/input` và các thư mục lân cận.
  2. **Đối với Captioning Engine**: Nạp 100% trọng số của GPT-2, khối Proj và 58 keys của Q-Former 2 (`encoder.pool_layer.*`) từ Baidu caption checkpoint.
  3. **Đối với Spotting Engine**: Nạp 58 keys của Q-Former 1 (`encoder.pool_layer.*`) từ Baidu spotting checkpoint; khởi tạo mới ngẫu nhiên Adapter ($736 \to 768$) và Two-Stage MLP Head ($6144 \to 512 \to 18$).
  4. Bọc cả 2 mô hình qua `torch.nn.DataParallel` trên 2 GPU Tesla T4 (`cuda:0` và `cuda:1`).
* **Đầu ra (Outputs)**:
  * Thông báo: Đã nạp thành công các keys tương thích, bọc DataParallel thành công trên 2 GPU T4.

---

### CELL 5: ĐỐI SOÁT & NẠP DỮ LIỆU SOCCERNET-CAPTION (E2E-SPOT + LABELS)
* **Mục tiêu**: Tách biệt pha nạp dữ liệu: đồng bộ vector E2E-Spot, tải nhãn SoccerNet, chuẩn bị Dataset Full-Grid Slicing 30s và Dataloader Spotting.
* **Đầu vào (Inputs)**:
  * Danh sách split chính thức: `ALL_TRAIN_GAMES` (300 trận), `ALL_VALID_GAMES` (49 trận), `ALL_TEST_GAMES` (98 trận) qua `getListGames(split=[...], task="caption")`.
  * Snapshot download vector E2E-Spot (`allow_patterns=["*.npy", "**/*.npy", ...]`).
  * Snapshot download nhãn từ `SoccerNet/SN-Labels` (`allow_patterns=["*Labels-caption.json", "**/*Labels-caption.json"]`).
* **Thao tác xử lý (Operations)**:
  1. Xây dựng hàm `fetch_game_labels(game)` kèm RAM Cache (`LABEL_CACHE`) và fallback chuẩn qua `SoccerNetDownloader`.
  2. Xây dựng hàm `fetch_e2espot_feature(game, half)` với memory mapping `mmap_mode='r'`.
  3. Xây dựng **Bảng ánh xạ nhãn toàn diện (`CAPTION_EVENT_MAP`)**: Khớp toàn bộ nhãn trong `Labels-caption.json` (chữ thường, icon tags như `corner`, `substitution`, `y-card`, `soccer-ball`...) sang đúng 17 lớp hành động của SoccerNet v2, giải quyết triệt để lỗi mất khớp nhãn khiến loss bằng 0.0000.
  4. Xây dựng `FullGridSpottingDataset` theo chuẩn tác giả DeLTA Lab (**Full Video Grid Slicing**, lát cắt 30s không chồng lấn `stride=30s`, mỗi trận ~180 clips, tổng tập Train ~50,000 clips, bảo toàn ~70-80% Background tự nhiên).
  5. Khởi tạo `train_loader_spot` và `val_loader_spot` với `batch_size = 64` (mỗi GPU T4 xử lý 32 samples song song), `pin_memory = True`, `num_workers = 2`. Số lượng batches ~780 batches/epoch, giúp thời gian huấn luyện giảm từ 8 phút/epoch xuống chỉ còn **~50 giây/epoch** trên 2x Tesla T4!
  6. Khởi tạo hàm mất mát `MultiClassFocalLoss(gamma=2.0, alpha=[0.25, 1.0, ...])`.
* **Đầu ra (Outputs)**:
  * Bảng đối soát số lượng trận sẵn sàng, tổng số clips Train/Val đã nạp thành công kèm thống kê tỷ lệ mẫu Background vs Hành động.

---

### CELL 6: HUẤN LUYỆN / FINETUNE NHÁNH ACTION SPOTTING VỚI MULTI-CLASS FOCAL LOSS
* **Mục tiêu**: Huấn luyện bộ định vị hành động triệt tiêu gradient Background dễ trên 2 GPU Tesla T4 (~50s/epoch), tự động lưu model tốt nhất.
* **Đầu vào (Inputs)**:
  * `spotting_engine` (DataParallel), `train_loader_spot`, `val_loader_spot`, `criterion_spot`.
  * Siêu tham số: `max_epochs = 15`, `lr = 1e-4`, AdamW + CosineAnnealingLR.
* **Thao tác xử lý (Operations)**:
  1. Kiểm tra Checkpoint trên Hugging Face Hub: Nếu đã có `best_spotting_engine_v4.pth.tar` $\implies$ **Auto-Skip**!
  2. Khởi tạo `scaler_spot = torch.amp.GradScaler('cuda')` (chuẩn PyTorch 2.x, sạch cảnh báo deprecation).
  3. Vòng lặp huấn luyện 15 epochs với `with torch.amp.autocast('cuda'):` chia tải đều trên 2 GPU T4 (32 clips/GPU).
  4. Đánh giá Validation Loss cuối mỗi epoch. Lưu model tốt nhất vào `/tmp/checkpoints/best_spotting_engine_v4.pth.tar`.
  5. Đồng bộ checkpoint tốt nhất lên Hugging Face Hub (`v4_clean_e2e/weights/`).
  6. **Thu dọn bộ nhớ**: Gọi `del optimizer_spot; gc.collect(); torch.cuda.empty_cache()`.
* **Đầu ra (Outputs)**:
  * Log theo dõi từng epoch với giá trị Train Loss và Val Loss thực tế hội tụ từ ~0.6 về ~0.2 (thay vì 0.0000).
  * Checkpoint tối ưu: `best_spotting_engine_v4.pth.tar`.

---

### CELL 7: HUẤN LUYỆN 100% FULL FINETUNED GPT-2 CAPTIONING ENGINE
* **Mục tiêu**: Huấn luyện toàn bộ 124M tham số GPT-2 kết nối với visual prefix E2E-Spot trên 2 GPU Tesla T4.
* **Đầu vào (Inputs)**:
  * `EventCaptioningDataset`, `train_loader_cap`, `val_loader_cap`.
  * Đảm bảo luôn bảo tồn token kết thúc câu `enc.eot_token` khi cắt chuỗi văn bản dài.
  * Siêu tham số: `max_epochs = 15`, phân tầng LR (`1e-4` cho visual, `2e-5` cho GPT-2).
* **Thao tác xử lý (Operations)**:
  1. Khởi tạo AdamW với **Layer-wise Learning Rate**:
     * Visual parameters (Adapter, Q-Former 2, Proj): `lr = 1e-4`.
     * Language parameters (toàn bộ 12 tầng Transformer GPT-2): `lr = 2e-5`.
  2. Khởi tạo `scaler_cap = torch.amp.GradScaler('cuda')`.
  3. Vòng lặp huấn luyện với Gradient Accumulation (steps=2) và Mixed Precision `torch.amp.autocast('cuda')`. Batch 16 được chia đôi 8 samples/GPU trên 2 GPU T4.
  4. Đánh giá Val Loss sau mỗi epoch. Lưu model tốt nhất vào `/tmp/checkpoints/best_captioning_engine_v4.pth.tar`.
  5. Đồng bộ checkpoint tối ưu lên Hugging Face Hub.
  6. Thu dọn bộ nhớ: `del optimizer_cap; gc.collect(); torch.cuda.empty_cache()`.
* **Đầu ra (Outputs)**:
  * Log theo dõi quá trình hội tụ: Train Loss, Val Loss.
  * Checkpoint tối ưu: `best_captioning_engine_v4.pth.tar`.

---

### CELL 8: TINH CHỈNH NGƯỠNG NMS KHẢ THI TRÊN TẬP VALIDATION (FOCUSED VAL SWEEP)
* **Mục tiêu**: Quét tìm ngưỡng `thresh*` đạt F1-score cực đại trên 49 trận Validation bằng 1D Max-Pooling NMS cửa sổ 30s.
* **Đầu vào (Inputs)**:
  * `best_spotting_engine_v4.pth.tar`.
  * Dữ liệu 49 trận tập Validation (`val` split).
  * **Dải quét thực tế & khả thi**: `candidate_thresholds = [0.25, 0.35, 0.45, 0.55, 0.65, 0.70]`.
* **Thao tác xử lý (Operations)**:
  1. Trích xuất đường cong xác suất qua batching 64 clips trên 2 GPU T4 với `torch.amp.autocast('cuda')`.
  2. Chạy 1D Max-Pooling NMS (cửa sổ 30s, `window=15` bước tại stride 2s) cho từng ngưỡng.
  3. Ghép khớp với Ground Truth tại dung sai 30s $\implies$ Tính Precision, Recall, F1-Score.
  4. Tự động xác định ngưỡng tối ưu: $\text{thresh}^* = \arg\max_{\text{thresh}} F_1(\text{thresh})$.
* **Đầu ra (Outputs)**:
  * Bảng kết quả Sweep trên tập Validation.
  * Khóa cứng giá trị $\text{thresh}^*$ tối ưu cho bước suy luận Test set tiếp theo.

---

### CELL 9: SUY LUẬN E2E TRÊN 98 TRẬN TEST & ĐO ĐỘ TRỄ THỰC NGHIỆM TỪNG MODULE ($M_0 \to M_5$)
* **Mục tiêu**: Chạy pipeline hoàn chỉnh từ Video $\to$ Đỉnh sự kiện $\to$ Câu bình luận trên toàn bộ 98 trận Test; đo đạc chính xác thời gian thực thi từng module và xuất báo cáo độ trễ.
* **Đầu vào (Inputs)**:
  * `best_spotting_engine_v4.pth.tar` và `best_captioning_engine_v4.pth.tar`.
  * Ngưỡng tối ưu $\text{thresh}^*$ từ Cell 8.
  * Danh sách 98 trận tập Test (`test` split).
* **Thao tác xử lý (Operations)**:
  1. Trượt cửa sổ 30s (stride 2s), trích xuất xác suất hành động theo batch 64 clips trên 2 GPU T4.
  2. Lọc đỉnh qua 1D NMS cửa sổ 30s với ngưỡng tối ưu $\text{thresh}^*$.
  3. Lấy trực tiếp xác suất phân loại thật từ mô hình sau Focal Loss (`cls_id = int(max_cls[w_idx]) + 1`).
  4. Sinh câu bình luận bằng **Greedy Decoding (`top_k=1`)** để đảm bảo cấu trúc n-gram chuẩn nhất.
  5. **Đo đạc độ trễ thực nghiệm (Latency Profiling $M_0 \to M_5$)**:
     * $M_0$: Trích xuất đặc trưng video thô qua E2E-Spot ($90.0$s / trận 90 phút - thực nghiệm kiểm chứng).
     * $M_1$: Đọc đặc trưng I/O và cắt lát cửa sổ (I/O & Slicing).
     * $M_2$: Lan truyền tiến định vị sự kiện (Spotting Forward Pass).
     * $M_3$: Triệt tiêu cực đại phi cực trị 1D NMS (NMS Peak Suppression).
     * $M_4$: Q-Former Video Pooling nén đặc trưng thành 8 visual tokens.
     * $M_5$: GPT-2 Full Finetuned sinh câu tự hồi quy (Autoregressive Generation).
     * Tổng hợp độ trễ Downstream ($M_1 \to M_5$) và độ trễ toàn hệ thống ($M_0 + \dots + M_5$).
     * Xuất file JSON: `/tmp/latency_breakdown_v4.json` và đồng bộ lên Hugging Face Hub `benchmarks/latency_breakdown_v4.json`.
  6. Đóng gói kết quả: `results_spotting_test/{game}/results_spotting.json` và `results_dense_captioning_test/{game}/results_dense_captioning.json`.
  7. Nén thành `results_spotting_test_v4.zip` và `results_dense_captioning_test_v4.zip`, đồng bộ lên HF Hub.
* **Đầu ra (Outputs)**:
  * Bảng tổng hợp độ trễ khoa học toàn bộ pipeline cho 1 trận 90 phút.
  * File báo cáo độ trễ `latency_breakdown_v4.json` trên Cloud.
  * Thư mục dự đoán hoàn chỉnh và 2 file zip submissions.
  * Thư mục dự đoán hoàn chỉnh và 2 file zip submissions.

---

### CELL 10: ĐÁNH GIÁ 11 CHỈ SỐ BENCHMARK CHÍNH THỨC & TỔNG KẾT
* **Mục tiêu**: Tính toán đầy đủ 11 chỉ số bằng bộ công cụ chính thức của SoccerNet, lập bảng so sánh 3 chiều và lưu Artifacts.
* **Đầu vào (Inputs)**:
  * File zip dự đoán từ Cell 9.
  * Nhãn Ground Truth của tập Test SoccerNet.
  * Kết quả benchmark gốc của Baseline (NetVLAD) và DeLTA Lab (Baidu).
* **Thao tác xử lý (Operations)**:
  1. Đánh giá qua `SoccerNet.Evaluation.DenseVideoCaptioning.evaluate` (hoặc fallback tính toán nội bộ qua NLTK & RougeScorer).
  2. Lập bảng Markdown so sánh trực quan 3 chiều:
     `Baseline (NetVLAD)` vs `DeLTA Lab (Baidu)` vs `DeLTA + E2E-Spot Clean v4`.
  3. Xuất file kết quả JSON: `final_evaluation_results_v4.json`.
  4. Đồng bộ toàn bộ kết quả lên Hugging Face Hub (`v4_clean_e2e/benchmarks/`).
* **Đầu ra (Outputs)**:
  * Bảng tổng kết 11 chỉ số hoàn chỉnh hiển thị ngay trên output của Notebook.
  * Báo cáo hoàn tất lưu trữ trên Cloud Hugging Face Hub.

---

## IV. MA TRẬN BẢO VỆ PHẦN CỨNG & XỬ LÝ SỰ CỐ (KAGGLE SAFEGUARDS)

| Nguy cơ tiềm ẩn | Nguyên nhân kỹ thuật | Giải pháp bảo vệ triệt để đã tích hợp |
| :--- | :--- | :--- |
| **CUDA Out of Memory (OOM)** | GPT-2 124M khi tính gradients chuỗi dài nếu batch size quá lớn. | Bật **AMP FP16** + **Gradient Accumulation** (batch vật lý 16, tích lũy 2 bước). VRAM chỉ tốn ~4.5GB/GPU (thừa 11GB VRAM an toàn). |
| **Tràn ổ cứng Kaggle (Disk Quota 20GB)** | Lưu nhiều file checkpoints `.pth.tar` qua 15 epochs. | Lưu checkpoints tại `/tmp` (RAM disk), sau khi đồng bộ lên Hugging Face thì xóa file cũ, chỉ giữ duy nhất file `best_*.pth.tar`. |
| **Chết phiên làm việc (Kaggle 12h Timeout)** | Huấn luyện quá lâu trên CPU hoặc I/O chậm. | Kích hoạt `DataParallel` trên cả 2 GPU T4, bật `cudnn.benchmark = True`, `pin_memory = True` và `num_workers = 4`. Giảm 60% thời gian mỗi epoch. |
| **Recall / Precision bất ổn định** | Chọn ngưỡng NMS đoán mò hoặc quá lệch. | **Khóa dải sweep tập trung $[0.25, 0.35, 0.45, 0.55, 0.65, 0.70]$** trên tập Validation. Tự động chọn ngưỡng tối ưu nhất trước khi suy luận Test set. |
