# 📓 KẾ HOẠCH THIẾT KẾ CHI TIẾT TỪNG CELL NOTEBOOK V5 (CHUẨN HÓA TOÀN DIỆN)
# NOTEBOOK: `05_DeLTA_E2ESpot_Clean_TwoStage_v5.ipynb`
## TÁI HIỆN 100% NGUYÊN BẢN DELTALAB TRÊN ĐẶC TRƯNG E2E-SPOT (736d @ 2 FPS)
## TƯƠNG THÍCH HOÀN HẢO KHÔNG GIAN NHÃN SOCCERNET-CAPTION (BẢO LƯU 62.7% NHÃN MỞ "")
## TỐI ƯU HÓA CHO KAGGLE DUAL GPU 2X TESLA T4 & ZERO-DISK FOOTPRINT

---

## I. TỔNG QUAN CHIẾN LƯỢC KỸ THUẬT V5

Phiên bản v5 khôi phục nguyên vẹn 100% các thuật toán và cấu trúc xử lý dữ liệu từ mã nguồn gốc của nhà vô địch DeLTA Lab (`deltalab/soccernet-caption-deltalab/`), đồng thời giải quyết triệt để bài toán phân phối nhãn đặc thù của giải đấu SoccerNet-Caption, chỉ thay thế duy nhất nguồn đặc trưng thị giác từ Baidu 8576d sang **E2E-Spot 736d @ 2 FPS** (tích hợp RegNet-Y + GSM + Bi-GRU):

1. **Bảo tồn 100% phân phối nhãn tự nhiên của SoccerNet-Caption**:
   * Khác với bài toán Action Spotting truyền thống (SoccerNet-v2 với 17 nhãn cứng), SoccerNet-Caption sử dụng file nhãn duy nhất `Labels-caption.json` (36.894 câu trên 471 trận).
   * **Nhãn rỗng `""` (Open Play / Bóng sống tấn công)**: Chiếm tới **62,69%** (23.128 câu), là các pha ban bật, sút bóng sống, đi bóng, cứu thua ngoạn mục. Bản gốc DeLTA Lab và kết quả nộp bài của Baidu giữ nguyên vẹn nhãn `""` này (`"label": ""`). Phiên bản v5 gán nhãn `""` là Lớp 1 (Open-Play), tuyệt đối không gạt bỏ.
   * Các nhãn có icon (Lớp 2..K): `corner` (11.85%), `substitution` (7.24%), `y-card` (5.17%), `whistle` (3.84%), `soccer-ball` (3.79%), `time` (1.98%), `injury` (1.28%), `penalty` (0.40%), `r-card` (0.14%).
   * Lớp 0: Background (Không có hành động).

2. **Khôi phục cơ chế Cắt lát Lưới và Offset thời gian chuẩn DeLTA Lab**:
   * Khi huấn luyện: Cắt lát `stride = 30s` (không chồng lấn), tạo $\approx 50.000$ clips tập Train, huấn luyện siêu tốc $\approx 50$ giây/epoch trên 2x Tesla T4.
   * Khi suy luận (Inference): Sử dụng `feats2clip` với **`stride = 1` frame (0.5 giây)** và **`off = window_size_frame / 2 = 15 giây`** (dòng 277-283 `dataset.py` bản gốc). Đảm bảo mốc thời gian hiện tại $t$ luôn nằm ngay chính giữa cửa sổ quan sát 30 giây hai chiều.

3. **Khôi phục thuật toán Greedy NMS (`while np.max >= thresh`)**:
   * Bỏ hoàn toàn hàm `max_pool1d` (thủ phạm gây bùng nổ 152 sự kiện ở v4 do bắt mọi sóng gợn cục bộ).
   * Kế thừa nguyên vẹn thuật toán NMS của bản gốc (dòng 360-378 `train.py`): Nhặt đỉnh có xác suất cao nhất toàn trận, gán giá trị `-1` để xóa sạch toàn bộ vùng $\pm 15$ giây xung quanh nó, lặp lại cho đến khi không còn điểm nào vượt ngưỡng `thresh`. Cơ chế này dập tắt hoàn toàn các gợn sóng nhiễu phụ, đưa số lượng sự kiện mỗi trận về đúng chuẩn tự nhiên $\approx 18 - 35$ sự kiện.

4. **Khôi phục cơ chế Nén Actionness Confidence khi Suy luận**:
   * Áp dụng chính xác dòng 320-325 `train.py` bản gốc: Tại mỗi frame, tìm lớp có xác suất cao nhất trong các lớp Action ($c \ge 1$), sau đó trích xuất cột xác suất Actionness tương ứng để đưa vào thuật toán Greedy NMS.

5. **Khôi phục chuẩn xác cấu trúc Visual Prefix `FT` trong GPT-2**:
   * Áp dụng chính xác dòng 180-195 `gpt.py` bản gốc: Ghép 8 tokens tiền tố thị giác vào đầu chuỗi từ vựng, nhưng hàm `lm_head` **chỉ tính trên các token văn bản sau vị trí `FT`** (`logits = self.lm_head(x[:, FT:, :])`).
   * Độ dài sinh câu tối đa: `max_seq_length = 100`, mô hình tự động kết thúc câu hoàn chỉnh khi gặp `<|endoftext|>`.

6. **Cải tiến duy nhất ở khâu sinh văn bản cuối cùng**:
   * Thay thế giải mã tham lam `top_k=1` bằng **Beam Search đa nhánh ($k=3$) kết hợp Repetition Penalty ($1.2$)**, triệt tiêu vĩnh viễn hiện tượng Mode Collapse mà vẫn bảo toàn 100% ngữ pháp tự nhiên.

---

## II. KẾ HOẠCH CHI TIẾT TỪNG CELL (CELL-BY-CELL SPECIFICATION)

### CELL 1: THIẾT LẬP MÔI TRƯỜNG, KAGGLE SECRETS, LOG FILTER & ZERO-DISK STORAGE
* **Mục tiêu**: Cài đặt các thư viện phụ thuộc, nạp khóa chứng thực từ Kaggle Secrets, cấu hình bộ lọc triệt tiêu log HTTP rác và điều hướng toàn bộ bộ nhớ đệm sang phân vùng NVMe `/tmp/`.
* **Đầu vào (Inputs)**:
  * Kaggle Secret: `HF_TOKEN`.
  * Repositories:
    * Feature Repo: `Elysia211/SoccerNet-Caption-E2ESpot-Features`.
    * Model Output Repo: `Elysia211/SoccerNet-DeLTA-E2ESpot-Models` (Subfolder: `v5_clean_e2e/`).
* **Thao tác xử lý (Operations)**:
  1. Cài đặt các gói: `tiktoken`, `rouge-score`, `nltk`, `SoccerNet`, `huggingface_hub`.
  2. Kích hoạt bộ lọc log sạch (`SuppressHttpRequestsFilter`), dập tắt hoàn toàn các thông báo HTTP spam.
  3. Thiết lập biến môi trường điều hướng toàn bộ cache của PyTorch và Hugging Face vào phân vùng `/tmp/` (> 73 GB NVMe).
  4. Khởi tạo hàm `sync_to_hf` phục vụ việc đồng bộ checkpoints và submissions lên Hugging Face Hub.
* **Đầu ra (Outputs)**:
  * Thông báo xác nhận môi trường phần mềm và phân vùng đĩa cứng NVMe đã sẵn sàng.

---

### CELL 2: KHỞI TẠO DUAL GPU 2X T4, ĐẶT SEED TẤT ĐỊNH & KIỂM SOÁT VRAM
* **Mục tiêu**: Kích hoạt song song 2 card GPU Tesla T4, thiết lập tính tái lập thực nghiệm và cấu hình chống phân mảnh bộ nhớ đồ họa.
* **Đầu vào (Inputs)**:
  * Trạng thái phần cứng GPU qua thư viện `torch.cuda`.
* **Thao tác xử lý (Operations)**:
  1. Khóa hạt giống ngẫu nhiên (Seed 42) trên toàn hệ thống (Python, Numpy, PyTorch, cuDNN).
  2. Bật cờ phân bổ bộ nhớ chống phân mảnh `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`.
  3. Kích hoạt chế độ tìm kiếm thuật toán tối ưu `torch.backends.cudnn.benchmark = True`.
  4. Định nghĩa hàm `print_vram_status()` giám sát dung lượng VRAM thực tế tiêu thụ trên từng card đồ họa.
* **Đầu ra (Outputs)**:
  * Bảng thông số chi tiết của 2 card Tesla T4 với 15.8 GB VRAM khả dụng mỗi card.

---

### CELL 3: ĐỊNH NGHĨA KIẾN TRÚC MẠNG V5 (ADAPTER, Q-FORMER, TWO-STAGE ACTION HEAD & GPT-2)
* **Mục tiêu**: Xây dựng cấu trúc các khối mạng độc lập theo đúng chuẩn DeLTA Lab gốc, tích hợp bộ chuyển đổi E2E-Spot Adapter.
* **Đầu vào (Inputs)**:
  * Kích thước vector đầu vào: 736 chiều (từ mô hình E2E-Spot).
  * Chiều không gian ẩn: 768 chiều.
  * Số lượng Query Tokens của Q-Former: 8 tokens.
  * Số lượng lớp phân loại Spotting: 11 lớp (Lớp 0: Background, Lớp 1: Open-Play `""`, Lớp 2..10: `corner`, `substitution`, `y-card`, `whistle`, `soccer-ball`, `injury`, `penalty`, `r-card`, `time`).
* **Thao tác xử lý (Operations)**:
  1. Định nghĩa `E2ESpotAdapter`: Chiếu tuyến tính $736 \to 768$ kèm LayerNorm, GELU và Dropout(0.1).
  2. Định nghĩa `PositionalEncoding` và `QFormerVideoPooling`: 4 tầng Transformer Decoder với 8 Query Tokens học được.
  3. Định nghĩa mô hình định vị sự kiện Giai đoạn 1 (`SpottingQFormerModel`): Ghép Adapter + Q-Former + Two-Stage MLP Action Head ($6144 \to 512 \to \text{num\_classes}$).
  4. Định nghĩa mô hình ngôn ngữ Giai đoạn 2 (`Video2CaptionGPT`): Tích hợp Adapter + Q-Former + Linear Projection ($768 \to 768$) và mạng GPT-2 Base (124M tham số).
  5. Đảm bảo cấu trúc ghép Visual Prefix `FT` trong GPT-2: Chỉ tính `self.lm_head(x[:, FT:, :])` trên các token văn bản theo đúng dòng 180-195 `gpt.py` bản gốc.
  6. Xây dựng thuật toán giải mã Beam Search đa nhánh ($k=3$) kết hợp Repetition Penalty ($1.2$) và No-repeat 3-gram.
* **Đầu ra (Outputs)**:
  * Các khối mạng được khởi tạo thành công, in tổng số tham số sẵn sàng cho quy trình huấn luyện 2 giai đoạn.

---

### CELL 4: NẠP DỮ LIỆU LAZY LOADING VỚI MMAP, PADDING EDGE VÀ BẢO TOÀN 100% CÂU BÓNG SỐNG
* **Mục tiêu**: Xây dựng 2 luồng dữ liệu độc lập, khôi phục nguyên vẹn hàm `feats2clip` và cơ chế pad biên `np.pad(..., 'edge')` của bản gốc DeLTA Lab, bảo toàn trọn vẹn 100% câu bình luận bao gồm cả 62.7% nhãn `""`.
* **Đầu vào (Inputs)**:
  * Danh sách phân chia trận đấu: 300 trận Train, 49 trận Validation, 98 trận Test.
  * Vector đặc trưng E2E-Spot 736 chiều tại `/tmp/SoccerNet_e2espot/`.
  * Nhãn sự kiện từ `Labels-caption.json`.
* **Thao tác xử lý (Operations)**:
  1. Xây dựng hàm `feats2clip` chuẩn gốc DeLTA Lab (`dataset.py` L72-L91).
  2. Xây dựng hàm đọc vector đặc trưng qua cơ chế ánh xạ bộ nhớ ảo của Numpy (`mmap_mode='r'`), giữ mức tiêu thụ RAM luôn dưới 500 MB.
  3. Áp dụng bảng ánh xạ chuẩn SoccerNet-Caption `SOCCERNET_CAPTION_CLASSES`:
     - Lớp 0: Background.
     - Lớp 1: Open-play `""` (Chiếm 62.69% câu bình luận bóng sống).
     - Lớp 2..10: `corner`, `substitution`, `y-card`, `whistle`, `soccer-ball`, `injury`, `penalty`, `r-card`, `time`.
  4. Xây dựng `FullGridSpottingDataset`: Cắt lát cố định `stride = 30s` (60 frames không chồng lấn), giữ nguyên tỷ lệ nền tự nhiên, huấn luyện siêu tốc $\approx 50$ giây/epoch.
  5. Xây dựng `SoccerNetCaptionsCleanDataset`: Đọc `anonymized` hoặc `description`, áp dụng kỹ thuật pad biên `np.pad(..., 'edge')` chuẩn gốc (dòng 419 `dataset.py`), bảo đảm tâm sự kiện luôn nằm chính giữa clip 30s. TUYỆT ĐỐI KHÔNG LOẠI BỎ NHÃN `""`.
  6. Khởi tạo hàm mất mát Focal Loss cho nhánh Spotting và Cross-Entropy có mặt nạ bỏ qua tiền tố cho nhánh Captioning.
* **Đầu ra (Outputs)**:
  * Thống kê số lượng mẫu của cả 2 tập dữ liệu, sẵn sàng nạp vào DataLoaders.

---

### CELL 5: [STAGE 1 EXECUTION] HUẤN LUYỆN SPOTTING ENGINE TỪ ĐẦU TRÊN DUAL GPU T4
* **Mục tiêu**: Huấn luyện Adapter và Q-Former nhận biết chính xác các hành động bóng đá trên nền tảng 2 card Tesla T4 với Focal Loss.
* **Đầu vào (Inputs)**:
  * `SpottingQFormerModel` bọc song song qua `nn.DataParallel` trên 2 GPU.
  * Bộ nạp dữ liệu Spotting (batch 64, tương ứng 32 mẫu mỗi GPU).
  * `MultiClassFocalLoss(gamma=2.0, alpha_0=0.25)`.
  * Siêu tham số: 15 epochs, AdamW ($lr=1e-3$, weight decay 0.01), Cosine Annealing LR.
* **Thao tác xử lý (Operations)**:
  1. Kiểm tra trên Cloud: Nếu tệp `best_spotting_engine_v5.pth.tar` đã có $\to$ Tự động bỏ qua (Auto-Skip).
  2. Kích hoạt tính toán dấu phẩy động hỗn hợp chuẩn PyTorch 2.x (`torch.amp.autocast('cuda')` và `torch.amp.GradScaler('cuda')`).
  3. Chạy vòng lặp huấn luyện 15 epochs. Tiến trình hiển thị qua `tqdm` xuất ra `sys.stdout`.
  4. Đánh giá Validation Loss sau mỗi epoch, tự động lưu lại bản trọng số tốt nhất vào `/tmp/checkpoints/best_spotting_engine_v5.pth.tar`.
  5. Đồng bộ checkpoint tốt nhất lên Hugging Face Hub (`v5_clean_e2e/weights/`).
  6. Dọn dẹp cưỡng bức bộ nhớ VRAM: `del optimizer_spot; gc.collect(); torch.cuda.empty_cache()`.
* **Đầu ra (Outputs)**:
  * Tệp trọng số tối ưu của Giai đoạn 1 được bảo lưu an toàn trên đám mây.

---

### CELL 6: CHUYỂN GIAO TRỌNG SỐ THỊ GIÁC SANG CAPTIONING & THIẾT LẬP TỐC ĐỘ HỌC PHÂN TẦNG
* **Mục tiêu**: Khởi tạo mô hình sinh lời bình, nạp trực tiếp toàn bộ tri thức thị giác đã hội tụ từ Giai đoạn 1 và cấu hình phân tầng tốc độ học cho mô hình ngôn ngữ.
* **Đầu vào (Inputs)**:
  * Checkpoint `best_spotting_engine_v5.pth.tar` từ Cell 5.
  * Bộ khung ngôn ngữ GPT-2 Base (124M tham số).
* **Thao tác xử lý (Operations)**:
  1. Khởi tạo `caption_engine = Video2CaptionGPT()`.
  2. Nạp trọng số của Adapter và Q-Former từ Checkpoint Stage 1 (`load_encoder_from_stage1`).
  3. Bọc mô hình qua `nn.DataParallel` trên 2 GPU Tesla T4.
  4. Thiết lập chính sách phân tầng tốc độ học (Differential Learning Rates):
     * Nhóm tham số kết nối thị giác (Adapter, Q-Former, Proj): áp dụng tốc độ học $1 \times 10^{-4}$.
     * Nhóm tham số ngôn ngữ GPT-2: áp dụng tốc độ học nhỏ $1 \times 10^{-5}$ để bảo toàn ngữ pháp tự nhiên.
* **Đầu ra (Outputs)**:
  * Thông báo xác nhận chuyển giao trọng số thị giác thành công, sẵn sàng bước vào Giai đoạn 2.

---

### CELL 7: [STAGE 2 EXECUTION] HUẤN LUYỆN MÔ HÌNH SINH LỜI BÌNH TRÊN DUAL GPU T4
* **Mục tiêu**: Huấn luyện toàn bộ mô hình ngôn ngữ kết nối với tiền tố thị giác trên 2 card Tesla T4 với cơ chế tích lũy đạo hàm (Gradient Accumulation).
* **Đầu vào (Inputs)**:
  * Mô hình Captioning phân tầng tốc độ học.
  * Bộ nạp dữ liệu Captioning (batch vật lý 16, chia đôi 8 mẫu mỗi GPU, tích lũy đạo hàm 2 bước để đạt kích thước batch hiệu dụng 32).
  * Siêu tham số: 10 epochs, Gradient Clipping 1.0, Cosine Annealing LR.
* **Thao tác xử lý (Operations)**:
  1. Kiểm tra trên Cloud: Nếu tệp `best_captioning_engine_v5.pth.tar` đã có $\to$ Tự động bỏ qua (Auto-Skip).
  2. Huấn luyện tự hồi quy với hàm mất mát Cross-Entropy có mặt nạ bảo vệ tiền tố.
  3. Đánh giá Validation Loss sau mỗi chu kỳ, lưu lại phiên bản tối ưu nhất.
  4. Đồng bộ checkpoint tốt nhất lên Hugging Face Hub (`v5_clean_e2e/weights/`).
  5. Thu dọn bộ nhớ: `del optimizer_cap; gc.collect(); torch.cuda.empty_cache()`.
* **Đầu ra (Outputs)**:
  * Tệp trọng số tối ưu của Giai đoạn 2 được lưu trữ hoàn tất.

---

### CELL 8: SUY LUẬN SPOTTING VỚI OFFSET 15S & THUẬT TOÁN GREEDY NMS CHUẨN GỐC DELTALAB
* **Mục tiêu**: Tái hiện chính xác 100% thuật toán suy luận của DeLTA Lab gốc (`train.py` L360-L408): bước trượt `stride=1`, `off=15s`, nén Actionness confidence và thuật toán Greedy NMS dập tắt vùng $\pm 15s$ bằng `-1`.
* **Đầu vào (Inputs)**:
  * `best_spotting_engine_v5.pth.tar`.
  * Dữ liệu 49 trận tập Validation.
  * Nhãn Ground Truth của 49 trận Validation.
* **Thao tác xử lý (Operations)**:
  1. Trượt qua toàn bộ trận đấu bằng `feats2clip(..., stride=1, off=15s, clip_length=30s)` chuẩn gốc DeLTA Lab.
  2. Nén xác suất theo đúng dòng 321 `train.py`: Trích xuất cột xác suất của lớp Action cao nhất tại mỗi frame.
  3. Triển khai thuật toán **Greedy NMS gốc (`while np.max >= thresh`)**:
     * Tìm đỉnh lớn nhất, lưu lại thời điểm.
     * Gán `-1` cho toàn bộ vùng $\pm 15$ giây xung quanh đỉnh đó (`detections_tmp[nms_from:nms_to] = -1`).
     * Lặp lại cho đến khi không còn điểm nào vượt ngưỡng `thresh`.
  4. Quét tìm ngưỡng tối ưu tự nhiên trên tập Validation qua đường cong Precision-Recall, xác định điểm cắt $\tau^*$ đạt $F_1$-score cực đại.
* **Đầu ra (Outputs)**:
  * Ngưỡng tối ưu $\tau^*$ được xác định, số lượng sự kiện mỗi trận được kiểm soát chính xác ở mức $\approx 18 - 35$ sự kiện/trận.

---

### CELL 9: SUY LUẬN E2E TRÊN 98 TRẬN TEST VỚI BEAM SEARCH ($k=3$) & ĐO ĐỘ TRỄ HỆ THỐNG ($M_0 \to M_5$)
* **Mục tiêu**: Chạy luồng suy luận hoàn chỉnh từ chuỗi vector video đến câu bình luận chi tiết trên toàn bộ 98 trận Test; đo đạc độ trễ từng phân hệ và đóng gói tệp nộp bài.
* **Đầu vào (Inputs)**:
  * Checkpoints tối ưu: `best_spotting_engine_v5.pth.tar` và `best_captioning_engine_v5.pth.tar`.
  * Ngưỡng tối ưu $\tau^*$ từ Cell 8.
  * Danh sách 98 trận đấu tập Test.
* **Thao tác xử lý (Operations)**:
  1. Định vị các đỉnh sự kiện trên từng trận đấu bằng thuật toán Greedy NMS chuẩn gốc.
  2. Cắt đoạn clip 30 giây quanh từng mốc thời gian đỉnh được phát hiện (`np.pad(..., 'edge')`).
  3. Dẫn truyền đoạn clip qua mô hình Captioning để sinh lời bình bằng thuật toán **Beam Search đa nhánh ($k=3$)** kết hợp **Repetition Penalty ($1.2$)** và **`max_seq_length = 100`** (dừng tự nhiên khi gặp `<|endoftext|>`).
  4. Ép kiểu chuẩn xác các trường trong JSON theo đúng chuẩn của Baidu DeLTA Lab: `"position": str(pos_ms)`.
  5. Đo lường thời gian thực thi độc lập của từng phân hệ: $M_0$ (trích xuất đặc trưng video thô $90.0$s), $M_1$ (I/O), $M_2$ (Spotting), $M_3$ (Greedy NMS), $M_4$ (Q-Former), $M_5$ (Beam Search Generation).
  6. Đóng gói kết quả thành 2 tệp zip nộp bài chuẩn quy cách (`results_spotting_test_v5.zip` và `results_dense_captioning_test_v5.zip`) và xuất bản báo cáo độ trễ dạng JSON lên Hugging Face Hub.
* **Đầu ra (Outputs)**:
  * Các tệp nộp bài hoàn chỉnh và bảng phân rã độ trễ khoa học cho một trận đấu 90 phút.

---

### CELL 10: ĐÁNH GIÁ 11 CHỈ SỐ BENCHMARK CHÍNH THỨC & BẢNG ĐỐI SO SÁNH 3 CHIỀU
* **Mục tiêu**: Chạy bộ công cụ đo lường tiêu chuẩn của giải đấu SoccerNet DVC, lập bảng so sánh 3 chiều và tổng kết toàn bộ dự án.
* **Đầu vào (Inputs)**:
  * Tệp kết quả dự đoán từ Cell 9.
  * Nhãn Ground Truth của 98 trận Test.
  * Điểm chuẩn của mô hình Baseline (NetVLAD, CVPR 2023) và Quán quân DeLTA Lab Baidu (2024).
* **Thao tác xử lý (Operations)**:
  1. Tính toán đầy đủ các chỉ số định vị: Precision, Recall, F1 tại dung sai 30 giây.
  2. Tính toán các chỉ số chất lượng ngôn ngữ: BLEU-1, BLEU-4, ROUGE-L, METEOR, CIDEr.
  3. Thiết lập bảng Markdown đối sánh trực quan 3 chiều:
     `Baseline (CVPR 2023)` đối đầu `DeLTA Lab Baidu (Winner 2024)` đối đầu `DeLTA Lab E2E-Spot v5 (Ours)`.
  4. Lưu tệp tổng kết chỉ số cuối cùng dạng JSON và đồng bộ lên Hugging Face Hub.
* **Đầu ra (Outputs)**:
  * Bảng điểm tổng kết 11 chỉ số benchmark chính thức hiển thị trực quan ngay trên giao diện Notebook.
