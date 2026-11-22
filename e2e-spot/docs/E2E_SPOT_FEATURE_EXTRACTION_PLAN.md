# 📋 PIPELINE TRÍCH XUẤT E2E-SPOT FEATURE ĐẨY TRỰC TIẾP LÊN HUGGING FACE HUB (USER: Elysia211)

> **Tài liệu tham chiếu:**
> 1. Định hướng kiến trúc: [`hd.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/hd.md).
> 2. Paper E2E-Spot: *Spotting Temporally Precise, Fine-Grained Events in Video* ([`2207.10213v1.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/raw-paper/paper-md/Nhom_2_Action_Spotting_PES/2207.10213v1.md)).
> 3. Trọng số tiền huấn luyện: `e2e-spot/e2e-spot-models/soccer_rny002gsm_gru_rgb/checkpoint_088.pt`.
> 4. Chuẩn mực tối ưu Kaggle: [`Temporally_Aware_Pooling/KAGGLE_PIPELINE_REPORT.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/Temporally_Aware_Pooling/KAGGLE_PIPELINE_REPORT.md).

---

## 🎯 1. NGUYÊN LÝ THIẾT KẾ: "ZERO DISK FOOTPRINT & INSTANT CLOUD SYNC"

Thay vì nén các file `.zip` nặng hàng chục GB trên ổ đĩa hạn hẹp của Kaggle (`/kaggle/working` 19.6 GB), pipeline chuyển đổi sang mô hình **Tải theo luồng $\rightarrow$ Trích xuất $\rightarrow$ Đẩy ngay lập tức lên Hugging Face Hub $\rightarrow$ Dọn sạch ổ đĩa**:

```text
       [ Hugging Face: SoccerNet_raw_HQ ]
                       │ (Tải 1 video hiệp ~200MB)
                       ▼
      [ Kaggle /tmp/: Video Reader ] ──► [ Mô hình E2E-Spot (GPU) ]
                       │                               │
                       ▼                               ▼
               [ os.remove(video) ]            [ Tensor (T, 736) ]
              (Xóa video thô ngay)                     │
                                                       ▼
                                            [ Lưu /tmp/1_e2espot.npy ]
                                                       │
                                                       ▼
                                     [ UPLOAD NGAY LÊN HUGGING FACE ]
                                     Repo: Elysia211/SoccerNet-Caption-E2ESpot-Features
                                                       │
                                                       ▼
                                            [ os.remove(feature) ]
                                           (Xóa sạch file .npy cục bộ)
```

### Lợi ích kỹ thuật vượt trội:
1. **Dung lượng ổ đĩa Kaggle = 0 Bytes cố định:** Tại bất kỳ thời điểm nào, `/tmp/` chỉ chứa duy nhất 1 video hiệp đang chạy ($< 300\text{ MB}$) và `/kaggle/working/` hoàn toàn trống $0\text{ MB}$.
2. **Kháng lỗi tuyệt đối (Fault-Tolerant Persistence):** Dù Kaggle có sập Kernel, mất kết nối mạng hay hết 12h ở trận thứ 65, thì **64 trận trước đó đã nằm an toàn 100% trên Hugging Face Hub**.
3. **Tự động khôi phục thông minh (Zero-Overlap Resume):** Mỗi lần chạy lại, notebook chỉ cần liệt kê danh sách file đã có trên Hugging Face của bạn (`HfApi().list_repo_files`) $\rightarrow$ File nào đã có thì tự động bỏ qua, chỉ xử lý các trận còn thiếu!
4. **Không cần tải file ZIP thủ công:** Các notebook huấn luyện downstream (DeLTA Lab, Baseline) chỉ cần dùng `snapshot_download` hoặc stream trực tiếp từ repo Hugging Face của bạn.

---

## ⚙️ 2. BA NGUỒN DỮ LIỆU ĐẦU VÀO & REPO ĐẦU RA

| Thành phần | Đường dẫn / Định danh | Vai trò |
| :--- | :--- | :--- |
| **Input: Danh sách trận** | `SoccerNet.Downloader.getListGames("caption-2023")` | Xác định chuẩn xác 471 trận thuộc bài toán Caption, loại bỏ các trận thừa. |
| **Input: Video thô 224p** | `SoccerNet/SoccerNet_raw_HQ` (branch `videos-224p`) | Nguồn tải video `1_224p.mkv` và `2_224p.mkv` tương ứng từng hiệp. |
| **Input: Model Weights** | `/kaggle/input/e2e-spot-models/soccer_rny002gsm_gru_rgb/checkpoint_088.pt` | Trọng số mô hình E2E-Spot (RegNet-Y 200MF + GSM + Bi-GRU $\rightarrow$ vector 736 chiều). |
| **OUTPUT: Hugging Face Repo** | **`Elysia211/SoccerNet-Caption-E2ESpot-Features`** | **Kho lưu trữ Dataset đích trên Hugging Face của bạn.** |

---

## 📓 3. KẾ HOẠCH CHI TIẾT CELL-BY-CELL TRÊN KAGGLE NOTEBOOK

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│           KẾ HOẠCH NOTEBOOK: E2E-SPOT STREAMING EXTRACTOR & HUGGING FACE SYNC          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ [Cell 1] Environment Setup, Kaggle Secrets (Write Token) & Init HF Dataset Repo        │
│ [Cell 2] Setup Clean Logger & TQDM (Zero-Red-Box, stdout only)                         │
│ [Cell 3] Define E2E-Spot Truncated Model (F + G, bỏ classification) & Load Weights     │
│ [Cell 4] Define In-Memory Stream Video Reader (decord/cv2 @ 2 FPS, NO JPG ON DISK)     │
│ [Cell 5] Game Master Registry & HF Sync Status (Query existing files on Hugging Face)  │
│ [Cell 6] Streaming Loop: Download Video -> Extract -> PUSH TO HF -> PURGE BOTH FILES   │
│ [Cell 7] Real-time Remote Verification (Fetch sample feature from Hugging Face & check)│
│ [Cell 8] Final Sync Report & Direct Dataset Link for Downstream Training               │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### [Cell 1] (Code) - Thiết Lập Môi Trường, Kaggle Secrets & Khởi Tạo Repo Hugging Face
* **Tác vụ cụ thể:**
  * Điều hướng cache `HF_HOME`, `TORCH_HOME` sang `/tmp/cache/`.
  * Nạp `HF_TOKEN` từ `UserSecretsClient` (lưu ý: Token này phải có quyền **WRITE**).
  * Cài đặt `decord`, `timm`, `SoccerNet`, `huggingface_hub`.
  * Khởi tạo đối tượng `HfApi(token=hf_token)`.
  * Kiểm tra và tự động khởi tạo Repository đích trên Hugging Face:
    Kiểm tra nếu repo đã tồn tại (`api.repo_exists`) thì bỏ qua; nếu chưa tồn tại mới khởi tạo: `api.create_repo(repo_id="Elysia211/SoccerNet-Caption-E2ESpot-Features", repo_type="dataset", private=True, exist_ok=True)`.
* **Định dạng Output:**
  * **Hugging Face Connection Card (HTML/Markdown):**
    * Tên người dùng: `Elysia211`
    * Trạng thái xác thực: `WRITE ACCESS GRANTED ✅`
    * Repository đích: `https://huggingface.co/datasets/Elysia211/SoccerNet-Caption-E2ESpot-Features`
    * Chế độ lưu trữ: `Private Dataset (An toàn bảo mật)`

---

### [Cell 2] (Code) - Chuẩn Hóa Logger & Cấu Hình Thanh Tiến Trình Clean TQDM
* **Tác vụ cụ thể:**
  * Cài đặt bộ lọc `SuppressHttpRequestsFilter` triệt tiêu mọi log rác `HTTP Request: 200 OK` từ Hugging Face Hub khi upload file liên tục.
  * Cấu hình hàm bọc `clean_tqdm` ép kênh xuất về `sys.stdout`, `mininterval=1.0`, `leave=False` để **xóa bỏ 100% khung nền màu đỏ** và chống tràn DOM trình duyệt.
* **Định dạng Output:**
  * **Info Notification (Dòng đơn):** `[INFO] Logger & Clean TQDM initialized. Zero-red-box policy active.`

---

### [Cell 3] (Code) - Dựng Mô Hình E2E-Spot Rút Gọn (F + G) & Nạp Checkpoint
* **Tác vụ cụ thể:**
  * Lắp ghép kiến trúc mô hình E2E-Spot:
    * **Module $F$ (RegNet-Y 200MF + GSM):** Trích xuất đặc trưng không gian - thời gian cục bộ (368 chiều).
    * **Module $G$ (Bidirectional GRU):** Nhận thức chuỗi thời gian ($2 \times 368 = \mathbf{736\text{ chiều}}$).
    * **Cắt bỏ hoàn toàn module `_fc_out`** (không dùng head phân loại 18 classes).
  * Nạp file trọng số `checkpoint_088.pt` (18.1 MB), chuyển sang chế độ `eval()`, khóa gradient (`requires_grad=False`).
* **Định dạng Output:**
  * **Model Architecture Table:** Bảng hiển thị thông số mô hình: Số tham số ($F$: 2.8M, $G$: 1.7M, Tổng: 4.5M), Kích thước vector đầu ra ($736$ chiều), Trạng thái nạp trọng số (`Weights Loaded: checkpoint_088.pt [VALIDATED]`).

---

### [Cell 4] (Code) - Bộ Đọc Video Trực Tiếp Trên Bộ Nhớ (In-Memory Video Streamer)
* **Tác vụ cụ thể:**
  * Xây dựng class `StreamVideoReader` sử dụng `decord.VideoReader` (hoặc `cv2.VideoCapture`).
  * Đọc video trực tiếp từ file `.mkv` theo luồng, tự động tính `stride` để lấy mẫu chuẩn **2 FPS**.
  * Resize về kích thước chuẩn $224 \times 398$, chuẩn hóa ImageNet (Mean/Std).
  * Gom nhóm các frame thành các batch clip 100 frames (`clip_len = 100`) đẩy trực tiếp lên GPU.
  * **Tuyệt đối không ghi bất kỳ file ảnh JPG nào ra đĩa.**
* **Định dạng Output:**
  * Không in output (chỉ định nghĩa class và helper).

---

### [Cell 5] (Code) - Master Registry & Kiểm Tra Đồng Bộ Với Hugging Face (Auto-Resume)
* **Tác vụ cụ thể:**
  * Lấy toàn bộ 471 trận chuẩn của SoccerNet-Caption:
    `ALL_GAMES = sorted(list(set(getListGames(split=["train", "valid", "test"], task="caption"))))`.
  * Truy vấn trực tiếp lên Hugging Face Repo của bạn để lấy danh sách các file đã upload trước đó:
    `existing_hf_files = set(api.list_repo_files(repo_id="Elysia211/SoccerNet-Caption-E2ESpot-Features", repo_type="dataset"))`.
  * Lọc ra danh sách các trận còn thiếu:
    Một trận được coi là hoàn tất khi cả `{game}/1_e2espot.npy` và `{game}/2_e2espot.npy` đều đã có trên Hugging Face.
  * Hỗ trợ cấu hình lát cắt an toàn `[START_IDX : END_IDX]` (mặc định xử lý tiếp các trận chưa có).
* **Định dạng Output:**
  * **Sync Status Card (HTML / Markdown):**
    * Tổng số trận trong SoccerNet-Caption: 471 trận (942 hiệp).
    * Số file đã có trên Hugging Face: `X / 942 hiệp`.
    * Số trận còn lại cần xử lý trong phiên này: `Y trận`.
    * Trạng thái Resume: **TỰ ĐỘNG BỎ QUA CÁC TRẬN ĐÃ CÓ TRÊN HUGGING FACE ✅**

---

### [Cell 6] (Code) - Vòng Lặp Trích Xuất Cuốn Chiếu & ĐẨY TRỰC TIẾP LÊN HUGGING FACE (Dual GPU T4 x2 & Clean Logging)
* **Tác vụ cụ thể:**
  * **Tắt triệt để thanh tiến trình nội bộ spam màn hình của Hugging Face:** `disable_progress_bars()`.
  * **Xử lý song song Dual GPU (T4 x2):**
    * Worker 0 chạy trên `cuda:0` phụ trách Hiệp 1.
    * Worker 1 chạy trên `cuda:1` phụ trách Hiệp 2.
    * Hai hiệp chạy đồng thời qua `ThreadPoolExecutor(max_workers=2)`.
  * **Trích xuất siêu tốc với OpenCV:** Dùng `vc.grab()` bỏ qua 92% số frames không cần giải nén màu, `batch_size=2` clips forward cùng lúc.
  * **Đẩy trực tiếp lên Hugging Face Hub:** `api.upload_file(repo_id="Elysia211/SoccerNet-Caption-E2ESpot-Features", repo_type="dataset")`.
  * **Dọn dẹp triệt để:** Khối `finally` xóa sạch video thô, feature tạm và dọn rác `/tmp/hf_cache` sau mỗi hiệp.
* **Định dạng Output:**
  * Thanh tiến trình `clean_tqdm` duy nhất cho toàn bộ quá trình.
  * Dòng log gạch đầu dòng gọn gàng cho từng trận:
    `• [Trận 5/471] Đang xử lý: england_epl/... (Hiệp 1 [GPU 0] & Hiệp 2 [GPU 1])`
    `  └─ ✅ Đã đồng bộ thành công (23.8s)`

---

### [Cell 7] (Code) - Kiểm Tra Toàn Vẹn Từ Xa Trên Hugging Face Hub (Remote Sanity Check)
* **Tác vụ cụ thể:**
  * Dùng `hf_hub_download` tải thử ngẫu nhiên 1 file vector vừa đẩy lên từ repo `Elysia211/SoccerNet-Caption-E2ESpot-Features`:
    * Kiểm tra kích thước tensor `(T, 736)`, kiểm tra `NaN/Inf`.
    * Kiểm tra định dạng `float16` và độ dài mảng khớp với thời lượng trận đấu.
* **Định dạng Output:**
  * **Remote Verification Report (Table & Stat Box):**
    * File tải kiểm tra: `.../2015-05-17 Manchester United 1 - 1 Arsenal/1_e2espot.npy`
    * Nguồn: `Hugging Face Cloud (Elysia211)`
    * Shape: `(5420, 736)` | Kiểu dữ liệu: `float16` | Trạng thái: **HEALTHY & VERIFIED ✅**

---

### [Cell 8] (Code) - Báo Cáo Tổng Kết Đồng Bộ & Hướng Dẫn Sử Dụng Cho Downstream
* **Tác vụ cụ thể:**
  * Truy vấn lại toàn bộ cây thư mục trên repo `Elysia211/SoccerNet-Caption-E2ESpot-Features`.
  * Đếm tổng số file `.npy` hiện có, thống kê theo từng giải đấu (EPL, LaLiga, Serie A, Bundesliga, UCL).
  * In hướng dẫn 2 dòng lệnh cho Baseline và DeLTA Lab để nạp trực tiếp dataset này từ Hugging Face mà không cần copy hay tải zip thủ công!
* **Định dạng Output:**
  * **Final Success Banner (HTML Green Alert):**
    * Tổng số file đã lưu trữ an toàn: `XXX / 942 files`.
    * Link trực tiếp tới Dataset: [https://huggingface.co/datasets/Elysia211/SoccerNet-Caption-E2ESpot-Features](https://huggingface.co/datasets/Elysia211/SoccerNet-Caption-E2ESpot-Features)
    * Code snippet mẫu nạp dữ liệu cho Baseline / DeLTA Lab:
      ```python
      from huggingface_hub import snapshot_download
      snapshot_download(repo_id="Elysia211/SoccerNet-Caption-E2ESpot-Features", repo_type="dataset", local_dir="/tmp/SoccerNet")
      # Chạy mô hình downstream:
      # python main.py --features e2espot.npy ...
      ```
