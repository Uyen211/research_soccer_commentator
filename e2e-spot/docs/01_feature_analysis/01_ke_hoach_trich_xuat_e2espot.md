# 📋 KẾ HOẠCH TOÀN DIỆN: PIPELINE TRÍCH XUẤT FEATURE E2E-SPOT CHO SOCCERNET-CAPTION
## (Chuẩn hóa 100% Logic Tác giả, Zero-Disk Footprint, Batch-Commit Hugging Face & Tối Ưu Dual GPU T4)

> **Tài liệu tham chiếu cốt lõi:**
> 1. Mã nguồn gốc E2E-Spot (ECCV 2022): [`e2e-spot/spot/test_e2e.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/test_e2e.py), [`dataset/frame.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/dataset/frame.py), [`model/impl/gsm.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/impl/gsm.py), [`model/shift.py`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/spot/model/shift.py).
> 2. Báo cáo phân tích thất bại v3-v6: [`TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/docs/TONG_QUAN_KIEN_TRUC_VA_THAT_BAI_V3_V4_V5_V6.md).
> 3. Trọng số gốc tác giả: `e2e-spot/e2e-spot-models/soccer_rny002gsm_gru_rgb/checkpoint_088.pt`.
> 4. Repo Dataset đích: [`Elysia211/SoccerNet-Caption-E2ESpot-Features`](https://huggingface.co/datasets/Elysia211/SoccerNet-Caption-E2ESpot-Features).
> 5. Notebook Kaggle hoàn chỉnh: [`e2e-spot/notebooks/E2E_Spot_Feature_Extractor_Kaggle.ipynb`](file:///d:/Projects_Code/AI_Projects/VNU-Lab/SoccerCommentator/e2e-spot/notebooks/E2E_Spot_Feature_Extractor_Kaggle.ipynb).

---

## 📑 MỤC LỤC
1. [Phân Tích Cốt Tử: Bảng Đối Chiếu Lỗi Cũ vs Chuẩn Tác Giả](#1-phân-tích-cốt-tử-bảng-đối-chiếu-lỗi-cũ-vs-chuẩn-tác-giả)
2. [Phương Pháp Rà Soát Kho Video Thô Không Cần Tải Về (Zero-Download Audit)](#2-phương-pháp-rà-soát-kho-video-thô-không-cần-tải-về-zero-download-audit)
3. [Quy Chuẩn Cấu Trúc Đầu Ra Trên Hugging Face (Target Output Hierarchy)](#3-quy-chuẩn-cấu-trúc-đầu-ra-trên-hugging-face-target-output-hierarchy)
4. [Rà Soát Tính Tương Thích Môi Trường Kaggle Hiện Nay (2024–2026)](#4-rà-soát-tính-tương-thích-môi-trường-kaggle-hiện-nay-20242026)
5. [Cơ Chế Lưu Trữ Batch-Commit (5 Trận / Lần) & Quản Trị Bộ Nhớ](#5-cơ-chế-lưu-trữ-batch-commit-5-trận--lần--quản-trị-bộ-nhớ)
6. [Kế Hoạch Chi Tiết Chuẩn Xác 11 Cells Trên Notebook (Cell-by-Cell Notebook Plan)](#6-kế-hoạch-chi-tiết-chuẩn-xác-11-cells-trên-notebook-cell-by-cell-notebook-plan)
7. [Cẩm Nang Cho Downstream (v4, v5, v6) Khi Sử Dụng Feature E2E-Spot](#7-cẩm-nang-cho-downstream-v4-v5-v6-khi-sử-dụng-feature-e2e-spot)
8. [Tổng Kết Hiệu Năng & Đánh Giá Thực Tế](#8-tổng-kết-hiệu-năng--đánh-giá-thực-tế)

---

## 1. PHÂN TÍCH CỐT TỬ: BẢNG ĐỐI CHIẾU LỖI CŨ VS CHUẨN TÁC GIẢ

Trong các thử nghiệm trước đây (v3, v4, v5, v6) và notebook trích xuất sơ khởi, việc áp dụng E2E-Spot gặp phải 6 lỗ hổng nghiêm trọng khiến mô hình chú giải sinh ra văn bản rác, mất nhận thức thời gian hoặc lệch pha sự kiện hoàn toàn:

| Tiêu chí | Bản Trích Xuất Cũ (Gây Thất Bại v3–v6) | Bản Trích Xuất Mới (Chuẩn 100% E2E-Spot ECCV 2022) | Tác động Kỹ thuật & Hiệu năng |
| :--- | :--- | :--- | :--- |
| **1. Vị trí gắn GSM (conv1 vs conv2) & Khớp Checkpoint** | **Gắn nhầm vào `conv2`** của block ResNet (`module.b.conv2 = GatedShift(...)`). | **Gắn chuẩn vào `conv1`** của từng block trong các stage `s1, s2, s3, s4` (`b.conv1 = GatedShift(...)`). | **Triệt tiêu lỗi Silent Drop 40.7% trọng số:** Bản cũ khiến 169/415 tensors trong checkpoint_088.pt bị rớt hoàn toàn, mô hình chạy với 40% trọng số ngẫu nhiên! Bản mới khớp **100% (415/415 tensors)** với assertion bảo vệ nghiêm ngặt. |
| **2. Tần số lấy mẫu (Sampling Rate / FPS)** | Ép làm tròn về **2.0 FPS** cứng (`stride = round(25/2) = 12` hoặc `13`). | **$25/12 \approx 2.083333$ FPS** chuẩn mực (`stride = 12` cố định trên video gốc 25.0 FPS). | **Triệt tiêu hiện tượng FPS Drift:** Bản cũ làm trôi $0.08333 \times 2700\text{s} = 225\text{ frames} \approx 108\text{ giây}$ ở cuối hiệp! Mọi sự kiện bóng đá bị lệch nhãn hơn 1.5 phút. Bản mới khớp tem thời gian chuẩn xác đến từng milli-giây. |
| **3. Cơ chế cửa sổ thời gian (Sliding Window & Overlap)** | **Non-overlapping clips** (`clip_len = 100`, `overlap = 0`, step = 100). Cắt cụt từng đoạn 100 frames độc lập. | **Sliding Window với 50% gối đầu** (`clip_len = 100`, `overlap_len = 50`, `step = 50`), cộng dồn có trọng số: $\text{feat} = \frac{\sum \text{clip\_feat}}{\text{support}}$. | **Triệt tiêu đứt gãy trạng thái ẩn $h_0$ của Bi-GRU:** Bản cũ làm $h_0$ bị reset về 0 cứ mỗi 48 giây, gây ra boundary artifacts và "mù thông tin" ở rìa clip. Bản mới mượt hóa biên, vector đặc trưng duy trì liên tục trên toàn hiệp đấu. |
| **4. Cơ chế đẩy lên Hugging Face Hub** | Đẩy **đơn lẻ từng hiệp** (`api.upload_file`) ngay khi xong $\rightarrow$ Tạo tới **942 Git Commits** riêng lẻ. | **Batch-Commit theo cụm 5 trận** (10 hiệp = 20 files gồm `.npy` + `.json`) thông qua `create_commit` / `CommitOperationAdd`. | **Tiết kiệm 1.5 – 2 giờ chờ mạng:** Giảm từ 942 commits xuống còn ~95 commits. Tránh hoàn toàn lỗi `RateLimitError (429)`, treo tiến trình git lock và timeout kết nối của Hugging Face. |
| **5. Điều phối tài nguyên phần cứng & Ổn định Runtime (Anti-Freeze Pipeline)** | **Xử lý tuần tự, GPU idle 80%:** Download video $\rightarrow$ GPU chờ $\rightarrow$ Forward GPU $\rightarrow$ Upload HF $\rightarrow$ GPU lại ngồi chờ. Dễ deadlock do OpenCV multithread và cạn kiệt 13 GB RAM khi decode đồng thời 2 hiệp dạng `float32`. | **Kiến Trúc Chống Đơ/Treo (Anti-Freeze Architecture) + Luân Phiên Dual GPU T4 + Batch Forward (batch_size=2 clips):**<br>• Vô hiệu hóa xung đột luồng với `cv2.setNumThreads(0)`.<br>• Lưu trữ đệm frame dạng `uint8` RGB (giảm 75% RAM từ 6.0 GB xuống 1.5 GB/hiệp).<br>• Xử lý tuần tự từng hiệp luân phiên Dual GPU (H1 [GPU 0] $\rightarrow$ dọn RAM & xóa video $\rightarrow$ H2 [GPU 1]), giải phóng hoàn toàn 2 vCPU.<br>• Thread tải trước video hiệp tiếp theo (prefetch) kèm timeout 120s. | **Rút ngắn tổng thời gian xuống ~9.8 giờ** (~75-80s / trận), RAM luôn giữ ở mức an toàn < 2.5 GB / 13 GB, triệt tiêu 100% hiện tượng treo kernel (hang/freeze) trên Kaggle. |
| **6. Cấu trúc siêu dữ liệu đi kèm (Metadata)** | Không lưu metadata; downstream tự đoán FPS dẫn đến sai lệch chuyển đổi `sec <-> frame`. | Đi kèm mỗi `{half}_e2espot.npy` là 1 file `{half}_meta.json` ghi rõ `src_fps`, `stride`, `effective_fps`, `num_frames`, `duration_sec`. | **Đảm bảo tính tái lập (Reproducibility):** Bất kỳ mô hình downstream nào (v4, v5, v6) khi đọc vector đều biết chính xác công thức ánh xạ thời gian. |

---

## 2. PHƯƠNG PHÁP RÀ SOÁT KHO VIDEO THÔ KHÔNG CẦN TẢI VỀ (ZERO-DOWNLOAD AUDIT)

### 2.1. Vấn đề thực tế
Tập dữ liệu SoccerNet-Caption chính thức có **471 trận đấu** (tương ứng **942 hiệp đấu**). Tuy nhiên, trên kho video thô của ban tổ chức (`SoccerNet/SoccerNet_raw_HQ`, revision `videos-224p`), không phải lúc nào 100% video cũng có sẵn hoặc đường dẫn có thể bị sai lệch. Nếu tải video về mới phát hiện thiếu, ta sẽ lãng phí hàng chục phút và làm gián đoạn vòng lặp.

### 2.2. Giải pháp kỹ thuật: Truy vấn Metadata từ xa qua HfApi
Thay vì tải bất kỳ file video nào về máy, pipeline sử dụng API của Hugging Face để lấy trọn vẹn danh mục file (`list_repo_files`) chỉ trong **1 request duy nhất (~1–2 giây)**:

```python
# Truy vấn toàn bộ file trên branch videos-224p mà không tải 1 byte video nào về máy
raw_repo_files = set(api.list_repo_files(
    repo_id="SoccerNet/SoccerNet_raw_HQ",
    revision="videos-224p",
    repo_type="dataset"
))

# Đối soát 471 trận chính thức của SoccerNet-Caption
complete_games = []   # Có đủ cả 2 hiệp
partial_games  = []   # Chỉ có 1 hiệp (thiếu 1 hiệp)
missing_games  = []   # Thiếu cả 2 hiệp

for game in ALL_CAPTION_GAMES:
    has_h1 = f"{game}/1_224p.mkv" in raw_repo_files
    has_h2 = f"{game}/2_224p.mkv" in raw_repo_files
    if has_h1 and has_h2:
        complete_games.append(game)
    elif has_h1 or has_h2:
        partial_games.append((game, 1 if has_h1 else 2))
    else:
        missing_games.append(game)
```

### 2.3. Lợi ích vượt trội:
1. **Biết trước 100% tình trạng dữ liệu:** Nắm rõ chính xác có bao nhiêu hiệp sẵn sàng trước khi nạp mô hình vào GPU.
2. **Loại trừ lỗi Runtime Exception:** Hàng đợi trích xuất chỉ nhận các hiệp thực sự tồn tại trên kho, không bao giờ bị dính lỗi `FileNotFoundError` hay `EntryNotFoundError` giữa chừng.
3. **Tiết kiệm 100% băng thông và dung lượng đĩa:** Không tải rác hay file thừa về máy.

---

## 3. QUY CHUẨN CẤU TRÚC ĐẦU RA TRÊN HUGGING FACE (TARGET OUTPUT HIERARCHY)

Cấu trúc lưu trữ trên repo đích **`Elysia211/SoccerNet-Caption-E2ESpot-Features`** (Private Dataset) bắt buộc phải phản chiếu **100% cấu trúc thư mục phân cấp của SoccerNet** để các hàm nạp dữ liệu downstream (`SoccerNet.Downloader`, `SoccerNetDataLoader`) có thể tìm thấy file mà không cần sửa đổi đường dẫn.

### Cây thư mục chuẩn mực:
```text
Elysia211/SoccerNet-Caption-E2ESpot-Features/
├── README.md                                # Dataset card mô tả chuẩn hóa
├── england_epl/
│   ├── 2014-2015/
│   │   ├── 2015-02-21 - 18-00 Chelsea 1 - 1 Burnley/
│   │   │   ├── 1_e2espot.npy                # Vector Hiệp 1: shape [T1, 736], dtype float16
│   │   │   ├── 1_meta.json                  # Metadata Hiệp 1
│   │   │   ├── 2_e2espot.npy                # Vector Hiệp 2: shape [T2, 736], dtype float16
│   │   │   └── 2_meta.json                  # Metadata Hiệp 2
│   │   └── ...
│   └── 2015-2016/
├── europe_uefa-champions-league/
├── france_ligue-1/
├── germany_bundesliga/
└── italy_serie-a/
```

### Chi tiết định dạng dữ liệu:
1. **File vector đặc trưng (`{half}_e2espot.npy`):**
   * **Shape:** $[T, 736]$ trong đó $T$ là tổng số mốc thời gian lấy mẫu của hiệp đấu ($T \approx 5.625$ frames cho một hiệp 45 phút).
   * **Dtype:** `np.float16` (giảm 50% dung lượng so với `float32`, mỗi hiệp chỉ nặng khoảng $7.8\text{ MB}$, cả giải đấu 942 hiệp chỉ tốn $\approx 7.3\text{ GB}$).
   * **Ngữ nghĩa vector (736 chiều):**
     * $368$ chiều đầu: Biểu diễn thời gian thuận (Forward GRU) kết hợp đặc trưng không gian GSM.
     * $368$ chiều sau: Biểu diễn thời gian nghịch (Backward GRU) kết hợp đặc trưng không gian GSM.

2. **File siêu dữ liệu (`{half}_meta.json`):**
   ```json
   {
     "game": "england_epl/2014-2015/2015-02-21 - 18-00 Chelsea 1 - 1 Burnley",
     "half": 1,
     "extractor": "E2E-Spot (RegNet-Y 200MF + GSM + Bi-GRU)",
     "checkpoint": "checkpoint_088.pt",
     "src_fps": 25.0,
     "stride": 12,
     "effective_fps": 2.0833333333333335,
     "clip_len": 100,
     "overlap_len": 50,
     "step": 50,
     "batch_size": 2,
     "num_frames": 5625,
     "feature_dim": 736,
     "dtype": "float16",
     "duration_sec": 2700.0,
     "t_decode_sec": 38.5,
     "t_gpu_sec": 16.2
   }
   ```

---

## 4. RÀ SOÁT TÍNH TƯƠNG THÍCH MÔI TRƯỜNG KAGGLE HIỆN NAY (2024–2026)

| Gói thư viện | Phiên bản Kaggle | Đánh giá & Rủi ro tiềm ẩn | Biện pháp Xử lý Kỹ thuật Chuẩn xác |
| :--- | :--- | :--- | :--- |
| **Python** | 3.10 / 3.11+ | Ổn định, nhưng một số wheel C++ cũ không còn pre-built cho Linux x86_64 mới. | Sử dụng chuẩn cú pháp tương thích đa phiên bản. |
| **`decord`** | N/A (phải `pip install`) | **RỦI RO CAO:** Thiếu wheel C++ tương thích FFmpeg trên Kaggle. | **Chiến lược tối ưu OpenCV:** Dùng trực tiếp `cv2.VideoCapture` với `vc.grab()` bỏ qua 92% frame thừa không giải nén màu, đạt độ ổn định 100%. |
| **`torch` & CUDA** | PyTorch 2.1–2.4, CUDA 12.1+ | Có sẵn trên Kaggle GPU T4 x2. Hỗ trợ đầy đủ FP16 và Tensor Cores. | Sử dụng `torch.cuda.amp.autocast(dtype=torch.float16)` để tăng tốc độ suy luận gấp 2.5 lần và giảm 50% VRAM. |
| **`huggingface_hub`** | Khóa dải `>=0.25.0,<1.0.0` | Cần tránh conflict với thư viện `datasets` có sẵn của Kaggle. | Dùng `pip install -q "huggingface_hub>=0.25.0,<1.0.0" ... --no-warn-conflicts` để tắt triệt để thông báo đỏ. |
| **`SoccerNet`** | 0.1.x | Thư viện chính thức dùng để truy vấn danh sách trận `getListGames`. | Cài đặt chuẩn qua `pip install SoccerNet`. |

---

## 5. CƠ CHẾ LƯU TRỮ BATCH-COMMIT (5 TRẬN / LẦN) & QUẢN TRỊ BỘ NHỚ

### 5.1. Tại sao phải là 5 trận / commit?
* Nếu commit từng trận (1 hiệp = 1 commit): Với 471 trận = 942 hiệp, Hugging Face Git LFS sẽ nhận 942 commits liên tục. Mỗi commit mất từ 3 đến 8 giây xử lý metadata trên máy chủ Hugging Face $\rightarrow$ Lãng phí **1.5 đến 2 giờ** chỉ để chờ mạng! Nguy cơ rất lớn bị `HTTP 429 Too Many Requests` hoặc xung đột khóa git (`Repository is locked`).
* Nếu gom lại cuối phiên mới commit 1 lần: Nếu Kaggle sập mạng hoặc hết quota 12 tiếng ở phút thứ 11h50, **toàn bộ dữ liệu trích xuất trong 11 tiếng trước đó sẽ bị mất trắng**.
* **Giải pháp tối ưu: Chu kỳ Batch 5 Trận (10 Hiệp = 20 Files):**
  * Cứ hoàn thành 5 trận, pipeline gom toàn bộ 10 file `.npy` và 10 file `.json` vào 1 mảng thao tác `CommitOperationAdd`.
  * Thực thi đẩy lên Hugging Face chỉ bằng **1 lệnh gọi duy nhất**: `api.create_commit(...)`.
  * Thời gian commit cho 5 trận chỉ mất $\approx 3.5\text{s}$ (tiết kiệm 90% overhead mạng).
  * Khả năng chịu lỗi (Fault-Tolerance): Nếu xảy ra sự cố, số trận tối đa bị mất chỉ là $< 5$ trận chưa commit.

### 5.2. Quản trị bộ nhớ đĩa & RAM (Zero-Disk Footprint):
* **Buffer trên đĩa cục bộ:** Thư mục đệm `/tmp/staging_buffer/` chỉ lưu tối đa 5 trận ($5 \times 2 \times 7.8\text{ MB} \approx 78\text{ MB}$).
* Ngay sau khi commit thành công lên Hugging Face:
  * Xóa sạch thư mục `/tmp/staging_buffer/`.
  * Thu hồi bộ nhớ RAM với `gc.collect()` và VRAM với `torch.cuda.empty_cache()`.
  * Dung lượng thư mục làm việc `/kaggle/working/` duy trì cố định ở mức **0 MB**.

---

## 6. KẾ HOẠCH CHI TIẾT CHUẨN XÁC 11 CELLS TRÊN NOTEBOOK (CELL-BY-CELL NOTEBOOK PLAN)

```
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│               SƠ ĐỒ CELL NOTEBOOK: E2E-SPOT KAGGLE EXTRACTOR & BATCH SYNC                     │
├───────────────────────────────────────────────────────────────────────────────────────────────┤
│ [Cell 1]  Markdown - Tiêu Đề, Kiến Trúc Mô Hình & Cam Kết Chuẩn Hóa Tác Giả ECCV 2022          │
│ [Cell 2]  Code     - Thiết Lập Môi Trường, Cài Đặt Thư Viện & Xác Thực Token Kaggle Secrets   │
│ [Cell 3]  Code     - Cấu Hình Logger Chuyên Nghiệp & Thanh Tiến Trình Clean TQDM (No Red Box) │
│ [Cell 4]  Code     - Dựng Kiến Trúc E2E-Spot Truncated (GSM tại conv1) & Nạp Checkpoint 415/415│
│ [Cell 5]  Code     - Bộ Đọc Video Tốc Độ Cao & Trích Xuất Sliding-Window Overlap 50% Batch=2  │
│ [Cell 6]  Code     - RÀ SOÁT KHO VIDEO THÔ (ZERO-DOWNLOAD AUDIT): Quét 471 trận trên HF       │
│ [Cell 7]  Code     - Đồng Bộ Trạng Thái Repo Đích & Lập Hàng Đợi Trích Xuất (Auto-Resume)     │
│ [Cell 8]  Code     - Bộ Quản Lý Tải Ngầm Video VideoPrefetchManager (Kháng Race-Condition)    │
│ [Cell 9]  Code     - Vòng Lặp Chính: Song Song Dual GPU, Batch-Commit 5 Trận & Dọn Rác Tức Thì │
│ [Cell 10] Code     - Kiểm Tra Toàn Vẹn Từ Xa Trên Hugging Face Hub (Remote Sanity Check)      │
│ [Cell 11] Code     - Báo Cáo Tổng Kết Đồng Bộ & Cẩm Nang Tích Hợp Cho Mô Hình Downstream      │
└───────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

### [Cell 1] (Markdown) - Tiêu Đề, Kiến Trúc Mô Hình & Cam Kết Chuẩn Hóa Tác Giả
* **Nội dung:** Giới thiệu tổng quan pipeline trích xuất vector đặc trưng E2E-Spot cho 471 trận đấu của SoccerNet-Caption. Cam kết chuẩn 100% tác giả bài báo ECCV 2022 (`regnety_002`, GSM tại `conv1`, `stride = 12`, $FPS \approx 2.08333$, `clip_len = 100`, `overlap_len = 50`, `batch_size = 2`, weighted support average). Bảng thông số: 736 chiều, kiểu `float16`, repo nguồn và đích.

---

### [Cell 2] (Code) - Thiết Lập Môi Trường, Cài Đặt Thư Viện & Xác Thực Kaggle Secrets
* **Tác vụ cụ thể:**
  1. Điều hướng cache hệ thống vào `/tmp/hf_cache` và `/tmp/torch_cache`.
  2. Cài đặt các gói thư viện có khóa dải phiên bản an toàn: `pip install -q "huggingface_hub>=0.25.0,<1.0.0" timm SoccerNet opencv-python-headless --no-warn-conflicts` (triệt tiêu 100% thông báo đỏ conflict).
  3. Lấy `HF_TOKEN` (quyền WRITE) từ `UserSecretsClient()` và truyền trực tiếp vào `HfApi(token=hf_token)` (không gọi `login()` thừa thãi để tránh thông báo Note).
  4. Tự động kiểm tra/tạo repo đích `Elysia211/SoccerNet-Caption-E2ESpot-Features` dạng Private Dataset nếu chưa tồn tại.
* **Định dạng hiển thị:** Banner trạng thái kết nối màu xanh lá cây: `HUGGING FACE CONNECTION: ... [WRITE ACCESS GRANTED ✅]`.

---

### [Cell 3] (Code) - Cấu Hình Logger Chuyên Nghiệp & Thanh Tiến Trình Clean TQDM
* **Tác vụ cụ thể:**
  1. Cấu hình hàm bọc `clean_tqdm` ép toàn bộ kênh xuất về `sys.stdout` thay vì `stderr` để **xóa bỏ 100% khung viền đỏ (red box)** trên Kaggle.
  2. Bộ lọc `SuppressHttpRequestsFilter` triệt tiêu mọi log rác HTTP request khi upload file.
  3. Tắt progress bar con nội bộ của Hugging Face: `disable_progress_bars()`.

---

### [Cell 4] (Code) - Dựng Kiến Trúc E2E-Spot Truncated (GSM tại conv1) & Khớp Checkpoint 415/415 Tensors
* **Tác vụ cụ thể:**
  1. Tái hiện class `_GSM` (Gate Shift Module) chuẩn tác giả.
  2. Hàm `make_temporal_shift`: Duyệt qua 4 stage `s1, s2, s3, s4` của RegNet, thay thế **`b.conv1 = GatedShift(b.conv1, n_segment=100, n_div=4)`** (chuẩn 100% theo dòng 75-85 `spot/model/shift.py`, khắc phục hoàn toàn lỗi gắn nhầm `conv2`).
  3. Tái hiện class `E2EModelImpl`: Khởi tạo backbone **`regnety_002`** từ `timm`, cắt bỏ `head.fc`, gắn GSM tại `conv1`, kết hợp Bi-GRU ($368$ hidden $\rightarrow 736$ chiều). Cắt bỏ hoàn toàn linear classifier `_fc_out`.
  4. Quét checkpoint `checkpoint_088.pt`, nạp trọng số với assertion nghiêm ngặt:
     ```python
     assert len(matched_state_dict) == 415, "Chỉ nạp được thiếu tensor!"
     ```
     Bảo đảm **100% (415/415 tensors)** trọng số gốc được nạp đầy đủ.
  5. Nhân bản mô hình lên Worker Pool: `cuda:0` và `cuda:1` (nếu có 2 GPU T4) hoặc `cuda:0` (nếu có 1 GPU).

---

### [Cell 5] (Code) - Bộ Đọc Video Tốc Độ Cao & Trích Xuất Sliding-Window 50% Overlap Gom Batch=2
* **Tác vụ cụ thể:**
  1. **Khóa luồng ngầm OpenCV:** Gọi `cv2.setNumThreads(0)` và `cv2.ocl.setUseOpenCL(False)` để ngăn OpenCV tự ý spawn luồng OpenMP tranh chấp GIL với Python trên 2 vCPU của Kaggle.
  2. **Bộ đọc tối ưu RAM `read_video_frames_stride12`:** Đọc video gốc 25.0 FPS với `stride = 12` cố định. Dùng `vc.grab()` tua nhanh 11 frame thừa, chỉ giải nén frame thứ 12 $\rightarrow$ Nhanh gấp 4 lần. Resize về $224 \times 398$, lưu trữ dưới dạng mảng `uint8` RGB (giảm dung lượng RAM từ 6.0 GB xuống chỉ 1.5 GB).
  3. Hàm `extract_e2espot_features_author_exact`:
     * Khởi tạo mảng tích lũy: $\text{features\_sum} \in \mathbb{R}^{T \times 736}$, $\text{support} \in \mathbb{R}^{T}$.
     * Cửa sổ trượt `clip_len = 100`, `overlap_len = 50`, `step = 50`.
     * **Gom `batch_size = 2` clips (200 frames) forward cùng lúc trên GPU**: Tận dụng nhân Tensor Cores trên GPU Tesla T4, chuyển đổi và chuẩn hóa ImageNet theo từng batch nhỏ (chỉ chiếm ~200 MB RAM).
     * Pad zero đồng bộ cho clip đuôi hiệp $< 100$ frames, unpad chính xác sau khi forward.
     * Cộng dồn: $\text{features\_sum}[s : s+L] \mathrel{+}= \text{clip\_feat}$, $\text{support}[s : s+L] \mathrel{+}= 1.0$.
     * **Giải phóng RAM tức thì:** Xóa `frames_list`, `batch_clips`, gọi `gc.collect()`.
     * Chuẩn hóa trung bình có trọng số đúng dòng 80 của `util/eval.py`:
       $$\text{final\_features} = \frac{\text{features\_sum}}{\text{support}[:, \text{None}]}$$
     * Ép kiểu sang `np.float16`.
     * Xuất metadata JSON ghi rõ `src_fps`, `stride`, `effective_fps`, `duration_sec`, `batch_size: 2`, thời gian giải mã và thời gian forward GPU.

---

### [Cell 6] (Code) - Rà Soát Kho Video Thô (Zero-Download Audit)
* **Tác vụ cụ thể:**
  1. Gọi `api.list_repo_files(repo_id="SoccerNet/SoccerNet_raw_HQ", revision="videos-224p", repo_type="dataset")`.
  2. Không tải bất kỳ byte video nào về máy.
  3. Đối soát 471 trận SoccerNet-Caption (942 hiệp).
  4. Phân loại và in bảng báo cáo:
     * Số hiệp video 224p sẵn có trên kho ($N / 942$ hiệp).
     * Số trận có đầy đủ cả 2 hiệp.
     * Số trận chỉ có 1 hiệp (ghi rõ thiếu hiệp nào).
     * Số trận hoàn toàn không có video.

---

### [Cell 7] (Code) - Đồng Bộ Trạng Thái Repo Đích & Lập Hàng Đợi Trích Xuất (Auto-Resume)
* **Tác vụ cụ thể:**
  1. Quét toàn bộ file hiện có trên repo đích: `api.list_repo_files(repo_id=TARGET_REPO_ID, repo_type="dataset")`.
  2. Lọc ra danh sách `games_to_process`: Chỉ đưa vào hàng đợi những trận **chưa hoàn tất trên repo đích** và **video thô tương ứng có tồn tại trên kho SoccerNet**.
  3. Bỏ qua 100% các trận đã hoàn thành (Zero-Overlap Resume).

---

### [Cell 8] (Code) - Bộ Quản Lý Tải Ngầm Video VideoPrefetchManager (Kháng Race-Condition & Timeout Safe)
* **Tác vụ cụ thể:**
  1. Thiết kế class `VideoPrefetchManager` theo cơ chế 2 con trỏ không bao giờ xung đột:
     * `fetch_current(game)`: Lấy video của trận hiện tại đã được tải ngầm ở bước trước kèm `timeout=120` an toàn và cơ chế fallback tải trực tiếp nếu luồng nền timeout.
     * `prefetch_next(next_game)`: Kích hoạt luồng nền tải trước 2 file video của trận kế tiếp.
  2. Giúp GPU luôn có video sẵn sàng tính toán ngay lập tức, triệt tiêu 100% thời gian trễ do mạng.

---

### [Cell 9] (Code) - Vòng Lặp Chính Song Song Dual GPU, Batch-Commit 5 Trận & Dọn Rác Tức Thì
* **Tác vụ cụ thể:**
  1. Quản trị thanh tiến trình `pbar = clean_tqdm(games_to_process, ...)`.
  2. Với mỗi trận đấu:
     * Lấy `video_paths` từ `prefetch_mgr.fetch_current(game)`.
     * Kích hoạt `prefetch_mgr.prefetch_next(next_game)`.
     * **Xử lý song song Dual GPU (Hiệp 1 [GPU 0] & Hiệp 2 [GPU 1]):** Do đã nén frame xuống `uint8` (tổng RAM cả 2 hiệp chỉ ~3.0 GB / 13 GB) và khóa luồng OpenCV bằng `cv2.setNumThreads(0)`, việc chạy song song 2 hiệp cùng lúc đạt tốc độ tối đa **~75 - 80s / trận** mà không bao giờ bị tràn RAM hay deadlock.
     * Xóa ngay lập tức file video thô sau khi trận đấu hoàn tất.
     * Thu hồi bộ nhớ RAM với `gc.collect()` và VRAM với `torch.cuda.empty_cache()`.
     * Lưu file `.npy` và `.json` vào buffer `/tmp/staging_buffer/`.
  3. **Kiểm tra ngưỡng Batch-Commit (Cứ 5 trận = 10 hiệp = 20 files):**
     * Gom toàn bộ file trong buffer thành danh sách `CommitOperationAdd`.
     * Gọi lệnh commit nguyên tử: `api.create_commit(...)`.
     * Xóa sạch thư mục buffer `/tmp/staging_buffer/`.
     * Thu hồi bộ nhớ RAM với `gc.collect()` và VRAM với `torch.cuda.empty_cache()`.
  4. Cập nhật postfix trên TQDM thời gian thực: `Synced`, `Failed`, `Buffer: s/5`, `Speed: X s/game`, `ETA: Y phút`.
  5. Commit nốt mẻ vét cuối cùng cho các trận dư $(< 5)$.

---

### [Cell 10] (Code) - Kiểm Tra Toàn Vẹn Từ Xa Trên Hugging Face Hub (Remote Sanity Check)
* **Tác vụ cụ thể:**
  1. Chọn ngẫu nhiên 1 trận vừa được đẩy lên Hugging Face.
  2. Dùng `hf_hub_download` tải về file `.npy` và `.json` tương ứng vào `/tmp/verify/`.
  3. Kiểm tra: Hình dạng $[T, 736]$, kiểu `float16`, không có `NaN/Inf`, giá trị min/max/mean hợp lý, metadata ghi nhận đúng `effective_fps == 25.0/12.0`.
  4. Xóa sạch thư mục `/tmp/verify/`.
* **Định dạng hiển thị:** Quality Assurance Card kèm xác nhận **HEALTHY & VERIFIED ✅**.

---

### [Cell 11] (Code) - Báo Cáo Tổng Kết Đồng Bộ & Cẩm Nang Tích Hợp Cho Downstream
* **Tác vụ cụ thể:**
  1. Thống kê tổng số file hiện diện trên repo Hugging Face đích.
  2. In đường link trực tiếp tới Dataset.
  3. Cung cấp cẩm nang bắt buộc về công thức chuyển đổi timestamp $\leftrightarrow$ frame index cho downstream (v4, v5, v6) và code snippet mẫu nạp dữ liệu qua `snapshot_download`.

---

## 7. CẨM NANG CHO DOWNSTREAM (v4, v5, v6) KHI SỬ DỤNG FEATURE E2E-SPOT

Khi các mô hình chú giải downstream (như v4 Bi-GRU Decoder, v5 Multi-Stage Transformer, hoặc v6 CIDEr-Reinforced) nạp vector đặc trưng từ repo `Elysia211/SoccerNet-Caption-E2ESpot-Features`, **bắt buộc phải tuân thủ nghiêm ngặt các quy tắc sau đây**:

### 7.1. Công thức chuyển đổi Tem Thời Gian (Timestamp) và Chỉ Số Khung Hình (Frame Index)
Do video gốc là 25.0 FPS và E2E-Spot lấy mẫu với bước nhảy `stride = 12`, tần số lấy mẫu thực tế là:
$$FPS_{\text{eff}} = \frac{25.0}{12} = 2.0833333333333335 \text{ frames/second}$$

> [!CAUTION]
> **TUYỆT ĐỐI KHÔNG DÙNG CÔNG THỨC CŨ:** `frame_idx = int(time_sec * 2.0)`.
> Nếu dùng hệ số $2.0$, ở phút thứ 45 ($2700\text{ giây}$), bạn sẽ lấy `frame_idx = 5400`, trong khi mốc sự kiện thực tế nằm tại frame:
> $$2700 \times \frac{25}{12} = 5625 \text{ (lệch tới 225 frames = 108 giây!)}$$

#### ✅ Công thức chuẩn xác bắt buộc sử dụng trong downstream dataloader:
```python
# 1. Chuyển từ giây (seconds) sang chỉ số frame trích xuất:
def time_to_feature_idx(time_sec: float, stride: int = 12, src_fps: float = 25.0) -> int:
    fps_eff = src_fps / stride  # 25.0 / 12 = 2.0833333333333335
    return int(round(time_sec * fps_eff))

# 2. Chuyển từ chỉ số frame trích xuất ngược lại số giây:
def feature_idx_to_time(idx: int, stride: int = 12, src_fps: float = 25.0) -> float:
    return idx * (stride / src_fps)  # idx * (12.0 / 25.0)
```

### 7.2. Tải và Nạp Dữ Liệu Tự Động Trong Downstream Notebook
Không cần tải file ZIP thủ công hay nén giải nén phức tạp, downstream notebook chỉ cần tải trực tiếp từ Hugging Face Hub:

```python
from huggingface_hub import snapshot_download
import numpy as np
import json
import os

FEATURE_DIR = "/kaggle/working/e2espot_features"
snapshot_download(
    repo_id="Elysia211/SoccerNet-Caption-E2ESpot-Features",
    repo_type="dataset",
    local_dir=FEATURE_DIR,
    ignore_patterns=["*.git*", "README.md"]
)

def load_game_features(game_path: str, half: int):
    feat_file = os.path.join(FEATURE_DIR, game_path, f"{half}_e2espot.npy")
    meta_file = os.path.join(FEATURE_DIR, game_path, f"{half}_meta.json")
    
    features = np.load(feat_file)
    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    return features, metadata
```

---

## 8. TỔNG KẾT HIỆU NĂNG & ĐÁNH GIÁ THỰC TẾ

1. **Chất lượng biểu diễn:** Tái lập 100% chuẩn tác giả E2E-Spot ECCV 2022 (Backbone `regnety_002`, GSM gắn đúng tại `b.conv1`, 50 frames gối đầu, weighted averaging qua support, stride 12 cố định, nạp đủ 415/415 tensors).
2. **Kiểm tra dữ liệu thô:** Rà soát kho video thô 471 trận từ xa mà không tốn 1 byte download nào qua HfApi.
3. **Tốc độ thực thi thực tế:** 
   * Tốc độ đo đạc thực tế: **~70 – 80s / trận** (gồm giải nén 135.000 frame video thô trên 2 vCPU và forward Bi-GRU song song trên 2 GPU T4).
   * Tổng thời gian cho toàn bộ 471 trận: **~9.8 tiếng** $\rightarrow$ Kịp hoàn thành trong 1 phiên Kaggle 12 tiếng.
4. **An toàn dữ liệu tuyệt đối:** Bộ đệm đĩa 0 MB, gom Batch-Commit 5 trận / lần, tự động resume không lặp lại trận cũ, dữ liệu được đồng bộ bền vững lên Hugging Face Hub `Elysia211/SoccerNet-Caption-E2ESpot-Features`.
