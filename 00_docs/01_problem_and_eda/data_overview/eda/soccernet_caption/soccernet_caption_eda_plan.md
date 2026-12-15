# Kế Hoạch Khai Phá & Phân Tích Dữ Liệu SoccerNet-Caption (EDA Plan)

Kế hoạch tập trung khai phá dữ liệu (EDA) định lượng cho **SoccerNet-Caption** nhằm phục vụ bài toán **Dense Video Captioning / Sinh lời bình luận bóng đá tự động**. 

Tài liệu này xác định các mục tiêu trọng tâm, tiêu chí chọn trận mẫu và các nội dung phân tích để làm cơ sở triển khai notebook `src/eda/soccernet_caption_eda.ipynb` trên Google Colab / Kaggle.

---

## 1. Mục Tiêu Trọng Tâm Cần Khai Phá (Core Objectives)

EDA tập trung giải quyết 4 câu hỏi định lượng cốt lõi:

1. **Đặc trưng Văn bản & Thực thể (Text & Entity):**
   - Phân bố độ dài câu (words, tokens) giữa 3 phiên bản trường văn bản:
     * `description`: Lời bình luận gốc (*Original*).
     * `identified`: Lời bình luận có ID thực thể (`[PLAYER_xxx]`, `[TEAM_xxx]`, `[REFEREE]`).
     * `anonymized`: Lời bình luận ẩn danh tổng quát (`[PLAYER]`, `[TEAM]`, `[REFEREE]`).
   - Tần suất và mật độ các token thực thể: `[PLAYER]`, `[TEAM]`, `[REFEREE]`, `[COACH]`.
   - Mức độ khớp giữa `[uid]` trong caption với danh sách cầu thủ/đội hình (metadata).

2. **Phân bố Ngữ cảnh & Điểm then chốt (Context & Key-moments):**
   - Danh sách và tỷ lệ phân bố các nhãn ngữ cảnh (trường `label` trong JSON, ví dụ: *whistle*, *corner*, *y-card*, *soccer-ball*, v.v. hoặc rỗng nếu bình luận chung).
   - Tỷ lệ khoảnh khắc then chốt (trường `important = True` trong JSON) và mối liên hệ giữa key moments với các nhãn quan trọng (bàn thắng, thẻ phạt, còi kết thúc, v.v.).

3. **Đặc tính Thời gian & Mật độ (Temporal Dynamics):**
   - Phân bố vị trí bình luận xuyên suốt 90 phút (hiệp 1 vs hiệp 2).
   - Phân vị khoảng cách thời gian giữa 2 bình luận liên tiếp ($\Delta t$): Trung vị, min, max, tỷ lệ các cụm dồn dập ($\Delta t \le 5\text{s}$) và khoảng lặng im lặng ($> 60\text{s}$).

4. **Thẩm định Kỹ thuật Đa phương thức (Multimodal Verification trên Video/Audio):**
   - **Timestamp Anchor:** Timestamp neo vào lúc hành động diễn ra, lúc BLV bắt đầu nói hay lúc chiếu đồ họa/replay?
   - **Luồng Audio thô:** File `.mkv` có chứa sẵn giọng nói của bình luận viên tiếng Anh khớp với text không, hay chỉ có tiếng ồn sân vận động (ambient stadium)?

---

## 2. Tiêu Chí Chọn 1 Video Trận Đấu Mẫu Để Khảo Sát Khung Hình Chi Tiết

Thay vì tải nhiều trận gây nặng tải đường truyền trên môi trường Colab, ta lọc tự động trên toàn bộ 471 file `Labels-caption.json` để chọn **1 trận đấu đại diện ưu tú nhất**:

* **Tiêu chí lựa chọn trận đấu:**
  - Trận đấu có số lượng câu bình luận phong phú (> 100 câu) và độ đa dạng thực thể cầu thủ/đội bóng cao nhất (nhiều unique `[PLAYER][uid]`).
  - Có sự xuất hiện của các nhãn ngữ cảnh đa dạng và các tình huống then chốt (`key_moment_flag = True`).
  - Đại diện giải đấu lớn (UEFA Champions League hoặc Ngoại hạng Anh).

* **Quy trình thực hiện:**
  1. Quét 471 file JSON, tính toán điểm số tổng hợp: số lượng caption, số thực thể, số cụm dồn dập $\Delta t \le 5\text{s}$, số unique context labels.
  2. Chọn trận đấu đứng vị trí thứ 1 để tải video `224p.mkv` qua `SoccerNet.Downloader`.

---

## 3. Nội Dung Phân Tích Cần Thực Hiện

### 3.1. Phân tích trên tập Annotations (Macro EDA)
* **Độ dài câu:** Thống kê Mean, Median, Min, Max, Quantiles (5%, 25%, 75%, 95%) số từ/tokens của 3 phiên bản văn bản.
* **Thực thể & Từ vựng:**
  - Tần suất các loại token thực thể (`[PLAYER]`, `[TEAM]`, `[REFEREE]`, `[COACH]`).
  - Top n-gram phổ biến (bigram/trigram) đặc trưng trong bình luận bóng đá.
* **Ngữ cảnh & Key moments:**
  - Bảng tần số & tỷ lệ % của toàn bộ các `contextual_label`.
  - Tỷ lệ % của `key_moment_flag` và bảng chéo giữa `key_moment_flag` với `contextual_label`.
* **Khoảng cách thời gian $\Delta t$:**
  - Phân phối $\Delta t = timestamp_{i+1} - timestamp_i$.
  - Tỷ lệ các cặp câu dồn dập ($\Delta t \le 3\text{s}$, $\le 5\text{s}$) và khoảng trống im lặng ($> 60\text{s}$).
* **Ma trận chuyển dịch:** Xác suất chuyển dịch giữa các nhãn ngữ cảnh liên tiếp $P(Context_{t+1} \mid Context_t)$.

### 3.2. Khảo sát & Trích xuất Khung Hình Quanh Mốc Bình Luận (Micro EDA)
* **Kiểm tra thông số kỹ thuật:** Dùng `cv2` xác định video codec, FPS thực tế (25.0 CFR), độ phân giải, tổng số frame và thời lượng.
* **Lấy mẫu bình luận bất kỳ:**
  - Chọn ngẫu nhiên 5–10 câu bình luận bất kỳ từ trận đấu đã tải video (bao gồm các câu bình luận thông thường và các câu thuộc khoảnh khắc then chốt `key_moment`).
* **Trích xuất khung hình quanh mốc bình luận (Bước nhảy 1.0 giây):**
  - Vì video có tốc độ 25 khung hình/giây (FPS = 25.0), việc lấy lệch 1 frame (~40ms) hầu như không thấy sự biến đổi. Do đó, ta lấy các khung hình **cách nhau 1 giây** (tương đương 25 frames) để thấy rõ diễn biến trước và sau khi câu bình luận diễn ra:
    $$Frame\_Index_{center} = \text{round}(timestamp\_sec \times FPS)$$
    $$\text{Time Offsets} = [-3.0\text{s}, -2.0\text{s}, -1.0\text{s}, 0.0\text{s}, +1.0\text{s}, +2.0\text{s}, +3.0\text{s}]$$
    $$Frame\_Index_i = Frame\_Index_{center} + \text{round}(offset\_sec \times FPS)$$
    (Bao gồm chính xác các khung hình tại $\pm 1\text{s}$, $\pm 2\text{s}$ và $\pm 3\text{s}$ quanh điểm neo $0.0\text{s}$).
* **Quy cách lưu trữ & hiển thị sản phẩm:**
  - **Lưu từng frame độc lập:** Xuất từng frame thành file ảnh `.jpg` độ nét cao trong thư mục:
    `extracted_frames/caption_samples/comment_<idx>_<context>/comment_<idx>_half<H>_frame<F>_offset<offset_sec:+.1f>s.jpg`
  - **Lưu chi tiết nội dung bình luận ra file Markdown (`.md`):**
    - Xuất file tổng hợp `extracted_caption_samples.md` trong thư mục `extracted_caption_frames/` liệt kê đầy đủ toàn bộ thông tin các câu bình luận đã chọn: nội dung nguyên bản (*Original*), nội dung gắn thẻ thực thể (*Identified*), nội dung ẩn danh (*Anonymized*), nhãn ngữ cảnh (*Contextual Label*), cờ thời điểm then chốt (*Key Moment*), đồng hồ trận đấu (*gameTime*) và đường dẫn các frame ảnh tương ứng.
    - Trong mỗi thư mục con của từng câu bình luận, lưu kèm 1 file `comment_info.md` ghi nhận nội dung câu nói giúp tra cứu trực quan và đối chiếu ngay tại chỗ.
  - **Ghép ảnh Timeline Grid:** Mỗi câu bình luận tạo một ảnh ghép grid 7 khung hình nằm ngang, làm nổi bật frame trung tâm ($0.0\text{s}$ - CAPTION) viền đỏ, tiêu đề hiển thị nhãn ngữ cảnh và nội dung câu bình luận mẫu.

---

## 4. Lộ Trình Thực Hiện & Sản Phẩm Đầu Ra (Deliverables)

### 4.1. Lộ trình thực hiện
```
[Giai đoạn 1: Chuẩn bị Môi trường & Tải Toàn Bộ Annotations]
  ├── Cài đặt thư viện: `SoccerNet`, `opencv-python-headless`, `matplotlib`, `seaborn`
  ├── Tải TOÀN BỘ 471 file `Labels-caption.json` (Train / Valid / Test / Challenge)
  ├── Đóng gói toàn bộ tập annotations vào file `soccernet_caption_all_annotations.zip`
  └── Chạy thuật toán lọc chọn 1 trận đấu đại diện và tải video (224p.mkv)

[Giai đoạn 2: Khai Phá Dữ Liệu Macro Trên 471 File JSON]
  ├── Tổng hợp 471 file vào DataFrame (~150k câu bình luận)
  ├── Phân tích độ dài câu, thống kê thực thể [PLAYER], [TEAM], [REFEREE]
  ├── Phân tích phân vị khoảng cách thời gian (Delta-t), cụm dồn dập và khoảng lặng
  ├── Xây dựng bảng phân phối contextual labels và ma trận chuyển dịch ngữ cảnh
  └── Xuất các biểu đồ trực quan hóa (.png) và bảng số liệu (.csv)

[Giai đoạn 3: Trích Xuất Khung Hình & Lưu Nội Dung Bình Luận (Micro EDA)]
  ├── Lấy ngẫu nhiên 5-10 câu bình luận từ trận đấu đã tải
  ├── Trích xuất chuỗi frame cách nhau 1s [-3s, -2s, -1s, 0s, +1s, +2s, +3s] quanh mốc timestamp
  ├── Lưu từng frame ảnh .jpg và tạo ảnh Timeline Grid trực quan
  ├── Xuất file báo cáo Markdown `extracted_caption_samples.md` lưu đầy đủ lời bình luận
  └── Đối chiếu trực quan nội dung câu bình luận với hình ảnh diễn ra trên sân

[Giai đoạn 4: Đóng Gói Toàn Diện & Kích Hoạt Tải Về]
  ├── Đóng gói toàn bộ Annotations -> `soccernet_caption_all_annotations.zip`
  ├── Đóng gói toàn bộ Kết quả EDA (Biểu đồ, Bảng CSV, Frames & Lời bình luận .md) -> `soccernet_caption_eda_results.zip`
  └── Tự động kích hoạt tải 2 file zip về máy tính cá nhân trên Google Colab
```

### 4.2. Danh mục sản phẩm đầu ra (Deliverables)
| STT | Tên sản phẩm | Mô tả chi tiết | Định dạng |
| :---: | :--- | :--- | :--- |
| 1 | **`soccernet_caption_all_annotations.zip`** | Toàn bộ 471 file `Labels-caption.json` của toàn bộ các trận đấu giữ nguyên cấu trúc thư mục. | File nén `.zip` |
| 2 | **`soccernet_caption_eda_results.zip`** | Toàn bộ gói kết quả EDA: bảng CSV, biểu đồ, frames bình luận, file markdown nội dung lời bình và báo cáo tóm tắt. | File nén `.zip` |
| 3 | **Báo cáo chi tiết bình luận (`extracted_caption_samples.md`)** | File markdown lưu đầy đủ nội dung lời bình (Original, Identified, Anonymized), nhãn ngữ cảnh và metadata của các tình huống được trích xuất. | Markdown (`.md`) |
| 4 | **Bộ khung hình trích xuất (`extracted_frames/`)** | Các file ảnh `.jpg` độc lập tại các mốc cách nhau 1s ($\pm 1\text{s}, \pm 2\text{s}, \pm 3\text{s}$) kèm file `comment_info.md` trong từng thư mục. | Thư mục ảnh `.jpg` & `.md` |
| 5 | **Bộ ảnh Timeline Grid (`frame_samples/`)** | Ảnh grid ghép 7 frames kèm hiển thị câu bình luận và ngữ cảnh tương ứng. | Thư mục ảnh `.png` |
| 6 | **Bộ biểu đồ phân tích (`figures/`)** | Phân phối độ dài câu, phân vị $\Delta t$, mật độ nhãn ngữ cảnh, ma trận chuyển dịch. | Thư mục ảnh `.png` |
| 7 | **Bảng dữ liệu thống kê (`tables/`)** | Bảng phân bố thực thể, thống kê độ dài câu, phân vị thời gian. | File `.csv` / `.json` |
| 8 | **`soccernet_caption_eda_summary.md`** | Báo cáo tóm tắt các đặc tính cốt lõi của dataset SoccerNet-Caption. | Markdown (`.md`) |



