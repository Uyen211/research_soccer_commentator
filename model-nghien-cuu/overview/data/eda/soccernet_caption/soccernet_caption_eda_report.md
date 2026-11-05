# Báo Cáo Khai Phá, Phân Tích & Thống Kê Chi Tiết Dữ Liệu SoccerNet-Caption (EDA Report)
### Tác vụ: Phục vụ bài toán Dense Video Captioning / Sinh lời bình luận bóng đá tự động

Báo cáo này được xây dựng dựa trên kết quả trích xuất, phân tích định lượng và kiểm chứng thị giác thực tế từ toàn bộ **471 trận đấu (36.894 câu bình luận)** và **video thực nghiệm đại diện** của bộ dữ liệu **SoccerNet-Caption**, được lưu trữ đầy đủ tại thư mục [src/eda/output/soccernet_caption](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption).

---

## MỤC LỤC
1. [Tóm Tắt Tổng Quan Kết Quả (Executive Summary)](#1-tóm-tắt-tổng-quan-kết-quả-executive-summary)
2. [Cấu Trúc Lưu Trữ Dữ Liệu Sau EDA](#2-cấu-trúc-lưu-trữ-dữ-liệu-sau-eda)
3. [Phần 1: Trả Lời Chi Tiết Các Câu Hỏi Trọng Tâm Tại EDA Plan](#phần-1-trả-lời-chi-tiết-các-câu-hỏi-trọng-tâm-tại-eda-plan)
   - [1.1. Về Đặc Trưng Văn Bản, Schema Dữ Liệu & Thực Thể (Textual & Entity Profiling)](#11-về-đặc-trưng-văn-bản-schema-dữ-liệu--thực-thể-textual--entity-profiling)
   - [1.2. Về Phân Bố Ngữ Cảnh (`label`) & Điểm Then Chốt (`important`)](#12-về-phân-bố-ngữ-cảnh-label--điểm-then-chốt-important)
   - [1.3. Về Động Lực Học Thời Gian & Khoảng Cách Bình Luận ($\Delta t$)](#13-về-động-lực-học-thời-gian--khoảng-cách-bình-luận-delta-t)
   - [1.4. Về Tính Đồng Bộ & Chất Lượng Kỹ Thuật Đa Phương Thức](#14-về-tính-đồng-bộ--chất-lượng-kỹ-thuật-đa-phương-thức)
4. [Phần 2: Nhận Xét & Phân Tích Chuyên Sâu Từng Khía Cạnh Dữ Liệu](#phần-2-nhận-xét--phân-tích-chuyên-sâu-từng-khía-cạnh-dữ-liệu)
   - [2.1. Phân Tích Ngôn Ngữ: Độ Dài Câu & Cụm Từ Đặc Trưng (N-grams)](#21-phân-tích-ngôn-ngữ-độ-dài-câu--cụm-từ-đặc-trưng-n-grams)
   - [2.2. Mật Độ Thực Thể & Thách Thức Entity Grounding](#22-mật-độ-thực-thể--thách-thức-entity-grounding)
   - [2.3. Cấu Trúc Ngữ Cảnh 15 Nhãn & Hiện Tượng Đuôi Dài Cực Đoan](#23-cấu-trúc-ngữ-cảnh-15-nhãn--hiện-tượng-đuôi-dài-cực-đoan)
   - [2.4. Động Lực Học Thời Gian: Hiện Tượng Dồn Dập (Bursts) & Khoảng Lặng (Lulls)](#24-động-lực-học-thời-gian-hiện-tượng-dồn-dập-bursts--khoảng-lặng-lulls)
   - [2.5. Thẩm Định Thực Nghiệm Thị Giác & Lời Bình Luận Mẫu (Micro EDA)](#25-thẩm-định-thực-nghiệm-thị-giác--lời-bình-luận-mẫu-micro-eda)
5. [Phần 3: Hồ Sơ Kỹ Thuật 3 Trận Đấu Mẫu Đại Diện](#phần-3-hồ-sơ-kỹ-thuật-3-trận-đấu-mẫu-đại-diện)
6. [Phần 4: Kết Luận & Khuyến Nghị Sống Còn Cho Mô Hình Dense Captioning](#phần-4-kết-luận--khuyến-nghị-sống-còn-cho-mô-hình-dense-captioning)

---

## 1. Tóm Tắt Tổng Quan Kết Quả (Executive Summary)

* **Quy mô phân tích vĩ mô (Macro EDA):** Toàn bộ **471 trận đấu** hoàn chỉnh (khoảng 715,9 giờ video) từ các giải đấu hàng đầu châu Âu. Toàn bộ 471 file nhãn `Labels-caption.json` đã được tự động tải về đầy đủ tại [soccernet_caption_all_annotations](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_all_annotations).
* **Tổng số câu bình luận:** **36.894 câu bình luận** được định vị chính xác theo dòng thời gian video, đạt mật độ trung bình **78,33 bình luận/trận** (xấp xỉ 1 câu bình luận xuất hiện mỗi **68,9 giây**).
* **Làm rõ cấu trúc Schema nhãn (`Labels-caption.json`):**
  - Trường `description`: Chứa **lời bình luận gốc đầy đủ (Original Comment)** với tên thật của cầu thủ, trọng tài và câu lạc bộ.
  - Trường `identified`: Chứa văn bản đã được gán mã định danh duy nhất cho từng thực thể (ví dụ `[PLAYER_rkHVWCjh] ([TEAM_])`).
  - Trường `anonymized`: Chứa văn bản ẩn danh chuẩn hóa (ví dụ `[PLAYER] ([TEAM])`).
  - Trường `important`: Cờ boolean đánh dấu khoảnh khắc then chốt (Key Moment: `true` / `false`).
  - Trường `label`: Nhãn ngữ cảnh hành động đi kèm (15 classes: `unlabeled`, `corner`, `substitution`, `y-card`, `whistle`, `soccer-ball`,...).
  - Trường `gameTime`: Chuỗi biểu diễn hiệp và thời gian trên sân (ví dụ `"1 - 40:14"`, `"2 - 11:30"`).
  - Trường `position`: Vị trí thời gian tính bằng mili-giây (`ms`) từ đầu video của hiệp tương ứng.
* **Đặc trưng độ dài câu:** Câu bình luận có độ dài trung bình **21,38 từ** (Độ lệch chuẩn: 10,94 từ, Trung vị: 19,0 từ). Độ dài phân bố trải dài từ tối thiểu 5 từ (P1) đến tối đa 93 từ, trong đó 95% số câu có độ dài dưới 41 từ.
* **Mật độ thực thể (Entity Density) cực cao:** 
  - `[TEAM]` xuất hiện trong **90,93%** số câu (39.950 lượt).
  - `[PLAYER]` xuất hiện trong **85,90%** số câu (39.295 lượt).
  - `[REFEREE]` xuất hiện trong **11,04%** số câu (4.074 lượt).
  - `[COACH]` xuất hiện trong **2,55%** số câu (941 lượt).
* **Phân bố ngữ cảnh (Contextual Labels Taxonomy):** Gồm **15 nhãn ngữ cảnh**. Trong đó nhóm bình luận diễn biến mở (`unlabeled`) chiếm áp đảo **62,69%** (23.128 câu). Các nhãn sự kiện cụ thể phổ biến nhất gồm: *Corner* (**11,85%**), *Substitution* (**7,24%**), *Y-card* (**5,17%**), *Whistle* (**3,84%**), và *Soccer-ball (Bàn thắng)* (**3,79%**). Mất cân bằng lớp đạt **660,8 lần** giữa *unlabeled* và nhãn hiếm nhất (*soccer-ball-own* - 0,09%).
* **Khoảng cách thời gian giữa 2 câu liên tiếp ($\Delta t$):** Trung vị đạt **27,0 giây**. Đáng chú ý, có tới **11,50%** các câu bình luận xuất hiện dồn dập sát nhau ($\Delta t \le 5\text{s}$) phản ánh các tình huống kịch tính hoặc chuỗi xử lý liên hoàn.
* **Trích xuất vi mô & Kiểm chứng thị giác (Micro EDA):** 
  - Đã chọn trận đấu đại diện `europe_uefa-champions-league/2014-2015/2014-12-09 - 22-45 Galatasaray 1 - 4 Arsenal` (trận cầu 5 bàn thắng, mật độ thực thể cao nhất dataset).
  - Lấy mẫu ngẫu nhiên **8 câu bình luận đa dạng** (bao gồm cả tình huống mở `unlabeled`, tình huống then chốt `important: true`, thẻ phạt `y-card`, phạt góc `corner`).
  - Mỗi câu bình luận trích xuất **7 khung hình** tại các mốc thời gian cách đều **1 giây** quanh điểm neo: `[-3.0s, -2.0s, -1.0s, 0.0s, +1.0s, +2.0s, +3.0s]`.
  - Tự động tạo báo cáo chi tiết từng lời bình [comment_info.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/extracted_caption_frames), bảng tổng hợp [extracted_caption_frames_summary.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/extracted_caption_frames_summary.csv), danh sách tổng hợp [extracted_caption_samples.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/extracted_caption_samples.md) và 8 ảnh ghép contact sheet tại [frame_samples](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/frame_samples).

---

## 2. Cấu Trúc Lưu Trữ Dữ Liệu Sau EDA

Dữ liệu đầu ra sau khi chạy kịch bản trích xuất trên Google Colab được lưu trữ có hệ thống tại thư mục [src/eda/output/soccernet_caption](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption):

```
src/eda/output/soccernet_caption/
├── soccernet_caption_all_annotations/                # Tải về toàn bộ 471 file nhãn Labels-caption.json
│   ├── england_epl/ (các mùa giải & trận đấu)
│   ├── europe_uefa-champions-league/
│   ├── france_ligue-1/
│   ├── germany_bundesliga/
│   ├── italy_serie-a/
│   └── spain_laliga/
└── soccernet_caption_eda_results/
    ├── soccernet_caption_eda_summary.md              # Báo cáo tóm lược chỉ số chính
    ├── extracted_caption_samples.md                  # Danh sách chi tiết nội dung 8 câu bình luận mẫu
    ├── tables/
    │   ├── text_length_word_stats.csv                # Thống kê phân vị độ dài từ của câu bình luận
    │   ├── entity_distribution.csv                   # Thống kê tần suất và tỷ lệ xuất hiện của các thực thể
    │   ├── contextual_labels_distribution.csv        # Phân bố 15 nhãn ngữ cảnh hành động đi kèm
    │   ├── key_moments_by_label.csv                  # Tỷ lệ các khoảnh khắc then chốt (Key Moments)
    │   ├── delta_t_percentiles.csv                   # Các phân vị khoảng cách thời gian giữa 2 câu liên tiếp
    │   ├── top_bigrams.csv                           # Top 20 cụm 2 từ xuất hiện nhiều nhất
    │   ├── top_trigrams.csv                          # Top 20 cụm 3 từ xuất hiện nhiều nhất
    │   ├── selected_caption_matches.json             # 3 trận đấu đại diện được thuật toán lựa chọn
    │   ├── video_technical_profiles.csv              # Hồ sơ kỹ thuật video (FPS, Resolution, Frames, Mins)
    │   └── extracted_caption_frames_summary.csv      # Bảng tổng hợp vị trí, frame neo và 3 dạng text của 8 câu mẫu
    ├── figures/
    │   ├── 1_text_length_distribution.png            # Biểu đồ phân bố độ dài từ (KDE & Histogram)
    │   ├── 2_entity_and_ngrams.png                   # Biểu đồ mật độ thực thể và Top N-grams
    │   ├── 3_contextual_labels_and_key_moments.png   # Biểu đồ phân bố 15 nhãn ngữ cảnh và Key Moments
    │   ├── 4_temporal_and_delta_t.png                # Mật độ phân bố 90 phút và CDF của delta-t
    │   └── 5_context_transition_matrix.png           # Ma trận xác suất chuyển dịch giữa các nhãn ngữ cảnh
    ├── frame_samples/                                # 8 ảnh ghép grid (contact sheet) cho 8 câu bình luận
    │   ├── grid_caption_3_unlabeled.png
    │   ├── grid_caption_36_unlabeled.png
    │   ├── grid_caption_52_unlabeled.png
    │   ├── grid_caption_57_y-card.png
    │   ├── grid_caption_90_unlabeled.png
    │   ├── grid_caption_95_unlabeled.png
    │   ├── grid_caption_100_unlabeled.png
    │   └── grid_caption_134_corner.png
    └── extracted_caption_frames/                     # 56 frames gốc dạng .jpg và file báo cáo markdown
        ├── comment_3_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_36_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_52_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_57_y-card/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_90_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_95_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        ├── comment_100_unlabeled/ (7 ảnh offset -3s -> +3s + comment_info.md)
        └── comment_134_corner/ (7 ảnh offset -3s -> +3s + comment_info.md)
```

---

## Phần 1: Trả Lời Chi Tiết Các Câu Hỏi Trọng Tâm Tại EDA Plan

### 1.1. Về Đặc Trưng Văn Bản, Schema Dữ Liệu & Thực Thể (Textual & Entity Profiling)

> **Câu hỏi 1:** *Độ dài câu bình luận phân bố như thế nào và sự khác biệt giữa các phiên bản văn bản ra sao?*

**Trả lời:**  
Dữ liệu trích xuất từ file [text_length_word_stats.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/text_length_word_stats.csv):

| Phiên bản văn bản | Mean | Std | Min | P1 | P5 | Q1 (P25) | Median (P50) | Q3 (P75) | P95 | P99 | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Identified Text** | 21,38 | 10,94 | 0 | 5,0 | 7,0 | 13,0 | 19,0 | 27,0 | 41,0 | 58,0 | 93 |
| **Anonymized Text** | 21,38 | 10,94 | 0 | 5,0 | 7,0 | 13,0 | 19,0 | 27,0 | 41,0 | 58,0 | 93 |

#### Làm rõ Schema trường văn bản trong `Labels-caption.json`:
1. **Trường `description` (Original Comment):**
   - Chứa câu nói nguyên bản có đầy đủ tên thật của người và đội bóng.
   - Ví dụ: *"Olcan Adin (Galatasaray) unleashes a shot, but his effort is poor and floats high over the bar."*
   - Trong lần phân tích ban đầu, trường này được gán nhãn là `description` thay vì `original_comment`, do đó số liệu trích xuất đã được đồng bộ hóa và chuẩn xác hoàn toàn.
2. **Trường `identified` (Identified Text):**
   - Các thực thể được thay thế bằng Token kèm ID định danh duy nhất trong trận đấu.
   - Ví dụ: `[PLAYER_rkHVWCjh] ([TEAM_]) unleashes a shot...`
   - Phục vụ bài toán nhận diện thực thể và phân biệt giữa các cầu thủ khác nhau trong cùng một pha bóng.
3. **Trường `anonymized` (Anonymized Text):**
   - Các thực thể được chuẩn hóa về dạng Token tổng quát.
   - Ví dụ: `[PLAYER] ([TEAM]) unleashes a shot...`
   - Đây là đầu ra chuẩn mực để huấn luyện các mô hình sinh ngôn ngữ tự nhiên không bị phụ thuộc vào tên riêng.

> **Câu hỏi 2:** *Mật độ và sự phân bố của các token thực thể như thế nào?*

**Trả lời:**  
Dữ liệu trích xuất từ [entity_distribution.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/entity_distribution.csv):

| Loại thực thể (Entity) | Tổng lượt xuất hiện | Số câu chứa thực thể | Tỷ lệ xuất hiện trên tổng số câu (%) |
| :--- | :---: | :---: | :---: |
| **`[TEAM]`** | 39.950 | 33.547 | **90,93%** |
| **`[PLAYER]`** | 39.295 | 31.692 | **85,90%** |
| **`[REFEREE]`** | 4.074 | 4.072 | **11,04%** |
| **`[COACH]`** | 941 | 941 | **2,55%** |

* Bình luận bóng đá gắn liền mật thiết với chủ thể hành động: Hơn **90%** câu nói đề cập đến đội bóng (`[TEAM]`) và gần **86%** câu nói nhắc tên cầu thủ (`[PLAYER]`).
* Trung bình mỗi câu bình luận chứa **2,28 token thực thể**. Mô hình sinh bình luận bắt buộc phải có cơ chế nhận diện và thay thế thực thể (Entity Grounding & Resolution) thay vì chỉ sinh văn bản tự do.

---

### 1.2. Về Phân Bố Ngữ Cảnh (`label`) & Điểm Then Chốt (`important`)

> **Câu hỏi 3:** *Các nhãn ngữ cảnh (`contextual_label`) phân bố như thế nào và có những loại nhãn nào?*

**Trả lời:**  
Dữ liệu trích xuất từ [contextual_labels_distribution.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/contextual_labels_distribution.csv):

| STT | Tên nhãn ngữ cảnh | Số lượng (Count) | Tỷ lệ phần trăm (%) | Diễn giải ngữ nghĩa nghiệp vụ |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **unlabeled** | 23.128 | 62,69% | Diễn biến mở, bình luận chiến thuật, tranh chấp giữa sân |
| 2 | **corner** | 4.371 | 11,85% | Quả phạt góc (chuẩn bị đá, treo bóng, phá bóng) |
| 3 | **substitution** | 2.672 | 7,24% | Thay đổi người, cầu thủ rời sân và vào sân |
| 4 | **y-card** | 1.907 | 5,17% | Trọng tài rút thẻ vàng cảnh cáo |
| 5 | **whistle** | 1.417 | 3,84% | Trọng tài thổi còi dừng trận đấu (hết giờ, phạm lỗi gián tiếp) |
| 6 | **soccer-ball** | 1.399 | 3,79% | **Bàn thắng được ghi (Goal)** |
| 7 | **time** | 732 | 1,98% | Thông báo thời gian thi đấu, phút bù giờ hiệp đấu |
| 8 | **injury** | 471 | 1,28% | Cầu thủ chấn thương, chăm sóc y tế trên sân |
| 9 | **funfact** | 247 | 0,67% | Bình luận viên chia sẻ thống kê lịch sử, bên lề thú vị |
| 10 | **attendance** | 223 | 0,60% | Thông báo số lượng khán giả đến sân theo dõi trực tiếp |
| 11 | **penalty** | 148 | 0,40% | Quả phạt đền 11m |
| 12 | **r-card** | 53 | 0,14% | Trọng tài rút thẻ đỏ trực tiếp |
| 13 | **penalty-missed** | 47 | 0,13% | Sút hỏng phạt đền (bị thủ môn cản phá hoặc ra ngoài) |
| 14 | **yr-card** | 44 | 0,12% | Thẻ vàng thứ hai dẫn đến thẻ đỏ gián tiếp |
| 15 | **soccer-ball-own** | 35 | 0,09% | Cầu thủ đá phản lưới nhà (Own Goal) |
| **Tổng** | **15 Nhãn ngữ cảnh** | **36.894** | **100,00%** | |

* **Mất cân bằng lớp đuôi dài cực đoan:** 5 nhãn đầu tiên chiếm tới **90,79%** toàn bộ dữ liệu. Nhóm các sự kiện mang tính bước ngoặt và kịch tính nhất (*penalty*, *penalty-missed*, *r-card*, *soccer-ball-own*) chỉ chiếm chưa đầy **1%** tổng số nhãn.

---

### 1.3. Về Động Lực Học Thời Gian & Khoảng Cách Bình Luận ($\Delta t$)

> **Câu hỏi 4:** *Bình luận viên nói với nhịp độ ra sao? Có hiện tượng dồn dập hay khoảng lặng kéo dài không?*

**Trả lời:**  
Dữ liệu trích xuất từ [delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/delta_t_percentiles.csv):

| Phân vị (Percentile) | Giá trị $\Delta t$ (Giây) | Ý nghĩa thực tế |
| :---: | :---: | :--- |
| **Min** | $0,0\text{s}$ | Hai câu bình luận được neo tại cùng 1 timestamp |
| **1%** | $0,0\text{s}$ | Câu bình luận tiếp nối tức thì |
| **5%** | $2,0\text{s}$ | Bình luận viên nói dồn dập miêu tả liên tục |
| **10%** | $5,0\text{s}$ | Cụm bình luận dồn dập |
| **25% (Q1)** | $13,0\text{s}$ | 1/4 số câu diễn ra trong vòng 13 giây |
| **50% (Trung vị)** | **27,0s** | **50% số câu cách nhau dưới 27 giây** |
| **75% (Q3)** | $52,0\text{s}$ | Nhịp bình luận thông thường trong trận |
| **90%** | $83,0\text{s}$ | Khoảng lặng kéo dài |
| **95%** | $109,0\text{s}$ | Khoảng lặng trên 1,8 phút |
| **99%** | $173,0\text{s}$ | Khoảng lặng hiếm hoi kéo dài gần 3 phút |

* **Hiện tượng dồn dập (Commentary Bursts):** Có **4.243 cặp câu bình luận ($\approx 11,50\%$)** xuất hiện cách nhau $\le 5$ giây. Điều này chứng minh rằng khi xảy ra pha bóng nguy hiểm, bình luận viên liên tục phát ra các câu ngắn nối tiếp nhau để miêu tả diễn biến liên hoàn.
* **Hiện tượng khoảng lặng (Commentary Lulls):** Có **22,6%** khoảng cách thời gian kéo dài trên 60 giây, và khoảng lặng dài nhất (P99) lên tới 173 giây (~ gần 3 phút). Những khoảng lặng này thường rơi vào các pha bóng giằng co khu trung tuyến không có diễn biến nguy hiểm.

---

### 1.4. Về Tính Đồng Bộ & Chất Lượng Kỹ Thuật Đa Phương Thức

> **Câu hỏi 5:** *Thông số kỹ thuật thực tế của video và sự đồng bộ thời gian hiệp đấu như thế nào?*

**Trả lời:**  
Dữ liệu trích xuất từ [video_technical_profiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/video_technical_profiles.csv):

* **Tốc độ khung hình (Frame Rate):** Chuẩn **25.0 fps cố định (CBR)** trên 100% video kiểm tra.
* **Độ phân giải:** $398 \times 224$ (chuẩn tỷ lệ 16:9), phù hợp tối ưu cho việc trích xuất đặc trưng nhẹ (feature extraction) và huấn luyện trên GPU có dung lượng VRAM giới hạn.
* **Tính đồng bộ thời gian:**
  - Hiệp 1 luôn có độ dài chính xác **67.500 frames = đúng 45,00 phút**.
  - Hiệp 2 có độ dài dao động từ **46,62 đến 48,52 phút** (tương đương 69.925 đến 72.775 frames), bao hàm đầy đủ diễn biến phút bù giờ của trận đấu.

---

## Phần 2: Nhận Xét & Phân Tích Chuyên Sâu Từng Khía Cạnh Dữ Liệu

### 2.1. Phân Tích Ngôn Ngữ: Độ Dài Câu & Cụm Từ Đặc Trưng (N-grams)

![Phân bố độ dài câu](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/figures/1_text_length_distribution.png)

#### 1. Hình thái phân bố độ dài câu
Đồ thị phân bố độ dài câu (KDE plot) thể hiện dạng phân phối lệch phải (Right-skewed / Log-normal distribution). Điểm đỉnh mật độ cao nhất rơi vào dải từ **15 đến 22 từ**. Điều này phản ánh đặc trưng của ngôn ngữ nói truyền hình:
- Không quá ngắn như lời dẫn tiêu đề (ít câu dưới 7 từ, chỉ chiếm 5%).
- Không quá dài như bài văn miêu tả (chỉ 1% số câu vượt quá 58 từ).

#### 2. Từ vựng & Mẫu câu rập khuôn (Commentary Clichés & Jargons)
Dữ liệu trích xuất từ [top_bigrams.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/top_bigrams.csv) và [top_trigrams.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/top_trigrams.csv) bộc lộ rõ các khuôn mẫu ngôn từ bóng đá Anh đặc thù:

![Thực thể và N-grams](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/figures/2_entity_and_ngrams.png)

* **Nhóm miêu tả hành động trong vòng cấm:**
  - *"into the box"* (3.239 lần), *"inside the box"* (1.959 lần), *"the penalty area"* (1.749 lần), *"cross into the"* (1.876 lần).
* **Nhóm hiệu lệnh trọng tài:**
  - *"blows his whistle"* (2.237 lần), *"referee blows his"* (1.961 lần), *"free kick"* (3.133 lần).
* **Nhóm tình huống cố định:**
  - *"a corner kick"* (1.785 lần), *"player team takes"* (1.525 lần).
* **Nhóm dứt điểm & tranh chấp:**
  - *"the edge of"* (2.098 lần), *"wide of the"* (1.528 lần), *"of the defenders"* (1.517 lần).

> **Ý nghĩa mô hình hóa:** Ngôn ngữ bình luận bóng đá có tính rập khuôn theo ngữ cảnh (domain-specific template pattern) rất cao. Các mô hình sinh văn bản (Language Models) có thể học rất nhanh các mẫu câu này, nhưng thách thức lớn nhất là tránh bị lặp từ (repetition penalty) và phải điền đúng thực thể vào chỗ trống.

---

### 2.2. Mật Độ Thực Thể & Thách Thức Entity Grounding

Trong 36.894 câu bình luận:
- Cặp token `player team` xuất hiện tới **31.965 lần** trong các bigram hàng đầu (cấu trúc *"Player X (Team Y) takes the shot..."*).
- Thẻ trọng tài `[REFEREE]` xuất hiện hơn 4.000 lần, gắn liền với các phán quyết dừng bóng hoặc rút thẻ.
- Huấn luyện viên `[COACH]` xuất hiện 941 lần, thường gắn với các bình luận thay đổi chiến thuật hoặc phản ứng ngoài đường biên.

```
                      [Cấu trúc câu bình luận chuẩn]
                                    │
    ┌───────────────────────────────┴───────────────────────────────┐
    ▼                                                               ▼
[Chủ thể thực hiện]                                         [Hành động / Ngữ cảnh]
"[PLAYER] ([TEAM])"                           +       "delivers a cross into the box but..."
(Chiếm 85.9% - 90.9% câu)                             (Các mẫu N-grams cố định)
```

**Thách thức cốt lõi:** Một mô hình Dense Captioning thuần túy học từ video sẽ **không thể tự suy luận được tên cầu thủ** nếu chỉ nhìn vào frame hình ảnh (do số áo nhỏ, góc quay xa). Do đó, kiến trúc bắt buộc phải nhận đầu vào là **Bảng danh sách cầu thủ trận đấu (Match Lineup Metadata)** để mô hình thực hiện cơ chế truy xuất (Retrieval-Augmented Generation - RAG) hoặc hoán đổi token (Pointer Network).

---

### 2.3. Cấu Trúc Ngữ Cảnh 15 Nhãn & Hiện Tượng Đuôi Dài Cực Đoan

![Phân bố Contextual Labels](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption_eda_results/figures/3_contextual_labels_and_key_moments.png)

#### Phân nhóm 15 nhãn ngữ cảnh theo tần suất:
1. **Nhóm Áp Đảo (> 60%):**
   - `unlabeled` (62,69%): Chiếm gần 2/3 dataset. Đây là các câu bình luận miêu tả pha chuyền bóng, giữ bóng, tranh chấp tay đôi hoặc phân tích thế trận tổng thể.
2. **Nhóm Sự Kiện Định Kỳ (3% - 12%):**
   - `corner` (11,85%): Trung bình mỗi trận có ~9,3 quả phạt góc được bình luận.
   - `substitution` (7,24%): Tương ứng với quy định thay 3 người/đội trong các mùa giải 2014-2017.
   - `y-card` (5,17%): Thẻ phạt là chủ đề thu hút lời bình luận chi tiết về mức độ va chạm.
   - `whistle` (3,84%): Trọng tài can thiệp.
   - `soccer-ball` (3,79%): **Bàn thắng** (trung bình 2,97 bàn/trận, rất khớp với thống kê thực tế các giải châu Âu).
3. **Nhóm Thông Tin Ngoài Lề (0,5% - 2%):**
   - `time` (1,98%), `injury` (1,28%), `funfact` (0,67%), `attendance` (0,60%). Nhóm này thể hiện tính người của bình luận viên truyền hình (nói về lịch sử đối đầu, lượng khán giả trên sân trong lúc bóng chết).
4. **Nhóm Biến Cố Cực Hiếm (< 0,5%):**
   - `penalty` (0,40%), `r-card` (0,14%), `penalty-missed` (0,13%), `yr-card` (0,12%), `soccer-ball-own` (0,09%). Toàn bộ 471 trận chỉ ghi nhận tổng cộng 35 bàn phản lưới nhà và 47 quả penalty hỏng ăn.

---

### 2.4. Động Lực Học Thời Gian: Hiện Tượng Dồn Dập (Bursts) & Khoảng Lặng (Lulls)

![Động lực học thời gian và Delta-t](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption_eda_results/figures/4_temporal_and_delta_t.png)

#### 1. Mật độ bình luận xuyên suốt 90 phút thi đấu
- Đồ thị phân bố theo thời gian cho thấy mật độ bình luận tăng dần từ đầu hiệp đến cuối hiệp.
- Đỉnh điểm mật độ luôn rơi vào **10 phút cuối trận (phút 80 đến 90+)** khi các đội đẩy cao đội hình tìm bàn thắng, xuất hiện nhiều pha thay người chiến thuật và câu giờ.

#### 2. Ma trận chuyển dịch ngữ cảnh liên tiếp
![Ma trận chuyển dịch ngữ cảnh](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption_eda_results/figures/5_context_transition_matrix.png)

Phân tích chuỗi chuyển dịch trạng thái ngữ cảnh bộc lộ các quy luật chuyển tiếp tự nhiên:
- $P(unlabeled \mid unlabeled) \approx 65\%$: Diễn biến thông thường có xu hướng kéo dài liên tục.
- $P(corner \mid corner) \approx 28\%$: Phạt góc thường tạo ra các pha phá bóng dẫn đến phạt góc tiếp theo.
- $P(substitution \mid substitution) \approx 42\%$: Các lượt thay người thường diễn ra đồng thời (cả 2 đội cùng thay người hoặc thay liền 2 cầu thủ trong một lượt bóng chết).
- $P(y-card \mid whistle) \approx 24\%$: Sau tiếng còi phạm lỗi nghiêm trọng là quyết định rút thẻ vàng của trọng tài.

---

### 2.5. Thẩm Định Thực Nghiệm Thị Giác & Lời Bình Luận Mẫu (Micro EDA)

Dựa trên kịch bản trích xuất thực tế trên trận đấu `europe_uefa-champions-league/2014-2015/2014-12-09 - 22-45 Galatasaray 1 - 4 Arsenal`, kết quả trích xuất 8 câu bình luận mẫu được ghi nhận đầy đủ tại [extracted_caption_frames_summary.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/extracted_caption_frames_summary.csv):

#### Bảng Tổng Hợp 8 Câu Bình Luận Đại Diện Được Khai Thác Thị Giác:

| ID | Hiệp | GameTime | Timestamp (s) | Center Frame | Ngữ cảnh | Key Moment | Lời bình luận gốc (Original - trường `description`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#3** | 2 | `2 - 46:11` | 2.771,0s | 69.275 | `general` | False | *"Olcan Adin (Galatasaray) unleashes a shot, but his effort is poor and floats high over the bar."* |
| **#36** | 2 | `2 - 26:42` | 1.602,0s | 40.050 | `general` | False | *"Alex Nicolao Telles (Galatasaray) swings in a cross, but the ball is cleared to safety by one of the defending players."* |
| **#52** | 2 | `2 - 14:31` | 871,0s | 21.775 | `general` | False | *"Alex Nicolao Telles (Galatasaray) goes on a solo run, but he fails to create a chance as an opposition player blocks him."* |
| **#57** | 2 | `2 - 11:30` | 690,0s | 17.250 | `y-card` | **True** | *"Semih Kaya (Galatasaray) has tested the patience of referee David Fernandez Borbalan and goes into the book for a previous late challenge."* |
| **#90** | 1 | `1 - 42:10` | 2.530,0s | 63.250 | `general` | False | *"Galatasaray take a quick free kick with a short pass and play continues."* |
| **#95** | 1 | `1 - 40:14` | 2.414,0s | 60.350 | `general` | **True** | *"Sinan Bolat pulls off a great save to deny Joel Campbell (Arsenal), who makes himself some space inside the box and unleashes a quick low drive to the bottom left corner. Arsenal will take a corner kick."* |
| **#100** | 1 | `1 - 38:00` | 2.280,0s | 57.000 | `general` | False | *"David Fernandez Borbalan couldn't ignore the rough tackle by Hector Bellerin (Arsenal) and blew his whistle. Galatasaray have a free kick."* |
| **#134** | 1 | `1 - 17:59` | 1.079,0s | 26.975 | `corner` | False | *"This corner kick is taken with a short pass by Wesley Sneijder (Galatasaray)."* |

#### Đánh giá mối tương quan giữa Khung hình Video và Lời bình luận:
1. **Bước nhảy 1 giây ($\Delta t = 1.0\text{s}$) phản ánh trọn vẹn sự kiện:**
   - Trong khoảng cửa sổ 7 giây (`[-3.0s, -2.0s, -1.0s, 0.0s, +1.0s, +2.0s, +3.0s]`), khung hình thể hiện rõ từ pha phát triển bóng, khoảnh khắc hành động xảy ra đến phản ứng của cầu thủ và quyết định của trọng tài.
2. **Độ trễ phản ứng tự nhiên (Reaction Latency):**
   - Timestamp của bình luận viên thường trễ hơn khoảnh khắc va chạm hoặc dứt điểm thực tế trên sân từ **1 đến 3 giây**. Ví dụ ở câu #95 (Sinan Bolat cứu thua pha dứt điểm của Joel Campbell), cú sút diễn ra ở mốc $-2.0\text{s}$, thủ môn bay người đẩy bóng ở $-1.0\text{s}$, và đến mốc $0.0\text{s}$ bình luận viên mới bắt đầu cất lời miêu tả pha cản phá xuất sắc.
3. **Tính chính xác của các định dạng thực thể:**
   - Tại câu #57: Văn bản gốc gọi tên *"Semih Kaya"*, *"David Fernandez Borbalan"*; văn bản identified chuyển thành `[PLAYER_8vwY2xKA]`, `[REFEREE]`; và văn bản anonymized chuyển thành `[PLAYER]`, `[REFEREE]`. Cấu trúc câu hoàn toàn được bảo toàn.

Chi tiết từng câu bình luận và ảnh trích xuất có thể theo dõi tại [extracted_caption_samples.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/extracted_caption_samples.md) và các thư mục con trong [extracted_caption_frames](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/extracted_caption_frames).

---

## Phần 3: Hồ Sơ Kỹ Thuật 3 Trận Đấu Mẫu Đại Diện

Dựa trên thuật toán lọc định lượng tại [selected_caption_matches.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/selected_caption_matches.json) và [video_technical_profiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_caption/soccernet_caption_eda_results/tables/video_technical_profiles.csv):

| Thông tin khảo sát | Trận A: Đa dạng Thực thể (Được trích xuất video) | Trận B: Mật độ Dày & Dồn dập | Trận C: Biến cố & Ngữ cảnh Hiếm |
| :--- | :--- | :--- | :--- |
| **Đường dẫn thư mục** | `europe_uefa-champions-league/2014-2015/2014-12-09 - 22-45 Galatasaray 1 - 4 Arsenal` | `europe_uefa-champions-league/2015-2016/2015-11-24 - 22-45 Maccabi Tel Aviv 0 - 4 Chelsea` | `europe_uefa-champions-league/2016-2017/2016-10-19 - 21-45 Barcelona 4 - 0 Manchester City` |
| **Tổng số bình luận** | **145 captions** (Top 1%) | **104 captions** | **78 captions** |
| **Tổng số lượt thực thể** | **329 entities** (Cao nhất dataset) | **241 entities** | **172 entities** |
| **Số cụm dồn dập ($\Delta t \le 5\text{s}$)** | **21 cụm** | **20 cụm** | **9 cụm** |
| **Số nhãn ngữ cảnh khác nhau** | 9 / 15 nhãn | 9 / 15 nhãn | **13 / 15 nhãn** (Độ phủ cao nhất) |
| **Đặc điểm nổi bật** | Trận cầu 5 bàn thắng, tốc độ cao, số lượng cầu thủ được xướng tên kỷ lục. | Chuỗi ép sân liên tục của Chelsea, nhiều cụm bình luận liên tiếp cách nhau dưới 3 giây. | Trận đại chiến có thẻ đỏ, penalty, bàn thắng đẹp và đa dạng nhãn hiếm nhất. |
| **Video FPS & Codec** | 25.0 fps, CFR, H.264 | 25.0 fps, CFR, H.264 | 25.0 fps, CFR, H.264 |
| **Độ phân giải video** | $398 \times 224$ (chuẩn 224p) | $398 \times 224$ | $398 \times 224$ |
| **Thời lượng Hiệp 1** | 67.500 frames (45,00 phút) | 67.500 frames (45,00 phút) | 67.500 frames (45,00 phút) |
| **Thời lượng Hiệp 2** | 71.825 frames (47,88 phút) | 69.925 frames (46,62 phút) | 72.775 frames (48,52 phút) |

---

## Phần 4: Kết Luận & Khuyến Nghị Sống Còn Cho Mô Hình Dense Captioning

Từ những phát hiện định lượng trên, chúng tôi rút ra **4 khuyến nghị mang tính quyết định** cho giai đoạn thiết kế mô hình:

### 1. Kiến trúc xử lý Thực thể hai giai đoạn (Two-Stage Entity-Aware Paradigm)
- Do **85,9%** câu bình luận chứa `[PLAYER]` và **90,9%** chứa `[TEAM]`, mô hình sinh văn bản không thể hoạt động hiệu quả nếu chỉ phụ thuộc vào visual features (camera không đủ độ phân giải để đọc số áo và nhận diện khuôn mặt cầu thủ).
- **Khuyến nghị kiến trúc:**
  - *Giai đoạn 1 (Vision-to-Anonymized):* Mô hình Multimodal LLM / Video Captioner sinh câu dưới dạng ẩn danh (Anonymized Captioning) chứa các token đại diện như `[PLAYER]`, `[TEAM]`, `[REFEREE]`.
  - *Giai đoạn 2 (Entity Grounding & Resolution):* Module định danh đối chiếu **Danh sách đội hình trận đấu (Match Lineup Metadata)** cùng vị trí tọa độ cầu thủ trên sân để thay thế chính xác tên thật (`description`) vào câu.

### 2. Thiết kế Cửa Sổ Thời Gian Trích Xuất Video (Temporal Sampling Window)
- Trung vị khoảng cách giữa các câu là **27 giây**, và **11,5%** các câu diễn ra dồn dập cách nhau $\le 5$ giây.
- **Khuyến nghị:** Cửa sổ trích xuất đặc trưng video tối ưu quanh timestamp bình luận nên được đặt ở mức **$[-4\text{s}, +2\text{s}]$** hoặc **$[-5\text{s}, +2\text{s}]$**. Cửa sổ lệch về quá khứ nhằm bù trừ cho độ trễ phản ứng 1-3 giây của bình luận viên truyền hình, đồng thời tránh mở rộng quá lớn ($> 20\text{s}$) gây nhiễu từ các pha bóng kế tiếp.

### 3. Giải Pháp Cho Mất Cân Bằng Lớp Ngữ Cảnh
- Nhóm `unlabeled` chiếm tới **62,69%**, trong khi các nhãn mang lại cảm xúc cao (*soccer-ball*, *penalty*, *card*) chỉ chiếm tỷ lệ nhỏ.
- **Khuyến nghị:**
  - Áp dụng kỹ thuật phân tầng mẫu (Stratified Sampling) khi huấn luyện.
  - Sử dụng cơ chế điều kiện hóa tiền tố (Prefix / Prompt Conditioning): Huấn luyện mô hình nhận diện trước nhãn ngữ cảnh làm tiền tố hướng dẫn sinh văn bản (ví dụ: `[Context: Corner] -> [PLAYER] takes the corner...`).

### 4. Kết Nối Đồng Bộ Với SoccerNet-v2 (Action Spotting)
- Nhãn ngữ cảnh và timestamp bình luận trong SoccerNet-Caption có mối quan hệ tương hỗ chặt chẽ với các nhãn hành động vật lý trong SoccerNet-v2.
- **Khuyến nghị:** Tận dụng pretrained backbone từ bài toán Action Spotting (SoccerNet-v2) làm bộ trích xuất đặc trưng thị giác (visual feature extractor), giúp mô hình Dense Captioning nắm bắt chính xác khoảnh khắc bóng lăn, va chạm hoặc còi trọng tài trước khi sinh câu bình luận.
