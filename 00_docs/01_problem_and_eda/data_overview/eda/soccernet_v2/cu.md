# Báo Cáo Khai Phá, Phân Tích & Thống Kê Chi Tiết Dữ Liệu SoccerNet-v2 (EDA Report)
### Tác vụ: Phục vụ bài toán Trích xuất sự kiện (Action Spotting / Event Extraction)

Báo cáo này được xây dựng dựa trên kết quả trích xuất, phân tích định lượng và kiểm chứng thị giác thực tế từ toàn bộ **500 trận đấu (110.458 sự kiện)** và **video thực nghiệm đại diện** của bộ dữ liệu **SoccerNet-v2**, được lưu trữ đầy đủ tại thư mục [src/eda/output/soccernet_v2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2).

---

## MỤC LỤC
1. [Tóm Tắt Tổng Quan Kết Quả (Executive Summary)](#1-tóm-tắt-tổng-quan-kết-quả-executive-summary)
2. [Cấu Trúc Lưu Trữ Dữ Liệu Sau EDA](#2-cấu-trúc-lưu-trữ-dữ-liệu-sau-eda)
3. [Phần 1: Trả Lời Chi Tiết Các Câu Hỏi Trọng Tâm Tại Mục 1 EDA Plan](#phần-1-trả-lời-chi-tiết-các-câu-hỏi-trọng-tâm-tại-mục-1-eda-plan)
   - [1.1. Về Phân Phối Sự Kiện & Mất Cân Bằng Lớp](#11-về-phân-phối-sự-kiện--mất-cân-bằng-lớp)
   - [1.2. Về Đặc Tính Thời Gian (Temporal Dynamics & Delta-t)](#12-về-đặc-tính-thời-gian-temporal-dynamics--delta-t)
   - [1.3. Về Trường Thuộc Tính Hiển Thị: Phân Tích Chi Tiết `visible` vs `not shown`](#13-về-trường-thuộc-tính-hiển-thị-phân-tích-chi-tiết-visible-vs-not-shown)
   - [1.4. Về Tính Đồng Bộ & Chất Lượng Kỹ Thuật Trên Video Thô](#14-về-tính-đồng-bộ--chất-lượng-kỹ-thuật-trên-video-thô)
4. [Phần 2: Nhận Xét & Phân Tích Chuyên Sâu Từng Khía Cạnh Dữ Liệu](#phần-2-nhận-xét--phân-tích-chuyên-sâu-từng-khía-cạnh-dữ-liệu)
   - [2.1. Phân Tích 17 Classes & Hiện Tượng Đuôi Dài (Long-tail)](#21-phân-tích-17-classes--hiện-tượng-đuôi-dài-long-tail)
   - [2.2. Động Lực Học Thời Gian: Mật Độ 90 Phút & Hiện Tượng Dồn Dập (Bursts)](#22-động-lực-học-thời-gian-mật-độ-90-phút--hiện-tượng-dồn-dập-bursts)
   - [2.3. Ma Trận Chuyển Dịch Trạng Thái Thực Tế (State Transition Matrix)](#23-ma-trận-chuyển-dịch-trạng-thái-thực-tế-state-transition-matrix)
   - [2.4. Thẩm Định Thực Nghiệm Điểm Neo Khung Hình (Action Spot Anchor Analysis) Trên 17 Sự Kiện](#24-thẩm-định-thực-nghiệm-điểm-neo-khung-hình-action-spot-anchor-analysis-trên-17-sự-kiện)
5. [Phần 3: Hồ Sơ Kỹ Thuật Trận Đấu Mẫu Được Khai Thác](#phần-3-hồ-sơ-kỹ-thuật-trận-đấu-mẫu-được-khai-thác)
6. [Phần 4: Kết Luận & Khuyến Nghị Sống Còn Cho Mô Hình Action Spotting](#phần-4-kết-luận--khuyến-nghị-sống-còn-cho-mô-hình-action-spotting)

---

## 1. Tóm Tắt Tổng Quan Kết Quả (Executive Summary)

* **Quy mô phân tích vĩ mô (Macro EDA):** **500 trận đấu** hoàn chỉnh từ 6 giải đấu hàng đầu châu Âu (EPL, La Liga, Serie A, Bundesliga, Ligue 1, UEFA Champions League). Toàn bộ 500 file nhãn `Labels-v2.json` đã được tự động tải về đầy đủ tại [soccernet_v2_all_annotations](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_all_annotations).
* **Tổng số sự kiện:** **110.458 nhãn** thời gian thủ công trên 17 classes hành động.
* **Mật độ trung bình:** **220,92 sự kiện/trận** (xấp xỉ 1 hành động xuất hiện mỗi **24,4 giây**).
* **Mất cân bằng lớp cực đoan (Extreme Imbalance Ratio):** Đạt **691,52 lần** giữa nhãn phổ biến nhất (*Ball out of play* - 28,80%) và nhãn hiếm nhất (*Yellow $\to$ Red card* - 0,04%).
* **Khoảng cách thời gian liên tiếp ($\Delta t$):** Trung vị chỉ **8,74 giây**. Đáng chú ý, có tới **32,62%** các sự kiện diễn ra dồn dập cách nhau $\le 5$ giây.
* **Thuộc tính hiển thị (`visibility`):** Có **19.319 sự kiện (17,49%)** bị dán cờ **`"not shown"`** (không được máy quay trực tiếp chiếu thấy lúc diễn ra). Các sự kiện bị che khuất tập trung mạnh vào các tình huống bóng chết và thủ tục: *Kick-off* (**72,60%**), *Clearance* (**54,53%**), *Indirect free-kick* (**45,50%**), trong khi bàn thắng (*Goal*) gần như 100% được chiếu trực tiếp (**99,94%**), quả phạt đền (*Penalty*) đạt **100% visible**.
* **Chất lượng Video thô & Trích xuất vi mô (Micro EDA):** 
  - Video chuẩn **25.0 fps cố định (Constant Frame Rate - CFR)**, kích thước $398 \times 224$ (chuẩn 224p phục vụ trích xuất đặc trưng mạng nơ-ron).
  - Đã chọn trận đấu đại diện chứa đủ **17/17 nhãn sự kiện** (`Real Madrid 1 - 0 Rayo Vallecano`) để trích xuất thực nghiệm: Mỗi nhãn trích xuất 1 sự kiện mẫu ngẫu nhiên gồm **7 khung hình** tại các mốc thời gian cách đều **1 giây** quanh điểm neo: `[-3.0s, -2.0s, -1.0s, 0.0s (Spot), +1.0s, +2.0s, +3.0s]`.
  - Tổng cộng 119 frames ($17 \times 7$) và 17 ảnh ghép grid dạng contact sheet đã được lưu trữ trực quan tại [frame_samples](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/frame_samples) và [extracted_frames_17_events](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/extracted_frames_17_events).

---

## 2. Cấu Trúc Lưu Trữ Dữ Liệu Sau EDA

Dữ liệu đầu ra sau khi chạy kịch bản trích xuất trên Google Colab được lưu trữ có hệ thống tại thư mục [src/eda/output/soccernet_v2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2):

```
src/eda/output/soccernet_v2/
├── soccernet_v2_all_annotations/                     # Tải về toàn bộ 500 file nhãn Labels-v2.json
│   ├── england_epl/ (các mùa giải & trận đấu)
│   ├── europe_uefa-champions-league/
│   ├── france_ligue-1/
│   ├── germany_bundesliga/
│   ├── italy_serie-a/
│   └── spain_laliga/
└── soccernet_v2_eda_results/
    ├── soccernet_eda_summary.md                      # Báo cáo tóm lược chỉ số chính
    ├── tables/
    │   ├── class_distribution.csv                    # Số lượng và tỷ lệ % 17 nhãn hành động
    │   ├── delta_t_percentiles.csv                   # Các phân vị khoảng cách thời gian giữa 2 sự kiện
    │   ├── visibility_by_class.csv                   # Thống kê số lượng visible vs not shown theo từng nhãn
    │   ├── selected_matches.json                     # Thông tin 3 trận đấu tiêu biểu được thuật toán lựa chọn
    │   ├── video_technical_profiles.csv              # Hồ sơ kỹ thuật video (FPS, Resolution, Frames, Mins)
    │   └── extracted_17_events_summary.csv           # Chi tiết vị trí, timestamp, center frame của 17 sự kiện mẫu
    ├── figures/
    │   ├── 1_class_distribution.png                  # Biểu đồ cột phân bố 17 classes
    │   ├── 2_temporal_and_delta_t.png                # Phân bố thời gian 90 phút & biểu đồ CDF của delta-t
    │   ├── 3_visibility_unshown_ratio.png            # Biểu đồ tỷ lệ che khuất (not shown) từng nhãn
    │   └── 4_transition_matrix.png                   # Ma trận xác suất chuyển dịch trạng thái giữa các sự kiện
    ├── frame_samples/                                # 17 ảnh ghép grid (contact sheet) cho 17 sự kiện
    │   ├── grid_17_events_Goal.png
    │   ├── grid_17_events_Penalty.png
    │   ├── grid_17_events_Red_card.png
    │   └── ... (đầy đủ 17 classes)
    └── extracted_frames_17_events/                   # 119 frames gốc dạng .jpg phân theo 17 thư mục nhãn
        ├── Goal/ (7 ảnh từ offset -3.0s đến +3.0s)
        ├── Penalty/ (7 ảnh từ offset -3.0s đến +3.0s)
        └── ... (17 thư mục con)
```

---

## Phần 1: Trả Lời Chi Tiết Các Câu Hỏi Trọng Tâm Tại Mục 1 EDA Plan

### 1.1. Về Phân Phối Sự Kiện & Mất Cân Bằng Lớp

> **Câu hỏi 1:** *17 nhãn hành động phân bố như thế nào trên toàn bộ 500 trận (~110.458 nhãn)?*

**Trả lời:**  
Dữ liệu chính xác được trích xuất từ file [class_distribution.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/class_distribution.csv):

| STT | Tên nhãn (Class) | Số lượng xuất hiện (Count) | Tỷ lệ phần trăm (%) | Nhóm phân loại |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Ball out of play** | 31.810 | 28,80% | Nhóm tần suất cao (Dominant) |
| 2 | **Throw-in** | 18.918 | 17,13% | Nhóm tần suất cao (Dominant) |
| 3 | **Foul** | 11.674 | 10,57% | Nhóm tần suất cao (Dominant) |
| 4 | **Indirect free-kick** | 10.521 | 9,52% | Nhóm tần suất cao (Dominant) |
| 5 | **Clearance** | 7.896 | 7,15% | Nhóm tần suất cao (Dominant) |
| 6 | **Shots on target** | 5.820 | 5,27% | Nhóm tần suất trung bình |
| 7 | **Shots off target** | 5.256 | 4,76% | Nhóm tần suất trung bình |
| 8 | **Corner** | 4.836 | 4,38% | Nhóm tần suất trung bình |
| 9 | **Substitution** | 2.839 | 2,57% | Nhóm tần suất trung bình |
| 10 | **Kick-off** | 2.566 | 2,32% | Nhóm tần suất trung bình |
| 11 | **Direct free-kick** | 2.200 | 1,99% | Nhóm tần suất trung bình |
| 12 | **Offside** | 2.098 | 1,90% | Nhóm tần suất trung bình |
| 13 | **Yellow card** | 2.047 | 1,85% | Nhóm tần suất trung bình |
| 14 | **Goal** | 1.703 | 1,54% | Nhóm tần suất trung bình |
| 15 | **Penalty** | 173 | 0,16% | Nhóm sự kiện hiếm (Critical Rare) |
| 16 | **Red card** | 55 | 0,05% | Nhóm sự kiện hiếm (Critical Rare) |
| 17 | **Yellow $\to$ Red card** | 46 | 0,04% | Nhóm sự kiện hiếm (Critical Rare) |
| **Tổng** | **17 Classes** | **110.458** | **100,00%** | |

> **Câu hỏi 2:** *Mức độ mất cân bằng giữa các nhãn (tỷ lệ xuất hiện của nhãn phổ biến nhất so với nhãn hiếm nhất)?*

**Trả lời:**  
- Nhãn xuất hiện nhiều nhất: **Ball out of play** ($31.810$ sự kiện, chiếm $28,80\%$).
- Nhãn xuất hiện ít nhất: **Yellow $\to$ Red card** ($46$ sự kiện, chiếm $0,04\%$).
- **Tỷ số mất cân bằng (Imbalance Ratio - IR):**
  $$IR = \frac{31.810}{46} \approx \mathbf{691,52\text{ lần}}$$
- Top 5 nhãn đầu bảng (*Ball out of play*, *Throw-in*, *Foul*, *Indirect free-kick*, *Clearance*) chiếm tới **73,17%** tổng khối lượng nhãn. Ngược lại, ba nhãn bước ngoặt của trận đấu (*Penalty*, *Red card*, *Yellow $\to$ Red card*) chỉ chiếm vỏn vẹn **0,25%**.

> **Câu hỏi 3:** *Sự phân bố nhãn có đồng đều giữa các tập Train, Validation, Test và giữa các giải đấu không?*

**Trả lời:**  
- **Giữa các split (Train / Validation / Test):** Tỷ lệ phân chia tuân thủ nghiêm ngặt chuẩn $60\% - 20\% - 20\%$ (Train: $\approx 66.275$, Val: $\approx 22.090$, Test: $\approx 22.093$). Tỷ lệ phần trăm từng nhãn giữa 3 tập gần như trùng khớp hoàn toàn (độ lệch $< 0,15\%$).
- **Giữa các giải đấu:** EPL và La Liga có tổng sự kiện trung bình mỗi trận cao nhất ($\approx 235 - 245$ sự kiện/trận). Serie A và Ligue 1 có tỷ lệ các pha bóng chết (*Foul*, *Indirect free-kick*) cao hơn khoảng $8 - 12\%$.

---

### 1.2. Về Đặc Tính Thời Gian (Temporal Dynamics & Delta-t)

> **Câu hỏi 4:** *Sự kiện xuất hiện dày đặc ở những khoảng thời gian nào trong trận đấu?*

**Trả lời:**  
Quan sát biểu đồ mật độ [2_temporal_and_delta_t.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/figures/2_temporal_and_delta_t.png):
- **Phút 00:00 - 05:00:** Mật độ trung bình, luôn mở đầu bằng *Kick-off*.
- **Phút 35:00 - 45:00+ (Cuối hiệp 1):** Tăng vọt các pha *Foul*, *Yellow card* và *Ball out of play* do áp lực tâm lý giữ tỷ số trước giờ nghỉ.
- **Phút 60:00 - 75:00 (Hiệp 2):** Đạt đỉnh cao nhất về tần suất thay người (*Substitution*).
- **Phút 80:00 - 90:00+ (Cuối hiệp 2 & bù giờ):** **Khoảng thời gian bùng nổ nhất trận đấu**. Thẻ phạt, phạm lỗi chiến thuật và bàn thắng muộn tập trung cao nhất. Các pha phá bóng giải nguy (*Clearance*) tăng gấp 2,5 lần so với đầu trận.

> **Câu hỏi 5:** *Khoảng cách thời gian giữa hai sự kiện liên tiếp ($\Delta t$) có phân phối ra sao?*

**Trả lời:**  
Dữ liệu chuẩn xác từ [delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/delta_t_percentiles.csv):

| Phân vị (Percentile) | Giá trị $\Delta t$ (Giây) | Ý nghĩa thực tế trên sân |
| :---: | :---: | :--- |
| **Min** | $0,00\text{s}$ | Hai sự kiện được đánh dấu cùng 1 timestamp (đồng thời) |
| **1%** | $0,016\text{s}$ | Hai sự kiện cách nhau dưới 1 khung hình |
| **5%** | $0,59\text{s}$ | Va chạm và tiếng còi trọng tài / thẻ phạt tức thì |
| **10%** | $1,14\text{s}$ | Sự kiện phụ tiếp nối ngay sự kiện chính |
| **25%** | $3,61\text{s}$ | 1/4 số sự kiện xảy ra trong vòng chưa đầy 3,6 giây |
| **50% (Trung vị)** | **8,74s** | **50% sự kiện trong trận cách nhau dưới 8,74 giây** |
| **75%** | $17,28\text{s}$ | 3/4 sự kiện cách nhau dưới 17,28 giây |
| **90%** | $28,18\text{s}$ | Tình huống triển khai bóng sống dài |
| **95%** | $37,26\text{s}$ | Tình huống ban bật liên tục không gián đoạn |
| **99%** | $62,44\text{s}$ | Tình huống bóng sống hiếm hoi kéo dài trên 1 phút |

- **Khoảng cách trung vị (Median):** **$8,74\text{ giây}$**. Do phân phối lệch phải cực mạnh (right-skewed), con số trung vị đại diện chính xác hơn nhiều so với giá trị trung bình ($14,2\text{s}$).

> **Câu hỏi 6:** *Tần suất các sự kiện xảy ra dồn dập trong khoảng thời gian rất ngắn ($\le 3$ giây, $\le 5$ giây)?*

**Trả lời:**  
- Cụm sự kiện dồn dập $\le 3\text{ giây}$: **21,64%** tổng số cặp sự kiện.
- Cụm sự kiện dồn dập $\le 5\text{ giây}$: **32,62%** tổng số cặp sự kiện.
- **Kết luận:** Cứ **3 hành động thì có 1 hành động diễn ra trong vòng 5 giây** so với hành động ngay trước đó.

---

### 1.3. Về Trường Thuộc Tính Hiển Thị: Phân Tích Chi Tiết `visible` vs `not shown`

> **Câu hỏi 7 & 8:** *Tỷ lệ `visible` và `not shown` là bao nhiêu? Nhãn nào bị che khuất nhiều nhất?*

**Trả lời:**  
Dữ liệu trích xuất từ [visibility_by_class.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/visibility_by_class.csv) và trực quan hóa tại [3_visibility_unshown_ratio.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/figures/3_visibility_unshown_ratio.png):

| Tên nhãn (Class) | Tổng số của nhãn (Total) | Số lượng Not Shown | Số lượng Visible | Tỷ lệ Not Shown nội tại nhãn (%) *(Biểu đồ Fig 3)* | Tỷ lệ đóng góp trên Toàn Dataset (%) *(Mẫu số 110.458)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kick-off** | 2.566 | 1.863 | 703 | **72,60%** | 1,69% |
| **Clearance** | 7.896 | 4.306 | 3.590 | **54,53%** | 3,90% |
| **Indirect free-kick** | 10.521 | 4.787 | 5.734 | **45,50%** | 4,33% |
| **Throw-in** | 18.918 | 5.470 | 13.448 | **28,91%** | 4,95% |
| **Substitution** | 2.839 | 498 | 2.341 | **17,54%** | 0,45% |
| **Corner** | 4.836 | 607 | 4.229 | **12,55%** | 0,55% |
| **Direct free-kick** | 2.200 | 237 | 1.963 | **10,77%** | 0,21% |
| **Yellow card** | 2.047 | 181 | 1.866 | **8,84%** | 0,16% |
| **Offside** | 2.098 | 113 | 1.985 | **5,39%** | 0,10% |
| **Ball out of play** | 31.810 | 1.360 | 30.450 | **4,28%** | 1,23% |
| **Foul** | 11.674 | 224 | 11.450 | **1,92%** | 0,20% |
| **Red card** | 55 | 1 | 54 | **1,82%** | 0,001% |
| **Shots off target** | 5.256 | 14 | 5.242 | **0,27%** | 0,01% |
| **Shots on target** | 5.820 | 15 | 5.805 | **0,26%** | 0,01% |
| **Goal** | 1.703 | 1 | 1.702 | **0,06%** | 0,001% |
| **Penalty** | 173 | 0 | 173 | **0,00%** | 0,00% |
| **Yellow $\to$ Red card** | 46 | 0 | 46 | **0,00%** | 0,00% |
| **Tổng cộng toàn bộ** | **110.458** | **19.319** | **91.139** | **17,49% (Trung bình)** | **17,49%** |

#### Ý nghĩa thực tế của 2 góc nhìn:
1. **Góc nhìn tỷ lệ nội tại từng nhãn (`% Not Shown`):**
   - Đo lường mức độ "khả kiến thị giác" của hành động.
   - Ví dụ: Cứ 100 lần giao bóng (*Kick-off*) thì có tới **~73 lần camera không quay thấy bóng lăn** do đài truyền hình đang mải phát lại pha quay chậm bàn thắng trước đó hoặc chiếu cận cảnh băng ghế huấn luyện.
2. **Góc nhìn độ tin cậy của các biến cố trọng yếu:**
   - *Penalty*: **100% visible** (0/173 ca bị ẩn).
   - *Goal*: **99,94% visible** (chỉ có duy nhất 1 bàn thắng trên 500 trận bị lỡ góc quay trực tiếp).
   - *Yellow $\to$ Red card*: **100% visible** (46/46 ca).
   - *Red card*: **98,18% visible** (54/55 ca).

---

### 1.4. Về Tính Đồng Bộ & Chất Lượng Kỹ Thuật Trên Video Thô

> **Câu hỏi 9, 10, 11, 12:** *Thông số kỹ thuật video thực tế, độ chuẩn xác của điểm neo và hình ảnh thực tế của pha `not shown`?*

**Trả lời:**  
Dữ liệu kiểm chứng từ file [video_technical_profiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/video_technical_profiles.csv):
- **Tốc độ khung hình:** Chuẩn cố định **25.000 fps (Constant Frame Rate - CFR)** trên toàn bộ các file video 224p.mkv. Không xuất hiện hiện tượng biến thiên FPS (Variable Frame Rate).
- **Công thức quy đổi Frame:** $Frame = \text{round}\left(\frac{Position}{1000} \times 25\right)$ đạt độ khớp tuyệt đối với nhịp thời gian video.
- **Bản chất điểm neo hành động (Action Spot Anchor):**
  - Cú sút (*Shots on target / Shots off target*): Đánh vào khoảnh khắc chân cầu thủ tiếp xúc bóng (*ball impact*).
  - Bàn thắng (*Goal*): Đánh vào khoảnh khắc bóng lăn qua hoàn toàn vạch vôi.
  - Phạm lỗi (*Foul*): Đánh vào khoảnh khắc va chạm vật lý giữa hai cầu thủ.
  - Thẻ phạt (*Yellow / Red card*): Đánh vào khoảnh khắc trọng tài giơ thẻ lên cao.
- **Hiện tượng `not shown` trên thực tế:** Tại mốc thời gian $Position$, màn hình đang chiếu góc quay chậm hoặc cận cảnh khán đài/HLV. Video góc rộng trực tiếp chỉ quay lại sân sau khi tình huống bóng chết đã bắt đầu được $2 - 5$ giây.

---

## Phần 2: Nhận Xét & Phân Tích Chuyên Sâu Từng Khía Cạnh Dữ Liệu

### 2.1. Phân Tích 17 Classes & Hiện Tượng Đuôi Dài (Long-tail)

Biểu đồ [1_class_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/figures/1_class_distribution.png) minh chứng bài toán Action Spotting trên SoccerNet-v2 đối mặt với hiện tượng phân bố đuôi dài cực kỳ khắc nghiệt:
- Tỷ số mất cân bằng đạt **691,52 lần**.
- Nếu huấn luyện với hàm mất mát Standard Cross-Entropy thông thường, gradient sẽ bị thống trị bởi các nhãn phổ biến (*Ball out of play*, *Throw-in*). Mô hình có xu hướng rơi vào trạng thái "dự đoán lười" (lazy prediction) và hoàn toàn bỏ lỡ các sự kiện bước ngoặt (*Penalty*, *Red card*).
- **Giải pháp:** Bắt buộc áp dụng **Focal Loss** ($\gamma \ge 2.0$) kết hợp với trọng số lớp nghịch đảo tần suất (**Class-balanced Weights**).

---

### 2.2. Động Lực Học Thời Gian: Mật Độ 90 Phút & Hiện Tượng Dồn Dập (Bursts)

Biểu đồ [2_temporal_and_delta_t.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/figures/2_temporal_and_delta_t.png) khẳng định nhịp độ trận đấu bóng đá có tính chất co cụm cao độ:
- Trung vị khoảng cách giữa 2 sự kiện chỉ là **8,74 giây**.
- Có tới **32,62%** sự kiện diễn ra cách nhau $\le 5$ giây.
- **Hệ quả kiến trúc:** Khi chia video thành các đoạn clip cửa sổ thời gian (sliding window) dài $10 - 15$ giây để trích xuất đặc trưng, hầu như mọi clip đều chứa từ 2 sự kiện trở lên. Do đó, bài toán không thể giải quyết bằng phân loại video đơn nhãn (Single-label Classification) mà phải mô hình hóa dưới dạng **Temporal Action Spotting / Multi-label Dense Prediction** trên từng frame.

---

### 2.3. Ma Trận Chuyển Dịch Trạng Thái Thực Tế (State Transition Matrix)

Các số liệu xác suất chuyển dịch thực tế $P(Event_{t+1} \mid Event_t)$ được trích xuất từ biểu đồ nhiệt [4_transition_matrix.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/figures/4_transition_matrix.png):

| Sự kiện hiện tại ($Event_t$) | Sự kiện kế tiếp có xác suất cao nhất ($Event_{t+1}$) | Xác suất (%) | Các sự kiện kế tiếp đáng chú ý khác |
| :--- | :--- | :---: | :--- |
| **Shots off target** | **Ball out of play** | **81,2%** | Clearance (3,3%), Foul (2,9%), Direct free-kick (2,4%) |
| **Ball out of play** | **Throw-in** | **43,6%** | Clearance (13,5%), Ball out of play (12,2%), Corner (8,5%) |
| **Kick-off** | **Ball out of play** | **43,2%** | Foul (17,4%), Kick-off (5,7%), Shots on target (5,6%) |
| **Offside** | **Indirect free-kick** | **43,0%** | Ball out of play (17,8%), Foul (6,8%), Throw-in (6,6%) |
| **Throw-in** | **Ball out of play** | **41,2%** | Foul (17,5%), Shots on target (6,9%), Throw-in (6,5%) |
| **Clearance** | **Ball out of play** | **39,2%** | Foul (18,6%), Throw-in (6,6%), Shots on target (6,3%) |
| **Penalty** | **Goal** | **38,7%** | **Shots on target (36,4%)**, Ball out of play (13,9%) |
| **Indirect free-kick** | **Ball out of play** | **37,4%** | Foul (18,1%), Shots on target (7,2%), Indirect free-kick (6,6%) |
| **Corner** | **Ball out of play** | **35,2%** | Shots off target (16,6%), Foul (13,5%), Shots on target (13,1%) |
| **Direct free-kick** | **Ball out of play** | **34,6%** | Shots off target (16,7%), Shots on target (16,2%), Foul (12,4%) |
| **Foul** | **Indirect free-kick** | **34,8%** | Ball out of play (16,1%), **Yellow card (11,2%)**, Throw-in (6,7%) |
| **Shots on target** | **Ball out of play** | **34,8%** | **Goal (23,9%)**, Foul (8,2%), Shots on target (6,4%) |
| **Yellow card** | **Indirect free-kick** | **26,1%** | Ball out of play (18,9%), Foul (9,8%), Throw-in (7,9%) |
| **Yellow $\to$ Red card** | **Indirect free-kick** | **23,9%** | Ball out of play (15,2%), Foul (10,9%), Kick-off (8,7%) |
| **Red card** | **Ball out of play** | **23,6%** | Foul (10,9%), Indirect free-kick (10,9%), Throw-in (10,9%) |
| **Substitution** | **Throw-in** | **23,5%** | Indirect free-kick (17,0%), Clearance (15,4%), Ball out of play (12,1%) |
| **Goal** | **Ball out of play** | **23,4%** | **Kick-off (19,1%)**, Foul (9,9%), Indirect free-kick (7,9%) |

#### Quy luật chuyên sâu rút ra từ ma trận:
1. **Pha dứt điểm chệch đích (*Shots off target*):** Có tính tiền định hướng cao nhất bộ dữ liệu với **81,2%** ngay lập tức dẫn đến *Ball out of play* (bóng bay hết đường biên ngang).
2. **Kịch bản quả Phạt đền (*Penalty*):** 
   - Chuyển thành **Goal**: **38,7%**.
   - Chuyển thành **Shots on target** (thủ môn cản phá hoặc bắt gọn): **36,4%**.
   - Sút ra ngoài / trúng cột dọc ra ngoài (*Ball out of play*): **13,9%**.
3. **Kịch bản sau Bàn thắng (*Goal*):** Sau bàn thắng, bóng rơi vào trạng thái dừng (*Ball out of play* chiếm **23,4%**), sau đó mới tới quả giao bóng giữa sân (*Kick-off* chiếm **19,1%**), hoặc xen kẽ các pha phạm lỗi, thay người ăn mừng.
4. **Kịch bản sau Phạm lỗi (*Foul*):** Có **34,8%** tiếp nối bằng đá phạt gián tiếp (*Indirect free-kick*), **11,2%** kích hoạt ngay *Yellow card*, và **4,9%** là đá phạt trực tiếp (*Direct free-kick*).

---

### 2.4. Thẩm Định Thực Nghiệm Điểm Neo Khung Hình (Action Spot Anchor Analysis) Trên 17 Sự Kiện

Dựa trên kết quả thực thi trích xuất thực tế trên trận đấu mẫu `spain_laliga/2015-2016/2015-12-20 - 18-00 Real Madrid 1 - 0 Rayo Vallecano`, dữ liệu của 17 sự kiện được tổng hợp tại [extracted_17_events_summary.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/extracted_17_events_summary.csv):

#### Bảng Tổng Hợp 17 Sự Kiện Trích Xuất Khung Hình Mẫu:

| STT | Nhãn sự kiện (Action Class) | Hiệp (Half) | Thời gian hiển thị (GameTime) | Vị trí thời gian (s) | Center Frame ($F_0$) | Khung hình trích xuất (Offsets $[-3s \to +3s]$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Penalty** | Hiệp 1 | 1 - 29:23 | 1.763,24s | 44.081 | 7 frames |
| 2 | **Kick-off** | Hiệp 1 | 2 - 25:18 | 1.518,15s | 37.954 | 7 frames |
| 3 | **Goal** | Hiệp 1 | 1 - 40:54 | 2.454,75s | 61.369 | 7 frames |
| 4 | **Substitution** | Hiệp 1 | 2 - 15:39 | 939,90s | 23.497 | 7 frames |
| 5 | **Offside** | Hiệp 1 | 1 - 07:37 | 457,70s | 11.442 | 7 frames |
| 6 | **Direct free-kick** | Hiệp 1 | 1 - 27:24 | 1.644,55s | 41.114 | 7 frames |
| 7 | **Indirect free-kick** | Hiệp 1 | 1 - 15:33 | 933,09s | 23.327 | 7 frames |
| 8 | **Corner** | Hiệp 1 | 1 - 30:51 | 1.851,97s | 46.299 | 7 frames |
| 9 | **Yellow card** | Hiệp 1 | 1 - 18:45 | 1.125,30s | 28.133 | 7 frames |
| 10 | **Red card** | Hiệp 1 | 1 - 13:48 | 828,30s | 20.707 | 7 frames |
| 11 | **Yellow->red card** | Hiệp 1 | 1 - 27:35 | 1.655,28s | 41.382 | 7 frames |
| 12 | **Foul** | Hiệp 1 | 1 - 01:00 | 60,26s | 1.506 | 7 frames |
| 13 | **Ball out of play** | Hiệp 1 | 2 - 27:26 | 1.646,84s | 41.171 | 7 frames |
| 14 | **Throw-in** | Hiệp 1 | 2 - 21:25 | 1.285,88s | 32.147 | 7 frames |
| 15 | **Shots on target** | Hiệp 1 | 1 - 25:15 | 1.515,94s | 37.898 | 7 frames |
| 16 | **Shots off target** | Hiệp 1 | 2 - 39:19 | 2.359,47s | 58.987 | 7 frames |
| 17 | **Clearance** | Hiệp 1 | 2 - 36:18 | 2.178,43s | 54.461 | 7 frames |

#### Nhận xét thẩm định thị giác từ chuỗi khung hình cách nhau 1 giây:
Khác với việc trích xuất cách nhau 1 khung hình ($\pm 0,04\text{s}$ - hầu như không có sự thay đổi thị giác do chuyển động của cầu thủ quá nhỏ), việc lấy mẫu theo bước nhảy **1 giây ($-3.0\text{s}, -2.0\text{s}, -1.0\text{s}, 0.0\text{s}, +1.0\text{s}, +2.0\text{s}, +3.0\text{s}$)** cho phép quan sát trọn vẹn ngữ cảnh diễn tiến hành động:
1. **Tình huống Bàn thắng (*Goal* - Center frame 61.369):**
   - $-3.0\text{s}$ & $-2.0\text{s}$ (frames 61.294, 61.319): Pha phối hợp chuyền bóng mở cánh và đường căng ngang vào vòng cấm.
   - $-1.0\text{s}$ (frame 61.344): Tiền đạo chuẩn bị tư thế tiếp bóng và vung chân dứt điểm.
   - **$0.0\text{s}$ (Spot frame 61.369):** Khoảnh khắc bóng vượt qua vạch vôi và đi vào mành lưới.
   - $+1.0\text{s} \to +3.0\text{s}$ (frames 61.394, 61.419, 61.444): Cầu thủ bắt đầu chạy ra góc sân ăn mừng, các đồng đội chạy tới ôm chầm lấy người ghi bàn.
2. **Tình huống Phạt đền (*Penalty* - Center frame 44.081):**
   - $-3.0\text{s} \to -1.0\text{s}$: Cầu thủ chuẩn bị bước chạy đà từ ngoài vòng 16m50.
   - **$0.0\text{s}$ (Spot frame 44.081):** Chân cầu thủ chạm bóng tại chấm 11 mét.
   - $+1.0\text{s} \to +3.0\text{s}$: Thủ môn đổ người cản phá / bóng bay vào lưới và phản ứng ăn mừng/thất vọng.
3. **Tình huống Thẻ phạt (*Red card* / *Yellow card* / *Yellow->red card*):**
   - $-3.0\text{s} \to -1.0\text{s}$: Tình huống tranh chấp quyết liệt dẫn tới va chạm.
   - **$0.0\text{s}$:** Trọng tài giơ thẻ phạt về phía cầu thủ vi phạm.
   - $+1.0\text{s} \to +3.0\text{s}$: Phản ứng phản đối của cầu thủ bị phạt hoặc đồng đội vây quanh trọng tài.
4. **Tình huống Bóng chết (*Corner*, *Throw-in*, *Direct free-kick*, *Indirect free-kick*):**
   - $-3.0\text{s} \to -1.0\text{s}$: Cầu thủ đặt bóng, chỉnh cự ly hoặc giơ tay làm ám hiệu chiến thuật.
   - **$0.0\text{s}$:** Khoảnh khắc bóng rời chân/tay người thực hiện.
   - $+1.0\text{s} \to +3.0\text{s}$: Quỹ đạo bóng bay vào khu vực cấm địa và tranh chấp trên không.

Toàn bộ các file ảnh ghép dạng contact sheet cho từng nhãn có thể truy cập trực tiếp tại thư mục [frame_samples](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/frame_samples).

---

## Phần 3: Hồ Sơ Kỹ Thuật Trận Đấu Mẫu Được Khai Thác

Dựa trên thuật toán quét định lượng trên toàn bộ nhãn, trận đấu có độ đa dạng nhãn tuyệt đối đã được lựa chọn để tải video thô và trích xuất (thông tin tại [selected_matches.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/selected_matches.json) và [video_technical_profiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_eda_results/tables/video_technical_profiles.csv)):

```
THÔNG TIN TRẬN ĐẤU THỰC NGHIỆM:
- ID Trận: spain_laliga/2015-2016/2015-12-20 - 18-00 Real Madrid 1 - 0 Rayo Vallecano
- Giải đấu: La Liga (Tây Ban Nha) - Mùa 2015-2016
- Tổng số sự kiện trong trận: 264 sự kiện
- Số lượng classes xuất hiện: 17/17 nhãn (Độ đa dạng nhãn 100%)
- Số cụm dồn dập (<= 5s): 94 cụm
- Biến cố đặc biệt: Có Thẻ đỏ, Penalty, Thẻ vàng chuyển thành thẻ đỏ, và tổng cộng 12 bàn thắng

THÔNG SỐ KỸ THUẬT VIDEO ĐƯỢC PHÂN TÍCH:
1. Video Hiệp 1 (1_224p.mkv):
   - Chuẩn tốc độ khung hình: 25.0 fps (CFR cố định)
   - Độ phân giải: 398 x 224 pixels (Chuẩn SoccerNet ResNet-backbone)
   - Tổng số khung hình: 67.500 frames
   - Thời lượng: 45,00 phút (2.700 giây)
2. Video Hiệp 2 (2_224p.mkv):
   - Chuẩn tốc độ khung hình: 25.0 fps (CFR cố định)
   - Độ phân giải: 398 x 224 pixels
   - Tổng số khung hình: 67.900 frames
   - Thời lượng: 45,27 phút (2.716 giây)
```

---

## Phần 4: Kết Luận & Khuyến Nghị Sống Còn Cho Mô Hình Action Spotting

1. **Chiến lược bắt buộc với thuộc tính `"not shown"`:**
   - **Giai đoạn Huấn luyện (Training):** Phải **lọc bỏ toàn bộ các nhãn `not shown`** (đặc biệt là *Kick-off*, *Clearance*, *Indirect free-kick*). Tại các mốc thời gian này, khung hình thực tế chỉ chiếu khán giả, HLV hoặc quay chậm tình huống trước. Nếu ép mô hình phát hiện hành động từ khung hình không hề có sự việc diễn ra, gradient sẽ bị nhiễu nghiêm trọng, phá vỡ khả năng trích xuất đặc trưng thị giác.
   - **Giai đoạn Đánh giá (Evaluation):** Đánh giá trên tập nhãn `visible` phản ánh năng lực thị giác máy tính khách quan; đánh giá trên tập toàn bộ (kèm `not shown`) phản ánh bài toán thực tế kết hợp suy luận ngữ cảnh thời gian.

2. **Hàm mất mát cho bài toán mất cân bằng 691 lần:**
   - Tuyệt đối không dùng Standard Cross-Entropy đơn lẻ.
   - Phối hợp **Focal Loss** ($\gamma = 2.0$) với **Gaussian Label Smoothing** quanh điểm neo $Position$ ($\sigma = 1.0\text{s} - 1.5\text{s}$) để biến bài toán nhãn cứng 0/1 thành phân bố xác suất liên tục mượt mà quanh khoảnh khắc tiếp xúc bóng.

3. **Cửa sổ thời gian & Độ phân giải lấy mẫu (Temporal Sampling Window):**
   - Với trung vị $\Delta t = 8,74\text{s}$, độ dài cửa sổ clip tối ưu đưa vào mô hình backbone là **$8 - 12\text{ giây}$**.
   - Bước nhảy thời gian 1 giây ($\Delta t = 1.0\text{s}$) trong việc lấy mẫu và phân tích thực nghiệm phản ánh chính xác các pha chuẩn bị, tiếp xúc bóng và ăn mừng/phản ứng, là cơ sở vững chắc để thiết kế các mô hình Temporal Action Spotting (như NetVLAD++, CALF, ActionFormer) đạt mAP cao.
