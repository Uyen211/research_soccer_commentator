# PROBLEM FORMULATION: MODULE TRÍCH XUẤT SỰ KIỆN (EVENT EXTRACTOR)
## Bản Định Hình Bài Toán Trừu Tượng — Chuyển Giao Từ Problem Analysis Sang Không Gian Giải Pháp

> **Vị trí trong dây chuyền tư duy:**  
> Tài liệu này **KHÔNG** phải Problem Analysis (đã hoàn thành trong [7 báo cáo EDA](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/)) và cũng **KHÔNG** phải Method Selection (chọn kiến trúc/thuật toán cụ thể).  
> Đây là **bước trung gian bắt buộc (Problem Formulation)**: Chuyển đổi các sự thật khách quan đã phát hiện thành **cấu trúc bài toán trừu tượng, các giả định, các ràng buộc toán học và tiêu chí đánh giá** — đủ cụ thể để suy luận ra các lớp giải pháp khả thi, nhưng chưa khóa chặt vào bất kỳ kiến trúc nào.

---

## 📌 PHẦN 1: MỤC TIÊU CỦA MODULE (GOAL)

### 1.1. Phát biểu Mục tiêu

> **Mục tiêu:** Cho một luồng video trận đấu bóng đá phát sóng truyền hình, module Event Extractor phải **phát hiện và định vị chính xác trên trục thời gian các sự kiện then chốt đang diễn ra trên sân**, đồng thời **gán đúng loại sự kiện** cho từng phát hiện.

* **Đầu vào ($\mathcal{X}$):** Dòng video liên tục $V = \{f_1, f_2, \dots, f_T\}$ với $T$ khung hình, tốc độ chuẩn $25$ FPS, độ phân giải $398 \times 224$ pixel (hoặc $1280 \times 720$).
* **Đầu ra ($\mathcal{Y}$):** Tập các bộ ba $\{(t_k, c_k, s_k)\}_{k=1}^{K}$ trong đó:
  * $t_k$ là mốc thời gian (timestamp) xác định vị trí sự kiện trên trục thời gian.
  * $c_k \in \{1, 2, \dots, 17\}$ là nhãn loại sự kiện.
  * $s_k \in [0, 1]$ là điểm tin cậy (confidence score).

### 1.2. Ý Nghĩa Trong Hệ Thống SoccerCommentator

Module Event Extractor đóng vai trò **"đôi mắt" của toàn bộ hệ thống**. Nếu module này bỏ sót một bàn thắng hoặc phát hiện sai, module sinh bình luận phía sau sẽ:
* **Im lặng khi cần nói** (bỏ sót bàn thắng → mất hoàn toàn trải nghiệm).
* **Nói sai sự thật** (gọi sút trượt thành bàn thắng → ảo giác).
* **Nói ở thời điểm sai** (phát hiện trễ → bình luận lệch nhịp so với hình ảnh).

---

## 📌 PHẦN 2: TRẠNG THÁI HIỆN TẠI — CÁC SỰ THẬT ĐÃ BIẾT (CURRENT STATE)

Toàn bộ phần này được rút trực tiếp từ bằng chứng thực nghiệm trong 7 báo cáo EDA đã hoàn thành:

### 2.1. Sự thật về Bản chất Thị giác của Dữ liệu

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với bài toán |
| :--- | :--- | :--- |
| **Quả bóng chỉ chiếm $\approx 0.04\%$ diện tích khung hình** ($12 \times 14$ px trên $398 \times 224$) | [Part 3: Spatial & Scale](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part3_spatial_and_scale_analysis.md) §3.1 | Không thể xây dựng hệ thống nhận diện sự kiện dựa vào **theo dõi quả bóng** (ball tracking) ở độ phân giải này. Quả bóng tiêu biến hoàn toàn qua các tầng CNN sâu ($13\text{px} \xrightarrow{\div 32} 0.43\text{ cell}$). |
| **Nền sân cỏ chiếm $> 62\%$ diện tích ảnh** | Part 3, §3.1 | Năng lượng pixel của nền cỏ + khán đài áp đảo tín hiệu hành động. Cosine Similarity giữa gần như mọi cặp lớp đều $> 0.92$ → Không gian biểu diễn bị **sụp đổ (Representation Collapse)** nếu chỉ dựa vào đặc trưng tĩnh từ 1 frame. |
| **Resize $398 \times 224 \to 224 \times 224$ nén ngang $43.7\%$, làm méo góc sút và tư thế cầu thủ** | Part 3, §3.2-Ô2 | Biến dạng hình học quang học phá hủy tương quan vật lý giữa góc vung chân và hướng bóng bay. |
| **Random Crop cắt mất khung thành và thủ môn**, phá hủy ngữ nghĩa nhãn `Shots on target` | Part 3, §3.3 VĐ3.1 | Nhãn Action Spotting **gắn hữu cơ với bối cảnh toàn sân (Global Context)**. Bất kỳ phép tăng cường dữ liệu nào cắt xén không gian sẽ triệt tiêu bản chất nhãn. |

### 2.2. Sự thật về Phân phối Nhãn và Cấu trúc Thời gian

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với bài toán |
| :--- | :--- | :--- |
| **Mất cân bằng lớp cực đoan: $IR = 691.52\times$** (4 nhãn đầu chiếm $66\%$; 3 nhãn thẻ đỏ/phạt đền chỉ chiếm $0.25\%$) | [Part 1-2: Distribution](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.1, §2.3 HT2.1 | Một hàm mất mát trung bình thông thường sẽ rơi vào **cái bẫy thiên vị đa số (Trivial Solution)**: chỉ đoán `Ball out of play` đã đạt $>85\%$ Accuracy. Recall các lớp hiếm (`Goal`, `Penalty`, `Red card`) bị kéo sập về 0. |
| **$87.73\%$ thời lượng trận đấu là Background** (tỷ lệ $7.15:1$) | Part 1-2, §2.2 | Đại đa số các "mẫu" mô hình nhìn thấy là **không có sự kiện**. Trong đó, Background Động (bóng lăn qua lại giữa sân tốc độ cao) là **Hard Negatives** gây False Positive dày đặc. |
| **$25\%$ sự kiện cách nhau $\le 3.61\text{s}$, $10\%$ cách nhau $\le 1.14\text{s}$** (chuỗi nhân quả dồn dập) | Part 1-2, §2.3 HT2.3; [Part 5: Temporal](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.5 | Giả định mỗi cửa sổ thời gian chỉ chứa đúng 1 sự kiện (Single-label) **bị sụp đổ hoàn toàn**. Bài toán bắt buộc phải mô hình hóa **đa nhãn trên trục thời gian (Temporal Multi-label)**. |
| **Sự kiện bóng đá tuân theo chuỗi nhân quả Markov chặt chẽ** (`Shots off target` $\xrightarrow{81.3\%}$ `Ball out of play`; `Foul` $\xrightarrow{35\%}$ `Indirect free-kick`) | [Part 4: Variance](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.5 | Sự kiện **không phải là biến ngẫu nhiên độc lập (Non-I.I.D)**. Xử lý từng clip cô lập mà không liên kết trạng thái trước/sau là tự tước bỏ **nguồn tri thức tiên nghiệm mạnh nhất**. |

### 2.3. Sự thật về Điểm neo, Jitter, và Che khuất

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với bài toán |
| :--- | :--- | :--- |
| **Điểm neo chia thành 4 nhóm bản chất vật lý** (Va chạm cơ học: $\pm 40\text{ms}$; Hành vi thủ tục thẻ phạt: kéo dài $1-3\text{s}$, $\sigma \approx \pm 200-400\text{ms}$) | [Part 6: Spot Anchor](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part6_spot_anchor_and_jitter_analysis.md) §6.1, §6.2 | Nhãn cứng One-hot (Dirac Delta) trên 1 frame sẽ **trừng phạt oan** dự đoán lệch 1 frame ($40\text{ms}$) — khoảng lệch hoàn toàn nằm trong sai số tự nhiên của con người. Bài toán đòi hỏi nhãn mục tiêu phải **mềm hóa trên vùng lân cận thời gian**. |
| **Mâu thuẫn giữa hàm huấn luyện và thước đo đánh giá**: Benchmark dung sai $\pm 1\text{s}$ ($\pm 25$ frames), nhưng nhãn huấn luyện ép chính xác 1 frame | Part 6, §6.4 HH2 | Cần **thiết kế nhãn mục tiêu mềm** sao cho phù hợp hơn với dung sai đánh giá thực tế. |
| **$17.81\%$ sự kiện bị `not shown`** (Kick-off: $72.6\%$, Clearance: $54.5\%$, Indirect free-kick: $45.5\%$) | [Part 7: Unshown](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part7_unshown_and_visual_blindness_analysis.md) §7.1, §7.2 | Khung hình `not shown` chỉ chứa cận cảnh HLV, ăn mừng, replay — **hoàn toàn không có thông tin pixel về sự kiện**. Ép mô hình thị giác học từ pixel khi không có tín hiệu là **nhiễm độc nhãn (Toxic Label Noise)**, gây tương quan giả và gradient tự triệt tiêu. |

### 2.4. Sự thật về Nhập nhằng giữa các Lớp Sự kiện

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với bài toán |
| :--- | :--- | :--- |
| **Cosine Similarity giữa `Shots on target` và `Shots off target` đạt $0.992$** | [Part 4: Variance](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.3 | Giai đoạn Onset (vung chân sút) giống nhau $100\%$. Phân biệt chỉ phụ thuộc vào quỹ đạo bóng $1-3\text{s}$ sau — tức **kết quả trễ (Temporal Latency)**. |
| **Biến thiên nội lớp cực đại ở `Substitution` ($0.418$) và `Clearance` ($0.415$)** do đạo diễn truyền hình chuyển góc máy | Part 4, §4.2 | Các lớp này tồn tại như **phân phối đa mode (Multi-modal)** — không thể đại diện bằng 1 vector prototype. |
| **`Offside` là lỗi quy tắc hình học trừu tượng**, không phải hành vi vật lý | [Ambiguity analysis](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) §3 | Nhận diện việt vị thuần túy từ pixel là **bất khả thi** nếu không có cơ chế nhìn ngược thời gian về thời điểm chuyền bóng (Bi-directional temporal context $> 5\text{s}$). |

---

## 📌 PHẦN 3: CÁC GIẢ ĐỊNH (ASSUMPTIONS)

Dựa trên Problem Analysis, chúng ta xác lập các giả định then chốt để định hình bài toán:

### Giả định A1: Vùng đệm 5 phút (5-Minute Broadcast Buffer)

> *[Nguồn: [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md), §II]*

Hệ thống nhận video **trước** người xem 5 phút. Tại $t = -5$ phút, hệ thống nhận tín hiệu từ phút $0$; đến $t = 0$, người xem mới bắt đầu thấy phút $0$.

**Hệ quả đối với Event Extractor:**
* Module **không bị ép "mù tương lai" (zero lookahead)**. Sau khi phát hiện pha bóng, có thể quan sát tiếp $1-3\text{s}$ sau đó trước khi chốt nhãn.
* Cho phép phân biệt `Shots on target` vs `Shots off target` vs `Goal` bằng cách nhìn thêm **kết quả quỹ đạo bóng**.
* **CẢNH BÁO:** Giả định này **không** cho phép mô hình chạy chậm hơn $1.0\times$ thời gian thực.

### Giả định A2: Tín hiệu nhận diện sự kiện chủ yếu nằm trong chuyển động cụm cầu thủ và bối cảnh đường biên, KHÔNG phải từ theo dõi quả bóng

> *[Nguồn: Part 3 §3.3 VĐ3.2 — quả bóng tiêu biến qua CNN sâu; Part 4 §4.3 — nền cỏ nuốt chửng tín hiệu]*

Ở độ phân giải $224\text{p}$, quả bóng ($12 \times 14$ px) bị hòa tan vào nền cỏ ($62\%$) sau $4$ lần downsample. Thông tin nhận diện sự kiện thực chất đến từ:
* **Tư thế và chuyển động tập thể** của cụm cầu thủ (bao gồm phản ứng ngã, ăn mừng, vây quanh trọng tài).
* **Bố cục cấu trúc sân** (vạch vôi, khung thành, cột cờ phạt góc, vòng tròn giữa sân).
* **Biến thiên temporal** (thay đổi chuyển động giữa các frame liên tiếp).

### Giả định A3: Video nguồn luôn ở chuẩn CFR 25 FPS

> *[Nguồn: Part 1-2 §1.2 — 100% video khảo sát đều 25.000 FPS cố định, không drop frame]*

Quan hệ $\text{Index} = \lfloor Position / 1000 \times 25 + 0.5 \rfloor$ là song ánh tuyến tính.

### Giả định A4: Các mẫu `not shown` phải được tách biệt khỏi không gian thị giác

> *[Nguồn: Part 7 §7.3 HH1, HH2 — nhiễm độc nhãn và gradient tự triệt tiêu]*

$17.81\%$ nhãn bị che khuất chứa **zero information content** ở tầng pixel. Nhận diện chúng **không phải bài toán trích xuất thị giác trực tiếp** mà là bài toán suy luận ngữ cảnh thời gian chết và thủ tục chuyển giao trận đấu. Hệ thống kiên quyết **không sử dụng âm thanh do tạp âm phát sóng truyền hình hỗn loạn**, và Module Event Extractor **chỉ chịu trách nhiệm nhận diện các sự kiện `visible`**.

---

## 📌 PHẦN 4: CÁC RÀNG BUỘC (CONSTRAINTS)

### C1: Ràng buộc Tốc độ Xử lý — Duy trì Vùng đệm

> *[Nguồn: [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md), §II.3 và §IV.1]*

$$\text{Throughput}_{inference} \ge 25 \text{ FPS (real-time)}$$

Nếu tốc độ suy luận tụt dưới $25$ FPS, vùng đệm 5 phút sẽ bị cạn kiệt dần (buffer underrun) và hệ thống sụp đổ dây chuyền trong suốt 90+ phút trận đấu.

**Hệ quả trừu tượng:** Mô hình phải đủ nhẹ để xử lý $\ge 25$ frames/giây trên 1 GPU thương mại. Bất kỳ kiến trúc nào tốn hơn $40\text{ms}$ mỗi frame đều bị loại trừ.

### C2: Ràng buộc Tài nguyên — 1 GPU Thương mại

> *[Nguồn: [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md), §IV.3]*

Toàn bộ pipeline (Event Extraction + Commentary Generation + TTS) chia sẻ 1 GPU. Module Event Extractor **chỉ được sử dụng một phần** ngân sách tính toán.

### C3: Ràng buộc Đầu ra Đa nhãn Thời gian

> *[Bắt nguồn từ sự thật: $25\%$ sự kiện cách nhau $\le 3.61\text{s}$, $1\%$ trùng tại cùng 1 tích tắc — Part 1-2 §2.3 HT2.3, Part 5 §5.5]*

Bài toán **KHÔNG** phải phân loại đơn nhãn (Single-label Classification) trên mỗi cửa sổ clip. Nhiều sự kiện có thể xảy ra đồng thời hoặc gần đồng thời:
* `Shots on target` và `Goal` cách nhau $0.48\text{s}$ (12 frames).
* `Foul` và `Yellow card` cách nhau $1.15\text{s}$.

**Hệ quả trừu tượng:** Mô hình phải sinh ra **nhiều dự đoán độc lập trên các kênh nhãn riêng biệt** tại mỗi thời điểm, thay vì chọn 1 nhãn duy nhất qua Softmax loại trừ lẫn nhau.

### C4: Ràng buộc Nhãn Mục tiêu Mềm

> *[Bắt nguồn từ sự thật: Jitter $\pm 40\text{ms}$ đến $\pm 400\text{ms}$; nhãn cứng 1 frame phạt loss tăng vọt $> 3.9$ khi dự đoán lệch 1 frame — Part 6 §6.3, §6.4 HH1]*

Nhãn huấn luyện **KHÔNG** được biểu diễn dưới dạng Dirac Delta trên 1 frame duy nhất. Nhãn phải được **làm mềm (smoothing)** trên vùng lân cận thời gian tỷ lệ với bản chất vật lý của từng nhóm sự kiện:
* Nhóm va chạm cơ học (`Shot`, `Penalty`, `Corner`...): Vùng mềm hẹp ($\sigma \approx 1-3$ frames).
* Nhóm thủ tục (`Cards`, `Substitution`): Vùng mềm rộng ($\sigma \approx 5-10$ frames).

### C5: Ràng buộc Bảo toàn Bối cảnh Không gian Toàn cục

> *[Bắt nguồn từ sự thật: Random Crop phá hủy ngữ nghĩa nhãn — Part 3 §3.3 VĐ3.1]*

Bài toán Action Spotting đòi hỏi **toàn bộ bối cảnh không gian (khung thành, đường biên, cột cờ góc)** phải được bảo toàn. Bất kỳ phép biến đổi đầu vào nào cắt xén hoặc biến dạng nghiêm trọng bố cục sân đều vi phạm bản chất ngữ nghĩa của nhãn.

### C6: Ràng buộc Tần số Lấy mẫu Tối thiểu

> *[Bắt nguồn từ sự thật: Ở $\le 6.25$ FPS, quả bóng đứt gãy quỹ đạo hoàn toàn (Zero Overlap, $11.27\text{px}$ displacement) — Part 5 §5.1]*

Tần số lấy mẫu khung hình phải **đủ cao** để duy trì tính liên tục chuyển động. Nếu hạ tần quá mức, chuyển động biến thành "nhảy cóc" và mô-đun dịch chuyển thời gian mất hoàn toàn tín hiệu vận tốc.

---

## 📌 PHẦN 5: TIÊU CHÍ THÀNH CÔNG (SUCCESS CRITERIA)

### 5.1. Tiêu chí Đo lường Chính

Theo chuẩn Benchmark SoccerNet-v2 Action Spotting:

$$\text{Average-mAP} = \frac{1}{5} \sum_{\Delta \in \{1,2,3,4,5\}} mAP@\Delta$$

Trong đó một dự đoán $(t_k, c_k)$ là True Positive nếu $|t_k - t_{spot}| \le \Delta$ (tính bằng giây).

### 5.2. Các Đánh đổi Cần Nhận thức (Trade-offs)

1. **Recall lớp hiếm vs Precision tổng thể:**  
   * Đẩy Recall `Goal`, `Penalty`, `Red card` lên cao dễ khiến False Positive tăng trên `Shots on/off target`, `Foul`.
   * Tuy nhiên, trong ngữ cảnh bình luận bóng đá: **bỏ sót một bàn thắng nghiêm trọng hơn nhiều so với gọi nhầm một pha sút trúng đích là bàn thắng** (vì module sinh bình luận phía sau vẫn có thể sửa lại qua cơ chế Lookahead xác thực).

2. **Kích thước cửa sổ thời gian:**
   * Cửa sổ ngắn ($4\text{s}$): Nhanh, nhẹ nhưng bỏ sót giai đoạn chuẩn bị của Corner ($-10\text{s}$) và giai đoạn ăn mừng của Goal ($+15\text{s}$).
   * Cửa sổ dài ($12-15\text{s}$): Bao phủ được nhưng chứa đồng thời nhiều sự kiện ($> 25\%$ cửa sổ sẽ chứa $\ge 2$ sự kiện) và tốn tài nguyên tính toán.
   * **Đánh đổi cốt lõi:** Phạm vi temporal context vs Chi phí tính toán vs Xung đột đa nhãn.

3. **Tốc độ suy luận vs Khả năng biểu diễn temporal:**
   * Kiến trúc trích xuất đặc trưng 2D nhẹ + mô-đun temporal đơn giản → Nhanh nhưng hạn chế nhận thức thời gian.
   * Kiến trúc 3D CNN hoặc Video Transformer nặng → Mạnh nhưng dễ vi phạm C1 ($\ge 25$ FPS).

---

## 📌 PHẦN 6: KHÔNG GIAN QUYẾT ĐỊNH — CÁC VẤN ĐỀ TRỪU TƯỢNG CẦN GIẢI QUYẾT (DECISION SPACE)

---

### 6.0. MẠNG LƯỚI TƯƠNG HỖ VÀ GIAO THOA CỦA CÁC VẤN ĐỀ TRONG DỮ LIỆU (PROBLEM INTERCONNECTEDNESS WEB)

Các vấn đề được phát hiện qua 7 phần EDA và tài liệu [ambiguity.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) **hoàn toàn không tồn tại độc lập**. Chúng tương tác, kích hoạt và khuếch đại lẫn nhau tạo thành một mạng lưới cạm bẫy phức tạp:

```mermaid
graph TD
    subgraph S1["Nhóm Thị Giác & Biểu Diễn (Spatial & Visual)"]
        P1["Bóng Siêu Nhỏ (<0.04%) & Mờ Nhòe"]
        P2["Thảm Cỏ Xanh Áp Đảo (>62%) & Bố Cục Sân"]
        P3["Độ Phân Giải Thấp 224p"]
        RC["SỤP ĐỔ BIỂU DIỄN<br/>(Cosine Sim 0.92 - 0.99)"]
        P1 --> RC
        P2 --> RC
        P3 --> RC
    end

    subgraph S2["Nhóm Động Học & Ranh Giới (Kinetic & Boundary)"]
        KA["Động Học Sút Đồng Nhất<br/>(Shots on/off vs Goal)"]
        SB["Ranh Giới Vạch Sân 16m50 & 5m50"]
        TO["Hướng Tấn Công Đội Bóng<br/>(Clearance vs Shot off)"]
    end

    subgraph S3["Nhóm Đạo Diễn & Che Khuất (Production & Blindness)"]
        BC["Đạo Diễn Cắt Cảnh / Replay / Zoom"]
        NS["Mù Thị Giác (not shown 17.81%)<br/>Kick-off 72.6%, Clearance 54.5%"]
        IV["Biến Thiên Nội Lớp Đa Hình Thái<br/>(Substitution, Cards)"]
        BC --> NS
        BC --> IV
    end

    subgraph S4["Nhóm Thời Gian & Tối Ưu (Temporal & Optimization)"]
        IM["Mất Cân Bằng Cực Đại (691:1)<br/>Background Áp Đảo (87.7%)"]
        JT["Độ Rung Gán Nhãn (±40ms - ±400ms)<br/>& 4 Nhóm Bản Chất Vật Lý"]
        HD["Hàm Phạt Dirac Cứng<br/>(Loss bùng nổ khi lệch 1 frame)"]
        EB["Chùm Sự Kiện Dồn Dập (25% ≤ 3.6s)<br/>& Chuỗi Nhân Quả Markov"]
        NMS_D["Thế Lưỡng Nan NMS<br/>(Lọc trùng vs Xóa nhầm chuỗi)"]
        EB --> NMS_D
    end

    %% Giao thoa liên nhóm
    RC --> KA
    P3 --> SB
    KA --> NMS_D
    SB --> KA
    IM --> HD
    JT --> HD
    HD -.->|"Triệt tiêu gradient lớp hiếm"| IM
    NS -.->|"Nhiễm độc dữ liệu thị giác"| RC
    BC -.->|"Tạo xung động temporal giả"| EB
```

#### Ma trận cơ chế tác động chéo giữa các vấn đề thực nghiệm:

| Mắt Xích Giao Thoa | Cơ Chế Tác Động Tương Hỗ (Cross-Impact Mechanism) | Hậu Quả Thực Tế Đối Với Hệ Thống |
| :--- | :--- | :--- |
| **[Nền cỏ $>62\%$ + Video 224p] $\times$ [Bóng $<0.04\%$] $\times$ [Động học sút đồng nhất]** | Năng lượng điểm ảnh của nền cỏ đè bẹp hoàn toàn quả bóng ($12\text{px}$) và tư thế vung chân ($<1.5\%$). Tại $t_0$, động tác sút thành bàn, sút trúng đích và sút ra ngoài giống hệt nhau. | Mạng nơ-ron không gian rơi vào **sụp đổ biểu diễn (Cosine Sim $>0.98$)**, hoàn toàn đoán mò ngẫu nhiên giữa 3 nhãn dứt điểm nếu thiếu thông tin tương lai. |
| **[Độ phân giải 224p] $\times$ [Ranh giới không gian] $\times$ [Độ trễ mốc gán nhãn]** | Vạch 16m50 bị răng cưa/mờ nhòe. Cú ngã phạm lỗi trong hay ngoài vòng cấm chỉ cách nhau $5\text{cm}$ thực tế. Điểm neo của `Penalty` lại gán ở cú sút đền ($1-2$ phút sau), còn `Foul` gán ở lúc va chạm. | Mô hình temporal kích hoạt nhầm nhãn `Foul` ngay lúc ngã trong cấm địa, và bỏ sót nhãn `Penalty` vì không liên kết được khoảng cách $60\text{s}$ chờ đợi. |
| **[Mất cân bằng $691:1$] $\times$ [Background $87.7\%$] $\times$ [Jitter gán nhãn] $\times$ [Loss Dirac]** | Con người gán nhãn lệch $1-2$ frame. Nếu dùng hàm phạt Dirac cứng trên 1 frame, một dự đoán đúng sự kiện nhưng lệch $40\text{ms}$ bị phạt loss $>3.9$. Trong khi đó, hàng triệu frame Background dễ kéo gradient về $0$. | Gradient từ nhãn hiếm (`Goal`, `Penalty`, `Red card`) bị triệt tiêu hoàn toàn. Mô hình suy biến thành bộ dự đoán chỉ đoán Background hoặc `Ball out of play`. |
| **[Chùm biến cố dồn dập $25\% \le 3.6\text{s}$] $\times$ [Hành vi kéo dài $15\text{s}$] $\times$ [Thế lưỡng nan NMS]** | `Shots on target` $\to$ `Goal` diễn ra trong $0.48\text{s}$; `Foul` $\to$ `Yellow card` trong $1.15\text{s}$. Nhưng pha ăn mừng hay tranh cãi lại kéo dài dải kích hoạt $10-15\text{s}$. | NMS bán kính lớn ($>2\text{s}$) xóa sổ sự kiện thứ hai trong chuỗi nhân quả. NMS bán kính nhỏ ($<1\text{s}$) sinh ra hàng loạt dự đoán trùng lặp trên một pha bóng duy nhất. |
| **[Đạo diễn cắt cảnh / Replay] $\times$ [Mù thị giác `not shown` $17.81\%$] $\times$ [Năng lượng chuyển động]** | $72.6\%$ `Kick-off`, $54.5\%$ `Clearance` bị che khuất. Camera đang quay cận cảnh mặt HLV, cầu thủ ăn mừng hoặc chiếu pha quay chậm (Replay). Cắt cảnh làm sai phân khung hình nhảy vọt tạo đỉnh giả. | Ép mô hình thị giác học nhãn `Kick-off` trên khuôn mặt HLV sẽ làm **nhiễm độc dữ liệu**, khiến mô hình phát hiện giả `Kick-off` mỗi khi thấy HLV cười; đồng thời Replay bị nhận diện thành sự kiện mới. |

---

### 6.1. HỆ THỐNG 8 VẤN ĐỀ TRỪU TƯỢNG CỐT LÕI (PRINCIPLED PROBLEM FORMULATION)

Tuân thủ nghiêm ngặt nguyên tắc **Problem Formulation** (không áp đặt kiến trúc Tầng 3, làm rõ đơn vị quan sát, gắn kết Spatiotemporal và tư duy bản chất từng vấn đề), không gian quyết định của bài toán Event Extractor hội tụ thành **8 vấn đề trừu tượng cốt lõi**:

---

#### 🎯 Vấn đề FE1: Đơn vị quan sát cơ bản & Bản chất ánh xạ toán học (Observation Granularity & Mapping Paradigm)

* **1. Hiện tượng thực tế & Bối cảnh bài toán:**  
  * Đầu vào là dòng video liên tục $V \in \mathbb{R}^{T \times H \times W \times 3}$ ở chuẩn CFR 25 FPS. Đầu ra là tập các biến cố điểm rời rạc trên trục thời gian $\mathcal{E} = \{(t_k, c_k, s_k)\}$.
  * Trong bối cảnh bài toán thực tế là **Finetuning trên một tập dữ liệu chọn lọc (subset)**, các con số thống kê vĩ mô ($25\%$ chùm sự kiện, $1\%$ trùng) có thể thay đổi. Tuy nhiên, bản chất vật lý của bóng đá là **các biến cố độc lập hoặc có liên hệ nhân quả có thể đồng xuất hiện trên cùng trục thời gian** (ví dụ: một cú sút bị đẩy ra và cầu thủ khác băng vào đệm bóng, hoặc va chạm phạm lỗi và trọng tài rút thẻ).
* **2. Tư duy bản chất toán học:**  
  Bài toán cần xác lập: **Đơn vị trừu tượng của đầu vào (Input Entity) và cấu trúc hàm ánh xạ sang đầu ra là gì?**  
  Bất kể chọn đơn vị quan sát nào, phân phối xác suất đầu ra $\mathcal{P}(C \mid V)$ **KHÔNG THỂ là phân phối Categorical (Softmax loại trừ lẫn nhau)**, mà bắt buộc phải có cấu trúc **Đa nhãn (Multi-Label Bernoulli Channels)** để cho phép nhiều kênh nhãn độc lập được kích hoạt đồng thời.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 1A: Dense Per-Frame Point Spotting ($I_t \mapsto \mathbf{p}_t \in [0, 1]^C$):**
    * *Đặc trưng:* Xem mỗi frame $t$ là một điểm đánh giá mật độ xác suất độc lập.
    * *Ưu điểm:* Độ phân giải thời gian tối đa ($40\text{ms}$), hỗ trợ tự nhiên nhãn mục tiêu làm mềm liên tục (Gaussian smoothing).
    * *Thách thức:* Phải đối mặt với tỷ lệ Background áp đảo trên từng frame ($>85\%$), phụ thuộc nhiều vào bước hậu xử lý dò đỉnh và NMS.
  * **Paradigm 1B: Temporal Window / Snippet-based Detection ($V_{[t-W, t+W]} \mapsto \{\text{events}\}$):**
    * *Đặc trưng:* Cắt video thành các cửa sổ clip thời gian ngắn (ví dụ: $W = 4-8\text{s}$) và dự đoán tập biến cố xuất hiện trong cửa sổ đó.
    * *Ưu điểm:* Đơn vị tính toán là clip, tự nhiên tích hợp ngữ cảnh thời gian lân cận bên trong clip, giảm thiểu tỷ lệ mẫu background rỗng.
    * *Thách thức:* Hành động có thể bị cắt đôi ở ranh giới clip; đòi hỏi chiến lược cửa sổ trượt (sliding window) với độ đè lấn (overlap) phù hợp và khử trùng lặp ở biên.
  * **Paradigm 1C: Continuous Temporal Point Process / Query-based Detection:**
    * *Đặc trưng:* Xem chuỗi sự kiện là một quá trình điểm thời gian (Point Process). Mô hình sinh trực tiếp một tập nhỏ các đề xuất sự kiện dạng tuple $(t_k, c_k, s_k)$ thông qua các truy vấn thời gian (Temporal Queries).
    * *Ưu điểm:* Loại bỏ hoàn toàn sự phụ thuộc vào NMS thủ công, trực tiếp tối ưu hóa độ chính xác vị trí $t_k$.
    * *Thách thức:* Khó huấn luyện hơn, đòi hỏi cơ chế gán nhãn bipartite matching (Hungarian matching).
* **4. Ranh giới chuyển giao sang Method Selection:**  
  Bước Problem Formulation không khóa cứng một paradigm nào, mà xác lập tiêu chí: *Kiến trúc được chọn ở bước Method Selection phải có năng lực mô hình hóa đa nhãn đồng thời và có chiến lược rõ ràng để ánh xạ từ không gian quan sát (Frame / Clip / Query) về tọa độ thời gian liên tục $t_k$*.

---

#### 🎯 Vấn đề FE2: Tính cặp đôi Không - Thời gian & Hệ quy chiếu hình học sân (Spatiotemporal Structural Coupling)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.3 chứng minh hiện tượng sụp đổ biểu diễn (Cosine Sim $0.92-0.99$). Thảm cỏ xanh chiếm $>62\%$ diện tích, quả bóng chỉ chiếm $<0.04\%$ diện tích và tiêu biến qua các tầng downsampling sâu.
  * [Ambiguity](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) §2, §4, §7 chứng minh: Cùng một động tác va chạm ngã nhưng ở trong vạch 16m50 là `Penalty`, ngoài vạch là `Foul`. Cùng một tư thế sút bóng tĩnh: đặt trên vạch 5m50 là `Goal-kick`, cách đó 1 mét là `Free-kick`. Cùng một cú vung chân sút bóng bổng: của hậu vệ là `Clearance`, của tiền đạo là `Shots off target`.
* **2. Tư duy bản chất (First-Principles Analysis):**  
  * **Sai lầm nếu tách rời:** Nếu coi FE2 là bài toán "lọc nhiễu nền cỏ" và tách riêng "ranh giới sân" ra một vấn đề khác, ta đã phá vỡ tính chỉnh thể của hiện tượng vật lý.
  * **Bản chất cốt lõi:** Thảm cỏ xanh không phải là "nhiễu rác", mà là **Mặt phẳng Tọa độ Chuẩn (Canonical Ground Plane)**. Trên mặt phẳng đó, các đường vạch vôi, khung thành, chấm 11m, cột cờ góc là **các mốc hình học chiến thuật bất biến (Semantic Landmarks)** đóng vai trò làm *hệ quy chiếu ngữ nghĩa*.
  * Sự kiện bóng đá là một tích tương hỗ không thể tách rời:
    $$\text{Event} = \mathcal{F}\Big(\text{Kinetic Motion}(t) \;\otimes\; \text{Pitch Geometry}(x, y)\Big)$$
  * Cùng một hành động (Kinetic Motion), tọa độ sân $(x, y)$ sẽ quyết định tên sự kiện. Ngược lại, cùng một tọa độ sân, động học thời gian sẽ phân định loại tình huống.
* **3. Không gian giải pháp trừu tượng (3 Hướng tiếp cận):**
  * **Hướng 2A: Two-Stream Coordinate-Kinetic Fusion (Dung hợp hai luồng Tọa độ - Động học):**  
    Một nhánh mạng chuyên biệt học cấu trúc bối cảnh hình học sân (Landmark / Tactical Zone Mapping), một nhánh chuyên biệt học vi sai chuyển động thời gian (Motion Dynamics). Hai luồng đặc trưng được dung hợp qua cơ chế Cross-Attention hoặc Feature Gating trước khi phân loại.
  * **Hướng 2B: Spatially-Grounded Feature Representation (Bảo toàn tọa độ không gian):**  
    Loại bỏ Global Average Pooling thô sơ (vốn làm mất hoàn toàn thông tin tọa độ $x, y$). Giữ lại bản đồ đặc trưng có cấu trúc không gian ($H' \times W'$) kết hợp mã hóa tọa độ (Coordinate Convolution / Spatial Position Embedding) để mô hình luôn "biết" hành động đang diễn ra ở khu vực nào trên sân.
  * **Hướng 2C: Global Team Attack Flow Conditioning (Điều kiện hóa dòng chảy tấn công):**  
    Ước lượng vector chuyển dịch dâng cao của hai đội bóng như một biến điều kiện toàn cục để xác định hướng tấn công tương đối, giúp giải quyết triệt để sự nhập nhằng giữa phá bóng giải nguy (`Clearance`) và cú sút xa cầu may (`Shots off target`).

---

#### 🎯 Vấn đề FE3: Bất đối xứng thông tin nhân quả & Yêu cầu trường tiếp nhận thời gian (Causal Information Latency & Temporal Horizon)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Ambiguity](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) §1: Tại thời điểm chạm bóng $t_0$, động tác chạy đà, vung chân và tiếp xúc bóng giữa một cú sút thành bàn (`Goal`), sút trúng đích bị đẩy ra (`Shots on target`) và sút chệch cột dọc (`Shots off target`) là **hoàn toàn đồng nhất $100\%$ về mặt động học cơ thể**.
  * [Ambiguity](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) §3: Tại thời điểm chuyền bóng, pha bóng việt vị giống hệt một đường chọc khe hợp lệ. Tín hiệu xác thực (trọng tài căng cờ, cắt còi dừng trận) chỉ xuất hiện sau đó $3 - 7\text{s}$.
* **2. Tư duy bản chất (Lý thuyết thông tin):**  
  * Tại mốc thời gian $t_0$, **entropi của nhãn là cực đại**. Dữ liệu pixel tại khung hình $t_0$ đơn giản là **không chứa đủ thông tin** để phân định nhãn.
  * Thông tin phân định chỉ lộ diện trong cửa sổ tương lai $[t_0, t_0 + \Delta t_{\text{causal}}]$ (với $\Delta t_{\text{causal}} \in [1.5\text{s}, 3.0\text{s}]$ cho dứt điểm, và $3 - 7\text{s}$ cho việt vị), khi quỹ đạo bóng đến đích hoặc có phản ứng ăn mừng/cản phá.
  * **Nhu cầu thông tin trừu tượng (Information Requirement):**  
    Nhờ **Giả định A1 (Vùng đệm 5 phút)**, hệ thống không bị ép buộc phải "mù tương lai" (không bị ràng buộc zero-lookahead). Bất kỳ biểu diễn đặc trưng nào phục vụ phân loại biến cố **BẮT BUỘC phải có Trường tiếp nhận thời gian (Temporal Receptive Field / Observation Horizon) bao trùm được khoảng trễ nhân quả $\Delta t_{\text{causal}}$**.
* **3. Không gian giải pháp trừu tượng (Không áp đặt giả định kiến trúc hẹp):**
  * **Cơ chế 3A: In-Backbone Bidirectional Context (Ngữ cảnh hai chiều tích hợp sẵn trong Backbone):**  
    Nếu mô hình sử dụng Temporal Transformer, 3D CNN, Dilated Temporal Convolution hoặc GSM/TSM hai chiều, bản thân vector đặc trưng tại bước $t$ **tự nó đã tổng hợp thông tin từ cả quá khứ lẫn tương lai lân cận**. Mô hình có thể đưa ra quyết định chính xác ngay trong một lượt suy luận duy nhất (Single-pass inference) mà không cần bất kỳ bộ đệm hay cơ chế 2 pha bên ngoài.
  * **Cơ chế 3B: Clip-Level Joint Window Inference (Suy luận cửa sổ clip hợp nhất):**  
    Đơn vị xử lý là một clip thời gian bao trùm cả $t_0$ và $t_0 + \Delta t_{\text{causal}}$. Mạng nơ-ron mô hình hóa toàn bộ chuỗi biến cố Onset $\to$ Impact $\to$ Outcome thành một mẫu nhận diện tổng thể.
  * **Cơ chế 3C: Decision-Level Delayed Hypothesis (Trì hoãn quyết định ở tầng logic):**  
    Nếu bước Method Selection chọn một backbone thị giác 1 chiều (Causal streaming backbone) để tối ưu hóa tài nguyên tính toán cực hạn (C1, C2), khi đó tầng suy luận logic phía sau mới cần áp dụng cơ chế trì hoãn: sinh giả thuyết tại $t_0$ và chờ cửa sổ xác thực tương lai trước khi chốt nhãn.
* **4. Ranh giới phương pháp luận:** Bước Problem Formulation chỉ xác lập **yêu cầu bắt buộc về Temporal Horizon $[t_0, t_0 + \Delta t_{\text{causal}}]$**; việc hiện thực hóa horizon này ở tầng đặc trưng (Feature-level) hay tầng quyết định (Decision-level) là không gian tự do của bước Method Selection.

---

#### 🎯 Vấn đề FE4: Cấu trúc nhãn mục tiêu làm mềm liên tục thích ứng 4 nhóm bản chất vật lý (Physics-Adaptive Soft Target Distribution)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 6](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part6_spot_anchor_and_jitter_analysis.md) §6.1-6.4 bóc trần sai lầm chí mạng khi dùng nhãn cứng Dirac Delta trên 1 frame duy nhất: phạt loss tăng vọt $>3.9$ khi dự đoán lệch chỉ 1 frame ($40\text{ms}$).
  * Con người khi bấm nút gán nhãn luôn có độ trễ phản xạ tự nhiên ($0.15 - 0.25\text{s}$). Điểm neo thực tế của 17 lớp rơi vào **4 nhóm bản chất vật lý hoàn toàn khác biệt**:
    1. *Va chạm cơ học (Impact Point - Shot, Penalty, Corner...):* Khoảnh khắc tức thời $40 - 80\text{ms}$; $\sigma_{\text{jitter}} \approx 1 - 2\text{ frames}$.
    2. *Rời tay (Ball Release - Throw-in):* Khoảnh khắc $40\text{ms}$; $\sigma_{\text{jitter}} \approx 3 - 5\text{ frames}$.
    3. *Cắt vạch vôi (Boundary Crossing - Goal, Ball out):* Khoảnh khắc tức thời $40\text{ms}$; $\sigma_{\text{jitter}} \approx 1 - 3\text{ frames}$.
    4. *Hành vi thủ tục & Còi (Cards, Foul, Substitution):* Trạng thái tĩnh kéo dài $1 - 3\text{s}$; $\sigma_{\text{jitter}} \approx 5 - 10\text{ frames}$.
* **2. Tư duy bản chất toán học:**  
  * Điểm neo không phải là một điểm kỳ dị toán học (Dirac spike). Nó là kỳ vọng trung bình của một quá trình quan sát có sai số ngẫu nhiên.
  * Ép mô hình học nhãn Dirac cứng là bắt mô hình ghi nhớ nhiễu phản xạ của người gán nhãn thay vì học bản chất quy luật hành động.
* **3. Không gian giải pháp trừu tượng:**  
  * Nhãn mục tiêu phải được biểu diễn dưới dạng **Hàm mật độ xác suất liên tục (Continuous Probability Density Target)**:
    $$y_t^c = \phi\left(|t - t_{\text{spot}}^c|; \sigma_c\right)$$
  * Trong đó hàm $\phi$ (Gaussian, Laplacian hoặc Generalized Normal) có độ rộng dải làm mềm $\sigma_c$ được chuẩn hóa tỉ lệ thuận với độ rung sai số vật lý của từng nhóm:
    * $\sigma_{\text{impact}} \approx 1.5\text{ frames}$ ($60\text{ms}$).
    * $\sigma_{\text{crossing}} \approx 2.0\text{ frames}$ ($80\text{ms}$).
    * $\sigma_{\text{release}} \approx 4.0\text{ frames}$ ($160\text{ms}$).
    * $\sigma_{\text{procedure}} \approx 8.0\text{ frames}$ ($320\text{ms}$).
  * **Ràng buộc tương tác:** Khi hai sự kiện liên tiếp xuất hiện trong một chùm dồn dập ($\Delta t \le 1.5\text{s}$), giá trị $\sigma_c$ phải có cơ chế co hẹp thích ứng cục bộ để ngăn chặn hiện tượng hòa trộn nhãn (Label Bleeding).

---

#### 🎯 Vấn đề FE5: Trường tiếp nhận thời gian bất đối xứng đa quy mô (Asymmetric Multi-Scale Temporal Horizon)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.2 đo đạc và chứng minh tính chất bất đối xứng cực đoan về năng lượng chuyển động của 17 lớp:
    * `Corner`: Lệch tiền cực đại (Pre/Post $\approx 2.2\times$, Onset bắt đầu từ $-13\text{s}$ ở khâu chuẩn bị bóng chết, cú sút chỉ diễn ra tích tắc).
    * `Goal`, `Red card`, `Penalty`: Lệch hậu cực đại (Post/Pre $> 2.0\times - 2.58\times$, bùng nổ ăn mừng, tranh cãi kéo dài suốt $+15\text{s}$ phía sau).
    * `Shots on/off target`: Khoảng diễn tiến ngắn ($3-6\text{s}$).
* **2. Tư duy bản chất:**  
  * Một cửa sổ thời gian đối xứng cố định $[-T, +T]$ là không tối ưu: Nếu $T$ nhỏ ($2\text{s}$), mô hình hoàn toàn mù về giai đoạn chuẩn bị phạt góc và phản ứng bàn thắng. Nếu $T$ lớn ($15\text{s}$), mô hình bị lãng phí tính toán nghiêm trọng trên các sự kiện chớp nhoáng và làm tăng nguy cơ chồng lấn đa nhãn.
* **3. Không gian giải pháp trừu tượng:**  
  * **Kiến trúc Trường tiếp nhận Bất đối xứng (Asymmetric Temporal Receptive Field):** Thiết kế nhánh thu nhận thời gian quá khứ $[-T_{\text{pre}}, 0]$ và nhánh tương lai $[0, +T_{\text{post}}]$ có độ dài và cấu trúc lấy mẫu khác nhau, phù hợp với đặc thù tiền biến cố (Set-piece build-up) và hậu biến cố (Outcome / Reaction).
  * **Đa độ phân giải thời gian (Multi-Scale Temporal Pyramids):** Sử dụng các tầng dilated temporal pooling với các bước giãn nở khác nhau để nắm bắt đồng thời các biến cố tức thời ($40\text{ms}$) và các chuỗi sự kiện kéo dài ($15\text{s}$).

---

#### 🎯 Vấn đề FE6: Hàm mất mát tối ưu Tam giác mâu thuẫn (Imbalance - Sparsity - Jitter Trilemma)

* **1. Hiện tượng thực tế:**  
  Hàm mục tiêu huấn luyện phải đồng thời hóa giải ba áp lực xung đột trực diện:
  1. *Mất cân bằng lớp cực đại ($691:1$):* `Ball out of play` ($31\text{k}$) áp đảo `Red card` ($46$).
  2. *Độ thưa thớt Background áp đảo ($87.73\%$):* Tỷ lệ Background/Foreground là $7.15 : 1$.
  3. *Nhãn mục tiêu là phân phối mềm liên tục ($y_t^c \in [0, 1]$):* Không thể áp dụng Binary Cross-Entropy tiêu chuẩn trên nhãn nhị phân rời rạc.
* **2. Tư duy bản chất toán học:**  
  * Hàm mất mát phải triệt tiêu triệt để gradient từ hàng triệu frame Background dễ đoán ($\hat{y}_t \approx 0$).
  * Hàm mất mát phải khuếch đại tín hiệu gradient từ các sự kiện hiếm mang tính bước ngoặt (`Goal`, `Penalty`, `Cards`).
  * Hàm mất mát phải đo lường khoảng cách phân phối giữa dự đoán liên tục $\hat{y}_t^c$ và nhãn mềm Gaussian $y_t^c$.
* **3. Không gian giải pháp trừu tượng:**  
  * **Soft-Target Focal Loss / Asymmetric Loss:**  
    $$\mathcal{L} = - \sum_{c=1}^{C} w_c \cdot \left[ y_t^c (1 - \hat{y}_t^c)^\gamma \log(\hat{y}_t^c) + \alpha (1 - y_t^c) (\hat{y}_t^c)^\gamma \log(1 - \hat{y}_t^c) \right]$$
    * Trọng số $w_c$ điều chỉnh nghịch đảo theo tần suất xuất hiện của lớp $c$ trên tập finetune.
    * Hệ số $\gamma > 0$ tự động đè bẹp gradient từ các frame Background âm tính.
    * Tích hợp mượt mà với nhãn mềm $y_t^c$ từ Vấn đề FE4.

---

#### 🎯 Vấn đề FE7: Hậu xử lý gom biến cố & Giải mã chuỗi nhân quả Markov (Class-Specific Suppression & Causal Graph Decoding)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 6](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part6_spot_anchor_and_jitter_analysis.md) §6.4 bóc trần thế lưỡng nan NMS: Bán kính NMS cố định hoặc là nuốt chửng sự kiện thứ hai trong chuỗi nhân quả sát sườn (`Foul` $\to$ `Yellow card` cách nhau $1.15\text{s}$), hoặc sinh ra hàng loạt phát hiện trùng lặp cho các sự kiện kéo dài (pha ăn mừng bàn thắng $15\text{s}$).
  * [Part 4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.5 chứng minh: Bóng đá là một **máy trạng thái chuyển đổi nhân quả chặt chẽ (Strict Causal State Machine)**:
    $$\text{Shots off target} \xrightarrow{81.3\%} \text{Ball out}; \quad \text{Penalty} \xrightarrow{75.6\%} \text{Goal / Shots on target}; \quad \text{Goal} \xrightarrow{17.1\%} \text{Kick-off}$$
* **2. Tư duy bản chất:**  
  * Các sự kiện bóng đá **hoàn toàn không phải là các biến ngẫu nhiên độc lập I.I.D**. 
  * Dự đoán từng clip hay từng frame một cách cô lập mà không liên kết với trạng thái sự kiện vừa xảy ra trước đó là tự vứt bỏ tri thức tiên nghiệm mạnh nhất mà luật bóng đá cung cấp.
* **3. Không gian giải pháp trừu tượng:**  
  * **Bước 1 — Bán kính triệt tiêu độc lập theo lớp (Class-Specific Suppression Radius):**  
    Bán kính triệt tiêu $R_{\text{supp}}(c)$ được thiết lập độc lập cho từng nhãn dựa trên thời lượng vật lý của nó (ví dụ: `Shots` dùng bán kính $1.0\text{s}$, `Yellow card` dùng bán kính $3.0\text{s}$, `Goal` dùng bán kính $5.0\text{s}$). Giữa hai nhãn khác lớp (khác kênh), không áp dụng loại trừ lẫn nhau.
  * **Bước 2 — Giải mã chuỗi nhân quả Markov (Causal State Machine Rescoring):**  
    Áp dụng ma trận xác suất chuyển tiếp có điều kiện $P(E_{t+1} \mid E_t)$:
    * Tăng điểm tin cậy cho các cặp biến cố xuất hiện đúng logic bóng đá (`Foul` $\to$ `Yellow card` hoặc `Penalty` $\to$ `Goal`).
    * Triệt tiêu các cặp biến cố phi lý vi phạm luật bóng đá (ví dụ: `Kick-off` xuất hiện ngay sau `Corner`).

---

#### 🎯 Vấn đề FE8: Tách rời không gian biểu diễn cho hiện tượng "Mù thị giác" (`not shown` $17.81\%$) & Suy diễn trạng thái phi hình ảnh

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 7](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part7_unshown_and_visual_blindness_analysis.md) bóc tách thực tế: $17.81\%$ sự kiện (trong đó $72.6\%$ `Kick-off`, $54.5\%$ `Clearance`, $45.5\%$ `Indirect free-kick`) hoàn toàn không xuất hiện trên màn hình truyền hình do camera đang bận chiếu cận cảnh ăn mừng, HLV, khán đài hoặc chiếu Replay.
* **2. Tư duy bản chất:**  
  * Ép mô hình thị giác học nhận diện sự kiện từ các khung hình không chứa thông tin hành vi là hành động **tự làm nhiễm độc dữ liệu (Data Poisoning)** và triệt tiêu gradient.
  * Nhận diện các sự kiện này **hoàn toàn không phải bài toán thị giác máy tính**, mà là bài toán **suy luận trạng thái logic trận đấu**.
* **3. Không gian giải pháp trừu tượng:**  
  * **Nguyên tắc Tách rời Không gian Biểu diễn (Representation Decoupling):**
    1. **Huấn luyện thị giác thuần khiết (Clean Visual Training):** Toàn bộ các mẫu mang thuộc tính `"visibility": "not shown"` bị loại bỏ khỏi hàm mất mát thị giác (trọng số loss $= 0$). Mạng thị giác chỉ học từ những gì thực sự nhìn thấy được.
    2. **Cơ chế suy diễn logic trạng thái (Inferred State-Machine Events):** Trong quá trình vận hành thực tế, các sự kiện bị che khuất được suy ra gián tiếp từ logic chuyển giao trận đấu: Sau khi có bàn thắng (`Goal`) $\implies$ Khi góc máy cắt về toàn cảnh, trận đấu bắt buộc phải có một quả giao bóng (`Kick-off`). Chuyển động đồ họa tỷ số trên màn hình, sự thay đổi nhịp đồng hồ và cảnh chuyển wipe/cut truyền hình là các dấu hiệu thị giác bổ trợ (hoàn toàn không dùng âm thanh).

---

### 6.2. MA TRẬN LIÊN KẾT HỮU CƠ & TÁC ĐỘNG TƯƠNG HỖ GIỮA CÁC GIẢI PHÁP (CROSS-IMPACT & INTERCONNECTEDNESS MATRIX)

Các giải pháp trừu tượng trên liên kết chặt chẽ với nhau theo một chuỗi giá trị thông tin thống nhất:

```mermaid
flowchart LR
    FE1["FE1: Đơn Vị Ánh Xạ<br/>(Frame / Clip / Multi-label)"]
    FE2["FE2: Cặp Đôi Không - Thời Gian<br/>(Motion ⊗ Pitch Landmarks)"]
    FE3["FE3: Trường Tiếp Nhận Horizon<br/>(Bao trùm trễ nhân quả Δt)"]
    FE4["FE4: Nhãn Mềm 4 Nhóm Vật Lý<br/>(Adaptive Gaussian Density)"]
    FE6["FE6: Hàm Mất Mát Trilemma<br/>(Focal / Asymmetric Loss)"]
    FE7["FE7: Giải Mã Chuỗi Markov<br/>(Class NMS + Causal Rescore)"]
    FE8["FE8: Tách Rời Mù Thị Giác<br/>(Clean Visual + Inferred State)"]

    FE1 --> FE3
    FE1 --> FE4
    FE2 --> FE6
    FE3 --> FE7
    FE4 --> FE6
    FE6 --> FE7
    FE7 <--> FE8
```

#### Bảng đối chiếu tác động tương hỗ và ràng buộc hai chiều:

| Trụ Cột Giải Pháp | Tác Động Tích Cực / Hỗ Trợ Cho Trụ Cột Khác (Synergy) | Ràng Buộc / Thách Thức Tạo Ra Cho Trụ Cột Khác (Tension / Constraint) |
| :--- | :--- | :--- |
| **FE1 (Đơn vị ánh xạ & Đa nhãn)** | • Tạo nền tảng để FE4 áp dụng nhãn mềm phân phối.<br/>• Cho phép FE7 kích hoạt đồng thời nhiều sự kiện nhân quả kề nhau. | • Nếu chọn Clip-based, phải giải quyết bài toán ranh giới cắt đôi hành động.<br/>• Nếu chọn Per-frame, dồn toàn bộ áp lực xử lý Background lên hàm loss FE6. |
| **FE2 (Cặp đôi Không - Thời gian)** | • Cung cấp mốc tọa độ 16m50 và hướng tấn công giúp giải tỏa sự nhập nhằng giữa Penalty/Foul và Clearance/Shot.<br/>• Hóa giải hiện tượng sụp đổ biểu diễn cho FE6. | • Đòi hỏi bảo toàn $100\%$ tỷ lệ khung hình toàn sân (C5), cấm tuyệt đối mọi hình thức cắt cúp ngẫu nhiên (Random Crop) làm mất mốc vạch sân. |
| **FE3 (Yêu cầu Temporal Horizon)** | • Cung cấp thông tin kết quả dứt điểm và việt vị chính xác tuyệt đối, loại bỏ triệt để ảo giác phân loại. | • Đặt ra yêu cầu Receptive Field tối thiểu cho kiến trúc ở bước Method Selection.<br/>• Buộc module Commentary phía sau phải điều phối timestamp phát thanh để không bị lộ trước kết quả (Spoiler). |
| **FE4 (Nhãn mềm 4 nhóm vật lý)** | • Loại bỏ hiện tượng phạt oan mô hình khi dự đoán lệch vài frame.<br/>• Tạo bề mặt tối ưu hóa trơn tru cho hàm loss FE6. | • Phải có cơ chế tự động co hẹp $\sigma_c$ khi khoảng cách giữa 2 sự kiện kề nhau quá ngắn ($\Delta t \le 1.5\text{s}$) để tránh hòa trộn nhãn (Label Bleeding). |
| **FE7 (Giải mã chuỗi Markov)** | • Dùng tri thức bóng đá để củng cố các dự đoán yếu nhưng đúng chuỗi (`Foul` $\to$ `Yellow card`).<br/>• Triệt tiêu các dự đoán phi lý. | • Phụ thuộc vào chất lượng dự đoán của sự kiện mở đầu; cần cơ chế hiệu chỉnh xác suất mềm để tránh lan truyền sai số (Error Propagation). |
| **FE8 (Tách rời Mù thị giác)** | • Bảo vệ mạng thị giác đạt độ thuần khiết cao, không bị nhiễm độc dữ liệu từ khuôn mặt HLV hay cảnh quay Replay. | • Mạng thị giác sẽ hoàn toàn bỏ qua $72.6\%$ `Kick-off`, buộc tầng logic suy diễn chuỗi (FE7) phải gánh vác việc khôi phục trạng thái trận đấu. |

---

## 📌 PHẦN 7: TỔNG KẾT — BẢN ĐỒ TƯ DUY PROBLEM FORMULATION CHO EVENT EXTRACTOR

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              PROBLEM FORMULATION: EVENT EXTRACTOR                                      │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                                        │
│  [MỤC TIÊU CỐT LÕI (GOAL)]                                                                             │
│  Phát hiện & định vị đa nhãn sự kiện trên trục thời gian từ dòng video 25 FPS:                         │
│  Input: Video Stream (224p @ CFR 25 FPS) ───► Output: Tập các sự kiện {(t_k, c_k, s_k)}                │
│                                                                                                        │
│  [CÁC GIẢ ĐỊNH THEN CHỐT (ASSUMPTIONS)]                                                                │
│  A1: Vùng đệm 5 phút ──► Cho phép tiếp cận Horizon tương lai [t_0, t_0 + Δt] để xác thực dứt điểm     │
│  A2: Tín hiệu chính từ cụm cầu thủ + bố cục sân, KHÔNG cố theo dõi quả bóng tiêu biến (<0.04%)         │
│  A3: Video chuẩn CFR 25.000 FPS cố định, song ánh tuyến tính thời gian - chỉ số khung hình            │
│  A4: Mẫu `not shown` (17.81%) tách biệt khỏi huấn luyện thị giác, suy diễn qua logic trạng thái        │
│                                                                                                        │
│  [CÁC RÀNG BUỘC KỸ THUẬT (CONSTRAINTS)]                                                                │
│  C1: Throughput suy luận ≥ 25 FPS trên toàn trận (Duy trì vùng đệm, không gây tràn trễ lũy kế)         │
│  C2: Giới hạn 1 GPU thương mại chia sẻ tài nguyên với Commentary & TTS                                 │
│  C3: Biểu diễn đa nhãn độc lập (Multi-label Bernoulli Channels), không Softmax loại trừ                │
│  C4: Nhãn mục tiêu mềm liên tục (Continuous Soft Density Labels), cấm nhãn Dirac cứng                  │
│  C5: Bảo toàn toàn cục bối cảnh sân và vạch kẻ (No Random Crop, No Aspect Ratio Distortion)            │
│  C6: Tần số lấy mẫu hiệu dụng ≥ 12.5 FPS (Tránh đứt gãy quỹ đạo chuyển động)                          │
│                                                                                                        │
│  [KHÔNG GIAN QUYẾT ĐỊNH: 8 TRỤ CỘT BẢN CHẤT]                                                          │
│  FE1: Đơn vị quan sát (Per-frame / Clip-based / Point Process) & Cấu trúc đa nhãn nhị phân             │
│  FE2: Cặp đôi Không - Thời gian: Động học hành vi ⊗ Tọa độ mốc chiến thuật trên sân                    │
│  FE3: Yêu cầu trường tiếp nhận Horizon bao trùm khoảng trễ nhân quả Δt_causal (1.5 - 3.0s)             │
│  FE4: Nhãn mục tiêu phân phối liên tục chuẩn hóa theo 4 nhóm bản chất vật lý (Impact/Crossing/...)     │
│  FE5: Trường tiếp nhận thời gian bất đối xứng đa quy mô (Corner lệch tiền vs Goal lệch hậu)            │
│  FE6: Hàm mất mát Soft-Target Focal/Asymmetric Loss hóa giải Tam giác Mất cân bằng - Thưa - Rung       │
│  FE7: Hậu xử lý bán kính theo lớp kết hợp Giải mã chuỗi trạng thái nhân quả Markov P(E_{t+1}|E_t)      │
│  FE8: Huấn luyện thị giác thuần khiết (bỏ qua not shown) & Suy diễn trạng thái phi hình ảnh            │
│                                                                                                        │
│  [TIÊU CHÍ ĐÁNH GIÁ (SUCCESS CRITERIA)]                                                                │
│  Average-mAP trên 5 ngưỡng dung sai thời gian {1s, 2s, 3s, 4s, 5s}                                     │
│  Tối đa hóa Recall cho các sự kiện bước ngoặt sống còn (Goal, Penalty, Red card)                       │
│                                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

> **Chuyển giao phương pháp luận:**  
> Bản Problem Formulation này đã loại bỏ hoàn toàn các giả định kiến trúc non nớt, xác lập đúng đắn đơn vị quan sát, gắn kết Spatiotemporal nguyên khối và thiết lập rõ ràng các chiều tự do cho bài toán.  
> Bước tiếp theo là **Method Selection** — đối chiếu từng trụ cột trừu tượng $FE_1 \to FE_8$ với các kiến trúc/mô hình cụ thể (E2E-Spot, CALF, NetVLAD++, Spatiotemporal Transformers, v.v.) để lựa chọn giải pháp tối ưu thỏa mãn đồng thời tất cả các ràng buộc $C_1 \to C_6$.
