# PROBLEM FORMULATION: MODULE SINH CÂU BÌNH LUẬN (COMMENTARY GENERATION)
## Bản Định Hình Bài Toán Trừu Tượng — Chuyển Giao Từ Problem Analysis Sang Không Gian Giải Pháp

> **Vị trí trong dây chuyền tư duy:**  
> Tài liệu này **KHÔNG** phải Problem Analysis và cũng **KHÔNG** phải Method Selection.  
> Đây là **bước trung gian bắt buộc (Problem Formulation)**: Chuyển đổi các sự thật khách quan từ EDA và phát biểu bài toán thành **cấu trúc bài toán trừu tượng** cho module sinh câu bình luận — đủ rõ để xác định không gian giải pháp khả thi, nhưng chưa khóa chặt vào bất kỳ mô hình ngôn ngữ hay kiến trúc cụ thể nào.

> **Mối quan hệ với Module Event Extractor:**  
> Module Commentary Generation **nhận đầu ra** từ Module Event Extractor (danh sách sự kiện đã nhận diện + timestamp + loại). Chất lượng của Commentary phụ thuộc trực tiếp vào độ chính xác và tính kịp thời của Event Extractor. Problem Formulation của module này được xây dựng **trên giả định** rằng Event Extractor đã cung cấp thông tin sự kiện đủ tin cậy.

---

## 📌 PHẦN 1: MỤC TIÊU CỦA MODULE (GOAL)

### 1.1. Phát biểu Mục tiêu

> **Mục tiêu:** Cho một chuỗi sự kiện đã được nhận diện từ trận đấu bóng đá cùng ngữ cảnh thời gian, module Commentary Generation phải **sinh ra câu bình luận bằng ngôn ngữ tự nhiên** sao cho:
> 1. **Đúng sự thật (Factual):** Nội dung phản ánh chính xác sự kiện vừa diễn ra.
> 2. **Đúng nhịp (Timely):** Câu bình luận cất lên đúng khoảnh khắc hành động xuất hiện trước mắt người xem.
> 3. **Đúng độ dài (Fitting):** Câu bình luận không quá ngắn (tẻ nhạt) và không quá dài (đè bẹp pha bóng kế tiếp).
> 4. **Sống động (Engaging):** Ngữ điệu và từ ngữ tạo không khí phấn khích, phù hợp với bối cảnh trận đấu.

### 1.2. Phạm vi Chức năng

Theo [phát biểu bài toán](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md) (§IV.4 và §V.2), module này tập trung vào **hai loại đầu ra**:

1. **Bình luận Diễn biến (Play-by-play Commentary):**  
   Tường thuật trực diện, chính xác, súc tích các pha tranh chấp, dứt điểm, phạm lỗi, bàn thắng khi chúng xảy ra.

2. **Câu nối Lấp khoảng trống (Gap-filling Commentary):**  
   Khi trận đấu gián đoạn (bóng chết, cầu thủ chuẩn bị đá phạt), sinh các câu cầu nối ngắn gọn để duy trì không khí liền mạch, loại bỏ khoảng lặng "chết" trên sóng phát thanh.

### 1.3. Biểu diễn Toán học Tổng quát

* **Đầu vào ($\mathcal{X}$):**
  * Chuỗi sự kiện đã nhận diện từ Event Extractor: 
    $$\mathcal{E} = \left\{ (t_k, c_k, s_k, \text{zone}_k, \text{vis}_k) \right\}_{k=1}^K$$
    trong đó $t_k$ là timestamp, $c_k \in \{1, \dots, 17\}$ là loại sự kiện, $s_k \in [0, 1]$ là điểm tin cậy, $\text{zone}_k$ là phân vùng hình học sân (Vấn đề FE2), và $\text{vis}_k \in \{\text{shown}, \text{not shown}\}$ là cờ hiển thị thị giác (Vấn đề FE8).
  * Trạng thái diễn tiến trận đấu (Match Dynamic State): 
    $$\mathcal{S}_t = (\text{Score}_t, \text{Time}_t, \text{Cards}_t, \text{Half}_t, \text{TeamContext})$$
  * Đặc trưng động học video / Năng lượng chuyển động thời gian: $E_{\text{motion}}(t)$ phục vụ hiệu chuẩn cảm xúc (Vấn đề FG7).
  * **Lịch sử tự sự & Ký ức diễn ngôn đã phát (Narrative & Discourse History):** 
    $$\mathcal{H}_{<k} = \Big( (W_j, t_j, c_j, \text{entities}_j) \Big)_{j=1}^{k-1}$$
    lưu trữ chuỗi các câu bình luận đã phát trước đó, các thực thể đã được gọi tên, và các mốc biến cố lịch sử để đảm bảo tính liên kết tự sự và khử trùng lặp (Ràng buộc D6, Vấn đề FG9).

* **Đầu ra ($\mathcal{Y}$):**
  * Chuỗi câu bình luận ngôn ngữ tự nhiên: $W_k = (w_1, w_2, \dots, w_N)$ với $N$ từ (tokens) bằng tiếng Việt, được sinh ra từ phân phối có điều kiện:
    $$W_k \sim P\Big(W_k \;\Big|\; \mathcal{E}_k, \; \mathcal{S}_t, \; E_{\text{motion}}(t), \; \mathcal{H}_{<k}\Big)$$
  * Mốc thời gian phát sóng chính xác trước mắt khán giả (Playback Timestamp): $t_{\text{speak}}$.
  * Vector tham số cảm xúc / âm học (Acoustic & Emotion Vector): 
    $$\mathbf{e} = (\text{Intensity}, \text{Tempo}, \text{Pitch\_Bias}) \in [0, 1]^3$$
    để điều biến bộ tổng hợp giọng nói (TTS).
  * Ước tính thời lượng phát âm an toàn: $D_{\text{speak}} \le D_{\text{max}}(k)$.
  * Trạng thái ký ức cập nhật sau phát sóng: $\mathcal{H}_{\le k} = \mathcal{H}_{<k} \cup \{(W_k, t_{\text{speak}}, c_k, \text{entities}_k)\}$.

---

## 📌 PHẦN 2: TRẠNG THÁI HIỆN TẠI — CÁC SỰ THẬT ĐÃ BIẾT (CURRENT STATE)

### 2.1. Sự thật về Nhịp điệu Trận đấu và Chuỗi Sự kiện

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với module sinh bình luận |
| :--- | :--- | :--- |
| **$25\%$ sự kiện cách nhau $\le 3.61\text{s}$, $10\%$ cách nhau $\le 1.14\text{s}$** | [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.5 | Tốc độ nói của con người ($2.5 - 3.0$ từ/giây) không kịp phát xong câu bình luận sự kiện trước khi sự kiện tiếp theo ập đến. **Nghẽn hàng đợi (Queue Congestion)** là vấn đề cấu trúc, không phải kỹ thuật. |
| **Hiệp 2 dồn dập hơn Hiệp 1** (phạm lỗi, thẻ, thay người tập trung nửa cuối) | [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.3 | Áp lực sinh bình luận **không đều theo thời gian**. Hệ thống phải thích ứng động giữa các giai đoạn dày đặc biến cố và giai đoạn vắng lặng. |
| **Chuỗi sự kiện tuân theo quy tắc nhân quả Markov** (`Foul` $\to$ `Yellow card` $11.2\%$; `Shots off target` $\to$ `Ball out of play` $81.3\%$) | [Part 4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.5 | Các sự kiện trong chùm dồn dập **không phải là câu bình luận độc lập**. Chúng phải phản ánh một **ngữ cảnh ngữ nghĩa gộp (Fused Narrative)**. Ví dụ: `Foul` → `Yellow card` nên sinh *một* câu nối mạch: *"Pha vào bóng thô bạo, trọng tài rút thẻ vàng cảnh cáo!"* thay vì hai câu rời rạc. |

### 2.2. Sự thật về Bản chất Thời gian của Sự kiện

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với module sinh bình luận |
| :--- | :--- | :--- |
| **Năng lượng chuyển động bất đối xứng cực đoan** giữa các lớp (Goal: Post $2\times$ Pre; Corner: Post $0.45\times$ Pre) | [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.2 | Thời điểm và độ dài câu bình luận phải **thích ứng theo nhóm sự kiện**: Goal cần câu hưng phấn kéo dài theo pha ăn mừng; Corner cần câu mô tả giai đoạn chuẩn bị; Clearance chỉ cần câu ngắn gọn. |
| **Khoảng diễn tiến sự kiện khác nhau cực lớn** (Shot: $3-6\text{s}$; Goal: $14-19\text{s}$; Red card: $8-20\text{s}$) | Part 5, §5.3 | Câu bình luận có "ngân sách thời gian" ($\Delta t_{available}$) khác nhau tùy vào khoảng trống đến sự kiện kế tiếp. Không thể áp dụng cùng một template/độ dài cho mọi sự kiện. |
| **Trung vị $\Delta t = 8.74\text{s}$** giữa 2 sự kiện kế tiếp | Part 5, §5.5 | Trung bình mỗi câu bình luận chỉ có khoảng $8-9\text{s}$ trước khi pha bóng tiếp diễn. Ở tốc độ nói $3.0$ từ/giây, ngân sách tối đa khoảng $\approx 25$ từ/câu cho trường hợp trung bình. |

### 2.3. Sự thật về Nghịch lý Độ dài Phát âm

> *[Nguồn: [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md), §III.3]*

* Tốc độ nói tự nhiên của con người: $\approx 2.5 - 3.0$ từ/giây.
* Một câu bình luận tiêu chuẩn: $8 - 15$ từ → cần $3 - 5\text{s}$ để phát âm.
* Nếu câu bình luận quá dài ($10-15\text{s}$), nó sẽ **đè bẹp** các pha bóng kịch tính diễn ra ngay sau đó trên màn hình người xem.

### 2.4. Sự thật về Khoảng lặng và Bóng chết

| Sự thật đã chứng minh | Bằng chứng EDA gốc | Hệ quả đối với module sinh bình luận |
| :--- | :--- | :--- |
| **$87.73\%$ thời lượng là Background** (khoảng trống không có sự kiện then chốt) | [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.2 | Im lặng hoàn toàn $87\%$ thời gian sẽ khiến trận đấu tẻ nhạt, nguội lạnh. Cần cơ chế **Gap-filling** sinh câu nối ngắn gọn khi bóng chết, nhưng không được làm loãng trải nghiệm. |
| **Background chia thành 2 loại**: Động (bóng lăn giữa sân) và Tĩnh (bóng chết, chấn thương) | Part 1-2, §2.3 HT2.2 | Gap-filling chỉ nên kích hoạt ở Background Tĩnh. Background Động (bóng lăn sống) **không nên** bị chen ngang bởi câu nối vì pha tấn công có thể bùng nổ bất kỳ lúc nào. |

---

## 📌 PHẦN 3: CÁC GIẢ ĐỊNH (ASSUMPTIONS)

### Giả định B1: Vùng đệm 5 phút cung cấp cửa sổ "biết trước tương lai"

> *[Nguồn: [phatbieubaitoan_and_goals.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/information_goal/phatbieubaitoan_and_goals.md), §II]*

**Hệ quả đối với Commentary Generation:**
* Hệ thống **biết trước** sự kiện nào sẽ xảy ra và thời điểm chính xác trước khi người xem nhìn thấy.
* Câu bình luận có thể được **chuẩn bị trước**, tổng hợp giọng nói (TTS) trước, và căn chỉnh thời gian phát (timestamp alignment) khớp đến từng mili-giây.
* Module **không bị ép sinh câu "on-the-fly"** trong thời gian thực, mà có đủ thời gian để suy luận, tạo câu, và kiểm tra tính chính xác trước khi phát sóng.

### Giả định B2: Event Extractor cung cấp thông tin sự kiện đủ tin cậy

Câu bình luận được sinh dựa trên đầu ra của Event Extractor: $(t_k, c_k, s_k)$. Nếu Event Extractor phát hiện sai loại sự kiện hoặc bỏ sót, không có cơ chế nào ở tầng Commentary có thể khắc phục. **Chất lượng Commentary bị chặn trần bởi chất lượng Event Extraction.**

### Giả định B3: Đầu ra bình luận là văn bản, được chuyển đổi sang âm thanh bởi module TTS riêng biệt

Module Commentary Generation chỉ sinh ra **văn bản** (text) kèm metadata thời gian. Việc tổng hợp giọng nói (TTS), kiểm soát ngữ điệu, tốc độ đọc là trách nhiệm của module TTS phía sau.

Tuy nhiên, module sinh văn bản **phải nhận thức** về ràng buộc thời lượng phát âm (vì nó phải ước tính thời gian TTS cần để phát trọn vẹn câu bình luận).

### Giả định B4: Ngôn ngữ mục tiêu ban đầu là Tiếng Việt

Câu bình luận sinh ra sẽ ở dạng tiếng Việt tự nhiên (phù hợp với ngữ cảnh bóng đá Việt Nam và thuật ngữ truyền hình thể thao tiếng Việt).

---

## 📌 PHẦN 4: CÁC RÀNG BUỘC (CONSTRAINTS)

### D1: Ràng buộc Ngân sách Thời gian Phát âm (Speaking Time Budget)

> *[Bắt nguồn từ: Nghịch lý độ dài phát âm — phatbieubaitoan_and_goals.md §III.3; và dữ liệu $\Delta t$ — Part 5 §5.5]*

Tại mỗi thời điểm sự kiện $t_k$, khoảng thời gian khả dụng để phát câu bình luận bị **chặn trên** bởi khoảng cách đến sự kiện kế tiếp:

$$D_{max}(k) = t_{k+1} - t_k - \delta_{buffer}$$

Trong đó $\delta_{buffer}$ là khoảng đệm an toàn (để không nói đè lên sự kiện tiếp theo).

**Ràng buộc dẫn xuất:**
$$N_{max\_tokens}(k) \le \lfloor D_{max}(k) \times \text{Speaking\_Rate} \rfloor$$

Với $\text{Speaking\_Rate} \approx 2.5 - 3.0$ từ/giây (tiếng Việt).

Đây là ràng buộc **cứng**: Nếu vi phạm, câu bình luận sẽ đè lấn lên pha bóng tiếp theo, gây ra trải nghiệm tồi tệ.

### D2: Ràng buộc Tính Đúng sự thật Tuyệt đối (Zero Hallucination)

> *[Nguồn: phatbieubaitoan_and_goals.md §IV.2]*

Câu bình luận **tuyệt đối không được** nhận định sai kết quả tình huống:
* Sút trúng xà ngang bật ra mà lại hô *"Goooal!"*.
* Trọng tài rút thẻ vàng mà lại nói *"Thẻ đỏ trực tiếp!"*.
* Cầu thủ A phạm lỗi mà lại gọi tên cầu thủ B.

**Hệ quả trừu tượng:** Module sinh bình luận cần cơ chế **xác thực chéo (Cross-verification)** với kết quả Event Extractor (và Lookahead xác nhận) trước khi xuất văn bản. Hệ thống phải **thà im lặng còn hơn nói sai**.

### D3: Ràng buộc Đồng bộ Thời gian Hoàn hảo (Perfect Temporal Sync)

> *[Nguồn: phatbieubaitoan_and_goals.md §IV.1]*

Câu bình luận phải khớp chuẩn xác với hành động trên màn hình:
* **Không nói trước:** Lộ kết quả trước khi pha bóng diễn ra (ví dụ: hô "bàn thắng" trước khi bóng vào lưới).
* **Không nói sau quá muộn:** Bóng đã lăn sang pha khác mà câu bình luận cũ vẫn đang phát.

**Hệ quả trừu tượng:** Mốc thời gian phát $t_{speak}$ phải được tính toán chính xác sao cho:
$$t_{event\_on\_viewer\_screen} \le t_{speak} \le t_{event\_on\_viewer\_screen} + \epsilon$$
với $\epsilon$ rất nhỏ (phản ứng tự nhiên của bình luận viên, khoảng $0.3 - 0.5\text{s}$).

### D4: Ràng buộc Tốc độ Sinh câu

> *[Nguồn: phatbieubaitoan_and_goals.md §II.3 — quy tắc duy trì vùng đệm]*

Module phải sinh xong câu bình luận + tổng hợp TTS **trước** khi thời điểm phát sóng đến. Nhờ có vùng đệm 5 phút, tốc độ sinh câu không cần "instant" nhưng cũng không được tích lũy trễ.

### D5: Ràng buộc Phạm vi Nội dung (Scope)

> *[Nguồn: phatbieubaitoan_and_goals.md §IV.4]*

* **CHỈ** bình luận diễn biến trực tiếp (Play-by-play) và câu nối (Gap-filling).
* **KHÔNG** phân tích chiến thuật chuyên sâu (đội hình pressing, pressing tầm cao, bẫy việt vị).
* **KHÔNG** yêu cầu gọi tên cụ thể cầu thủ (trừ khi có thông tin từ đồ họa truyền hình hoặc metadata bên ngoài).

### D6: Ràng buộc Tính Liên Kết Tự Sự & Ký Ức Lời Bình (Narrative Continuity & Discourse Memory Constraint)

> *[Bắt nguồn từ: Bản chất diễn ngôn thể thao truyền hình — bình luận viên là người kể chuyện liên tục (Continuous Storyteller), không phải máy đọc telemetry]*

Các câu bình luận phát sóng **tuyệt đối không được hoạt động như các phát ngôn rời rạc độc lập (Isolated Predictions)**. Câu bình luận sau ($W_k$) bắt buộc phải có "ký ức" và duy trì tính liên kết chặt chẽ với các câu bình luận trước đó ($\mathcal{H}_{<k}$):
1. **Phép chiếu thực thể và đại từ thay thế (Anaphora & Coreference Resolution):** Nếu một cầu thủ/thực thể vừa được nhắc tên ở câu trước ($W_{k-1}$), câu sau không được lặp lại máy móc tên đầy đủ mà phải dùng đại từ hoặc định danh chức năng (*"anh ấy"*, *"tiền đạo này"*, *"chân sút người Bồ Đào Nha"*).
2. **Khử trùng lặp từ vựng và cấu trúc ngữ pháp (Anti-Repetition & Lexical Diversity):** Tuyệt đối không sử dụng lặp lại cùng một mẫu câu, cùng một thốt từ cảm thán trong một khoảng thời gian ngắn ($\le 30\text{s}$) hoặc giữa 2 câu liên tiếp (ví dụ: không thể phát *"Cú sút rất nguy hiểm!"* liên tục 3 lần cho 3 pha bóng).
3. **Nhớ các mốc tự sự và chế tài trận đấu (Match Episodic & Sanction Memory):**
   * *Nhớ lịch sử thẻ phạt:* Khi một cầu thủ phạm lỗi, nếu anh ta đã nhận thẻ vàng trước đó, lời bình phải thể hiện được sự kịch tính của nguy cơ nhận thẻ đỏ (*"Cần nhớ là anh đã phải nhận một thẻ vàng ở hiệp một..."*).
   * *Nhớ chuỗi sức ép dồn dập:* Nhớ số lần dứt điểm liên tiếp của một đội để thể hiện thế trận (*"Đây đã là cú dứt điểm thứ ba liên tiếp của đội chủ nhà..."*).
   * *Nhớ tỷ số và bước ngoặt:* Ghi nhận bàn thắng gỡ hòa, nâng tỷ số hoặc lội ngược dòng một cách chuẩn xác theo bối cảnh lịch sử trận đấu.
4. **Nhất quán diễn ngôn (Discourse Coherence):** Câu sau không được tự mâu thuẫn nhận định hoặc trạng thái cảm xúc với câu trước.

**Hệ quả trừu tượng:** Module sinh bình luận phải tích hợp một **Cơ chế Quản trị Ký ức Phân cấp (Hierarchical Memory Management)** gồm Ký ức Diễn ngôn Cục bộ (ngắn hạn, 3-5 câu gần nhất) và Bảng Cái Tự Sự Trận Đấu (dài hạn, toàn bộ 90 phút).

---

## 📌 PHẦN 5: TIÊU CHÍ THÀNH CÔNG (SUCCESS CRITERIA)

### 5.1. Tiêu chí Chất lượng Nội dung

| Tiêu chí | Mô tả | Phương pháp đánh giá tiềm năng |
| :--- | :--- | :--- |
| **Factual Correctness** | Nội dung câu bình luận phản ánh đúng loại sự kiện và kết quả | Đối chiếu tự động nhãn sự kiện vs nội dung sinh ra; đánh giá bởi chuyên gia |
| **Temporal Alignment** | Câu bình luận không nói trước/nói sau quá $\epsilon$ giây so với hành động trên TV | Đo khoảng cách $|t_{speak} - t_{event}|$ |
| **Length Appropriateness** | Câu bình luận phát xong trước khi pha bóng kế tiếp diễn ra | Đo $D_{speak} \le D_{max}(k)$ trên toàn bộ chuỗi sự kiện |
| **Fluency & Naturalness** | Câu bình luận mượt mà, tự nhiên, không lặp lại rập khuôn | Đánh giá chủ quan bởi người nghe (Human Evaluation / MOS) |
| **Engagement** | Ngữ điệu và từ ngữ tạo cảm xúc phù hợp (phấn khích khi Goal, căng thẳng khi Foul) | Đánh giá chủ quan bởi người nghe |

### 5.2. Các Đánh đổi Cần Nhận thức (Trade-offs)

1. **Chi tiết vs Kịp thời:**
   * Câu bình luận chi tiết hơn (mô tả quỹ đạo bóng, tên cầu thủ, vị trí sân) thì dài hơn → dễ vi phạm D1 (ngân sách thời gian).
   * Câu bình luận ngắn gọn thì kịp nhịp nhưng kém sinh động.

2. **An toàn vs Phong phú:**
   * Sinh câu từ template cố định đảm bảo Zero Hallucination nhưng nhàm chán, lặp lại.
   * Sinh câu tự do bằng mô hình ngôn ngữ tạo ra đa dạng từ ngữ nhưng có nguy cơ sai sự thật hoặc nói điều không có trong dữ liệu.

3. **Phủ sóng vs Chọn lọc:**
   * Bình luận mọi sự kiện ($220.9$ sự kiện/trận) sẽ khiến bình luận liên hồi không ngớt, mệt mỏi.
   * Bình luận chọn lọc (chỉ các sự kiện quan trọng) tạo nhịp tự nhiên hơn nhưng đòi hỏi cơ chế **lọc ưu tiên sự kiện (Event Priority Filtering)**.

---

## 📌 PHẦN 6: KHÔNG GIAN QUYẾT ĐỊNH — CÁC VẤN ĐỀ TRỪU TƯỢNG CẦN GIẢI QUYẾT (DECISION SPACE)

---

### 6.0. MẠNG LƯỚI TƯƠNG HỖ VÀ GIAO THOA CỦA CÁC VẤN ĐỀ TRONG BÌNH LUẬN (COMMENTARY INTERCONNECTEDNESS WEB)

Các vấn đề phát hiện từ dữ liệu thực nghiệm SoccerNet-v2 (7 phần EDA) và [ambiguity.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/ambiguity.md) khi truyền qua tầng ngôn ngữ và âm thanh tạo nên một mạng lưới xung đột dây chuyền:

```mermaid
graph TD
    subgraph E1["Ràng Buộc Thời Gian & Âm Học (Temporal & Acoustic)"]
        CL["Chùm Biến Cố Dồn Dập (25% ≤ 3.6s)<br/>& Quan Hệ Nhân Quả Markov"]
        LP["Nghịch Lý Độ Dài Phát Âm<br/>(Tốc độ nói 2.5 từ/giây)"]
        AC["XUNG ĐỘT PHÁT THANH<br/>(Acoustic Collision / Audio Drift)"]
        CL --> AC
        LP --> AC
    end

    subgraph E2["Ràng Buộc Lựa Chọn & Phủ Sóng (Selection & Coverage)"]
        IB["Mất Cân Bằng Cực Đại (691:1)<br/>Ball Out chiếm 28.8% (31k lần)"]
        BG["Background Áp Đảo (87.7%)<br/>Động (In-play) vs Tĩnh (Dead-time)"]
        PS["Ô NHIỄM ÂM THANH HOẶC CHẾT SÓNG<br/>(Verbal Spam vs Dead Air)"]
        IB --> PS
        BG --> PS
    end

    subgraph E3["Ràng Buộc Tính Xác Thực & Thị Giác (Factual & Visual)"]
        LK["Lookahead Trễ của Extractor (1.5-3s)<br/>(Để phân biệt Shot vs Goal)"]
        NS["Mù Thị Giác (not shown 17.81%)<br/>Camera chiếu Replay, HLV, Ăn mừng"]
        HL["Ảo Giác Ngôn Ngữ (Hallucination)<br/>Mâu thuẫn Template vs LLM Tự Do"]
        TA["LỘ TRƯỚC HOẶC LỖI NHỊP THỜI GIAN<br/>(Spoiler Alert vs Lagging)"]
        LK --> TA
    end

    subgraph E4["Ràng Buộc Tự Sự & Ký Ức Diễn Ngôn (Narrative & Memory)"]
        AM["Mất Ký Ức Lời Bình (Discourse Amnesia)<br/>Sinh câu cô lập, lặp từ, quên thẻ phạt"]
        RP["Lặp Từ & Rập Khuôn Ngữ Pháp<br/>(Lexical & Structural Repetition)"]
        DC["ĐỨT GÃY MẠCH TỰ SỰ & NHẠM NHÍ<br/>(Discourse Disconnect & Robotic Fatigue)"]
        AM --> DC
        RP --> DC
    end

    %% Tương tác giao thoa liên nhóm
    AC --> PS
    TA -.->|"Ép nén thời gian sinh câu"| LP
    NS -.->|"Lừa mô hình mô tả sai hình ảnh"| HL
    IB -.->|"Bỏ sót sự kiện hiếm"| HL
    CL --> AM
    AM -.->|"Nhắc lại quá khứ làm dài câu"| LP
    AM -.->|"Quên thẻ/tỷ số gây sai sự thật"| HL
```

#### Ma trận cơ chế tác động chéo giữa các vấn đề trong module bình luận:

| Giao Thoa Giữa Các Vấn Đề | Cơ Chế Tác Động Tương Hỗ (Cross-Impact Mechanism) | Hậu Quả Thực Tế Đối Với Module Bình Luận |
| :--- | :--- | :--- |
| **[Chùm dồn dập $25\% \le 3.6\text{s}$] $\times$ [Tốc độ nói $2.5$ từ/s] $\times$ [Chuỗi Markov]** | Sự kiện $E_1$ và $E_2$ xảy ra cách nhau $0.5 - 1.5\text{s}$ (`Shot` $\to$ `Goal`, `Foul` $\to$ `Yellow card`). Phát âm câu cho $E_1$ mất tối thiểu $3\text{s}$. | Hai luồng âm thanh đè bẹp lên nhau (Audio Overlap), hoặc câu $E_2$ bị đẩy lùi chậm hàng chục giây (Audio Drift), lấn át các pha bóng kế tiếp. |
| **[Mất cân bằng nhãn] $\times$ [Tần suất `Ball out` $28.8\%$] $\times$ [Trải nghiệm nghe]** | Trung bình $1$ trận có $63.6$ lần bóng ra biên. Nếu sự kiện nào cũng bình luận, câu nói về bóng ra biên sẽ lặp đi lặp lại liên tục. | Người xem bị "tra tấn lỗ tai" bởi các câu bình luận rác vô nghĩa (Verbal Spam), làm lu mờ hoàn toàn các pha bóng hấp dẫn. |
| **[Extractor Lookahead $1.5-3.0\text{s}$] $\times$ [Ràng buộc đồng bộ thời gian C3]** | Để phân biệt `Shot on/off` vs `Goal`, Extractor phải chờ $2\text{s}$ sau cú sút. Nếu Commentary sinh câu ngay và phát sớm $\implies$ Lộ kết quả (Spoiler). Nếu chuẩn bị quá chậm $\implies$ Phát sau khi bóng vào lưới quá lâu. | Người xem bị mất hứng thú tột độ (biết trước tỷ số trước khi bóng lăn qua vạch vôi), hoặc cảm giác bình luận viên bị "chậm tiêu" (Lagging). |
| **[$87.7\%$ Background] $\times$ [Hai bản chất Động vs Tĩnh] $\times$ [Áp lực lấp khoảng trống]** | Nếu câm lặng suốt $87\%$ thời gian, trận đấu trở nên nguội ngắt ("chết sóng" / Dead Air). Nhưng nếu nói câu nối dài khi bóng đang sống ở giữa sân, một pha phản công chớp nhoáng có thể bùng nổ bất ngờ. | Câu bình luận nối nhảm bị cắt ngang thô bạo bởi tiếng hét bàn thắng, hoặc bình luận viên mải nói về thống kê mà bỏ lỡ pha phối hợp ghi bàn. |
| **[Mù thị giác `not shown` $17.81\%$] $\times$ [Camera quay cận cảnh/Replay]** | Khi có `Kick-off` sau bàn thắng ($72.6\%$ unshown), camera đang chiếu mặt HLV hoặc quay chậm. Extractor suy luận ra `Kick-off`. Nếu module bình luận lại nói: *"Cầu thủ chạm bóng giao bóng ở giữa sân..."*. | Lời bình luận mâu thuẫn trực tiếp với thị giác người xem (trên màn hình chỉ thấy mặt HLV đang ghi chép), tạo cảm giác máy móc ngô nghê và mất uy tín (Visual-Verbal Disconnect). |
| **[Ký ức diễn ngôn $\mathcal{H}_{<k}$] $\times$ [Khử trùng lặp từ vựng] $\times$ [Chuỗi dứt điểm dồn dập]** | Nếu không có bộ nhớ về 3 câu bình luận gần nhất, 3 cú sút liên tiếp trong 5 phút sẽ bị mô tả bằng cùng một khuôn mẫu (*"Cú sút rất nguy hiểm!"* lặp lại 3 lần). | Người nghe bị ức chế tột độ vì cảm giác bình luận viên AI là một chiếc đĩa hát hỏng lặp lại đơn điệu (Repetitive Cognitive Fatigue). |
| **[Ký ức thẻ phạt toàn trận] $\times$ [Biến cố `Foul` ở hiệp 2] $\times$ [Tính kịch tính tự sự]** | Khi cầu thủ phạm lỗi ở phút 75, nếu hệ thống không nhớ anh ta đã nhận thẻ vàng ở phút 20, câu bình luận chỉ nói chung chung *"Pha phạm lỗi"*. | Đánh mất hoàn toàn cơ hội đẩy cao trào cảm xúc kịch tính của nguy cơ nhận thẻ vàng thứ 2 biến thành thẻ đỏ trực tiếp, làm nghèo nàn hóa trải nghiệm thưởng thức thể thao. |
| **[Hồi tưởng tự sự quá khứ] $\times$ [Ngân sách thời gian phát âm D1]** | Việc lồng ghép ký ức diễn ngôn (*"như chúng ta đã thấy trong pha bóng trước đó..."*) khiến độ dài câu tăng thêm $8 - 12$ từ. | Dễ dẫn đến nguy cơ làm vỡ ngân sách thời gian $D_{\text{max}}(k)$, đè lấn lên pha bóng mới nếu không có cơ chế nén từ vựng thích ứng. |

---

### 6.1. HỆ THỐNG 8 VẤN ĐỀ TRỪU TƯỢNG CỐT LÕI (PRINCIPLED PROBLEM FORMULATION)

Tuân thủ nghiêm ngặt nguyên tắc **Problem Formulation** (không áp đặt thư viện/kiến trúc Tầng 3 cụ thể, làm rõ cấu trúc thực thể, gắn kết chặt chẽ ngữ nghĩa - thời gian - âm học và tư duy bản chất từng vấn đề), không gian quyết định của bài toán Commentary Generation hội tụ thành **8 vấn đề trừu tượng cốt lõi**:

---

#### 🎙️ Vấn đề FG1: Phân tầng ưu tiên sự kiện & Cơ chế nén lọc bão hòa tần suất (Event Priority Tiers & Saturation Suppression)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.2 thống kê tần suất biến cố cực đoan: Trung bình một trận đấu có $220.9$ sự kiện (cứ mỗi $25\text{s}$ có một sự kiện).
  * Trong đó, các sự kiện phụ mang tính thủ tục lặp lại áp đảo: `Ball out of play` có $31.810$ lần ($28.8\%$, trung bình $63.6$ lần/trận), `Throw-in` có $20.076$ lần ($18.2\%$, $40.2$ lần/trận).
  * Ngược lại, các sự kiện mang tính bước ngoặt và cảm xúc cực đại lại cực kỳ thưa thớt: `Goal` ($1.703$ lần, $1.5\%$), `Penalty` ($173$ lần, $0.15\%$), `Red card` ($55$ lần, $0.05\%$).
* **2. Tư duy bản chất (Lý thuyết thông tin & Giới hạn nhận thức thính giác):**  
  * **Lượng tin Shannon (Self-Information):** $I(E) = -\log_2 P(E)$. Một sự kiện xuất hiện $63$ lần/trận (`Ball out of play`) mang entropy thông tin cực thấp; sự kiện cả trận chỉ có $1-2$ lần (`Goal`, `Red card`) mang entropy thông tin cực đại.
  * Băng thông kênh thính giác con người (Auditory Bandwidth / Miller's Law) bị giới hạn nghiêm ngặt: người nghe chỉ có thể tiếp nhận $150 - 180$ từ/phút trong trạng thái thoải mái. Nếu bình luận mọi sự kiện, người nghe sẽ bị "tra tấn lỗ tai" bởi các câu bình luận rác vô nghĩa lặp đi lặp lại (Verbal Spam).
  * Bình luận thể thao không phải là bản ghi nhật ký hệ thống (telemetry log). Đó là bài toán **điều hướng chú ý có chọn lọc (Attentional Steering)** nhằm tối đa hóa tỷ lệ Tín hiệu trên Nhiễu (Signal-to-Noise Ratio) của luồng âm thanh.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 1A: Static Discrete Priority Tiers with Preemptive Interruption (Phân tầng rời rạc tĩnh & Chiếm quyền phát sóng):**
    * *Đặc trưng:* Phân chia 17 nhãn thành 4 tầng ưu tiên cố định:
      * *Tầng 1 — Sống còn (Critical - Preemptive):* `Goal`, `Penalty`, `Red card`, `Yellow->red card`. Luôn luôn phát, có quyền ngắt tức thì (kill switch) mọi câu bình luận cấp thấp đang đọc dở.
      * *Tầng 2 — Trọng tâm (Major):* `Shots on/off target`, `Yellow card`, `Direct free-kick`, `Foul` nguy hiểm. Được phát nếu kênh âm thanh rảnh.
      * *Tầng 3 — Tình huống phụ (Minor - Conditional):* `Corner`, `Offside`, `Clearance`, `Substitution`. Chỉ phát nếu khoảng trống thời gian $\Delta t_{\text{available}} \ge 4.0\text{s}$.
      * *Tầng 4 — Nền thông tin (Contextual Mute):* `Ball out of play`, `Throw-in`, `Kick-off`. Cấm tuyệt đối phát câu riêng biệt, chỉ đóng vai trò chuyển trạng thái trận đấu.
    * *Ưu điểm:* Cực kỳ tất định, an toàn tuyệt đối, độ trễ xử lý $\approx 0$.
    * *Thách thức:* Kém linh hoạt (một quả phạt góc ở phút $90+3$ trong trận chung kết lại bị đối xử ngang hàng với phạt góc ở phút thứ 10).
  * **Paradigm 1B: Dynamic Contextual Utility Scoring (Hàm tính điểm tiện ích ngữ cảnh động):**
    * *Đặc trưng:* Gán cho mỗi sự kiện một điểm số tiện ích phát thanh:
      $$U(E_k) = f(c_k, t_k, |\Delta \text{score}|, \text{zone}_k, \Delta t_{\text{since\_last\_speech}})$$
      Chỉ những sự kiện có $U(E_k) \ge \tau_{\text{broadcast}}$ mới kích hoạt phát sóng.
    * *Ưu điểm:* Cực kỳ tinh tế, thích ứng theo tính chất kịch tính của từng thời điểm trận đấu.
    * *Thách thức:* Phức tạp trong việc cân chỉnh ngưỡng $\tau_{\text{broadcast}}$, có rủi ro bỏ sót tình huống nếu tham số không tối ưu.
  * **Paradigm 1C: Hybrid Gated Cooldown Filter (Bộ lọc bão hòa tích hợp thời gian hồi Cooldown):**
    * *Đặc trưng:* Kết hợp phân tầng ưu tiên tĩnh với bộ đếm nguội thời gian: Mỗi lớp $c$ có một thời gian hồi $\tau_{\text{cooldown}}(c)$ (ví dụ: hai quả ném biên trong vòng $15\text{s}$ thì quả thứ hai bắt buộc phải câm lặng).
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Hệ thống bắt buộc phải triệt tiêu tối thiểu $80\%$ tần suất phát sóng độc lập của các sự kiện Tầng 4 (`Ball out`, `Throw-in`) và bảo đảm $100\%$ sự kiện Tầng 1 (`Goal`, `Cards`) có quyền chiếm dụng kênh phát sóng*. Việc hiện thực hóa bằng Rule-engine, Score-function hay State-machine là không gian tự do của Method Selection.

---

#### 🎙️ Vấn đề FG2: Gộp chùm sự kiện dồn dập & Dung hợp tự sự nhân quả Markov (Causal Narrative Fusion for Burst Clusters)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.5: $25\%$ sự kiện xảy ra cách nhau $\le 3.61\text{s}$ và $10\%$ cách nhau $\le 1.14\text{s}$.
  * [Part 4](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part4_variance_and_ambiguity_analysis.md) §4.5 chứng minh tính quy luật nhân quả: `Shots off target` $\xrightarrow{81.3\%}$ `Ball out of play`; `Foul` $\xrightarrow{11.2\%}$ `Yellow card`; `Penalty` $\xrightarrow{75.6\%}$ `Goal / Shots on target`.
  * Một câu bình luận ngắn phát âm mất tối thiểu $3 - 4\text{s}$. Nếu xử lý độc lập từng sự kiện: câu về `Foul` đang đọc được nửa chừng thì biến cố `Yellow card` đã ập đến. Hậu quả là hai luồng âm thanh đè bẹp lên nhau (Acoustic Collision) hoặc câu sau bị đẩy lùi chậm hàng chục giây (Audio Drift).
* **2. Tư duy bản chất (Ngữ pháp tự sự & Cấu trúc nhân quả):**  
  * Trong tâm lý ngôn ngữ học, chuỗi biến cố nhân quả sát sườn **không phải là các hành vi độc lập**, mà là **MỘT CỐT TRUYỆN ĐƠN NHẤT (Single Narrative Arc)** bao gồm: *Hành động nguyên nhân (Kinetic Cause) $\longrightarrow$ Kết quả / Chế tài (Outcome / Sanction)*.
  * Bình luận viên con người không bao giờ tường thuật như hai chiếc máy phát rời rạc: *"Cầu thủ phạm lỗi."* (nghỉ) *"Trọng tài rút thẻ vàng."*. Họ sẽ dung hợp thành một câu phức hợp nhân quả tự nhiên: *"Pha phạm lỗi rất nguy hiểm và trọng tài ngay lập tức rút thẻ vàng cảnh cáo!"*.
  * Do đó, bài toán đòi hỏi một **Bộ dung hợp tự sự nhân quả (Causal Narrative Fusion)**: Chuyển đổi một chùm biến cố thời gian $\mathcal{C} = \{E_1, E_2, \dots, E_m\}$ thành một đơn vị ngữ nghĩa tự sự phức hợp $\tilde{E}$.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 2A: Deterministic Macro-Event Aggregation (Gộp biến cố vĩ mô tất định bằng đồ thị nhân quả):**
    * *Đặc trưng:* Mở một cửa sổ gom cụm $\tau_{\text{cluster}} \in [2.0\text{s}, 4.0\text{s}]$. Tra cứu ma trận chuyển tiếp xác suất Markov $P(E_{k+1} \mid E_k)$. Nếu xác suất vượt ngưỡng liên kết nhân quả, cặp $(E_k, E_{k+1})$ được gộp thành một Macro-Event duy nhất mang nhãn liên hợp (ví dụ: `Foul_With_YellowCard`, `Shot_Off_Target_Out`).
    * *Ưu điểm:* Cực kỳ tất định, cấu trúc slot dữ liệu đầu ra rõ ràng, loại bỏ triệt để rủi ro xung đột âm thanh.
    * *Thách thức:* Cần định nghĩa không gian nhãn liên hợp bao trùm các biến thể trong đồ thị Markov.
  * **Paradigm 2B: Latent Sequence-Conditioned Fusion (Dung hợp ngữ nghĩa tiềm ẩn qua điều kiện hóa chuỗi):**
    * *Đặc trưng:* Truyền trực tiếp toàn bộ chuỗi sự kiện trong cửa sổ $\tau_{\text{cluster}}$ vào bộ sinh văn bản dưới dạng chuỗi các tokens điều kiện $[\text{Event}_1, \Delta t, \text{Event}_2]$. Mô hình ngôn ngữ tự động sinh ra câu phức liên kết các hành động.
    * *Ưu điểm:* Câu văn có độ linh hoạt tự nhiên rất cao, thể hiện phong phú các liên từ nối (nhưng, và, rồi, lập tức).
    * *Thách thức:* Đòi hỏi kiểm soát ngân sách độ dài gắt gao hơn; có nguy cơ mô hình tập trung quá nhiều vào sự kiện đầu mà làm mờ nhạt sự kiện sau.
  * **Paradigm 2C: Asynchronous Event Preemption with Sentence Splicing (Ngắt câu và nối tiếp bất đồng bộ):**
    * *Đặc trưng:* Phát câu bình luận cho sự kiện 1 ngay lập tức. Nếu sự kiện 2 xuất hiện trong khi đang phát, chèn âm thanh chuyển tiếp (ví dụ: *"...và đó là..."*, *"...nhưng không..."*) và nối tiếp vào câu bình luận sự kiện 2.
    * *Thách thức:* Cực kỳ khó khăn ở tầng tổng hợp âm thanh TTS; câu nói dễ bị gãy nhịp, giật cục và gây phản cảm cho người nghe.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Mọi cụm sự kiện có $\Delta t \le 3.6\text{s}$ và có liên kết Markov $P(E_{k+1} \mid E_k) \ge 0.10$ BẮT BUỘC phải được hợp nhất thành một đơn vị tự sự duy nhất trước khi đưa sang tầng sinh câu, cấm tuyệt đối phát sinh hai luồng câu độc lập đè lấn nhau*.

---

#### 🎙️ Vấn đề FG3: Kiểm soát ngân sách thời gian phát âm thích ứng đa tầng (Adaptive Time-Budgeted Decoding)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.5: Khoảng cách giữa các sự kiện biến thiên từ $0.5\text{s}$ đến hơn $60\text{s}$ (trung vị $8.74\text{s}$).
  * Tốc độ phát âm tiếng Việt chuẩn của người đọc thể thao: $r_{\text{speech}} \approx 2.5 - 3.0$ từ/giây.
  * Ràng buộc D1 quy định: Câu bình luận phải kết thúc trước khi pha bóng kế tiếp diễn ra. Nếu một câu bình luận dài $15$ từ được sinh ra trong khi khoảng trống khả dụng chỉ có $2\text{s}$, câu nói sẽ đè lên pha bóng tiếp theo suốt $3\text{s}$ sau đó.
* **2. Tư duy bản chất (Ràng buộc thời gian thực cứng của sóng phát thanh):**  
  * Luồng âm thanh trên sóng truyền hình/radio là **tín hiệu thời gian liên tục đơn hướng (Continuous Unicast Time-Stream)**: Một từ ngữ khi đã cất lên tai người nghe thì **không thể thu hồi hay tua lướt**.
  * Do đó, độ dài câu bình luận **không phải là một biến tự do**, mà là **nghiệm của bài toán tối ưu hóa có ràng buộc bất đẳng thức cứng**:
    $$D_{\text{speak}}(W) \le D_{\text{max}}(k) = t_{k+1} - t_{\text{speak}} - \delta_{\text{guard}}$$
    $$N_{\text{max\_tokens}}(k) = \max\left(3, \left\lfloor D_{\text{max}}(k) \times r_{\text{speech}} \right\rfloor\right)$$
    với $\delta_{\text{guard}} \approx 0.5\text{s}$ là khoảng đệm an toàn để tai người nghe kịp nghỉ giữa hai pha bóng.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 3A: Multi-Tier Lexical Density Compression (Nén từ vựng phân tầng 3 cấp độ):**
    * *Đặc trưng:* Phân luồng câu sinh ra thành 3 tầng nén từ vựng tùy theo giá trị $D_{\text{max}}$:
      1. *Tầng Khẩn cấp (Urgent Flash - $D_{\text{max}} \le 2.0\text{s} \implies N \le 5$ từ):* Sử dụng các thốt từ đanh thép: *"Không vàooo!"*, *"Rất nguy hiểm!"*, *"Thẻ vàng rồi!"*, *"Cú sút rất căng!"*.
      2. *Tầng Tiêu chuẩn (Standard Play-by-play - $2.0\text{s} < D_{\text{max}} \le 5.0\text{s} \implies N \in [6, 14]$ từ):* Cấu trúc câu chuẩn mực đầy đủ chủ ngữ - vị ngữ - vị trí: *"Pha dứt điểm rất căng của đội chủ nhà ngay sát vạch 16m50!"*.
      3. *Tầng Mở rộng (Extended Narrative - $D_{\text{max}} > 5.0\text{s} \implies N \ge 15$ từ):* Bổ sung nhận định, bối cảnh tâm lý và thống kê mở rộng (thường kích hoạt sau bàn thắng hoặc bóng chết kéo dài).
    * *Ưu điểm:* Kiểm soát thời lượng cực kỳ trực diện, bảo đảm câu văn không bao giờ bị cắt cụt vô duyên.
  * **Paradigm 3B: Length-Conditioned Constrained Decoding (Giải mã có điều kiện hóa độ dài mục tiêu):**
    * *Đặc trưng:* Nhúng trực tiếp token ràng buộc độ dài $[L_{\text{target}} = N_{\text{max}}]$ vào prompt đầu vào của bộ sinh ngôn ngữ, kết hợp hàm phạt độ dài (Length-Penalty) trong thuật toán Beam Search để ép mô hình kết thúc câu đúng ngân sách.
    * *Ưu điểm:* Cho phép câu văn được uốn nắn mềm dẻo theo bất kỳ độ dài mong muốn nào.
  * **Paradigm 3C: Dynamic TTS Speech-Rate Modulation (Điều biến tốc độ đọc TTS thích ứng):**
    * *Đặc trưng:* Cho phép khâu sinh văn bản có dung sai độ dài nhất định, sau đó tầng TTS tự động co giãn tốc độ đọc $r_{\text{speech}} \in [0.9\times, 1.35\times]$ để ép file âm thanh vừa khít khoảng trống thời gian.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Tỷ lệ vi phạm ngân sách phát âm (Speaking Budget Violation Rate) trên toàn bộ trận đấu phải $\le 1\%$*. Bước Method Selection có toàn quyền lựa chọn áp dụng nén từ vựng ở tầng văn bản (3A, 3B) hay điều biến tốc độ ở tầng TTS (3C), hoặc kết hợp cả hai.

---

#### 🎙️ Vấn đề FG4: Phân định Background Động vs Tĩnh & Chiến lược ngắt nghỉ âm thanh (Dynamic Silence vs Dead-Time Gap-Filling)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.2: $87.73\%$ thời lượng video là Background (không thuộc 17 sự kiện trọng tâm).
  * [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.3 HT2.2 chỉ ra bản chất đối lập sâu sắc của hai trạng thái Background:
    1. *Background Động (In-play Non-Event):* Bóng đang sống, cầu thủ đang ban bật, tranh chấp ở khu vực giữa sân. Pha bóng tấn công có thể bùng nổ bất ngờ bất cứ giây nào.
    2. *Background Tĩnh (Dead-time Non-Event):* Bóng chết hoàn toàn (cầu thủ chấn thương nằm sân, bóng ra biên chờ ném, chuẩn bị thay người, bóng chuẩn bị phát lên).
* **2. Tư duy bản chất (Thẩm mỹ phát thanh thể thao & Giá trị của Khoảng lặng):**  
  * **Im lặng là một thành tố nghệ thuật của phát thanh (Silence as an Acoustic Feature):** Tiếng hò reo của khán giả, tiếng giày nện cỏ, tiếng bóng đập, tiếng còi trọng tài chính là "hơi thở sống động" của trận đấu. Việc bình luận liên hồi không ngớt là sai lầm thẩm mỹ nghiêm trọng.
  * Khi bóng đang trong pha phối hợp sống (In-play), bình luận viên **phải im lặng chủ động** để nhường sự chú ý cho màn hình và sẵn sàng bùng nổ khi có biến cố.
  * Ngược lại, khi bóng chết kéo dài (Dead-time $> 6\text{s}$), nếu câm lặng quá lâu sẽ gây cảm giác "chết sóng" (Dead Air / Transmission Dropout), làm người xem hoang mang tưởng mất tiếng. Khi đó mới là lúc kích hoạt các câu nối (Gap-filling) về tỷ số, thời gian, phong độ cầu thủ.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 4A: Rule-Based Match State Machine (Máy trạng thái trận đấu dựa trên biến cố biên):**
    * *Đặc trưng:* Hệ thống chuyển sang trạng thái `DEAD_TIME` ngay khi nhận diện các sự kiện kết thúc pha bóng (`Ball out of play`, `Foul`, `Goal`, `Substitution`). Hệ thống chuyển ngược lại trạng thái `IN_PLAY` khi có sự kiện tái khởi động (`Throw-in`, `Free-kick`, `Kick-off`, `Goal-kick`).
      * Ở trạng thái `IN_PLAY` $\implies$ Kích hoạt **Chế độ Im Lặng Chủ Động (Active Silence Mode)**: Không sinh câu nối.
      * Ở trạng thái `DEAD_TIME` kéo dài quá ngưỡng $\tau_{\text{gap\_trigger}} \ge 6.0\text{s}$ $\implies$ Kích hoạt **Chế độ Sinh Câu Nối Ngữ Cảnh (Contextual Gap-Filling Mode)**.
    * *Ưu điểm:* Cực kỳ mạch lạc, hoàn toàn bám sát luật bóng đá.
  * **Paradigm 4B: Visual Kinetic Motion Energy Gating (Đóng mở cổng theo năng lượng chuyển động thị giác):**
    * *Đặc trưng:* Giám sát vector năng lượng chuyển động thị giác của video $E_{\text{motion}}(t)$. Khi $E_{\text{motion}}$ duy trì dưới ngưỡng thấp trong thời gian dài (cầu thủ đi bộ, đứng im, nhịp bóng dừng) $\implies$ Kích hoạt Gap-filling bất kể trạng thái sự kiện.
  * **Paradigm 4C: Two-Role Commentary System (Mô hình phân vai Bình luận viên chính vs Bình luận viên phụ):**
    * *Đặc trưng:* Phân vai trò rõ ràng: Agent chính chuyên trách Play-by-play (chỉ lên tiếng khi có biến cố nóng); Agent phụ chuyên trách Gap-filling (chỉ lên tiếng khi trận đấu tạm dừng để cung cấp thông tin bên lề).
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Tuyệt đối cấm sinh câu nối Gap-filling dài dòng khi trận đấu đang ở trạng thái bóng sống (In-play)*. Bộ chuyển đổi trạng thái phải phân định rõ ràng giữa hai miền này.

---

#### 🎙️ Vấn đề FG5: Điều phối phát thanh chống Spoiler và chống Trễ nhịp (Anti-Spoil & Anti-Lag Temporal Alignment)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * Để phân biệt cú sút thành bàn (`Goal`) vs sút trúng đích bị đẩy ra (`Shots on target`) vs sút ra ngoài (`Shots off target`), Event Extractor cần độ trễ Lookahead $[1.5\text{s}, 3.0\text{s}]$ sau cú sút (Vấn đề FE3).
  * Nhờ **Giả định B1 (Vùng đệm 5 phút)**, hệ thống biết trước kết quả này trước khi khán giả xem truyền hình tới 5 phút.
  * **Hiểm họa Đổi vai (Spoiler vs Lagging Dilemma):**
    * *Hiểm họa Spoiler:* Nếu câu bình luận *"Vàoooo!"* được phát sớm dù chỉ $0.5\text{s}$ trước khi quả bóng lăn qua vạch vôi trên màn hình người xem, toàn bộ cảm xúc hồi hộp, bất ngờ và kích tính bị phá hủy hoàn toàn.
    * *Hiểm họa Lagging:* Nếu câu bình luận phát trễ quá $0.8\text{s}$ sau khi bóng đã vào lưới, khán giả sẽ cảm thấy bình luận viên bị "chậm tiêu" và mất hứng.
* **2. Tư duy bản chất (Tâm lý học về sự hồi hộp & Độ trễ nhận thức sinh học):**  
  * Sức hấp dẫn tối thượng của thể thao truyền hình là **sự bất định chưa ngã ngũ (Uncertainty of Outcome)**. Người xem trải qua quá trình: *Kỳ vọng (Expectation) $\to$ Căng thẳng (Suspense) $\to$ Giải tỏa / Bùng nổ (Resolution)*.
  * Bình luận viên con người thực tế có độ trễ nhận thức thị giác và thời gian phản xạ tự nhiên: $\Delta t_{\text{human\_reaction}} \approx 250 - 350\text{ms}$ kể từ khi mắt thấy bóng qua vạch vôi đến khi mở miệng hô.
  * Do đó, mốc kích hoạt phát sóng lý tưởng không phải là thời điểm cú sút, mà là:
    $$t_{\text{speak}} = t_{\text{visual\_resolution\_on\_screen}} + \Delta t_{\text{human\_reaction}}$$
* **3. Không gian giải pháp trừu tượng (2 Paradigms phân định rạch ròi):**
  * **Paradigm 5A: Deterministic Absolute Playback Dispatcher (Bộ điều phối phát sóng tuyệt đối theo mốc thị giác):**
    * *Đặc trưng:* Tận dụng toàn bộ vùng đệm 5 phút để hoàn tất suy luận sự kiện, sinh văn bản và tổng hợp file âm thanh TTS trước thời hạn. Đóng gói file âm thanh kèm một nhãn thời gian phát tuyệt đối $t_{\text{speak}}$. Khi luồng video phát đến frame tương ứng với $t_{\text{speak}}$, bộ điều phối kích hoạt phát file âm thanh.
    * *Ưu điểm:* Khử triệt để mọi rủi ro về độ trễ tính toán runtime; bảo đảm độ đồng bộ chính xác đến mức frame ($40\text{ms}$).
  * **Paradigm 5B: Two-Phase Progressive Suspense Narration (Tự sự hồi hộp tiến trình 2 pha):**
    * *Đặc trưng:* 
      * *Pha 1 (Tại thời điểm sút $t_0$):* Phát ngay một câu ngắn mô tả hành động sút: *"Cú sút rất căăăng..."* (thời lượng $\approx 1.2\text{s}$).
      * *Pha 2 (Tại thời điểm bóng chạm lưới $t_{\text{net}}$):* Nối tiếp ngay kết quả: *"...vàooooo!"* hoặc *"...nhưng bóng đi chệch cột dọc!"*.
    * *Ưu điểm:* Tái hiện hoàn hảo trải nghiệm thót tim của bình luận thể thao trực tiếp.
    * *Thách thức:* Đòi hỏi tính toán ngân sách thời gian cực kỳ nghiêm ngặt giữa Pha 1 và Pha 2 để không bị hụt hơi hoặc đè lấn nhau.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Sai số đồng bộ thời gian $|t_{\text{speak}} - (t_{\text{visual}} + \Delta t_{\text{reaction}})|$ không được vượt quá $200\text{ms}$*. Cấm tuyệt đối phát tín hiệu âm thanh kết quả trước khi hành động tương ứng hiển thị trên màn hình người xem.

---

#### 🎙️ Vấn đề FG6: Kiểm soát ảo giác tuyệt đối bằng Sinh câu có ràng buộc (Constrained Generation & Zero Hallucination)

* **1. Hiện tượng thực tế:**  
  * Ràng buộc D2 quy định nghiêm ngặt: **Zero Hallucination — Tuyệt đối không được bịa đặt sự thật, thà im lặng còn hơn nói sai**.
  * Các hình thức ảo giác chí mạng trong bình luận bóng đá:
    * *Ảo giác thực thể:* Tự bịa tên cầu thủ, đọc nhầm đội bóng, bịa tên trọng tài.
    * *Ảo giác trạng thái sự kiện:* Sút trúng xà ngang ra ngoài nhưng lại hô bàn thắng; thẻ vàng lại hô thẻ đỏ trực tiếp.
    * *Ảo giác không gian:* Va chạm giữa sân lại miêu tả là phạm lỗi trong vòng cấm địa.
* **2. Tư duy bản chất (Lý thuyết ngôn ngữ học có căn cứ & Phép chiếu bảo toàn chân trị):**  
  * Câu bình luận văn bản $W$ phải là một ánh xạ được bảo toàn chân trị (Truth-Preserving Projection) từ tuple sự kiện đã được kiểm chứng $\mathcal{E}_k = (t_k, c_k, s_k, \text{zone}_k, \text{team}_k)$:
    $$\forall w \in W, \quad \text{FactualClaims}(w) \subseteq \text{VerifiedFacts}(\mathcal{E}_k, \mathcal{S}_t)$$
  * Bất kỳ một khẳng định thực tế nào trong câu bình luận không có căn cứ từ $\mathcal{E}_k$ hoặc trạng thái trận đấu $\mathcal{S}_t$ đều bị coi là lỗi ảo giác nghiêm trọng.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 6A: Pure Symbolic Slot-Filling & Template Grammar Engine (Điền khung mẫu ký hiệu tất định $100\%$):**
    * *Đặc trưng:* Xây dựng cây ngữ pháp mẫu câu chuyên nghiệp cho từng lớp sự kiện kèm các biến thể vị trí, đội bóng, tính chất. Điền giá trị từ tuple $\mathcal{E}_k$ vào các slot trống.
    * *Ưu điểm:* $100\%$ Zero Hallucination, tốc độ tính toán tính bằng micro-giây, bảo đảm an toàn tuyệt đối về mặt pháp lý và thông tin.
    * *Thách thức:* Cần kho mẫu phong phú để tránh cảm giác rập khuôn, nhàm chán sau nhiều trận đấu.
  * **Paradigm 6B: Constrained Neural Decoding with Entity Masking (Giải mã nơ-ron có ràng buộc cứng & Che mặt nạ thực thể):**
    * *Đặc trưng:* Sử dụng mô hình ngôn ngữ (SLM) để sinh câu mượt mà và đa dạng, nhưng áp dụng cơ chế Constrained Beam Search / Grammar Guidance:
      * Khóa chặt không gian từ vựng (Vocabulary Masking) tại các vị trí thực thể: chỉ cho phép lấy từ tập thực thể đã được xác thực trong $\mathcal{E}_k$.
      * Tích hợp bộ kiểm định logic chéo (Cross-Verification Guardrail) kiểm tra đối chiếu văn bản sinh ra với nhãn gốc trước khi xuất sang TTS.
    * *Ưu điểm:* Câu văn cực kỳ tự nhiên, phong phú nhưng vẫn bảo đảm không bịa đặt thực thể.
  * **Paradigm 6C: Retrieval-Augmented Paraphrasing (Truy xuất câu bình luận thực tế & Thay thế slot):**
    * *Đặc trưng:* Truy xuất từ kho dữ liệu bình luận bóng đá thực tế câu có ngữ cảnh tương đồng $(c_k, \text{zone}_k)$, sau đó áp dụng phép thế slot chuẩn xác.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Tiêu chuẩn chấp nhận: *Tỷ lệ sai lệch sự thật (Factual Error Rate) $= 0\%$*. Bước Method Selection có thể lựa chọn giải pháp thuần ký hiệu (6A) cho giai đoạn đầu để an toàn tuyệt đối, hoặc mở rộng sang giải mã ràng buộc (6B) khi cần tăng tính sinh động.

---

#### 🎙️ Vấn đề FG7: Hiệu chỉnh cảm xúc đa chiều từ động học video & Bối cảnh trận đấu (Multi-Dimensional Emotional Calibration)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 5](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) §5.2 đo đạc năng lượng chuyển động pixel thực tế:
    * `Goal`: Năng lượng bùng nổ gấp đôi ($2\times$) sau biến cố.
    * `Red card`: Năng lượng xô xát, vây quanh trọng tài kéo dài gấp $2.58\times$.
    * `Corner`: Căng thẳng dồn nén trước pha bóng (lệch tiền).
  * [Part 1-2](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part1_part2_analysis.md) §2.3: Hiệp 2 dồn dập, quyết liệt và nhiều thẻ phạt hơn hiệp 1. Phút $88$ khi tỷ số đang hòa $1-1$ có sức nặng tâm lý hoàn toàn khác phút thứ $12$.
  * Một câu bình luận dù đúng sự thật nhưng đọc bằng giọng đều đều, vô cảm ("flat robotic voice") sẽ phá hủy hoàn toàn bầu không khí thể thao.
* **2. Tư duy bản chất (Tính toán cảm xúc trong phát thanh thể thao - Affective Sports Broadcasting):**  
  * Cảm xúc của bình luận viên không phải là một nhãn phân loại tĩnh (vui/buồn), mà là một **vector trạng thái đa chiều liên tục**:
    $$\mathbf{e} = (\text{Intensity}, \text{Valence}, \text{Arousal}) \in [0, 1]^3$$
  * Vector cảm xúc này tác động đồng thời lên hai tầng biểu đạt:
    1. *Tầng lựa chọn ngôn từ (Lexical Tone):* Sử dụng thốt từ, mức độ cảm thán, dấu chấm than trong câu văn.
    2. *Tầng tham số âm học (Acoustic Control Parameters):* Điều khiển trực tiếp cao độ giọng (Pitch), độ vang (Energy), và tốc độ đọc (Speech Rate) của module TTS.
* **3. Không gian giải pháp trừu tượng (2 Paradigms phân định rạch ròi):**
  * **Paradigm 7A: Rule-Based Contextual Affect Mapping (Bảng ánh xạ cảm xúc theo luật bối cảnh):**
    * *Đặc trưng:* Vector $\mathbf{e}$ được tính toán bằng hàm kết hợp rời rạc:
      $$\mathbf{e} = \text{BaseEmotion}(c_k) \times \mu(\text{Time}, |\Delta \text{Score}|)$$
      Ví dụ: `Goal` có BaseIntensity $= 1.0$; nếu xảy ra ở hiệp 2 trong thế trận rượt đuổi tỷ số thì hệ số kích động $\mu = 1.3$.
    * *Ưu điểm:* Dễ cài đặt, dễ kiểm soát, không tốn tài nguyên tính toán.
  * **Paradigm 7B: Multimodal Kinetic-Contextual Fusion (Dung hợp đa phương thức Động học - Bối cảnh):**
    * *Đặc trưng:* Kết hợp tín hiệu bối cảnh trận đấu với đặc trưng năng lượng chuyển động pixel thực tế $E_{\text{motion}}(t)$ trích xuất từ video:
      $$\text{Arousal} = \sigma\left( \alpha \cdot E_{\text{motion\_post}} + \beta \cdot \text{MatchStakes}(t, \Delta \text{score}) + \gamma \cdot \text{BaseArousal}(c_k) \right)$$
    * *Ưu điểm:* Phản ánh chân thực độ cuồng nhiệt của pha bóng thực tế (ví dụ: một cú sút bóng trúng xà ngang khiến cả khán đài ồ lên sẽ có năng lượng kích động cao hơn cú sút nhẹ nhàng bị thủ môn ôm gọn).
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Module Commentary bắt buộc phải cung cấp vector cảm xúc $\mathbf{e}$ kèm theo văn bản để làm tham số điều biến cho module TTS*.

---

#### 🎙️ Vấn đề FG8: Tự sự chuyển giao trạng thái cho các sự kiện không hiển thị trên hình ảnh (`not shown` $17.81\%$)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * [Part 7](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part7_unshown_and_visual_blindness_analysis.md) chỉ ra hiện tượng mù thị giác: $17.81\%$ sự kiện diễn ra ngoài tầm nhìn của camera truyền hình ($72.6\%$ `Kick-off`, $54.5\%$ `Clearance`, $45.5\%$ `Indirect free-kick`).
  * Tại thời điểm đó, máy quay truyền hình đang chiếu cận cảnh gương mặt HLV, cầu thủ ăn mừng, khán đài hoặc chiếu pha quay chậm Replay.
* **2. Tư duy bản chất (Ký hiệu học truyền hình & Tránh ngắt kết nối Thị giác - Âm thanh):**  
  * Khán giả truyền hình tiếp nhận sự kiện đồng thời qua hai giác quan: Mắt thấy (Visual) và Tai nghe (Auditory).
  * Nếu tai nghe thấy: *"Rayo Vallecano chạm bóng giao bóng ở vòng tròn giữa sân"* trong khi mắt chỉ nhìn thấy khuôn mặt HLV Zidane đang cau mày ghi chép $\implies$ Xảy ra hiện tượng **Ngắt kết nối Thị giác - Âm thanh (Visual-Verbal Disconnect)**, khiến người xem cảm thấy hệ thống AI đang "nói mò, không nhìn màn hình".
  * Bình luận viên con người xử lý tình huống này bằng cách: **Không tường thuật hành vi cơ học vô hình**, mà đưa ra **Lời bình chuyển giao trạng thái thủ tục trận đấu (Procedural State-Transition Narration)** hoặc tập trung mô tả cảm xúc của nhân vật đang hiển thị trên màn hình.
* **3. Không gian giải pháp trừu tượng (2 Paradigms phân định rạch ròi):**
  * **Paradigm 8A: Procedural State-Transition Narration (Thông báo chuyển giao thủ tục trận đấu):**
    * *Đặc trưng:* Khi nhận được cờ $\text{vis}_k = \text{"not shown"}$, hệ thống chuyển đổi mẫu câu sang thông báo kết quả chuyển giao:
      * Thay vì: *"Cầu thủ chạm bóng giao bóng ở giữa sân..."* $\implies$ Nói: *"Sau bàn thắng mở tỷ số, trận đấu đã được tiếp tục trở lại!"*.
      * Thay vì: *"Hậu vệ vung chân phá bóng trong vòng cấm..."* $\implies$ Nói: *"Bóng đã được giải nguy an toàn cho khung thành của đội khách!"*.
    * *Ưu điểm:* Tuyệt đối hòa hợp với nhận thức của khán giả, xóa bỏ hoàn toàn cảm giác "lạc quẻ" giữa lời nói và hình ảnh.
  * **Paradigm 8B: Screen-Grounded Dual Commentary (Bình luận bám chặt nội dung hiển thị trên màn hình):**
    * *Đặc trưng:* Nhận diện nội dung đang hiển thị trên màn hình (Replay hay Cận cảnh HLV) để bình luận trực tiếp: *"Hãy cùng nhìn lại pha quay chậm bàn thắng vừa rồi..."* hoặc *"Nét mặt đầy đăm chiêu của vị huấn luyện viên trưởng"*.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Khi nhận cờ `"visibility": "not shown"` từ Event Extractor (Vấn đề FE8), module Commentary tuyệt đối KHÔNG sinh câu mô tả hành vi động học cục bộ, mà bắt buộc phải chuyển sang chế độ Tự sự Chuyển giao Trạng thái*.

---

#### 🎙️ Vấn đề FG9: Quản trị Ký ức Diễn ngôn & Tính Liên kết Tự sự Đa tầng (Hierarchical Discourse Memory & Narrative Continuity)

* **1. Hiện tượng thực tế & Bằng chứng thực nghiệm:**  
  * **Hội chứng "Mất trí nhớ" (Amnesia Effect) của các mô hình sinh lời bình truyền thống:** Các nghiên cứu SOTA hiện tại (như SoccerNet-Caption CVPRW 2023, OPPO DVC 2024) đều tiếp cận bài toán dưới dạng *Single-anchored Dense Video Captioning*: Cắt từng clip video $30 - 45\text{s}$ độc lập và đưa vào mô hình sinh ra một câu caption đơn lẻ.
  * Hậu quả khi áp dụng vào một trận đấu thực tế kéo dài 90 phút:
    * *Hiện tượng lặp từ và khuôn mẫu (Lexical & Syntactic Repetition):* Khi đội bóng dồn ép liên tục có 4 cú sút trong 10 phút, mô hình sinh 4 câu giống hệt nhau: *"Cú dứt điểm rất nguy hiểm từ ngoài vòng cấm!"*. Người nghe trải qua cảm giác mệt mỏi nhận thức (Repetitive Cognitive Fatigue) vì phát thanh viên nghe như một chiếc đĩa hát bị xước.
    * *Hiện tượng gọi tên lặp lại máy móc (Mechanical Anaphora):* Câu 1: *"Bruno Fernandes chuyền bóng cho Rashford"*. Câu 2 (ngay sau đó 3 giây): *"Rashford dứt điểm trúng người hậu vệ"*. Bình luận viên con người sẽ nói: *"tiền đạo này dứt điểm ngay"* hoặc *"cầu thủ người Anh vung chân"*.
    * *Hiện tượng đứt gãy mạch tự sự & quên chế tài (Sanction Amnesia):* Cầu thủ A nhận thẻ vàng ở phút 18. Đến phút 72, anh ta phạm lỗi nguy hiểm. Vì không có ký ức, mô hình chỉ thốt lên: *"Pha phạm lỗi nguy hiểm!"*, bỏ lỡ hoàn toàn điểm rơi kịch tính tột cùng của trận đấu: nguy cơ cầu thủ này phải nhận thẻ vàng thứ hai biến thành thẻ đỏ trực tiếp rời sân!
* **2. Tư duy bản chất (Lý thuyết biểu diễn diễn ngôn - Discourse Representation Theory & Cấu trúc Tự sự):**  
  * Bình luận bóng đá không phải là một chuỗi các nhãn dán rời rạc độc lập (i.i.d events). Đó là một **diễn ngôn tự sự liên tục (Continuous Narrative Discourse)**:
    $$P(W_k \mid \mathcal{E}_k) \quad \ll \quad P\Big(W_k \;\Big|\; \mathcal{E}_k, \; \mathcal{H}_{<k}\Big)$$
  * Trong tâm lý ngôn ngữ học, trí nhớ của bình luận viên được tổ chức thành **hai tầng phân cấp (Two-Tier Memory Architecture)**:
    1. *Tầng 1 — Trí nhớ Làm việc Cục bộ (Local Discourse Working Memory — Ngắn hạn, 3-5 câu gần nhất, $\Delta t \le 60\text{s}$):*
       * Lưu trữ: Các thực thể (cầu thủ, đội bóng) vừa được nhắc tên, các liên từ vừa sử dụng, các mẫu câu vừa xuất hiện.
       * Chức năng: Giải quyết phép chiếu đại từ (Anaphora/Coreference), ép đa dạng hóa từ vựng (Lexical Diversity), tạo liên kết mạch lạc (*"lại là anh ấy"*, *"sau pha bỏ lỡ vừa rồi..."*).
    2. *Tầng 2 — Bảng Cái Tự Sự Trận Đấu (Episodic Match Ledger — Dài hạn, toàn bộ 90 phút):*
       * Lưu trữ: Trạng thái thẻ phạt của 22 cầu thủ, danh sách cầu thủ đã ghi bàn, số lần dứt điểm tích lũy của từng đội, các mốc thời gian bước ngoặt.
       * Chức năng: Cung cấp bối cảnh lịch sử có trọng lượng, phát hiện các xu hướng thế trận (Momentum Shifts: *"đây là cú sút thứ năm liên tiếp của đội chủ nhà"*), kích hoạt cảnh báo chế tài tích lũy.
* **3. Không gian giải pháp trừu tượng (3 Paradigms phân định rạch ròi):**
  * **Paradigm 9A: Hierarchical Discourse Cache & Structured Match Ledger (Bộ đệm diễn ngôn cục bộ & Bảng cái sự kiện có cấu trúc):**
    * *Đặc trưng:* Tách biệt rạch ròi giữa Ký ức Ngắn hạn và Ký ức Dài hạn dưới dạng cấu trúc dữ liệu tường minh:
      * *Bộ đệm diễn ngôn (Discourse Cache - FIFO 3 slots):* Lưu $(W_{k-1}, \text{Entities}_{k-1}, \text{SyntaxTemplate}_{k-1})$. Khâu sinh câu tra cứu bộ đệm để: (a) Cấm chọn lại mẫu cú pháp vừa dùng; (b) Tự động thay thế tên thực thể bằng đại từ nếu khoảng cách phát biểu $< 15\text{s}$.
      * *Bảng cái trận đấu (Match Ledger):* Một bảng Key-Value theo dõi: $\{\text{PlayerID}: \{\text{yellow\_cards}: 1, \text{fouls}: 2, \text{shots}: 3\}\}$. Khi sự kiện $\mathcal{E}_k$ kích hoạt, tra cứu bảng cái để bổ sung cờ thuộc tính bối cảnh (Contextual Flags: `is_on_yellow_card = True`, `shot_count = 3`).
    * *Ưu điểm:* Cực kỳ nhẹ (zero GPU overhead), bảo đảm $100\%$ tính tất định, không bao giờ sinh ảo giác về tỷ số hoặc thẻ phạt.
    * *Thách thức:* Đòi hỏi thiết kế luật thay thế đại từ và luật kích hoạt bối cảnh công phu.
  * **Paradigm 9B: Recurrent Discourse Memory Vector / Latent State Tracking (Vector trạng thái ẩn truy hồi qua chuỗi biến cố):**
    * *Đặc trưng:* Duy trì một vector trạng thái ẩn $\mathbf{h}_k = \text{RNN}(\mathbf{h}_{k-1}, \mathbf{z}_k)$ tích lũy thông tin qua từng câu bình luận đã phát. Vector $\mathbf{h}_k$ được đưa trực tiếp vào làm vector điều kiện (conditioning context) cho bộ giải mã ngôn ngữ nơ-ron (SLM Decoder).
    * *Ưu điểm:* Cho phép mô hình tự học sự biến đổi nhịp điệu và ngữ khí tự nhiên mềm dẻo.
    * *Thách thức:* Khó kiểm soát giải thích (Black-box), có nguy cơ trôi dạt ngữ nghĩa (semantic drift) hoặc quên dần các biến cố xa sau 45 phút.
  * **Paradigm 9C: Retrieval-Augmented Match Episodic Context (RAG dựa trên bộ nhớ sự kiện và lời bình):**
    * *Đặc trưng:* Toàn bộ chuỗi câu bình luận và sự kiện trong quá khứ được lưu vào một cơ sở dữ liệu ngữ cảnh (Episodic Context Store). Khi sự kiện $E_k$ xuất hiện, truy xuất top-$k$ câu bình luận có liên quan cao nhất trong quá khứ (ví dụ: các pha dứt điểm trước đó của cùng cầu thủ) để nhúng vào Prompt.
    * *Ưu điểm:* Khả năng hồi tưởng cực kỳ sinh động và giàu tính hoài niệm (*"cú sút này gợi nhớ lại pha bóng ở phút 12"*).
    * *Thách thức:* Làm phình to kích thước token đầu vào, tăng độ trễ suy luận của mô hình ngôn ngữ và tiềm ẩn nguy cơ ảo giác nếu LLM tự do diễn giải.
* **4. Ranh giới chuyển giao sang Method Selection:**  
  * Problem Formulation xác lập: *Hệ thống BẮT BUỘC phải duy trì bộ nhớ diễn ngôn cục bộ tối thiểu 3 câu gần nhất để xóa bỏ hiện tượng lặp từ/lặp mẫu cú pháp trong vòng $30\text{s}$; đồng thời BẮT BUỘC phải duy trì Bảng cái trận đấu để cảnh báo thẻ phạt tích lũy và thế trận*. Việc lựa chọn hiện thực hóa bằng Cache + Bảng tra cứu ký hiệu (9A) hay Vector ẩn (9B) hay RAG (9C) là quyền tự do của Method Selection.

---

### 6.2. MA TRẬN LIÊN KẾT HỮU CƠ & TÁC ĐỘNG TƯƠNG HỖ GIỮA CÁC GIẢI PHÁP (CROSS-IMPACT & INTERCONNECTEDNESS MATRIX)

Các giải pháp trừu tượng trong module bình luận liên kết chặt chẽ với nhau tạo thành một dây chuyền điều phối âm thanh - tự sự thống nhất:

```mermaid
flowchart TD
    EE["Event Extractor Output:<br/>{(t_k, c_k, s_k, zone_k, vis_k)}"] --> FG1["FG1: Lọc Ưu Tiên & Bão Hòa<br/>(4 Tầng Ưu Tiên + Cooldown)"]
    
    FG1 -- "Loại bỏ biến cố rác" --> FG2["FG2: Dung Hợp Tự Sự Nhân Quả<br/>(Gộp chùm Markov Δt ≤ 3.6s)"]
    FG1 -- "Kích hoạt bóng chết" --> FG4["FG4: Im Lặng vs Gap-filling<br/>(Active Silence vs Dead-time)"]
    
    FG2 --> FG3["FG3: Ngân Sách Thời Gian<br/>(N_max = ⌊Δt × 2.5⌋)"]
    FG2 --> FG6["FG6: Kiểm Soát Ảo Giác<br/>(Slot Grounding + Constrained)"]
    
    FG9["<b>FG9: Quản Trị Ký Ức Diễn Ngôn</b><br/>(Cache 3 câu + Bảng cái thẻ phạt)"] --> FG6
    FG9 --> FG3
    
    FG5["FG5: Điều Phối Anti-Spoil<br/>(Neo mốc t_speak sau bóng vào lưới)"] --> FG3
    
    FG7["FG7: Hiệu Chuẩn Cảm Xúc<br/>(Vector e: Intensity, Tempo)"] --> FG3
    FG7 --> FG6
    
    FG8["FG8: Tự Sự Cho 'not shown'<br/>(Procedural State Transition)"] --> FG6
    
    FG3 --> OUT["Bàn Giao Cho TTS Engine:<br/>Văn bản W + Mốc t_speak + Vector e"]
    FG6 --> OUT
    
    OUT -.->|"Cập nhật câu vừa phát"| FG9
```

#### Bảng đối chiếu tác động tương hỗ và ràng buộc hai chiều:

| Trụ Cột Giải Pháp | Tác Động Tích Cực / Hỗ Trợ Cho Trụ Cột Khác (Synergy) | Ràng Buộc / Thách Thức Tạo Ra Cho Trụ Cột Khác (Tension / Constraint) |
| :--- | :--- | :--- |
| **FG1 (Phân tầng ưu tiên & Bão hòa)** | • Loại bỏ $80\%$ nhiễu âm thanh từ $31\text{k}$ lần bóng ra biên, giải phóng kênh cho FG2 và FG3.<br/>• Cung cấp tín hiệu chuyển trạng thái bóng chết cho FG4. | • Đòi hỏi Event Extractor phân loại cực kỳ chuẩn xác; nếu đoán nhầm bóng thường thành `Goal`, Tầng 1 sẽ ngắt nhầm các câu bình luận hợp lệ khác. |
| **FG2 (Dung hợp tự sự nhân quả)** | • Gom cụm các sự kiện cách nhau $\le 3.6\text{s}$ thành 1 câu, hóa giải triệt để nguy cơ xung đột âm thanh cho FG3.<br/>• Tạo ngữ cảnh hoàn chỉnh để FG6 diễn đạt tự nhiên. | • Khi gộp $E_k$ và $E_{k+1}$, ngân sách thời gian phát âm bị gộp lại $\Delta t_{\text{fused}} = \Delta t_k + \Delta t_{k+1}$, đòi hỏi FG3 phải tính toán lại độ dài từ vựng $N_{\text{max}}$. |
| **FG3 (Ngân sách thời gian thích ứng)** | • Bảo đảm câu bình luận luôn kết thúc trước khi pha bóng kế tiếp diễn ra, loại bỏ $100\%$ hiện tượng Audio Drift.<br/>• Giữ cho sóng phát thanh luôn bắt kịp nhịp độ trận đấu. | • Khi ngân sách quá ngắn ($<2\text{s}$), tầng từ vựng FG6 và FG9 bị ép nén cực hạn (chỉ được dùng 3-5 từ), không có đất để nhắc lại chi tiết quá khứ. |
| **FG4 (Im lặng chủ động vs Gap-filling)** | • Tôn trọng không gian âm thanh tự nhiên của trận đấu; không làm loãng cảm xúc của khán giả.<br/>• Tạo thời điểm vàng để FG9 kể lại các thống kê tích lũy của trận đấu. | • Bộ phân định trạng thái trận đấu phải cực kỳ chuẩn xác; nếu nhầm bóng sống thành bóng chết, câu Gap-filling sẽ đè lấn lên pha tấn công nguy hiểm. |
| **FG5 (Điều phối Anti-Spoil & Anti-Lag)** | • Bảo vệ $100\%$ cảm xúc bất ngờ của khán giả (không bị lộ tỷ số trước khi bóng qua vạch vôi).<br/>• Tạo điểm rơi cảm xúc bùng nổ hoàn hảo. | • Đặt ra mốc deadline kích hoạt phát sóng cứng $t_{\text{speak}}$, buộc FG3, FG6, FG9 và module TTS phải hoàn tất xử lý trước mốc này trong vùng đệm 5 phút. |
| **FG6 (Kiểm soát ảo giác tuyệt đối)** | • Bảo đảm tính trung thực tuyệt đối (Zero Hallucination); bảo vệ uy tín của hệ thống phát thanh.<br/>• Cung cấp bộ khung sự thật bất biến cho mọi câu nói. | • Việc khóa chặt các slot thực thể hạn chế khả năng tự do sáng tạo từ ngữ của mô hình ngôn ngữ; đòi hỏi FG9 phải liên tục đảo mẫu câu để tránh nhàm chán. |
| **FG7 (Hiệu chuẩn cảm xúc đa chiều)** | • Thổi bùng sinh khí cho trận đấu; câu bình luận có hồn và ăn khớp với độ kịch tính thực tế.<br/>• Điều biến trực tiếp tốc độ đọc và cao độ của TTS. | • Nếu ước lượng cảm xúc bị lệch (ví dụ: kích động quá mức ở một pha bóng vô thưởng vô phạt), câu bình luận sẽ trở nên lố bịch và phản cảm. |
| **FG8 (Tự sự chuyển giao trạng thái)** | • Giải quyết triệt để sự mâu thuẫn giữa hình ảnh và âm thanh khi camera truyền hình quay Replay hoặc cận cảnh HLV.<br/>• Người xem cảm thấy AI rất thông minh và hiểu hoàn cảnh. | • Phụ thuộc hoàn toàn vào cờ $\text{vis}_k = \text{"not shown"}$ từ Event Extractor; nếu cờ này bị gán sai, hệ thống sẽ nói sai ngữ cảnh màn hình. |
| **FG9 (Quản trị ký ức diễn ngôn)** | • Xóa bỏ $100\%$ hiện tượng lặp từ máy móc và lỗi đại từ ngớ ngẩn; đưa lời bình lên đẳng cấp tự sự của con người.<br/>• Cung cấp bối cảnh thẻ phạt và thế trận chính xác cho FG6. | • Việc chèn thêm bối cảnh lịch sử (*"như đã thấy ở hiệp một..."*) làm tăng số lượng token, tạo sức ép lên ngân sách thời gian FG3, đòi hỏi cơ chế nén tự sự chủ động. |

---

## 📌 PHẦN 7: TỔNG KẾT — BẢN ĐỒ TƯ DUY PROBLEM FORMULATION CHO COMMENTARY GENERATION

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                          PROBLEM FORMULATION: COMMENTARY GENERATION                                    │
├────────────────────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                                        │
│  [MỤC TIÊU CỐT LÕI (GOAL)]                                                                             │
│  Sinh lời bình luận tự nhiên bằng Tiếng Việt có Ký ức Diễn ngôn:                                       │
│  Đúng sự thật | Đúng nhịp màn hình | Đúng ngân sách thời lượng | Có tính liên kết tự sự                │
│  Hai chế độ: Play-by-play (Biến cố nóng) + Contextual Gap-filling (Bóng chết)                          │
│                                                                                                        │
│  [CÁC GIẢ ĐỊNH THEN CHỐT (ASSUMPTIONS)]                                                                │
│  B1: Vùng đệm 5 phút ──► Cho phép suy luận trước, tổng hợp TTS trước, căn chỉnh thời điểm phát          │
│  B2: Đầu vào là tập sự kiện đã xác thực {(t_k, c_k, s_k, zone_k, vis_k)} từ Event Extractor           │
│  B3: Đầu ra văn bản kèm metadata âm học (Emotion e, Rate, t_speak) bàn giao cho module TTS             │
│  B4: Ngôn ngữ đích là Tiếng Việt, tốc độ chuẩn 2.5 - 3.0 từ/giây                                       │
│                                                                                                        │
│  [CÁC RÀNG BUỘC KỸ THUẬT (CONSTRAINTS)]                                                                │
│  D1: Ngân sách thời gian phát âm nghiêm ngặt: N_max = ⌊Δt_available × 2.5⌋ từ                         │
│  D2: Zero Hallucination — Tuyệt đối không bịa đặt sự thật, thà im lặng còn hơn nói sai                 │
│  D3: Đồng bộ thời gian hoàn hảo — Không nói trước (Spoil) và không nói sau quá 0.5s (Lag)             │
│  D4: Hoàn tất toàn bộ pipeline trước deadline phát sóng của vùng đệm 5 phút                            │
│  D5: Giới hạn phạm vi: Chỉ Play-by-play + Gap-filling; KHÔNG phân tích chiến thuật sâu                 │
│  D6: Tính liên kết tự sự & Ký ức diễn ngôn — Bình luận sau phải nhớ câu trước, không lặp từ, nhớ thẻ   │
│                                                                                                        │
│  [KHÔNG GIAN QUYẾT ĐỊNH: 9 TRỤ CỘT BẢN CHẤT]                                                          │
│  FG1: Phân tầng ưu tiên 4 cấp & Bộ lọc bão hòa tần suất (hóa giải ô nhiễm âm thanh từ Ball out)        │
│  FG2: Dung hợp tự sự nhân quả Markov cho chùm dồn dập (hóa giải xung đột phát thanh 25% ≤ 3.6s)       │
│  FG3: Sinh câu nhận thức ngân sách 3 cấp độ nén (Urgent Flash vs Standard vs Extended)                 │
│  FG4: Im lặng chủ động khi bóng sống (In-play) vs Chèn câu nối ngữ cảnh khi bóng chết (Dead-time)      │
│  FG5: Bộ điều phối phát thanh Anti-Spoil & Anti-Lag (neo mốc chính xác sau bóng rung lưới)             │
│  FG6: Kiểm soát ảo giác bằng Mô hình lai hai lớp (Skeletal Grounding + Controlled Paraphrasing)        │
│  FG7: Hiệu chỉnh cảm xúc đa chiều (Tỷ số Post/Pre video, kịch tính cuối hiệp 2, cách biệt tỷ số)       │
│  FG8: Tự sự chuyển giao trạng thái cho sự kiện mù thị giác (not shown 17.81%)                          │
│  FG9: Quản trị ký ức diễn ngôn đa tầng (Local Discourse Cache 3 câu + Episodic Match Ledger)           │
│                                                                                                        │
│  [GIAO DIỆN HỢP ĐỒNG GIỮA EXTRACTOR VÀ COMMENTARY (INTERFACE CONTRACT)]                                │
│  Input Extractor: (t_k, c_k, s_k, zone_k, vis_k) + Lịch sử H_{<k}                                      │
│  ──► Output Commentary: (W_k, t_speak, e, D_speak) + Cập nhật H_{<=k}                                  │
│                                                                                                        │
│  [TIÊU CHÍ ĐÁNH GIÁ (SUCCESS CRITERIA)]                                                                │
│  Factual Correctness (Zero Hallucination) | Temporal Alignment (Sai số đồng bộ ≤ 200ms)               │
│  Speaking Budget Violation Rate ≤ 1% | Lexical Repetition Rate ≤ 5% | Discourse Coherence MOS          │
│                                                                                                        │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

> **Chuyển giao phương pháp luận:**  
> Bản Problem Formulation hoàn thiện này đã kết nối trực tiếp toàn bộ các cạm bẫy thực nghiệm từ dữ liệu vào không gian tự sự, âm học và dòng chảy ký ức của bài toán bình luận.  
> Bước tiếp theo sẽ là **Method Selection** — đối chiếu từng vấn đề trừu tượng $FG_1 \to FG_9$ với các giải pháp kỹ thuật cụ thể (Hierarchical Memory Cache, Slot-filling Template Engine, Retrieval-Augmented Generation, Small Language Models với Constrained Beam Search, TTS Emotion Control, v.v.) để xây dựng pipeline tối ưu nhất.
