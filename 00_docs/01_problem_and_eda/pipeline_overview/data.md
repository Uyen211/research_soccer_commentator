# Đặc Tả Yêu Cầu Dữ Liệu Huấn Luyện & Tinh Chỉnh (Data Requirements for Fine-Tuning)
## Hệ Thống Bình Luận Viên Bóng Đá Trực Tuyến Đa Tầng Song Song

> **Căn cứ bài toán:** [yeucau.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/yeucau.md)  
> **Căn cứ kiến trúc pipeline:** [pipeline.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/pipeline.md)  
> **Ngôn ngữ bình luận:** **Tiếng Anh (English Commentary)**  

---

## 1. Phân Tích Thực Tế: Tại Sao Dữ Liệu Bình Luận Truyền Hình Thô KHÔNG THỂ Dùng Trực Tiếp?

Nếu chỉ đơn thuần lấy các tập dữ liệu bình luận bóng đá có sẵn (như SoccerNet-Caption hay phụ đề video YouTube) để nạp vào huấn luyện thì **chắc chắn mô hình sẽ thất bại hoàn toàn**. Nguyên nhân cốt lõi:

1. **Bình luận thô là ngẫu nhiên và mang tính "chém gió":** 
   * Bình luận viên truyền hình nói chuyện theo cảm hứng cá nhân. Đang có cú sút nguy hiểm họ có thể nói về thời tiết, khen trang phục HLV, hoặc chỉ thốt lên cảm thán: *"Oh what a hit!"*, *"Unbelievable!"* mà **hoàn toàn không có tên cầu thủ hay tên hành động**.
   * Nếu dùng dữ liệu này để train, Decoder sẽ không bao giờ học được cách bắt buộc phải gọi đúng tên danh thủ được phát hiện từ Luồng B.
2. **Không đồng bộ mốc thời gian sự kiện:**
   * BLV con người thường nói trễ từ $10 - 20$ giây sau khi pha bóng diễn ra. Nếu gán câu nói đó vào clip video tại thời điểm sự kiện nổ ra, mô hình sẽ học sai lệch hoàn toàn giữa hình ảnh và từ ngữ.
3. **Khoảng trống im lặng 60 giây không hề có dữ liệu:**
   * Trong các trận đấu thực tế, trung bình cứ $45 - 60$ giây BLV mới nói 1 câu. Khoảng thời gian ở giữa là **hoàn toàn im lặng (không có dữ liệu nhãn)**. 
   * Trong khi đó, bài toán của chúng ta yêu cầu **phải bình luận liên tục sau mỗi 1–2 giây**. Dữ liệu thô hoàn toàn không có nhãn bình luận thế trận dày đặc này.
4. **Không có dữ liệu ngoài lề và trạng thái chiến thuật đi kèm:**
   * Dữ liệu thô chỉ có audio/text, hoàn toàn không được ghép cặp với: Ai đang cầm bóng? Đội nào dâng cao? Thông tin HLV là gì?

👉 **Kết luận:** Để finetune được pipeline theo đúng [yeucau.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/yeucau.md), ta phải **đặc tả chính xác cấu trúc dữ kiện đầu vào $(X)$ và đầu ra mục tiêu $(Y)$** cho từng module, đồng thời có quy trình chuẩn hóa dữ liệu chặt chẽ.

---

## 2. Đặc Tả Dữ Kiện Chi Tiết Cho Từng Module Của Pipeline

---

### MODULE 1: Luồng A — Quét Sự Kiện Thời Gian (Event Spotting)

* **Mục tiêu:** Nhận diện điểm nổ của 17 lớp sự kiện vĩ mô (`Shot`, `Goal`, `Substitution`, `Foul`, `Card`, `Clearance`, `Corner`...).
* **Cấu trúc một mẫu dữ liệu huấn luyện $(X \to Y)$:**
  * **Đầu vào ($X$):** Đoạn video ngắn (ví dụ khối $15$ giây, $187$ frames @ 12.5 FPS, kích thước tensor $3 \times 187 \times 224 \times 224$).
  * **Đầu ra mục tiêu ($Y$):** 
    1. Nhãn sự kiện chuẩn ($C \in \{1, \dots, 17\}$).
    2. Mốc thời gian chính xác của điểm nổ hành động (Action Climax Timestamp / Frame Index).
* **Yêu cầu dữ kiện bắt buộc:**
  * Phải có nhãn ranh giới thời gian chuẩn xác đến từng frame (không chấp nhận nhãn lệch vài giây).
  * **Cân bằng lớp (Class Re-balancing):** Do hơn 90% thời lượng bóng đá không có sự kiện, tập dữ liệu cần được lọc bỏ các đoạn rỗng vô nghĩa, tăng cường các tình huống tranh chấp dễ nhầm lẫn giữa `Foul` vs `Tackle`, `Shot` vs `Clearance`.
* **Quy trình tiền xử lý SoccerNet-v2 chi tiết:** Xem tại [soccernet_v2_processing.md](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/pipeline/soccernet_v2_processing.md).

---

### MODULE 2: Luồng B — Nhận Diện, Theo Vết & Nhận Diện Số Áo (Detection, Tracking & OCR)

* **Mục tiêu:** Cung cấp tọa độ không gian và danh tính cầu thủ cho hệ thống.
* **Yêu cầu dữ kiện thành phần:**
  1. **Phát hiện đối tượng (Detection):**
     * Input: Khung hình góc rộng truyền hình $(3, 640, 640)$.
     * Target: Bounding boxes $[x_1, y_1, x_2, y_2]$ của 4 lớp bắt buộc: Cầu thủ (`player`), Quả bóng (`ball`), Trọng tài (`referee`), Thủ môn (`goalkeeper`).
     * *Đặc thù:* Quả bóng rất nhỏ (10–20 pixels), dữ liệu huấn luyện cần có nhãn bóng chính xác trong điều kiện bay nhanh, mờ nhòe.
  2. **Nhận diện số áo (Jersey Number OCR):**
     * Input: Ảnh crop vùng thân trên/lưng cầu thủ $(3, 128, 128)$.
     * Target: Chuỗi số áo chính xác (1–99).
     * *Đặc thù:* Cần nhãn phân loại rõ góc nhìn (thấy lưng rõ ràng vs bị quay nghiêng/úp mặt) để mô hình không đoán mò khi số áo bị che.

---

### MODULE 3: Nhánh 4A — Sinh Bình Luận Dựa Trên Sự Kiện (Event-Driven Commentary Decoder)

> **Đây là module ngôn ngữ trọng tâm thứ nhất:** Sinh lời bình cho các sự kiện đinh (`Shot`, `Substitution`, `Goal`, `Card`...) thay thế hoàn toàn LLM 7B.

Mô hình học ánh xạ xác suất có điều kiện:
$$P(Y_{\text{event}} \mid \mathbf{e}_{\text{clip}}, \text{Event\_Tag}, \text{Actor\_Metadata}, C_{\text{prev}}, E_{\text{prev}})$$

#### 1. Dữ kiện ĐẦU VÀO bắt buộc ($X_{\text{event}}$):
Mỗi mẫu huấn luyện phải là một bộ tuple gồm đủ 4 thành phần:
1. **Đặc trưng thị giác clip ($\mathbf{e}_{\text{clip}} \in \mathbb{R}^{512}$):** Vector trích xuất từ đoạn video ngắn $t \pm 3$s quanh sự kiện.
2. **Nhãn sự kiện chuẩn hóa (`event_type`):** Chuỗi định danh sự kiện (ví dụ: `"Substitution"`, `"Shot"`, `"Yellow card"`).
3. **Thực thể thực hiện được liên kết chặt chẽ (`actor_metadata`):**
   * Tên cầu thủ (`name`): Ví dụ `"Bukayo Saka"`.
   * Số áo (`jersey`): Ví dụ `7`.
   * Đội bóng (`team`): Ví dụ `"Arsenal"`.
   * Cấp độ nhận diện (`level`): `FULL_ID` (thấy rõ tên), `ROLE_ONLY` (chỉ thấy màu áo/vai trò: `"Arsenal midfielder"`), hoặc `UNKNOWN`.
4. **Ngữ cảnh câu bình luận trước đó (`context_history`):**
   * Câu văn vừa nói ở lần trước ($C_{\text{prev}}$).
   * Nhãn sự kiện của lần trước ($E_{\text{prev}}$).
   * *Mục đích:* Dữ kiện này bắt buộc phải có để mô hình học tính liên kết câu (Discourse Coherence), không nói lặp đại từ hoặc đứt gãy mạch dẫn.

#### 2. Dữ kiện ĐẦU RA mục tiêu ($Y_{\text{event}}$):
Câu bình luận chuẩn tiếng Anh (Ground-Truth Sentence) **bắt buộc phải thỏa mãn các tiêu chí kiểm định**:
* **Tính liên kết thực thể (Entity Grounding):** Nếu $X$ có `[PLAYER: Bukayo Saka]`, thì câu $Y$ bắt buộc phải chứa từ khóa `"Bukayo Saka"`. Tuyệt đối loại bỏ các câu nói chung chung kiểu *"He shoots!"*.
* **Tính chính xác hành động:** Phải mô tả đúng diễn biến của sự kiện trong clip (ví dụ cú sút chìm, bóng chạm xà, hay pha tắc bóng nguy hiểm).
* **Định dạng mẫu JSON cho Nhánh 4A:**
```json
{
  "sample_id": "TRAIN_EVT_001",
  "input_features": {
    "visual_clip_embedding": "features/clip_142.npy",
    "event_type": "Substitution",
    "actor_metadata": {
      "player_out": "Bukayo Saka",
      "player_in": "Leandro Trossard",
      "team": "Arsenal",
      "level": "FULL_ID"
    },
    "context_history": {
      "prev_caption": "Arsenal win a free kick deep in their own territory.",
      "prev_event": "Foul"
    }
  },
  "target_caption": "A tactical change for Arsenal as Bukayo Saka makes way for Leandro Trossard."
}
```

---

### MODULE 4: Nhánh 4B — Sinh Bình Luận Lấp Đầy Khoảng Trống (Gap-Filling Tactical Decoder)

> **Đây là module ngôn ngữ trọng tâm thứ hai:** Giải quyết bài toán bình luận dày đặc sau mỗi 1–2 giây khi trận đấu không có sự kiện vĩ mô.

Mô hình học ánh xạ:
$$P(Y_{\text{gap}} \mid \mathbf{e}_{\text{curr}}, \text{Tactical\_State}, \text{Side\_Info}, C_{\text{prev}}, \text{Budget})$$

#### 1. Dữ kiện ĐẦU VÀO bắt buộc ($X_{\text{gap}}$):
Vì không có sự kiện vĩ mô, mẫu dữ liệu phải cung cấp **dữ kiện thế trận và dữ kiện bên lề** để Decoder có căn cứ sinh lời:
1. **Đặc trưng thị giác hiện tại ($\mathbf{e}_{\text{curr}} \in \mathbb{R}^{512}$):** Vector khung hình đoạn video ngắn 1–2 giây hiện tại.
2. **Trạng thái thế trận thực tế từ Luồng B (`tactical_state`):**
   * Đội đang giữ bóng (`team_in_possession`): Ví dụ `"Arsenal"`.
   * Cầu thủ đang giữ bóng (`ball_carrier`): Tên cầu thủ nếu Luồng B đọc được số áo, hoặc `null` nếu không thấy số.
   * Khu vực bóng trên sân (`ball_zone`): `"DEFENSIVE_HALF"` / `"MIDFIELD"` / `"FINAL_THIRD"`.
3. **Dữ liệu tĩnh / Thông tin bên lề (`side_information`):**
   * Tên 2 câu lạc bộ đối đầu, Tên HLV trưởng (`Mikel Arteta`, `Enzo Maresca`), Vị thế bảng xếp hạng hoặc phong độ gần đây.
4. **Ngữ cảnh câu trước (`context_history`):**
   * Câu vừa nói ($C_{\text{prev}}$) và thời gian im lặng đã trôi qua ($\Delta t$).
5. **Ràng buộc ngân sách từ (`max_allowed_words`):**
   * Số lượng từ tối đa được phép sinh ra (ví dụ: $6$ từ, $10$ từ, hoặc $14$ từ). Đây là tham số sống còn để câu thoại không phát quá dài dẫn tới nói đè.

#### 2. Dữ kiện ĐẦU RA mục tiêu ($Y_{\text{gap}}$):
* Câu văn bình luận thế trận hoặc nhận định chiến thuật ngắn gọn, mượt mà:
  * *Khi có cầu thủ cầm bóng:* Bắt buộc nhắc tên cầu thủ và hành động giữ nhịp (*"Martin Odegaard is controlling the tempo in midfield."*).
  * *Khi chỉ biết đội cầm bóng:* Bình luận về lối chơi chuyền ban (*"Arsenal continue to circulate possession calmly across the halfway line."*).
  * *Khi có dữ liệu HLV / Bên lề:* Nhận định về chỉ đạo chiến thuật (*"Mikel Arteta looks eager for his side to increase the passing tempo."*).
* **Độ dài câu mục tiêu phải nghiêm ngặt tuân thủ `max_allowed_words`**.
* **Định dạng mẫu JSON cho Nhánh 4B:**
```json
{
  "sample_id": "TRAIN_GAP_001",
  "input_features": {
    "visual_frame_embedding": "features/frame_145.npy",
    "tactical_state": {
      "team_in_possession": "Arsenal",
      "ball_carrier": "Martin Odegaard",
      "ball_zone": "MIDFIELD"
    },
    "side_information": {
      "home_team": "Arsenal",
      "away_team": "Chelsea",
      "manager_home": "Mikel Arteta"
    },
    "budget_constraint": {
      "max_allowed_words": 8
    },
    "context_history": {
      "prev_caption": "A tactical change for Arsenal as Bukayo Saka makes way for Leandro Trossard.",
      "prev_event": "Substitution"
    }
  },
  "target_caption": "Odegaard shifts the ball into attacking space."
}
```

---

## 3. Quy Trình Chuẩn Bị & Tạo Dữ Liệu (Data Curation & Construction Pipeline)

Vì các tập dữ liệu bình luận tự nhiên không có sẵn các cặp $(X \to Y)$ chuẩn chỉnh như trên, ta cần áp dụng quy trình xử lý dữ liệu gồm 3 bước:

```
[Video Trận Đấu + Audio BLV Thô]
                │
                ├──────────────────────────────────────────────┐
                ▼                                              ▼
   [XỬ LÝ DỮ LIỆU SỰ KIỆN - NHÁNH 4A]            [XỬ LÝ DỮ LIỆU THẾ TRẬN - NHÁNH 4B]
1. Trích xuất mốc sự kiện chính xác (t_event). 1. Trích xuất khoảng trống không sự kiện.
2. Dùng mô hình NER (Named Entity) lọc câu     2. Chạy Luồng B lấy trạng thái thế trận:
   thoại: CHỈ GIỮ câu có nhắc tên cầu thủ         (Đội giữ bóng, Vị trí bóng, Cầu thủ gần bóng).
   thực hiện sự kiện.                          3. Ghép cặp với thông tin bên lề CLB & HLV.
3. Ghép cặp: Video clip + Tên + Nhãn Event     4. Phân đoạn câu thoại theo ngân sách từ
   → Câu thoại chuẩn của sự kiện đó.              (Ngắn 6 từ, Vừa 10 từ, Dài 14 từ).
```

### 1. Kỹ thuật lọc và làm sạch dữ liệu cho Nhánh 4A (Event):
* **Lọc bỏ câu rác (Banter Filtering):** Sử dụng Spacy/BERT-NER để quét toàn bộ transcript bình luận thô. Nếu một câu tại thời điểm có cú sút của Saka mà không hề chứa từ `"Saka"` hoặc các từ đồng nghĩa chỉ cú sút (`"strike"`, `"shot"`, `"effort"`) $\to$ **Loại bỏ khỏi tập huấn luyện**.
* **Entity Dropout Augmentation:** Tạo thêm các mẫu huấn luyện bị che tên (thay tên bằng nhãn `[ROLE: Arsenal attacker]`) để Decoder học cách xử lý khi Luồng B không đọc được số áo.

### 2. Kỹ thuật xây dựng dữ liệu cho Nhánh 4B (Gap-Filling):
* Do BLV tự nhiên thường im lặng trong các khoảng trống 60 giây, ta khai thác các câu nói về thế trận từ các chương trình phân tích chiến thuật, hoặc trích xuất các câu nhận định in-play từ kho dữ liệu MatchTime.
* **Ghép cặp điều kiện (Conditioning Pairing):** Mỗi câu thoại thế trận được gắn nhãn ngược với trạng thái của khung hình lúc đó (ai đang cầm bóng, bóng ở đâu) và được gán nhãn ngân sách từ `max_allowed_words` tương ứng với số từ thực tế của câu.

---

## 4. Bảng Tóm Tắt Các Trường Dữ Liệu Bắt Buộc Khi Chuẩn Bị Dữ Liệu

| Module Cần Finetune | Danh Sách Trường Dữ Liệu Đầu Vào ($X$) Bắt Buộc | Trường Dữ Liệu Nhãn Mục Tiêu ($Y$) | Điều Kiện Đạt Chuẩn Của Mẫu Dữ Liệu |
| :--- | :--- | :--- | :--- |
| **Luồng A (Spotting)** | Frame sequence tensor $(3 \times T \times H \times W)$ | Cặp `(event_class, timestamp_frame)` | Mốc thời gian sai lệch không quá $\pm 0.5$ giây so với điểm nổ hành động. |
| **Luồng B (Detection)** | Frame ảnh thô $(3 \times 640 \times 640)$ | Danh sách Bboxes $[c, x_1, y_1, x_2, y_2]$ | Phải có nhãn quả bóng dù bị mờ nhòe do tốc độ bay. |
| **Luồng B (Số áo)** | Ảnh crop lưng cầu thủ $(3 \times 128 \times 128)$ | Nhãn số nguyên $1 - 99$ | Chỉ lấy ảnh khi cầu thủ có tư thế quay lưng từ $45^\circ - 180^\circ$. |
| **Nhánh 4A (Event Decoder)** | `visual_clip_embedding` (512-dim)<br>`event_type`<br>`actor_metadata` (Name, Team, Jersey)<br>`context_history` ($C_{prev}, E_{prev}$) | Chuỗi văn bản tiếng Anh ($Y_{\text{event}}$) | Câu $Y$ **bắt buộc phải chứa đúng tên `actor`** và mô tả đúng hành vi của `event_type`. |
| **Nhánh 4B (Gap Decoder)** | `visual_frame_embedding` (512-dim)<br>`tactical_state` (Team, Carrier, Zone)<br>`side_information` (Club names, Manager)<br>`context_history` ($C_{prev}$)<br>`budget_constraint` ($N_{max\_words}$) | Chuỗi văn bản tiếng Anh ($Y_{\text{gap}}$) | Câu $Y$ không được bịa sự kiện kịch tính; số từ thực tế **$\le N_{max\_words}$**; liên kết mạch lạc với $C_{prev}$. |
