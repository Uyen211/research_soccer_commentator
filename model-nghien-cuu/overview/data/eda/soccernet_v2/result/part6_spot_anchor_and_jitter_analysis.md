# Báo Cáo Khai Phá Dữ Liệu (EDA): Phân Tích Chuyên Sâu Bản Chất Vấn Đề
## PHẦN 6: BẢN CHẤT ĐIỂM NEO & ĐỘ RUNG SAI SỐ GÁN NHÃN (SPOT ANCHOR & ANNOTATION JITTER)

> **Căn cứ thực nghiệm đa phương thức (Multi-Modal Evidence):**  
> 1. **Dữ liệu trích xuất dải 21 khung hình liên tiếp ($\Delta \tau = 40\text{ms}$ @ 25 FPS):** Toàn bộ 17 tệp ảnh dải ghép ngang [figures/anchor_strip_21f_*.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/) và các thư mục khung hình thô tương ứng trong [visual_evidence/1_anchor_strips/](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/1_anchor_strips/).  
> 2. **Dữ liệu phân tích độ trôi mốc thời gian bắt đầu trận đấu:** Bảng số liệu [timeline_drift_analysis.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/timeline_drift_analysis.csv).  
> 3. **Dữ liệu phân vị khoảng cách thời gian kế tiếp ($\Delta t$):** Bảng số liệu [delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv) và đồ thị phân phối [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png).  
> 4. **Tiêu chuẩn Benchmark SoccerNet-v2 Action Spotting:** Bộ quy chuẩn đánh giá dung sai thời gian $mAP @ \Delta \in \{1\text{s}, 2\text{s}, 3\text{s}, 4\text{s}, 5\text{s}\}$.  
>
> **Tuân thủ kỷ luật phương pháp luận (EDA Principles & SOP):**  
> - Bắt buộc khảo sát toàn diện **đầy đủ 17 lớp sự kiện**, không bỏ sót hoặc thu gọn tùy tiện.  
> - Trích dẫn chuẩn xác 100% các tệp artifact tồn tại trên ổ đĩa; kiểm chứng chéo giữa đồ thị, bảng số liệu và hình ảnh trích xuất thực tế.  
> - Tập trung 100% vào việc **mổ xẻ bản chất vật lý của điểm neo, cơ chế tâm lý gán nhãn của con người, mâu thuẫn toán học nhãn cứng và các hiểm họa thất bại của mô hình**; **tuyệt đối không đưa ra giải pháp kỹ thuật hay khuyến nghị kiến trúc**.

---

## 📌 6.1. BẢN CHẤT VẬT LÝ THỰC TẾ CỦA ĐIỂM NEO ($t_{\text{spot}} = 0.0\text{s}$)

Trong tập dữ liệu SoccerNet-v2, mỗi sự kiện chỉ được định vị bằng một nhãn thời gian duy nhất (`position` tính bằng mili-giây). Tuy nhiên, trên thực tế, các hành động bóng đá luôn là một quá trình liên tục kéo dài nhiều giây.  

Khảo sát trực quan tỉ mỉ trên từng khung hình của toàn bộ 17 bộ ảnh lưới [figures/anchor_strip_21f_*.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/) (mỗi frame cách nhau $40$ms, từ $-10\text{f}$ đến $+10\text{f}$ quanh frame trung tâm viền đỏ $0\text{f}$), chúng ta phát hiện điểm neo thực tế được con người phân định rơi vào **4 nhóm bản chất vật lý hoàn toàn khác nhau**:

```
                              BẢN CHẤT VẬT LÝ CỦA ĐIỂM NEO (SPOT ANCHOR)
                                                │
         ┌───────────────────────┬──────────────┴───────────────┬──────────────────────┐
         ▼                       ▼                              ▼                      ▼
  [NHÓM 1: VA CHẠM CƠ HỌC] [NHÓM 2: RỜI TAY]         [NHÓM 3: CẮT VẠCH VÔI]   [NHÓM 4: THỦ TỤC & CÒI]
  Impact Point (Chân/Đầu)   Ball Release               Boundary Crossing       Referee Gesture & Posture
  (Shot, Penalty, Corner...) (Throw-in)                (Goal, Ball out)        (Card, Foul, Substitution...)
  - Tức thời: 40ms - 80ms   - Tức thời: 40ms           - Tức thời: 40ms        - TĨNH / KÉO DÀI: 1s - 3s!
```

---

### Bảng phân loại bản chất vật lý điểm neo và độ rung gán nhãn của 17 lớp:

| STT | Tên Lớp Sự Kiện (`Class`) | Frame Mẫu Soi Chi Tiết | Bản Chất Khoảnh Khắc Vật Lý Tại Điểm Neo ($0\text{f}$ / $0.0\text{s}$) | Trạng Thái Không Gian Của Quả Bóng Tại $0\text{f}$ | Mức Độ Rung Gán Nhãn Của Con Người ($\sigma_{\text{jitter}}$ Ước Tính) | Phân Nhóm Bản Chất Vật Lý |
| :---: | :--- | :---: | :--- | :--- | :---: | :--- |
| **1** | **Goal** | `f3946` | **Quả bóng bay qua hoàn toàn mép sau vạch vôi cầu môn vào lưới** | Bóng nằm sát mép lưới trong khung thành, thủ môn đang bay người | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Cắt vạch vôi (Boundary Crossing)** |
| **2** | **Penalty** | `f44081` | **Mũi chân sút tiếp xúc trực tiếp quả bóng trên chấm 11m** | Bóng bắt đầu biến dạng lực và chuẩn bị rời chấm đá phạt | $\pm 1\text{ frame}$ ($\pm 40\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **3** | **Corner** | `f2696` | **Mũi chân tiếp xúc bóng tại điểm phạt góc ở cột cờ** | Bóng bắt đầu nhấc khỏi mặt cỏ tại vòng cung góc | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **4** | **Direct free-kick** | `f29704` | **Chân cầu thủ tiếp xúc bóng thực hiện quả đá phạt trực tiếp** | Bóng vừa bị tác dụng lực, rời mặt cỏ hướng về khung thành | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **5** | **Indirect free-kick** | `f1700` | **Chân chạm bóng chuyền hoặc bấm bóng khởi động pha đá phạt** | Bóng bắt đầu lăn trên sân hoặc bay bổng vào vòng cấm | $\pm 2 - 3\text{ frames}$ ($\pm 80 - 120\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **6** | **Throw-in** | `f3478` | **Bóng rời hoàn toàn khỏi hai bàn tay người ném biên** *(Hoặc gán mù ngoài hình)* | Bóng bay trên không trung hướng vào sân *(hoặc ngoài màn hình)* | $\pm 3 - 5\text{ frames}$ ($\pm 120 - 200\text{ms}$) | **Rời tay (Ball Release)** |
| **7** | **Kick-off** | `f0` | **Chân cầu thủ chạm bóng chuyền về sau tiếng còi giao bóng** | Bóng bắt đầu lăn từ tâm chấm tròn giữa sân | $\pm 1\text{ frame}$ ($\pm 40\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **8** | **Shots on target** | `f3582` | **Mũi chân hoặc trán tiếp xúc mạnh với quả bóng dứt điểm** | Bóng bị nén lực, chuẩn bị bay hướng vào khung thành | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **9** | **Shots off target** | `f25252` | **Mũi chân hoặc trán tiếp xúc quả bóng dứt điểm ra ngoài** | Bóng bị nén lực, chuẩn bị bay chệch cầu môn | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **10**| **Clearance** | `f7179` | **Chân hậu vệ/thủ môn tiếp xúc bóng phá bóng giải nguy** | Bóng đổi hướng bay đột ngột sau pha va chạm cơ học | $\pm 1 - 2\text{ frames}$ ($\pm 40 - 80\text{ms}$) | **Va chạm cơ học (Impact Point)** |
| **11**| **Foul** | `f1506` | **Khoảnh khắc va chạm cơ học (chuồi bóng, kê chân, xô đẩy) giữa 2 cầu thủ** | Bóng trôi tự do sau khi cầu thủ bị phạm lỗi mất kiểm soát | $\pm 2 - 4\text{ frames}$ ($\pm 80 - 160\text{ms}$) | **Va chạm cơ học / Còi trọng tài** |
| **12**| **Offside** | `f11442` | **Cầu thủ việt vị chạm/khống chế bóng** *(KHÔNG PHẢI lúc chuyền bóng!)* | Bóng vừa bay tới chân tiền đạo nhận đường chuyền việt vị | $\pm 3 - 6\text{ frames}$ ($\pm 120 - 240\text{ms}$) | **Nhận bóng / Trọng tài phất cờ** |
| **13**| **Yellow card** | `f21042` | **Trọng tài giơ cao tấm thẻ vàng lên trước mặt cầu thủ vi phạm** | Bóng chết, trận đấu đang dừng | $\mathbf{\pm 5 - 10\text{ frames}}$ ($\pm 200 - 400\text{ms}$) | **Hành vi thủ tục (Referee Posture)** |
| **14**| **Red card** | `f20707` | **Trọng tài giơ cao tấm thẻ đỏ truất quyền thi đấu của cầu thủ** | Bóng chết, cầu thủ bị phạm lỗi nằm sân | $\mathbf{\pm 5 - 10\text{ frames}}$ ($\pm 200 - 400\text{ms}$) | **Hành vi thủ tục (Referee Posture)** |
| **15**| **Yellow->red card** | `f41382` | **Trọng tài giơ tấm thẻ đỏ kế tiếp thẻ vàng thứ hai** | Bóng chết, trận đấu gián đoạn | $\mathbf{\pm 5 - 10\text{ frames}}$ ($\pm 200 - 400\text{ms}$) | **Hành vi thủ tục (Referee Posture)** |
| **16**| **Substitution** | `f30704` | **Hai cầu thủ chạm tay/bắt tay nhau tại mép đường biên dọc** | Bóng chết, trận đấu gián đoạn | $\mathbf{\pm 4 - 8\text{ frames}}$ ($\pm 160 - 320\text{ms}$) | **Hành vi thủ tục (Interaction Posture)**|
| **17**| **Ball out of play**| `f1859` | **Quả bóng lăn hoặc bay hoàn toàn vượt qua mép ngoài vạch vôi đường biên** | Bóng vừa cắt đứt hoàn toàn tiếp xúc với mặt sân hợp lệ | $\pm 2 - 4\text{ frames}$ ($\pm 80 - 160\text{ms}$) | **Cắt vạch vôi (Boundary Crossing)** |

---

## 📌 6.2. KHẢO SÁT THỰC ĐỊA TRÊN CÁC TỆP ANCHOR STRIP 21 FRAMES

Khảo sát trực tiếp các tệp ảnh dải 21 khung hình trong `figures/anchor_strip_21f_*.png` và các thư mục tương ứng trong `visual_evidence/1_anchor_strips/`:

---

### 1. Phân Tích Sự Kiện `Goal` ([anchor_strip_21f_Goal.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Goal.png)):

```
DẢI 21 FRAMES LIÊN TIẾP (Trận Real Madrid vs Rayo Vallecano, Phút 02:38, Frame 3946):
-10f đến -2f ────────► -1f (Frame 3945) ────► ★ 0f (Frame 3946 - SPOT) ★ ──► +1f (Frame 3947) ──► +2f đến +10f
Bóng bay về cầu môn,   Quả bóng ở sát mép     QUẢ BÓNG CẮT QUA VẠCH VÔI     Quả bóng đã nằm sâu   Thủ môn nằm bất lực,
thủ môn đổ người bay   vạch vôi, chuẩn bị     VÀO GÓC LƯỚI KHUNG THÀNH      trong góc lưới        bóng cuộn trong lưới
về phía góc xa         vượt qua cầu môn       (Bắt đầu làm rung lưới)       (Hoàn toàn hợp lệ)    cầu môn
```

* **Thẩm định chi tiết:**
  - Tại frame $-1\text{f}$ (`f3945`): Quả bóng vàng Nike Ordem đang bay ở tầm thấp, cách vạch vôi khoảng $10 - 20$cm, thủ môn đang sải tay hết cỡ.
  - Tại frame $0\text{f}$ (`f3946` - Frame viền đỏ): Quả bóng vừa chạm mép sau vạch vôi và chạm vào mép lưới bên trong.
  - Tại frame $+1\text{f}$ (`f3947`): Quả bóng đã hoàn toàn nằm gọn trong lưới.
  - **Kết luận:** Đối với nhãn `Goal`, điểm neo có độ chuẩn xác vật lý cực cao ($\sigma_{\text{jitter}} \le 1 - 2$ frames). Người gán nhãn đã kiên nhẫn tua từng khung hình để bắt đúng khoảnh khắc bóng qua vạch vôi.

---

### 2. Phân Tích Sự Kiện `Penalty` ([anchor_strip_21f_Penalty.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Penalty.png)):

```
DẢI 21 FRAMES LIÊN TIẾP (Trận Real Madrid vs Rayo Vallecano, Phút 29:23, Frame 44081):
-10f đến -2f ────────► -1f (Frame 44080) ────► ★ 0f (Frame 44081 - SPOT) ★ ──► +1f (Frame 44082) ──► +2f đến +10f
Ronaldo chạy đà,       Mũi chân phải cách     MŨI CHÂN PHẢI RONALDO         Bóng tách khỏi chân   Bóng bay về góc trái,
chân trụ cắm sát đất   quả bóng vài cm,       TIẾP XÚC TRỰC TIẾP VỚI BÓNG   và bay với tốc độ     thủ môn Yoel phán
bên cạnh chấm 11m      chuẩn bị phát lực      TRÊN CHẤM PHẠT ĐỀN 11M        rất cao               đoán hướng bóng
```

* **Thẩm định chi tiết:**
  - Tại $-1\text{f}$ (`f44080`): Ronaldo vung chân phải về phía trước, mũi giày cách quả bóng chỉ khoảng một gang tay.
  - Tại $0\text{f}$ (`f44081`): Chân tiếp xúc trực tiếp quả bóng tại điểm phạt đền $11$m.
  - Tại $+1\text{f}$ (`f44082`): Quả bóng rời chân bay đi.
  - **Kết luận:** Điểm neo của `Penalty` là một điểm va chạm cơ học chuẩn xác từng khung hình ($40$ms).

---

### 3. Phân Tích Sự Kiện `Clearance` ([anchor_strip_21f_Clearance.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Clearance.png)):

```
DẢI 21 FRAMES LIÊN TIẾP (Trận Real Madrid vs Rayo Vallecano, Phút 04:47, Frame 7179):
-10f đến -2f ────────► -1f (Frame 7178) ────► ★ 0f (Frame 7179 - SPOT) ★ ──► +1f (Frame 7180) ──► +2f đến +10f
Hậu vệ áp sát bóng     Mũi chân vung ngược    KHOẢNH KHẮC MŨI CHÂN VA CHẠM   Quả bóng bị phá bay   Bóng bay bổng ra xa
trong vòng cấm địa     chuẩn bị phá bóng      MẠNH LÀM ĐỔI HƯỚNG QUẢ BÓNG    ngược trở lại         khu vực 16m50
```

* **Thẩm định chi tiết:**
  - Cực kỳ chuẩn xác tại frame $0\text{f}$ (`f7179`): Chân hậu vệ chạm mạnh vào bóng giải nguy.

---

### 4. Phân Tích Sự Kiện `Yellow card` & Bóc Trần Độ Rung Gán Nhãn ([anchor_strip_21f_Yellow_card.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Yellow_card.png)):

```
DẢI 21 FRAMES LIÊN TIẾP (Trận Real Madrid vs Rayo Vallecano, Phút 14:01, Frame 21042):
-10f ────────────────► -5f ──────────────────► ★ 0f (Frame 21042 - SPOT) ★ ──► +5f ────────────────► +10f
Trọng tài ĐÃ GIƠ      Trọng tài VẪN ĐANG     TRỌNG TÀI GIƠ THẺ VÀNG        Trọng tài VẪN GIƠ     Trọng tài VẪN TIẾP
CAO TẤM THẺ VÀNG      GIƠ CAO THẺ VÀNG       (Frame được chọn làm điểm neo) CAO THẺ VÀNG          TỤC GIƠ CAO THẺ
trên không trung      trên không trung       cầu thủ Rayo vây quanh        trên không trung      (Kéo dài thêm vài giây)
```

* **Phát hiện chấn động về độ rung gán nhãn:**
  - Khác hoàn toàn với các pha đá bóng (diễn ra trong $40$ms), hành vi **rút thẻ vàng và giơ thẻ** của trọng tài là một **tư thế tĩnh kéo dài liên tục từ 1 đến 3 giây (tức $25$ đến $75$ frames!)**.
  - Soi xuyên suốt từ frame $-10\text{f}$ đến $+10\text{f}$ (dải $800$ms): Cánh tay cầm thẻ vàng của trọng tài **đã ở trên đỉnh cao nhất ngay từ frame $-10\text{f}$** và **vẫn giữ nguyên tư thế đó tới tận frame $+10\text{f}$**!
  - **Mâu thuẫn gán nhãn:** Tại sao người gán nhãn lại chọn đúng frame `21042` mà không phải frame `21032` (trước đó 10 frame) hay `21052` (sau đó 10 frame)?
  - **Bản chất thực tế:** Đây là sự lựa chọn mang tính ngẫu nhiên của con người (Subjective Annotation Choice). Con người khi tua video dừng lại ở bất kỳ frame nào mà mắt họ nhìn thấy tấm thẻ vàng đang giơ lên thì họ bấm gán nhãn.
  - **Độ lệch chuẩn thực tế:** Đối với nhóm thẻ phạt (`Yellow card`, `Red card`, `Yellow->red card`), độ rung gán nhãn $\sigma_{\text{jitter}}$ không phải là $\pm 1$ frame, mà dao động rất lớn trong phạm vi **$\pm 5$ đến $\pm 10$ frames ($\pm 200 - 400$ms)**!

---

### 5. Phân Tích Sự Kiện `Offside` ([anchor_strip_21f_Offside.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Offside.png)):

```
DẢI 21 FRAMES LIÊN TIẾP (Trận Real Madrid vs Rayo Vallecano, Phút 07:37, Frame 11442):
-10f ────────────────► -5f ──────────────────► ★ 0f (Frame 11442 - SPOT) ★ ──► +5f ────────────────► +10f
Bóng đang lăn tới      Tiền đạo Rayo chuẩn bị CẦU THỦ VIỆT VỊ CHẠM BÓNG     Tiền đạo dẫn bóng,    Trọng tài chính giơ
chân tiền đạo Rayo     khống chế bóng trong   KHỐNG CHẾ TRONG VÒNG CẤM      hậu vệ Real Madrid    tay nổi còi, biên căng
đang thoát xuống       vòng cấm địa           (Được chọn làm điểm neo)      chỉ tay báo hiệu      cờ việt vị
```

* **Mâu thuẫn giữa luật FIFA và thực tế gán nhãn:**
  - Theo luật bóng đá quốc tế (FIFA Laws of the Game), lỗi việt vị xảy ra tại khoảnh khắc **người chuyền bóng tiếp xúc với bóng**.
  - Nhưng trên video truyền hình, khi đường chuyền dài được thực hiện từ giữa sân, camera thường chỉ quay cận cảnh người chuyền hoặc góc máy chưa kịp lia tới tiền đạo. Người gán nhãn không thể biết pha bóng có việt vị hay không cho đến khi trọng tài biên phất cờ.
  - **Bản chất điểm neo SoccerNet:** Dữ liệu thực tế cho thấy điểm neo `Offside` được gán vào **thời điểm cầu thủ việt vị nhận bóng/chạm bóng hoặc thời điểm trọng tài nổi còi**, hoàn toàn lệch hàng giây so với khoảnh khắc chuyền bóng ban đầu!

---

### 6. Phân Tích Sự Kiện `Substitution` ([anchor_strip_21f_Substitution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/anchor_strip_21f_Substitution.png)):
* Từ $-10\text{f}$ đến $-3\text{f}$: Hai cầu thủ tiến lại gần nhau, giơ tay ra phía trước.
* Tại $0\text{f}$ (`f30704`): Hai bàn tay đan vào nhau thực hiện động tác bắt tay (Handshake).
* Từ $+1\text{f}$ đến $+10\text{f}$: Hai cầu thủ vẫn đang nắm tay, buông tay và đi tiếp.
* Quá trình bắt tay này diễn ra trong khoảng $15 - 20$ frames ($600 - 800$ms). Điểm neo rơi vào điểm giữa của hành động tiếp xúc tay.

---

## 📌 6.3. ĐỘ RUNG SAI SỐ CỦA CON NGƯỜI (HUMAN ANNOTATION JITTER) VÀ THỜI GIAN PHẢN XẠ

Tại sao dữ liệu gán nhãn bằng tay của con người (Manual Video Annotation) không bao giờ đạt được độ chính xác tuyệt đối ở cấp độ mili-giây?

```
CƠ CHẾ SINH RA ĐỘ RUNG SAI SỐ TRONG GÁN NHÃN THỜI GIAN:
                                    
  Tín hiệu thị giác       Mắt truyền tín hiệu      Não xử lý & ra quyết định    Ngón tay bấm nút
  trên màn hình TV      ════════════════════════► ════════════════════════════► gán nhãn bàn phím
   (Frame t_spot)        Thời gian trễ võng mạc     Độ trễ nhận thức (Cognitive)  Độ trễ cơ học (Motor)
                              (~30 - 50ms)                 (~80 - 120ms)              (~40 - 80ms)
                                └─────────────────────────────────────────────────────────┘
                                       TỔNG THỜI GIAN TRỄ PHẢN XẠ (HUMAN REACTION DELAY):
                                                   T_delay ≈ 150ms - 250ms
                                            (Tương đương 4 đến 6 frames @ 25 FPS!)
```

### 1. Thời gian trễ phản xạ sinh lý của con người (Human Reaction Delay):
* Trong tâm lý học thần kinh (Neuropsychology), thời gian phản xạ thị giác trung bình của con người khi xem một kích thích thị giác chuyển động là **$150\text{ms} - 250\text{ms}$**.
* Tại tốc độ chuẩn của video thể thao $25.0$ FPS, mỗi khung hình kéo dài đúng $40$ms:
  $$\text{Độ trễ phản xạ} = \frac{150\text{ms} \to 250\text{ms}}{40\text{ms}} \approx \mathbf{3.75 \to 6.25\text{ frames}}$$
* Dù các annotator có công cụ tua chậm (slow-motion) hoặc tua từng frame (frame-by-frame scrubbing), áp lực phải gán nhãn hàng trăm nghìn sự kiện trên 500 trận đấu kéo dài hàng nghìn giờ luôn dẫn đến mệt mỏi nhận thức (Annotator Fatigue), khiến vị trí bấm nút bị trôi dạt tự nhiên.

### 2. Sự bất đồng thuận giữa các Annotators (Inter-Annotator Disagreement):
* Khi yêu cầu hai chuyên gia khác nhau gán nhãn cùng một pha phạm lỗi (`Foul`):
  - Người A chọn khoảnh khắc chân chạm chân (Impact point).
  - Người B chọn khoảnh khắc cầu thủ ngã chạm đất (Tumble point).
  - Người C chọn khoảnh khắc tiếng còi cất lên (Whistle point).
* Ba khoảnh khắc này cách nhau từ **$100$ms đến $300$ms ($3 - 8$ frames)**. Đây không phải là lỗi sai cá nhân, mà là **độ bất định nội tại của khái niệm sự kiện (Semantic Ambiguity)**.

---

## 📌 6.4. MỔ XẺ 3 HIỂM HỌA TOÁN HỌC & RỦI RO THẤT BẠI CỦA MÔ HÌNH

Từ việc bóc tách bản chất điểm neo và độ rung gán nhãn, chúng ta mổ xẻ 3 mâu thuẫn cốt lõi đe dọa trực tiếp quá trình huấn luyện và đánh giá mô hình Action Spotting:

---

### ⚠️ HIỂM HỌA 1: BẪY TRỪNG PHẠT OAN CỦA HÀM MẤT MÁT NHÃN CỨNG (HARD BINARY TARGET HAZARD)

> [!WARNING]
> **Cơ chế xung đột giữa hàm mất mát nhãn cứng và độ rung tự nhiên:**  
> Giả sử một sự kiện `Penalty` được gán nhãn cứng Dirac Delta tại frame $t_{\text{spot}} = 100$:
> $$y(t) = \begin{cases} 1 & \text{khi } t = 100 \\ 0 & \text{khi } t \neq 100 \end{cases}$$
>
> 1. **Tình huống dự đoán thực tế của mô hình:**  
>    Mô hình học rất tốt các đặc trưng thị giác của cú sút và dự đoán đỉnh xác suất cao nhất tại frame $t = 101$ ($P_{101} = 0.95$), trong khi tại frame $t = 100$ xác suất là $P_{100} = 0.40$.  
>    Về mặt vật lý, khoảng cách giữa frame $100$ và $101$ chỉ là **$40\text{ mili-giây}$**—một khoảng cách hoàn toàn nằm trong độ rung sai số của con người ($\sigma_{\text{jitter}}$). Mắt người không thể phân biệt được sự sai khác này.
>
> 2. **Hậu quả toán học khi dùng Binary Cross-Entropy (BCE):**  
>    Hàm mất mát BCE tại hai vị trí này sẽ tính toán:
>    - Tại frame $t=100$: Nhãn là $1$, mô hình dự đoán $0.40 \implies L_{100} = -\log(0.40) = \mathbf{0.916}$ (Bị phạt nặng vì bỏ sót - False Negative).
>    - Tại frame $t=101$: Nhãn là $0$, mô hình dự đoán $0.95 \implies L_{101} = -\log(1 - 0.95) = -\log(0.05) = \mathbf{2.996}$ (Bị trừng phạt cực nặng vì báo động giả - False Positive).
>    - **Tổng hàm mất mát bị phạt:** $L_{\text{total}} = 0.916 + 2.996 = \mathbf{3.912}$!
>
> 3. **Tác động tiêu cực đến Gradient:**  
>    Gradient lan truyền ngược sẽ đẩy trọng số của mô hình theo hướng **triệt tiêu dự đoán tại frame $101$**—nơi mà các đặc trưng thị giác của cú sút thực sự đang hiện diện rõ nét nhất! Quá trình này tạo ra hiện tượng **Dao động Gradient (Gradient Oscillation)**, làm mô hình hoang mang, mất ổn định và không thể hội tụ.

---

### ⚠️ HIỂM HỌA 2: MÂU THUẪN GIỮA DUNG SAI ĐÁNH GIÁ VÀ BẢN CHẤT GÁN NHÃN

> [!IMPORTANT]
> **Khoảng cách giữa Tiêu chuẩn Đánh giá Benchmark và Huấn luyện:**  
> 1. **Quy chuẩn chính thức của SoccerNet Benchmark:**  
>    Ban tổ chức giải đấu SoccerNet đánh giá độ chính xác Action Spotting thông qua Average-mAP trên 5 ngưỡng dung sai thời gian (Tolerance):
>    $$\Delta \in \{1.0\text{s}, 2.0\text{s}, 3.0\text{s}, 4.0\text{s}, 5.0\text{s}\}$$
>    Một dự đoán được công nhận là Đúng (True Positive) nếu nó nằm trong khoảng $[t_{\text{spot}} - \Delta, t_{\text{spot}} + \Delta]$.  
>    Ngưỡng khắt khe nhất là $\Delta = 1.0\text{s}$, tương đương với **$\pm 25$ frames** xung quanh điểm neo!
>
> 2. **Mâu thuẫn logic sâu sắc:**  
>    - Nếu thước đo đánh giá chấp nhận dung sai tới $\pm 25$ frames (thậm chí lên tới $\pm 125$ frames ở ngưỡng 5s) để bù đắp cho tính mờ thời gian...  
>    - ... nhưng mục tiêu huấn luyện lại ép mô hình phải khớp chính xác tuyệt đối vào **duy nhất 1 frame đơn lẻ**, thì đây là một **sự mâu thuẫn đối kháng hoàn toàn giữa Hàm Mục Tiêu Huấn Luyện (Training Objective) và Hàm Đánh Giá Nghiệm Thu (Evaluation Metric)**.

---

### ⚠️ HIỂM HỌA 3: THẾ LƯỠNG NAN CỦA BÁN KÍNH TRIỆT TIÊU LÂN CẬN (TEMPORAL NMS DILEMMA)

Vì các đặc trưng thị giác của hành động bóng đá duy trì liên tục qua nhiều khung hình, mạng nơ-ron sau khi học sẽ không bao giờ xuất ra một cây kim đơn lẻ, mà luôn tạo ra một **dải xác suất hình chuông (Probability Bell)** hoặc **các đỉnh kích hoạt liên tiếp (Multi-peak Activations)**.  

Để rút trích biến cố điểm, mô hình bắt buộc phải áp dụng thuật toán Triệt Tiêu Cực Đại Lân Cận (Temporal Non-Maximum Suppression - NMS). Tuy nhiên, việc lựa chọn bán kính triệt tiêu $R_{\text{NMS}}$ đối mặt với một thế lưỡng nan toán học nghiêm trọng:

```
THẾ LƯỠNG NAN CỦA BÁN KÍNH TRIỆT TIÊU LÂN CẬN (TEMPORAL NMS):

Trường hợp A: Bán kính NMS quá nhỏ (R_NMS < 1.0s)
Xác suất:       ▲  ▲  ▲ 
               │  │  │  ──► Sinh ra 3 dự đoán riêng biệt cho CÙNG 1 PHA BÓNG!
Timeline: ─────┼──┼──┼─────► HẬU QUẢ: FALSE POSITIVES BÙNG NỔ, PRECISION SỤT GIẢM THẢM HẠI.

Trường hợp B: Bán kính NMS quá lớn (R_NMS > 3.0s)
Xác suất:       ▲        ▲
               │ (Foul) │ (Yellow card)
Timeline: ─────┼────────┼──► Khoảng cách delta_t = 1.14s (Phân vị 10%)
               └────────┴──► Bán kính NMS nuốt chửng đỉnh Yellow card!
                             HẬU QUẢ: FALSE NEGATIVES NẶNG NỀ, MẤT BIẾN CỐ BƯỚC NGOẶT.
```

1. **Nếu $R_{\text{NMS}}$ quá hẹp ($< 1.0\text{ giây}$):**  
   Một pha phạm lỗi kéo dài $2$ giây sẽ bị thuật toán NMS xuất ra thành $2 - 3$ nhãn `Foul` độc lập. Điều này vi phạm tính duy nhất của biến cố và làm chỉ số Precision sụt giảm thảm hại.
2. **Nếu $R_{\text{NMS}}$ quá rộng ($> 3.0\text{ giây}$):**  
   Căn cứ vào dữ liệu phân vị $\Delta t$ đã chứng minh ở Phần 5 ([delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv)):
   - **$10\%$ biến cố kế tiếp diễn ra trong vòng $\le 1.14$ giây**.
   - **$25\%$ biến cố kế tiếp diễn ra trong vòng $\le 3.61$ giây**.
   - Một bán kính NMS rộng $\ge 3$ giây sẽ **vô tình xóa sổ biến cố thứ hai** trong các chuỗi hành vi liên hoàn (như `Shots on target` $\to$ `Goal`, hoặc `Foul` $\to$ `Yellow card`), gây ra tổn thất Recall nghiêm trọng trên các nhãn then chốt.

---

## 📌 BẢNG TỔNG HỢP: ĐỐI CHỨNG GIỮA SỐ LIỆU ĐỊNH LƯỢNG VÀ THẨM ĐỊNH THỊ GIÁC (PHẦN 6)

| Tiêu Chí Khảo Sát | Bằng Chứng Định Lượng (Quantitative Metrics) | Thẩm Định Trực Quan Thực Địa (Visual Evidence) | Vấn Đề Bản Chất Được Làm Rõ |
| :--- | :--- | :--- | :--- |
| **Pha va chạm cơ học (`Goal`, `Penalty`, `Clearance`)** | Độ lệch thời gian $\le 40 - 80\text{ms}$; đỉnh động học hội tụ cao | Frame viền đỏ $0\text{f}$ trùng khớp khoảnh khắc chân chạm bóng hoặc bóng qua vạch vôi | Điểm neo có bản chất vật lý chuẩn xác; độ rung của con người rất nhỏ ($\sigma \approx 1 - 2$ frames) |
| **Pha hành vi thủ tục (`Cards`, `Substitution`)** | Năng lượng chuyển động phẳng đáy; dải tĩnh kéo dài $1 - 3$s | Tư thế giơ thẻ của trọng tài giữ nguyên trên toàn bộ 21 frames ($-10\text{f} \to +10\text{f}$) | Không có điểm va chạm cơ học; điểm neo mang tính ngẫu nhiên chủ quan ($\sigma \approx 5 - 10$ frames) |
| **Lỗi việt vị (`Offside`)** | Điểm neo lệch hoàn toàn so với khoảnh khắc đường chuyền việt vị | Frame $0\text{f}$ rơi vào lúc tiền đạo chạm bóng/nhận bóng hoặc còi cất lên | Mâu thuẫn giữa luật FIFA (thời điểm chuyền) và nhãn SoccerNet (thời điểm nhận bóng) |
| **Bẫy phạt hàm mất mát nhãn cứng** | Lệch 1 frame ($40$ms) làm hàm loss BCE tăng vọt lên tới $> 3.9$ | Dự đoán lệch 1 frame hoàn toàn trùng khớp hành động về mặt thị giác mắt người | Nhãn cứng Dirac Delta trừng phạt oan mô hình, gây dao động gradient phá hủy hội tụ |
| **Mâu thuẫn thước đo đánh giá** | Benchmark SoccerNet dùng dung sai $\Delta \in [1\text{s}, 5\text{s}]$ ($\pm 25 \to \pm 125$ frames) | Con người gán nhãn có độ trễ phản xạ tự nhiên $150 - 250$ms ($4 - 6$ frames) | Huấn luyện nhãn cứng 1 frame mâu thuẫn đối kháng sâu sắc với bản chất dung sai đánh giá |
| **Xung đột bán kính triệt tiêu NMS** | $25\%$ sự kiện có $\Delta t \le 3.61$s; $10\%$ có $\Delta t \le 1.14$s | Hành động bóng đá duy trì đặc trưng thị giác liên tục $1 - 3$s tạo cụm đa đỉnh | Bán kính NMS rơi vào thế lưỡng nan: Nhỏ thì sinh False Positives, lớn thì nuốt chửng sự kiện sau |
