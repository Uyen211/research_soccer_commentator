# Phân Tích Sự Nhập Nhằng Không - Thời Gian Giữa 17 Nhãn Sự Kiện SoccerNet-v2
## (Spatial-Temporal Label Ambiguity & Semantic Conflicts)

> **Bản chất của vấn đề:**  
> Sự nhập nhằng (Ambiguity) giữa 17 nhãn trong SoccerNet-v2 bắt nguồn từ việc các **hành vi cơ học (Kinetics)** ở cấp độ khung hình gần như đồng nhất, nhưng ngữ nghĩa của lớp nhãn lại bị chi phối bởi:
> 1. **Tọa độ không gian (Spatial Coordinates)** trên mặt sân.
> 2. **Tính nhân quả và kết quả trễ theo thời gian (Temporal Causality & Latency)**.
> 3. **Thói quen cắt chuyển góc máy của đạo diễn truyền hình (Broadcast Production Bias)**.

---

## 1. Nhóm Dứt Điểm & Kết Quả: `Shots on target` ↔ `Shots off target` ↔ `Goal` ↔ `Penalty`

Đây là nhóm nhãn có xung đột lớn nhất về tính nhân quả thời gian (Temporal Latency).

```text
[Khoảnh khắc t0: Cú sút] ── (1 - 3 giây sau) ──> [Bóng vào lưới]        => Nhãn: Goal
                         ── (1 - 3 giây sau) ──> [Thủ môn đẩy ra]       => Nhãn: Shots on target
                         ── (1 - 3 giây sau) ──> [Bóng bay chệch cột]   => Nhãn: Shots off target
```

* **Xung đột động học (Kinetic Ambiguity):**  
  Tại thời điểm $t_0$ (mốc gán nhãn anchor), tư thế vung chân, gia tốc sút bóng và chuyển động cơ thể giữa cú sút thành bàn, sút trúng đích bị cản phá hay sút ra ngoài là hoàn toàn giống nhau.
* **Độ trễ thời gian (Temporal Lag):**  
  Nhãn không thể xác định tại thời điểm $t_0$. Mô hình buộc phải quan sát cửa sổ thời gian tương lai $[t_0, t_0 + \Delta t]$ (từ $1.5$ đến $3.0$ giây) để theo dõi quỹ đạo bóng hoặc phản ứng của thủ môn/khán giả:
  * Nếu bóng đập cột dọc/xà ngang bật ra ngoài: là `Shots off target`.
  * Nếu bóng đập cột dọc/xà ngang rồi bay vào lưới: chuyển thành `Goal`.
  * Nếu bóng đập cột dọc bật ra cho tiền đạo khác sút tiếp: pha sút đầu tiên vẫn là `Shots off target`.
* **Nhập nhằng với `Penalty`:**  
  Quả phạt đền thực chất là một cú `Shots on target` hoặc `Goal`, nhưng bị ghi đè bởi nhãn `Penalty`. Nếu mô hình chỉ nhận diện hành vi sút và bóng vào lưới mà bỏ qua ngữ cảnh không gian (chỉ có 1 người đối mặt thủ môn trên chấm 11m, các cầu thủ khác đứng ngoài vòng cung 16m50), nó sẽ nhầm lẫn nghiêm trọng giữa `Goal` và `Penalty`.

---

## 2. Nhóm Ranh Giới Không Gian: `Foul` ↔ `Penalty`

Sự khác biệt giữa hai nhãn này không nằm ở động tác mà nằm hoàn toàn ở hệ quy chiếu tọa độ 2D/3D trên mặt sân.

| Tiêu Chí | `Foul` (Phạm Lỗi Thông Thường) | `Penalty` (Phạt Đền) |
| :--- | :--- | :--- |
| **Hành vi vật lý** | Ngáng chân, kéo áo, chuồi bóng nguy hiểm, cản người. | Y hệt `Foul`. |
| **Vị trí không gian** | Ngoài khu vực 16m50 (dù chỉ cách mép vạch 5cm). | Nằm hoàn toàn bên trong vạch 16m50 của đội phòng ngự. |
| **Anchor quy ước** | Gán tại khoảnh khắc va chạm vật lý ($t_{\text{va\_cham}}$). | Gán tại khoảnh khắc sút quả 11m ($t_{\text{sut}}$ - diễn ra sau đó hàng chục giây). |

* **Nghịch lý gán nhãn:** Khi một pha phạm lỗi dẫn đến penalty diễn ra, SoccerNet-v2 không gán nhãn `Foul` tại thời điểm va chạm, mà gán nhãn `Penalty` tại thời điểm cầu thủ thực hiện quả đá phạt (có thể cách nhau $1 - 2$ phút chuẩn bị). Mô hình temporal thông thường rất dễ kích hoạt nhầm nhãn `Foul` ngay lúc có pha đốn ngã trong vòng cấm.

---

## 3. Nhóm Nghịch Đảo Thời Gian: `Offside` ↔ Các Pha Chuyền Bóng / `Indirect free-kick`

`Offside` là nhãn khó nắm bắt nhất đối với các mạng nơ-ron chuỗi (RNN, Temporal CNN, Transformers) do tính chất nghịch đảo thời gian (Retroactive Annotation).

* **Độ lệch mốc thời gian:**
  * Theo luật/quy ước lý thuyết: Anchor gắn với pha bóng việt vị. Nhưng trong thực tế video truyền hình, mốc `Offside` thường chỉ được xác nhận khi cầu thủ chạm bóng hoặc trọng tài biên căng cờ ($3 - 7$ giây sau đường chuyền).
  * Dấu hiệu trực quan xác nhận lỗi (Visual Trigger): trọng tài biên giơ cờ, trọng tài chính cắt còi dừng trận, cầu thủ phòng ngự dừng chạy và giơ tay.
* **Xung đột phân loại:**  
  Tại thời điểm chuyền bóng, pha bóng chỉ là một đường chuyền dài bình thường (Through pass / Cross). Nếu mô hình không có cơ chế chú ý hai chiều (Bi-directional Temporal Attention) với receptive field đủ rộng ($> 10$ giây), nó không thể phân biệt giữa một pha kiến tạo hợp lệ và một pha việt vị.
* **Nhầm lẫn tiếp diễn:**  
  Sau quả việt vị, đội phòng ngự sẽ thực hiện đá phạt gián tiếp (`Indirect free-kick`). Do đạo diễn truyền hình thường chèn replay pha việt vị, khi cắt về luồng trực tiếp thì cầu thủ đã chuẩn bị đá phạt, khiến mô hình dễ gắn nhãn đè lên nhau giữa `Offside` và đá phạt.

---

## 4. Nhóm Tương Đồng Vị Trí & Tư Thế: `Goal-kick` ↔ `Free-kick` ↔ `Corner`

Cả ba tình huống này đều thuộc nhóm bóng chết đưa vào cuộc (Set pieces), dẫn đến độ tương đồng khung hình tĩnh (Spatial Feature Similarity) rất lớn.

* **`Goal-kick` (phát bóng lên) vs `Free-kick` (đá phạt) gần vòng cấm:**
  * Thủ môn đứng trước một quả bóng tĩnh và sút bổng lên giữa sân.
  * Nếu điểm đặt bóng nằm ở vạch 5m50: là phát bóng lên (SoccerNet xếp vào `Ball out of play` hoặc `Indirect free-kick` tùy giải).
  * Nếu điểm đặt bóng cách đó 1 mét ra phía ngoài do bị đối phương phạm lỗi trước đó: là `Free-kick`.
  * *Điểm nghẽn:* Nếu độ phân giải thấp (bản 224p) hoặc camera góc rộng không thấy rõ vạch 5m50, mô hình trích xuất đặc trưng hình ảnh không thể phân biệt nổi vị trí đặt bóng.
* **`Corner` (Phạt góc):**  
  Dễ phân biệt hơn nhờ vị trí cột cờ góc sân, nhưng vẫn dễ bị nhầm thời điểm anchor: cầu thủ thường chỉnh bóng, lùi lại, giơ tay ra hiệu nhiều lần trước khi chạm bóng thật sự; các mô hình phát hiện chuyển động dễ bị "bẫy" kích hoạt sớm (False Positive) ở các nhịp nhử.

---

## 5. Nhóm Chuyển Tiếp Trạng Thái: `Ball out of play` ↔ `Throw-in` ↔ `Corner`

Mọi tình huống đưa bóng vào cuộc đều bắt đầu bằng việc quả bóng rời sân.

```text
[Bóng lăn ra ngoài biên] ──> Tùy vị trí & Cầu thủ chạm bóng cuối:
                         ├── (Biên dọc) ───────────────────────────> Throw-in
                         ├── (Biên ngang + Chạm đội tấn công cuối) ─> Phát bóng lên (Ball out)
                         └── (Biên ngang + Chạm đội phòng ngự cuối) ─> Corner
```

* **Xung đột thời gian sát sườn:**
  * Nhãn `Ball out of play` được kích hoạt ngay khoảnh khắc bóng vượt qua vạch biên ($t_0$).
  * Nhãn `Throw-in` hoặc `Corner` được kích hoạt khi cầu thủ đưa bóng trở lại cuộc ($t_0 + 5\text{s}$ đến $t_0 + 15\text{s}$).
* **Sự nhập nhằng:** Cùng một chuỗi sự kiện, nếu mô hình học đặc trưng cục bộ quanh biên dọc, việc phân định ranh giới giữa "bóng vừa ra ngoài" (`Ball out of play`) và "động tác ném bóng" (`Throw-in`) dễ dẫn đến hiện tượng mô hình dự đoán trùng lặp (Double Detection) cả hai nhãn trên cùng một chuỗi chuyển động.

---

## 6. Nhóm Thủ Tục Hành Chính: `Foul` ↔ `Yellow card` ↔ `Red card` ↔ `Substitution`

Các nhãn này có sự can thiệp thô bạo nhất từ khâu biên tập truyền hình (Broadcast Production Bias).

* **Mất dấu vết không gian (Camera Cutaway):** Khi có phạm lỗi nặng dẫn đến thẻ (`Yellow card`, `Red card`) hoặc thay người (`Substitution`), đạo diễn thường cắt cảnh sang:
  * Góc quay cận cảnh mặt trọng tài, ban huấn luyện hoặc cầu thủ bị đau.
  * Bảng điện tử LED cầm tay của trọng tài thứ tư.
  * Góc quay khán đài hoặc chiếu lại pha quay chậm (Replay).
* **Độ lệch nhãn thẻ:**
  * Mô hình phát hiện được pha vào bóng ác ý (`Foul`), nhưng thẻ phạt thực tế được rút ra sau đó 30 đến 45 giây sau khi các cầu thủ xô xát hoặc sơ cứu.
  * Điểm anchor của thẻ phạt là lúc trọng tài giơ thẻ. Nếu góc quay lúc đó đang chiếu cận cảnh băng ghế dự bị và không quay trọng tài giơ thẻ (`not shown`), các đặc trưng trực quan hoàn toàn biến mất khỏi khung hình.

---

## 7. Nhóm Hành Vi Phòng Ngự: `Clearance` ↔ `Shots off target` ↔ `Foul`

* **`Clearance` vs `Shots off target`:** Động tác vung chân phá bóng giải nguy của một trung vệ trong vòng cấm có quỹ đạo, tư thế và vận tốc bóng bay lên cao gần như trùng khớp với một pha sút bóng vu vơ của tiền đạo. Sự khác biệt chỉ nằm ở hướng tấn công của đội bóng (Team Orientation) — điều mà các mô hình trích xuất đặc trưng video thuần túy (không gắn kèm tracking vị trí sân) gần như không nắm bắt được.
* **`Clearance` vs `Foul`:** Các pha tranh chấp bóng bổng (không chiến). Cầu thủ nhảy lên đánh đầu phá bóng (`Clearance`), nhưng nếu có va chạm cùi chỏ hoặc đẩy người từ phía sau khiến trọng tài cắt còi, nhãn lập tức chuyển thành `Foul`.