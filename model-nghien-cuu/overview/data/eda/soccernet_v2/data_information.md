# Tổng Quan 17 Nhãn Sự Kiện Bộ Dữ Liệu SoccerNet-v2
## (SoccerNet-v2 Action Spotting: 17 Classes Specification & Timestamp Anchors)

> **Mục đích tài liệu:**  
> Tài liệu này tổng hợp cô đọng, quy chuẩn về **17 nhãn sự kiện (Action Spotting Benchmark)** trong tập dữ liệu **SoccerNet-v2**, bao gồm tên nhãn gốc, dịch nghĩa tiếng Việt, định nghĩa tình huống và quy ước mốc thời gian chuẩn (Timestamp Anchor) dùng để huấn luyện và đánh giá mô hình.

---

## 📌 BẢNG TRA CỨU 17 NHÃN SỰ KIỆN SOCCERNET-V2

| STT | Nhãn Gốc (Class) | Dịch Nghĩa Tiếng Việt | Mô Tả Tình Huống | Mốc Thời Gian Chuẩn (Timestamp Anchor) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Goal** | Bàn thắng | Bóng lăn hoàn toàn qua vạch vôi cầu môn và được trọng tài công nhận là bàn thắng hợp lệ. | Khoảnh khắc bóng vượt qua mép sau vạch vôi khung thành. |
| **2** | **Penalty** | Phạt đền | Quả đá phạt trực tiếp từ chấm 11m do đội phòng ngự phạm lỗi trực tiếp trong vòng cấm địa của họ. | Khoảnh khắc cầu thủ chạm chân vào bóng để sút phạt đền. |
| **3** | **Kick-off** | Giao bóng | Động tác giao bóng từ vòng tròn giữa sân để bắt đầu trận đấu, hiệp 2, hiệp phụ hoặc sau mỗi bàn thắng. | Khoảnh khắc cầu thủ chạm bóng đầu tiên tại chấm giữa sân. |
| **4** | **Yellow card** | Thẻ vàng | Trọng tài rút thẻ vàng cảnh cáo hành vi phạm lỗi chiến thuật, phi thể thao hoặc liều lĩnh của cầu thủ. | Khoảnh khắc trọng tài giơ thẳng thẻ vàng lên không trung. |
| **5** | **Red card** | Thẻ đỏ trực tiếp | Trọng tài rút thẻ đỏ truất quyền thi đấu trực tiếp của cầu thủ do lỗi nghiêm trọng hoặc bạo lực. | Khoảnh khắc trọng tài giơ thẳng thẻ đỏ lên không trung. |
| **6** | **Yellow->red card** | Thẻ đỏ gián tiếp | Trọng tài phạt thẻ vàng thứ hai cho cùng một cầu thủ và rút tiếp thẻ đỏ truất quyền thi đấu. | Khoảnh khắc trọng tài giơ thẻ đỏ tiếp sau thẻ vàng thứ hai. |
| **7** | **Substitution** | Thay người | Quy trình thay thế cầu thủ đang thi đấu trên sân bằng cầu thủ dự bị theo hiệu lệnh trọng tài. | Khoảnh khắc hai cầu thủ bắt tay nhau tại mép đường biên dọc (hoặc cầu thủ dự bị chạm chân vào sân). |
| **8** | **Offside** | Việt vị | Tình huống cầu thủ nhận bóng ở vị trí việt vị tham gia tích cực vào pha bóng và bị trọng tài thổi phạt. | Khoảnh khắc tiền đạo nhận bóng / chạm bóng hoặc trọng tài cất còi dừng trận. |
| **9** | **Foul** | Phạm lỗi | Tình huống tranh chấp phạm quy (ngáng chân, đẩy người, kéo áo, chạm tay...) khiến trọng tài thổi còi dừng trận. | Khoảnh khắc xảy ra tác động vật lý / va chạm cơ học trực tiếp dẫn đến phạm lỗi. |
| **10** | **Corner** | Phạt góc | Quả đá phạt từ cung phạt góc ở góc sân khi bóng chạm cầu thủ phòng ngự đi ra hết đường biên ngang. | Khoảnh khắc cầu thủ chạm chân vào bóng để thực hiện quả phạt góc tại cột cờ. |
| **11** | **Direct free-kick** | Phạt trực tiếp | Quả đá phạt hàng rào cự ly gần có thể sút thẳng vào khung thành do lỗi trực tiếp bên ngoài vòng cấm. | Khoảnh khắc cầu thủ chạm chân vào bóng thực hiện cú đá phạt. |
| **12** | **Indirect free-kick** | Phạt gián tiếp | Tình huống đá phạt gián tiếp (phát bóng sau việt vị, thủ môn bắt bóng chuyền về, bóng chết đưa vào cuộc). | Khoảnh khắc cầu thủ chạm chân vào bóng chuyền hoặc đưa bóng trở lại cuộc thi đấu. |
| **13** | **Throw-in** | Ném biên | Đưa bóng trở lại sân bằng hai tay từ đường biên dọc sau khi bóng chạm đối phương đi ra ngoài biên dọc. | Khoảnh khắc quả bóng vừa rời hoàn toàn khỏi hai bàn tay của cầu thủ ném biên. |
| **14** | **Clearance** | Phá bóng | Cầu thủ phòng ngự hoặc thủ môn chủ động đá hoặc đánh đầu dứt khoát đưa bóng ra xa khu vực nguy hiểm. | Khoảnh khắc cầu thủ tiếp xúc bóng làm đổi hướng bóng giải nguy. |
| **15** | **Shots on target** | Sút trúng đích | Cú dứt điểm hướng thẳng về khung thành nhưng bị thủ môn cứu thua hoặc hậu vệ cản phá (không thành bàn). | Khoảnh khắc cầu thủ dứt điểm chạm / tác động lực vào bóng. |
| **16** | **Shots off target** | Sút ra ngoài | Cú dứt điểm đi chệch khung thành hoặc dội thẳng vào cột dọc / xà ngang bật ra ngoài mà không vào lưới. | Khoảnh khắc cầu thủ dứt điểm chạm / tác động lực vào bóng. |
| **17** | **Ball out of play** | Bóng ngoài cuộc | Bóng sống lăn hoặc bay hoàn toàn ra ngoài ranh giới sân thi đấu (biên dọc hoặc biên ngang). | Khoảnh khắc mép bóng vượt hoàn toàn qua mép ngoài vạch kẻ biên. |

---

## 📌 TÓM TẮT ĐẶC THÙ GẮN NHÃN CỦA SOCCERNET-V2

1. **Quy tắc nguyên nhân (Causal Action):**  
   Với các pha dứt điểm (`Shots on target`, `Shots off target`, `Goal`), mốc thời gian đều được gán ngay tại thời điểm **chạm bóng sút ($t_0$)**. Việc phân biệt nhãn phụ thuộc hoàn toàn vào kết quả diễn ra sau đó $1.5 - 3.0$ giây.
2. **Quy tắc trễ tín hiệu và luật chơi (Temporal Trigger vs Rule):**  
   Đối với `Offside`, theo luật lý thuyết là lúc chuyền bóng, nhưng trên video truyền hình, mốc ghi nhận thường gắn với lúc cầu thủ việt vị tiếp xúc bóng hoặc trọng tài biên căng cờ ($3 - 5$ giây sau).
3. **Quy tắc biểu tượng thủ tục (Procedural Event):**  
   Đối với `Yellow card`, `Red card`, `Yellow->red card`, `Substitution`, nhãn được kích hoạt tại khoảnh khắc **hoàn tất thủ tục** (trọng tài giơ thẳng tay thẻ lên không trung, hai cầu thủ bắt tay nhau đổi chỗ). Đây là những tư thế tĩnh kéo dài $1 - 3$ giây, có độ rung sai số gán nhãn lớn ($\sigma \approx 5 - 10$ frames).