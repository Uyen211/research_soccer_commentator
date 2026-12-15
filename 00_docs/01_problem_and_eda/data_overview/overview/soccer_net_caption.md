# Tổng Quan Bộ Dữ Liệu SoccerNet-Caption

**SoccerNet-Caption** là bộ dữ liệu chuẩn mực được xây dựng cho bài toán **Dense Video Captioning** trong bóng đá: hệ thống vừa phải định vị chính xác thời điểm xuất hiện của các tình huống trong video, vừa sinh ra câu mô tả/bình luận tự nhiên tương ứng.

---

## 1. Quy Mô và Tài Nguyên Dữ Liệu

### 1.1. Video và Đặc Trưng Hình Ảnh
* **Quy mô:** **471 video trận đấu truyền hình** đầy đủ ở 2 độ phân giải:
  * **HQ (720p)**: Phục vụ trực quan hóa và trích xuất chi tiết.
  * **LQ (224p)**: Phục vụ huấn luyện mô hình nhẹ, tiết kiệm tài nguyên.
* **Pre-extracted Features:** Cung cấp đặc trưng trích xuất sẵn với tần suất **2 FPS**, giúp giảm tải chi phí tính toán khi huấn luyện mô hình.
* **Tập Challenge:** Gồm **42 trận đấu độc lập** dùng để đánh giá trên bảng xếp hạng chính thức.

### 1.2. Bình Luận Định Vị Thời Gian (Timestamped Commentaries)
* **Tổng số lượng:** **36.894 câu bình luận** trên **715,9 giờ video**.
* **Mật độ bình luận:** Trung bình đạt **78,33 bình luận/trận** (~1 câu bình luận sau mỗi 68 - 70 giây).
* **Bản chất nhãn:** Đây là các câu bình luận truyền hình được gắn mốc thời gian (*time-grounded commentary text*), mang tính liên tục và ngữ cảnh tự nhiên, khác với các nhãn phân loại sự kiện thị giác tức thời (Action Spotting) trong SoccerNet-v2.

### 1.3. Tài Liệu Tham Khảo Chính Thức
* **Bài báo khoa học:** [SoccerNet-Caption: Dense Video Captioning for Soccer Broadcasts Commentaries (CVPRW 2023)](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/papers/Mkhallati_SoccerNet-Caption_Dense_Video_Captioning_for_Soccer_Broadcasts_Commentaries_CVPRW_2023_paper.pdf)
* **Mã nguồn baseline:** [Repository GitHub chính thức (SoccerNet/sn-caption)](https://github.com/SoccerNet/sn-caption)
* **Cổng dữ liệu:** [SoccerNet Official Data Portal](https://www.soccer-net.org/data)

---

## 2. Cấu Trúc Gán Nhãn & Các Cấp Độ Ẩn Danh

Điểm đặc trưng cốt lõi của SoccerNet-Caption là cung cấp **3 phiên bản văn bản** cho cùng một câu bình luận nhằm phục vụ các mức độ thông tin thực thể (Entity Information) khác nhau:

### 2.1. Ba Phiên Bản Văn Bản (Text Variants)

1. **Original (Bình luận gốc, giữ nguyên tên riêng):**
   > *“Mark Clattenburg blows the whistle, Javier Pastore (Paris SG) is penalised for a foul. Barcelona are awarded a free kick from a dangerous position.”*
   * Chứa đầy đủ tên trọng tài, tên cầu thủ, tên đội bóng và diễn giải chi tiết tình huống.

2. **Identified (Ẩn danh nhưng giữ định danh nhất quán):**
   > *“[REFEREE] blows the whistle, [PLAYER][uid] ([TEAM][uid]) is penalised for a foul...”*
   * Tên thật được thay thế bằng token kèm định danh duy nhất (`uid`). Giúp mô hình học cách tham chiếu nhất quán cùng một thực thể trong suốt trận đấu.

3. **Anonymized (Ẩn danh tổng quát):**
   > *“[REFEREE] blows the whistle, [PLAYER] ([TEAM]) is penalised for a foul...”*
   * Chỉ giữ lại loại thực thể tổng quát (`[PLAYER]`, `[TEAM]`, `[REFEREE]`, `[COACH]`), loại bỏ hoàn toàn ID cá nhân riêng biệt.

> **Quy trình gán nhãn thực thể của tác giả:** Nhóm nghiên cứu sử dụng metadata trận đấu, danh sách đăng ký thi đấu và đội hình để đối sánh chuỗi tên cầu thủ, sau đó thay bằng token tương ứng kết hợp hiệu chỉnh thủ công để xử lý các biến thể tên gọi. Đây là quy trình bán tự động có kiểm duyệt, không phải thao tác regex đơn thuần.

---

### 2.2. Các Trường Thông Tin Trong File Annotation (`Labels-caption.json`)

Mỗi câu bình luận trong file JSON đi kèm các thuộc tính ngữ nghĩa sau:

| Trường thông tin | Kiểu dữ liệu | Diễn giải ý nghĩa |
| :--- | :---: | :--- |
| `gameTime` | String | Thời điểm hiển thị trên đồng hồ truyền hình (vd: `"1 - 22:45"`) |
| `position` / `timestamp` | Float / Int | Mốc thời gian định vị trong file video (đơn vị: giây hoặc mili-giây) |
| `half` | Int | Hiệp thi đấu (`1` hoặc `2`) |
| `original_comment` | String | Câu bình luận gốc chứa tên thật (nếu có trong bản mở rộng) |
| `identified_comment` | String | Câu bình luận đã thay thế tên bằng token có định danh (`[PLAYER][uid]`) |
| `anonymized_comment` | String | Câu bình luận đã thay thế tên bằng token tổng quát (`[PLAYER]`, `[TEAM]`) |
| `key_moment_flag` | Boolean | Cờ đánh dấu bình luận có liên quan đến khoảnh khắc bước ngoặt hay không |
| `contextual_label` | String | Phân loại ngữ cảnh của bình luận (*corner*, *substitution*, *y-card*, *soccer-ball*, *injury*, *whistle*, *funfact*...) |

Mỗi trận đấu còn đi kèm metadata bổ trợ: đội hình ra sân (lineups), số áo, vị trí thi đấu và danh sách thay người (substitutions).

> [!NOTE]
> **Lưu ý khi lập trình Dataloader:** Tên trường JSON cụ thể và đơn vị timestamp (giây hay mili-giây) cần được kiểm tra linh hoạt từ file nhãn thực tế tải về; không nên mặc định cấu trúc trường giống hệt với `Labels-v2.json`.
