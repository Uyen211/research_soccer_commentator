# CẨM NANG KHAI PHÁ DỮ LIỆU (EDA): TƯ DUY, NGUYÊN TẮC CỐT LÕI & BÀI HỌC THỰC CHIẾN

> **Tài liệu quy chuẩn phương pháp luận (Methodology & Guidelines)**  
> **Áp dụng cho:** Toàn bộ chuỗi nghiên cứu và khai phá dữ liệu thuộc dự án *SoccerCommentator* (SoccerNet-v2 Action Spotting, Captioning, và Video Understanding).  
> **Mục đích:** Định hình tư duy phân tích chuẩn khoa học, thiết lập các nguyên tắc khai phá bất di bất dịch, và lưu trữ các bài học xương máu được đúc rút từ thực tế phân tích dữ liệu thị giác.

---

## 🧭 PHẦN 1: BẢN CHẤT & TRIẾT LÝ CỐT LÕI CỦA EDA (PHILOSOPHY OF EDA)

### 1.1. EDA là gì và không phải là gì?
* **EDA KHÔNG PHẢI LÀ:**
  - Một thủ tục hành chính vẽ vài biểu đồ phân phối hay heatmap cho "đẹp báo cáo".
  - Một bài tập mô tả thống kê hời hợt (chỉ liệt kê số trung bình, độ lệch chuẩn, đếm số lượng).
  - Nơi để "kê đơn bốc thuốc" vội vã đưa ra các giải pháp kỹ thuật, mẹo vặt mô hình hay kiến trúc mạng.
* **BẢN CHẤT CỦA EDA LÀ:**
  - **Đi tìm sự thật khách quan (Truth-Seeking):** Bóc trần sự thật trần trụi của dữ liệu, không tô hồng, không phỏng đoán, không nhìn nhận qua lăng kính định kiến chủ quan.
  - **Phát hiện mâu thuẫn ngầm định (Latent Conflict Discovery):** Tìm ra những mâu thuẫn giữa quy ước gán nhãn lý thuyết và thực tế dữ liệu thu thập được; giữa giả định toán học của mô hình và bản chất vật lý của video.
  - **Định lượng các rào cản và rủi ro thất bại (Failure Mode Dissection):** Mổ xẻ cặn kẽ vì sao một mô hình có thể sụp đổ (collapse), vì sao tín hiệu bị triệt tiêu, vì sao nhãn bị mất ngữ cảnh trước khi bắt tay vào thiết kế kiến trúc hay huấn luyện.

### 1.2. Nguyên tắc ranh giới thép: "Tuyệt đối không kê đơn giải pháp khi đang chẩn đoán"
* **Quy tắc:** Trong giai đoạn EDA, **chỉ tập trung 100% vào việc trả lời: Vấn đề là gì? Bản chất của nó nằm ở đâu? Cơ chế toán học / vật lý / ngữ nghĩa nào sinh ra nó? Mức độ nghiêm trọng ra sao?**
* **Lý do khoa học:**
  - Khi người làm nghiên cứu vội vã nghĩ về giải pháp (ví dụ: *"dùng Focal Loss đi"*, *"dùng Letterboxing đi"*), não bộ sẽ lập tức dừng việc đào sâu vào vấn đề.
  - Sự vội vã đó che lấp đi các nguyên nhân cốt lõi sâu xa hơn (ví dụ: không phải mất cân bằng chỉ cần Focal Loss là xong, mà còn là vấn đề độ trễ phản ứng người gán nhãn, vấn đề sự kiện diễn ra ngoài tầm nhìn camera `not shown`, hay vấn đề mẫu bóng thi đấu lệch domain).
  - **Giải pháp chỉ có giá trị khi vấn đề được định nghĩa chính xác và thấu đáo.**

---

## ⚡ PHẦN 2: CÁC NGUYÊN TẮC VÀNG TRONG PHÂN TÍCH THỊ GIÁC & DỮ LIỆU ĐA PHƯƠNG THỨC

### 2.1. Cảnh giác với mô hình tham chiếu (Proxy Models / Pretrained Networks)
* **Bản chất:** Các mô hình Pretrained (như YOLOv8 trên COCO, ResNet trên ImageNet, CLIP...) được đưa vào EDA chỉ nhằm mục đích làm **công cụ đo đạc tham khảo (Measurement Proxy)**, tuyệt đối không được coi là Ground Truth.
* **Nguyên tắc kiểm chứng:**
  - Phải luôn đặt câu hỏi về **Domain Gap (Khoảng cách miền)**: Dữ liệu huấn luyện của mô hình tham chiếu có giống với dữ liệu bài toán không?
  - Luôn kiểm tra **kích thước mẫu hữu hiệu (Support Size / Detection Recall)**: Khi một bảng thống kê ghi nhận chiều rộng đối tượng, phải kiểm tra xem mô hình bắt được bao nhiêu phần trăm khung hình. Một con số trung bình dựa trên $10\%$ mẫu bắt được sẽ hoàn toàn sai lệch nếu diễn giải cho $100\%$ tổng thể.

### 2.2. Nguyên tắc thẩm định pixel thực tế (Ground-Truth Pixel Inspection)
* Không bao giờ được phép "phán đoán" chi tiết hình ảnh qua các ảnh thu nhỏ (thumbnail) hoặc ảnh ghép đa khung hình.
* Khi đưa ra bất kỳ nhận định thị giác nào:
  1. **Phải cắt riêng khung hình gốc (Original Resolution)** ở độ phân giải thực.
  2. **Phải zoom cận cảnh (Crop Zoom)** vào chính xác khu vực diễn ra hành vi (vùng tranh chấp, chân sút, tay cản phá, quả bóng).
  3. Nhận xét phải dựa trên cấu trúc pixel có thật (màu sắc, hình dạng, độ tương phản), không dựa trên trí tưởng tượng hay cảm tính.

### 2.3. Tôn trọng tri thức nghiệp vụ & bối cảnh thực địa (Domain Context & Physics)
* Dữ liệu thị giác thể thao gắn liền hữu cơ với:
  - **Luật thi đấu & Logic sự kiện:** Cú sút trúng đích (`Shots on target`) chỉ có nghĩa khi tồn tại mục tiêu (Khung thành & Thủ môn). Cắt cúp khung hình làm mất khung thành là triệt tiêu bản chất nhãn.
  - **Quy chuẩn trang thiết bị thực tế:** Màu sắc trang phục (áo sân nhà vs áo sân khách), mẫu bóng thi đấu theo mùa (bóng trắng mùa hè vs bóng vàng dạ quang mùa đông), góc máy truyền hình (chụp từ trên cao dồn sự kiện về nửa dưới).
  - Không thể hiểu đúng dữ liệu nếu tách rời khỏi bối cảnh thực địa sinh ra dữ liệu đó.

---

## 🩸 PHẦN 3: BÀI HỌC XƯƠNG MÁU ĐÚC RÚT TỪ CÁC SAI LẦM THỰC CHIẾN

Trong quá trình thực hiện EDA cho SoccerNet-v2, nhiều bài học kinh nghiệm sâu sắc đã được trả giá bằng chính các sai lệch cụ thể:

### ❌ Bài học 1: Bẫy quán tính nhận thức (Cognitive Bias) & Vụ ngộ nhận Quả bóng vs Chấm 11m
* **Sai lầm đã phạm phải:**
  - Khi quan sát khung hình sự kiện `Shots on target` (phút 02:23 trận Real Madrid vs Rayo Vallecano), người phân tích phát hiện một đốm tròn màu trắng rất rõ trong vòng cấm địa và lập tức ghi vào báo cáo: *"Quả bóng là đốm sáng màu trắng cực nhỏ ở khu vực tranh chấp"*.
* **Sự thật pixel khi zoom cận cảnh:**
  - Đốm tròn màu trắng nổi bật đó thực chất là **CHẤM PHẠT ĐỀN 11M (Penalty Spot)** của sân vận động Santiago Bernabéu!
  - Quả bóng thực sự **KHÔNG HỀ CÓ MÀU TRẮNG**, mà là **MÀU VÀNG DẠ QUANG (Yellow Hi-Vis)**, nằm ngay trước mũi chân sút của cầu thủ Rayo Vallecano. Trận đấu diễn ra ngày 20/12/2015 (tháng mùa đông), La Liga sử dụng mẫu bóng mùa đông chuyên dụng *Nike Ordem Hi-Vis*.
* **Bài học rút ra:**
  - **Quán tính nhận thức là kẻ thù số một của EDA:** Não bộ con người mặc định bóng đá thì bóng phải màu trắng. Chính thiên kiến đó đã khiến mắt người "nhìn thấy cái mình muốn thấy" thay vì "nhìn thấy cái thực tế đang tồn tại".
  - **Phải kiểm tra chéo các mốc vật lý:** Chấm phạt đền nằm cố định so với vạch 16m50 và đường bán nguyệt. Một vật thể đứng im trên vạch sân không thể là quả bóng trong một pha sút bóng sống.
  - **Bóc tách nguyên nhân mô hình:** Sai lầm này vô tình mở ra một phát hiện khoa học cực kỳ đắt giá: YOLOv8 (huấn luyện trên COCO với bóng trắng-đen) bỏ sót bóng tới $90\%$ không chỉ vì bóng nhỏ, mà còn vì **lệch phân phối màu sắc nghiêm trọng (Color Domain Shift)** giữa bóng mùa đông và bóng COCO chuẩn.

---

### ❌ Bài học 2: Sai lầm "Cầm đèn chạy trước ô tô" - Vội vã kết luận giải pháp
* **Sai lầm đã phạm phải:**
  - Trong các bản phân tích Phần 1 và Phần 2 đầu tiên, khi thấy nhãn mất cân bằng tỷ lệ $691.5\times$, báo cáo lập tức khuyến nghị: *"Cần sử dụng Class-Balanced Focal Loss kết hợp CB-Sampler"*; khi thấy nén khung hình làm méo tỉ lệ, lập tức khuyến nghị: *"Phải dùng Letterboxing và Zero-padding"*.
* **Hậu quả:**
  - Báo cáo bị mất đi tính chất khai phá dữ liệu nguyên bản, trở thành một bản thiết kế mô hình non nớt.
  - Việc vội vã đưa ra giải pháp làm che lấp đi việc phân tích các cơ chế thất bại cốt lõi: ví dụ, hiện tượng méo tỷ lệ $16:9 \to 1:1$ thực chất làm lệch góc vector động học (Kinematic angle) của chân sút như thế nào, làm sai lệch khoảng cách tương quan giữa hai cầu thủ ra sao.
* **Bài học rút ra:**
  - Giữ vững kỷ luật tư duy: **Chẩn đoán bệnh phải triệt để trước khi kê đơn.**
  - Chỉ được phép mô tả hiện tượng, cơ chế tác động, mâu thuẫn dữ liệu và rủi ro toán học/thị giác. Tuyệt đối không viết dù chỉ một dòng giải pháp kỹ thuật vào các báo cáo thành phần EDA.

---

### ❌ Bài học 3: Bẫy tin tưởng mù quáng vào số liệu trung bình của mô hình Proxy
* **Sai lầm đã phạm phải:**
  - Đọc bảng CSV đo đạc thấy thông số `Mean_Width = 13.8 px`, `Mean_Height = 12.2 px` của quả bóng liền vội vã dùng thông số này để kết luận về kích thước trung bình của quả bóng trên toàn bộ tập dữ liệu.
* **Sự thật khi bóc tách code và log:**
  - Mô hình Pretrained chỉ phát hiện được quả bóng ở đúng **3 trên tổng số 30 khung hình mẫu ($10\%$ recall)**.
  - Con số $13.8$ px chỉ đại diện cho 3 khung hình hiếm hoi mà quả bóng di chuyển chậm hoặc góc máy đặc biệt thuận lợi; nó **hoàn toàn bỏ qua 27 khung hình còn lại** nơi quả bóng bị nhòe chuyển động hoặc bị ngụy trang bởi màu sắc mùa đông.
* **Bài học rút ra:**
  - **Không bao giờ trích dẫn số đo định lượng của một công cụ dò tìm mà không kiểm tra độ bao phủ (Recall / Coverage) của chính công cụ đó.**
  - Sự thất bại của công cụ đo lường (YOLO bỏ sót 90%) bản thân nó chính là một kết quả EDA quan trọng nhất, chứng minh rằng không thể dựa dẫm vào các detector 2D thông thường để giải quyết bài toán.

---

### ❌ Bài học 4: Đánh giá cảm tính từ ảnh thu nhỏ dẫn đến chi tiết "ma"
* **Sai lầm đã phạm phải:**
  - Khi xem bảng ảnh tổng quan 4 ô, do kích thước hiển thị nhỏ, mắt người tự nội suy các chi tiết không có thật (như suy đoán sai lệch về số áo, hướng nhìn của cầu thủ, hoặc ngộ nhận về vị trí thủ môn).
* **Bài học rút ra:**
  - Quy trình phân tích thị giác phải có bước: **Tách nhỏ -> Phóng to (Zoom-in) -> Đo đạc pixel**.
  - Mọi nhận định chi tiết về đối tượng (cầu thủ nào, hành vi gì, bóng ở đâu) đều phải có ảnh zoom độ nét cao làm bằng chứng đính kèm.

---

## 🛠️ PHẦN 4: KHUNG QUY TRÌNH CHUẨN (SOP) KHI TIẾN HÀNH KHAI PHÁ DỮ LIỆU THỰC CHIẾN

Khi thực hiện phân tích cho bất kỳ phần nào tiếp theo (Phần 4, 5, 6, 7), quy trình 5 bước sau đây là bắt buộc:

```mermaid
graph TD
    A["Bước 1: Khảo sát Số liệu Định lượng (Tables & CSV)"] --> B["Bước 2: Kiểm chứng Độ tin cậy & Độ bao phủ của Công cụ đo"]
    B --> C["Bước 3: Thẩm định Trực quan Thị giác (Crop Zoom Pixel)"]
    C --> D["Bước 4: Mổ xẻ Chuyên sâu Bản chất Vấn đề (Không Kê Đơn)"]
    D --> E["Bước 5: Rà soát & Tự phản biện (Chống Quán tính Nhận thức)"]
```

### Chi tiết các bước thực thi:

1. **Bước 1: Khảo sát số liệu định lượng (Tables & CSV):**
   - Đọc kỹ số liệu thô từ các bảng kết quả trích xuất tự động (`tables/*.csv`).
   - Ghi nhận các giá trị thống kê: min, max, median, độ lệch chuẩn, phân phối phần trăm.

2. **Bước 2: Kiểm chứng độ tin cậy của công cụ đo:**
   - Kiểm tra mã nguồn sinh ra số liệu: mô hình nào tạo ra số liệu? Kích thước mẫu là bao nhiêu?
   - Xác định rõ giới hạn phương pháp luận (Methodological Limitation): công cụ này có bị thiên kiến không? Tỷ lệ bỏ sót là bao nhiêu?

3. **Bước 3: Thẩm định trực quan mắt thường trên ảnh thực tế (Ground-Truth Inspection):**
   - Tách tệp ảnh cần khảo sát thành các ảnh thành phần độc lập.
   - Phóng to khu vực trọng yếu ở độ phân giải gốc $100\%$.
   - Quan sát độc lập: màu sắc thực tế là gì? Đối tượng đang ở tọa độ nào? Có bị che khuất không? Có bị motion blur không?

4. **Bước 4: Mổ xẻ chuyên sâu bản chất vấn đề (Dissecting the Core Problem):**
   - Trả lời 3 câu hỏi cốt tử:
     + *Hiện tượng dữ liệu này thể hiện mâu thuẫn gì?*
     + *Nó triệt tiêu hoặc bóp méo thông tin vật lý / ngữ nghĩa nào?*
     + *Tại sao mạng nơ-ron học máy lại dễ bị tổn thương hoặc đưa ra phán đoán sai lầm trước hiện tượng này?*
   - **Tuyệt đối không viết bất kỳ khuyến nghị giải pháp kỹ thuật nào.**

5. **Bước 5: Rà soát & Tự phản biện (Sanity Check):**
   - Tự đặt câu hỏi: *"Mình có đang nhận định theo định kiến có sẵn không?"*, *"Chi tiết này có thực sự hiển thị trên pixel hay do mình tự suy diễn?"*.
   - Đối chiếu chéo giữa số liệu định lượng ở Bước 1 và thị giác ở Bước 3 xem có điểm nào mâu thuẫn hay không.

---

## 📌 PHẦN 5: BẢNG TRA CỨU ĐỐI CHIẾU NHANH (QUICK REFERENCE CHEATSHEET)

| Tình Huống Gặp Phải | Hành Động SAI (Cần tránh) ❌ | Hành Động ĐÚNG (Chuẩn mực EDA) ✅ |
| :--- | :--- | :--- |
| Thấy dữ liệu mất cân bằng nghiêm trọng ($691\times$) | Ghi: *"Nên dùng Focal loss, CB-Loss hoặc Oversampling"* | Phân tích cơ chế tích lũy gradient của lớp đa số đè bẹp lớp thiểu số; chỉ ra sự kiện hiếm mang tính đột biến cao nhưng năng lượng tín hiệu trong epoch quá nhỏ. |
| Thấy mô hình YOLO bắt trượt bóng $90\%$ | Bỏ qua hoặc chỉ lấy trung bình của $10\%$ còn lại | Phân tích Domain Gap giữa COCO và bóng đá truyền hình; mổ xẻ nguyên nhân kích thước sub-pixel và hiện tượng biến thiên màu bóng mùa đông. |
| Thấy một đốm sáng trắng trên sân cỏ | Vội vã kết luận đó là quả bóng đá | Kiểm tra lại vạch sân: đó có thể là chấm phạt đền 11m, chấm giao bóng giữa sân, hay mảnh rác; zoom sát pixel để xác định chính xác màu sắc và chuyển động thực tế. |
| Thấy nén ảnh $398 \to 224$ bị méo | Ghi: *"Phải dùng Letterbox padding để giữ tỷ lệ 16:9"* | Mổ xẻ hiện tượng co hẹp ngang $43.7\%$ làm biến dạng góc vung chân (Kinematic vector), bóp méo khoảng cách va chạm giữa 2 cầu thủ. |
| Thấy Random Crop làm mất khung thành | Ghi: *"Không nên crop mà nên giữ nguyên ảnh"* | Phân tích sự triệt tiêu ngữ nghĩa (Semantic Destruction): một sự kiện đòi hỏi mục tiêu (`Shots on target`) bị biến thành sự kiện vô căn cứ khi mất mốc quy chiếu không gian. |
