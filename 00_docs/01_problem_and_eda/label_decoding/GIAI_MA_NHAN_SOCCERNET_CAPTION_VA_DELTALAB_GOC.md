# 📑 BÁO CÁO GIẢI MÃ BẢN CHẤT NHÃN SOCCERNET-CAPTION & CƠ CHẾ DELTALAB GỐC

---

## I. BẢN CHẤT SỰ THẬT VỀ NHÃN TRONG BÀI TOÁN SOCCERNET-CAPTION

Trước đây, trong các phiên bản v3 và v4, chúng ta đã mắc phải một **ngộ nhận mang tính hệ thống**: nhầm lẫn giữa tập dữ liệu **SoccerNet-v2 (Action Spotting Challenge)** và tập dữ liệu **SoccerNet-Caption (Dense Video Captioning Challenge)**.

### 1. Sự thật về 15 nhãn trong `Labels-caption.json`
Bài toán SoccerNet-Caption hoàn toàn không dùng 17 nhãn hành động phân loại truyền thống của v2 (như Shots on target, Clearance, Kick-off...). Toàn bộ 471 trận đấu của tập Captioning sử dụng file nhãn duy nhất là `Labels-caption.json`. Khi thống kê toàn diện 36.894 câu bình luận trên toàn bộ tập dữ liệu (đã được lưu tại bảng thống kê [contextual_labels_distribution.csv](../../../03_experiments_and_results/01_eda/soccernet_caption/soccernet_caption_eda_results/tables/contextual_labels_distribution.csv)), phân phối nhãn thực tế như sau:

* **Nhãn rỗng `""` (Bóng sống không gắn icon)**: Chiếm tới **62,69%** (tương đương 23.128 câu).
* **`corner` (Phạt góc)**: 11,85% (4.371 câu).
* **`substitution` (Thay người)**: 7,24% (2.672 câu).
* **`y-card` (Thẻ vàng)**: 5,17% (1.907 câu).
* **`whistle` (Tiếng còi trọng tài)**: 3,84% (1.417 câu).
* **`soccer-ball` (Bàn thắng)**: 3,79% (1.399 câu).
* **`time` (Bù giờ / Mốc thời gian)**: 1,98% (732 câu).
* **`injury` (Chấn thương)**: 1,28% (471 câu).
* **Các nhãn phụ còn lại**: `penalty`, `r-card`, `funfact`, `attendance`, `penalty-missed`, `yr-card`, `soccer-ball-own` (mỗi loại dưới 0,7%).

> **Lưu ý quan trọng (15 nhãn thô vs. 13 lớp chuẩn `SoccerNet` SDK):**
> Tuy file `Labels-caption.json` thô có **15** chuỗi nhãn, hàm chính thức `getMetaDataTask("caption", "SoccerNet", 2)` của thư viện `SoccerNet` (được **DeLTA Lab gốc** trong `dataset.py` và toàn bộ các notebook của dự án sử dụng) chỉ giữ **13 lớp**:
> `{'corner': 0, 'substitution': 1, 'y-card': 2, 'whistle': 3, 'soccer-ball': 4, 'injury': 5, 'penalty': 6, 'yr-card': 7, 'r-card': 8, 'soccer-ball-own': 9, 'penalty-missed': 10, '': 11, 'comments': 12}`.
> Trong đó **3 nhãn phi thị giác/bên lề** (`time` 732, `funfact` 247, `attendance` 223 — tổng `1.202 / 36.894 ≈ 3,26%`) bị loại khỏi từ điển spotting, và `'comments'` (index `12`, `0` mẫu thực tế) là lớp giữ chỗ của SDK. Mọi bước train & eval đều dùng thống nhất chuẩn **13 lớp** này để so sánh trực tiếp với DeLTA Lab.

### 2. Ý nghĩa sống còn của nhãn rỗng `""`
Trước đây, chúng ta ngỡ rằng các câu có nhãn rỗng `""` là "bóng chết vô nghĩa" và dự định loại bỏ chúng. Tuy nhiên, khi đối chiếu trực tiếp vào file kết quả thực tế của Quán quân DeLTA Lab Baidu (tại [results_dense_captioning.json](../../../01_baselines/02_deltalab_baidu/result2/deltalab_gpt2/results_dense_captioning_test/england_epl/2014-2015/2015-05-17 - 18-00 Manchester United 1 - 1 Arsenal/results_dense_captioning.json)), chúng ta phát hiện:

> **Nhãn `""` chính là các pha bóng sống đặc sắc nhất trên sân cỏ!**  
> Đó là những khoảnh khắc cầu thủ sút xa từ ngoài vòng cấm, những đường chuyền kiến tạo chọc khe, các pha đột phá cánh hay các tình huống thủ môn bay người cứu thua. Vì hệ thống thu thập dữ liệu tự động của SoccerNet không có icon đồ họa riêng cho từng kỹ thuật bóng sống này, chúng được để trường `label` là chuỗi rỗng `""`.

Nếu gạt bỏ nhãn `""`, chúng ta sẽ **vứt bỏ hơn 62% tinh hoa bóng đá** của tập dữ liệu và khiến mô hình chỉ còn biết bình luận các tình huống bóng chết (thay người, phạt góc, rút thẻ).

---

## II. GIẢI MÃ CƠ CHẾ THỰC THI CỦA DELTALAB GỐC

Khi khảo sát trực tiếp mã nguồn của đội vô địch DeLTA Lab trong thư mục [deltalab/soccernet-caption-deltalab/](../../../01_baselines/02_deltalab_baidu/soccernet-caption-deltalab), quy trình chuẩn của họ được vận hành như sau:

### 1. Đầu ra của nhánh Spotting và Cơ chế NMS
* **Định nghĩa lớp sự kiện**: DeLTA Lab thiết lập một từ điển sự kiện chuẩn hóa từ `Labels-caption.json`, trong đó **nhãn rỗng `""` được xem là một lớp sự kiện độc lập hợp lệ**, đứng song hàng cùng `corner`, `substitution`, `y-card`, `soccer-ball`...
* **Cơ chế NMS (Class-wise NMS)**: 
  Trong mã nguồn huấn luyện và đánh giá (file [train.py](../../../01_baselines/02_deltalab_baidu/soccernet-caption-deltalab/train.py#L387-L408)), tác giả **không gom chung xác suất** thành một đại lượng vô hướng tổng quát rồi mới tìm đỉnh. Thay vào đó, họ **chạy thuật toán NMS độc lập trên từng lớp hành động riêng biệt**:
  * Mô hình dự đoán ma trận xác suất theo từng mốc thời gian cho từng lớp.
  * Với mỗi lớp hành động, thuật toán NMS quét qua chuỗi thời gian của riêng lớp đó (cửa sổ 30 giây, ngưỡng xác suất 0.7) để bắt các đỉnh cực trị địa phương.
  * Nhờ tách biệt theo từng lớp, đỉnh của pha "thay người" không bao giờ đè bẹp hay triệt tiêu đỉnh của pha "sút bóng sống" diễn ra lân cận.
* **Đóng gói đầu ra Spotting**: Toàn bộ các đỉnh tìm được từ tất cả các lớp được gom lại, gắn nhãn tương ứng (gồm cả nhãn `""`), sắp xếp theo thứ tự thời gian trận đấu và lưu vào file `results_spotting.json`.

### 2. Cách thức đưa dữ liệu vào nhánh Captioning
* **Giai đoạn huấn luyện Captioning**: 
  Trong mã nguồn nạp dữ liệu (file [dataset.py](../../../01_baselines/02_deltalab_baidu/soccernet-caption-deltalab/dataset.py#L428-L440)), mô hình ngôn ngữ được huấn luyện trên toàn bộ các câu bình luận có nhãn nằm trong danh mục sự kiện (bao gồm trọn vẹn cả các câu mang nhãn `""`). Với mỗi câu, một đoạn video clip 30 giây (căn giữa tại thời điểm diễn ra pha bóng) được trích xuất để ghép đôi với câu bình luận tiếng Anh tương ứng.
* **Giai đoạn suy luận toàn bộ hệ thống (End-to-End DVC)**:
  Trong luồng suy luận hoàn chỉnh (file [captioning.py](../../../01_baselines/02_deltalab_baidu/soccernet-caption-deltalab/captioning.py#L198-L230) và class `PredictionCaptions`), nhánh Captioning nhận trực tiếp danh sách các mốc thời gian từ file `results_spotting.json` mà nhánh Spotting vừa tìm được.
  Tại mỗi mốc thời gian đỉnh, hệ thống tự động cắt một clip video 30 giây tương ứng, đưa qua mạng Q-Former và GPT-2 để sinh lời bình tự nhiên, sau đó ghép nối thành file kết quả cuối cùng `results_dense_captioning.json`.

---

## III. BÀI HỌC ÁP DỤNG TRỰC TIẾP VÀO HỆ THỐNG V5

Từ những phát hiện thực nghiệm mang tính bước ngoặt trên, kiến trúc v5 của chúng ta cần tiếp thu toàn bộ tinh hoa này:

1. **Giữ lại trọn vẹn các câu bình luận mang nhãn `""`**: Không bao giờ loại bỏ nhãn rỗng. Định nghĩa nhãn rỗng như một lớp sự kiện "Bóng sống tấn công" để mô hình vừa định vị được các pha bóng động, vừa học được vốn từ vựng phong phú nhất của bình luận viên.
2. **Kế thừa cơ chế NMS theo từng lớp (Class-wise NMS)**: Thay vì chạy NMS trên một đường cong xác suất tổng hợp dễ gây nhiễu, ta áp dụng NMS độc lập trên từng kênh sự kiện theo đúng chuẩn DeLTA Lab.
3. **Đồng bộ hóa nhãn thuần khiết SoccerNet-Caption**: Xóa bỏ hoàn toàn dấu vết của bộ 17 nhãn SoccerNet-v2, bảo đảm hệ thống từ khâu nạp dữ liệu E2E-Spot đến khâu xuất file JSON đều trùng khớp 100% với chuẩn mực của cuộc thi SoccerNet Dense Video Captioning.
