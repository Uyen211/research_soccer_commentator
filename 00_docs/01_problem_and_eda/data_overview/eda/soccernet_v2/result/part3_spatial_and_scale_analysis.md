# Báo Cáo Khai Phá Dữ Liệu (EDA): Phân Tích Chuyên Sâu Bản Chất Vấn Đề
## PHẦN 3: ĐẶC TRƯNG THỊ GIÁC, KHÔNG GIAN & QUY MÔ ĐỐI TƯỢNG (SPATIAL & SCALE DYNAMICS)

> **Căn cứ thực nghiệm đa phương thức (Multi-Modal Evidence):**  
> 1. **Dữ liệu đo đạc định lượng (Pretrained Proxy):** Bảng số liệu [object_scale_statistics_yolo.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/object_scale_statistics_yolo.csv).  
> 2. **Bản đồ phân bố không gian:** Biểu đồ mật độ hạt nhân [6_spatial_distribution_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/6_spatial_distribution_heatmap.png).  
> 3. **Thẩm định trực quan thực tế (Ground-Truth Visual Inspection):** Bảng ảnh đối chiếu 4 khung hình [resolution_and_crop_comparison.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/3_resolution_tests/resolution_and_crop_comparison.png).  
>
> **Nguyên tắc phân tích:**  
> - Bắt buộc kết hợp chặt chẽ giữa **số liệu định lượng của mô hình tham chiếu** và **quan sát thực tế từng chi tiết trên ảnh trích xuất gốc**.  
> - Tuyệt đối không phỏng đoán hay suy diễn cảm tính; mọi nhận xét phải bám sát chính xác từng pixel và bố cục hiển thị trên các khung hình.  
> - Tập trung mổ xẻ bản chất vấn đề và ràng buộc dữ liệu; **tuyệt đối không đưa ra giải pháp kỹ thuật hay khuyến nghị mô hình**.

---

## 📌 3.1. DỮ LIỆU ĐO ĐẠC ĐỊNH LƯỢNG (PRETRAINED YOLOv8-NANO) & CẢNH BÁO PHƯƠNG PHÁP LUẬN

### Bảng số liệu đo đạc tự động trên bản video 224p ($398 \times 224$ pixel):

| Đối Tượng Khảo Sát | Chiều Rộng TB (`Mean_Width_px`) | Chiều Cao TB (`Mean_Height_px`) | Diện Tích TB (`Mean_Area_px`) | Tỷ Lệ Diện Tích / Khung Hình (`Area_Pct`) | Tỷ Lệ Bắt Được Thực Tế Trên 30 Khung Hình Mẫu |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cầu thủ (`Player` - Class 0)** | $17.61 \pm 4.2$ px | $33.82 \pm 7.8$ px | $1.166.75$ px² | **$1.309\%$** | $30 / 30$ frames ($100\%$ nhận diện được người) |
| **Quả bóng (`Ball` - Class 32)** | $13.78 \pm 3.1$ px | $12.20 \pm 2.9$ px | $313.88$ px² | **$0.352\%$** | **$3 / 30$ frames ($10.0\%$ bắt được - Bỏ sót $90\%$)** |
| **Nền sân cỏ xanh (`Green_Pitch_Ratio`)** | — | — | — | **$62.421\%$** | Quét phân đoạn ngưỡng màu HSV |

> [!WARNING]
> **CẢNH BÁO PHƯƠNG PHÁP LUẬN TỪ SỐ LIỆU THỐNG KÊ:**  
> Con số kích thước quả bóng ($13.8 \times 12.2$ px, diện tích $313.88$ px²) trong bảng CSV **chỉ được tính toán dựa trên đúng 3 lần phát hiện hiếm hoi** của mô hình Pretrained YOLOv8-nano trên tổng số 30 khung hình sự kiện được lấy mẫu.  
> Ở 27 khung hình còn lại ($90\%$ số mẫu), mô hình Pretrained hoàn toàn không phát hiện được quả bóng. Điều này phản ánh một khoảng cách miền (Domain Gap) rất lớn giữa dữ liệu ảnh tự nhiên COCO (chụp bóng ở cự ly gần) và video bóng đá truyền hình (quả bóng di chuyển tốc độ cao ở cự ly xa).

---

## 📌 3.2. THẨM ĐỊNH THỊ GIÁC TRỰC QUAN MẮT THƯỜNG TRÊN ẢNH THỰC TẾ (GROUND-TRUTH VISUAL INSPECTION)

Khảo sát trực tiếp, tỉ mỉ từng chi tiết hiển thị trên các tệp ảnh artifact:

---

### 1. Phân tích trực quan biểu đồ [6_spatial_distribution_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/6_spatial_distribution_heatmap.png):

```
Bản đồ phân bố mật độ phát hiện (Tọa độ chuẩn hóa X, Y):
Y=0.0 (Đỉnh trên: Khán đài) ──────────────────────────────────────────────────
      [Vùng trống: Mật độ cầu thủ = 0%]
Y=0.2 ────────────────────────────────────────────────────────────────────────
      [Mật độ cầu thủ bắt đầu xuất hiện thưa thớt]
Y=0.4 ───────╭──────────────────────────────────────╮─────────────────────────
      [Tâm cầu thủ: Vùng xanh đậm, X in 0.40 - 0.55]│
Y=0.6 ───────│──────(O) Bóng 3: [0.57, 0.60]────────│─────────────────────────
      [Cầu thủ: Mật độ cao nhất]   (O) Bóng 2: [0.43, 0.68]
Y=0.8 ───────╰──────────────────────────────────────╯─────────────────────────
             (O) Bóng 1: [0.30, 0.79]
Y=1.0 (Đáy dưới: Cận biên dưới) ──────────────────────────────────────────────
     X=0.0 (Biên trái)                           X=0.5                   X=1.0 (Biên phải)
```

* **Thực tế phân bố quả bóng (Dấu chấm đỏ):**  
  - Trên toàn bộ đồ thị chỉ có vỏn vẹn **3 chấm đỏ** đại diện cho vị trí quả bóng:
    + Bóng 1: Nằm ở góc dưới bên trái tọa độ $(0.30, 0.79)$.
    + Bóng 2: Nằm ở khu vực giữa sân chếch dưới tọa độ $(0.43, 0.68)$.
    + Bóng 3: Nằm ở khu vực trung tâm tọa độ $(0.57, 0.60)$.
  - **Nhận xét bản chất:** 27 khung hình còn lại hoàn toàn vắng bóng chấm đỏ. Quả bóng thực tế bị hòa lẫn vào chuyển động hoặc nằm ngoài khả năng nhận biết của bộ phân loại COCO thông thường.
* **Thực tế phân bố cầu thủ (Đường đồng mức xanh KDE):**  
  - Mật độ cầu thủ tập trung cao độ ở dải $y \in [0.40, 0.75]$ và $x \in [0.35, 0.65]$.
  - Vùng đỉnh trên $y < 0.20$ hoàn toàn không có cầu thủ vì đây là góc máy truyền hình đặt trên cao chĩa xuống, phần trên là khán đài sân vận động và biển quảng cáo. Toàn bộ hoạt động thi đấu bị nén vào nửa dưới của khung hình.

---

### 2. Phân tích chi tiết từng ô trong tệp ảnh [resolution_and_crop_comparison.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/3_resolution_tests/resolution_and_crop_comparison.png):

Khung hình được lấy mẫu tại đúng mốc thời gian **Phút 02:23 Hiệp 1** của trận *Real Madrid vs Rayo Vallecano*, tương ứng với sự kiện **`Shots on target`** (pha dứt điểm trúng đích của đội khách Rayo Vallecano):

#### 📸 Ô 1: Khung hình gốc (`Gốc: 398x224`):
* **Bối cảnh thực tế trên sân:**
  - Góc máy: Camera chính toàn cảnh truyền hình (Main Camera 1 - High-angle Long Shot).
  - Góc trên bên trái: Bảng điểm hiển thị `"1T 02:23 RMA 0 - 0 RAY"`. Phía trên cùng là biển quảng cáo NIVEA MEN, Fly Emirates và khán đài.
  - Phía bên trái sân: Khung thành của Real Madrid với cột dọc, xà ngang và lưới màu trắng hiển thị rất rõ ràng. Thủ môn Real Madrid (mặc áo màu xanh lá cây) đang đứng trong khu vực 5m50 trước khung thành.
  - Khu vực vòng cấm và cung cấm (vòng 16m50): Một nhóm cầu thủ Real Madrid mặc áo trắng đang tổ chức phòng ngự, kèm cặp các cầu thủ Rayo Vallecano mặc trang phục sọc đen/xanh đang áp sát.
  - Phía bên phải: Một cầu thủ áo trắng đang chạy lui về bọc lót.
  - Vạch sơn sân cỏ: Vạch giới hạn vòng cấm địa và đường vòng cung bán nguyệt (penalty arc) hiển thị dạng đường cong dẹt tự nhiên do góc nhìn nghiêng phối cảnh của camera. Ở khu vực bên trái bên trong vòng cấm có một đốm trắng tròn nổi rất rõ: đây là **chấm phạt đền 11m (penalty spot)**, tuyệt đối không phải quả bóng.
  - **Về quả bóng thực tế:** Quả bóng **không phải màu trắng** mà là **màu vàng dạ quang (Yellow Hi-Vis winter ball - mẫu bóng Nike Ordem chuyên dụng mùa đông tháng 12 của La Liga)**. Quả bóng vàng này là một vệt elip nhỏ màu vàng-cam nằm ngay trước mũi chân của cầu thủ Rayo Vallecano đang vung chân dứt điểm ở trước vòng cấm. Kích thước của bóng chỉ khoảng vài pixel và bị nhòe chuyển động (motion blur).

#### 📸 Ô 2: Khung hình co về ảnh vuông (`Resize: 224x224 (Chuan Input)`):
* **Hiện tượng thị giác mắt thấy:**
  - Bức ảnh có kích thước vuông $224 \times 224$, bị **nén ép vật lý theo chiều ngang với tỷ số nén $398 / 224 \approx 1.78\times$ (co ngang $43.7\%$)**.
  - **Khung thành bên trái:** Khung thành bị ép hẹp lại đáng kể so với bề ngang thực tế.
  - **Đường cong vòng cấm:** Đường vòng cung bán nguyệt (penalty arc) vốn là một đường cong nằm ngang dẹt, sau khi bị nén ngang đã bị bóp hẹp lại thành một đường cong có độ uốn đứng rất gắt.
  - **Hình thể cầu thủ:** Chiều cao của các cầu thủ được giữ nguyên (tỷ lệ dọc không đổi), nhưng bề ngang cơ thể bị nén hẹp lại một nửa. Cầu thủ trông mỏng và dài hơn thực tế; khoảng cách bước chạy ngang giữa các cầu thủ bị thu hẹp đáng kể.

#### 📸 Ô 3: Khung hình nén sâu độ phân giải thấp (`Resize: 112x112 (Nen sau)`):
* **Hiện tượng thị giác mắt thấy:**
  - Ảnh bị suy giảm độ phân giải xuống mức cực thấp ($112 \times 112$ pixel), sinh ra hiện tượng **vỡ hạt pixel (Aliasing / Pixelation)** trên toàn bộ khung hình.
  - **Vạch kẻ sân:** Các đường vạch sơn trắng (vạch 16m50, đường cung cấm) không còn là các đường thẳng mượt mà mà bị đứt gãy thành từng bậc thang pixel sắc nhọn.
  - **Cầu thủ:** Thân người cầu thủ chỉ còn là một khối màu thô ráp khoảng $15 - 18$ pixel chiều cao và $5 - 6$ pixel chiều rộng. Các chi tiết như cánh tay, bàn chân, hướng mắt nhìn và số áo bị xóa mờ hoàn toàn. Thủ môn áo xanh ở khung thành bên trái biến thành một cụm đốm màu nhòe.
  - **Quả bóng:** Vệt màu vàng dạ quang của quả bóng vốn đã nhỏ và nhòe ở 224p nay bị thuật toán nén điểm ảnh **hòa tan hoàn toàn vào màu xanh của cỏ**, mắt thường hoàn toàn không thể phân biệt nổi quả bóng với các đốm nhiễu trên mặt sân.
  - **Bảng điểm:** Chữ và số trên bảng điểm góc trên bị biến dạng thành các khối pixel mờ, mất hoàn toàn độ nét của ký tự.

#### 📸 Ô 4: Khung hình cắt ngẫu nhiên (`Random Crop 224x224 (Mat vien/bien san)`):
* **Hiện tượng thị giác mắt thấy:**
  - Khung hình này được cắt ngẫu nhiên một vùng vuông $224 \times 224$ từ khung hình gốc $398 \times 224$ (cửa sổ crop rơi vào dải ngang từ khoảng $x \approx 65$ đến $x \approx 289$).
  - **Cắt mất hoàn toàn Khung thành:** Toàn bộ cột dọc, xà ngang và lưới khung thành bên cánh trái đã bị loại bỏ hoàn toàn khỏi tầm nhìn.
  - **Cắt mất Thủ môn:** Thủ môn áo xanh đang đứng bảo vệ khung thành bị cắt xén hoàn toàn, không còn hiện diện trong ảnh.
  - **Cắt cụt Bảng điểm:** Bảng điểm truyền hình phía trên bị mất phần thời gian thi đấu `"1T 02"`, chỉ còn sót lại đoạn đuôi `":23 RMA 0 - 0 RAY"`.
  - **Bối cảnh còn lại:** Trong khung hình chỉ còn lại nhóm cầu thủ ở khu vực giữa sân và vòng cấm trên một mảng sân cỏ trống, không có bất kỳ mốc giới hạn nào của cầu môn.

---

## 📌 3.3. MỔ XẺ CHUYÊN SÂU 3 VẤN ĐỀ BẢN CHẤT TỪ BẰNG CHỨNG HÌNH ẢNH (PHẦN 3)

Từ việc quan sát trực tiếp các hiện tượng trên 4 khung hình, chúng ta phân tích chuyên sâu **3 vấn đề bản chất của bài toán**:

---

### Vấn Đề 3.1: Nghịch Lý Phá Hủy Bản Chất Nhãn Sự Kiện Do Cắt Cúp Khung Hình (Semantic Destruction by Cropping)

* **Phân tích bản chất sự kiện:**  
  Khung hình này được gán nhãn là **`Shots on target` (Cú dứt điểm trúng đích)**.  
  Theo định nghĩa chuyên môn của bóng đá và bộ quy chuẩn SoccerNet: *"Một cú sút được coi là Shots on target khi quả bóng bay thẳng về phía lưới khung thành và có khả năng thành bàn thắng nếu không bị thủ môn hoặc hậu vệ cản phá"*.
* **Mâu thuẫn dữ liệu bộc lộ ở Ô 4 (Random Crop):**
  - Khi thực hiện Random Crop, **cả khung thành và thủ môn đều bị cắt văng khỏi bức ảnh**.
  - **Hậu quả ngữ nghĩa:** Khi một mô hình thị giác nhìn vào Ô 4, mục tiêu ("Target" = Khung thành) hoàn toàn không tồn tại. Hình ảnh chỉ hiển thị các cầu thủ đang đá bóng trên mặt cỏ trống.
  - Một cú sút bay về phía bên trái trong Ô 4 trông không khác gì một đường chuyền dài ra biên hoặc một cú sút đi chệch khung thành ra ngoài (*Shots off target*).  
  - **Kết luận mổ xẻ:** Trong bài toán Action Spotting, nhãn sự kiện **gắn liền hữu cơ với bối cảnh không gian toàn sân (Global Structural Context)**. Cắt ngẫu nhiên làm mất mốc khung thành/đường biên đồng nghĩa với việc **triệt tiêu bản chất logic của nhãn**, biến mẫu học thành một mẫu gán nhãn vô căn cứ đối với mô hình thị giác.

---

### Vấn Đề 3.2: Sự Suy Thoái Không Gian Của Quả Bóng Và Giới Hạn Nhận Diện Của Mạng Tích Chập (Extreme Spatial Degradation)

* **Phân tích từ sự tương phản giữa Ô 1 và Ô 3:**
  - Quả bóng trên khung hình gốc 224p (Ô 1) đã ở ranh giới nhận diện cực hạn (chỉ là một đốm sáng nhỏ $\approx 13 \times 12$ pixel trên tổng diện tích $398 \times 224$).
  - Khi nén xuống $112 \times 112$ (Ô 3), diện tích quả bóng co lại dưới $20 - 30$ pixel tổng cộng (tương đương đốm $3 \times 4$ px) và bị thuật toán nội suy làm nhòe mờ vào nền cỏ.
* **Mổ xẻ cơ chế tiêu biến qua các tầng mạng CNN:**
  - Ngay cả khi giữ ở độ phân giải 224p, các kiến trúc trích xuất đặc trưng thị giác (như ResNet-18 hay RegNet-Y) đều thực hiện 4 lần giảm mẫu (Downsample $32\times$ qua các stage):
    $$\text{Kích thước bóng ban đầu} \approx 13.8 \text{ px} \xrightarrow{\div 32} \mathbf{0.43 \text{ cell trên Feature Map cuối cùng (7x7)}}.$$
  - Một đối tượng nhỏ hơn nửa ô cell trên bản đồ đặc trưng tầng sâu sẽ bị hòa tan hoàn toàn vào các đặc trưng bối cảnh của mặt cỏ xung quanh sau các phép toán pooling.
  - **Kết luận mổ xẻ:** Mô hình thị giác 2D thông thường ở tầng sâu **thực chất không thể theo dõi quả bóng riêng lẻ**, mà toàn bộ tín hiệu nhận dạng sự kiện đều phải dựa gián tiếp vào **tư thế chuyển động của cụm cầu thủ và bối cảnh đường biên**.

---

### Vấn Đề 3.3: Sự Biến Dạng Tư Thế Động Học Do Nén Lệch Tỷ Lệ (Kinematic Aspect Distortion)

* **Phân tích từ Ô 2 (Resize 224x224):**
  - Khi ép tỷ lệ hình chữ nhật $16:9$ ($398 \times 224$) thành ảnh vuông $1:1$ ($224 \times 224$), toàn bộ không gian bị nén ép ngang $43.7\%$.
* **Mổ xẻ rủi ro động học:**
  - Góc sút, hướng vung chân của cầu thủ sút bóng và góc đổ người cản phá của thủ môn đều là các đại lượng vector có hướng trong không gian 2D.
  - Khi bị nén ngang bất đối xứng, góc nghiêng của các vector chuyển động này bị bẻ cong sai lệch so với thực tế (ví dụ: một góc đổ người $45^\circ$ sẽ bị bóp thành góc dốc đứng hơn $\approx 60^\circ$).
  - Khoảng cách tương quan giữa chân cầu thủ tấn công và chân hậu vệ phòng ngự bị co ngắn lại giả tạo, có thể làm biến đổi ranh giới phân biệt giữa một pha vào bóng trúng bóng hợp lệ và một pha phạm lỗi (*Foul*).

---

## 📌 BẢNG TỔNG HỢP: ĐỐI CHỨNG GIỮA SỐ LIỆU ĐỊNH LƯỢNG VÀ THẨM ĐỊNH THỊ GIÁC (PHẦN 3)

| Tiêu Chí Khảo Sát | Số Liệu Đo Đạc (Pretrained Proxy) | Quan Sát Trực Quan Mắt Thấy (Ground Truth) | Vấn Đề Bản Chất Được Làm Rõ |
| :--- | :--- | :--- | :--- |
| **Phát hiện Quả bóng** | $13.8 \times 12.2$ px ($0.35\%$ diện tích) | YOLO trượt $27/30$ frames ($90\%$ miss); bóng thực tế là **bóng vàng dạ quang** mùa đông (dễ nhầm với chấm 11m màu trắng) | Lệch miền màu sắc (COCO học bóng trắng/đen) + chuyển động nhanh làm bóng tiêu biến |
| **Bố cục khung hình** | $398 \times 224$ (tỷ lệ $16:9$) | Cầu thủ và bóng dạt vào nửa dưới; phần trên là khán đài | Góc máy quay chéo dồn không gian sự kiện vào dải $y \in [0.4, 0.75]$ |
| **Nén về vuông $224 \times 224$** | Nén tỉ lệ từ $398 \to 224$ | Cầu thủ bị kéo dài, nén dẹp ngang; vòng cung cấm địa méo đứng | Biến dạng hình học quang học; sai lệch góc sút và tư thế động học |
| **Nén sâu $112 \times 112$** | Giảm 4 lần diện tích so với 224p | Vạch vôi răng cưa bậc thang; quả bóng hòa tan hoàn toàn vào cỏ | Vỡ nát pixel (Aliasing); mất hoàn toàn dấu vết thực thể quả bóng |
| **Thử nghiệm Random Crop** | Cắt ngẫu nhiên $224 \times 224$ | Khung thành và thủ môn bên trái bị cắt bay khỏi khung hình | Phá hủy ngữ cảnh tương quan; nhãn `Shots on target` mất hoàn toàn mục tiêu |
| **Nền sân cỏ xanh** | Chiếm trung bình $62.42\%$ diện tích ảnh | Màu xanh cỏ bao phủ hơn $62\%$ bức ảnh | Năng lượng nền cỏ lấn át tín hiệu mờ của bóng và chân cầu thủ |
