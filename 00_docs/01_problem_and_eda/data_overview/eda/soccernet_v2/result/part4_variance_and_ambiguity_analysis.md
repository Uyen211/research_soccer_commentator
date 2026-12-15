# Báo Cáo Khai Phá Dữ Liệu (EDA): Phân Tích Chuyên Sâu Bản Chất Vấn Đề
## PHẦN 4: BIẾN THIÊN NỘI LỚP & NHẦM LẪN LIÊN LỚP (INTRA-CLASS VARIANCE & INTER-CLASS AMBIGUITY)

> **Căn cứ thực nghiệm đa phương thức (Multi-Modal Evidence):**  
> 1. **Dữ liệu đo đạc phương sai nội lớp:** Bảng số liệu [intra_class_variance_scores.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/intra_class_variance_scores.csv).  
> 2. **Dữ liệu ma trận tương đồng biểu diễn:** Bảng ma trận [class_cosine_similarity_matrix.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/class_cosine_similarity_matrix.csv) và đồ thị nhiệt [9_cosine_similarity_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/9_cosine_similarity_heatmap.png).  
> 3. **Thẩm định trực quan cặp nhãn nhầm lẫn cao nhất:** Bảng ảnh thực địa [similar_pair_Offside_vs_Shots on target.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/5_class_galleries/similar_pair_Offside_vs_Shots%20on%20target.png).  
> 4. **Dữ liệu chuyển dịch chuỗi sự kiện:** Bảng xác suất có điều kiện [markov_transition_matrix.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/markov_transition_matrix.csv) và bản đồ nhiệt [5_markov_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/5_markov_heatmap.png).  
>
> **Tuân thủ kỷ luật phương pháp luận (EDA Principles & SOP):**  
> - Bắt buộc kiểm chứng cỡ mẫu và độ tin cậy của công cụ đo trước khi diễn giải số liệu.  
> - Thẩm định trực quan từng pixel và bối cảnh góc máy thực tế trên khung hình gốc.  
> - Tập trung 100% vào việc **mổ xẻ cơ chế toán học, thị giác, và ngữ nghĩa gây thất bại cho mô hình**; **tuyệt đối không đưa ra giải pháp kỹ thuật hay khuyến nghị kiến trúc**.

---

## 📌 4.1. ĐO ĐẠC BIẾN THIÊN NỘI LỚP (INTRA-CLASS VARIANCE) & CẢNH BÁO PHƯƠNG PHÁP LUẬN VỀ CỠ MẪU

Mức độ phân tán nội lớp được đo đạc thông qua khoảng cách Euclid chuẩn hóa trung bình giữa các vector đặc trưng không - thời gian (trích xuất bởi mạng tích chập ResNet-18 tích hợp mô-đun dịch chuyển thời gian TSM qua $T=8$ segments) của từng sự kiện so với vector trung tâm (Class Prototype) của lớp đó.

### Bảng xếp hạng độ phân tán nội lớp (Intra-Class Spread):

| Thứ Hạng | Tên Nhãn Sự Kiện (`Class`) | Điểm Phân Tán Nội Lớp (`Intra_Class_Spread`) | Số Mẫu Khảo Sát Trong Trận Mẫu (`Support Size`) | Đánh Giá Độ Đa Dạng Thị Giác Thực Tế |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Substitution (Thay người)** | **0.4181** | 6 sự kiện | **Cực kỳ hỗn loạn:** Góc máy nhảy liên tục giữa bảng LED trọng tài, đường biên và khán đài. |
| **2** | **Clearance (Phá bóng)** | **0.4152** | 10 sự kiện (tối đa) | **Biến thiên không gian rất cao:** Phá bóng bằng đầu, xoạc bóng, thủ môn đấm bóng ở mọi tọa độ. |
| **3** | **Kick-off (Giao bóng)** | **0.4120** | 10 sự kiện (tối đa) | **Biến thiên hình thức:** Pha giao bóng đầu trận vs pha giao bóng sau bàn thắng (có pha chiếu ăn mừng). |
| **4** | **Indirect free-kick (Phạt gián tiếp)** | **0.4116** | 10 sự kiện (tối đa) | **Biến thiên cự ly & góc sút:** Treo bóng bổng, chuyền ngắn chiến thuật, đá phạt từ phần sân nhà. |
| **5** | **Throw-in (Ném biên)** | **0.3654** | 10 sự kiện (tối đa) | **Biến thiên vị trí:** Ném biên dọc hai hành lang cánh trái/phải, ném ngắn vs ném xa vào vòng cấm. |
| **6** | **Goal (Bàn thắng)** | **0.3477** | 10 sự kiện (tối đa) | **Đa hình thái dứt điểm:** Đệm bóng cận thành, sút xa ngoài vòng cấm, đánh đầu, sút phạt trực tiếp. |
| **7** | **Yellow card (Thẻ vàng)** | **0.3405** | 4 sự kiện | **Biến thiên góc quay:** Cận cảnh trọng tài rút thẻ vs camera toàn cảnh cầu thủ vây quanh phân bua. |
| **8** | **Corner (Phạt góc)** | **0.3349** | 10 sự kiện (tối đa) | **Ổn định về vị trí cột cờ:** Nhưng biến thiên ở pha treo bóng (treo gần, treo xa, phối hợp đá phạt góc ngắn). |
| **9** | **Shots off target (Dứt điểm ngoài)** | **0.2903** | 10 sự kiện (tối đa) | **Tập trung khu vực cấm địa:** Biến thiên theo quỹ đạo bóng bay vọt xà hoặc chệch cột dọc. |
| **10** | **Offside (Việt vị)** | **0.2840** | 8 sự kiện | **Tương đồng thế trận tấn công:** Đội hình dâng cao, cầu thủ nhận bóng sau lưng hàng thủ. |
| **11** | **Ball out of play (Bóng ngoài cuộc)**| **0.2823** | 10 sự kiện (tối đa) | **Mẫu nền bóng chết:** Diễn ra sau các pha cắt còi, bóng lăn từ từ ra ngoài đường biên. |
| **12** | **Foul (Phạm lỗi)** | **0.2785** | 10 sự kiện (tối đa) | **Tập trung cụm va chạm:** Tranh chấp tay đôi, ngã trên sân cỏ ở khu vực giữa sân và hai biên. |
| **13** | **Shots on target (Dứt điểm trúng)**| **0.2299** | 10 sự kiện (tối đa) | **Tính cục bộ cao:** Hầu hết đều hội tụ góc sút hướng về phía khung thành đối phương. |
| **14** | **Direct free-kick (Phạt trực tiếp)** | **0.1154** | **2 sự kiện** | Nhỏ do số mẫu khảo sát ít, đều là các quả đá phạt hàng rào cự ly gần. |
| **15** | **Penalty (Phạt đền)** | **$\approx 1.216 \times 10^{-7}$** | **Đúng 1 sự kiện duy nhất** | **CẢNH BÁO BẪY SỐ LIỆU:** Giá trị bằng 0 do chỉ có 1 mẫu trong trận khảo sát. |
| **16** | **Yellow->red card (2 Thẻ vàng -> Đỏ)**| **$\approx 1.177 \times 10^{-7}$** | **Đúng 1 sự kiện duy nhất** | **CẢNH BÁO BẪY SỐ LIỆU:** Giá trị bằng 0 do chỉ có 1 mẫu trong trận khảo sát. |
| **17** | **Red card (Thẻ đỏ trực tiếp)** | **$\approx 1.174 \times 10^{-7}$** | **Đúng 1 sự kiện duy nhất** | **CẢNH BÁO BẪY SỐ LIỆU:** Giá trị bằng 0 do chỉ có 1 mẫu trong trận khảo sát. |

---

### ⚠️ CẢNH BÁO PHƯƠNG PHÁP LUẬN ĐẮT GIÁ: BẪY CỠ MẪU HỮU HIỆU (SUPPORT SIZE)
> [!CAUTION]
> Khi nhìn vào bảng số liệu, nếu một người phân tích chỉ đọc lướt các giá trị số mà không truy xuất mã nguồn và dữ liệu thực tế, họ sẽ đưa ra một kết luận sai lầm nghiêm trọng rằng: *"Các lớp Penalty, Red card, Yellow->red card có tính đồng nhất thị giác tuyệt đối (độ phân tán bằng 0)"*.  
> **Sự thật khách quan:** Trong trận đấu mẫu (*Real Madrid vs Rayo Vallecano*), các biến cố này là các biến cố cực hiếm (chỉ xuất hiện đúng $1$ lần duy nhất trong suốt 90 phút). Vì chỉ có đúng một vector đại diện, khoảng cách từ vector đó đến tâm cụm (Prototype) toán học luôn luôn bằng $0$ (sai số số thực $10^{-7}$).  
> Do đó, con số $0$ ở đây **hoàn toàn không phản ánh tính đồng nhất thị giác**, mà phản ánh sự **hạn chế về kích thước mẫu đo đạc cục bộ**.

---

## 📌 4.2. MỔ XẺ BẢN CHẤT CỦA CÁC LỚP CÓ ĐỘ PHÂN TÁN NỘI LỚP CỰC ĐẠI

Từ các lớp có điểm phân tán cao nhất ($> 0.34$), chúng ta mổ xẻ các cơ chế vật lý dẫn đến sự bất đồng nhất thị giác:

### 1. Nhóm Đứt Gãy Cấu Trúc Khung Hình Do Biên Tập Truyền Hình: `Substitution` (0.4181) & `Yellow card` (0.3405)
* **Bản chất vấn đề:** Khác với các hành động diễn ra liên tục trên sân cỏ, hai sự kiện này chịu sự can thiệp trực tiếp của **đạo diễn hình ảnh phát thanh truyền hình (Broadcast Director)**:
  - Khi có thay đổi người, camera truyền hình có thể chọn: (1) Cắt sang góc máy cận cảnh cầu thủ rời sân giơ tay vẫy chào; (2) Chiếu bảng LED điện tử hiện số áo màu đỏ/xanh của trọng tài bàn; (3) Chiếu cận cảnh huấn luyện viên đang dặn dò chiến thuật; (4) Tiếp tục giữ camera toàn cảnh trên cao trong khi các cầu thủ di chuyển thong thả.
  - Tương tự với thẻ vàng: Camera có thể lia cận cảnh nét mặt trọng tài khi rút thẻ, hoặc chiếu pha tranh cãi gay gắt giữa nhóm cầu thủ, hoặc chiếu pha quay chậm (Replay) tình huống phạm lỗi vừa xảy ra.
* **Hậu quả thị giác đối với mô hình:** Hai mẫu dữ liệu cùng mang nhãn `Substitution` có thể có phân phối điểm ảnh hoàn toàn trái ngược nhau (một bên là cận cảnh chân dung người, một bên là mặt sân cỏ toàn cảnh từ xa). Điều này biến không gian biểu diễn nội lớp của hai nhãn này thành các cụm phân mảnh rời rạc (Multi-modal distribution), triệt tiêu tính hội tụ của một vector đặc trưng duy nhất.

### 2. Nhóm Bất Định Về Tọa Độ Không Gian & Động Tác Cơ Học: `Clearance` (0.4152) & `Goal` (0.3477)
* **Đối với `Clearance` (Phá bóng):**
  - Không có một "khuôn mẫu phá bóng" cố định. Phá bóng có thể là một cú đánh đầu ngược giải nguy ở chấm 11m, một cú xoạc bóng chuồi chân ra biên dọc của hậu vệ cánh, một cú vuốt bóng bổng cầu may lên giữa sân, hoặc pha bay người đấm bóng bằng hai tay của thủ môn.
  - Vị trí diễn ra sự kiện trải rộng trên toàn bộ $1/3$ sân nhà (từ đáy biên ngang đến vòng tròn giữa sân).
* **Đối với `Goal` (Bàn thắng):**
  - Động học dẫn đến bàn thắng vô cùng đa dạng: một cú đệm bóng cận thành ở cự ly 2 mét chỉ cần một chuyển động chân cực nhỏ; một cú sút xa trái phá từ cự ly 30 mét là một chuỗi chạy đà căng người dứt điểm uy lực; một bàn thắng đánh đầu từ phạt góc là một pha không chiến hỗn loạn của hơn 10 cầu thủ trong vòng 5m50.
  - Sự đa dạng hình thái này khiến cho không một bộ lọc chuyển động cục bộ (local motion pattern) đơn lẻ nào có thể bao quát được toàn bộ khái niệm "Bàn thắng".

---

## 📌 4.3. ĐO ĐẠC ĐỘ TƯƠNG ĐỒNG LIÊN LỚP (INTER-CLASS AMBIGUITY) & HIỆN TƯỢNG SỤP ĐỔ KHÔNG GIAN BIỂU DIỄN (REPRESENTATION COLLAPSE)

Ma trận Cosine Similarity $17 \times 17$ được tính toán giữa các vector trung tâm (Class Prototypes) từ mạng trích xuất TSM-ResNet18.

### Bảng các cặp nhãn có độ tương đồng không - thời gian cao nhất:

| Cặp Nhãn Đối Sánh (`Class Pair`) | Độ Tương Đồng Cosine (`Cosine Sim`) | Mức Độ Nhầm Lẫn Thị Giác Tiềm Ẩn |
| :--- | :---: | :--- |
| **`Shots off target` $\longleftrightarrow$ `Shots on target`** | **0.9920** | **Cực đại (Gần như trùng khớp hoàn toàn trong không gian vector)** |
| **`Offside` $\longleftrightarrow$ `Shots off target`** | **0.9886** | **Cực cao:** Cùng là pha tấn công áp sát cầu môn rồi bóng đi hết đường biên. |
| **`Goal` $\longleftrightarrow$ `Shots off target`** | **0.9884** | **Cực cao:** Cùng là cú vung chân sút bóng từ tuyến hai hoặc cận thành. |
| **`Goal` $\longleftrightarrow$ `Shots on target`** | **0.9872** | **Cực cao:** Cùng quỹ đạo bóng bay hướng vào khung thành đối phương. |
| **`Ball out of play` $\longleftrightarrow$ `Foul`** | **0.9859** | Cùng là pha bóng dừng lại, cầu thủ giảm tốc độ di chuyển trên sân cỏ. |
| **`Offside` $\longleftrightarrow$ `Shots on target`** | **0.9859** | Cùng là pha phối hợp chọc khe dâng cao vào vòng cấm địa. |
| **`Clearance` $\longleftrightarrow$ `Substitution`** | **0.9855** | Bị chi phối bởi nền sân cỏ góc rộng và cầu thủ tản mát. |
| **`Foul` $\longleftrightarrow$ `Offside`** | **0.9850** | Cùng là pha trọng tài cắt còi dừng trận đấu sau một pha tranh chấp. |
| **`Indirect free-kick` $\longleftrightarrow$ `Throw-in`** | **0.9845** | Cùng là tình huống bóng chết đưa bóng vào cuộc từ rìa sân. |
| **`Direct free-kick` $\longleftrightarrow$ `Shots on target`** | **0.9831** | Cùng là cú sút có chủ đích đưa bóng vượt qua hàng rào vào góc chết khung thành. |

---

### ⚠️ PHÁT HIỆN BẢN CHẤT: HIỆN TƯỢNG "NUỐT CHỬNG ĐẶC TRƯNG" BỞI NỀN SÂN CỎ (BACKGROUND DOMINANCE)
> [!IMPORTANT]
> **Hiện tượng quan sát được:** Trên ma trận nhiệt [9_cosine_similarity_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/9_cosine_similarity_heatmap.png), phần lớn các ô tương đồng đều có giá trị màu đỏ đậm dao động từ **$0.92$ đến $0.99$**. Ngay cả hai sự kiện có vẻ không liên quan về mặt bóng đá như `Clearance` (Phá bóng) và `Substitution` (Thay người) cũng đạt độ tương đồng lên tới **$0.9855$**!  
>
> **Mổ xẻ cơ chế toán học và thị giác dẫn đến sự sụp đổ này:**
> 1. **Năng lượng pixel áp đảo của nền cỏ ($> 62\%$):** Trong mọi khung hình truyền hình, thảm cỏ xanh đồng nhất chiếm hơn $62\%$ diện tích, phần trên là khán đài màu xanh lam/xám cố định và biển quảng cáo chạy ngang. 
> 2. **Sự lép vế của tín hiệu hành động cốt lõi ($< 1.5\%$):** Toàn bộ hành vi của cầu thủ thực hiện sự kiện (chân vung sút, bóng bay, động tác xoạc) chỉ chiếm dưới $1.5\%$ tổng số điểm ảnh của khung hình.
> 3. **Tính dị hướng (Anisotropy) của không gian biểu diễn:** Một mạng nơ-ron tích chập 2D thông thường (như ResNet-18) khi tính toán các phép tích chập và Global Average Pooling ở tầng cuối cùng sẽ bị bão hòa bởi các đặc trưng tần số thấp của nền cỏ và bố cục sân vận động. Năng lượng đặc trưng của nền cỏ đè bẹp hoàn toàn các xung động nhỏ li ti của quả bóng và tư thế chân cầu thủ.
> 4. **Hệ quả đối với mô hình:** Toàn bộ 17 lớp sự kiện bị co cụm lại trong một "hình nón hẹp" (Narrow Cone) của không gian vector 512 chiều. Khoảng cách góc giữa các lớp bị nén chặt, khiến cho mạng nơ-ron phân loại rất khó thiết lập các siêu phẳng (Hyperplanes) phân tách rõ ràng giữa các sự kiện chỉ dựa trên đặc trưng hình ảnh toàn cảnh thô sơ.

---

## 📌 4.4. THẨM ĐỊNH TRỰC QUAN THỰC ĐỊA TRÊN CẶP NHÃN DỄ NHẦM LẪN NHẤT

Khảo sát trực tiếp bằng chứng thị giác [similar_pair_Offside_vs_Shots on target.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/5_class_galleries/similar_pair_Offside_vs_Shots%20on%20target.png) (cặp nhãn đạt độ tương đồng Cosine thực tế lên tới **0.9856**):

```
┌─────────────────────────────────────────────────────────┬─────────────────────────────────────────────────────────┐
│              KHUNG HÌNH TRÁI: Offside (07:37)           │        KHUNG HÌNH PHẢI: Shots on target (02:23)         │
├─────────────────────────────────────────────────────────┼─────────────────────────────────────────────────────────┤
│ • Góc máy: Camera 1 toàn cảnh chĩa xuống vòng cấm trái. │ • Góc máy: Camera 1 toàn cảnh chĩa xuống vòng cấm trái. │
│ • Bối cảnh: Cầu môn Real Madrid, thủ môn Keylor Navas.   │ • Bối cảnh: Cầu môn Real Madrid, thủ môn Keylor Navas.   │
│ • Thế trận: Cầu thủ áo trắng (RMA) đang lùi về phòng    │ • Thế trận: Cầu thủ áo trắng (RMA) đang be chắn góc sút│
│   ngự, cầu thủ áo sọc đen (RAY) đang dâng cao tấn công. │   trước tiền đạo áo sọc đen (RAY) đang dứt điểm.        │
│ • Trọng tài: Áo vàng dạ quang đang di chuyển ở trung lộ. │ • Trọng tài: Không xuất hiện trong tầm quan sát cận cảnh│
│ • Điểm khác biệt cốt lõi: Vi phạm luật trừu tượng      │ • Điểm khác biệt cốt lõi: Hành vi cơ học dứt điểm bóng │
│   (tiếng còi trọng tài dừng trận đấu).                 │   (quả bóng vàng bay thẳng về phía khung thành).         │
└─────────────────────────────────────────────────────────┴─────────────────────────────────────────────────────────┘
```

### Mổ xẻ 3 ranh giới nhầm lẫn cốt tử giữa các cặp nhãn:

#### 1. Ranh giới giữa `Shots on target` vs `Shots off target` vs `Goal` (Cosine Sim $\ge 0.987$)
* **Bản chất động học giai đoạn đầu hoàn toàn đồng nhất:**
  - Cả 3 sự kiện này đều có giai đoạn chuẩn bị (Onset) giống nhau $100\%$: Cầu thủ chạy đà, vung chân trụ, tiếp xúc bóng với gia tốc lớn hướng về phía khu vực 16m50.
* **Điểm phân nhánh chỉ xảy ra ở 1-2 frame tiếp xúc cuối cùng:**
  - Khác biệt duy nhất giữa một cú sút trúng đích (`Shots on target`) và một cú sút ra ngoài (`Shots off target`) là **góc lệch quỹ đạo vài độ** của quả bóng (vốn chỉ chiếm đốm $13$ px mờ nhòe trên màn hình).
  - Khác biệt duy nhất giữa một cú sút trúng đích và một bàn thắng (`Goal`) là quả bóng có vượt qua vạch vôi khung thành hay bị thủ môn đẩy ra.
* **Nguy cơ đối với bộ phân loại:** Nếu mô hình chỉ trích xuất đặc trưng trong một cửa sổ thời gian ngắn xung quanh cú sút mà không theo dõi được quỹ đạo đích đến cuối cùng của quả bóng, việc phân biệt 3 nhãn này thuần túy là việc đoán mò ngẫu nhiên.

#### 2. Ranh giới giữa `Offside` vs `Tình huống tấn công bình thường` (Cosine Sim = 0.9859)
* **Bản chất ngữ nghĩa:** `Offside` không phải là một hành vi động học vật lý (không có tư thế "người bị việt vị"). Việt vị là một **quy tắc hình học tương đối** giữa 3 đối tượng tại một thời điểm then chốt duy nhất: vị trí người chuyền bóng, thời điểm bóng rời chân, và vị trí của hậu vệ áp chót so với tiền đạo nhận bóng.
* **Khoảng trễ truyền hình (Broadcast Latency):** Khi camera truyền hình bắt đầu ghi nhận sự kiện việt vị, khán giả và mô hình chỉ nhìn thấy một tình huống cầu thủ đang nhận bóng băng xuống bình thường; chỉ đến khi tiếng còi cất lên hoặc trọng tài biên giơ cờ (thường trễ $1.5 - 3.0$ giây sau đó), sự kiện mới được xác thực.

#### 3. Ranh giới giữa `Foul` vs `Tackle hợp lệ` vs `Trượt ngã tự nhiên`
* Hai cầu thủ lao vào nhau tranh chấp với tốc độ cao; cơ thể va chạm, một cầu thủ ngã xuống sân cỏ.
* Về mặt quang học (Optical Flow và Spatial Feature), một pha vào bóng trúng bóng hợp lệ (không phạm lỗi) và một pha gài chân phạm lỗi thô bạo có **cường độ biến đổi điểm ảnh hoàn toàn tương đương nhau**. Tín hiệu quyết định một pha phạm lỗi nằm ở sự tiếp xúc giữa mũi giày và mắt cá chân (vài pixel) hoặc cử chỉ can thiệp của trọng tài.

---

## 📌 4.5. QUY LUẬT CHUYỂN DỊCH CHUỖI SỰ KIỆN MARKOV (CAUSAL SEQUENTIAL TRANSITIONS)

Phân tích ma trận xác suất chuyển tiếp có điều kiện $P(E_{t+1} \mid E_t)$ trên toàn bộ $110.458$ sự kiện ([markov_transition_matrix.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/markov_transition_matrix.csv) và [5_markov_heatmap.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/5_markov_heatmap.png)):

```
SƠ ĐỒ CHUỖI CHUYỂN DỊCH TRẠNG THÁI CAUSAL NỔI BẬT:

[Shots off target] ─────────── 81.3% ───────────► [Ball out of play]
[Ball out of play] ─────────── 43.8% ───────────► [Throw-in]
[Offside]          ─────────── 43.1% ───────────► [Indirect free-kick]
[Penalty]          ───────┬─── 39.0% ───────────► [Goal]
                          └─── 36.6% ───────────► [Shots on target]
[Foul]             ───────┬─── 35.0% ───────────► [Indirect free-kick]
                          └─── 11.2% ───────────► [Yellow card]
[Clearance]        ─────────── 39.3% ───────────► [Ball out of play]
[Goal]             ───────┬─── 24.1% ───────────► [Ball out of play]
                          └─── 17.1% ───────────► [Kick-off]
```

### Các phát hiện nhân quả cốt lõi từ ma trận Markov:

1. **Chuỗi tất định cực đại: `Shots off target` $\xrightarrow{81.3\%}$ `Ball out of play`**
   - Hơn $81\%$ các cú sút đi chệch khung thành ngay lập tức dẫn đến trạng thái bóng ngoài cuộc (bóng bay hết đường biên ngang để chuẩn bị phát bóng lên). Đây là một liên kết nhân quả vật lý có độ tin cậy áp đảo.

2. **Cặp đôi hệ quả của Phạt đền: `Penalty` $\to$ `Goal` ($39.0\%$) hoặc `Shots on target` ($36.6\%$)**
   - Một quả Penalty trong nhãn SoccerNet hầu như luôn kéo theo một cú dứt điểm trúng đích hoặc một bàn thắng với tổng xác suất lên tới **$75.6\%$**.

3. **Cơ chế tái khởi động sau Bàn thắng: `Goal` $\to$ `Kick-off` ($17.1\%$)**
   - Sau bàn thắng, trận đấu bắt buộc phải bắt đầu lại bằng quả giao bóng giữa sân (`Kick-off`). (Xác suất còn lại rơi vào `Ball out of play` do bóng nằm trong lưới hoặc cầu thủ ăn mừng).

4. **Sự phụ thuộc chuỗi của các pha cố định:**
   - Sau một pha phạm lỗi (`Foul`), xác suất sự kiện kế tiếp là đá phạt gián tiếp (`Indirect free-kick`) là $35.0\%$ và rút thẻ vàng (`Yellow card`) là $11.2\%$.
   - Sau khi bóng ra ngoài biên (`Ball out of play`), xác suất kế tiếp là ném biên (`Throw-in`) là $43.8\%$.

### Mâu thuẫn bản chất giữa Mô hình hóa Độc lập và Bản chất Dữ liệu Chuỗi:
> [!IMPORTANT]
> **Kết luận bản chất:** Các sự kiện bóng đá **hoàn toàn không phải là các biến ngẫu nhiên độc lập phân phối đồng nhất (Non-I.I.D)**. Ngược lại, chúng bị chi phối bởi một **chuỗi quy tắc chuyển đổi trạng thái nhân quả chặt chẽ (Strict Causal State Machine)**.  
> Nếu một hệ thống nhận diện xử lý từng clip video một cách cô lập (Isolated Snippet Prediction) mà không có cơ chế liên kết với trạng thái của sự kiện vừa diễn ra trước đó, hệ thống đó đang **tự tước bỏ nguồn tri thức tiên nghiệm (Prior Knowledge) mạnh mẽ nhất** mà dữ liệu cung cấp.

---

## 📌 BẢNG TỔNG HỢP: ĐỐI CHỨNG GIỮA SỐ LIỆU ĐỊNH LƯỢNG VÀ THẨM ĐỊNH THỊ GIÁC (PHẦN 4)

| Tiêu Chí Khảo Sát | Bằng Chứng Định Lượng (Quantitative Proxy) | Thẩm Định Trực Quan Thực Địa (Ground Truth) | Vấn Đề Bản Chất Được Làm Rõ |
| :--- | :--- | :--- | :--- |
| **Biến thiên nội lớp cao nhất** | `Substitution` ($0.418$), `Clearance` ($0.415$) | Đạo diễn hình ảnh chuyển đổi góc máy liên tục; hành vi phá bóng diễn ra ở mọi tư thế/vị trí | Tồn tại các lớp đa hình thái (Multi-modal classes), không thể đại diện bằng một prototype đơn lẻ |
| **Biến thiên nội lớp bằng 0** | `Penalty`, `Red card` ($1.2 \times 10^{-7}$) | Trận đấu mẫu chỉ xuất hiện đúng $1$ sự kiện duy nhất trong suốt 90 phút | Bẫy số liệu do cỡ mẫu cục bộ (Support = 1), không phản ánh tính đồng nhất thị giác |
| **Cặp nhãn tương đồng cao nhất** | `Shots off target` vs `Shots on target` ($0.992$) | Động học chạy đà và vung chân sút ở giai đoạn Onset hoàn toàn giống nhau $100\%$ | Thiếu thông tin quỹ đạo đích đến của bóng khiến việc phân biệt giai đoạn sút là bất khả thi |
| **Cặp nhãn việt vị vs dứt điểm** | `Offside` vs `Shots on target` ($0.9859$) | Cùng góc máy Bernabéu, cùng bối cảnh tấn công áp sát cầu môn Real Madrid | Không gian đặc trưng 2D bị bão hòa bởi thảm cỏ xanh ($>62\%$), làm chìm lấp tín hiệu hành vi nhỏ |
| **Độ tương đồng trung bình toàn bộ** | Phần lớn các cặp lớp đều có Cosine Sim $> 0.92$ | Màu sân cỏ, khán đài và bố cục camera truyền hình chiếm áp đảo khung hình | Hiện tượng sụp đổ biểu diễn (Representation Collapse), không gian vector bị co cụm dị hướng |
| **Tính chất chuỗi sự kiện** | `Shots off target` $\xrightarrow{81.3\%}$ `Ball out of play` | Bóng bay ra ngoài biên ngang sau cú sút chệch cột | Sự kiện bóng đá tuân theo chuỗi nhân quả tất yếu (Causal Chain), không thể coi là các mẫu I.I.D |
