# Báo Cáo Khai Phá Dữ Liệu (EDA): Phân Tích Chuyên Sâu Bản Chất Vấn Đề
## PHẦN 5: DIỄN TIẾN THỜI GIAN & ĐỘNG HỌC CHUYỂN ĐỘNG (TEMPORAL EXTENT & MOTION DYNAMICS)

> **Căn cứ thực nghiệm đa phương thức (Multi-Modal Evidence):**  
> 1. **Dữ liệu đo đạc dịch chuyển quang học (Optical Flow Displacement):** Bảng số liệu [motion_displacement_by_fps.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/motion_displacement_by_fps.csv) và biểu đồ cột [8_motion_magnitude_vs_fps.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/8_motion_magnitude_vs_fps.png).  
> 2. **Dữ liệu phân vị khoảng cách thời gian kế tiếp ($\Delta t$):** Bảng số liệu [delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv) và đồ thị phân phối mật độ thực tế [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png).  
> 3. **Đặc trưng đường cong năng lượng chuyển động thời gian:** Đồ thị 17 lớp trên dải $\pm 15$ giây [11_temporal_motion_signatures_17_events.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/11_temporal_motion_signatures_17_events.png).  
> 4. **Thẩm định trực quan diễn tiến 30 giây thực tế:** Toàn bộ 17 bộ ảnh lưới 31 khung hình [figures/span_30s_*.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/) và các thư mục khung hình thô tương ứng trong [visual_evidence/2_action_spans_30s/](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/2_action_spans_30s/).  
>
> **Tuân thủ kỷ luật phương pháp luận (EDA Principles & SOP):**  
> - Bắt buộc khảo sát toàn diện **đầy đủ 17 lớp sự kiện**, không bỏ sót hoặc thu gọn tùy tiện.  
> - Trích dẫn chuẩn xác 100% các tệp artifact tồn tại trên ổ đĩa; kiểm chứng chéo giữa đồ thị, bảng số liệu và hình ảnh trích xuất thực tế.  
> - Tập trung 100% vào việc **mổ xẻ bản chất vật lý, cơ chế động học, mâu thuẫn thời gian và rủi ro thất bại của mô hình**; **tuyệt đối không đưa ra giải pháp kỹ thuật hay khuyến nghị kiến trúc**.

---

## 📌 5.1. ĐO ĐẠC ĐỘNG HỌC DỊCH CHUYỂN QUANG HỌC (MOTION DYNAMICS) THEO CÁC MỨC FPS

Sử dụng thuật toán Gunnar Farneback Dense Optical Flow đo đạc trên các khung hình video 224p ($398 \times 224$ px), chúng ta ghi nhận độ dịch chuyển pixel của các đối tượng chuyển động nhanh nhất (bóng và mũi chân cầu thủ khi vung dứt điểm) qua 4 mức tần số lấy mẫu tiềm năng:

### Bảng số liệu dịch chuyển chuyển động thực tế:

| Tần Số Lấy Mẫu Khảo Sát (`FPS_Candidate`) | Bước Nhảy Frame Thực Tế (`Frame_Step`) | Khoảng Thời Gian Giữa 2 Frame ($\Delta \tau$) | Độ Dịch Chuyển Trung Bình (`Mean_Displacement`) | Độ Dịch Chuyển Cực Đại Phân Vị 99% (`Max_Displacement_99pct`) | Trạng Thái Quỹ Đạo Quả Bóng ($12 \times 14$ px) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **25.0 FPS (Chuẩn gốc CFR)** | 1 frame | $40\text{ ms}$ | $2.656\text{ px}$ | **$6.072\text{ px}$** | **Giao thoa diện tích cao:** Độ dịch chuyển chỉ bằng $1/2$ đường kính bóng ($IoU > 0.5$). |
| **12.5 FPS (Hạ tần $1/2$)** | 2 frames | $80\text{ ms}$ | $2.793\text{ px}$ | **$7.916\text{ px}$** | **Duy trì quỹ đạo:** Độ dịch chuyển vẫn nhỏ hơn đường kính bóng ($IoU > 0$). |
| **8.33 FPS (Hạ tần $1/3$)** | 3 frames | $120\text{ ms}$ | $3.675\text{ px}$ | **$9.670\text{ px}$** | **Ranh giới tiêu biến:** Bóng bắt đầu tách rời hoàn toàn giữa 2 frame liên tiếp. |
| **6.25 FPS (Hạ tần $1/4$)** | 4 frames | $160\text{ ms}$ | $4.329\text{ px}$ | **$11.269\text{ px}$** | **Đứt gãy hoàn toàn (Ghosting):** Độ dịch chuyển xấp xỉ bằng toàn bộ đường kính quả bóng. |

---

### ⚠️ PHÂN TÍCH CƠ CHẾ VẬT LÝ VÀ NGUY CƠ ĐỨT GÃY QUỸ ĐẠO (MOTION TEARING HAZARD)

> [!WARNING]
> **Mâu thuẫn giữa kích thước đối tượng và bước nhảy thời gian:**  
> Như đã chứng minh ở Phần 3, trên bản video 224p, quả bóng thực tế chỉ có kích thước khoảng $12.2 \times 13.8$ pixel (thậm chí chỉ là một vệt mờ vài pixel khi có motion blur).  
>
> 1. **Cơ chế hoạt động tại 25.0 FPS và 12.5 FPS:**  
>    - Ở $25.0$ FPS ($\Delta \tau = 40$ms), độ dịch chuyển tối đa $6.07$ px. Quả bóng ở frame $t$ và frame $t+1$ có sự đè lấn không gian (Spatial Overlap) đáng kể. Các bộ lọc tích chập cục bộ hoặc luồng quang học có thể "nhìn thấy" một vệt chuyển động liên tục và trích xuất chính xác vector vận tốc $\vec{v} = (\Delta x, \Delta y) / \Delta \tau$.  
>    - Ở $12.5$ FPS ($\Delta \tau = 80$ms), độ dịch chuyển tối đa $7.92$ px vẫn nhỏ hơn đường kính của bóng. Vùng giao thoa vẫn tồn tại ($IoU > 0$).  
>
> 2. **Hiện tượng "Bóng ma nhảy cóc" khi hạ xuống $\le 8.33$ FPS và $6.25$ FPS:**  
>    - Khi khoảng cách thời gian giãn ra tới $160$ms ($6.25$ FPS), trong một cú sút mạnh hoặc một đường chuyền dài, quả bóng dịch chuyển hơn $11.27$ px giữa hai frame kế tiếp.  
>    - **Hậu quả thị giác đối với mô hình:** Quả bóng ở frame $t$ và frame $t+1$ trở thành **hai đối tượng tách rời hoàn toàn trong không gian không có vùng giao thoa (Zero Overlap)**.  
>    - Đối với mạng nơ-ron tích chập 2D+1D hoặc mô-đun dịch chuyển thời gian (như GSM/TSM), đây không còn là một vật thể đang bay liên tục, mà biến thành một hiện tượng biến mất kỳ dị ở tọa độ $A$ và xuất hiện đột ngột ở tọa độ $B$. Vector chuyển động thực sự bị xóa sổ, chỉ còn lại nhiễu tín hiệu không gian.

---

## 📌 5.2. KHẢO SÁT TOÀN DIỆN NĂNG LƯỢNG CHUYỂN ĐỘNG & ĐỘ BẤT ĐỐI XỨNG CỦA 17 LỚP SỰ KIỆN

### 💡 Giải Thích Khái Niệm: "Năng Lượng Chuyển Động" Là Gì Và Đo Bằng Cách Nào?

Để đo đạc mức độ biến động thị giác của khung hình theo thời gian mà không phụ thuộc vào các nhãn cảm tính, chúng ta sử dụng phương pháp **Sai Phân Khung Hình Tuyệt Đối (Mean Absolute Frame Differencing)**.

1. **Công thức toán học:**  
   Tại mỗi giây $t$ (trong dải từ $-15\text{s}$ đến $+15\text{s}$ quanh điểm neo $0.0\text{s}$), năng lượng chuyển động $E(t)$ được tính bằng độ biến thiên điểm ảnh trung bình giữa khung hình ở giây $t$ so với khung hình ở giây $t-1$:
   $$E(t) = \frac{1}{H \times W} \sum_{y=1}^{H} \sum_{x=1}^{W} |I_t(x, y) - I_{t-1}(x, y)|$$
   - $E(t)$ càng cao chứng tỏ khung cảnh đang có **biến động mạnh**: Cầu thủ bứt tốc, bóng bay nhanh, camera lia chuyển động (camera pan/tilt/zoom), hoặc có sự cắt chuyển góc máy (cut/wipe transition).
   - $E(t)$ càng thấp chứng tỏ khung cảnh đang **tĩnh lặng / đóng băng**: Bóng chết, cầu thủ đứng yên chờ còi, hoặc góc máy cố định không đổi.

2. **Ý nghĩa 3 đại lượng năng lượng trong bảng đo đạc:**
   * **Năng Lượng Tiền Biến Cố (`Pre_Energy`):** Là tổng mức độ chuyển động tích lũy trong **$15$ giây TRƯỚC điểm neo** ($\sum_{t=-15}^{-1} E(t)$). Đại lượng này phản ánh mức độ "náo nhiệt" của giai đoạn chuẩn bị, phản công hoặc dàn xếp bóng chết.
   * **Năng Lượng Điểm Neo (`Spot_Energy`):** Là cường độ chuyển động **đúng tại tích tắc $t = 0.0\text{s}$** ($E(0)$). Đại lượng này cho biết khoảnh khắc được gán nhãn là một pha hành động bùng nổ hay là một khoảnh khắc tĩnh lặng.
   * **Năng Lượng Hậu Biến Cố (`Post_Energy`):** Là tổng mức độ chuyển động tích lũy trong **$15$ giây SAU điểm neo** ($\sum_{t=+1}^{+15} E(t)$). Đại lượng này phản ánh cường độ phản ứng sau sự kiện: Cầu thủ ăn mừng, tranh cãi, rượt đuổi, hoặc camera lia cận cảnh.
   * **Tỷ Số Bất Đối Xứng ($\text{Post}/\text{Pre}$):** 
     - Tỷ số $> 1.5$: Sự kiện bùng nổ mạnh ở phía sau (**Lệch Hậu** - ví dụ Goal, Red card, Penalty).
     - Tỷ số $< 0.85$: Sự kiện diễn biến mạnh ở phía trước và tắt dần sau đó (**Lệch Tiền** - ví dụ Corner, Throw-in, Shot).
     - Tỷ số $\approx 1.0$: Sự kiện phân bố chuyển động tương đối đều hai phía (**Cân Bằng**).

---

### Bảng đo đạc định lượng năng lượng chuyển động và độ lệch đỉnh của 17 lớp:

| Lớp Sự Kiện (`Class`) | Vị Trí Đỉnh Năng Lượng (`Peak_Offset_s`) | Cường Độ Đỉnh (`Peak_Motion`) | Năng Lượng Tiền Biến Cố $[-15\text{s}, -1\text{s}]$ (`Pre_Energy`) | Năng Lượng Điểm Neo $0.0\text{s}$ (`Spot_Energy`) | Năng Lượng Hậu Biến Cố $[+1\text{s}, +15\text{s}]$ (`Post_Energy`) | Tỷ Số Bất Đối Xứng ($\frac{\text{Post}}{\text{Pre}}$) | Nhóm Tính Chất Thời Gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Corner** | **$-13\text{s}$** | 94.65 | **709.8** | 63.6 | 319.1 | **0.45** | **Lệch Tiền Cực Đại (Pre-heavy)** |
| **Throw-in** | **$-4\text{s}$** | 50.89 | **539.3** | 27.6 | 425.9 | **0.79** | **Lệch Tiền (Pre-heavy)** |
| **Shots off target** | **$-14\text{s}$** | 49.14 | **419.7** | 30.2 | 340.9 | **0.81** | **Lệch Tiền (Pre-heavy)** |
| **Shots on target** | **$-8\text{s}$** | 50.34 | **516.6** | 29.5 | 430.1 | **0.83** | **Lệch Tiền (Pre-heavy)** |
| **Clearance** | $+8\text{s}$ | 104.05 | 505.3 | 27.5 | 463.3 | **0.92** | **Cân bằng (Balanced)** |
| **Yellow->red card** | $-13\text{s}$ | 81.81 | 580.9 | 71.2 | 611.9 | **1.05** | **Cân bằng (Balanced)** |
| **Yellow card** | $+14\text{s}$ | 77.79 | 636.1 | 75.1 | 781.7 | **1.23** | **Lệch Hậu Nhẹ (Slight Post)** |
| **Offside** | $+7\text{s}$ | 92.33 | 575.5 | 21.0 | 793.0 | **1.38** | **Lệch Hậu (Post-heavy)** |
| **Direct free-kick** | $+11\text{s}$ | 103.14 | 620.4 | 19.7 | 877.8 | **1.42** | **Lệch Hậu (Post-heavy)** |
| **Ball out of play** | $+9\text{s}$ | 109.78 | 554.7 | 31.3 | 799.0 | **1.44** | **Lệch Hậu (Post-heavy)** |
| **Indirect free-kick**| **$-1\text{s}$** | 82.90 | 466.4 | 57.1 | 677.4 | **1.45** | **Lệch Hậu (Post-heavy)** |
| **Foul** | **$+6\text{s}$** | 75.57 | 338.2 | 23.9 | **610.0** | **1.80** | **Lệch Hậu Rất Mạnh (Heavy Post)** |
| **Substitution** | **$+2\text{s}$** | 66.37 | 363.3 | 48.3 | **672.5** | **1.85** | **Lệch Hậu Rất Mạnh (Heavy Post)** |
| **Goal** | **$+3\text{s}$** | 74.53 | 402.0 | 36.1 | **800.6** | **1.99** | **Lệch Hậu Gấp Đôi (Post $\approx 2\times$ Pre)** |
| **Penalty** | **$+12\text{s}$** | 76.49 | 365.7 | 26.7 | **792.4** | **2.17** | **Lệch Hậu Cực Mạnh (Post $> 2\times$ Pre)** |
| **Red card** | **$+13\text{s}$** | 76.68 | 277.4 | 30.1 | **715.9** | **2.58** | **Lệch Hậu Cực Đại (Post $> 2.5\times$ Pre)**|
| **Kick-off** | **$+10\text{s}$** | 31.46 | **0.0** | 0.0 | **308.7** | **$\infty$** | **Thuần Túy Hậu Biến Cố** |

---

## 📌 5.3. BẢNG TRA CỨU KHOẢNG RANGE DIỄN TIẾN CHI TIẾT CỦA TOÀN BỘ 17 LỚP SỰ KIỆN

Khảo sát trực quan tỉ mỉ trên từng khung hình của toàn bộ 17 bộ ảnh lưới [figures/span_30s_*.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/) và các thư mục khung hình thô trong [visual_evidence/2_action_spans_30s/](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/visual_evidence/2_action_spans_30s/), kết hợp với quy tắc thi đấu bóng đá, chúng ta thiết lập **bảng khoảng range thời gian Onset $\to$ Spot $\to$ Offset cho từng lớp**:

| STT | Tên Lớp Sự Kiện (`Class`) | Dấu Hiệu Bắt Đầu Nhận Biết Được (Onset Clue) | Khoảng Bắt Đầu ($t_{\text{onset}}$) | Bản Chất Điểm Neo ($t_{\text{spot}} = 0.0\text{s}$) | Dấu Hiệu Kết Thúc Hoàn Toàn (Offset Clue) | Khoảng Kết Thúc ($t_{\text{offset}}$) | Tổng Thời Lượng Diễn Tiến Ước Tính ($T_{\text{span}}$) |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: |
| **1** | **Goal (Bàn thắng)** | Cú căng ngang/chọc khe quyết định hoặc cầu thủ bắt đầu vung chân dứt điểm | $[-4.0\text{s}, -2.0\text{s}]$ | Bóng chạm lưới / vượt qua hoàn toàn vạch vôi khung thành | Cầu thủ hoàn tất pha ăn mừng, camera quay khán đài/HLV, cầu thủ đi về giữa sân | $[+10.0\text{s}, +15.0\text{s}]$ | **$14.0\text{s} - 19.0\text{s}$** |
| **2** | **Penalty (Phạt đền)** | Cầu thủ đặt bóng, lùi lại lấy đà, trọng tài giơ còi, bắt đầu bước chạy đà | $[-8.0\text{s}, -3.0\text{s}]$ | Chân sút tiếp xúc bóng trên chấm phạt đền 11m | Bóng vào lưới (hoặc bị cản phá), cầu thủ ăn mừng hoặc phản ứng | $[+6.0\text{s}, +12.0\text{s}]$ | **$10.0\text{s} - 18.0\text{s}$** |
| **3** | **Corner (Phạt góc)** | Cầu thủ đặt bóng vào vòng cung góc, chỉnh bóng, lùi lại quan sát và chạy đà | $[-10.0\text{s}, -4.0\text{s}]$ | Chân chạm bóng đá quả phạt góc tại cột cờ | Bóng bay vào vòng cấm, diễn ra pha không chiến/phá bóng ra ngoài | $[+2.0\text{s}, +5.0\text{s}]$ | **$8.0\text{s} - 14.0\text{s}$** |
| **4** | **Direct free-kick (Phạt trực tiếp)**| Trọng tài kẻ bọt hàng rào xong, cầu thủ lùi lại ngắm nghía, bắt đầu chạy đà | $[-7.0\text{s}, -3.0\text{s}]$ | Chân tiếp xúc bóng đá phạt vượt qua hàng rào | Bóng bay tới khung thành (thủ môn bắt/đẩy) hoặc đập hàng rào bật ra | $[+2.0\text{s}, +5.0\text{s}]$ | **$6.0\text{s} - 12.0\text{s}$** |
| **5** | **Indirect free-kick (Phạt gián tiếp)**| Cầu thủ đặt bóng chết tại điểm chỉ định, quan sát đồng đội và lấy đà | $[-5.0\text{s}, -2.0\text{s}]$ | Chân chạm bóng chuyền hoặc bấm bóng vào cuộc | Đồng đội nhận được bóng hoặc bóng được phá ra an toàn | $[+2.0\text{s}, +4.0\text{s}]$ | **$5.0\text{s} - 9.0\text{s}$** |
| **6** | **Throw-in (Ném biên)** | Cầu thủ cầm bóng tiến sát mép biên dọc, giơ bóng qua đầu ngắm đồng đội | $[-6.0\text{s}, -2.0\text{s}]$ | Bóng rời hoàn toàn khỏi hai bàn tay của người ném biên | Bóng chạm chân/đầu cầu thủ trên sân, bóng trở lại trạng thái tranh chấp | $[+1.0\text{s}, +3.0\text{s}]$ | **$4.0\text{s} - 9.0\text{s}$** |
| **7** | **Kick-off (Giao bóng)** | Hai cầu thủ đứng ở tâm vòng tròn giữa sân, trọng tài đưa còi lên miệng | $[-3.0\text{s}, 0.0\text{s}]$ | Chân cầu thủ chạm bóng chuyền về phía sau khởi động trận đấu | Bóng được chuyền về cho tuyến tiền vệ hoặc trung vệ kiểm soát thế trận | $[+3.0\text{s}, +5.0\text{s}]$ | **$4.0\text{s} - 8.0\text{s}$** |
| **8** | **Shots on target (Dứt điểm trúng)** | Cầu thủ khống chế bóng, chỉnh nhịp và vung chân sút về phía khung thành | $[-3.0\text{s}, -1.0\text{s}]$ | Chân hoặc đầu tiếp xúc với quả bóng thực hiện cú dứt điểm | Quả bóng bay tới cầu môn và thủ môn bắt dính/đẩy bóng giải nguy | $[+1.5\text{s}, +3.5\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| **9** | **Shots off target (Dứt điểm ngoài)**| Cầu thủ chạy đà, vung chân dứt điểm hướng về phía khung thành | $[-3.0\text{s}, -1.0\text{s}]$ | Chân hoặc đầu tiếp xúc với quả bóng thực hiện cú dứt điểm | Quả bóng bay vọt xà hoặc chệch cột dọc đi hết đường biên ngang | $[+1.5\text{s}, +3.5\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| **10**| **Clearance (Phá bóng)** | Hậu vệ/thủ môn bứt tốc tiếp cận bóng, chuẩn bị động tác xoạc bóng/phá bóng | $[-2.0\text{s}, -0.5\text{s}]$ | Khoảnh khắc chân hoặc đầu va chạm mạnh làm đổi hướng bóng giải nguy | Quả bóng bay bổng ra khỏi khu vực nguy hiểm hoặc bay hết đường biên | $[+1.5\text{s}, +3.0\text{s}]$ | **$2.5\text{s} - 5.0\text{s}$** |
| **11**| **Foul (Phạm lỗi)** | Cầu thủ phòng ngự lao vào tranh chấp, chuồi chân, kê chân hoặc kéo áo | $[-2.0\text{s}, -0.5\text{s}]$ | Khoảnh khắc va chạm vật lý trực tiếp làm đối phương ngã hoặc mất bóng | Cầu thủ ngã hẳn xuống sân cỏ, trọng tài nổi còi cắt đứt pha bóng | $[+2.0\text{s}, +4.0\text{s}]$ | **$3.0\text{s} - 6.0\text{s}$** |
| **12**| **Offside (Việt vị)** | Tiền đạo bứt tốc chạy sau lưng hậu vệ cuối cùng khi bóng bắt đầu rời chân chuyền | $[-2.0\text{s}, 0.0\text{s}]$ | Khoảnh khắc bóng rời chân người chuyền đường bóng việt vị | Cầu thủ nhận bóng, trọng tài biên căng cờ và trọng tài chính cắt còi dừng trận | $[+2.0\text{s}, +4.5\text{s}]$ | **$3.0\text{s} - 6.5\text{s}$** |
| **13**| **Yellow card (Thẻ vàng)** | Trọng tài thổi còi, vẫy cầu thủ lại nhắc nhở, thò tay vào túi áo | $[-4.0\text{s}, -1.0\text{s}]$ | Trọng tài giơ cao tấm thẻ vàng lên trước mặt cầu thủ vi phạm | Trọng tài hạ thẻ xuống, rút sổ ghi chép, cầu thủ quay lưng đi chỗ khác | $[+3.0\text{s}, +7.0\text{s}]$ | **$5.0\text{s} - 11.0\text{s}$** |
| **14**| **Red card (Thẻ đỏ)** | Trọng tài chạy nhanh tới điểm nóng va chạm, tách các cầu thủ đang tranh cãi | $[-5.0\text{s}, -1.5\text{s}]$ | Trọng tài giơ dứt khoát tấm thẻ đỏ truất quyền thi đấu | Cầu thủ bị phạt đỏ rời khỏi sân cỏ đi vào đường hầm, trận đấu vãn hồi | $[+6.0\text{s}, +15.0\text{s}]$ | **$8.0\text{s} - 20.0\text{s}$** |
| **15**| **Yellow->red card (Thẻ đỏ gián tiếp)**| Trọng tài rút thẻ vàng thứ 2 giơ lên, sau đó rút tiếp thẻ đỏ | $[-4.0\text{s}, -1.0\text{s}]$ | Trọng tài giơ tấm thẻ đỏ kế tiếp thẻ vàng thứ hai | Cầu thủ thất vọng phản ứng và chấp nhận rời khỏi sân thi đấu | $[+6.0\text{s}, +14.0\text{s}]$ | **$8.0\text{s} - 18.0\text{s}$** |
| **16**| **Substitution (Thay người)** | Trọng tài bàn chuẩn bị xong bảng LED điện tử hiện số áo cầu thủ ra/vào | $[-6.0\text{s}, -2.0\text{s}]$ | Hai cầu thủ (người ra và người vào) bắt tay nhau tại mép đường biên dọc | Cầu thủ mới chạy vào vị trí chiến thuật, đồ họa TV biến mất, còi tiếp tục | $[+5.0\text{s}, +10.0\text{s}]$ | **$8.0\text{s} - 16.0\text{s}$** |
| **17**| **Ball out of play (Bóng ngoài cuộc)**| Bóng trôi dần về phía đường biên sau một pha tranh chấp hoặc đường chuyền hỏng | $[-3.0\text{s}, -1.0\text{s}]$ | Quả bóng lăn hoặc bay hoàn toàn vượt qua mép ngoài vạch vôi đường biên | Trọng tài chỉ tay phân định quyền giao bóng/ném biên, cầu thủ đi nhặt bóng | $[+2.0\text{s}, +5.0\text{s}]$ | **$4.0\text{s} - 8.0\text{s}$** |

---

## 📌 5.4. THẨM ĐỊNH THỊ GIÁC TRỰC TIẾP TRÊN CÁC BỘ ẢNH LƯỚI 31 KHUNG HÌNH (SPAN 30s)

Khảo sát trực tiếp các bộ ảnh trích xuất 31 frames (bước nhảy $1.0\text{s}$) trong thư mục `figures/span_30s_*.png` và `visual_evidence/2_action_spans_30s/` để bóc tách diễn tiến cụ thể:

---

### 1. Diễn tiến sự kiện `Penalty` ([span_30s_Penalty.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Penalty.png)):

```
DÒNG THỜI GIAN THỰC TẾ TRÊN 31 FRAMES (Trận Real Madrid vs Rayo Vallecano, Phút 29:10):
-15s ────► -14s đến -12s ───► -11s đến -6s ────────► -5s đến -1s ──────► 0.0s (SPOT) ───► +1s đến +2s ───► +3s đến +11s ─────► +15s
Cận cảnh   Toàn cảnh cầu      CẬN CẢNH CRISTIANO      Toàn cảnh: Cầu thủ  SÚT PHẠT ĐỀN    Bóng vào lưới    Ronaldo chạy vào   Ronaldo đi
thủ môn    thủ chuẩn bị       RONALDO THỞ DỐC, TẬP    xếp hàng ngoài      (Ronaldo vung   (Real Madrid     lưới nhặt bóng,    về giữa sân
Yoel       đá phạt đền        TRUNG CAO ĐỘ            vòng 16m50          chân dứt điểm)  nâng tỉ số 3-2)  đồng đội chúc mừng (Close-up)
```

* **Mổ xẻ bản chất:**
  - **Giai đoạn Onset kéo dài ($-11\text{s}$ đến $-6\text{s}$):** Camera truyền hình dành tới $6$ giây liên tiếp quay cận cảnh gương mặt Cristiano Ronaldo đang hít thở sâu chuẩn bị sút phạt đền.
  - **Điểm neo $0.0\text{s}$:** Khung hình camera toàn cảnh chĩa về khung thành, Ronaldo vừa vung chân tiếp xúc bóng trên chấm $11$m.
  - **Giai đoạn Offset ($+3\text{s}$ đến $+15\text{s}$):** Năng lượng hậu biến cố đạt $792.4$ (gấp $2.17$ lần năng lượng trước đó). Ronaldo chạy vào lưới lấy bóng ra, đồng đội ùa vào ăn mừng, camera lia cận cảnh nét mặt phấn khích.

---

### 2. Diễn tiến sự kiện `Red card` ([span_30s_Red_card.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Red_card.png)):

```
DÒNG THỜI GIAN THỰC TẾ TRÊN 31 FRAMES:
-15s đến -1s ─────────────► 0.0s (SPOT) ────────► +2s ──────────────► +3s đến +6s ────────► +7s đến +12s ──────────► +13s đến +15s
Tranh chấp bóng sống        PHA VA CHẠM DẪN ĐẾN   TRỌNG TÀI RÚT THẺ   Cầu thủ Rayo vây     CẬN CẢNH CHẤN THƯƠNG   Trọng tài tiếp
bình thường ở giữa sân      THẺ ĐỎ TRỰC TIẾP      ĐỎ VÀO MẶT TITO     quanh trọng tài      TONI KROOS NẰM SÂN     tục giơ thẻ đỏ,
                            (Tito phạm lỗi)       (Pepe đứng cạnh)    phản đối dữ dội      ÔM CHÂN ĐAU ĐỚN        Tito rời sân
```

* **Mổ xẻ bản chất:**
  - Tại $0.0\text{s}$ (Spot): Pha phạm lỗi nguy hiểm diễn ra trong tích tắc ở khu vực giữa sân.
  - Từ $+2\text{s}$ đến $+6\text{s}$: Trọng tài rút thẻ đỏ trực tiếp, toàn bộ cầu thủ Rayo Vallecano ùa vào phân bua, camera bắt cận cảnh căng thẳng.
  - Từ $+7\text{s}$ đến $+12\text{s}$ ($6$ giây liên tiếp!): Camera chuyển hoàn toàn sang **cận cảnh tiền vệ Toni Kroos đang nằm quằn quại ôm cổ chân đau đớn trên mặt cỏ**.
  - **Mâu thuẫn thị giác:** Tín hiệu mạnh nhất của nhãn `Red card` thực chất là chuỗi hình ảnh **trọng tài giơ tấm thẻ màu đỏ** và **cầu thủ nằm sân đau đớn** ở phần đuôi hậu biến cố ($+2\text{s} \to +15\text{s}$), hoàn toàn không phải là cú va chạm cơ học ở $0.0\text{s}$.

---

### 3. Diễn tiến sự kiện `Throw-in` & Phát Hiện Chấn Động Về Ca `not shown` ([span_30s_Throw-in.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Throw-in.png)):

```
DÒNG THỜI GIAN THỰC TẾ TRÊN 31 FRAMES (Trận Real Madrid vs Rayo Vallecano, Phút 02:19):
-15s đến -3s ──────────────────────────────────────────► -2s đến +1s (Bao gồm SPOT 0.0s) ───► +2s đến +15s
Trọng tài áo vàng đang nói chuyện, giải thích           CẬN CẢNH CẦU THỦ ZÉ CASTRO (#18)   Camera cắt về góc rộng:
với các cầu thủ Rayo Vallecano (Baena, Castro);         ĐANG CHẠY LUI VỀ SÂN NHÀ            Bóng ĐÃ Ở TRONG CUỘC,
Bale (Real Madrid) đứng chờ. Trận đấu gián đoạn.        (Cú ném biên diễn ra NGOÀI HÌNH)    triển khai sang cánh trái.
```

* **Bóc trần sự thật dữ liệu qua đối chiếu tệp nhãn:**
  - Truy xuất tệp nhãn gốc [Labels-v2.json](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/soccernet_v2_all_annotations/spain_laliga/2015-2016/2015-12-20%20-%2018-00%20Real%20Madrid%201%20-%200%20Rayo%20Vallecano/Labels-v2.json) tại vị trí $139.105\text{s}$:
    ```json
    {"gameTime": "1 - 02:19", "label": "Throw-in", "position": "139105", "team": "away", "visibility": "not shown"}
    ```
  - **Mâu thuẫn dữ liệu cực kỳ nghiêm trọng:**  
    Mẫu sự kiện `Throw-in` được trích xuất trong bảng lưới 31 khung hình này **chính là một ca mang nhãn `visibility = not shown`**!
  - Trên màn hình truyền hình tại đúng mốc $0.0\text{s}$, khán giả chỉ nhìn thấy **cận cảnh cầu thủ mang áo số 18 Zé Castro đang quay lưng chạy bộ**. Quả bóng đã được ném vào cuộc ở một góc khuất ngoài tầm nhìn của camera.
  - **Nguy cơ đối với mô hình:** Nếu đưa chuỗi frame này vào huấn luyện mô hình Action Spotting, mạng nơ-ron sẽ bị ép phải học rằng: *"Một cầu thủ quay lưng chạy bộ = Hành động Ném biên"*. Đây là một mẫu nhiễu độc hại (Toxic Label Noise) phá hủy tính nhất quán của đặc trưng thị giác.

---

### 4. Diễn tiến sự kiện `Kick-off` ([span_30s_Kick-off.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Kick-off.png)):
* **Hiện tượng năng lượng bằng 0 tuyệt đối:**
  - Trong bảng số liệu ở Mục 5.2, `Pre_Energy` của `Kick-off` bằng đúng **$0.0$**.
  - Khi soi từng frame trên tệp ảnh: Video bắt đầu từ giây $0.0$s. Các frame trích xuất từ $-15\text{s}$ đến $-1\text{s}$ đều bị kẹp (clamp) về đúng Frame 0 của video (tất cả 15 frame đều là một ảnh tĩnh duy nhất).
  - Ngay tại $0.0\text{s}$, trọng tài nổi còi và hai đội bắt đầu chạm bóng chuyền về. Toàn bộ thông tin nhận diện sự kiện này nằm $100\%$ ở giai đoạn sau điểm neo ($+1\text{s} \to +15\text{s}$).

---

### 5. Diễn tiến sự kiện `Substitution` ([span_30s_Substitution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Substitution.png)):
* Từ $-5\text{s}$ đến $-3\text{s}$: Trọng tài bàn giơ cao bảng LED điện tử hiện số áo thay người.
* Tại $0.0\text{s}$ (Spot): Hai cầu thủ (Pablo Hernández và Embarba) chạm tay bắt tay nhau tại đường biên dọc.
* Từ $+4\text{s}$ đến $+9\text{s}$: Đồ họa truyền hình hiện bảng tên thay người ở góc dưới màn hình, camera theo dõi cầu thủ mới vào sân chạy vào vị trí chiến thuật.

---

## 📌 5.5. PHÂN PHỐI KHOẢNG CÁCH THỜI GIAN KẾ TIẾP ($\Delta t$) & HIỆN TƯỢNG CHÙM BIẾN CỐ (TEMPORAL BURSTINESS)

Thống kê khoảng cách thời gian giữa hai biến cố liên tiếp $\Delta t = \text{Position}_{i+1} - \text{Position}_i$ trên toàn bộ **110.458 sự kiện** thuộc 500 trận đấu ([delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv) và [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png)):

```
SƠ ĐỒ PHÂN BỐ CÁC MỐC PHÂN VỊ THỜI GIAN DELTA_T (GIÂY):
0s ──[1%: 0.02s]──[5%: 0.59s]──[10%: 1.14s]──────[25%: 3.61s]───────────────[50%: 8.74s]──────────────────────► 62.4s (99%)
 └─ Dồn dập cực độ (Đồng thời) ─┘               └─ 1/4 biến cố trong 3.6s ─┘   └─ Trung vị: 8.7s ─┘
```

### Các con số định lượng cốt lõi:
* **Phân vị 1%:** $\Delta t = \mathbf{0.02\text{ giây}}$ (Hai sự kiện diễn ra gần như cùng một tích tắc!).
* **Phân vị 5%:** $\Delta t = \mathbf{0.59\text{ giây}}$ (Diễn ra cách nhau chưa đầy nửa giây).
* **Phân vị 10%:** $\Delta t = \mathbf{1.14\text{ giây}}$.
* **Phân vị 25%:** $\Delta t = \mathbf{3.61\text{ giây}}$ (**$25\%$ tổng số sự kiện trong toàn bộ giải đấu xuất hiện dồn dập trong vòng $\le 3.61$ giây**).
* **Trung vị (Median - 50%):** $\Delta t = \mathbf{8.74\text{ giây}}$.
* **Phân vị 75%:** $\Delta t = 17.28\text{ giây}$; **Phân vị 90%:** $\Delta t = 28.18\text{ giây}$.

### Quan sát trực quan trên đồ thị phân phối [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png):
* Đồ thị có dạng **phân phối đuôi nặng (Heavy-tailed / Gamma-like distribution)** với một cột nhọn hoắt khổng lồ tại dải $[0, 1\text{s}]$ đạt gần **$10.000$ sự kiện**, và cột kế tiếp $[1, 2\text{s}]$ đạt xấp xỉ **$8.000$ sự kiện**.
* Sau mốc $10$s, mật độ giảm dần đều nhưng kéo dài lê thê tới tận hơn $60$ giây.

---

## 📌 5.6. MỔ XẺ MÂU THUẪN BẢN CHẤT ĐỐI VỚI 2 BÀI TOÁN LỚN TRONG PIPELINEisibility": "not shown"}
    ```
  - **Mâu thuẫn dữ liệu cực kỳ nghiêm trọng:**  
    Mẫu sự kiện `Throw-in` được trích xuất trong bảng lưới 31 khung hình này **chính là một ca mang nhãn `visibility = not shown`**!
  - Trên màn hình truyền hình tại đúng mốc $0.0\text{s}$, khán giả chỉ nhìn thấy **cận cảnh cầu thủ mang áo số 18 Zé Castro đang quay lưng chạy bộ**. Quả bóng đã được ném vào cuộc ở một góc khuất ngoài tầm nhìn của camera.
  - **Nguy cơ đối với mô hình:** Nếu đưa chuỗi frame này vào huấn luyện mô hình Action Spotting, mạng nơ-ron sẽ bị ép phải học rằng: *"Một cầu thủ quay lưng chạy bộ = Hành động Ném biên"*. Đây là một mẫu nhiễu độc hại (Toxic Label Noise) phá hủy tính nhất quán của đặc trưng thị giác.

---

### 4. Diễn tiến sự kiện `Kick-off` ([span_30s_Kick-off.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Kick-off.png)):
* **Hiện tượng năng lượng bằng 0 tuyệt đối:**
  - Trong bảng số liệu ở Mục 5.2, `Pre_Energy` của `Kick-off` bằng đúng **$0.0$**.
  - Khi soi từng frame trên tệp ảnh: Video bắt đầu từ giây $0.0$s. Các frame trích xuất từ $-15\text{s}$ đến $-1\text{s}$ đều bị kẹp (clamp) về đúng Frame 0 của video (tất cả 15 frame đều là một ảnh tĩnh duy nhất).
  - Ngay tại $0.0\text{s}$, trọng tài nổi còi và hai đội bắt đầu chạm bóng chuyền về. Toàn bộ thông tin nhận diện sự kiện này nằm $100\%$ ở giai đoạn sau điểm neo ($+1\text{s} \to +15\text{s}$).

---

### 5. Diễn tiến sự kiện `Substitution` ([span_30s_Substitution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/span_30s_Substitution.png)):
* Từ $-5\text{s}$ đến $-3\text{s}$: Trọng tài bàn giơ cao bảng LED điện tử hiện số áo thay người.
* Tại $0.0\text{s}$ (Spot): Hai cầu thủ (Pablo Hernández và Embarba) chạm tay bắt tay nhau tại đường biên dọc.
* Từ $+4\text{s}$ đến $+9\text{s}$: Đồ họa truyền hình hiện bảng tên thay người ở góc dưới màn hình, camera theo dõi cầu thủ mới vào sân chạy vào vị trí chiến thuật.

---

## 📌 5.4. PHÂN PHỐI KHOẢNG CÁCH THỜI GIAN KẾ TIẾP ($\Delta t$) & HIỆN TƯỢNG CHÙM BIẾN CỐ (TEMPORAL BURSTINESS)

Thống kê khoảng cách thời gian giữa hai biến cố liên tiếp $\Delta t = \text{Position}_{i+1} - \text{Position}_i$ trên toàn bộ **110.458 sự kiện** thuộc 500 trận đấu ([delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv) và [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png)):

```
SƠ ĐỒ PHÂN BỐ CÁC MỐC PHÂN VỊ THỜI GIAN DELTA_T (GIÂY):
0s ──[1%: 0.02s]──[5%: 0.59s]──[10%: 1.14s]──────[25%: 3.61s]───────────────[50%: 8.74s]──────────────────────► 62.4s (99%)
 └─ Dồn dập cực độ (Đồng thời) ─┘               └─ 1/4 biến cố trong 3.6s ─┘   └─ Trung vị: 8.7s ─┘
```

### Các con số định lượng cốt lõi:
* **Phân vị 1%:** $\Delta t = \mathbf{0.02\text{ giây}}$ (Hai sự kiện diễn ra gần như cùng một tích tắc!).
* **Phân vị 5%:** $\Delta t = \mathbf{0.59\text{ giây}}$ (Diễn ra cách nhau chưa đầy nửa giây).
* **Phân vị 10%:** $\Delta t = \mathbf{1.14\text{ giây}}$.
* **Phân vị 25%:** $\Delta t = \mathbf{3.61\text{ giây}}$ (**$25\%$ tổng số sự kiện trong toàn bộ giải đấu xuất hiện dồn dập trong vòng $\le 3.61$ giây**).
* **Trung vị (Median - 50%):** $\Delta t = \mathbf{8.74\text{ giây}}$.
* **Phân vị 75%:** $\Delta t = 17.28\text{ giây}$; **Phân vị 90%:** $\Delta t = 28.18\text{ giây}$.

### Quan sát trực quan trên đồ thị phân phối [3_delta_t_distribution.png](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/figures/3_delta_t_distribution.png):
* Đồ thị có dạng **phân phối đuôi nặng (Heavy-tailed / Gamma-like distribution)** với một cột nhọn hoắt khổng lồ tại dải $[0, 1\text{s}]$ đạt gần **$10.000$ sự kiện**, và cột kế tiếp $[1, 2\text{s}]$ đạt xấp xỉ **$8.000$ sự kiện**.
* Sau mốc $10$s, mật độ giảm dần đều nhưng kéo dài lê thê tới tận hơn $60$ giây.

---

## 📌 5.5. MỔ XẺ MÂU THUẪN BẢN CHẤT ĐỐI VỚI 2 BÀI TOÁN LỚN TRONG PIPELINE

### 🎯 Bài Toán 1: Nhận Diện Sự Kiện (Action Spotting: Backbone + GSM + GRU)
1. **Ràng buộc đối với Gate Shift Module (GSM):**
   - GSM hoạt động bằng cách dịch chuyển một phần channels đặc trưng sang frame trước và frame sau ($t-1$ và $t+1$) để mạng tích chập 2D học được thông tin thời gian mà không tốn chi phí tính toán 3D CNN.
   - **Mâu thuẫn tần số lấy mẫu:** Nếu hạ FPS xuống $\le 6.25$ FPS (bước nhảy $160$ms), độ dịch chuyển của bóng đạt tới $> 11.27$ px. Khoảng cách dịch chuyển này vượt qua kích thước trường tiếp nhận (Receptive Field) của các kernel $3 \times 3$ thông thường trên các feature map sâu. Khi đó, GSM dịch chuyển channel sẽ **chỉ ghép nối các vùng không gian rỗng** không chứa thông tin chuyển động tương quan, làm tê liệt khả năng bắt chéo thời gian.
2. **Ràng buộc đối với Cửa sổ thời gian cắt clip ($W$):**
   - Sự bất đối xứng cực đoan giữa các nhóm sự kiện (Corner cần nhìn về quá khứ $-15$s, trong khi Goal và Red card cần nhìn về tương lai $+15$s) đặt ra một thách thức lớn:
   - Nếu áp đặt một cửa sổ thời gian đối xứng cố định ngắn (ví dụ: $W = 4\text{s}$, tức $[-2\text{s}, +2\text{s}]$), mô hình sẽ **bị mù hoàn toàn trước giai đoạn chuẩn bị của Corner và giai đoạn ăn mừng của Goal**.
   - Nếu nới rộng cửa sổ $W$ lên $\ge 10\text{s} - 15\text{s}$, theo phân vị $\Delta t$, có tới **hơn $25\%$ số cửa sổ sẽ bị "nuốt chửng" từ 2 đến 3 sự kiện khác nhau cùng một lúc**, dẫn đến xung đột gán nhãn trầm trọng nếu mô hình dùng hàm kích hoạt đơn nhãn Softmax.

---

### 🎙️ Bài Toán 2: Sinh Bình Luận Bóng Đá (Soccer Captioning / Commentary Generation)
1. **Mâu thuẫn giữa tốc độ nói tự nhiên và tần suất chùm sự kiện:**
   - Trong giao tiếp tự nhiên của con người, một câu bình luận bóng đá tiêu chuẩn (dù là tiếng Anh hay tiếng Việt) thường có độ dài từ $8$ đến $15$ từ.
   - Tốc độ đọc trung bình của bình luận viên truyền hình là khoảng $2.5 - 3.0$ từ/giây. Do đó, để phát âm trọn vẹn một câu bình luận mô tả một biến cố (ví dụ: *"Danilo băng vào dứt điểm quyết đoán mở tỷ số trận đấu"*), hệ thống cần tối thiểu **$3.0$ đến $5.0$ giây**.
2. **Hiện tượng nghẽn hàng đợi (Commentary Queue Congestion / Event Overlap):**
   - Số liệu thống kê $\Delta t$ chỉ ra rằng: **$25\%$ số sự kiện xảy ra cách nhau $\le 3.61$ giây**, và **$10\%$ xảy ra cách nhau $\le 1.14$ giây** (như chuỗi `Foul` $\to$ `Yellow card`, hoặc `Shots on target` $\to$ `Goal`).
   - Khi một cú sút diễn ra ở giây $143$s và bàn thắng xuất hiện ở giây $157$s (hoặc dồn dập hơn ở các pha bóng lộn xộn), một mô hình sinh ngôn ngữ tự nhiên chạy theo từng sự kiện độc lập sẽ bị **quá tải hàng đợi**: Câu bình luận của sự kiện trước chưa kịp hoàn tất thì sự kiện kế tiếp đã ập đến.
   - **Kết luận mổ xẻ:** Trong bài toán Soccer Captioning, các sự kiện trong chùm dồn dập $\Delta t \le 3.6$s không thể được xem là các câu bình luận độc lập, mà bắt buộc phải phản ánh **một ngữ cảnh ngữ nghĩa gộp (Fused Contextual Narrative)** của một chuỗi hành vi liên hoàn.

---

## 📌 BẢNG TỔNG HỢP: ĐỐI CHỨNG GIỮA SỐ LIỆU ĐỊNH LƯỢNG VÀ THẨM ĐỊNH THỊ GIÁC (PHẦN 5)

| Tiêu Chí Khảo Sát | Bằng Chứng Định Lượng (Quantitative Metrics) | Thẩm Định Trực Quan Thực Địa (Visual Evidence) | Vấn Đề Bản Chất Được Làm Rõ |
| :--- | :--- | :--- | :--- |
| **Dịch chuyển bóng ở 25 và 12.5 FPS** | Dịch chuyển cực đại $6.07\text{ px} \to 7.92\text{ px}$ | Quả bóng ($13\text{ px}$) giữa 2 frame có vùng đè lấn không gian ($IoU > 0$) | Động học chuyển động liên tục; vector vận tốc được bảo toàn |
| **Dịch chuyển bóng ở 6.25 FPS** | Dịch chuyển cực đại lên tới $\mathbf{11.27\text{ px}}$ | Quả bóng ở frame kế tiếp tách rời hoàn toàn, biến thành "đốm ma nhảy cóc" | Đứt gãy quỹ đạo chuyển động; triệt tiêu hoàn toàn tín hiệu vận tốc của bóng |
| **Lệch đỉnh năng lượng (Peak Offset)** | Hầu hết các lớp có đỉnh lệch xa mốc $0.0\text{s}$ (từ $-14\text{s} \to +14\text{s}$) | Tại $0.0\text{s}$ bóng chậm/dừng; trước đó là chạy đà, sau đó là ăn mừng/cãi cọ | Điểm neo gán nhãn không phải là điểm có năng lượng chuyển động cực đại |
| **Bàn thắng (`Goal`)** | Năng lượng sau biến cố cao gấp $\mathbf{1.99\times}$ trước biến cố | Danilo chạy ăn mừng góc sân ($+3\text{s} \to +10\text{s}$), chiếu khán đài và HLV | Tín hiệu thị giác mạnh nhất của Goal nằm ở phần đuôi hậu biến cố (Post-event Tail) |
| **Phạt góc (`Corner`)** | Tỷ số Post/Pre chỉ đạt $\mathbf{0.45}$; đỉnh tại $-13\text{s}$ | Thời gian đặt bóng và tranh chấp chiếm $75\%$ thời lượng, dứt điểm chỉ $3\text{s}$ | Sự kiện bị chi phối bởi giai đoạn chuẩn bị bóng chết kéo dài |
| **Ném biên (`Throw-in`) & Ca `not shown`** | Đỉnh năng lượng tại $-4\text{s}$; Spot energy thấp ($27.6$) | Camera quay cận cảnh Zé Castro quay lưng; cú ném biên diễn ra ngoài hình | Tồn tại mẫu nhiễu độc hại (`not shown`) phá vỡ tính nhất quán thị giác |
| **Khoảng cách biến cố $\Delta t \le 3.61\text{s}$** | Chiếm tới $\mathbf{25\%}$ tổng số biến cố toàn giải đấu | Cú sút bồi, phạm lỗi và rút thẻ, dứt điểm và bàn thắng diễn ra dồn dập | Hiện tượng chùm biến cố; cửa sổ thời gian cắt clip dễ bị chồng lấn đa sự kiện |
| **Biến cố đồng thời $\Delta t \le 0.02\text{s}$** | Chiếm $1\%$ tổng số biến cố ($> 1.100$ sự kiện) | `Shots on target` và `Goal` được gắn nhãn tại cùng một giây | Mâu thuẫn với giả định đơn nhãn; bắt buộc phải mô hình hóa đa nhãn thời gian |
| **Nghẽn hàng đợi sinh bình luận** | Phát âm mất $3 - 5$s nhưng $25\%$ biến cố cách nhau $\le 3.6$s | Cầu thủ phạm lỗi và bị thẻ phạt diễn ra liền kề | Bình luận viên không thể nói kịp nếu xử lý sự kiện rời rạc |
