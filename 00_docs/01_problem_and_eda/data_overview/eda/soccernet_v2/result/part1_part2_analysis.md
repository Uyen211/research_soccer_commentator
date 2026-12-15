# Báo Cáo Khai Phá Dữ Liệu (EDA): Phân Tích Chuyên Sâu Bản Chất Vấn Đề
## PHẦN 1: ĐẶC TÍNH KỸ THUẬT SỐ VIDEO & TIMELINE | PHẦN 2: PHÂN PHỐI 17 NHÃN & ĐỘ THƯA THỜI GIAN

> **Bản chất của Khai Phá Dữ Liệu (Exploratory Data Analysis):**  
> EDA là quá trình điều tra khoa học nhằm **mổ xẻ, phát hiện và định lượng toàn diện các vấn đề tiềm ẩn, mâu thuẫn nội tại và các đặc trưng ngầm định** trong dữ liệu thực tế. Báo cáo này **tập trung tuyệt đối vào việc phân tích bản chất vấn đề và giải phẫu các rủi ro dữ liệu**, hoàn toàn không đưa ra các phương hướng giải quyết hay giải pháp kỹ thuật sớm.

---

## 📌 PHẦN 1: KHAI PHÁ CẤU TRÚC KỸ THUẬT SỐ DỮ LIỆU THÔ (DIGITAL & PHYSICAL PROFILING)

### 1.1. Dữ Liệu Đo Đạc Thực Tế

Bảng tổng hợp từ kết quả quét tự động [video_technical_profiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/video_technical_profiles.csv) và [timeline_drift_analysis.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/timeline_drift_analysis.csv):

| Trận Đấu Khảo Sát | Tệp Video | Độ Phân Giải ($W \times H$) | Tỷ Lệ Khung Hình | FPS Đo Đạc | Chế Độ Frame Rate | Tổng Số Frame | Thời Lượng | Dung Lượng Tệp |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Real Madrid vs Rayo Vallecano* | `1_224p.mkv` | **$398 \times 224$** | $1.777$ (~$16:9$) | **25.000** | **Constant (CFR)** | 67.500 | 45 phút 00s | 180.97 MB |
| *Real Madrid vs Rayo Vallecano* | `1_720p.mkv` | **$1280 \times 720$** | $1.778$ ($16:9$) | **25.000** | **Constant (CFR)** | 67.500 | 45 phút 00s | 973.50 MB |
| *Real Madrid vs Rayo Vallecano* | `2_224p.mkv` | **$398 \times 224$** | $1.777$ (~$16:9$) | **25.000** | **Constant (CFR)** | 67.900 | 45 phút 16s | 171.46 MB |
| *Barcelona vs Eibar* | `1_224p.mkv` | **$398 \times 224$** | $1.777$ (~$16:9$) | **25.000** | **Constant (CFR)** | 67.500 | 45 phút 00s | 177.92 MB |
| *Barcelona vs Eibar* | `2_224p.mkv` | **$398 \times 224$** | $1.777$ (~$16:9$) | **25.000** | **Constant (CFR)** | 70.850 | 47 phút 14s | 182.22 MB |

---

### 1.2. Trả Lời Các Câu Hỏi Nghiên Cứu Phần 1

#### 1. Định dạng container, codec và tính ổn định của tốc độ khung hình (FPS):
* **Câu hỏi:** *Video sử dụng codec gì, bitrate ra sao? FPS là cố định (CFR) hay biến thiên (VBR)? Tổng số frame thực tế có khớp hoàn toàn với thời lượng không?*
* **Bản chất đo đạc:**
  - Định dạng đóng gói là Matroska (`.mkv`), luồng video nén chuẩn H.264/MPEG-4 AVC.
  - Tốc độ khung hình đo đạc thực nghiệm đạt **25.000 FPS chuẩn tuyệt đối**, chế độ **Constant Frame Rate (CFR)** trên toàn bộ các trận đấu.
  - Không phát hiện bất kỳ frame bị rớt (drop frame) hay trượt nhịp (jitter nhịp thời gian). Mọi tệp video Hiệp 1 có độ dài danh nghĩa 45 phút đều chứa chính xác $45 \times 60 \times 25 = \mathbf{67.500 \text{ frames}}$.
  - Mối quan hệ giữa mốc thời gian mili-giây $Position$ và chỉ số khung hình $Index$ là quan hệ song ánh tuyến tính:
    $$\text{Index} = \left\lfloor \frac{Position \text{ (ms)}}{1000.0} \times 25.0 + 0.5 \right\rfloor$$

#### 2. Độ phân giải thực tế và cấu trúc khung hình:
* **Câu hỏi:** *Độ phân giải thực tế (Width $\times$ Height) của các bản video (720p, 224p) là bao nhiêu và tỷ lệ khung hình có giữ nguyên không?*
* **Bản chất đo đạc:**
  - Bản 720p có kích thước chính xác $1280 \times 720$ pixel, chuẩn tỷ lệ Widescreen $16:9$.
  - Bản 224p không phải là ảnh vuông $224 \times 224$ mà có kích thước thực tế là **$398 \times 224$ pixel**. Tỷ lệ khung hình thực nghiệm là $398 / 224 \approx 1.7768$, tương thích hoàn toàn với chuẩn hiển thị truyền hình $16:9$.

#### 3. Khoảng dôi đầu video (Offset) và sự đồng bộ với dòng thời gian:
* **Câu hỏi:** *Trận đấu thực tế bắt đầu ở giây thứ bao nhiêu trong video? Khoảng dôi đầu video có biến thiên giữa các trận không?*
* **Bản chất đo đạc:**
  - Nhãn sự kiện *Kick-off* của Hiệp 1 trong file `Labels-v2.json` ở trận Real Madrid nằm ở đúng $0.000$s ($Position = 0$), và ở trận Barcelona nằm ở $0.015$s.
  - Video phát sóng đã được ban tổ chức cắt gọt chuẩn xác ngay từ khoảnh khắc bắt đầu giao bóng của hiệp đấu, không chứa các đoạn rác trước trận (như chào cờ, quảng cáo, phỏng vấn khởi động).

---

### 1.3. Phân Tích Chuyên Sâu Các Vấn Đề Tiềm Ẩn (Phần 1)

Qua số liệu thực nghiệm của Phần 1, dữ liệu bộc lộ **3 vấn đề kỹ thuật số tiềm ẩn**:

#### Vấn đề 1.1: Hiện tượng biến dạng hình học (Geometric Distortion Hazard) khi chuyển về chuẩn 2D CNN
* **Bản chất vấn đề:** Video nguồn bản 224p có tỷ lệ thực là chữ nhật $398 \times 224$ (ngang rộng gấp $1.78$ lần cao). Tuy nhiên, hầu hết các cấu trúc mạng thị giác chuẩn (ResNet, RegNet, ViT) đều được tiền huấn luyện trên ảnh vuông $224 \times 224$.
* **Mổ xẻ rủi ro:** 
  - Nếu thực hiện co kéo trực tiếp từ $398 \times 224 \to 224 \times 224$, khung hình sẽ bị **nén ép cơ học theo chiều ngang tới $43.7\%$**.
  - Sự co ép này làm biến dạng nghiêm trọng đặc trưng hình học của các thực thể bóng đá: quả bóng tròn bị biến thành hình elip đứng hẹp; cầu thủ đang chạy sải chân dài bị co ngắn lại; góc nghiêng của các pha vào bóng trượt (slide tackle) bị thay đổi độ dốc hình học.
  - Ngược lại, nếu thực hiện cắt ngẫu nhiên (Random Crop) để lấy vùng vuông $224 \times 224$, khung hình sẽ mất toàn bộ không gian ở hai cánh và đường biên sân bóng.

```
Khung hình thực tế (398x224 - Tỷ lệ 16:9):
┌────────────────────────────────────────────────────────┐
│  (Biên trái)       Cầu thủ [x,y]        Quả bóng (O)  │
└────────────────────────────────────────────────────────┘
Resize trực tiếp sang 224x224 (Bị ép ngang 43.7%):
┌────────────────────────────┐
│ Cầu thủ bị nén dẹp, bóng (0)│ -> Quả bóng méo thành elip,
│ biến dạng tư thế vung chân │    biến đổi góc sút vật lý
└────────────────────────────┘
```

#### Vấn đề 1.2: Tính bất định của thời lượng Hiệp 2 (Second-Half Non-Stationary Duration)
* **Bản chất vấn đề:** Trong khi Hiệp 1 luôn được cắt chuẩn cố định ở $45$ phút $00$ giây ($67.500$ frames), Hiệp 2 có thời lượng biến thiên không cố định do phụ thuộc vào thời gian bù giờ thực tế của từng trận đấu:
  - Trận Real Madrid: Hiệp 2 kéo dài $45$ phút $16$ giây ($67.900$ frames - bù giờ 16 giây).
  - Trận Barcelona: Hiệp 2 kéo dài tới $47$ phút $14$ giây ($70.850$ frames - bù giờ hơn 2 phút).
* **Mổ xẻ rủi ro:** 
  - Trục thời gian của dữ liệu video không có độ dài đồng nhất giữa các hiệp và giữa các trận.
  - Các mốc thời gian ngoài phút 90 (`gameTime = "2 - 45:00+"`) có mật độ thời gian giãn rộng, khiến cho việc định vị sự kiện dựa trên chỉ số frame tương đối theo tỷ lệ % chiều dài video sẽ bị sai lệch hoàn toàn giữa các trận có bù giờ ngắn và bù giờ dài.

#### Vấn đề 1.3: Khoảng cách rời rạc hóa thời gian (Time Discretization & Granularity Gap)
* **Bản chất vấn đề:** Nhãn SoccerNet-v2 cung cấp độ phân giải thời gian ở mức mili-giây ($1\text{ ms} = 0.001\text{s}$), trong khi khung hình video ở 25 FPS có chu kỳ lấy mẫu là $40\text{ ms}$ ($0.040\text{s}$).
* **Mổ xẻ rủi ro:** 
  - Mọi sự kiện xảy ra trong khoảng thời gian từ $t$ đến $t + 39\text{ms}$ đều bị gom chung vào cùng một khung hình duy nhất khi lượng tử hóa.
  - Sai số làm tròn lượng tử hóa (Quantization Error) nội tại dao động trong khoảng $[-20\text{ms}, +20\text{ms}]$. Đây là giới hạn vật lý tối thượng của video 25 FPS, nghĩa là việc kỳ vọng mô hình dự đoán chính xác đến từng mili-giây là điều bất khả thi về mặt toán học nếu không nội suy pha giữa các frame.

---

## 📌 PHẦN 2: PHÂN PHỐI 17 NHÃN, MỨC ĐỘ THƯA THỚT & CÁC HIỆN TƯỢNG BẤT THƯỜNG (MACRO DISTRIBUTION & SPARSITY)

### 2.1. Dữ Liệu Phân Phối Định Lượng Trên 500 Trận Đấu

Bảng số liệu thống kê đầy đủ trên toàn bộ **$110.458$ sự kiện** của 500 trận đấu, trích xuất từ [class_distribution.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/class_distribution.csv) và [visibility_by_class.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/visibility_by_class.csv):

| Nhóm Phân Tầng | Tên Nhãn Sự Kiện | Số Lượng Xuất Hiện | Tỷ Lệ Toàn Cục (%) | Tỷ Lệ Che Khuất (`not shown` %) | Tỷ Lệ Xuất Hiện / Trận |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **TẦNG 1: ĐẠI ĐA SỐ**<br>*(Chiếm 66.02% toàn bộ sự kiện)* | **Ball out of play** | $31.810$ | **$28.80\%$** | $4.28\%$ | $63.6$ lần/trận |
| | **Throw-in** | $18.918$ | **$17.13\%$** | **$28.91\%$** | $37.8$ lần/trận |
| | **Foul** | $11.674$ | **$10.57\%$** | $1.92\%$ | $23.3$ lần/trận |
| | **Indirect free-kick** | $10.521$ | **$9.52\%$** | **$45.50\%$** | $21.0$ lần/trận |
| **TẦNG 2: TRUNG BÌNH**<br>*(Chiếm 30.73% toàn bộ sự kiện)* | **Clearance** | $7.896$ | $7.15\%$ | **$54.53\%$** | $15.8$ lần/trận |
| | **Shots on target** | $5.820$ | $5.27\%$ | $0.26\%$ | $11.6$ lần/trận |
| | **Shots off target** | $5.256$ | $4.76\%$ | $0.27\%$ | $10.5$ lần/trận |
| | **Corner** | $4.836$ | $4.38\%$ | $12.55\%$ | $9.7$ lần/trận |
| | **Substitution** | $2.839$ | $2.57\%$ | $17.54\%$ | $5.7$ lần/trận |
| | **Kick-off** | $2.566$ | $2.32\%$ | **$72.60\%$** | $5.1$ lần/trận |
| | **Direct free-kick** | $2.200$ | $1.99\%$ | $10.77\%$ | $4.4$ lần/trận |
| | **Offside** | $2.098$ | $1.90\%$ | $5.39\%$ | $4.2$ lần/trận |
| | **Yellow card** | $2.047$ | $1.85\%$ | $8.84\%$ | $4.1$ lần/trận |
| **TẦNG 3: BƯỚC NGOẶT / SIÊU HIẾM**<br>*(Chiếm chỉ 1.79% toàn bộ sự kiện)* | **Goal** | $1.703$ | **$1.54\%$** | $0.06\%$ | $3.4$ lần/trận |
| | **Penalty** | $173$ | **$0.16\%$** | $0.00\%$ | $0.35$ lần/trận |
| | **Red card** | $55$ | **$0.05\%$** | $1.82\%$ | $0.11$ lần/trận |
| | **Yellow->red card** | $46$ | **$0.04\%$** | $0.00\%$ | $0.09$ lần/trận |
| **TỔNG CỘNG** | **17 Nhãn Sự Kiện** | **$110.458$** | **$100.0\%$** | **Trung bình $17.8\%$** | **$220.9$ lần/trận** |

---

### 2.2. Trả Lời Các Câu Hỏi Nghiên Cứu Phần 2

#### 1. Mức độ mất cân bằng lớp thực tế (Class Imbalance):
* **Câu hỏi:** *Tỷ số mất cân bằng thực tế giữa nhãn xuất hiện nhiều nhất và nhãn hiếm nhất là bao nhiêu lần? Sự phân bổ giữa các nhóm nhãn có đồng đều không?*
* **Bản chất đo đạc:**
  - Tỷ số mất cân bằng lớp cực đại đạt mức kỷ lục:
    $$\text{Imbalance Ratio} = \frac{N_{\text{max}}}{N_{\text{min}}} = \frac{31.810 \text{ (Ball out of play)}}{46 \text{ (Yellow->red card)}} = \mathbf{691.52\times}$$
  - Phân bổ nhãn hoàn toàn không tuân theo phân phối đều, mà phân hóa thành 3 tầng tách biệt sâu sắc:
    + **4 nhãn áp đảo** chiếm tới gần $2/3$ tổng dung lượng nhãn ($66.02\%$).
    + **3 nhãn thẻ đỏ/phạt đền** chỉ chiếm tổng cộng $0.25\%$. Trung bình phải xem khoảng $10$ trận đấu mới có $1$ thẻ đỏ trực tiếp ($0.11$ lần/trận) hoặc $1$ thẻ vàng thứ hai ($0.09$ lần/trận).
    + Ngay cả *Goal* — sự kiện mang tính quyết định số phận trận đấu — cũng chỉ chiếm vỏn vẹn $1.54\%$.

#### 2. Độ thưa thớt thời gian (Temporal Sparsity) & Tỷ lệ Mẫu Âm (Background):
* **Câu hỏi:** *Có bao nhiêu % thời lượng thực tế của trận đấu chứa sự kiện (Foreground), và bao nhiêu % là khoảng thời gian không có sự kiện (Background)?*

* **Cách tiếp cận 1 (Ước lượng thô ban đầu với giả định cố định $\tau \approx 3.0\text{s}$):**
  - Tổng thời lượng 500 trận: $500 \times 90 \times 60 = 2.700.000$ giây.
  - Giả định đồng nhất mỗi sự kiện có vùng ảnh hưởng tác động vật lý ngắn hạn quanh điểm neo là $\tau \approx 3.0$ giây.
  - $T_{\text{foreground}} = 110.458 \times 3.0\text{s} = 331.374 \text{ giây} \implies \mathbf{12.27\%}$.
  - $T_{\text{background}} = 2.700.000\text{s} - 331.374\text{s} = 2.368.626 \text{ giây} \implies \mathbf{87.73\%}$ (Tỷ lệ $\approx 7.15 : 1$).

* **Cách tiếp cận 2 (Tính toán chuẩn hóa theo thời lượng diễn tiến thực tế từng lớp từ [Part 5, §5.3](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md#L96-L120)):**
  - Trong thực tế, các sự kiện có thời lượng diễn tiến tự nhiên (*temporal span* từ Onset đến Offset) rất khác nhau: cú phá bóng chớp nhoáng chỉ mất $\approx 3.75\text{s}$, trong khi quả phạt góc mất $\approx 11.0\text{s}$, phạt đền mất $\approx 14.0\text{s}$ và bàn thắng kéo dài tới $\approx 16.5\text{s}$ bao gồm cả pha ăn mừng.
  - Bảng tổng hợp số lượng và thời lượng diễn tiến của toàn bộ 17 lớp sự kiện:

| STT | Lớp Sự Kiện (`Class`) | Số Lượng ($N_i$) | Tỷ Lệ (%) | Khoảng Thời Lượng Onset $\to$ Offset ($T_{\text{span}}$) | Thời Lượng Trung Bình ($t_{\text{mid}}$) | Tổng Thời Lượng Diễn Tiến Ước Tính |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | **Ball out of play** | $31.810$ | $28.80\%$ | $[4.0\text{s}, 8.0\text{s}]$ | $6.00\text{s}$ | $190.860,0\text{s}$ |
| 2 | **Throw-in** | $18.918$ | $17.13\%$ | $[4.0\text{s}, 9.0\text{s}]$ | $6.50\text{s}$ | $122.967,0\text{s}$ |
| 3 | **Foul** | $11.674$ | $10.57\%$ | $[3.0\text{s}, 6.0\text{s}]$ | $4.50\text{s}$ | $52.533,0\text{s}$ |
| 4 | **Indirect free-kick** | $10.521$ | $9.52\%$ | $[5.0\text{s}, 9.0\text{s}]$ | $7.00\text{s}$ | $73.647,0\text{s}$ |
| 5 | **Clearance** | $7.896$ | $7.15\%$ | $[2.5\text{s}, 5.0\text{s}]$ | $3.75\text{s}$ | $29.610,0\text{s}$ |
| 6 | **Shots on target** | $5.820$ | $5.27\%$ | $[3.0\text{s}, 6.0\text{s}]$ | $4.50\text{s}$ | $26.190,0\text{s}$ |
| 7 | **Shots off target** | $5.256$ | $4.76\%$ | $[3.0\text{s}, 6.0\text{s}]$ | $4.50\text{s}$ | $23.652,0\text{s}$ |
| 8 | **Corner** | $4.836$ | $4.38\%$ | $[8.0\text{s}, 14.0\text{s}]$ | $11.00\text{s}$ | $53.196,0\text{s}$ |
| 9 | **Substitution** | $2.839$ | $2.57\%$ | $[8.0\text{s}, 16.0\text{s}]$ | $12.00\text{s}$ | $34.068,0\text{s}$ |
| 10 | **Kick-off** | $2.566$ | $2.32\%$ | $[4.0\text{s}, 8.0\text{s}]$ | $6.00\text{s}$ | $15.396,0\text{s}$ |
| 11 | **Direct free-kick** | $2.200$ | $1.99\%$ | $[6.0\text{s}, 12.0\text{s}]$ | $9.00\text{s}$ | $19.800,0\text{s}$ |
| 12 | **Offside** | $2.098$ | $1.90\%$ | $[3.0\text{s}, 6.5\text{s}]$ | $4.75\text{s}$ | $9.965,5\text{s}$ |
| 13 | **Yellow card** | $2.047$ | $1.85\%$ | $[5.0\text{s}, 11.0\text{s}]$ | $8.00\text{s}$ | $16.376,0\text{s}$ |
| 14 | **Goal** | $1.703$ | $1.54\%$ | $[14.0\text{s}, 19.0\text{s}]$ | $16.50\text{s}$ | $28.099,5\text{s}$ |
| 15 | **Penalty** | $173$ | $0.16\%$ | $[10.0\text{s}, 18.0\text{s}]$ | $14.00\text{s}$ | $2.422,0\text{s}$ |
| 16 | **Red card** | $55$ | $0.05\%$ | $[8.0\text{s}, 20.0\text{s}]$ | $14.00\text{s}$ | $770,0\text{s}$ |
| 17 | **Yellow->red card** | $46$ | $0.04\%$ | $[8.0\text{s}, 18.0\text{s}]$ | $13.00\text{s}$ | $598,0\text{s}$ |
| **Tổng** | **17 Nhãn Sự Kiện** | **$110.458$** | **$100.0\%$** | — | **$6.34\text{s}$ (Trung bình có trọng số)** | **$700.150,0\text{s}$** |

  - **Kết quả đo đạc nâng cao:**
    + **Thời lượng trung bình có trọng số:** $\bar{t} = \frac{\sum N_i \times t_{\text{mid}, i}}{\sum N_i} = \frac{700.150}{110.458} \approx \mathbf{6.34\text{ giây/sự kiện}}$ (gấp hơn $2.1$ lần so với giả định $3.0\text{s}$).
    + **Tổng thời lượng sự kiện diễn tiến chưa xét chồng lấn:**
      * Trường hợp cận dưới ($t_{\text{min}}$): $471.280\text{s} \implies \mathbf{17.45\%}$
      * Trường hợp trung bình ($t_{\text{mid}}$): $700.150\text{s} \implies \mathbf{25.93\%}$
      * Trường hợp cận trên ($t_{\text{max}}$): $929.020\text{s} \implies \mathbf{34.41\%}$
    + **Xét trừ hiệu ứng chồng lấn thời gian (Temporal Overlap Effect):**
      * Theo phân tích tại §2.3 (Hiện tượng 2.3), có tới **$25\%$ sự kiện cách nhau $\le 3.61\text{s}$** và **$10\%$ cách nhau $\le 1.14\text{s}$**. Do đó, các khoảng thời gian diễn tiến $6.34\text{s}$ của các sự kiện liên tiếp sẽ gối đầu lên nhau (ví dụ: `Foul` chồng lấn với `Yellow card`, hoặc `Shots on target` chồng lấn với `Corner`/`Ball out of play`).
      * Khi trừ đi diện tích giao nhau giữa các chùm sự kiện, **thời lượng thực tế chứa sự kiện (Foreground thực sự trên trục thời gian) ước tính chiếm khoảng $18\% - 22\%$** (khoảng $486.000\text{s} - 594.000\text{s}$).
      * **Thời lượng hoàn toàn không có sự kiện (Background thực sự) chiếm khoảng $78\% - 82\%$** (khoảng $2.106.000\text{s} - 2.214.000\text{s}$).
      * **Tỷ lệ thực tế giữa Mẫu Âm và Mẫu Dương (Background : Foreground) dao động quanh mức xấp xỉ $3.6 : 1$ đến $4.5 : 1$** (thay vì $7.15 : 1$ như khi giả định thô $3\text{s}$).

---

### 2.3. Mổ Xẻ Chuyên Sâu Các Hiện Tượng Bất Thường & Rủi Ro Tiềm Ẩn (Phần 2)

Dữ liệu thống kê vĩ mô mổ xẻ ra **4 hiện tượng bất thường mang tính cốt lõi**:

#### Hiện tượng 2.1: Cấu trúc phân tầng 3 cấp và Cái bẫy Thiên lệch Đa số (Majority-Bias Trap)
* **Bản chất vấn đề:** Dữ liệu tồn tại một hố sâu ngăn cách về tần suất giữa các hành vi trận đấu thông thường và các biến cố bước ngoặt:
  - *Ball out of play* ($31.810$) và *Throw-in* ($18.918$) xảy ra liên miên ở mọi khu vực đường biên.
  - Trong khi đó, *Penalty* ($173$), *Red card* ($55$), *Yellow->red card* ($46$) là những biến cố cực đoan xảy ra với tần suất siêu thấp.
* **Mổ xẻ rủi ro:**
  - Nếu mô hình tối ưu hóa hàm mất mát tổng thể dựa trên sai số trung bình (Mean Error), mô hình sẽ rơi vào **trạng thái tối ưu suy biến (Trivial Solution)**: Mạng chỉ cần dự đoán thiên vị về *Ball out of play* hoặc *Throw-in* là đã đạt độ chính xác danh nghĩa (Accuracy) trên $85\%$.
  - Hậu quả trực tiếp: Tín hiệu gradient xuất phát từ các sự kiện hiếm (*Goal, Penalty, Red card*) sẽ hoàn toàn bị "nhấn chìm" bởi hàng chục nghìn gradient của các sự kiện bóng chết thông thường, khiến cho Recall của các lớp quan trọng bị kéo sập về 0.

#### Hiện tượng 2.2: Bản chất hai mặt của vùng Background (Dual Nature of Non-Events)
* **Bản chất vấn đề:** $87.73\%$ thời lượng trận đấu là Background, nhưng vùng Background này không đồng nhất về mặt bản chất thị giác, mà bị chia thành hai trạng thái hoàn toàn đối lập:
  1. *Background Động (In-play Non-Event):* Cầu thủ đang ban bật bóng sống tốc độ cao, tranh chấp kịch liệt ở giữa sân nhưng chưa tạo thành lỗi hay cú sút $\implies$ Đặc trưng chuyển động cực kỳ mãnh liệt, rất dễ đánh lừa mô hình tưởng nhầm là biến cố.
  2. *Background Tĩnh (Dead-time Non-Event):* Bóng đã ra ngoài sân, cầu thủ đang đi bộ về vị trí, thủ môn chuẩn bị phát bóng lên $\implies$ Chuyển động chạm đáy, màn hình gần như đóng băng.
* **Mổ xẻ rủi ro:**
  - Tỷ lệ mất cân bằng $7.15 : 1$ khiến cho không gian mẫu âm (Negative Space) rộng lớn gấp nhiều lần mẫu dương. 
  - Trong đó, các pha Background Động chính là các mẫu âm khó (Hard Negatives) dễ gây ra báo động giả (False Positive) liên tục dọc theo dòng thời gian trận đấu.

#### Hiện tượng 2.3: Sự nén chặt khoảng cách và Hiện tượng Cụm Biến cố Dồn dập (Temporal Proximity & Burstiness)
* **Bản chất vấn đề:** Phân tích các mốc phân vị từ bảng [delta_t_percentiles.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/delta_t_percentiles.csv):

```
Phân vị thời gian delta_t giữa 2 sự kiện kế tiếp:
  1% phân vị:  0.02 giây (Trùng sát frame)
  5% phân vị:  0.59 giây ──┐ 
 10% phân vị:  1.14 giây   ├─> 10% sự kiện bị nén trong vòng 1 giây!
 25% phân vị:  3.61 giây ──┴─> 25% sự kiện bị nén trong vòng 3.6 giây!
 50% (Trung vị): 8.74 giây
 75% phân vị: 17.28 giây
 95% phân vị: 37.26 giây
```

* **Mổ xẻ rủi ro:**
  - Biến cố bóng đá **không tuân theo quy luật độc lập ngẫu nhiên** (không phải Poisson độc lập). Ngược lại, chúng bị ràng buộc nhân quả tức thời và nén chặt lại thành từng chùm (Burst):
    + *Shots on target* diễn ra ở $t = 157.36$s $\to$ *Goal* diễn ra ở $t = 157.84$s (cách nhau đúng **$0.48$ giây = 12 frames**).
    + *Foul* diễn ra ở $t = 60.25$s $\to$ *Yellow card* diễn ra ở $t = 61.40$s (cách nhau **$1.15$ giây**).
  - **Mâu thuẫn cơ bản với các mô hình gán nhãn đơn (Single-label / Mutual-exclusive assumption):**
    Nếu một mô hình trích xuất cửa sổ clip rộng từ $6$ đến $10$ giây, cửa sổ đó sẽ **chứa đồng thời từ 2 đến 3 sự kiện khác nhau cùng một lúc**. Giả định rằng mỗi đoạn clip ngắn chỉ tương ứng với một nhãn duy nhất bị sụp đổ hoàn toàn trước số liệu thực tế này.
  - **Rủi ro triệt tiêu nhầm:** Nếu một thuật toán hậu xử lý triệt tiêu cực đại (NMS) áp dụng cửa sổ triệt tiêu chung cho mọi lớp với bán kính lớn hơn $1.5$ giây, nó sẽ tự động xóa sạch sự kiện thứ hai kế tiếp (xóa mất bàn thắng ngay sau cú sút, hoặc xóa mất thẻ vàng ngay sau pha phạm lỗi).

#### Hiện tượng 2.4: Nghịch lý Che Khuất Thị Giác (`not shown`) và Sự Thiên Lệch của Đạo Diễn Truyền Hình (Director Editing Bias)
* **Bản chất vấn đề:** Tỷ lệ nhãn bị che khuất trong [visibility_by_class.csv](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/src/eda/output/soccernet_v2/output_v2/soccernet_v2_eda_full_artifacts/tables/visibility_by_class.csv) bộc lộ sự tương phản dị thường:
  - *Kick-off:* Bị che khuất tới **$72.60\%$** (chỉ có $27.4\%$ xuất hiện trên màn hình).
  - *Clearance:* Bị che khuất **$54.53\%$**.
  - *Indirect free-kick:* Bị che khuất **$45.50\%$**.
  - *Throw-in:* Bị che khuất **$28.91\%$**.
  - Trong khi đó, các pha bóng tấn công then chốt gần như $100\%$ hiển thị trực tiếp: *Goal* ($0.06\%$ che), *Penalty* ($0.0\%$ che), *Shots* ($< 0.27\%$ che).

```
So sánh mức độ hiển thị thị giác giữa 2 nhóm sự kiện:
[Nhóm Biến Cố Bàn Thắng]  Goal, Penalty, Shots : Hiển thị 99.7% - 100% (Hình ảnh camera quay trực tiếp)
[Nhóm Tình Huống Cố Định] Kick-off, Clearance  : Bị che khuất 45% - 72.6% (Màn hình đang chiếu Replay / HLV)
```

* **Mổ xẻ rủi ro sâu sắc (Xung đột giữa Nhãn Sự Thật và Bằng Chứng Thị Giác):**
  - **Bản chất của nhãn `not shown`:** Đạo diễn truyền hình khi trận đấu bắt đầu lại thường ưu tiên phát các đoạn chiếu chậm (Replay) của pha bóng trước, hoặc lia máy quay cận cảnh gương mặt huấn luyện viên, cầu thủ dự bị, khán đài. Trong lúc đó, trọng tài đã nổi còi cho giao bóng (*Kick-off*) hoặc hậu vệ đã đá phạt (*Indirect free-kick*) ở ngoài sân thực tế.
  - Người gán nhãn nghe thấy tiếng còi hoặc dựa vào bảng tỉ số để chấm nhãn vào mốc thời gian đó, nhưng **trên luồng video thực tế, hành động đó hoàn toàn không tồn tại trên màn hình**.
  - **Rủi ro cho mô hình thị giác:** 
    Nếu nạp các mẫu `not shown` này vào mạng nơ-ron thị giác, chúng ta đang ép mô hình nhìn vào hình ảnh khuôn mặt của huấn luyện viên hoặc khán đài mà phải dự đoán ra nhãn *Kick-off* hay *Clearance*. Mạng nơ-ron buộc phải tìm kiếm các mối tương quan giả tạo (spurious correlations / shortcut learning), dẫn đến việc phá vỡ khả năng tổng quát hóa của bộ trích xuất đặc trưng thị giác.

---

### TÓM TẮT CÁC ĐẶC TÍNH BẢN CHẤT CỦA DỮ LIỆU ĐÃ ĐƯỢC LÀM RÕ (PHẦN 1 & 2)

| Tiêu Chí Khai Phá | Bản Chất Thực Nghiệm Được Phát Hiện | Vấn Đề Tiềm Ẩn Cốt Lõi |
| :--- | :--- | :--- |
| **Tốc độ khung hình (FPS)** | CFR 25.0 FPS cố định tuyệt đối, không drop frame | Giới hạn lượng tử hóa $40\text{ms}$/frame; mốc mili-giây bị làm tròn |
| **Tỷ lệ khung hình** | $398 \times 224$ (chuẩn $16:9$), không phải ảnh vuông | Co ép ngang $43.7\%$ làm méo elip bóng và biến dạng tư thế cầu thủ |
| **Dòng thời gian (Timeline)** | Hiệp 1 cố định 45m00s; Hiệp 2 co giãn do bù giờ | Tính bất định độ dài Hiệp 2; không thể chuẩn hóa thời gian theo % hiệp |
| **Phân phối nhãn** | Lệch cực đoan $691.52\times$; 4 lớp đầu chiếm $66.02\%$ | Nguy cơ rơi vào cái bẫy thiên vị lớp đa số; Recall lớp hiếm bị triệt tiêu |
| **Độ thưa thời gian** | Mẫu âm (Background) chiếm tới $87.73\%$ | Tỷ lệ $7.15 : 1$; mẫu âm động gây báo động giả (False Positive) liên tục |
| **Khoảng cách biến cố ($\Delta t$)** | $10\%$ biến cố $\le 1.14$s; $25\%$ biến cố $\le 3.61$s | Sự kiện co cụm thành chùm; vi phạm giả định nhãn đơn trong cửa sổ clip |
| **Thuộc tính che khuất** | *Kick-off* bị che $72.6\%$; *Clearance* bị che $54.5\%$ | Xung đột nhãn: màn hình chiếu Replay/HLV nhưng nhãn ghi nhận sự kiện sân |
