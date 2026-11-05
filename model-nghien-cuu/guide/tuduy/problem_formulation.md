# Cẩm Nang Tư Duy: Hình Thành Bài Toán (Problem Formulation)
## Bản Chất, Cấu Trúc Và Phương Pháp Định Hình Bài Toán Nghiên Cứu & Kỹ Thuật

> **Luận điểm cốt lõi:**  
> Giải quyết một vấn đề không bắt đầu từ việc tìm kiếm câu trả lời. Nó bắt đầu từ việc **quyết định chính xác ta đang giải bài toán nào**.  
> Một giải pháp có thể hoàn hảo về mặt kỹ thuật nhưng vẫn hoàn toàn thất bại nếu nó giải quyết sai bài toán thực tế.

---

## 📌 PHẦN 1: BA TẦNG TƯ DUY (PROBLEM → PROBLEM FORMULATION → SOLUTION)

Trong nghiên cứu khoa học cũng như phát triển công nghệ, sai lầm phổ biến nhất là **nhảy thẳng từ Câu hỏi sang Giải pháp** mà bỏ qua bước tư duy trung gian quan trọng nhất.

```mermaid
flowchart TD
    T1["<b>TẦNG 1 — PROBLEM (VẤN ĐỀ BAN ĐẦU)</b><br/>Ta đang đối mặt với hiện tượng gì?<br/><i>Ví dụ: Dự đoán giá bất động sản từ dữ liệu có sẵn.</i>"]
    
    Bridge["<b>BƯỚC TRUNG GIAN BẮT BUỘC</b><br/>(Lựa chọn lăng kính & mô hình hóa toán học)"]
    
    T2["<b>TẦNG 2 — PROBLEM FORMULATION (HÌNH THÀNH BÀI TOÁN)</b><br/>Ta biểu diễn và trừu tượng hóa vấn đề này như thế nào?<br/><i>Ví dụ: Dữ liệu mẫu nhỏ, đầu ra liên tục, quan hệ biến số giả định gần tuyến tính.</i>"]
    
    Map["<b>ÁNH XẠ SANG PHƯƠNG PHÁP KHẢ THI</b><br/>(Đối chiếu đặc tính bài toán với không gian thuật toán)"]
    
    T3["<b>TẦNG 3 — SOLUTION (GIẢI PHÁP & THỰC THI)</b><br/>Chọn công cụ, thuật toán và triển khai cụ thể.<br/><i>Ví dụ: Huấn luyện Ridge Regression với kiểm định chéo K-Fold.</i>"]

    T1 --> Bridge --> T2 --> Map --> T3

    classDef stage fill:#EBF5FB,stroke:#2980B9,stroke-width:2px,color:#1B4F72;
    classDef mid fill:#FEF9E7,stroke:#F39C12,stroke-width:1px,color:#7D6608;
    class T1,T2,T3 stage;
    class Bridge,Map mid;
```

### 1.1. Điểm mấu chốt: Câu hỏi chưa đủ để xác định giải pháp
Cùng một câu hỏi khởi đầu, nhưng nếu cách ta hiểu dữ liệu, ràng buộc và bản chất quan hệ giữa các biến khác nhau, không gian giải pháp sẽ hoàn toàn rẽ sang những nhánh khác nhau:
* *Cách hiểu A (Hồi quy tham số):* Coi quan hệ là tuyến tính có nhiễu Gaussian $\to$ Dùng OLS / Ridge / Lasso.
* *Cách hiểu B (Học cấu trúc phi tuyến phức tạp):* Coi sự tương tác giữa vị trí địa lý và tiện ích là phi tuyến sâu $\to$ Dùng Gradient Boosted Trees (XGBoost/LightGBM) hoặc Deep Neural Networks.
* *Cách hiểu C (Bài toán đồ thị không gian):* Coi giá nhà phụ thuộc vào mạng lưới liên kết vùng $\to$ Dùng Graph Neural Network (GNN).

### 1.2. Phân biệt 3 hoạt động trong bước trung gian

| Hoạt Động | Bản Chất Thao Tác | Đầu Ra Cụ Thể |
| :--- | :--- | :--- |
| **A. Problem Analysis (Phân tích vấn đề)** | Điều tra thực tế khách quan: Dữ liệu có gì, thiếu gì, hiện tượng vật lý ra sao, ràng buộc tài nguyên là gì. | Báo cáo phân tích định lượng (như báo cáo EDA), danh mục thuộc tính dữ liệu và các rủi ro đã nhận diện. |
| **B. Problem Formulation (Hình thành bài toán)** | Chuyển đổi các phát hiện thực tế thành **các giả định, cấu trúc toán học và định dạng bài toán chuẩn mực**. | Nói chung là 1 cái bước chuyển giao trước khi có được giải pháp cụ thể, giống như quá trình tư duy phát hiện các cách giải quyết nhu cầu ở mức độ trừu tượng trước khi đến mức độ cụ thể (method selection) |
| **C. Method Selection (Lựa chọn phương pháp)** | Đối chiếu các đặc tính đã được formulate với kho tàng thuật toán và mô hình hiện có để chọn ra ứng viên tối ưu. | Kiến trúc mô hình cụ thể (Backbone, Head, Scheduler, Pipeline component). |

---

## 📌 PHẦN 2: BẢN CHẤT CỦA PROBLEM FORMULATION

### 2.1. Định nghĩa chuẩn xác
> **Problem Formulation (Hình thành bài toán)** là quá trình chuyển đổi một tình huống, nhu cầu hoặc quan sát ban đầu thành một **biểu diễn có cấu trúc đủ rõ ràng** để ta có thể suy luận logic, thiết lập không gian giải pháp khả thi và xác định căn cứ khoa học thế nào là một lời giải tốt.

Quá trình này mang 4 đặc tính cốt lõi:
1. **Chuyển đổi (Transformation):** Không bê nguyên si câu hỏi cảm tính hay mơ hồ lúc ban đầu vào việc code hay chọn mô hình.
2. **Biểu diễn (Representation):** Xây dựng một góc nhìn có hệ thống, phân tách rõ biến phụ thuộc, biến độc lập và các chiều không - thời gian.
3. **Suy luận (Deduction):** Tạo ra tiền đề vững chắc để suy ra những giải pháp nào khả dĩ và loại bỏ sớm các phương án bất khả thi.
4. **Đánh giá (Evaluation Benchmark):** Thiết lập thước đo định lượng khách quan để phân định giải pháp nào tối ưu hơn.

### 2.2. Ba câu hỏi nền tảng phải trả lời
Trước khi bắt tay vào xây dựng bất kỳ mô hình hay thuật toán nào, phải trả lời tường minh 3 câu hỏi:
1. **What is really happening?** *(Thực tế dữ liệu/hiện tượng đang vận hành như thế nào? Đâu là sự thật khách quan và đâu chỉ là phỏng đoán cảm tính?)*
2. **What are we truly trying to achieve?** *(Mục tiêu cốt lõi cần thay đổi hay đạt được là gì? Trạng thái mong muốn đo đạc bằng chỉ số nào?)*
3. **What makes a solution appropriate?** *(Những điều kiện thực tế nào xác định một giải pháp là phù hợp? Ràng buộc về độ trễ, bộ nhớ, kích thước dữ liệu, hay độ bền vững?)*

---

## 📌 PHẦN 3: CẤU TRÚC 6 THÀNH PHẦN CỐT LÕI CỦA PROBLEM FORMULATION

Một bản định hình bài toán thực dụng và hiệu quả tập trung vào **6 thành phần cốt lõi** sau:

```
┌────────────────────────────────────────────────────────────────────────┐
│             KHUNG CẤU TRÚC PROBLEM FORMULATION (6 THÀNH PHẦN)          │
├──────────────────────────┬─────────────────────────────────────────────┤
│ 01. Goal (Mục tiêu)      │ Ta muốn đạt trạng thái nào? Thành công là gì? │
│ 02. Current State        │ Đã biết gì? Bằng chứng nào đang có?         │
│ 03. Assumptions (Giả định)│ Tạm coi điều gì là đúng để tiếp tục suy luận? │
│ 04. Constraints (Ràng buộc)│ Điều gì giới hạn các phương án lựa chọn?   │
│ 05. Success Criteria     │ Thước đo so sánh giải pháp? Có đánh đổi gì? │
│ 06. Decision Space       │ Quyết định nào khả thi? Còn thiếu thông tin gì?│
└──────────────────────────┴─────────────────────────────────────────────┘
```

1. **01. Goal — Mục tiêu:** Ta muốn đạt được trạng thái nào? Thành công trông như thế nào?
2. **02. Current State — Trạng thái hiện tại:** Điều gì đã biết chắc chắn? Điều gì chỉ là phỏng đoán? Bằng chứng thực tế nào đang có?
3. **03. Assumptions — Các giả định:** Ta đang tạm coi điều gì là đúng để có thể tiếp tục suy luận? *(Cảnh giác: Giả định sai sẽ làm sụp đổ toàn bộ giải pháp)*.
4. **04. Constraints — Các ràng buộc:** Điều gì giới hạn những phương án có thể lựa chọn? (Thời gian thực, tài nguyên tính toán, bộ nhớ, dữ liệu...).
5. **05. Success Criteria — Tiêu chí thành công:** Ta dùng thước đo nào để so sánh các giải pháp? Có những đánh đổi nào (Trade-offs)?
6. **06. Decision Space — Không gian quyết định:** Những loại quyết định/phương án nào có thể giải quyết bài toán? Còn thiếu thông tin gì để lựa chọn?

> [!NOTE]
> Sáu thành phần này không phải checklist cứng nhắc phải điền đầy đủ trong mọi tình huống. Với một bài toán đơn giản, bạn có thể định hình trong vài phút. Với một dự án nghiên cứu lớn, mỗi thành phần có thể cần cả tuần điều tra thực nghiệm.  
> Điều quan trọng là chúng giúp ta nhìn vấn đề đa chiều thay vì bị khóa chặt vào giải pháp đầu tiên xuất hiện trong đầu.

---

## 📌 PHẦN 4: LỰA CHỌN CÁCH NHÌN THẾ GIỚI (FRAMING & REPRESENTATION)

Thực tế khách quan vốn hỗn loạn và không mang sẵn nhãn bài toán. **Cách ta chọn mô hình hóa bài toán chính là việc ta quyết định nhìn hiện tượng qua lăng kính nào.**

### 4.1. Ví dụ điển hình: Cùng một hiện tượng, nhiều cách định hình bài toán

> **Tình huống thực tế:** Khán giả phản hồi *"Hệ thống bình luận AI nói chậm hơn tình huống bóng trên TV"*.

* **Cách nhìn A (Bài toán Tối ưu hóa Thuật toán & Tốc độ):**  
  * *Định hình:* Độ trễ suy luận của LLM Decoder quá lớn ($> 500$ms).  
  * *Giải pháp:* Lượng tử hóa mô hình sang INT8/FP8, chuyển sang mô hình tham số nhỏ hơn ($60$M params thay vì $7$B).
* **Cách nhìn B (Bài toán Điều phối Dòng Thời Gian - Scheduling):**  
  * *Định hình:* Kiến trúc chạy tuần tự gây tích lũy độ trễ; cần thiết lập bộ đệm video đi trước (Buffer 300s) và cơ chế Two-Pass Anchor.  
  * *Giải pháp:* Tái cấu trúc pipeline luồng song song, neo mốc câu trước khi TV chiếu tới.
* **Cách nhìn C (Bài toán Động Học Ngôn Ngữ & Ngân Sách Token):**  
  * *Định hình:* Câu bình luận được sinh quá dài so với khoảng trống thời gian khả dụng ($\Delta t_{\text{available}}$), TTS đọc không kịp trước khi pha bóng mới ập đến.  
  * *Giải pháp:* Áp đặt cơ chế ép cứng budget độ dài $N_{\text{max\_tokens}} = \lfloor \Delta t \times 2.3 \rfloor$.

Mỗi cách nhìn không triệt tiêu nhau mà giải quyết một góc độ thực tế. Khả năng chọn đúng lăng kính chi phối $80\%$ thành bại của hệ thống.

### 4.2. Bốn câu hỏi tự vấn phản biện (Self-Reflective Questions)
* *Ta đang tiếp cận bài toán ở tầng bản chất nguyên nhân hay chỉ đang xử lý biểu hiện bề mặt?*
* *Cách biểu diễn toán học hiện tại đang làm nổi bật yếu tố nào và đang làm mờ/bỏ qua khía cạnh nào?*
* *Có cách biểu diễn nào khác giúp bài toán đơn giản hóa hơn về mặt tính toán mà không mất đi tính toàn vẹn?*
* *Nếu giải pháp kỹ thuật hoạt động hoàn hảo $100\%$ theo đúng metric đặt ra, bài toán thực tế đã thực sự được giải quyết chưa?*

---

## 📌 PHẦN 5: TÍNH LẶP PHẢN HỒI HAI CHIỀU (NON-LINEAR ITERATIVE LOOP)

Problem Formulation không phải là một đường ống cứng nhắc một chiều (Waterfalls). Trong thực tế nghiên cứu khoa học, nó là một chu trình lặp tiến hóa liên tục:

```mermaid
flowchart TD
    Obs["<b>1. TÌNH HUỐNG / DỮ LIỆU THỰC TẾ</b><br/>(Quan sát hiện tượng, video, nhãn thô)"]
    
    Formulate["<b>2. HÌNH THÀNH BÀI TOÁN (PROBLEM FORMULATION)</b><br/>(Xác định giả định, biến số, cấu trúc không-thời gian)"]
    
    Propose["<b>3. ĐỀ XUẤT PHƯƠNG ÁN & MÔ HÌNH</b><br/>(Lựa chọn kiến trúc, hàm mất mát, pipeline)"]
    
    Experiment["<b>4. THỰC NGHIỆM / ĐO ĐẠC ĐỊNH LƯỢNG</b><br/>(Huấn luyện, phân tích lỗi, kiểm chứng sai số)"]
    
    Check{"<b>5. KẾT QUẢ CÓ ĐÁP ỨNG<br/>MỤC TIÊU CỐT LÕI?</b>"}
    
    Accept["<b>CHẤP NHẬN & HOÀN THIỆN</b><br/>(Đóng gói giải pháp, chuyển giao)"]
    
    Revise["<b>QUAY LẠI ĐIỀU CHỈNH FORMULATION:</b><br/>• Kiểm tra lại các giả định ngầm định sai lầm<br/>• Thay đổi biểu diễn bài toán / hàm mất mát<br/>• Tái cấu trúc lại không gian giả thuyết"]

    Obs --> Formulate
    Formulate --> Propose
    Propose --> Experiment
    Experiment --> Check
    Check -- "CÓ" --> Accept
    Check -- "KHÔNG (Phát hiện nghẽn)" --> Revise
    Revise ==> Formulate

    classDef normal fill:#EBF5FB,stroke:#2980B9,stroke-width:2px,color:#1B4F72;
    classDef test fill:#FEF9E7,stroke:#F39C12,stroke-width:2px,color:#7D6608;
    classDef decision fill:#FDEDEC,stroke:#E74C3C,stroke-width:2px,color:#78281F;
    classDef ok fill:#EAFAF1,stroke:#27AE60,stroke-width:2px,color:#145A32;
    class Obs,Formulate,Propose normal;
    class Experiment test;
    class Check,Revise decision;
    class Accept ok;
```

Khi một mô hình thử nghiệm thất bại (ví dụ: mAP sụt giảm nghiêm trọng, loss không hội tụ):
* **Phản xạ của người non nớt:** Vội vã đổi sang mô hình to hơn, thêm layer, tinh chỉnh siêu tham số (Hyperparameter tuning) mù quáng.
* **Phản xạ của nhà nghiên cứu có phương pháp:** Quay lại kiểm tra **cách định hình bài toán ban đầu**:
  * Liệu ta có đang giả định nhầm bài toán là single-label trong khi dữ liệu thực tế co cụm đa nhãn?
  * Liệu hàm loss có đang trừng phạt oan mô hình vì dùng nhãn cứng trên dữ liệu có jitter tự nhiên?
  * Liệu ta có đang bắt mô hình thị giác học các mẫu bị che khuất (`not shown`) mà pixel không hề có thông tin?

---

## 📌 PHẦN 6: BÀI HỌC VẬN DỤNG VÀO DỰ ÁN SOCCERCOMMENTATOR

Việc thấu hiểu tư duy Problem Formulation soi sáng trực tiếp các giai đoạn của dự án chúng ta:

### 1. Bài học thất bại của Baseline cũ (`overview/pipeline/pipeline.md`)
* **Nguyên nhân cốt lõi:** Baseline cũ nhảy thẳng sang giải pháp kỹ thuật phức tạp (YOLOv8-nano + ByteTrack + OCR đọc số áo + Ghép nối hình học + Scheduler đa tầng) trước khi làm Problem Formulation thấu đáo.
* **Sai lầm về giả định:** Tạm coi rằng "ở video truyền hình góc rộng 224p/720p, máy tính có thể đọc được số áo cầu thủ và tracklet mượt mà". Thực tế EDA chứng minh: bóng chỉ 12px, cầu thủ quay lưng, góc máy xa, số áo nhòe mờ $\to$ toàn bộ chuỗi mắt xích phía sau bị sụp đổ dây chuyền.

### 2. Sự thành công của bài báo E2E-Spot (`2207.10213v1.md`)
* Tác giả không chạy theo các head mô hình cực kỳ phức tạp (như MS-TCN, ASFormer, GCN). 
* Thay vào đó, họ **định hình lại bài toán (Re-formulate)**:
  * Không dùng Two-phase trích xuất feature gián tiếp từ Kinetics $\to$ Formulate thành **End-to-End Dense Per-Frame Prediction** trên clip dài.
  * Giữ mạng cực nhẹ (RegNet-Y 200MF + GSM + 1-layer Bi-GRU) để gánh toàn bộ dữ liệu thị giác cục bộ trực tiếp từ pixel.

### 3. Ý nghĩa tối thượng của chuỗi 7 Báo Cáo EDA vừa hoàn thành
* Chuỗi 7 phần phân tích dữ liệu chuyên sâu (đo đạc kích thước bóng, nền cỏ $>62\%$, phân vị $\Delta t$, độ rung điểm neo, thuộc tính `not shown`) **chính là bước Problem Analysis nền tảng**.
* Nhờ có bằng chứng thực nghiệm vững chắc này, chúng ta hiện đã có đầy đủ cơ sở khoa học để **định hình lại bài toán (Problem Formulation)** một cách chuẩn xác, thanh thoát và khả thi nhất cho dự án SoccerCommentator!

---

## 📌 PHẦN 7: BÀI HỌC TỰ VẤN PHƯƠNG PHÁP LUẬN — BỐN CẠM BẪY TƯ DUY KHI ĐỊNH HÌNH BÀI TOÁN THỰC TẾ

> **Lời tự vấn phương pháp luận:**  
> Trong quá trình xây dựng Problem Formulation cho SoccerCommentator, dù định hướng giải quyết ban đầu có vẻ hợp lý và bám sát số liệu EDA, chúng ta vẫn mắc phải những sai lầm nghiêm trọng về mặt nhận thức luận. Việc ghi chép lại các cạm bẫy này là bắt buộc để duy trì kỷ luật tư duy cho toàn bộ dự án.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                    BỐN CẠM BẪY TƯ DUY TRONG PROBLEM FORMULATION                        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  1. Đánh tráo Tầng 2 sang Tầng 3 (Premature Concretization / Architectural Pre-emption)│
│  2. Bỏ quên Đơn vị quan sát cơ bản (Observation Granularity Blindness)                │
│  3. Tách rời nhân tạo Không gian và Thời gian (Spatiotemporal Decoupling)             │
│  4. Tư duy phản xạ chắp vá từng điểm (Point-to-Point Reactive Patchwork)               │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 7.1. Cạm bẫy 1: Đánh tráo Tầng 2 sang Tầng 3 (Premature Concretization)
* **Bản chất sai lầm:** Thay vì định nghĩa **Nhu cầu thông tin trừu tượng (Information Requirement)** hoặc xác lập **Không gian bất định cần giải tỏa (Uncertainty Space)**, người phân tích lại vội vàng "chốt hạ" một cơ chế kiến trúc cụ thể (Architectural Mechanism).
* **Ví dụ thực tế:** 
  * *Vấn đề:* Thông tin để phân biệt cú sút thành bàn hay sút ra ngoài chỉ lộ diện ở tương lai $\Delta t \in [1.5\text{s}, 3.0\text{s}]$.
  * *Sai lầm (Tầng 3):* Vội kết luận ngay: *"Hệ thống phải thiết kế mô hình 2 pha: Pha 1 bắt xung động dứt điểm, Pha 2 đệm thời gian lùi lại 2 giây rồi chốt nhãn"*.
  * *Lỗ hổng:* Ta chưa biết kiến trúc backbone sẽ là gì. Nếu mô hình sử dụng 3D-CNN, Temporal Transformer hoặc bidirectional TCN, bản thân vector đặc trưng tại frame hiện tại **tự nó đã có Receptive Field hai chiều gom cả quá khứ và tương lai**! Việc vẽ ra một bộ đệm 2 pha bên ngoài là thừa thãi và áp đặt giả định ngầm định sai lệch.
* **Nguyên tắc chuẩn hóa:** Problem Formulation chỉ được phép phát biểu: *"Bài toán đòi hỏi trường tiếp nhận thông tin (Receptive Field / Context Horizon) tối thiểu phải bao trùm được khoảng trễ nhân quả $\Delta t_{\text{causal}}$"*. Còn việc trường tiếp nhận đó được hiện thực hóa ở tầng Feature Aggregation, tầng Sequence Modeling hay tầng Post-Processing Decision là **quyết định mở của bước Method Selection**.

### 7.2. Cạm bẫy 2: Bỏ quên Đơn vị quan sát cơ bản (Observation Granularity Blindness)
* **Bản chất sai lầm:** Lấy số liệu thống kê vĩ mô toàn cục (Macro-level) để áp đặt cho bản chất vi mô của mẫu dữ liệu (Micro-level), trong khi chưa làm rõ **cấu trúc hạt cơ bản (Fundamental Granularity)** của đầu vào và đầu ra.
* **Ví dụ thực tế:**
  * *Hiện tượng:* EDA chỉ ra $25\%$ sự kiện cách nhau $\le 3.6\text{s}$ và $1\%$ trùng mốc thời gian trên toàn bộ 500 trận.
  * *Sai lầm:* Vội vã kết luận ngay: *"Phải biểu diễn bài toán dưới dạng Dense Per-Frame Binary Multi-label"*.
  * *Lỗ hổng:* 
    1. Dự án thực tế là **Finetuning trên một tập dữ liệu chọn lọc (subset)**, không phải train-from-scratch trên 500 trận. Phân phối cục bộ hoàn toàn có thể thay đổi.
    2. Chưa trả lời câu hỏi trừu tượng nền tảng: Thực thể ánh xạ của bài toán là gì?
       - Là ánh xạ từng frame đơn lẻ: $I_t \mapsto y_t \in [0, 1]^C$ (Dense Per-Frame)?
       - Hay là ánh xạ một cửa sổ thời gian clip: $V_{[t-W, t+W]} \mapsto \{(t_k, c_k)\}$ (Temporal Action Detection / Clip Proposal)?
       - Hay là một quá trình điểm liên tục (Temporal Point Process)?
* **Nguyên tắc chuẩn hóa:** Luôn định nghĩa rõ cặp thực thể ánh xạ trừu tượng $(\mathcal{X}, \mathcal{Y})$ và phân tích ưu - nhược điểm của các dạng biểu diễn dữ liệu khả dĩ trước khi chọn phương pháp.

### 7.3. Cạm bẫy 3: Tách rời nhân tạo Không gian và Thời gian (Spatiotemporal Decoupling)
* **Bản chất sai lầm:** Phân chia bài toán thành các vấn đề thị giác (Không gian) và vấn đề động học (Thời gian) một cách máy móc, làm mất đi tính chỉnh thể nguyên khối của hiện tượng vật lý.
* **Ví dụ thực tế:**
  * Tách việc "lọc nhiễu nền cỏ $>62\%$" thành một bài toán xử lý thị giác riêng, tách "động học sút bóng" thành bài toán temporal riêng, và tách "ranh giới 16m50" thành bài toán không gian riêng.
  * *Lỗ hổng:* Trong bóng đá, **Không gian quy định ngữ nghĩa, còn Thời gian quy định kết quả**:
    $$\text{Semantic Label} = \mathcal{M}\Big(\text{Kinetic Action}(t) \;\otimes\; \text{Spatial Landmark}(x, y)\Big)$$
    Cùng một hành động chuỗi ngã: nằm trong vạch 16m50 là `Penalty`, ngoài vạch là `Foul`. Cùng một cú sút bóng tĩnh: đặt trên vạch 5m50 là `Goal-kick`, cách đó 1 mét là `Free-kick`.
* **Nguyên tắc chuẩn hóa:** Mọi vấn đề biểu diễn thị giác đều phải được nhìn nhận dưới dạng **Spatiotemporal Coupling**. Nền cỏ không chỉ là "nhiễu màu xanh", mà là **hệ quy chiếu không gian chứa các mốc chiến thuật bất biến (Semantic Landmarks)** để định vị hành vi.

### 7.4. Cạm bẫy 4: Tư duy phản xạ chắp vá từng điểm (Point-to-Point Reactive Patchwork)
* **Bản chất sai lầm:** Thấy một số liệu hoặc một cạm bẫy EDA là lập tức "phản xạ" nghĩ ra một giải pháp kỹ thuật cục bộ để chữa cháy. Khi ráp các giải pháp này lại, chúng thiếu tính nhất quán và đá nhau.
* **Nguyên tắc chuẩn hóa:** Cần thiết lập **Không gian Trạng thái Thống nhất (Unified State Representation)**. Mọi vấn đề và giải pháp trừu tượng phải được kiểm chứng qua **3 Tiêu Chí Vàng**:
  1. **Sự rõ ràng giữa các giải pháp (Clarity of Solution Space):** Phân định rạch ròi các trường phái (Paradigms), làm rõ đâu là giả định, đâu là biến tự do (degrees of freedom), không nhập nhằng giữa mục tiêu toán học và thư viện/công cụ lập trình.
  2. **Sự liên kết giữa các giải pháp (Interconnectedness of Solutions):** Giải pháp cho vấn đề A phải hỗ trợ và không được vi phạm ràng buộc của vấn đề B (Ma trận tương hỗ và xung đột hai chiều).
  3. **Tư duy bản chất đối với từng vấn đề (Principled Thinking per Issue):** Truy vấn đến tận cùng nguyên lý vật lý, toán học và lý thuyết thông tin, không giải quyết hời hợt ở phần ngọn.

---

## 📌 PHẦN 8: QUY TRÌNH 6 BƯỚC THỰC THI NGHIÊN CỨU PROBLEM FORMULATION TRONG THỰC TẾ (THE 6-STEP EXECUTION WORKFLOW)

Từ thực tiễn nghiên cứu hai module phức tạp của SoccerCommentator ([Event Extractor](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/event_extractor_problem_formulation.md) và [Commentary Generation](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/problem_formulation/commentary_generation_problem_formulation.md)), quy trình định hình bài toán được chuẩn hóa thành **chuỗi 6 bước thực thi tuần tự và có kiểm soát phản hồi**:

```mermaid
flowchart TD
    S1["<b>BƯỚC 1: KHAI PHÁ SỰ THẬT KHÁCH QUAN (FACT DISTILLATION)</b><br/>• Đo đạc định lượng thực nghiệm (EDA 7 phần)<br/>• Bóc tách nghịch lý & nhập nhằng bản chất (Ambiguity Analysis)<br/>• Xác định các điểm kỳ dị (Jitter, Blindness, Imbalance)"]
    
    S2["<b>BƯỚC 2: TOÁN HỌC HÓA MỤC TIÊU, GIẢ ĐỊNH & RÀNG BUỘC</b><br/>• Định nghĩa cặp thực thể ánh xạ (X ↦ Y)<br/>• Tường minh hóa Giả định tiên quyết (Assumptions)<br/>• Phân loại Ràng buộc Cứng vs Mềm (Hardware, Delay, Hallucination)"]
    
    S3["<b>BƯỚC 3: MÔ HÌNH HÓA MẠNG LƯỚI GIAO THOA VÀ XUNG ĐỘT</b><br/>• Lập sơ đồ đồ thị quan hệ nhân quả (Interconnectedness Web)<br/>• Lập ma trận tương tác chéo giữa các vấn đề (Cross-Impact Mechanisms)<br/>• Nhận diện nút thắt cổ chai hệ thống (System Bottlenecks)"]
    
    S4["<b>BƯỚC 4: MỔ XẺ TỪNG VẤN ĐỀ THEO CẤU TRÚC 4 BƯỚC BẢN CHẤT</b><br/>• 1. Hiện tượng thực tế & Bằng chứng thực nghiệm<br/>• 2. Tư duy bản chất (First-Principles Physics / Math / Info Theory)<br/>• 3. Không gian giải pháp trừu tượng (So sánh ≥ 2-3 Paradigms)<br/>• 4. Ranh giới chuyển giao sang Method Selection"]
    
    S5["<b>BƯỚC 5: ĐỐI CHIẾU MA TRẬN TÁC ĐỘNG TƯƠNG HỖ GIỮA CÁC GIẢI PHÁP</b><br/>• Bảng đánh giá hai chiều: Hỗ trợ (Synergy) vs Xung đột mới (Tension)<br/>• Đảm bảo giải pháp A không phá vỡ điều kiện hoạt động của giải pháp B"]
    
    S6["<b>BƯỚC 6: ĐÓNG GÓI BẢN ĐỒ TƯ DUY & HỢP ĐỒNG GIAO DIỆN (CONTRACT)</b><br/>• Thiết lập ASCII/Mermaid Blueprint tổng kết toàn diện module<br/>• Định nghĩa Interface Contract chuẩn xác giữa đầu vào và đầu ra<br/>• Xác lập tiêu chí thành công kiểm chứng được (Falsifiable Criteria)"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6

    classDef step fill:#EBF5FB,stroke:#2980B9,stroke-width:2px,color:#1B4F72;
    class S1,S2,S3,S4,S5,S6 step;
```

### Chi tiết các bước thực hiện:

#### Bước 1: Khai phá sự thật khách quan (Fact Distillation)
* **Mục tiêu:** Tách biệt tuyệt đối giữa *những gì ta biết chắc chắn từ dữ liệu* với *những gì ta tưởng tượng / phỏng đoán*.
* **Hành động cụ thể:**
  * Thu thập dữ liệu thực tế, đo đạc phân phối xác suất, phân vị thời gian ($\Delta t$), tỷ lệ mất cân bằng nhãn ($N_{\max} / N_{\min}$).
  * Bóc tách các trường hợp nhập nhằng (Ambiguity): Khi nào hai sự kiện khác nhau có cùng biểu hiện thị giác? Khi nào cùng một hành vi nhưng khác vị trí lại đổi nhãn?
  * Ghi lại chính xác số liệu định lượng (ví dụ: nền cỏ chiếm $>62\%$, bóng $<0.04\%$, $25\%$ sự kiện cách nhau $\le 3.6\text{s}$, $17.81\%$ sự kiện là `not shown`).

#### Bước 2: Toán học hóa Mục tiêu, Giả định và Ràng buộc
* **Mục tiêu:** Xác lập không gian bài toán trên ngôn ngữ toán học hình thức.
* **Hành động cụ thể:**
  * **Định nghĩa đầu vào $\mathcal{X}$ và đầu ra $\mathcal{Y}$:** Xác định rõ kiểu dữ liệu, chiều không gian, trục thời gian, và các thuộc tính bổ trợ (ví dụ: $\mathcal{E} = \{(t_k, c_k, s_k, \text{zone}_k, \text{vis}_k)\}$).
  * **Tường minh hóa Giả định (Assumptions):** Nêu rõ những điều kiện ngoại vi mà hệ thống tạm coi là đúng (ví dụ: *Vùng đệm 5 phút*, *Event Extractor cung cấp nhãn tin cậy*). Cảnh báo rõ: nếu giả định này sụp đổ, hệ quả là gì.
  * **Phân loại Ràng buộc (Constraints):** Đâu là ràng buộc cứng không được vi phạm (ví dụ: *Zero Hallucination*, *Throughput $\ge 25$ FPS*, *Ngân sách thời lượng phát âm*), đâu là ràng buộc mềm có thể đánh đổi.

#### Bước 3: Mô hình hóa Mạng lưới Giao thoa và Xung đột Dây chuyền
* **Mục tiêu:** Chấm dứt tư duy nhìn vấn đề đơn lẻ, cục bộ.
* **Hành động cụ thể:**
  * Gom các vấn đề thành các cụm (Không gian, Thời gian, Động học, Đạo diễn, Âm học).
  * Vẽ đồ thị nhân quả Mermaid mô tả sự tương tác: Hiện tượng A kết hợp với Hiện tượng B sẽ kích hoạt Nguy cơ C như thế nào.
  * Lập bảng ma trận cơ chế tác động chéo giữa các vấn đề: Ghi rõ cơ chế kích hoạt và hậu quả thực tế đối với hệ thống.

#### Bước 4: Mổ xẻ từng Vấn đề Cốt lõi theo Cấu trúc 4 Bước Chuẩn mực
* **Mục tiêu:** Truy nguyên đến tận cùng bản chất khoa học và mở ra không gian giải pháp đa trường phái.
* Mỗi vấn đề bắt buộc phải tuân theo cấu trúc 4 bước (xem chi tiết ở [Phần 10](#-phần-10-khung-cấu-trúc-4-bước-để-mổ-xẻ-từng-vấn-đề-trừu-tượng-the-4-step-issue-anatomy)).

#### Bước 5: Đối chiếu Ma trận Tác động Tương hỗ giữa các Giải pháp
* **Mục tiêu:** Đảm bảo tính chỉnh thể và thống nhất của toàn bộ hệ thống giải pháp (Hóa giải Cạm bẫy 4).
* **Hành động cụ thể:**
  * Đặt câu hỏi phản biện: *Nếu áp dụng giải pháp S1 (ví dụ: Dung hợp cụm sự kiện), nó sẽ giúp gì cho giải pháp S2 (Ngân sách thời gian), và nó đặt ra thách thức/ràng buộc gì mới cho giải pháp S3 (Kiểm soát ảo giác)?*
  * Lập bảng đối chiếu hai chiều: **Cột Synergy (Tác động tích cực)** và **Cột Tension / Constraint (Áp lực mới sinh ra)**.

#### Bước 6: Đóng gói Bản đồ Tư duy & Hợp đồng Giao diện (Interface Contract)
* **Mục tiêu:** Tạo điểm tựa vững chắc để chuyển giao trơn tru sang bước **Method Selection**.
* **Hành động cụ thể:**
  * Vẽ khung ASCII Blueprint tổng kết toàn diện module (Mục tiêu, Giả định, Ràng buộc, Hệ thống trụ cột, Tiêu chí thành công).
  * Viết rõ Hợp đồng giao diện (Interface Contract): Module này nhận những trường dữ liệu nào từ module trước, và bàn giao những trường dữ liệu nào cho module tiếp theo.

---

## 📌 PHẦN 9: CẤU TRÚC CHUẨN MỰC CỦA MỘT TÀI LIỆU PROBLEM FORMULATION (STANDARD DOCUMENT TEMPLATE)

Một tài liệu Problem Formulation đạt chuẩn khoa học và kỹ thuật chuyên nghiệp luôn bao gồm **7 phần bắt buộc** sau:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│               CẤU TRÚC CHUẨN 7 PHẦN CỦA TÀI LIỆU PROBLEM FORMULATION                   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 1: MỤC TIÊU CỦA MODULE (GOAL)                                                   │
│          • Phát biểu mục tiêu kinh doanh / hệ thống                                    │
│          • Phạm vi chức năng (In-scope vs Out-of-scope)                                │
│          • Biểu diễn toán học hình thức: Ánh xạ X ↦ Y                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 2: TRẠNG THÁI HIỆN TẠI — CÁC SỰ THẬT ĐÃ BIẾT (CURRENT STATE)                     │
│          • Bảng tổng hợp các sự thật khách quan rút ra từ Problem Analysis / EDA       │
│          • Trích dẫn bằng chứng thực nghiệm cụ thể (đo đạc, đồ thị, phân vị)          │
│          • Hệ quả tất yếu đối với bài toán thiết kế                                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 3: CÁC GIẢ ĐỊNH THEN CHỐT (ASSUMPTIONS)                                         │
│          • Danh mục giả định môi trường (Vùng đệm, phần cứng, luồng dữ liệu)           │
│          • Giả định về độ tin cậy của module thượng nguồn (Upstream dependency)         │
│          • Hệ quả và rủi ro nếu giả định bị phá vỡ                                    │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 4: CÁC RÀNG BUỘC KỸ THUẬT (CONSTRAINTS)                                          │
│          • Ràng buộc tài nguyên tính toán (GPU, VRAM, Throughput FPS)                 │
│          • Ràng buộc thời gian thực và độ trễ (Latency, Speaking Budget)               │
│          • Ràng buộc ngữ nghĩa và an toàn (Zero Hallucination, Multi-label)            │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 5: TIÊU CHÍ THÀNH CÔNG VÀ CÁC ĐÁNH ĐỔI (SUCCESS CRITERIA & TRADE-OFFS)          │
│          • Bảng chỉ số định lượng khách quan (mAP, BLEU/CIDEr, Real-time Factor)      │
│          • Phân tích các cặp đánh đổi nội tại (Precision vs Recall, Delay vs Detail)   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 6: KHÔNG GIAN QUYẾT ĐỊNH — CÁC VẤN ĐỀ TRỪU TƯỢNG CỐT LÕI (DECISION SPACE)        │
│          • 6.0: Mạng lưới giao thoa và ma trận cơ chế tác động chéo                   │
│          • 6.1: Danh mục các vấn đề bản chất mổ xẻ theo cấu trúc 4 bước               │
│          • 6.2: Ma trận liên kết hữu cơ & tác động tương hỗ giữa các giải pháp        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHẦN 7: TỔNG KẾT — BẢN ĐỒ TƯ DUY & HỢP ĐỒNG GIAO DIỆN (SYNTHESIS & BLUEPRINT)         │
│          • Bản đồ ASCII Blueprint toàn cục                                            │
│          • Hợp đồng giao tiếp giữa các module (Interface Contract)                     │
│          • Lời tuyên ngôn chuyển giao sang Method Selection                            │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📌 PHẦN 10: KHUNG CẤU TRÚC 4 BƯỚC ĐỂ MỔ XẺ TỪNG VẤN ĐỀ TRỪU TƯỢNG (THE 4-STEP ISSUE ANATOMY)

Trọng tâm giá trị của một bản Problem Formulation nằm ở **Mục 6.1 (Danh mục các vấn đề bản chất)**. Mọi vấn đề trừu tượng ($FE_1 \to FE_8$ hoặc $FG_1 \to FG_8$) đều **bắt buộc phải được trình bày theo cấu trúc 4 bước nghiêm ngặt**:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        CẤU TRÚC 4 BƯỚC MỔ XẺ MỘT VẤN ĐỀ BẢN CHẤT                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  1. Hiện tượng thực tế & Bằng chứng thực nghiệm (Empirical Grounding)                  │
│  2. Tư duy bản chất (First-Principles Analysis — Physics / Math / Info Theory)         │
│  3. Không gian giải pháp trừu tượng (Abstract Solution Paradigms — So sánh ≥ 2-3 hướng)│
│  4. Ranh giới chuyển giao sang Method Selection (Handoff Boundary & Criteria)          │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### Bước 1: Hiện tượng thực tế & Bằng chứng thực nghiệm (Empirical Grounding)
* **Câu hỏi cốt lõi:** *Hiện tượng này được đo đạc như thế nào trong thực tế? Số liệu nào chứng minh nó tồn tại khách quan?*
* **Yêu cầu:** Không được mô tả cảm tính (như "dữ liệu bị lệch" hay "bóng bay nhanh"). Phải trích xuất số liệu định lượng từ EDA:
  * *Ví dụ:* [Part 6 EDA](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part6_spot_anchor_and_jitter_analysis.md) chỉ ra hàm phạt Dirac cứng phạt loss tăng vọt $>3.9$ khi dự đoán lệch chỉ $1$ frame ($40\text{ms}$).
  * *Ví dụ:* [Part 5 EDA](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/overview/data/eda/soccernet_v2/result/part5_temporal_extent_and_motion_analysis.md) chứng minh $25\%$ sự kiện cách nhau $\le 3.61\text{s}$, trong khi tốc độ nói chuẩn chỉ là $2.5$ từ/giây.

### Bước 2: Tư duy bản chất (First-Principles Analysis)
* **Câu hỏi cốt lõi:** *Tại sao hiện tượng này xảy ra ở tầng quy luật tự nhiên, toán học, vật lý, lý thuyết thông tin hoặc tâm lý nhận thức?*
* **Yêu cầu:** Bóc tách căn nguyên gốc rễ, không dừng lại ở triệu chứng bề mặt:
  * *Góc nhìn Vật lý/Động học:* Chuyển động cơ thể của cầu thủ khi vung chân tại $t_0$ là đồng nhất giữa cú sút thành bàn và sút ra ngoài; thông tin phân định chỉ lộ diện ở quỹ đạo bóng tương lai.
  * *Góc nhìn Lý thuyết thông tin (Information Theory):* Tại $t_0$, entropi của nhãn dứt điểm là cực đại; dữ liệu pixel cục bộ không chứa đủ lượng tin để suy luận.
  * *Góc nhìn Nhận thức học & Âm học:* Luồng âm thanh phát thanh là chuỗi thời gian liên tục đơn hướng, không thể thu hồi hay tua nhanh; độ dài câu bình luận là nghiệm của bài toán tối ưu có ràng buộc bất đẳng thức cứng.

### Bước 3: Không gian giải pháp trừu tượng (Abstract Solution Paradigms)
* **Câu hỏi cốt lõi:** *Có những trường phái tư duy (Paradigms) nào khả dĩ để giải quyết nhu cầu thông tin này?*
* **Quy tắc bắt buộc:** **Luôn đưa ra ít nhất 2 đến 3 Paradigms đối chiếu rõ ràng**. Mỗi Paradigm phải được nêu rõ:
  * *Cơ chế hoạt động trừu tượng (Mechanism)*.
  * *Ưu điểm vượt trội (Advantages)*.
  * *Thách thức và nguy cơ thất bại (Trade-offs / Failure modes)*.
* **Quy tắc cấm kỵ:** Tuyệt đối không nêu tên thư viện cụ thể (như `PyTorch`, `HuggingFace`, `vLLM`) hay thuật ngữ code cụ thể (`for loop`, `redis queue`). Chỉ được mô tả ở tầng nguyên lý và cấu trúc dữ liệu toán học.
* *Bảng so sánh mẫu:*

| Vấn đề | Paradigm A | Paradigm B | Paradigm C |
| :--- | :--- | :--- | :--- |
| **Đơn vị ánh xạ (FE1)** | *Dense Per-Frame ($I_t \mapsto \mathbf{p}_t$)*: Độ phân giải cao, nhưng đối mặt tỷ lệ Background áp đảo. | *Temporal Window ($V_{[t-W, t+W]} \mapsto \{\text{events}\}$)*: Giàu ngữ cảnh clip, nhưng gặp bài toán ranh giới cắt đôi hành động. | *Temporal Point Process (Query-based)*: Tối ưu trực tiếp tuple, không cần NMS, nhưng huấn luyện phức tạp. |
| **Kiểm soát ảo giác (FG6)** | *Symbolic Slot-Filling*: An toàn tuyệt đối ($0\%$ hallucination), nhưng nguy cơ lặp lại ngữ điệu. | *Constrained Neural Decoding*: Câu văn tự nhiên, đa dạng, nhưng đòi hỏi khóa chặt mặt nạ từ vựng (Vocabulary Masking). | *Retrieval-Augmented Paraphrasing*: Lấy câu bình luận thực tế tương đồng rồi thế slot, cân bằng giữa sinh động và an toàn. |

### Bước 4: Ranh giới chuyển giao sang Method Selection (Handoff Boundary)
* **Câu hỏi cốt lõi:** *Problem Formulation cần khóa lại những ràng buộc/tiêu chuẩn nào, và để mở những quyền tự do nào cho bước Method Selection?*
* **Yêu cầu:** Phát biểu rõ điều kiện nghiệm (Acceptance Criteria):
  * *Ví dụ cho FE3:* *"Problem Formulation chỉ yêu cầu Temporal Horizon tối thiểu phải bao trùm $[t_0, t_0 + \Delta t_{\text{causal}}]$ ($1.5 - 3.0\text{s}$); việc trường tiếp nhận này được hiện thực hóa ở tầng Feature Aggregation, Sequence Modeling hay Post-processing là quyền tự do của Method Selection"*.
  * *Ví dụ cho FG3:* *"Problem Formulation xác lập tỷ lệ vi phạm Speaking Budget $\le 1\%$; bước Method Selection có quyền chọn nén từ vựng ở tầng văn bản hoặc co giãn tốc độ ở tầng TTS"*.

---

## 📌 PHẦN 11: BẢNG TIÊU CHÍ THẨM ĐỊNH CHẤT LƯỢNG PROBLEM FORMULATION (QUALITY EVALUATION RUBRIC)

Để đánh giá một bản Problem Formulation có đạt chuẩn hay không, hãy sử dụng **Bảng thang đo 5 chiều (Rubric 5 Dimensions)** sau:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             BẢNG THẨM ĐỊNH CHẤT LƯỢNG PROBLEM FORMULATION (RUBRIC 5 TIÊU CHÍ)          │
├──────────────────────────────┬─────────────────────────────┬───────────────────────────┤
│ Tiêu chí thẩm định           │ Dấu hiệu BẤT ĐẠT (Non-pass) │ Dấu hiệu ĐẠT CHUẨN (Pass) │
├──────────────────────────────┼─────────────────────────────┼───────────────────────────┤
│ 1. Tách bạch Tầng 2 vs       │ Vội vã chốt thư viện, tên   │ Định nghĩa nhu cầu thông  │
│    Tầng 3 (Agnosticism)      │ mô hình, số lượng layer     │ tin, trường tiếp nhận, cấu│
│                              │ hoặc cơ chế pipeline cụ thể.│ trúc ánh xạ trừu tượng.   │
├──────────────────────────────┼─────────────────────────────┼───────────────────────────┤
│ 2. Độ sâu First-Principles   │ Chỉ mô tả lại triệu chứng   │ Truy nguyên đến bản chất  │
│    (Theoretical Depth)       │ bề mặt; giải thích cảm tính │ vật lý, toán học, lý      │
│                              │ không có cơ sở khoa học.    │ thuyết tin và nhận thức.  │
├──────────────────────────────┼─────────────────────────────┼───────────────────────────┤
│ 3. Tính rõ ràng & tương phản │ Chỉ đưa ra 1 giải pháp duy  │ Phân định rạch ròi ≥ 2-3  │
│    giữa các giải pháp        │ nhất (áp đặt); không phân   │ Paradigms đối trọng kèm ưu│
│                              │ tích ưu nhược điểm.         │ nhược và điều kiện chọn.  │
├──────────────────────────────┼─────────────────────────────┼───────────────────────────┤
│ 4. Tính liên kết hữu cơ      │ Các vấn đề và giải pháp     │ Có đồ thị giao thoa và ma │
│    & Quản trị đánh đổi       │ tách rời như các ốc đảo;    │ trận đối chiếu tác động   │
│                              │ giải pháp A đá vỡ giải pháp B│ chéo hai chiều (Synergy vs│
│                              │                             │ Tension).                 │
├──────────────────────────────┼─────────────────────────────┼───────────────────────────┤
│ 5. Hợp đồng giao diện &      │ Tiêu chí mơ hồ ("chính xác  │ Có công thức ánh xạ X ↦ Y │
│    Tính khả kiểm             │ cao", "tự nhiên"); không rõ │ chuẩn xác; có ngưỡng định │
│                              │ dữ liệu bàn giao module sau.│ lượng kiểm chứng được.    │
└──────────────────────────────┴─────────────────────────────┴───────────────────────────┘
```

### Checklist tự kiểm tra nhanh trước khi xuất xưởng tài liệu:
- [ ] **Toán học hóa:** Cặp thực thể $(\mathcal{X}, \mathcal{Y})$ đã được định nghĩa bằng ký hiệu toán học hình thức chưa?
- [ ] **Bằng chứng thực nghiệm:** Mỗi vấn đề nêu ra có dẫn chứng số liệu định lượng từ EDA/Ambiguity không?
- [ ] **Độc lập kiến trúc:** Có từ ngữ nào đang "cầm đèn chạy trước ô tô" áp đặt mô hình cụ thể mà chưa qua bước Method Selection không?
- [ ] **Quy tắc $\ge 2$ Paradigms:** Mỗi vấn đề trừu tượng có đưa ra ít nhất 2 phương án đối trọng nhau để lựa chọn không?
- [ ] **Phân tích tác động chéo:** Khi một giải pháp được chọn, ta đã dự liệu nó gây áp lực gì lên các thành phần khác trong hệ thống chưa?
- [ ] **Hợp đồng giao diện:** Module tiếp theo (Downstream Module) có biết chính xác nó sẽ nhận những trường dữ liệu nào không?


