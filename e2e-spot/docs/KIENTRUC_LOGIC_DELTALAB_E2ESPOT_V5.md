# 🏛️ TÀI LIỆU THIẾT KẾ KIẾN TRÚC & LUỒNG LOGIC HỆ THỐNG V5
# DELTALAB + E2E-SPOT DENSE VIDEO CAPTIONING (TWO-STAGE FROM SCRATCH)
## (HỆ THỐNG ĐỘC LẬP TỰ CHỦ, KHÔNG SỬ DỤNG CHECKPOINT BAIDU, KHÔNG DISTILLATION)

---

## I. BẢNG ĐỐI CHIẾU THỰC CHỨNG: CÁC NGUYÊN NHÂN LÀM V4 SỤP ĐỔ VS. GIẢI PHÁP LOGIC V5

> **Ghi chú nguyên tắc khoa học**: Bảng đối chiếu dưới đây chỉ ghi nhận chính xác 4 vấn đề kỹ thuật đã thực sự xảy ra trong mã nguồn, nhật ký thực thi và kết quả thực nghiệm của hệ thống v4 (`04_DeLTA_E2ESpot_Clean_Architecture`). Các đề xuất thảo luận ngoài lề (như chèn nhãn hành động vào prompt, chưng cất tri thức Baidu, hay bộ lọc SE) không tồn tại trong v4 nên không được đưa vào bảng này.

| STT | Vấn đề cốt lõi khiến v4 sụp đổ | Bản chất cơ chế & Dẫn chứng thực nghiệm trên v4 | Hậu quả hệ thống trên v4 | Giải pháp logic triệt để trong v5 | Cơ sở lý thuyết & Khoa học đối soát |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Hiện tượng F1 NMS bất động từ 0.25 đến 0.55 & Bùng nổ báo động giả** | • **Bản chất xác suất**: Focal Loss ($\gamma=2.0$) phân cực mạng rất gắt, đẩy xác suất nền sát 0 và đẩy mọi dao động nghi ngờ vọt lên $>0.58$. Trong dải $[0.25, 0.55]$ không tồn tại bất kỳ đỉnh cực đại địa phương nào (chân không xác suất). Ngưỡng $thresh$ trong dải này hoàn toàn mất tác dụng lọc, bộ NMS thực chất chỉ tìm cực trị hình học thuần túy.<br>• **Lệch pha chỉ số**: Quét NMS bằng tổng xác suất có hành động ($1 - p_0 > 0.60$), nhưng từng lớp cụ thể lại bất định ($p_c \approx 0.35 - 0.45$).<br>• **Nhiễu gợn sóng**: Mạng chưa pre-train vững tạo ra vô số gợn sóng cục bộ, mỗi đỉnh cách nhau 30s đều bị thu nạp.<br>• **Tập đối chiếu sai lệch**: Đánh giá trên toàn bộ 101 annotations thô của `Labels-caption.json` (chứa hơn 50 pha bóng chết, còi hết hiệp). | • Bùng nổ **152 sự kiện/trận** (gấp 3.8 lần thực tế ~40 pha bóng).<br>• Precision rơi xuống mức thấp **45.07%**.<br>• Hơn một nửa số sự kiện chuyển sang Captioning là các vùng video không có pha bóng thể thao. | • **Làm mịn thời gian trước NMS (Temporal Gaussian Smoothing)**: Triệt tiêu các dao động vi mô và gợn sóng cục bộ của mạng.<br>• **NMS theo độ tin cậy lớp thực (Class-Confidence NMS)**: Định vị đỉnh dựa trên phân phối xác suất của chính lớp hành động cụ thể $p_{class} = \max_{c \in \{1..17\}} p_c$, loại bỏ sự lệch pha của $1 - p_0$.<br>• **Chuẩn hóa tập Ground Truth đối chiếu**: Đánh giá Spotting thuần túy trên 17 sự kiện thể thao chính quy, loại bỏ 100% bóng chết.<br>• **Tối ưu hóa ngưỡng tự nhiên qua đường cong Precision-Recall**: Điểm cắt $\tau^*$ được chọn tại điểm cân bằng cực đại F1 trên đường cong PR thực tế của tập Validation (không áp đặt bất kỳ ràng buộc cứng chủ quan nào). | Lý thuyết xử lý tín hiệu cực trị địa phương (Peak Detection Theory), Phân tích hàm mất mát Focal Loss (Lin et al.), và Chuẩn đánh giá SoccerNet-v2 Action Spotting. |
| **2** | **Dữ liệu huấn luyện Captioning bị ô nhiễm bởi các câu bóng chết rỗng nhãn** | File `Labels-caption.json` chứa 101 mốc thời gian/trận nhưng có tới hơn 50 mốc không phải hành động thể thao mà là bình luận ngoài lề: tiếng còi kết thúc hiệp, trọng tài giải thích luật, cầu thủ chấn thương, tạm dừng trận (`label: ""`). v4 đưa toàn bộ 101 mẫu này vào huấn luyện GPT-2. | Phân phối văn bản bị pha loãng bởi các câu mô tả bóng chết. Không gian ngôn ngữ bị mất liên kết với các chuyển động vật lý cụ thể, khiến mô hình không học được cách gắn các đặc trưng động học sân cỏ với từ vựng chuyên môn. | **Thanh lọc dữ liệu huấn luyện Captioning**: Thiết lập bộ lọc tiên quyết: chỉ thu nhận các đoạn video tương ứng với sự kiện nằm trong danh mục 17 hành động bóng đá chính quy. Loại bỏ hoàn toàn 100% các câu mô tả bóng chết rỗng nhãn, bảo đảm mỗi mẫu huấn luyện đều là một pha bóng thể thao thực thụ. | Cấu trúc phân loại dữ liệu chuẩn của tác giả DeLTA Lab (`SoccerNetCaptions`, dataset.py line 44) và Nguyên lý chất lượng dữ liệu trong Video Captioning. |
| **3** | **Đứt gãy quy trình Two-Stage Pre-training (Ghép thô khối thị giác chưa học vào LLM)** | v4 khởi tạo ngẫu nhiên khối Adapter ($736 \to 768$) và Q-Former (8 Query Tokens) rồi đấu nối trực tiếp vào GPT-2, sau đó chỉ huấn luyện tác vụ Captioning. Visual Encoder chưa từng trải qua giai đoạn học trích xuất hành động thể thao. | Khối visual encoder ban đầu chỉ phát ra các vector nhiễu vô nghĩa. GPT-2 nhanh chóng tìm đường tắt tối ưu bằng cách ghi nhớ các mẫu câu phổ biến trong văn bản (Text-Only Overfitting) sau ngay Epoch 1 và phớt lờ hoàn toàn các visual prefix tokens. | **Khôi phục quy trình Two-Stage Pre-training chuẩn mực từ đầu (Train from scratch)**:<br>• **Giai đoạn 1**: Huấn luyện Visual Adapter và Q-Former trên tác vụ Spotting với 17 lớp hành động để ép 8 Query Tokens học cách gom tụ thông tin động học chuyển động.<br>• **Giai đoạn 2**: Chuyển giao toàn bộ trọng số Visual Encoder đã hội tụ sang làm tiền tố cho Captioning, áp dụng tốc độ học phân tầng (Differential Learning Rates) để LLM thích ứng nhịp nhàng mà không bị sốc phân phối. | Paper DeLTA Lab gốc (Section 3.2: Two-Stage Training Scheme), Nguyên lý căn chỉnh thị giác - ngôn ngữ BLIP-2 / Q-Former. |
| **4** | **Suy sụp đa dạng ngôn ngữ (Mode Collapse: 96.7% dự đoán bị hút vào 2 câu)** | v4 áp dụng giải mã tham lam (Greedy Decoding với $top\_k=1$) trên một mô hình GPT-2 bị overfit văn bản, không có bất kỳ cơ chế phạt lặp từ/lặp mẫu câu. | Trong trận đấu kiểm chứng thực tế, 147 trên tổng số 152 câu dự đoán bị hút chặt vào đúng 2 câu có xác suất tiền nghiệm (prior) cao nhất trong tập dữ liệu (pha sút xa và phạm lỗi). Hệ thống mất hoàn toàn khả năng mô tả phạt góc, việt vị, thay người, thẻ phạt, cứu thua. | **Cơ chế giải mã tối ưu toàn cục & Triệt tiêu lặp**: Loại bỏ hoàn toàn Greedy Decoding. Thiết lập thuật toán **Beam Search đa nhánh** kết hợp với **Repetition Penalty** (phạt xác suất lặp lại cụm từ) và **Cấm lặp n-gram** (No Repeat N-gram). Đảm bảo phân phối từ ngữ sinh ra phản ánh đúng sự đa dạng của các tình huống bóng trên sân. | Nghiên cứu về suy thoái văn bản trong Neural Text Generation (Holtzman et al.) và Cấu hình suy luận chuẩn của DeLTA Lab. |

---

## II. TRIẾT LÝ VÀ NGUYÊN TẮC HỆ THỐNG V5

1. **Nguyên tắc Tự chủ & Độc lập hoàn toàn**:
   - Không dựa dẫm vào trọng số của Baidu DeLTA Lab, không sử dụng cơ chế chưng cất tri thức (Distillation) phức tạp từ một mô hình ngoại lai vốn cũng tồn tại sai số.
   - Toàn bộ các khối kết nối thị giác và mô hình sinh ngôn ngữ được huấn luyện bài bản từ đầu (from scratch) trên chính nền tảng vector đặc trưng E2E-Spot ($736d$, 2 FPS).

2. **Nguyên tắc Tôn trọng Bản chất Động học E2E-Spot**:
   - Vector E2E-Spot 736 chiều được sinh ra từ mạng xương sống tích hợp Bi-GRU (Paper 2207), nghĩa là từng frame đã mang thông tin ngữ cảnh thời gian dài được lan truyền từ quá khứ và tương lai.
   - Không áp dụng các bộ lọc nhân tạo (như SE-gating cục bộ) làm đứt gãy tính liên tục của chuỗi thời gian. Chuỗi 60 frames (30 giây) được đưa toàn vẹn vào cơ chế Cross-Attention của Q-Former để các Query Tokens tự động học cách tổng hợp thông tin.

3. **Nguyên tắc Phân rã Tác vụ & Chuyển giao Tri thức Tuần tự (Two-Stage Decoupling)**:
   - Một mô hình ngôn ngữ lớn không thể tự học hiểu đặc trưng thị giác mới nếu chiếc cầu nối thị giác chưa có khả năng nhận biết thế nào là một cú sút hay một pha phạm lỗi.
   - Tác vụ Spotting đóng vai trò là "trường tiền huấn luyện thị giác" (Visual Pretraining), rèn luyện cho Q-Former năng lực trích xuất hành động trước khi mang năng lực đó phục vụ tác vụ sinh lời bình (Captioning).

4. **Nguyên tắc Tách biệt Định vị và Mô tả (Decoupled Video-to-Text)**:
   - Mô hình sinh lời bình nhận đầu vào là đoạn video clip thực tế quanh thời điểm xảy ra sự kiện, hoàn toàn không bị ép buộc bằng nhãn văn bản nhân tạo từ khâu Spotting. Điều này loại bỏ triệt để hiện tượng sai số dây chuyền (Cascading Error): nếu Spotting gán nhầm nhãn, khâu Captioning vẫn có cơ hội nhìn video thực tế để miêu tả đúng diễn biến.

---

## III. SƠ ĐỒ TOÀN CẢNH LUỒNG LOGIC PIPELINE V5

```text
====================================================================================================
                        DÒNG CHẢY DỮ LIỆU ĐẶC TRƯNG E2E-SPOT (736d @ 2 FPS)
====================================================================================================
                                            │
                                            ▼
                    ┌───────────────────────────────────────────────┐
                    │     KHÂU CHUẨN BỊ & THANH LỌC DỮ LIỆU         │
                    └───────────────────────┬───────────────────────┘
                                            │
                    ┌───────────────────────┴───────────────────────┐
                    ▼                                               ▼
       [ TẬP LƯỚI THỜI GIAN SPOTTING ]                 [ TẬP SỰ KIỆN CAPTIONING SẠCH ]
       • Cắt phủ kín 90 phút (stride 30s)              • Chỉ lấy clip 30s quanh sự kiện
       • Gán nhãn 17 hành động chuẩn                   • LỌC BỎ 100% CÂU BÓNG CHẾT RỖNG NHÃN
       • Giữ nguyên Background tự nhiên                • Cặp dữ liệu chuẩn: (Video Clip, Text)
                    │                                               │
                    ▼                                               │
       [ GIAI ĐOẠN 1: HUẤN LUYỆN SPOTTING ]                         │
       • Linear Adapter (736 -> 768)                                │
       • Q-Former (8 Query Tokens gom tụ 60 frames)                 │
       • Two-Stage MLP Action Head                                  │
       • Hàm mất mát: Focal Loss                                    │
                    │                                               │
                    ▼                                               │
       [ BỘ TRỌNG SỐ THỊ GIÁC TỐI ƯU STAGE 1 ]                      │
       (Adapter + Q-Former đã thấu hiểu 17 hành động)               │
                    │                                               │
                    └───────────────────────┐                       │
                                            ▼                       ▼
                               [ GIAI ĐOẠN 2: HUẤN LUYỆN CAPTIONING ]
                               • Khởi tạo Visual Encoder từ Stage 1
                               • Ghép nối 8 Visual Prefix Tokens vào GPT-2
                               • Huấn luyện phân tầng (Visual lr > GPT-2 lr)
                               • Hàm mất mát: Masked Causal Cross-Entropy
                                            │
                                            ▼
                               [ MÔ HÌNH CAPTIONING HOÀN THIỆN ]
                                            │
                                            │
====================================================================================================
                        LUỒNG SUY LUẬN E2E TRÊN STREAM TRẬN ĐẤU THỰC TẾ
====================================================================================================
                                            │
                                            ▼
[ BƯỚC 1: TRƯỢT CỬA SỔ TOÀN TRẬN ] ──► Spotting Engine sinh phân phối xác suất 18 lớp
                                            │
                                            ▼
[ BƯỚC 2: XỬ LÝ TÍN HIỆU THỜI GIAN ] ─► Làm mịn đường cong xác suất bằng Gaussian Kernel
                                            │
                                            ▼
[ BƯỚC 3: ĐỊNH VỊ ĐỈNH CỰC TRỊ ] ─────► NMS 1D trên xác suất lớp thực (Class-Confidence NMS)
                                            │
                                            ▼
[ BƯỚC 4: LỌC NGƯỠNG TỰ NHIÊN ] ──────► Áp dụng điểm cắt tối ưu tau* từ đường cong PR Validation
                                        (Thu được danh sách ~35-40 pha bóng thể thao chuẩn xác)
                                            │
                                            ▼
[ BƯỚC 5: TRÍCH XUẤT CLIP TỰ ĐỘNG ] ──► Cắt đoạn 30s quanh từng mốc thời gian đỉnh
                                            │
                                            ▼
[ BƯỚC 6: SINH LỜI BÌNH ĐA DẠNG ] ────► Captioning Engine giải mã bằng Beam Search (k=3)
                                        kết hợp Phạt lặp từ & Cấm lặp n-gram
                                            │
                                            ▼
[ ĐẦU RA CHUẨN SOCCERNET DVC ] ───────► File JSON tích hợp Timestamp, Tên pha bóng, Lời bình
```

---

## IV. ĐẶC TẢ CHI TIẾT TỪNG PHÂN HỆ VÀ LOGIC VẬN HÀNH

### Phân hệ 1: Thanh lọc và Chuẩn hóa Dữ liệu (Data Governance Logic)

#### 1. Định nghĩa không gian nhãn chính quy
Hệ thống chỉ chấp nhận đúng 17 hành động thể thao được định nghĩa trong SoccerNet Action Spotting Benchmark:
* Thẻ phạt: `Yellow card`, `Red card`.
* Tình huống cố định: `Corner`, `Free kick`, `Direct free kick`, `Penalty`, `Throw-in`, `Kick-off`.
* Tình huống bóng động: `Goal`, `Shots on target`, `Shots off target`, `Clearance`, `Save`, `Offside`, `Foul`, `Substitution`, `Soccer-ball`.
* Mọi nhãn khác ngoài danh mục này (như tiếng còi mãn cuộc, chấn thương, tạm dừng trận) được quy ước là sự kiện bóng chết phi thể thao.

#### 2. Logic tạo tập dữ liệu Spotting (Full Video Grid Slicing)
* Toàn bộ video trận đấu được chia thành các cửa sổ 30 giây (tương ứng 60 frames tại tần số 2 FPS của E2E-Spot) với bước nhảy 30 giây liên tục không chồng lấn.
* Lát cắt nào chứa thời điểm xảy ra sự kiện thuộc danh mục 17 hành động được gán nhãn của hành động đó.
* Các lát cắt không chứa sự kiện hoặc chỉ chứa sự kiện bóng chết được gán nhãn 0 (Background).
* Giữ nguyên tỷ lệ tự nhiên (~80% Background, ~20% Action) để mạng học cách tự triệt tiêu báo động giả trong suốt trận đấu.

#### 3. Logic thanh lọc tập dữ liệu Captioning (Event-Centric Strict Filtering)
* Khắc phục triệt để lỗi ô nhiễm dữ liệu của v4 bằng quy tắc lọc logic tiên quyết:
  * Khi duyệt qua các chú thích trong dữ liệu gốc: nếu tên sự kiện không thuộc danh mục 17 hành động chính quy $\implies$ **Lập tức loại bỏ mẫu này ra khỏi tập huấn luyện**.
* Mỗi mẫu huấn luyện Captioning chỉ bao gồm:
  * Đoạn video clip 60 frames căn giữa tại thời điểm diễn ra pha bóng thể thao.
  * Câu bình luận tương ứng miêu tả pha bóng đó.
* Loại bỏ 100% các câu mô tả bóng chết rỗng nhãn, đảm bảo không gian văn bản được huấn luyện đồng nhất hoàn toàn với không gian hành động thị giác.

---

### Phân hệ 2: Giai đoạn 1 - Huấn luyện Bộ Tiền Mã hóa Thị giác (Visual Pretraining Logic)

Mục tiêu cốt lõi: Ép 8 Query Tokens của Q-Former học cách trích xuất cô đọng toàn bộ động học của 60 frames video thành một biểu diễn đặc trưng giàu ngữ nghĩa hành động.

#### 1. Cấu trúc chuyển đổi và gom tụ đặc trưng
* **Tầng thích ứng chiều (Linear Adapter)**:
  * Chuyển đổi không gian vector từ $736$ chiều của E2E-Spot sang $768$ chiều (khớp với không gian ẩn chuẩn của Transformer).
  * Chuẩn hóa LayerNorm và kích hoạt phi tuyến GELU kèm Dropout để chống phụ thuộc quá mức vào các chiều đặc trưng đơn lẻ.
* **Q-Former Video Pooling (4 tầng Transformer)**:
  * Sử dụng 8 Query Tokens có thể học (Learnable Query Tokens).
  * Các Query Tokens tương tác nội bộ với nhau qua Self-Attention để phân công vai trò biểu diễn.
  * Sau đó, các Query Tokens truy vấn vào toàn bộ 60 frames thông qua Cross-Attention, tự động phát hiện và gom tụ các frame mang tính chất bước ngoặt (như khoảnh khắc vung chân, bóng bay, va chạm).
  * Đầu ra là một biểu diễn nén kích thước $8 \times 768$.
* **Đầu phân loại hành động (Two-Stage MLP Action Head)**:
  * Duỗi phẳng biểu diễn nén ($8 \times 768 = 6144$ chiều).
  * Chiếu qua tầng ẩn phi tuyến thu gọn về $512$ chiều, sau đó đưa ra xác suất của 18 lớp (1 lớp Background + 17 lớp hành động).

#### 2. Chiến lược tối ưu hóa và chống mất cân bằng
* **Hàm mất mát Focal Loss**:
  * Tự động giảm trọng số của các mẫu Background dễ đoán, dồn toàn bộ độ lớn gradient vào các pha hành động hiếm và các tình huống ranh giới khó phân biệt.
* **Lưu trữ tri thức thị giác**:
  * Mô hình đạt mAP cao nhất trên tập Validation sẽ được cố định và lưu lại. Toàn bộ trọng số của khối Adapter và Q-Former sẽ được trích xuất làm nền tảng khởi đầu cho Giai đoạn 2.

---

### Phân hệ 3: Giai đoạn 2 - Căn chỉnh Thị giác - Ngôn ngữ (Language Alignment Logic)

Mục tiêu cốt lõi: Dạy cho mô hình ngôn ngữ lớn (GPT-2) cách đọc hiểu 8 tokens thị giác đã được tôi luyện từ Giai đoạn 1 để sinh ra câu bình luận tự nhiên, giàu thông tin và chính xác.

#### 1. Cơ chế ghép nối tiền tố thị giác (Visual Prefix Connector)
* 8 tokens đầu ra từ Q-Former đã mang đậm tri thức về hành động bóng đá được chiếu qua một tầng tuyến tính để tạo thành 8 Visual Prefix Tokens trong không gian từ vựng của GPT-2.
* Chuỗi đầu vào của mô hình ngôn ngữ được sắp đặt theo cấu trúc ngữ nghĩa chặt chẽ:
  `[Token Bắt đầu Video] + [8 Visual Prefix Tokens] + [Token Bắt đầu Bình luận] + [Chuỗi từ vựng câu bình luận] + [Token Kết thúc]`
* Khi tính hàm mất mát ngôn ngữ (Causal Cross-Entropy): Mặt nạ (Masking) được thiết lập để **chỉ tính lỗi trên các từ thuộc câu bình luận và token kết thúc**. Mô hình hoàn toàn không bị phạt lỗi trên các tokens thị giác hay các thẻ điều hướng.

#### 2. Chiến lược phân tầng tốc độ học (Differential Learning Rates)
* Nhằm giải quyết hiện tượng v4 bị quá khớp văn bản và phớt lờ thị giác, v5 áp dụng hai mức tốc độ học khác nhau cho hai phân vùng của mạng:
  * **Vùng kết nối thị giác (Adapter + Q-Former + Visual Projection)**: Áp dụng tốc độ học vừa phải để các tham số này linh hoạt điều chỉnh cách biểu diễn video cho phù hợp với cấu trúc câu văn.
  * **Vùng ngôn ngữ (Toàn bộ 12 tầng biến đổi của GPT-2)**: Áp dụng tốc độ học rất nhỏ kết hợp với suy giảm trọng số (Weight Decay). Tốc độ học nhỏ đóng vai trò như một màng bảo vệ, giúp LLM học cách tiếp nhận thông tin từ tiền tố thị giác mà không bị phá vỡ cấu trúc ngữ pháp tự nhiên vốn có.

---

### Phân hệ 4: Tinh chỉnh Tín hiệu Thời gian và Định vị Đỉnh (Spotting Signal Processing & NMS Logic)

Đây là phân hệ giải quyết triệt để lỗi NMS bất động và bùng nổ 152 sự kiện của v4.

#### 1. Làm mịn thời gian (Temporal Gaussian Smoothing)
* Khi Spotting Engine trượt qua trận đấu với bước nhảy ngắn (2 giây = 4 frames), các giá trị xác suất thường xuất hiện các rung động răng cưa cục bộ (high-frequency noise) do sự thay đổi góc quay camera hoặc chuyển động ngẫu nhiên.
* v5 dẫn truyền chuỗi xác suất qua một bộ lọc làm mịn Gauss 1D với độ lệch chuẩn nhỏ. Bộ lọc này làm phẳng các răng cưa nhiễu trong khi vẫn giữ nguyên vị trí đỉnh cao nhất của pha bóng, ngăn chặn hiện tượng một pha bóng bị chẻ thành nhiều đỉnh phụ liền kề.

#### 2. Triệt tiêu cực đại cục bộ theo lớp thực (Class-Confidence NMS)
* Khắc phục sự lệch pha của v4: Không sử dụng thước đo tổng quát $1 - p_0$ để tìm đỉnh.
* Thuật toán NMS vận hành trực tiếp trên xác suất của lớp hành động cụ thể có điểm số cao nhất tại mỗi thời điểm:
  $$p_{\text{class}}(t) = \max_{c \in \{1..17\}} p_c(t)$$
* Cửa sổ triệt tiêu cực đại cục bộ được thiết lập cố định ở mức 30 giây (phù hợp với thời lượng trung bình của một pha bóng đá). Bất kỳ điểm nào không phải là điểm cao nhất trong phạm vi $\pm 15$ giây xung quanh nó sẽ bị loại bỏ.

#### 3. Xác định ngưỡng tối ưu tự nhiên qua đường cong Precision-Recall
* Thay vì áp đặt các điều kiện giả định chủ quan (như ép Recall phải lớn hơn một hằng số tùy ý), v5 xác định ngưỡng quyết định $\tau^*$ hoàn toàn dựa trên dữ liệu thực chứng của tập Validation:
  * Thiết lập đường cong biến thiên Precision - Recall liên tục theo ngưỡng $\tau \in [0.10, 0.90]$.
  * Điểm cắt tối ưu $\tau^*$ được chọn tại vị trí đạt giá trị $F_1$-score cực đại trên đường cong thực nghiệm.
  * Các đỉnh có $p_{\text{class}} < \tau^*$ sẽ bị triệt tiêu hoàn toàn. Cơ chế này loại bỏ triệt để các báo động giả tại những thời điểm mô hình không chắc chắn, đưa số lượng sự kiện mỗi trận về đúng khoảng dao động tự nhiên (~35 đến 40 pha bóng).

---

### Phân hệ 5: Cơ chế Giải mã Văn bản Toàn cục (Global Text Decoding Logic)

Phân hệ triệt tiêu vĩnh viễn hiện tượng suy sụp đa dạng ngôn ngữ (Mode Collapse).

#### 1. Loại bỏ Giải mã Tham lam (Greedy Decoding)
* Giải mã tham lam chỉ chọn từ có xác suất cao nhất tại từng bước đơn lẻ, khiến mô hình luôn bị rơi vào các mẫu câu có tần suất xuất hiện áp đảo trong tập huấn luyện (như mô tả sút bóng hoặc phạm lỗi).

#### 2. Thiết lập Giải mã Chùm tia (Beam Search) kết hợp Phạt lặp
* **Duy trì đa nhánh song song (Beam Width $k=3$)**: Tại mỗi bước sinh từ, thuật toán theo dõi 3 chuỗi câu có xác suất tích lũy cao nhất toàn cục, cho phép mô hình cân nhắc cấu trúc câu hoàn chỉnh thay vì bị bẫy vào các từ cục bộ.
* **Cơ chế Phạt lặp xác suất (Repetition Penalty)**: Giảm xác suất lựa chọn đối với bất kỳ từ vựng nào đã từng xuất hiện trong câu đang sinh. Điều này ép mô hình phải sử dụng vốn từ phong phú, mô tả chi tiết hành động thay vì lặp lại các danh từ chung chung.
* **Quy tắc cấm lặp cụm từ (No Repeat N-gram)**: Thiết lập điều kiện chặn tuyệt đối: không cho phép bất kỳ cụm 3 từ nào xuất hiện lần thứ hai trong cùng một câu mô tả.
* **Điều chỉnh độ dài tự nhiên (Length Penalty)**: Cân bằng xác suất để câu bình luận đạt độ dài tiêu chuẩn của một bình luận viên bóng đá (~12 đến 18 từ), mô tả đầy đủ chủ thể, động tác và kết quả của pha bóng.

---

## V. TIÊU CHUẨN ĐÁNH GIÁ VÀ ĐẦU RA HỆ THỐNG

### 1. Khuôn dạng đầu ra chuẩn mực (Official SoccerNet DVC Format)
Hệ thống xuất kết quả trực tiếp ra định dạng JSON tương thích tuyệt đối với bộ công cụ đánh giá chính thức của SoccerNet:
* Nhận diện chính xác hiệp đấu (`half`) và mốc thời gian diễn ra sự kiện tính bằng mili-giây (`position`).
* Nhãn hành động tương ứng (`label`) thuộc danh mục 17 sự kiện thể thao.
* Độ tin cậy dự đoán (`confidence`).
* Câu bình luận tự nhiên hoàn chỉnh (`commentary`).

### 2. Hệ thống chỉ số đánh giá đa chiều
* **Nhóm chỉ số Định vị hành động (Spotting Metrics)**: Đánh giá độ chính xác về mặt thời gian thông qua đại lượng mAP tại các cửa sổ dung sai $\pm 5s, \pm 30s, \pm 60s$.
* **Nhóm chỉ số Bắt trúng sự kiện (Detection Metrics)**: Đánh giá khả năng bao phủ sự kiện của hệ thống thông qua Precision@30s, Recall@30s và F1@30s.
* **Nhóm chỉ số Chất lượng Ngôn ngữ (Captioning Metrics)**:
  * Độ trùng khớp từ vựng và cấu trúc: BLEU-1, BLEU-4, ROUGE-L.
  * Độ tương đồng ngữ nghĩa học: METEOR.
  * Thước đo chuyên sâu cho mô tả thị giác: CIDEr (đánh giá mức độ đồng thuận giữa câu sinh ra và các nhận định chuyên môn của bình luận viên).
