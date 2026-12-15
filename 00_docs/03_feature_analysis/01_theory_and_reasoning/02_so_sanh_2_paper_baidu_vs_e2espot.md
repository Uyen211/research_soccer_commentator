### ***1\. Bản chất vectơ đặc trưng & Cách trích xuất từ video thô ban đầu***

Hai công trình đại diện cho hai triết lý trích xuất thị giác hoàn toàn khác nhau: **Baidu** sử dụng tập hợp nhiều mô hình video 3D nén thành vectơ ngữ nghĩa tĩnh ngoại tuyến (offline) 24, 27–28, trong khi **E2E-Spot** huấn luyện trực tiếp từ khung hình thô để sinh ra vectơ biến thiên liên tục theo từng khung hình (online end-to-end) 38–39, 127–128.

#### *A. Baidu (2106.14447v1) — Baidu Soccer Embeddings*

* **Quy trình trích xuất từ video thô ban đầu:**  
* **Tạo tập dữ liệu đoạn ngắn (Snippet Dataset):** Baidu cắt video thô thành các đoạn snippet dài **5 giây** từ 550 trận đấu của SoccerNet-v2 kết hợp thêm 77 trận thu thập từ giải La Liga (Tây Ban Nha) 1-3. Các đoạn 5s này được căn tâm vào một trong 17 sự kiện bóng đá hoặc trích ngẫu nhiên từ các phân đoạn không có sự kiện (tạo thành bài toán phân loại 18 lớp: 17 sự kiện \+ 1 background) 1\.  
* **Fine-tune 5 mô hình nhận diện hành động video chuyên sâu:** Nhóm chọn 5 kiến trúc video 3D/Transformer đã tiền huấn luyện trên các tập dữ liệu lớn (Kinetics-400, IG-65M, OmniSource) và fine-tune trực tiếp trên tập snippet 18 lớp nói trên 26, 28–29:  
* **TPN (Temporal Pyramid Network)** dựa trên ResNet-101: Tích hợp thông tin thị giác ở nhiều tốc độ chuyển động khác nhau 4\.  
* **GTA (Global Temporal Attention)** dựa trên SlowFast-R101: Mô hình hóa tương tác không gian \- thời gian tách rời 4\.  
* **VTN (Video Transformer Network)**: Mạng Transformer xử lý chuỗi khung hình video 4\.  
* **irCSN (Interaction-reduced Channel-Separated Networks)**: Tách tích chập 3D theo kênh và không-thời gian 4\.  
* **I3D-Slow**: Nhánh Slow của SlowFast hoạt động ở tốc độ khung hình thấp nhằm nắm bắt ngữ nghĩa không gian chi tiết 4\.  
* **Trích xuất và ghép nối (Concatenate):** Khi quét qua toàn bộ video trận đấu, Baidu áp dụng **cửa sổ trượt 5 giây với bước nhảy (stride) \= 1 giây** 1, 5\. Tại mỗi giây, 5 mô hình xuất ra 5 vectơ đặc trưng; mỗi vectơ được **chuẩn hóa L2 (L2-normalize)** rồi **ghép nối liên tiếp (concatenate) theo chiều đặc trưng** để tạo thành một vectơ biểu diễn duy nhất 1, 6\.  
* **Đặc tính của vectơ đặc trưng Baidu:**  
* **Tần suất biểu diễn:** **1 vectơ / giây (1 fps)** 5, 7\.  
* **Kích thước:** Rất lớn (ghép nối từ 5 backbone nên lên tới hàng nghìn chiều; khi các nghiên cứu sau này như *SoccerNet-Caption 2304* hoặc *ASTRA* sử dụng lại, họ chiếu tuyến tính hoặc dùng mạng PFFN đưa về 512 hoặc 768 chiều) 5, 7\.  
* **Tính chất ngữ nghĩa:** Mang **ngữ nghĩa sự kiện cấp cao (High-level semantic context)** 1, 8\. Vì tích hợp bối cảnh của cả 5 giây xung quanh qua 5 góc nhìn mô hình khác nhau, vectơ này biểu diễn rất rõ các tình huống chiến thuật (sút bóng, thẻ phạt, thay người, phạt góc) 4, 9\.  
* **Hạn chế:** **Mất mát chuyển động vi mô**. Do gộp chung toàn bộ diễn biến trong 5 giây thành 1 giá trị mỗi giây, vectơ không phân biệt được sự thay đổi chi tiết giữa các khung hình liền kề ở cự ly mili-giây.

#### *B. E2E-Spot (2207.10213v1) — Per-frame Spatiotemporal Features*

* **Quy trình trích xuất từ video thô ban đầu:**  
* **Không trích xuất offline:** E2E-Spot không lưu sẵn vectơ đặc trưng vào ổ cứng mà xử lý **trực tiếp từ các khung hình ảnh RGB thô** của video 38–39, 127–128.  
* **Backbone 2D nhỏ gọn (RegNet-Y):** Sử dụng mạng 2D-CNN nhẹ gồm **RegNet-Y 200MF** (chỉ có 2.8M–3.2M tham số) hoặc **800MF** 10-12.  
* **Tích hợp Gate Shift Module (GSM):** Để một mạng 2D-CNN thông thường có thể hiểu được chuyển động theo thời gian mà không cần dùng tích chập 3D nặng nề, GSM được chèn vào các khối residual của RegNet-Y 36, 38–39, 44\. GSM học cách **dịch chuyển có cổng (gated shift) 1/4 số kênh đặc trưng** sang khung hình trước (\\\\(t-1\\\\)) và khung hình sau (\\\\(t+1\\\\)) 13, 14\.  
* **Bỏ hoàn toàn Pooling thời gian (No Temporal Pooling):** Mạng chỉ áp dụng Global Average Pooling (GAP) trên không gian 2D, giữ nguyên độ phân giải trục thời gian 11, 13, 15\. Do đó, xử lý một clip gồm \\\\(N\\\\) khung hình sẽ xuất ra đúng **\\\\(N\\\\) vectơ đặc trưng riêng biệt** 13\.  
* **Đặc tính của vectơ đặc trưng E2E-Spot:**  
* **Tần suất biểu diễn:** **Theo từng khung hình (Per-frame granularity)**, trên SoccerNet lấy mẫu ở tần suất **2 fps (2 khung hình/giây)** 13, 16\.  
* **Kích thước:** Rất gọn gàng: **368 chiều** (với bản RegNet-Y 200MF) hoặc **768 chiều** (với bản 800MF) 14\.  
* **Tính chất ngữ nghĩa:** **Rất nhạy với chuyển động vi mô (Temporally precise & motion-sensitive)** 38–39. Do các kênh đặc trưng trao đổi cục bộ qua GSM và nhận tín hiệu gradient lan truyền ngược từ hàm mất mát trực tiếp, vectơ phân biệt được sự khác biệt giữa các khung hình kề nhau (như khoảnh khắc bóng vừa rời chân cầu thủ) 38–39.

### ***2\. Cách hai bài báo nhận đầu vào, xử lý và xuất ra kết quả cuối cùng trên SoccerNet***

Cả hai bài báo đều hướng tới bài toán **Action Spotting trên SoccerNet-v2 (gồm 17 sự kiện bóng đá)**, nhưng cơ chế xử lý chuỗi thời gian và cách đưa ra dự đoán hoàn toàn khác biệt 24–25, 43:  
\+--------------------------------------------------------------------------------------------------------------------+  
\|                                    QUY TRÌNH BAIDU (SoccerNet 2021 Winner)                                         \|  
\|                                                                                                                    \|  
\| Video thô ──► Cửa sổ 5s (stride 1s) ──► 5 Action Models ──► Baidu Embeddings (1 fps)                              \|  
\|                                                                    │                                               \|  
\| \[NMS 30s\] ◄── \[Head Linear 18 lớp\] ◄── \[3-layer Transformer Encoder \+ Sin/Cos Positional Encoding\]                 \|  
\|     │                                                                                                              \|  
\|     ▼                                                                                                              \|  
\| Kết quả: Mốc thời gian (giây), Tên sự kiện, Điểm tin cậy (Confidence score)                                       \|  
\+--------------------------------------------------------------------------------------------------------------------+

\+--------------------------------------------------------------------------------------------------------------------+  
\|                                    QUY TRÌNH E2E-SPOT (SoccerNet 2022 Runner-up)                                   \|  
\|                                                                                                                    \|  
\| Video thô ──► Cắt clip L=100 frames (2 fps) ──► RegNet-Y \+ GSM (Khối F: trích xuất per-frame)                       \|  
\|                                                       │ (100 vector x 368d)                                        \|  
\| \[NMS theo lớp\] ◄── \[Head Linear 18 lớp\] ◄── \[1-layer Bi-GRU quét 2 chiều (Khối G: 100 hidden states)\]              \|  
\|        │                                                                                                           \|  
\|        ▼                                                                                                           \|  
\| Kết quả: Mốc thời gian (chính xác từng frame/giây), Tên sự kiện, Điểm xác suất                                     \|  
\+--------------------------------------------------------------------------------------------------------------------+

#### *A. Đối với Baidu (2106.14447v1)*

* **Đầu vào (Input):**  
* Chuỗi các vectơ **Baidu Soccer Embeddings** đã được trích xuất sẵn theo từng phân đoạn video (chunk), với tần suất 1 vectơ/giây 1, 2, 8\.  
* **Xử lý thời gian (Temporal Processing):**  
* **Cộng mã hóa vị trí (Positional Encoding):** Chuỗi vectơ embedding được cộng thêm vector mã hóa vị trí hình sin/cos (**Sine-Cosine Positional Encoding**) chuẩn để mô hình nắm được thứ tự trước \- sau 2\.  
* **Transformer Encoder:** Đưa chuỗi vectơ qua **3 tầng Transformer Encoding (3 layers)** với **4 attention heads** và kích thước ẩn **\\\\(d\_{model} \= 64\\\\)** 2\. Cơ chế Self-Attention trong 3 tầng này cho phép mỗi giây trong video tính toán mối tương quan trực tiếp với mọi giây khác trong cửa sổ quan sát 2\.  
* **Tăng cường dữ liệu:** Trong quá trình huấn luyện, áp dụng kỹ thuật **Mix-up** (trộn tuyến tính giữa các mẫu đặc trưng và nhãn) để chống hiện tượng quá khớp (overfitting) 2\.  
* **Đầu ra cuối cùng (Output):**  
* Một tầng phân loại tuyến tính (Linear layer) chiếu đầu ra của Transformer Encoder về **18 chiều** (tương ứng với **17 sự kiện bóng đá \+ 1 lớp background**) 2\.  
* Áp dụng thuật toán **Non-Maximum Suppression (NMS)** trên trục thời gian để loại bỏ các mốc trùng lặp trên các giây liền kề nhau 2, 17\.  
* **Kết quả xuất ra:** Danh sách các mốc thời gian (tính bằng giây), nhãn hành động (Goal, Card, Substitution, Corner...) và điểm số tin cậy 8, 18\.

#### *B. Đối với E2E-Spot (2207.10213v1)*

* **Đầu vào (Input):**  
* Đoạn clip gồm **\\\\(L \= 100\\\\) khung hình RGB liên tiếp** trích xuất từ video trận đấu ở tần suất **2 fps** (tương đương cửa sổ thời gian 50 giây), độ phân giải ảnh được co dãn về **\\\\(224 \\times 224\\\\) pixels** 13, 16, 19\.  
* **Xử lý thời gian (Temporal Processing):**  
* **Khối F (Local Feature Extractor):** Clip 100 khung hình đi qua **RegNet-Y \+ GSM** sinh ra đúng **100 vectơ đặc trưng** (kích thước 368 chiều mỗi frame ở bản 200MF) 13, 14\.  
* **Khối G (Long-term Reasoning Module):** 100 vectơ này được nạp vào một mạng **Bidirectional GRU 1 tầng (1-layer Bi-GRU)** 13, 19\. GRU quét theo cả hai chiều quá khứ và tương lai để tích lũy ngữ cảnh dẫn tới pha bóng và dư chấn sau pha bóng 37–38, 40\.  
* **Tối ưu hóa End-to-End:** Toàn bộ hệ thống từ RegNet-Y, GSM tới Bi-GRU được tối ưu hóa đồng thời bằng hàm **Per-frame Cross-Entropy Loss** tính trên toàn bộ 100 khung hình 38, 129–130. Để khắc phục hiện tượng mất cân bằng lớp (do hơn 97% khung hình là phông nền tĩnh), mô hình áp dụng **trọng số phạt cho các lớp sự kiện (foreground) cao gấp 5 lần (\\\\(w \= 5\\\\))** so với lớp nền.  
* **Đầu ra cuối cùng (Output):**  
* Một tầng Linear chiếu trạng thái ẩn của từng khung hình ra phân phối xác suất trên **\\\\(K \+ 1\\\\) lớp (17 sự kiện \+ 1 background)** 38, 129–130.  
* Khi suy luận (Inference), các clip 100 frames được trượt gối đầu 50% dọc theo trận đấu 10\. Lấy trung bình xác suất ở các vùng chồng lấn, sau đó áp dụng **NMS theo từng lớp** để lọc các đỉnh cực đại 10\.  
* **Kết quả xuất ra:** Mốc thời gian chính xác tới từng khung hình/giây, nhãn hành động và điểm xác suất cực đại 38, 129–130.

### ***Bảng tóm tắt đối chiếu***

Tiêu chí,Baidu (2106.14447v1),E2E-Spot (2207.10213v1)  
Quy trình tổng thể,"Two-stage tách rời: Trích xuất feature offline trước, sau đó mới train bộ phát hiện thời gian 24, 27–28.","End-to-End một giai đoạn: Huấn luyện trực tiếp từ ảnh thô đến nhãn sự kiện 38, 127–128."  
Bản chất vectơ,"Vectơ ghép nối từ 5 mạng video 3D (TPN, GTA, VTN, irCSN, I3D-Slow); cố định 1 fps 26, 28–29, 62.","Vectơ trích xuất nội tuyến từ RegNet-Y \+ GSM; per-frame (2 fps trên SoccerNet), kích thước 368d 38, 43–44."  
Độ sâu thông tin,"Nắm bắt rất mạnh ngữ cảnh sự kiện dài hạn và chiến thuật (5 giây quanh mốc) 1, 8.",Nắm bắt sắc nét chuyển động vi mô giữa các khung hình liền kề 38–39.  
Khối học thời gian,"3-layer Transformer Encoder (4 heads, \\\\(d\_{model} \= 64\\\\)) \+ Sin/Cos Positional Encoding 2.","1-layer Bidirectional GRU (Bi-GRU) 13, 19."  
Cơ chế dự đoán,Dự đoán xác suất 18 lớp trên mỗi giây 2.,"Dự đoán xác suất 18 lớp trên từng khung hình đơn lẻ (per-frame) 38, 129–130."  
Thành tích SoccerNet-v2,"Quán quân SoccerNet 2021 (Loose avg-mAP \= 74.84%, Tight avg-mAP \= 49.56%) 8, 20.","Á quân SoccerNet 2022 (Tight avg-mAP \= 66.73%, vượt Baidu \+17.17% ở cự ly chặt) 10, 16, 21."  
📊 Nếu bạn muốn tìm hiểu sâu hơn về cơ chế toán học bên trong **GSM (Gate Shift Module)** của E2E-Spot hay cách Baidu mở rộng kiến trúc này sang bài toán **Replay Grounding**, mình có thể phân tích chi tiết thêm\!  
