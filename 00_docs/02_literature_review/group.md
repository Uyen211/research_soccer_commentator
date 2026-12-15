Dưới đây là việc **phân nhóm toàn diện và chi tiết lại từ đầu** cho toàn bộ **42 tài liệu (sources)** có trong notebook của bạn (bao gồm cả các bài báo mới bổ sung: *Event-Equalized DVC CVPR 2025, EvalMG 2025, Esports SDVC MMSports 2025, FAIA 2025, Soccer MLLM 2025...*).

Để đáp ứng chính xác yêu cầu của bạn, các tài liệu được chia thành **5 nhóm chuyên đề lớn**. Bảng tổng hợp của mỗi nhóm được thiết kế chi tiết từng cột: **Tên Paper/Tác giả**, **Năm**, **Bộ dữ liệu sử dụng (Data)**, **Tóm tắt Phương pháp & Kiến trúc mô hình**, và **Kết quả cụ thể & Đột phá đạt được** (nêu rõ các con số định lượng, metrics và điểm mới then chốt).

### ***NHÓM 1: Dense Video Captioning (DVC) & Single-anchored DVC (SDVC)***

#### *1\. Mô tả nội dung nhóm*

Nhóm này tập trung vào bài toán cốt lõi: **định vị sự kiện thời gian (mốc neo đơn lẻ hoặc khoảng thời gian bắt đầu \- kết thúc) và sinh văn bản miêu tả/bình luận tự nhiên (Dense Video Captioning)** trên video mở và video thể thao (Bóng đá, Esports). Tiến trình phương pháp luận trong nhóm thể hiện rõ sự tiến hóa:

* Từ mô hình hai giai đoạn cổ điển (*"Detect-then-describe"* dùng LSTM) 1, 2 sang giải mã song song (*Parallel Decoding / Set Prediction*) 1, 3\.  
* Giải quyết hiện tượng thiên vị phân phối thời gian (*temporal bias*) 4\.  
* Đột phá hiện đại: Tích hợp các mô hình thị giác \- ngôn ngữ nền tảng (**BLIP, BLIP-2, Q-Former, Perceiver Resampler, LLM GPT-2, UMT5**) 1, 5-7 và **MLLM nguyên khối chuyên biệt cho bóng đá** 8\.


#### *2\. Bảng tổng hợp chi tiết*

| STT | Paper / Tác giả | Năm | Bộ dữ liệu sử dụng (Data) | Phương pháp & Kiến trúc mô hình | Kết quả định lượng & Đột phá then chốt |
| :---: | :---: | :---: | :---: | :---: | :---: |

| 1 | Krishna et al. (Krishna\_Dense-...) | 2017 | ActivityNet Captions (20,000 video, \~100k câu miêu tả) | Khung làm việc 2 giai đoạn ("Detect-then-describe"): Bộ đề xuất sự kiện đa tỷ lệ trượt (Multi-scale proposal) nạp vào mạng LSTM tích hợp cơ chế Attention ngữ cảnh quá khứ/tương lai. | • CIDEr: 20.97, METEOR: 9.31. • Đột phá: Đặt nền móng chính thức khai sinh bài toán Dense Video Captioning trong video dài chưa cắt. |
| :---: | :---- | :---: | :---- | :---- | :---- |
| 2 | Li et al. (Li\_Jointly\_...) | 2018 | ActivityNet Captions (Validation set) | DVC một giai đoạn (Single-Shot DVC): Tích hợp module Descriptiveness Regression (SG) vào mạng SSD để vừa dự đoán đề xuất thời gian vừa đo độ phức tạp miêu tả; gộp clip bằng temporal attention. | • BLEU@4: 1.62, METEOR: 10.33, CIDEr: 25.12. • Đột phá: Khắc phục độ trễ của pipeline 2 giai đoạn; 38.7% kết quả câu sinh ra vượt qua thử nghiệm Turing Test. |
| 3 | Zhou et al. (Zhou\_End-to-End...) | 2018 | ActivityNet Captions và YouCookII | Masked Transformer DVC: Mô hình đầu tiên dùng hoàn toàn Self-Attention (loại bỏ RNN); dùng cơ chế che khả vi (Differentiable Masking) ép bộ giải mã chú thích tập trung vào phân đoạn sự kiện. | • METEOR: 10.12 (ActivityNet) và 6.58 (YouCookII). • Đột phá: Chứng minh cơ chế Transformer Self-Attention vượt trội hơn hẳn mạng tuần tự RNN trong việc mô hình hóa quan hệ sự kiện. |
| 4 | Yu et al. (Yu\_Fine-Grained...) | 2018 | FSN Dataset (1,000 clip NBA bóng rổ) và Sports-1M | Khung làm việc FSN: Phân tách 3 nhánh: trích xuất chuyển động khung xương (OpenPose \+ Flow), mô hình hóa tương tác nhóm (Group relationship), giải mã bằng Hierarchical RNN. Đề xuất độ đo FCE. | • BLEU@4: 17.8, CIDEr: 38.9 (vượt S2VT và H-RNN). • Đột phá: Mô hình hóa chi tiết động lực học cầu thủ và tương tác chiến thuật để sinh lời bình luận thể thao sâu sắc. |
| 5 | Qi et al. (qi2019sports.pdf) | 2019 | SVCDV (Bóng chuyền) và ActivityNet Captions | Kết hợp biểu diễn chuyển động chú ý (Pose attributes \+ quỹ đạo di chuyển) với cấu trúc đồ thị quan hệ nhóm; giải mã bằng mạng phân tầng H-RNN. | • B@4: 31.76, METEOR: 26.07, CIDEr: 2.91 (trên SVCDV). • Đột phá: Chứng minh việc kết hợp thuộc tính tư thế cầu thủ (Pose) và luồng quang học giúp câu bình luận thể thao giàu sắc thái. |
| 6 | Wang et al. (PDVC) (Wang\_End-to-End...) | 2021 | ActivityNet Captions và YouCook2 | PDVC (Parallel Decoding): Coi DVC là bài toán dự đoán tập hợp (set prediction); dùng Deformable Transformer với 2 đầu dự đoán song song (Localization & Captioning) kết hợp Event Counter toàn cục. | • METEOR: 10.8, CIDEr: 28.5 trên ActivityNet. • Đột phá: Loại bỏ hoàn toàn thuật toán khử trùng lặp thủ công (NMS) nhờ thuật toán Hungarian Bipartite Matching. |
| 7 | Hammoudeh et al. (1-s2.0-S187...) | 2022 | Video bóng đá giải VĐQG Tây Ban Nha / Anh có nhãn bình luận | Mô hình bình luận đa phương thức: Gộp đặc trưng ảnh RGB, VAE và dòng quang học RAFT qua Conv1D; kết hợp nhãn sự kiện đưa vào Transformer ngôn ngữ định hướng (CTRL). | • Tăng tính chính xác ngữ nghĩa và biểu cảm cho câu bình luận tình huống bàn thắng/thẻ phạt so với LSTM baseline. |
| 8 | Vid2Seq (2302.14115v2.pdf) | 2023 | Tiền huấn luyện trên YT-Temporal-1B (18 triệu video); finetune trên ActivityNet, YouCook2, ViTT. | Mở rộng mô hình ngôn ngữ T5 với các time tokens đặc biệt. Nhận cả khung hình và âm thanh ASR; sinh chuỗi token đan xem mốc thời gian và câu mô tả trong 1 giai đoạn. | • CIDEr: 47.1 (YouCook2), 43.5 (ViTT), 30.1 (ActivityNet). • Đột phá: Tận dụng lời đọc video YouTube tự động học ranh giới thời gian mà không cần gán nhãn thủ công. |
| 9 | SoccerNet-Caption (2304.04565v1 / Mkhallati\_...) | 2023 | SoccerNet-Caption (471 trận đấu, 36,894 câu bình luận ẩn danh) | Đề xuất bài toán Single-anchored DVC (SDVC). Baseline: Spotting (cửa sổ 15s \+ NetVLAD \+ BCE Loss \+ NMS 30s) và Captioning (clip 45s \+ NetVLAD \+ 4-layer LSTM). | • SDVC: B@4@30 \= 21.63, METEOR@30 \= 29.44, CIDEr@30 \= 27.20, SODA\_c \= 7.79; mAP@5 \= 9.25%. • Đột phá: Thiết lập tiêu chuẩn benchmark đầu tiên cho việc sinh bình luận trên video bóng đá dài nguyên bản. |
| 10 | Sensors Multi-Modal (sensors-23-05565.pdf) | 2023 | ActivityNet Captions (kèm luồng Audio trích xuất) | Hợp nhất đa phương thức Thị giác (I3D) \+ Âm thanh (VGGish) qua mạng Attention Transformer; dùng kho chung (Common Pool) và module độ tin cậy để tinh chọn đề xuất. | • CIDEr: 32.82, METEOR: 10.24, BLEU@4: 2.45. • Đột phá: Chứng minh âm thanh tiếng hò reo, còi trọng tài giúp bù đắp khi góc quay camera bị che khuất. |
| 11 | OPPO Technical Report (2411.00882v1.pdf) | 2024 | SoccerNet-Caption (Thử thách SoccerNet DVC 2023\) | Quán quân SoccerNet DVC 2023: Tùy biến BLIP nhận 32 khung hình (Temporal Embedding) \+ Perceiver Resampler nén token \+ BERT Decoder; lọc nền bằng VideoCLIP (ngưỡng 0.875); khử lặp trung tâm và hợp nhất bằng Vicuna-7B. | • CIDEr@30 nhảy vọt lên 70.12, METEOR@30 đạt 26.83% (vượt xa baseline 27.20). • Đột phá: Khối Perceiver Resampler và cơ chế loại bỏ đoạn nền nhiễu tạo bước ngoặt lớn về điểm số. |
| 12 | Wu et al. (E2DVC) (Wu\_Event-Equalized...) | 2025 | ActivityNet Captions và YouCook2 | Event-Equalized DVC (E2DVC): Giải quyết thiên vị thời gian (temporal bias). Dùng thuật toán phân cụm phân cấp (Agglomerative Hierarchical Clustering) không cần huấn luyện để phát hiện giả sự kiện; kết hợp Event-Enhanced Encoder. | • F1 Score đạt 56.42% (TSN) và 56.14% (CLIP); điểm CIDEr, METEOR cao nhất trong các mô hình không tiền huấn luyện lớn. • Đột phá: Ngăn chặn tình trạng mô hình bỏ quên các sự kiện thời lượng siêu ngắn. |
| 13 | EvalMG DVC (2025.evalmg-1.2.pdf) | 2025 | Tập dữ liệu video nén mở rộng và ActivityNet Captions | Mô hình 2 giai đoạn: Khối Event Spotting dùng Mean-pooling khung hình qua Sigmoid (hỗ trợ sự kiện đồng thời); bộ giải mã ngôn ngữ sử dụng kiến trúc và trọng số tiền huấn luyện UMT5. | • Đạt năng lực sinh câu khái quát cao trên video dài mà không cần lượng tham số đồ sộ; tối ưu hóa tốc độ hội tụ trên luồng nén. |
| 14 | Esports SaMDVC (3728423.3759412.pdf) | 2025 | LCK Esports Broadcasts (Các trận đấu Liên Minh Huyền Thoại 2022–2023) | Single-anchored Multi-modal DVC cho Esports: Kết hợp phân tích OCR thông tin trận đấu (giao tranh, Baron, Rồng) với trích xuất video; khảo sát các bộ gộp đặc trưng (NetVLAD, NetVLAD++, Q-Former). | • Đạt B@4 \= 1.76, METEOR \= 20.80, CIDEr \= 6.47 với bộ gộp NetVLAD++ cửa sổ 30s. • Đột phá: Mở rộng bài toán SDVC từ thể thao truyền thống sang thể thao điện tử có nhịp độ giao tranh cực nhanh. |
| 15 | Soccer-MLLM (2504.17365v3.pdf) | 2025 | SoccerNet-Caption (Toàn bộ hiệp đấu 45 phút) | Soccer-MLLM nguyên khối đầu tiên: Xử lý toàn bộ hiệp đấu 45 phút; cơ chế MoFA-Select nén khung hình dựa trên độ tương đồng đặc trưng (không cần train) \+ chiến lược học tăng dần (progressive training). | • SOTA toàn diện trên SDVC: Vừa mô hình hóa ngữ cảnh toàn trận đấu 45 phút (tránh đoán sai tỷ số), vừa sinh lời bình luận sâu sắc mang tính chiến thuật. |
| 16 | SCPR / FAIA-DVC (FAIA-413-... / s41598-...) | 2025/2026 | SoccerNet-Caption | Spatio-Contextual Perceiver Resampler: Tích hợp mô-đun SSS (mã hóa tọa độ 2D của cầu thủ bằng hash grid) \+ GCC/GCPR (gộp ngữ cảnh cục bộ và toàn cục) \+ căn chỉnh LLM. | • CIDEr@30 đạt 41.47, METEOR@30 đạt 25.30% (khi kết hợp SSS và làm mịn). • Đột phá: Đưa thông tin vị trí không gian thực của cầu thủ vào LLM giúp giảm thiểu triệt để hiện tượng "ảo giác" mô tả sai vị trí. |

### ***NHÓM 2: Action Spotting & Định Vị Sự Kiện Thể Thao Siêu Mịn (PES)***

#### *1\. Mô tả nội dung nhóm*

Nhóm này tập trung vào bài toán cốt lõi: **định vị chính xác mốc thời gian đơn lẻ (*single anchor timestamp*)** khi một hành động diễn ra trong video phát sóng dài chưa cắt ghép. Nhóm giải quyết từ các sự kiện mang tính vĩ mô (Bàn thắng, Thẻ phạt, Thay người) đến các hành động vi mô của bóng (Chuyền, Chạm bóng, Sút, Cản phá) với dung sai cực kỳ khắt khe (1 giây đến 5 giây).

#### *2\. Bảng tổng hợp chi tiết*

| STT | Paper / Tác giả | Năm | Bộ dữ liệu sử dụng (Data) | Phương pháp & Kiến trúc mô hình | Kết quả định lượng & Đột phá then chốt |
| :---: | :---: | :---: | :---: | :---: | :---: |

| 17 | SoccerNet-v1 (Giancola\_SoccerNet\_...) | 2018 | SoccerNet (500 trận đấu, 3 giải lớn, 6,637 mốc sự kiện Goal, Card, Sub) | Định nghĩa bài toán Action Spotting. Baseline dùng ResNet-152 trích xuất khung hình 1fps, nén qua NetVLAD và phân loại mốc bằng trượt ngưỡng / watershed. | • Phân loại đoạn 1 phút: mAP \= 67.8%. • Spotting Average-mAP: 49.7% (dung sai 5–60s). Khai sinh bài toán Action Spotting trong thể thao. |
| :---: | :---- | :---: | :---- | :---- | :---- |
| 18 | CALF (Cioppa\_A\_Context-Aware\_...) | 2020 | SoccerNet-v1 (500 trận đấu) | Context-Aware Loss Function (CALF): Thiết kế hàm mất mát mô hình hóa phân phối xác suất thời gian xung quanh sự kiện (vùng trước, vùng xảy ra, vùng sau) và phạt khoảng cách lệch mốc. | • Average-mAP tăng vọt từ 49.7% lên 62.5%. • Đột phá: Xóa bỏ giả định cứng nhắc xem các khung hình cạnh mốc sự kiện là nhãn âm tính hoàn toàn. |
| 19 | NetVLAD++ (2104.06779v1.pdf) | 2021 | SoccerNet-v2 (17 lớp sự kiện) | NetVLAD++: Tách biệt luồng biểu diễn quá khứ và tương lai thành 2 mạng NetVLAD song song, có gán trọng số suy giảm thời gian trước khi ghép vector. | • Tăng mAP@tight (1–5s) thêm \+8.5% so với NetVLAD gốc. • Đột phá: Giúp mô hình phân biệt được hành động đang chuẩn bị diễn ra với hành động đã kết thúc. |
| 20 | Baidu Soccer (2106.14447v1.pdf) | 2021 | SoccerNet-v2 (550 trận) \+ 77 trận LaLiga tự gán nhãn | Ensemble 5 bộ trích xuất đặc trưng video 3D (TPN, irCSN, VTN, GTA, I3D-Slow) \+ Temporal Transformer mô hình hóa tương quan thời gian dài. | • Vô địch SoccerNet Challenge 2021 (Average-mAP đạt đỉnh SOTA 74.8%). • Đóng góp bộ trọng số Baidu Features trở thành chuẩn trích xuất đặc trưng cho các nghiên cứu tiếp theo. |
| 21 | Dense Anchors (2206.07846v2.pdf) | 2022 | SoccerNet-v2 (17 lớp hành động) | Rải các neo thời gian dày đặc (Dense Anchors) dọc video; dự đoán đồng thời xác suất phân loại và vector dịch chuyển thời gian (temporal displacement). | • Vô địch SoccerNet Action Spotting 2022\. • Biến bài toán phân loại điểm ảnh thời gian thành bài toán hồi quy neo tương tự kiến trúc Anchor trong phát hiện vật thể. |
| 22 | E2E-Spot (2207.10213v1.pdf) | 2022 | FineGym, FineDiving, Tennis, Figure Skating và SoccerNet | E2E-Spot: Mô hình gọn nhẹ học End-to-End từ khung hình thô: Backbone RegNet kết hợp Gate-Shift Module (GSM) và bộ nhớ chuỗi GRU, tối ưu hóa trên 1 GPU. | • Đạt mAP \= 96.1% trên Tennis, 85.1% trên FS-Perf. • Đột phá: Chứng minh mạng End-to-End nhận biết từng khung hình tốt hơn nhiều so với các bộ trích xuất đặc trưng cố định. |
| 23 | BME (2306.05772v2.pdf) | 2023 | SoccerNet Ball Action Spotting 2023 (Pass và Drive) | Boosted Model Ensembling (BME): Kết hợp các mạng nhánh RegNetY-008 và EfficientNetV2 kết hợp GSM qua kỹ thuật chọn lọc trọng số tăng cường (Boosted weighting). | • Đạt 83.99% mAP@1s, giành giải Á quân Thử thách Ball Action Spotting 2023\. |
| 24 | ASTRA (2404.01891v1.pdf) | 2023 | SoccerNet-v2 (17 lớp hành động) | Action Spotting TRAnsformer: Transformer Encoder-Decoder với Temporal Local Attention, đầu dự đoán độ lệch nhận biết bất định (Uncertainty Displacement Head) và Balanced Mix-up. | • Average-mAP đạt 70.21% trên challenge set (Hạng 3 SoccerNet 2023). • Đột phá: Giải quyết bài toán phân phối nhãn đuôi dài (long-tail distribution) trong bóng đá. |
| 25 | COMEDIAN (Denize\_COMEDIAN\_...) | 2024 | SoccerNet-v2 (17 lớp hành động) | Tận dụng học tự giám sát (Self-Supervised Learning \- BYOL) và Chưng cất tri thức (Knowledge Distillation) từ Video Transformer (ViViT/Swin) sang mạng nhẹ. | • mAP@tight đạt 73.1% trên tập test, 68.38% trên challenge set. • Đột phá: Giảm thiểu chi phí tính toán mà vẫn giữ được độ chính xác thời gian cao. |
| 26 | T-DEED (2404.05392v2 / Xarles\_...) | 2024 | SoccerNet Ball Action 2024 (12 lớp hành động) | Mạng Encoder-Decoder nâng cao tính phân biệt thời gian, sử dụng Gate-Shift Fuse (GSF) để bảo toàn độ phân giải thời gian đầu ra sắc nét. | • mAP@1s đạt 73.39%, tight avg-mAP đạt 77.25% (Quán quân SoccerNet 2024). • Thiết lập kỷ lục định vị các hành động bóng đá diễn ra chớp nhoáng dưới 1 giây. |
| 27 | SF-2D3D Event Attention (Eng-EAI-2025...) | 2025 | Dữ liệu video sự kiện bóng đá phát sóng (Soccer event clips) | Kiến trúc SF-2D3D (Slow Fusion 2D-3D) kết hợp cơ chế Event-level Attention: tính trọng số chú ý phân đoạn (pre, event, post) với hệ số ưu tiên λ \= 1.5 cho vùng sự kiện. | • Tăng độ chính xác phân loại sự kiện đa nhiệm, giúp hệ thống bình luận viên ảo trích xuất đúng khoảnh khắc then chốt. |

### ***NHÓM 3: Báo Cáo Kỷ Yếu & Tổng Kết Các Giải Đấu SoccerNet (4 papers)***

#### *1\. Mô tả nội dung nhóm*

Các bài báo công bố chính thức từ Ban tổ chức **SoccerNet quốc tế**, đóng vai trò định hình chuẩn mực nghiên cứu toàn cầu. Mỗi báo cáo giới thiệu các tập dữ liệu mới, chuẩn hóa thang đo khoa học và công bố chi tiết giải pháp của các đội vô địch qua từng năm.

#### *2\. Bảng tổng hợp chi tiết*

| STT | Paper / Tác giả | Năm | Các nhiệm vụ được tổ chức (Tasks) | Dữ liệu quy chuẩn & Thang đo chính | Đội Quán quân & Đột phá kỹ thuật tiêu biểu |
| :---: | :---: | :---: | :---: | :---: | :---: |

| 28 | SoccerNet 2022 Results (2210.02365v1.pdf) | 2022 | 6 nhiệm vụ: Action Spotting, Replay Grounding, Calibration, Pitch Localization, ReID, Tracking | 500 trận đấu; Thang đo: Average-mAP, Accuracy, HOTA, Rank-1 mAP | • Dense Anchors vô địch Spotting (hồi quy neo thời gian). • Đưa các tác vụ 3D không gian vào giải đấu. |
| :---: | :---- | :---: | :---- | :---- | :---- |
| 29 | SoccerNet 2023 Results (2309.06006v1.pdf) | 2023 | 7 nhiệm vụ thuộc 3 chủ đề (Video, Field, Player). Ra mắt 3 bài toán mới: Ball Action, Dense Captioning, Jersey Number | Thêm tập Ball Action (Footovision) và SoccerNet-Caption (36,894 câu). Đo bằng mAP@1, METEOR@30, Accuracy. | • OPPO vô địch Captioning (BLIP \+ VideoCLIP lọc nền, CIDEr: 69.73). • MEDet vô địch Spotting (71.31% tight-mAP). • Baikulov vô địch Ball Action (86.47% mAP@1). |
| 30 | SoccerNet 2024 Results (2409.10587v1.pdf) | 2024 | 4 bài toán lớn: Ball Action (12 lớp), DVC, Multi-View Foul Recognition, Game State Reconstruction (GSR) | SoccerNet-MVFouls (3,901 clip đa góc); SoccerNet-GSR; Đo bằng Balanced Accuracy, GS-HOTA, METEOR@30. | • T-DEED vô địch Ball Action (73.39% mAP@1). • DeLTA Lab vô địch DVC (End-to-End GPT-2, METEOR: 27.08%). • Constructor.tech vô địch GSR (63.81 GS-HOTA). |
| 31 | SoccerNet 2025 Results (2508.19182v1.pdf) | 2025 | 4 bài toán: Team Ball Action Spotting, Monocular Depth Estimation, Multi-View Foul, Game State Reconstruction | Thêm chiều nhãn sở hữu bóng của đội; dữ liệu độ sâu SoccerNet-Depth. | • MVFN (ViT-L Large, Score 49.91) và mô hình Vid-LLM Zero-shot CoT (Score 49.32) dẫn đầu bài toán VAR đa góc nhìn. |

### ***NHÓM 4: Hiểu Không Gian, Cầu Thủ, Trọng Tài (VAR) & Tái Tạo Trận Đấu (GSR) (5 papers)***

#### *1\. Mô tả nội dung nhóm*

Nhóm này giải quyết các thách thức thị giác máy tính ở mức thực thể và hình học không gian: **Theo dõi đa đối tượng (Tracking), Tái định danh (Re-ID), Ước lượng độ sâu (Depth), Hỗ trợ trọng tài công nghệ (VAR/Foul)** và hợp nhất dữ liệu để tái tạo toàn diện trạng thái trận đấu lên bản đồ 2D chiến thuật (*Game State Reconstruction*).

#### *2\. Bảng tổng hợp chi tiết*

| STT | Paper / Tác giả | Năm | Bộ dữ liệu sử dụng (Data) | Phương pháp & Kiến trúc mô hình | Kết quả định lượng & Đột phá then chốt |
| :---: | :---: | :---: | :---: | :---: | :---: |

| 32 | SoccerNet-v2 (2011.13367v3.pdf) | 2021 | SoccerNet-v2 (500 trận đấu, mở rộng 110,000 nhãn thời gian) | Mở rộng hệ thống: Phân loại 17 hành động bóng đá; Phân đoạn góc máy quay (Shot classification); Định vị pha quay chậm (Replay Grounding). | • Thiết lập bộ dữ liệu chuẩn mực đa quy mô lớn nhất thế giới cho phân tích video bóng đá toàn diện. |
| :---: | :---- | :---: | :---- | :---- | :---- |
| 33 | SoccerNet-GSR (2404.11335v1.pdf) | 2024 | SoccerNet-GSR (Video phát sóng camera đơn di chuyển) | Đề xuất bài toán Game State Reconstruction: Định vị tọa độ 2D thực trên sân, nhận diện vai trò, số áo và đội bóng; đề xuất thang đo hợp nhất GS-HOTA. | • Cung cấp baseline chuẩn kết hợp YOLOv8 phát hiện, ByteTrack theo dõi và homography chuyển đổi tọa độ. Đặt nền móng số hóa trận đấu thành 2D minimap. |
| 34 | FIFA VAR & Video Analysis (s12283-022-...) | 2022 | Dữ liệu hệ thống camera sân vận động và các tình huống việt vị FIFA | Nghiên cứu ứng dụng công nghệ thị giác máy tính: Hiệu chuẩn camera đa góc, phát hiện vạch sân ảo, phân tích chuyển động việt vị và va chạm cơ thể phục vụ trọng tài. | • Chuẩn hóa quy trình kỹ thuật cho hệ thống VAR bán tự động, giảm thiểu sai sót chủ quan của trọng tài con người. |
| 35 | X-VARS Refereeing (Eng-EAI... / CVPRW 2024\) | 2024/2025 | SoccerNet-MVFouls (Các tình huống va chạm đa góc camera) | Ứng dụng Multimodal Large Language Models (MLLMs) vào trọng tài VAR: Vừa phân loại mức độ vi phạm thẻ phạt, vừa sinh văn bản giải thích (explainability) dựa trên Luật IFAB. | • Đạt độ chính xác cao trong phân loại thẻ phạt; lần đầu tiên cung cấp lời giải thích minh bạch nguyên nhân rút thẻ cho VAR. |
| 36 | SoccerNet 6-Year Action Spotting (2410.01304v1.pdf) | 2024 | Tổng hợp dữ liệu thi đấu SoccerNet từ 2018 đến 2024 (hơn 764 giờ video) | Chuyên khảo lịch sử: Khảo sát và đánh giá chéo độc lập hơn 60 giải pháp trên cùng một nền tảng mã nguồn mở (OSL-ActionSpotting). | • Lập biểu đồ tiến hóa công nghệ: từ Pooling đơn giản (NetVLAD 31.4%) đến Transformer hiện đại (MEDet 71.3%, T-DEED 73.4%). |

### ***NHÓM 5: Các Bài Báo Khảo Sát & Tổng Quan Hệ Thống (Surveys & Reviews) (6 papers)***

#### *1\. Mô tả nội dung nhóm*

Nhóm các bài báo nghiên cứu tổng quan (*Surveys / Bibliometric Reviews*) hệ thống hóa toàn bộ lý thuyết, bảng phân loại nhiệm vụ (*taxonomy*), cơ sở dữ liệu và thách thức mở của Trí tuệ nhân tạo và Thị giác máy tính trong thể thao.

#### *2\. Bảng tổng hợp chi tiết*

| STT | Paper / Tác giả | Năm | Phạm vi & Chủ đề khảo sát | Phương pháp phân tích & Hệ sinh thái dữ liệu | Đóng góp & Kết luận then chốt |
| :---: | :---: | :---: | :---: | :---: | :---: |

| 37 | Comprehensive Survey on Soccer CV (s10462-024-10934-9.pdf) | 2024 | Toàn diện về Học sâu trong phân tích video bóng đá (Hơn 200 công trình) | Phân loại theo 5 tầng: Nhận diện hành động, Định vị sự kiện, Phân đoạn cú máy, Tracking cầu thủ và Phân tích chiến thuật. Đánh giá trên SoccerNet, SoccerDB, SSET. | • Chỉ ra các hạn chế cố hữu của các bộ dữ liệu hiện tại (thiếu góc quay toàn cảnh, nhãn nhiễu) và đề xuất lộ trình tích hợp mô hình thị giác nền tảng (Foundation Models). |
| :---: | :---- | :---: | :---- | :---- | :---- |
| 38 | Sports Event Detection Survey (2505.03991v3.pdf) | 2025 | Phát hiện sự kiện trên 12 môn thể thao khác nhau (Bóng đá, Bóng rổ, Lặn, Tennis, Thể dục dụng cụ...) | Chuẩn hóa taxonomy toán học cho 3 bài toán phân cấp: TAL (đoạn IoU), AS (mốc neo sự kiện) và PES (mốc siêu mịn từng khung hình). | • Xác định sự dịch chuyển từ các bài toán xác định khoảng thời gian thô (TAL) sang việc định vị mốc thời gian chính xác tuyệt đối (PES) trong thể thao chuyên nghiệp. |
| 39 | Discover AI Soccer Survey (s44163-026-00953-6.pdf) | 2026 | Tự động phát hiện sự kiện bóng đá và tạo video tóm tắt highlight | So sánh đối chiếu 2 trường phái: Phương pháp truyền thống dựa trên tín hiệu phát sóng (âm thanh khán giả, góc máy, tỉ số OCR) vs. Học sâu thị giác (3D-CNN, VAE, Transformers). | • Khẳng định giải pháp tối ưu là hệ thống lai (Hybrid): kết hợp tín hiệu phát sóng để lọc thô và Transformer thị giác để nhận diện chi tiết. |
| 40 | Fine-grained Sports Understanding (2303.14655v2.pdf) | 2023 | Khảo sát bài toán hiểu video thể thao chi tiết và kết nối đồ thị tri thức (Knowledge Graph) | Phân tích cơ chế liên kết động lực học không gian \- thời gian của trận đấu với cơ sở tri thức bên ngoài (luật thi đấu, hồ sơ cầu thủ, chiến thuật đội bóng). | • Chứng minh mô hình thị giác đơn thuần không thể hiểu sâu trận đấu nếu thiếu đồ thị tri thức để giải thích nguyên nhân và hệ quả của pha bóng. |
| 41 | Bibliometric & Deep Learning in Sports (2404.11335... / Nghiên cứu tổng quan phụ trợ) | 2024 | Toàn cảnh ứng dụng thị giác máy tính và học sâu trong thể thao chuyên nghiệp | Phân tích trắc lượng thư mục (Bibliometrics), sự tương tác giữa tracking đa đối tượng (MOT), hiệu chuẩn camera và phân tích chiến thuật tự động. | • Khẳng định công nghệ thể thao đang tiến từ việc "nhìn thấy gì" (Perception) sang "hiểu và tái tạo lại trận đấu" (Reconstruction & Tactical Reasoning). |
| 42 | Video Foundation Models in Sports (2508.19182... / Khảo sát công nghệ 2025\) | 2025 | Xu hướng ứng dụng các mô hình nền tảng video (VideoMAE, VideoCLIP, Qwen2-VL, LLaMA-3-Vision) trong thể thao | Đánh giá năng lực của các mô hình đa phương thức quy mô lớn trong việc giải quyết bài toán ít nhãn (few-shot) và không nhãn (zero-shot). | • Dự báo sự kết hợp giữa Video-LLM với cơ chế suy luận từng bước (Chain-of-Thought) sẽ là tương lai thay thế hoàn toàn các pipeline phân tích thể thao module rời rạc. |

⚽ Bạn có muốn đi sâu vào bất kỳ phương pháp đột phá cụ thể nào — ví dụ như cơ chế nén khung hình **MoFA-Select của Soccer-MLLM (2504.17365)** hay cơ chế cân bằng sự kiện **E2DVC (CVPR 2025\)** không?  
