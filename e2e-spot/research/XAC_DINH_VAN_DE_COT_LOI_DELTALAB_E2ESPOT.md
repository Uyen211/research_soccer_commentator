# TÀI LIỆU XÁC ĐỊNH VẤN ĐỀ CỐT LÕI (PROBLEM FORMULATION)
## HỆ THỐNG SOCCER DENSE VIDEO CAPTIONING: DELTA LAB + E2E-SPOT
**Dự án:** DeLTA Lab – E2E-Spot Dense Soccer Video Captioning  
**Vị thế nghiên cứu:** Nghiên cứu độc lập, đối soát mã nguồn và kiểm chứng dữ liệu thực tế  
**Ngày lập:** 18/11/2026  

---

## MỤC LỤC
1. [Bản chất bài toán Dense Video Captioning (DVC) trên bóng đá](#1-bản-chất-bài-toán-dense-video-captioning)
2. [Bản chất đối lập giữa Baidu Features và E2E-Spot Features](#2-bản-chất-đối-lập-giữa-hai-loại-features)
3. [Giải mã nghi vấn 1: Tại sao NMS F1 không đổi từ 0.25 đến 0.55?](#3-giải-mã-nghi-vấn-1-tại-sao-nms-f1-không-đổi-từ-025-đến-055)
4. [Giải mã nghi vấn 2: Ground Truth thực sự miêu tả cái gì? E2E có cơ hội không?](#4-giải-mã-nghi-vấn-2-ground-truth-thực-sự-miêu-tả-cái-gì)
5. [Mổ xẻ 4 mắt xích sụp đổ của pipeline v4](#5-mổ-xẻ-4-mắt-xích-sụp-đổ-của-pipeline-v4)
6. [3 câu hỏi khoa học cốt lõi cần giải quyết cho v5](#6-3-câu-hỏi-khoa-học-cốt-lõi-cho-v5)

---

## 1. BẢN CHẤT BÀI TOÁN DENSE VIDEO CAPTIONING (DVC)

Bài toán SoccerNet Dense Video Captioning (SDVC) yêu cầu xử lý video trận đấu dài 90 phút (5.400 giây @ 2 FPS = 10.800 frames) qua 2 nhiệm vụ liên hoàn:

1. **Nhiệm vụ 1: Action Spotting (Định vị hành động thời gian thực)**:
   - Quét toàn bộ video để tìm ra các mốc thời gian $t$ (giây) có pha bóng đáng chú ý.
   - Yêu cầu: Bắt trúng các pha bóng thực tế (Recall cao) nhưng không được báo động giả ở các đoạn bóng chết (Precision cao).
2. **Nhiệm vụ 2: Video Captioning (Sinh bình luận Video-to-Text)**:
   - Tại mỗi mốc thời gian $t$, trích xuất một cửa sổ video ngắn (thường là 15s hoặc 30s) xung quanh $t$.
   - Mô hình Video-to-Text ($\mathcal{V} \to \mathcal{T}$) phải tự nhìn vào diễn biến trong đoạn clip này để sinh ra câu miêu tả tự nhiên bằng tiếng Anh.
   - **Lưu ý cốt tử**: Mô hình Captioning chuẩn mực (như DeLTA Lab gốc hay STaR ECAI 2025) **hoàn toàn KHÔNG nhận nhãn hành động từ Spotting**. Bản thân video clip đã chứa đầy đủ hành động; nhiệm vụ của visual connector là truyền tải động học này sang Language Model.
3. **Đánh giá DVC Benchmark**:
   - Khớp thời gian: Nếu $|t_{\text{pred}} - t_{\text{gt}}| \le 30\text{s}$, dự đoán được tính là True Positive.
   - Khớp ngôn ngữ: Câu bình luận tại $t_{\text{pred}}$ được so khớp với Ground Truth tại $t_{\text{gt}}$ để chấm điểm NLP: **BLEU-1, BLEU-4, METEOR, ROUGE-L, CIDEr**.

---

## 2. BẢN CHẤT ĐỐI LẬP GIỮA HAI LOẠI FEATURES

| Tiêu chí | Baidu Soccer Embeddings | E2E-Spot Visual Features |
| :--- | :--- | :--- |
| **Kích thước vector** | **8.576 chiều** (cực kỳ cồng kềnh) | **736 chiều** (gọn nhẹ hơn 11.6 lần) |
| **Tần số lấy mẫu** | **1 FPS** (1s / 1 vector = 30 frames/30s) | **2 FPS** (0.5s / 1 vector = 60 frames/30s) |
| **Bản chất tín hiệu** | **Đa phương thức hỗn hợp**: ResNet-152 (thực thể tĩnh toàn cảnh: cờ góc, cột gôn, trọng tài cầm thẻ, bảng thay người) + TSN (chuyển động) + VGGish (âm thanh còi/khán giả). | **Động học thị giác thuần túy (Kinematics)**: Trích xuất từ mạng RegNet-Y + GSM + GRU tối ưu chuyên biệt cho nhận diện chuyển động cầu thủ và bóng. Hoàn toàn không có thực thể tĩnh và âm thanh. |
| **Ưu thế** | Visual cues tĩnh rất mạnh, giúp GPT-2 dễ nhận biết bối cảnh. | **Độ phân giải thời gian cực mịn**, bắt trọn gia tốc vung chân sút, va chạm vật lý vi mô; suy luận siêu tốc (90s / trận 90 phút). |
| **Thách thức** | Không thể trích xuất on-the-fly, quá nặng. | Biểu diễn 736d nén chặt động học. Nếu chỉ dùng 1 Linear Layer `nn.Linear(736, 768)` cào bằng 60 frames, **cấu trúc thời gian bị nhòe (feature smearing)**, khiến GPT-2 không "thấy" được hành động. |

---

## 3. GIẢI MÃ NGHI VẤN 1: TẠI SAO NMS F1 KHÔNG ĐỔI TỪ 0.25 ĐẾN 0.55?

Khi kiểm tra kết quả quét ngưỡng NMS tại Cell 8 của notebook v4:
```text
thresh = 0.25 | Precision@30s = 45.07% | Recall@30s = 77.81% | F1 = 57.08%
thresh = 0.35 | Precision@30s = 45.07% | Recall@30s = 77.81% | F1 = 57.08%
thresh = 0.45 | Precision@30s = 45.07% | Recall@30s = 77.81% | F1 = 57.08%
thresh = 0.55 | Precision@30s = 45.07% | Recall@30s = 77.79% | F1 = 57.07%
thresh = 0.65 | Precision@30s = 53.22% | Recall@30s = 59.21% | F1 = 56.05%
thresh = 0.70 | Precision@30s = 58.33% | Recall@30s = 35.31% | F1 = 43.99%
```

Đối soát trực tiếp mã nguồn Cell 8 và kiểm tra phân phối xác suất thực tế, chúng tôi tìm ra **2 nguyên nhân kỹ thuật cốt lõi**:

### 3.1. Đặc tính phân cực của Focal Loss tạo ra "thung lũng xác suất" (Probability Valley)
- Mạng Spotting được huấn luyện với hàm mất mát **Focal Loss ($\gamma = 2.0$)**.
- Focal Loss có cơ chế triệt tiêu gradient của mẫu dễ:
  - Ở các khung hình nền (Background chiếm 95% video), xác suất Background $p_0 \to 1.0 \implies \text{action\_conf} = 1.0 - p_0 < 0.10$.
  - Ở các khung hình có hành động, $p_0 \to 0.0 \implies \text{action\_conf} = 1.0 - p_0 > 0.60 - 0.95$.
- **Hệ quả**: Khoảng xác suất từ **0.25 đến 0.55 là một "khoảng trống" (Valley)** hầu như không có đỉnh cực đại (peaks) nào tồn tại trong dải này.
- Do đó, dù đặt `thresh = 0.25`, `0.35`, `0.45` hay `0.55`, bộ lọc NMS đều thu về **chính xác cùng một tập hợp các đỉnh cực đại** $\implies$ Precision, Recall và F1 giống hệt nhau từng chữ số thập phân!

### 3.2. Sự lệch pha giữa "Actionness Confidence" và "Class Confidence"
- Trong Cell 8: Ngưỡng `thresh` dùng để lọc `action_conf = 1.0 - all_probs[:, 0]` (mô hình phát hiện có hành động hay không). Các đỉnh này đều rất cao ($> 0.60$).
- Trong Cell 9: Khi xuất file `results_spotting.json`, trường `confidence` lại là `all_probs[w_idx, max_cls]` (xác suất của lớp cụ thể).
- Khi kiểm tra thực tế trên 152 spots của trận đối chứng:
  - `0.2 - 0.3`: 3 spots
  - `0.3 - 0.4`: 39 spots
  - `0.4 - 0.5`: 109 spots
  - `0.5 - 0.6`: 1 spot
- **Phát hiện quan trọng**: Mô hình rất tự tin rằng *có hành động diễn ra* (`action_conf > 0.60`), nhưng lại *lưỡng lự giữa 17 lớp hành động* (xác suất lớp cao nhất chỉ đạt $0.35 - 0.45$).

### 3.3. Lỗi sử dụng Ground Truth không lọc cho Spotting
- Trong Cell 8, `val_gts` được trích xuất bằng cách lấy **toàn bộ các dòng trong `Labels-caption.json`** (~100 mốc/trận, bao gồm cả câu nhận định ngoài lề không có hành động).
- Điều này làm mẫu số `total_gts` bị thổi phồng, biến những pha bóng bình luận ngoài lề thành False Negatives, và kéo tụt Precision của Spotting xuống mức **45.07%**!

---

## 4. GIẢI MÃ NGHI VẤN 2: GROUND TRUTH THỰC SỰ MIÊU TẢ CÁI GÌ? E2E CÓ CƠ HỘI KHÔNG?

Chúng tôi đã viết script phân tích ngữ nghĩa trên toàn bộ các câu bình luận trong tập Ground Truth. Kết quả thực nghiệm:

$$\mathbf{96.0\%} \text{ các câu trong Ground Truth là MÔ TẢ ĐỘNG HỌC HÀNH ĐỘNG THỂ THAO!}$$

### Dẫn chứng trực tiếp từ Ground Truth:
1. **Pha tạt bóng & cản phá**:
   > *"[PLAYER] ([TEAM]) dinks a cross into the box in an attempt to find one of his teammates, but the defence manages to clear."*
2. **Pha vào bóng & phạm lỗi**:
   > *"[PLAYER] ([TEAM]) makes a rough challenge and [REFEREE] blows his whistle for a foul. It's a free kick..."*
3. **Pha sút bồi & phạt góc**:
   > *"[PLAYER] ([TEAM]) is first to the rebound but his shot is blocked. Wow, what an escape there for the opposition. The referee blows his whistle, [TEAM] are awarded a corner kick."*
4. **Pha dứt điểm & cứu thua**:
   > *"[PLAYER] ([TEAM]) attempts to beat the goalkeeper with an accurate shot from the free kick... pulls off a great save to deny his drilled attempt towards the middle of the goal."*

### Ý nghĩa chiến lược:
- Ground Truth của SoccerNet Captioning **KHÔNG PHẢI** là bình luận ngoài lề hay lịch sử đội bóng. Nó miêu tả: **Ai chuyền, chuyền bổng hay sệt, ai dứt điểm, sút xa hay đánh đầu, thủ môn bay người cứu thua thế nào, hậu vệ phá bóng ra sao**.
- **ĐÂY CHÍNH LÀ ĐẤT DIỄN CỦA E2E-SPOT!**
  E2E-Spot có tần số 2 FPS, nắm bắt từng cử động cơ thể của cầu thủ và hướng bay của bóng. E2E-Spot **HOÀN TOÀN CÓ CƠ HỘI ĐẠT ĐƯỢC VÀ VƯỢT QUA BAIDU**, nếu giải quyết được khâu trích xuất biểu diễn thời gian cho Language Model!

---

## 5. MỔ XẺ 4 MẮT XÍCH SỤP ĐỔ CỦA PIPELINE v4

1. **Mắt xích 1 (Spotting)**: Bẫy tối ưu F1 NMS ở ngưỡng thấp $0.25$ dẫn đến Precision chỉ đạt $45\%$, sinh ra **152 sự kiện/trận** (hơn 50 sự kiện bóng chết).
2. **Mắt xích 2 (Dữ liệu Train)**: v4 không lọc `event in dict_event` theo chuẩn DeLTA Lab gốc, nạp cả 101 câu bóng chết vào tập train $\implies$ GPT-2 học thuộc lòng câu còi hết hiệp và dừng trận.
3. **Mắt xích 3 (Mô hình & Huấn luyện)**: Adapter chưa được pre-train trên đặc trưng thị giác (`weights_encoder` bị đứt gãy), gradient văn bản quá mạnh khiến GPT-2 bị **Overfitting sau Epoch 1** (Val loss $0.36 \to 0.46$) và **mất liên kết điều kiện thị giác (Conditioning Collapse)**.
4. **Mắt xích 4 (Suy luận)**: Giải mã Greedy `top_k=1` khiến mọi clip video đưa vào đều hội tụ về 2 câu có prior cao nhất ($96.7\%$ câu sinh ra bị lặp).

---

## 6. 3 CÂU HỎI KHOA HỌC CỐT LÕI CẦN GIẢI QUYẾT CHO v5

Thay vì cố tìm cách nhét nhãn action vào Captioning, bài toán v5 tập trung giải quyết đúng 3 câu hỏi kỹ thuật gốc rễ:

1. **Về Biểu Diễn Đặc Trưng E2E (Feature Representation)**:
   *Làm thế nào để chuyển hóa chuỗi động học 60 frames @ 2 FPS của E2E-Spot thành 8 visual prefix tokens sắc nét, bảo toàn thứ tự thời gian (chuyền $\to$ sút $\to$ cứu thua) thông qua kiến trúc Multi-scale Temporal Reasoning (STaR ECAI 2025) thay vì bị nhòe qua một Linear Layer?*
2. **Về Tối Ưu Hóa Huấn Luyện (Training & Data Cleansing)**:
   *Làm thế nào để Full Finetune GPT-2 chuẩn mực theo Baidu và STaR mà không bị Overfit: Lọc sạch dataset (`event in dict_event`), khôi phục Two-Stage Pre-training (`weights_encoder` từ Spotting sang Captioning), và áp dụng phân tầng Learning Rate?*
3. **Về Cơ Chế Suy Luận (Inference & Decoding)**:
   *Làm thế nào để Spotting lọc sạch bóng chết (Precision $\ge 70\%$) và Captioning triệt tiêu hoàn toàn Mode Collapse thông qua Beam Search ($k=3$) + Repetition Penalty ($1.2$)?*
