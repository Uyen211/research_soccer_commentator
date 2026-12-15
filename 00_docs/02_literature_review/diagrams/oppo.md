# GIẢI THÍCH CHI TIẾT TỪNG KHỐI TRONG SƠ ĐỒ KIẾN TRÚC OPPO (`oppo.drawio`)

Tài liệu này giải thích chi tiết và trực quan **từng khối một** có mặt trên sơ đồ kiến trúc [`oppo.drawio`](file:///d:/Study/AI/VNU-Lab/SoccerCommentator/model-nghien-cuu/literature_review/architectural_diagram/oppo.drawio) (Đội Quán quân SoccerNet 2023 Dense Video Captioning - bài báo `2411.00882v1.pdf`).

---

## 1. TỔNG QUAN HỆ THỐNG: 4 GIAI ĐOẠN LIÊN HOÀN

Toàn bộ hệ thống được chia làm 4 giai đoạn rõ ràng, các khối kết nối chặt chẽ và không có khối nào bị "treo":

```
[PHASE 01: ĐỊNH VỊ MỐC SỰ KIỆN] 
  Video 90 phút ──> Cửa sổ trượt ──> Lọc bóng chết ──> Mốc thời gian {t_i}
          │
          ▼ (Truyền các mốc thời gian t_i xuống)
[PHASE 02: MÃ HÓA 2 LUỒNG ĐẶC TRƯNG (DUAL-STREAM ENCODING)]
  ├─ [Luồng thị giác]: 32 frames ──> ViT ──> Temporal Emb ──> Perceiver Resampler ──> Compact Visual Latents (K, V)
  └─ [Luồng ngôn ngữ]: Text Prompt ("a soccer match...") ──> Text Encoder (BERT) ───> Language Tokens (Q)
          │                                                                                        │
          └───────────────────────────────────┬────────────────────────────────────────────────────┘
                                              ▼
[PHASE 03: BỘ GIẢI MÃ TRANSFORMER ĐA MÔ HÌNH SONG SONG (MULTI-MODEL DECODING)]
  Nhận Visual Latents (làm Key & Value) và Language Tokens (làm Query/Prompt), đưa vào 3 họ mô hình:
  ┌── 1. Modified BLIP (gồm 2 bản: ViT-Base & ViT-Large)
  ├── 2. BLIP-2 (bản ViT-Large)
  └── 3. Flamingo
  * Cơ chế bên trong mỗi Decoder:
    - Causal Masked Self-Attention: Tự hồi quy (autoregressive) chỉ nhìn các từ đã sinh phía trước (y_{<t}).
    - Cross-Attention: Nhận Visual Latents làm Key & Value để "soi" vào video khi dự đoán từ tiếp theo.
  ==> Đầu ra mỗi mô hình: Một câu bình luận hoàn chỉnh + Điểm số độ tin cậy (Confidence Score).
          │
          ▼ (Tập hợp các câu ứng viên {C_i} kèm điểm số)
[PHASE 04: HẬU XỬ LÝ LỌC & HỢP NHẤT BẰNG LLM]
  Khử trùng lặp trung tâm ──> VideoCLIP lọc nền (ngưỡng 0.875) ──> Vicuna-7B LLM viết lại câu ──> KẾT QUẢ CUỐI
```

---

# PHASE 01: ĐỊNH VỊ MỐC SỰ KIỆN TRÊN VIDEO 90 PHÚT (EVENT LOCALIZATION)

### 1. `Untrimmed Soccer Match` (`P1_V`)
- **Nó là gì:** File video gốc phát sóng trận bóng đá (dài 90 phút, độ phân giải 720p, 25 hình/giây).
- **Hoạt động như thế nào:** Là nguồn dữ liệu đầu vào duy nhất chưa hề được cắt gọt hay gán nhãn, truyền liên tục vào hệ thống để máy tự quét tìm tình huống.

### 2. `Multi-size Sliding Windows` (`P1_MSW`)
- **Nó là gì:** Cơ chế dùng nhiều chiếc "thước đo" thời gian với các độ dài ngắn khác nhau để trượt dọc theo 90 phút trận đấu.
- **Hoạt động như thế nào:** Máy quét video bằng các cửa sổ có nhiều kích cỡ khác nhau:
  - Cửa sổ ngắn (vài giây): Bắt các hành động diễn ra nhanh như sút bóng, phạm lỗi, trọng tài rút thẻ.
  - Cửa sổ dài (vài chục giây): Bắt các pha bóng kéo dài như dàn xếp ban bật, phản công từ sân nhà sang sân khách.

### 3. `Temporal Proposal Generation` (`P1_MOT`)
- **Nó là gì:** Khối phân tích chuyển động hình ảnh trong từng cửa sổ trượt.
- **Hoạt động như thế nào:** Đo tốc độ biến động giữa các khung hình liên tiếp. Đoạn nào hình ảnh biến động dữ dội (cầu thủ chạy nhanh, tranh cướp bóng, máy quay lia gấp) thì máy đánh dấu là *đoạn nghi vấn có hành động*.

### 4. `Proposal Classification` (`P1_CLS`)
- **Nó là gì:** Bộ lọc nhị phân giúp loại bỏ các đoạn "bóng chết".
- **Hoạt động như thế nào:** Nó xóa thẳng tay những đoạn vô nghĩa (cầu thủ đứng chờ giao bóng, bóng đi hết đường biên, máy quay lia lên khán đài). Giúp loại bỏ hầu hết thời gian chết của trận đấu.

### 5. `Candidate Event Timestamps` (`P1_CAND`)
- **Nó là gì:** Kết quả đầu ra của Phase 01: Danh sách các giây tâm điểm $\mathcal{P}_{\text{prop}} = \{t_1, t_2, \dots, t_M\}$ (ví dụ: giây $142s, 310s, 785s,...$).
- **Hoạt động như thế nào:** Danh sách các giây này được bắn thẳng xuống Phase 02 bằng mũi tên màu đỏ đậm (`e_p1_p2`) để làm mốc cắt video.

---

# PHASE 02: MÃ HÓA 2 LUỒNG ĐẶC TRƯNG THỊ GIÁC & NGÔN NGỮ (DUAL-STREAM ENCODING)

### [LUỒNG THỊ GIÁC - VISUAL STREAM (BÊN TRÁI)]

### 6. `32-frame Video Input` (`P2_V32`)
- **Nó là gì:** Đoạn clip 32 giây được cắt xung quanh mốc thời gian $t_i$.
- **Hoạt động như thế nào:** Nhận mốc $t_i$ từ Phase 01 (ví dụ $t_i = 100s$). Nó cắt đoạn $[t_i - 16s, t_i + 16s]$ (từ giây $84$ đến giây $116$). Cứ mỗi giây nó rút ra 1 khung hình $\rightarrow$ thu được đúng **32 khung hình**, kích thước $256 \times 256$ pixels.

### 7. `Vision Encoder (ViT)` (`P2_VIT`)
- **Nó là gì:** Mạng thị giác Vision Transformer (ViT-Base hoặc ViT-Large).
- **Hoạt động như thế nào:** Cắt mỗi khung hình thành các ô vuông nhỏ $16 \times 16$ pixels để "nhìn" các chi tiết (cầu thủ, màu áo, quả bóng) và biến 32 bức ảnh thành các vector đặc trưng không gian (Tensor: $[B \times 32, 256, D]$).

### 8. `Temporal Embedding` (`P2_TE`)
- **Nó là gì:** Lớp vector nhúng thứ tự thời gian 1D.
- **Hoạt động như thế nào:** ViT nguyên bản chỉ nhìn từng ảnh tĩnh riêng lẻ. Lớp này đánh số thứ tự từ 1 đến 32 cho các khung hình để mô hình hiểu được nhịp điệu thời gian (*chân vung lên sút TRƯỚC, bóng bay vào lưới SAU*). Tạo thành chuỗi **8192 visual tokens**.

### 9. `Perceiver Resampler` (`P2_RES`)
- **Nó là gì:** Khối nén đặc trưng thời gian (mượn từ kiến trúc DeepMind Flamingo).
- **Hoạt động như thế nào:** 8192 token là quá nhiều. Khối này tạo ra một số lượng nhỏ các vector cố định $N_{\text{query}}$ (ví dụ 32 vector) để thực hiện Cross-Attention "soi" vào toàn bộ 8192 token video, gạn lọc lấy những thông tin quan trọng nhất.
- **Đầu ra:** Các vector nén cô đọng **Compact Visual Latents** $[B, N_{\text{query}}, D]$, sẵn sàng làm **Key ($K$) và Value ($V$)** cho tầng Cross-Attention của các bộ giải mã ở Phase 03.

---

### [LUỒNG NGÔN NGỮ - LANGUAGE STREAM (BÊN PHẢI)]

### 10. `Text Prompt (Câu nhắc)` (`P2_PROMPT`)
- **Nó là gì:** Câu gợi ý dẫn dắt mở đầu: *"a soccer match video showing..."* (một đoạn video bóng đá cho thấy...).
- **Hoạt động như thế nào:** Đóng vai trò là chuỗi mồi nhử giúp định hướng phong cách và chủ đề bóng đá cho bộ giải mã.

### 11. `Text Encoder (BERT)` (`P2_BERT`)
- **Nó là gì:** Mô hình ngôn ngữ BERT-base nguyên bản đóng vai trò là Text Encoder.
- **Hoạt động như thế nào:** Nhận chuỗi chữ từ Prompt, phân tích ngữ pháp từ vựng và biến câu prompt thành các **Language Feature Tokens**, sẵn sàng nạp vào các bộ giải mã ở Phase 03.

---

# PHASE 03: BỘ GIẢI MÃ TRANSFORMER ĐA MÔ HÌNH CHẠY SONG SONG (MULTI-MODEL DECODING)

Đây là nơi hội tụ của cả 2 luồng: **Visual Latents** (từ Perceiver Resampler) và **Language Tokens** (từ BERT) để sinh ra câu bình luận.

### [KIẾN TRÚC BÊN TRONG CỦA BỘ GIẢI MÃ TRANSFORMER DECODER]

Mỗi mô hình sinh câu (BLIP, BLIP-2, Flamingo) đều sử dụng bộ giải mã Transformer với 2 cơ chế then chốt:

### 12. `Causal Masked Self-Attention` (`P3_SELF_ATTN`)
- **Nó là gì:** Tầng tự chú ý có mặt nạ nhân quả.
- **Hoạt động như thế nào:** 
  - Hoạt động theo cơ chế **tự hồi quy (autoregressive)**: chỉ cho phép từ đang chuẩn bị sinh được nhìn vào các từ đã sinh ra trước nó ($y_{<t}$) và câu prompt ban đầu.
  - Ngăn chặn tuyệt đối việc "nhìn trộm" các từ ở tương lai chưa được sinh ra.

### 13. `Multi-Head Cross-Attention Layer` (`P3_CROSS_ATTN`)
- **Nó là gì:** Tầng chú ý chéo - chiếc cầu nối quyết định giữa hình ảnh và chữ viết.
- **Hoạt động như thế nào:**
  - **Key ($K$) và Value ($V$):** Nhận trực tiếp các vector đặc trưng cô đọng từ **Perceiver Resampler** (Luồng thị giác).
  - **Query ($Q$):** Nhận chuỗi token từ ngữ đang chuẩn bị sinh (Luồng ngôn ngữ).
  - **Ý nghĩa:** Qua đó, mỗi khi dự đoán từ tiếp theo, bộ giải mã liên tục "soi" vào đặc trưng hành động của video để bảo đảm câu sinh ra bám sát hình ảnh thực tế (thấy áo đỏ thì nói Red team, thấy sút thì nói shoot).

### 14. `Feed-Forward & Language Prediction Head` (`P3_FFN_DEC`)
- **Nó là gì:** Tầng nơ-ron truyền thẳng và lớp tính xác suất từ vựng (Softmax).
- **Hoạt động như thế nào:** Chọn ra từ tiếng Anh có xác suất cao nhất trong từ điển để ghép thành câu hoàn chỉnh, đồng thời tính toán một **Confidence Score** cho câu đó.

---

### [3 DÒNG MÔ HÌNH CHẠY SONG SONG & BỂ CÂU ỨNG VIÊN]

OPPO không chỉ dùng một mô hình duy nhất mà huấn luyện song song 3 dòng mô hình khác nhau để tận dụng thế mạnh từ vựng của từng bên:

### 15. `1. Modified BLIP (Core Proposed)` (`P3_M_BLIP`)
- Gồm 2 phiên bản độc lập:
  - Bản dùng backbone **ViT-Base** kết hợp Perceiver Resampler $\rightarrow$ sinh câu $C_i^{\text{BLIP-B}}$ kèm Confidence Score.
  - Bản dùng backbone **ViT-Large** kết hợp Perceiver Resampler $\rightarrow$ sinh câu $C_i^{\text{BLIP-L}}$ kèm Confidence Score.

### 16. `2. BLIP-2 (ViT-Large Backbone)` (`P3_M_BLIP2`)
- Mô hình BLIP-2 tận dụng kiến trúc Q-Former thế hệ mới $\rightarrow$ sinh câu $C_i^{\text{BLIP-2}}$ kèm Confidence Score.

### 17. `3. Flamingo (Visual-Language Model)` (`P3_M_FLAM`)
- Mô hình Flamingo nổi tiếng với khả năng học ít mẫu (Few-shot learning) $\rightarrow$ sinh câu $C_i^{\text{Flamingo}}$ kèm Confidence Score.

### 18. `Multi-Model Candidate Pool` (`P3_POOL`)
- **Nó là gì:** Bể chứa tất cả các câu ứng viên tại mốc $t_i$.
- **Hoạt động như thế nào:** Cả 4 câu bình luận hoàn chỉnh kèm điểm tin cậy:
  $$\{(C_i^{\text{BLIP-B}}, \text{Score}_1), (C_i^{\text{BLIP-L}}, \text{Score}_2), (C_i^{\text{BLIP-2}}, \text{Score}_3), (C_i^{\text{Flamingo}}, \text{Score}_4)\}$$
  được gom trọn vẹn vào bể chứa này, sau đó bắn xuống Phase 04 qua mũi tên đỏ đậm (`e_p3_p4`) để lọc sạch phông nền và gộp câu.

---

# PHASE 04: HẬU XỬ LÝ LỌC PHÔNG NỀN & HỢP NHẤT BẰNG LLM (POST-PROCESSING & FUSION)

### 19. `Central De-duplication` (`P4_DEDUP`)
- **Nó là gì:** Thuật toán khử trùng lặp câu bình luận ở các giây lân cận.
- **Hoạt động như thế nào:** Do các cửa sổ trượt gối đầu lên nhau, một cú sút sẽ sinh ra 4 câu giống hệt nhau ở các giây liền kề ($140s, 142s, 144s, 146s$). Thuật toán đếm số câu trùng lặp, **chỉ giữ lại câu ở mốc chính giữa (median)** và xóa các câu ở 2 bên để định vị đúng tâm điểm pha bóng.

### 20. Cụm `VideoCLIP Background Filtering` (`P4_VCLIP_SWIM`)
- **`3x VideoCLIP Models` (`P4_VCLIP_ENS`):** Nhận cả đoạn clip 32 giây (từ `P2_V32` truyền xuống qua đường nét đứt) và câu bình luận vừa sinh ra để chấm điểm độ tương đồng thực sự giữa hình ảnh video và câu chữ.
- **`Ngưỡng chặn Score >= 0.875` (`P4_VCLIP_TH`):** Ngưỡng chặn tử thần: **Nếu điểm tương đồng < 0.875 thì XÓA SỔ HOÀN TOÀN cả mốc thời gian lẫn câu bình luận.** Bước này dọn sạch mọi câu do AI tự "nói bừa" ở các đoạn phông nền chết (+6.12% METEOR).

### 21. `Candidate Aggregation` (`P4_COMB`)
- **Nó là gì:** Cân bằng thang điểm tin cậy giữa các mô hình bằng thuật toán Grid Search:
  $$\text{Score}_{\text{final}} = w_1 \cdot \text{Score}_{\text{BLIP}} + w_2 \cdot \text{Score}_{\text{BLIP-2}} + w_3 \cdot \text{Score}_{\text{Flamingo}}$$

### 22. `Vicuna-7B LLM Semantic Fusion` (`P4_VICUNA`)
- **Nó là gì:** Mô hình ngôn ngữ lớn đóng vai trò **biên tập viên thể thao chuyên nghiệp**.
- **Hoạt động như thế nào:** Thay vì vứt bỏ các câu của mô hình khác, Vicuna-7B đọc tất cả các câu ứng viên của cùng mốc thời gian đó, chắt lọc các chi tiết hay (ví dụ: gộp pha phạt góc của mô hình A và pha thay người của mô hình B) và viết lại thành một câu duy nhất mượt mà, đầy đủ thông tin nhất.

### 23. `Final Dense Commentaries` (`P4_FINAL`)
- **Nó là gì:** Đầu ra cuối cùng: danh sách các cặp `(Mốc thời gian chính xác, Lời bình luận hoàn chỉnh)`, đưa đội OPPO lên ngôi Vô địch SoccerNet 2023 DVC với điểm số kỷ lục: **METEOR 26.66** và **CIDEr 69.73**.
