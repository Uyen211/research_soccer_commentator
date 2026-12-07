## **1. Trước hết: mình nghĩ bạn đang đặt đúng vấn đề, nhưng chưa nên chốt Q-Former**

Đọc báo cáo thực nghiệm V2, mình thấy có một điểm rất đáng chú ý: **E2E-Spot không hề yếu về khả năng biểu diễn hành động; vấn đề là cách biểu diễn của nó chưa chắc phù hợp trực tiếp với nhiệm vụ sinh ngôn ngữ.**

Các kết quả bạn đo được:

- E2E-Spot đạt Macro-F1 **0.6336** khi phân loại ba nhóm hành động, cao hơn Baidu **0.5053**.
- Nhưng Linear CKA giữa E2E-Spot và Baidu chỉ đạt **0.3510**, riêng nhóm `high_impact` là **0.2936**.
- E2E-Spot thay đổi nhanh theo thời gian; đặc trưng ở các frame liên tiếp có tính dao động rõ. Thí nghiệm cửa sổ thời gian cho thấy **20 giây, tương ứng 43 frame**, đạt Macro-F1 cao nhất là **0.7363**.
- Ghép thô E2E-Spot với Baidu còn làm giảm hiệu quả phân loại, nên tăng số chiều bằng cách nối feature chưa chắc giải quyết được vấn đề.&#x20;

  05_bao_cao_thuc_nghiem_v2_nb07_nb08.md



Tuy nhiên, mình muốn chất vấn một kết luận trong báo cáo: **CKA thấp với Baidu không đồng nghĩa trực tiếp với việc E2E-Spot cách xa không gian ngôn ngữ của GPT-2.** Baidu chỉ là một không gian thị giác đối chứng, không phải không gian ngữ nghĩa ngôn ngữ. Tương tự, tái dựng Baidu với cosine 0.8576 cũng không chứng minh E2E-Spot đã có ngữ nghĩa phù hợp để sinh caption.

Vì vậy, câu hỏi nghiên cứu nên được đặt rộng hơn:

> Làm thế nào chuyển một chuỗi biểu diễn video giàu thông tin động học, được học cho nhiệm vụ nhận diện thời điểm hành động, thành một chuỗi biểu diễn giàu thông tin sự kiện và ngữ nghĩa, đủ khả năng điều kiện hóa một mô hình ngôn ngữ tự hồi quy như GPT-2?

Đây là vấn đề lớn hơn việc ánh xạ `736D → 768D`. **Đổi số chiều không phải đổi ngữ nghĩa.**

## **2. Một phát hiện cần sửa về bản chất E2E-Spot**

Có một điểm mình muốn làm rõ trước khi đi vào các phương pháp.

Trong bài báo gốc *Spotting Temporally Precise, Fine-Grained Events in Video* (ECCV 2022), E2E-Spot không chỉ sử dụng một frame độc lập để nhận diện hành động.

Nó có hai thành phần:

1. **Spatial-temporal feature extractor (F):** RegNet-Y kết hợp Gate Shift Module (GSM), trích xuất đặc trưng từng frame, đồng thời khai thác khác biệt hình ảnh và chuyển động giữa các frame lân cận.
2. **Long-term temporal reasoning (G):** GRU xử lý chuỗi đặc trưng, xây dựng ngữ cảnh thời gian dài hơn và dự đoán sự kiện tại từng frame.&#x20;

   [image](https://www.google.com/s2/favicons?domain=https://www.ecva.net\&sz=32)

   European Computer Vision Association+2



[Heng Fan - Selected Publications](https://images.openai.com/static-rsc-4/jOSwiD5tcMKhm9UITKmoRqFNQePEGROj0EwOtN-4RTnMBdBUeWLySeo9-mBezTgQ6CPE_VnjdiM66KzAwx2TdAD0vmPhP7ROPPltiDEpJm-GDidqovHSyy5gEm14akY-RkChDXcxEjhixj_fb4uGTIdEgr8S5E0bLgHAkB1czMA?purpose=inline)

[hengfan2010.github.io](https://hengfan2010.github.io/publications.html?utm_source=chatgpt.com)

Do đó, với feature 736D mà bạn đang sử dụng (368 chiều GRU thuận và 368 chiều GRU nghịch theo thiết lập trong báo cáo), mình sẽ gọi nó là:

**Task-specific spatiotemporal action representation** — biểu diễn không-thời gian chuyên biệt cho nhận diện hành động.

Nó đã có thông tin về diễn biến thời gian, nhưng được tối ưu để phân biệt sự kiện và thời điểm sự kiện, chứ không được huấn luyện để mô tả quan hệ hành động bằng ngôn ngữ.

Hai nhiệm vụ này có mục tiêu khác nhau:

| Action spotting                  | Video captioning                           |
| -------------------------------- | ------------------------------------------ |
| Có sự kiện hay không?            | Điều gì đang diễn ra?                      |
| Sự kiện thuộc lớp nào?           | Chủ thể thực hiện hành động gì?            |
| Xảy ra vào thời điểm nào?        | Hành động phát triển theo trình tự nào?    |
| Phân biệt các thời điểm gần nhau | Tổ chức diễn biến thành một mô tả có nghĩa |

Điều này cũng giải thích tại sao một vector có khả năng phân biệt hành động rất tốt vẫn chưa chắc giúp GPT-2 tạo ra câu bình luận tốt.

## **3. Khảo sát các hướng nghiên cứu giải quyết bài toán**

Mình chia các hướng thành sáu nhóm. Điểm quan trọng là chúng giải quyết những phần khác nhau của vấn đề; không phải tất cả đều là những kiến trúc thay thế trực tiếp cho Q-Former.

### **3.1. Video–Language Representation Alignment: học căn chỉnh đặc trưng video với ngữ nghĩa ngôn ngữ**

Hướng nền tảng nên nghiên cứu

Đây là nhóm có mối liên hệ trực tiếp nhất với vấn đề của bạn.

Thay vì chỉ cố chuyển đổi một vector 736 chiều thành vector 768 chiều, phương pháp này học để video và câu mô tả tương ứng nằm gần nhau trong một không gian biểu diễn chung.

Ví dụ:

**Đầu vào video**

Chuỗi 43 vector E2E-Spot, mỗi vector 736D

1

2

3

4

5

6

7

…

**Video–Text Alignment**

Contrastive Learning / Matching / Language Supervision

**Video embedding**

Đặc trưng diễn biến sự kiện

**Text embedding**

Đặc trưng ý nghĩa câu mô tả

**Hai biểu diễn được học để tương ứng về ngữ nghĩa**

Video representation ↔ Caption semantics

Có ba công trình mình đặc biệt chú ý:

**A. VideoCLIP (EMNLP 2021)**

VideoCLIP — Xu et al., 2021.

- Học biểu diễn video và văn bản bằng contrastive learning.
- Căn chỉnh các cặp video–text có sự chồng lấn về thời gian.
- Sử dụng hard negative được truy xuất từ các ví dụ gần nhau, thay vì chỉ lấy mẫu âm ngẫu nhiên.
- Đánh giá trên video-text retrieval, VideoQA, action localization và action segmentation.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

  aclanthology.org



Điều mình thấy đáng học là **temporal correspondence**. Một mô tả không chỉ cần đúng với nội dung video nói chung, mà phải đúng với diễn biến trong cửa sổ thời gian tương ứng.

Áp dụng cho bạn: không chỉ so sánh feature của một sự kiện với toàn bộ caption dataset. Cần tạo cả positive pair và hard negative pair từ các thời điểm khác nhau, đặc biệt là những pha bóng dễ nhầm.

Ví dụ:

- Positive: video có pha dứt điểm → caption mô tả pha dứt điểm.
- Hard negative: video có pha chuyền bóng → caption mô tả một pha dứt điểm.
- Hard negative khác: hai video cùng có cầu thủ và bóng nhưng hành động diễn ra khác nhau.

**B. ActionCLIP (2021, công bố trên IEEE TNNLS năm 2025)**

ActionCLIP — Wang et al.

Thay vì xem mỗi lớp hành động là một nhãn số, ActionCLIP sử dụng chính mô tả ngôn ngữ của lớp hành động để xây dựng bài toán video–text matching.

Phương pháp đề xuất quy trình pre-train, adapt, fine-tune; tác giả báo cáo 83.8% Top-1 trên Kinetics-400 với ViT-B/16.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://april.zju.edu.cn\&sz=32)

april.zju.edu.cn+1



Điểm có thể áp dụng rất tốt:

Thay vì chỉ huấn luyện feature E2E để phân biệt:

```
0 = pass
1 = shot
2 = foul
3 = clearance
```

Ta cung cấp các mô tả ngôn ngữ tương ứng:

```
A player passes the ball to a teammate.
A player attempts a shot towards the goal.
A player commits a foul.
A defender clears the ball away.
```

Sau đó học để feature của video tương ứng với biểu diễn văn bản của hành động.

Như vậy, ta bắt đầu đưa ngữ nghĩa ngôn ngữ vào một representation vốn chỉ được tối ưu cho spotting.

**C. LocoMotion (ACCV 2024)**

Rất sát với vấn đề nghiên cứu

LocoMotion — Doughty, Thoker và Snoek.

Đây là công trình mình muốn bạn đọc kỹ nhất trong nhóm này.

Lý do: tác giả chỉ ra một vấn đề rất gần với tình huống của bạn. Nhiều video-language model được huấn luyện trên dữ liệu caption thiên về đối tượng và bối cảnh hình ảnh (*spatial-focused*), thay vì mô tả chuyển động và diễn biến theo thời gian (*motion-focused*). Điều đó khiến representation học được chưa thực sự nhạy với chuyển động.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com\&sz=32)

openaccess.thecvf.com+1



Cách họ giải quyết:

1. Tạo chuyển động tổng hợp cho một đối tượng trong video, thông qua dịch chuyển và xoay đối tượng theo thời gian.
2. Sinh caption mô tả chính các chuyển động đó từ tham số chuyển động đã biết.
3. Sử dụng paraphrasing để đa dạng hóa các động từ, diễn đạt từ những chuyển động cơ bản thành ngôn ngữ tự nhiên hơn.
4. Huấn luyện mô hình video–language bằng ba loại objective.

Ba objective đó là:

| Objective                                  | Mục đích                                        |
| ------------------------------------------ | ----------------------------------------------- |
| Video–Text Contrast                        | Căn chỉnh biểu diễn video và text               |
| Video–Text Matching                        | Phân biệt cặp video–text đúng và sai            |
| Video-Conditioned Masked Language Modeling | Dự đoán các token văn bản bị che dựa trên video |

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+1

Điểm đáng quan tâm nhất là kết quả ablation: việc đưa chuyển động tổng hợp vào video chưa đủ tạo ra cải thiện lớn; thay caption ban đầu bằng caption tập trung mô tả chuyển động có tác động rõ hơn; và verb-variation paraphrasing tiếp tục cải thiện khả năng biểu diễn.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org+2



Nguồn đọc:

[LocoMotion – ACCV 2024 (bài báo chính thức)](https://openaccess.thecvf.com/content/ACCV2024/html/Doughty_LocoMotion_Learning_Motion-Focused_Video-Language_Representations_ACCV_2024_paper.html?utm_source=chatgpt.com) · [Bản arXiv đầy đủ](https://arxiv.org/abs/2410.12018?utm_source=chatgpt.com).

**Nhận định của mình:** LocoMotion gợi ý một hướng nghiên cứu rất đáng thử với E2E-Spot: không nhất thiết phải thay đổi backbone đã trích xuất feature. Có thể giữ nguyên backbone, nhưng thay đổi cách học supervision để feature động học được ánh xạ sang ngôn ngữ mô tả chuyển động.

### **3.2. Query-based Temporal Aggregation: học cách chọn lọc và tổng hợp diễn biến thời gian**

Phù hợp trực tiếp với kiến trúc DeLTA-Lab

Nhóm này tập trung giải quyết việc một chuỗi feature liên tục biến đổi cần được tổng hợp thành một số token đại diện.

Các phương pháp đáng chú ý:

| Phương pháp          | Cơ chế                                           | Điểm mạnh / hạn chế                                            |
| -------------------- | ------------------------------------------------ | -------------------------------------------------------------- |
| Mean Pooling         | Trung bình toàn bộ frame                         | Rẻ, nhưng làm mất đỉnh và trình tự                             |
| Max Pooling          | Lấy giá trị cực đại từng chiều                   | Giữ tín hiệu nổi bật, mất quan hệ thời gian                    |
| NetVLAD              | Gom các feature theo cụm và residual             | Tóm tắt phân bố đặc trưng, không đảm bảo giữ thứ tự            |
| Temporal Transformer | Self-attention giữa các frame                    | Học quan hệ thời gian linh hoạt                                |
| Attention Pooling    | Học trọng số quan trọng của từng frame           | Nhẹ, thường chỉ tạo một hoặc vài biểu diễn                     |
| Q-Former             | Learnable queries cross-attend vào feature video | Tạo nhiều token nén, có thể chọn lọc thông tin theo từng query |

Điểm quan trọng: **Q-Former giải quyết vấn đề truy xuất và nén thông tin từ chuỗi feature, chứ không tự động tạo ra ngữ nghĩa ngôn ngữ.**

Ví dụ, nếu đầu vào chứa:

- Đội A triển khai bóng.
- Cầu thủ A tăng tốc.
- Bóng được chuyền về phía trước.
- Cầu thủ B dứt điểm.
- Thủ môn cản phá.

Q-Former có thể học cách lấy thông tin quan trọng từ các thời điểm khác nhau. Nhưng muốn biểu diễn đầu ra tương ứng với câu *A player shoots towards the goal but the goalkeeper makes a save*, nó vẫn cần được học thông qua supervision ngôn ngữ hoặc caption generation.

**Một công trình nền tảng: BLIP-2 (ICML 2023)**

BLIP-2 — Li et al.

BLIP-2 đưa ra Querying Transformer nhằm kết nối một visual encoder đóng băng với một language model đóng băng. Q-Former sử dụng các learnable query embeddings, self-attention giữa các query và cross-attention với visual features.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press+1



[Vision Embedding Comparison for Image Similarity Search: EfficientNet vs. ViT vs. VINO vs. CLIP vs. BLIP2 | Towards AI](https://images.openai.com/static-rsc-4/zF8hDOjlme459OC2uhXn60VJY1cvweSRsp1-k074BJn1o9ti9UD1r7gdzJgY0JXPK6qtLF116l9uszeqmXOSyTubfbAku9jtgaK1LG8kVfNOAd_zU6J99cVkayrqIBW0m1AWUpDiAdRaH4sNrJjxPJxXVKMreF_YSR3nSow02a0?purpose=inline)

[towardsai.com](https://towardsai.com/p/machine-learning/vision-embedding-comparison-for-image-similarity-search-efficientnet-vs-vit-vs-vino-vs-clip-vs-blip2?utm_source=chatgpt.com)

Ba objective của BLIP-2:

- **ITC (Image-Text Contrastive Learning):** học biểu diễn thị giác và ngôn ngữ có độ tương đồng cao khi cùng mô tả một nội dung.
- **ITM (Image-Text Matching):** học phân biệt một cặp thị giác–ngôn ngữ có thực sự tương ứng.
- **ITG (Image-grounded Text Generation):** học truy xuất thông tin thị giác cần thiết để sinh văn bản.

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press+1

Có một chi tiết đáng chú ý: BLIP-2 dùng 32 query có 768 chiều trong cấu hình được mô tả ở bài báo. Các query tạo ra một bottleneck có kích thước nhỏ hơn đáng kể so với visual features đầu vào. Nhưng hiệu quả của bottleneck phụ thuộc vào các objective huấn luyện kết hợp với nó.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.mlr.press\&sz=32)

proceedings.mlr.press



Đây chính là lý do mình không khuyên bạn chỉ thêm Q-Former rồi hy vọng nó tự học được ngữ nghĩa.

### **3.3. Semantic Knowledge Distillation: chưng cất ngữ nghĩa từ mô hình giáo viên**

Đáng cân nhắc khi dữ liệu caption ít

Hướng này giải quyết một bài toán khác: thay vì yêu cầu E2E-Spot tự khám phá ngữ nghĩa từ vài trăm caption, ta dùng một mô hình đã có khả năng hiểu video hoặc ngôn ngữ làm **teacher**, sau đó truyền tri thức sang adapter/student.

Ý tưởng tổng quát:

**Teacher model**

Video–Language model / Text encoder / Caption model

Tạo mục tiêu ngữ nghĩa từ video và caption

Knowledge distillation

**Student model**

E2E-Spot + Adapter / Query Resampler

Học tái tạo tri thức ngữ nghĩa từ feature 736D

**GPT-2 caption generation**

Có thể chưng cất theo nhiều cấp độ:

| Kiểu distillation | Student học điều gì?                                             |
| ----------------- | ---------------------------------------------------------------- |
| Feature-level     | Tái tạo embedding ngữ nghĩa của teacher                          |
| Similarity-level  | Tái tạo quan hệ tương đồng giữa các video/caption                |
| Logit-level       | Tái tạo phân phối xác suất trên các lớp hành động hoặc câu mô tả |
| Token-level       | Học phân phối xác suất từ tiếp theo của teacher                  |
| Hierarchical      | Học ngữ nghĩa ở cấp đối tượng, hành động và từ ngữ               |

Một hướng liên quan là *TeachText*, sử dụng tri thức từ nhiều không gian văn bản khác nhau để hướng dẫn biểu diễn video. Ý tưởng hữu ích ở đây là không nhất thiết chỉ dựa vào một embedding đích duy nhất; có thể truyền tri thức thông qua quan hệ tương đồng giữa nhiều ví dụ.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com\&sz=32)

openaccess.thecvf.com+1



Một công trình khác là *CapDistill* (2025), tập trung vào chưng cất tri thức phân cấp cho video captioning, với các cấp độ đối tượng, hành động và từ ngữ. Đây là hướng đáng theo dõi, dù mình chưa có đủ nội dung toàn văn để xác nhận chi tiết triển khai và kết quả thực nghiệm của bài báo.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.sciencedirect.com\&sz=32)

ScienceDirect



**Áp dụng vào E2E-Spot như thế nào?**

Giả sử có một teacher tạo ra embedding cho caption:

```
Video feature: [43, 736]
Caption: "A player passes the ball to his teammate."
Teacher text embedding: [D]
```

Adapter của bạn nhận chuỗi E2E-Spot và học để tạo ra biểu diễn tương ứng.

Nhưng mình không khuyên dùng duy nhất loss:

\\[ \mathcal{L}\_{distill}=\\|z\_{\text{student}}-z\_{\text{teacher}}\\|\_2^2 \\]

Vì nó có thể buộc student tái tạo embedding của teacher mà không giữ được những đặc điểm động học hữu ích cho việc phân biệt diễn biến. Thay vào đó, nên thử thêm **similarity distillation**: yêu cầu student bảo toàn quan hệ giữa một video với các caption đúng và caption gần nghĩa nhưng sai.

Ưu điểm của hướng này là tận dụng được tri thức pretrained, giảm gánh nặng học ngữ nghĩa từ đầu. Nhược điểm là student có thể kế thừa định kiến hoặc lỗi của teacher. Với dữ liệu bóng đá, teacher cũng có thể không hiểu những thuật ngữ bình luận chuyên biệt.

### **3.4. Discrete Motion Tokenization: biến chuyển động thành một bộ từ vựng rời rạc**

Hướng nghiên cứu mở rộng, chưa nên làm baseline đầu tiên

Đây là một cách tiếp cận thú vị hơn về mặt biểu diễn.

Thay vì đưa các vector liên tục 736D vào mô hình ngôn ngữ, ta học một bộ codebook để biến chuỗi feature thành các mã rời rạc:

\\[ f_t \in \mathbb{R}^{736} \longrightarrow q_t \in \\{1,2,\ldots,K\\} \\]

Khi đó, chuỗi vector đặc trưng trở thành một chuỗi motion token:

```
[12, 12, 07, 35, 35, 81, 16, 16, 04, ...]
```

Mỗi token đại diện cho một mẫu chuyển động hoặc một trạng thái trong không gian đặc trưng đã học.

Công trình đáng xem là MotionGPT (NeurIPS 2023).

MotionGPT sử dụng vector quantization để chuyển động cơ thể người thành các discrete motion tokens, sau đó xây dựng mô hình ngôn ngữ có khả năng xử lý cả motion và text.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://proceedings.neurips.cc\&sz=32)

proceedings.neurips.cc+1



[GitHub - OpenMotionLab/MotionGPT: \[NeurIPS 2023\] MotionGPT: Human Motion as a Foreign Language, a unified motion-language generation model using LLMs · GitHub](https://images.openai.com/static-rsc-4/jmmx9wY4ULX5vxJPMqv79Ay0hkNH9JvsmVlfYy0jDo1EpdsFDLlffUkqlV88fk3wwsyKzEFhJRBiNwkMvBmDaa9WlkX-Z1nzDkYaariy0ZULVK3qFEZdEa_6D597rZRsafUzgBSt31Xl5ZCCz2j0RQXqfsQReP6Dzgs9H1PD0yU?purpose=inline)

[github.com](https://github.com/OpenMotionLab/MotionGPT?utm_source=chatgpt.com)

Điểm thú vị khi liên hệ với E2E-Spot:

- Những mẫu chuyển động thường gặp có thể tạo thành các code riêng.
- Các chuỗi code có thể đại diện cho quá trình chuyển trạng thái của một pha bóng.
- Mô hình ngôn ngữ có thể học quan hệ giữa motion token và từ ngữ mô tả.

Tuy nhiên, cần phân biệt hai điều:

**Quantization không đồng nghĩa với semantic tokenization.**

Nếu chỉ áp dụng VQ-VAE lên 736D, các code có thể đơn thuần đại diện cho những cụm đặc trưng thống kê, góc máy hoặc trạng thái hình ảnh. Chúng không tự nhiên mang nghĩa "chuyền bóng", "dứt điểm" hay "cản phá".

Muốn có motion vocabulary mang ý nghĩa, cần bổ sung supervision từ caption, nhãn sự kiện hoặc các nhiệm vụ phân biệt chuỗi hành động.

Vì thế, mình xếp hướng này sau Q-Former/Perceiver và Video–Text Alignment. Nó có tiềm năng tạo một biểu diễn gọn, nhưng chi phí nghiên cứu và kiểm chứng lớn hơn.

### **3.5. Hierarchical and Multi-granular Representation: biểu diễn diễn biến ở nhiều cấp độ**

Đặc biệt phù hợp với dense captioning

Đây là hướng mình đánh giá rất cao đối với bài toán bình luận bóng đá.

Một caption không đơn thuần mô tả một hành động. Nó có thể mô tả cả một chuỗi sự kiện:

> Một cầu thủ triển khai bóng từ giữa sân, chuyền bóng cho đồng đội ở cánh phải, sau đó đồng đội thực hiện cú sút về phía khung thành.

Nếu gom tất cả 43 frame thành một vector duy nhất, các mốc chuyển tiếp và quan hệ trước–sau có nguy cơ bị mất.

Thay vào đó, có thể biểu diễn ở nhiều cấp:

| Cấp độ         | Nội dung                        |
| -------------- | ------------------------------- |
| Frame-level    | Đặc trưng tại từng thời điểm    |
| Local temporal | Một chuỗi hành động ngắn        |
| Event-level    | Cấu trúc chính của pha bóng     |
| Global context | Bối cảnh rộng hơn của diễn biến |

Một nghiên cứu rất đáng chú ý ở đây là **STaR – Multi-Granular Spatio-Temporal Reasoning for Long-Form Dense Video Captioning**, được công bố trong kỷ yếu ECAI 2025 và xuất bản trực tuyến năm 2026.

[5. 多模态融合与 VLM | Dive into Embodied AI](https://images.openai.com/static-rsc-4/Xi1HbFbP9BdZOaFxtXF-aEr2zPI3dVX6y2A4Z0b_CHu0QY2cK0o3QI9dqb3DmJbi71ZN-p-ow7Mx85w5MPTgbwZg4icITYrfd7K733qBEiP38SoB2LFA5BXUsmu3lVZjC3BJRqhPkBIphsSw381oTZ_EEaiy2weXOTeC8v3sdlw?purpose=inline)

[datawhalechina.github.io](https://datawhalechina.github.io/dive-into-embodied-ai/docs/foundations/vlm/multimodal_fusion_and_vlm?utm_source=chatgpt.com)

Thay vì chỉ sử dụng một vector thị giác đã pooling, STaR thiết kế các nhánh biểu diễn khác nhau cho ngữ cảnh toàn cục, ngữ cảnh cục bộ và thông tin vị trí. Tác giả sử dụng Perceiver Resampler với các latent queries để nén và tích hợp thông tin trước khi đưa vào GPT-2.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://journals.sagepub.com\&sz=32)

Sage Journals+1



Điểm đáng chú ý là bài báo không chỉ sử dụng một luồng feature video: nó còn khai thác thông tin vị trí cầu thủ và trạng thái trận đấu. Vì vậy, đây là một tham khảo về kiến trúc multi-granular, **không phải bằng chứng rằng chỉ cần dùng E2E-Spot là tái tạo được toàn bộ kết quả của STaR**.

Mình đặc biệt thích ý tưởng global–local của bài này vì nó có thể áp dụng mà không cần thay backbone:

- Local queries tập trung vào các thay đổi ngắn và mạnh.
- Global queries tập trung vào diễn biến kéo dài của pha bóng.
- Temporal queries học quan hệ giữa các giai đoạn trước và sau thời điểm bình luận.
- Các query cùng tạo thành một chuỗi token điều kiện hóa GPT-2.

Đây là một hướng kết hợp rất tự nhiên với feature E2E-Spot.

Mình cũng lưu ý rằng repository của STaR hiện được giới thiệu là sẽ công bố mã nguồn sau, nên có thể tham khảo kiến trúc trong paper nhưng chưa nên mặc định có thể tái sử dụng ngay một implementation hoàn chỉnh.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

bread-555/STaR: Dense Video Captioning · GitHub



### **3.6. So sánh các hướng theo đúng vấn đề của bạn**

Gộp lại, các nghiên cứu trên giải quyết ba nút thắt khác nhau:

1. **Biểu diễn thời gian:** làm thế nào tổng hợp 43 frame thành thông tin sự kiện có cấu trúc?
2. **Căn chỉnh ngữ nghĩa:** làm thế nào để các đặc trưng đó tương ứng với nội dung caption?
3. **Điều kiện hóa ngôn ngữ:** làm thế nào để GPT-2 sử dụng được biểu diễn video khi sinh từng token?

| Hướng                           | Giải quyết nút thắt nào?                                | Có nên thử?                       |
| ------------------------------- | ------------------------------------------------------- | --------------------------------- |
| Q-Former                        | Chọn lọc, nén chuỗi feature thành latent tokens         | Có                                |
| Perceiver Resampler             | Nén chuỗi dài thành latent tokens, dễ mở rộng nhiều cấp | Có                                |
| Temporal Transformer / TCN      | Học tương tác giữa các thời điểm trước khi nén          | Có, nên dùng bản nhẹ              |
| Video–Text Contrastive Learning | Căn chỉnh feature với nội dung caption                  | Rất nên                           |
| Video–Text Matching             | Học phân biệt video và caption đúng/sai                 | Nên thử sau                       |
| Semantic Knowledge Distillation | Truyền tri thức từ teacher sang student                 | Có thể thử khi có teacher phù hợp |
| VQ / Motion Tokenization        | Xây dựng bộ từ vựng chuyển động rời rạc                 | Để sau                            |

Một phân biệt quan trọng:

- Q-Former và Perceiver Resampler chủ yếu là **cơ chế kiến trúc**.
- Contrastive learning, matching, caption generation và distillation là **mục tiêu huấn luyện**.

Chúng không loại trừ lẫn nhau. Hoàn toàn có thể sử dụng Q-Former kết hợp Video–Text Contrastive Learning, rồi dùng caption generation loss để huấn luyện đầu ra tương thích với GPT-2.

Đó mới là hướng mình khuyến nghị.

## **4. Kiểm tra lại chính kiến trúc DeLTA-Lab: bạn không cần thay toàn bộ captioner**

Mình đã đối chiếu repository `gladuz/soccernet-caption-deltalab`, gồm README và các file liên quan đến video encoder, GPT-2 và quá trình huấn luyện.

Nguồn: [GitHub – soccernet-caption-deltalab](https://github.com/gladuz/soccernet-caption-deltalab?utm_source=chatgpt.com).

### **4.1. Cách DeLTA-Lab đang đưa feature vào GPT-2**

Theo README, kiến trúc được mô tả theo hướng BLIP-2:

- 8 trainable query tokens.
- Decoder Transformer 4 tầng, chiều 512 theo cấu hình được mô tả.
- GPT-2 làm language decoder.
- Cửa sổ mặc định 30 giây cho Baidu features.
- Có nhiều lựa chọn pooling, trong đó có Q-Former, NetVLAD, Transformer, AVG và MAX.&#x20;

  [image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

  GitHub+1



Nhưng khi xem đường đi trong mã nguồn GPT, có một chi tiết quan trọng hơn.

Video encoder nhận feature, sau đó projection sang kích thước embedding của GPT. Các video tokens được nối trực tiếp vào trước các token embedding của caption:

\\[ X\_{\text{GPT}} = [Z\_{\text{video}}; E\_{\text{text}}] \\]

Trong đó:

- \\(Z\_{\text{video}}\\): chuỗi video tokens sau encoder và projection.
- \\(E\_{\text{text}}\\): embedding của các token caption.
- GPT-2 nhận toàn bộ chuỗi kết hợp để dự đoán từ tiếp theo.

Đây là cơ chế **visual soft-prefix conditioning**, không phải một GPT-2 được bổ sung cross-attention riêng cho video.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



**Luồng xử lý trong GPT-2**

Video feature tokens

[B, K, 768]

Text token embeddings

[B, L, 768]

**Concatenate**

[Video Prefix ; Text Tokens]

**GPT-2 causal self-attention**

Video prefix cung cấp ngữ cảnh cho quá trình sinh caption

Điều này có ý nghĩa rất lớn đối với lựa chọn kiến trúc của bạn.

Bạn không nhất thiết phải biến E2E-Spot thành một vector giống hệt embedding của từ trong GPT-2. Bạn cần tạo ra các **soft tokens** sao cho GPT-2 có thể sử dụng chúng như ngữ cảnh thị giác khi sinh caption.

Đây là hai mục tiêu khác nhau:

- *Embedding alignment*: video embedding gần text embedding trong một không gian chung.
- *Prefix conditioning*: các vector video hoạt động hiệu quả như tiền tố điều kiện hóa cho GPT-2.

Có thể dùng cả hai, nhưng không nên nhầm chúng là một.

### **4.2. Vị trí cần can thiệp**

Đường đi trong mã nguồn hiện tại về cơ bản là:

```
Baidu features
      │
      ▼
VideoEncoder
      │
      ▼
Temporal Pooling
      │
      ▼
Projection
      │
      ▼
GPT-2 visual prefix
      │
      ▼
Caption generation
```

`VideoEncoder` có thể nhận chuỗi feature với kích thước đầu vào được cấu hình, và có nhiều lựa chọn pooling. Vì vậy, về mặt thiết kế, bạn có thể thay Baidu input bằng E2E-Spot mà vẫn giữ lại phần lớn cấu trúc GPT captioner.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



Có một điểm cần chú ý khi đọc code: README mô tả cấu hình query decoder 512 chiều, trong khi GPT-2 captioning path projection video sang `n_embd` của GPT-2. Vì vậy, không nên nhầm chiều trung gian của pooling với chiều cuối của GPT prefix; hãy kiểm tra đúng tensor shape tại đường forward mà bạn đang chạy.

Ngoài ra, đường huấn luyện GPT trong `main.py` sử dụng optimizer trên `model.parameters()`. Vì vậy, không nên mặc định GPT-2 được đóng băng trong cấu hình đó; cần kiểm tra chính xác cờ freeze và `requires_grad` của phiên bản chạy thực nghiệm.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



### **4.3. Một lựa chọn kiến trúc khác: Perceiver Resampler thay cho Q-Former**

Mình muốn đặt Q-Former và Perceiver Resampler cạnh nhau, thay vì mặc định Q-Former là lựa chọn duy nhất.

[BLIP-2とは？LLMと画像を統合するAI技術をやさしく解説！ – 体験型学習ブログ by zero to one](https://images.openai.com/static-rsc-4/hf-V_jd8CSqNBRYAbq4xjctxKncohcjoxiHAmHXjJ9sUTTre1UQfnvrJ2PUjqHumfY5PF9b-rx52vFxtHPNiydJKVMplZOuHFlQLQigNCSJ8nWzJh1Jz_-CboNhXo2JB2Ku2ovaC7UNTKkP0X9CAZoQrQfNIkLf4wNLNWmsjN1o?purpose=inline)

**Q-Former**

Query tokens tương tác với đầu vào thông qua cross-attention; có thể thiết kế các nhánh tương tác với text.

[Perceiver IO for General Purpose AI | AI Tutorial | Next Electronics](https://images.openai.com/static-rsc-4/k61R_GYwCXAHI_n7SZ-8kR-IzvjSmHUvdrTRnK3txG6sFxGaX8LQvyAL8Fu4vW9wp1iAvX92b7s1dHbPHxNrqRANxhu-YUpwzMaSXIVvutpIIfAMXBK2mtKshnoaDAbGJaV85NMktO9qFcl3DK0sPrpD5rkOHSEDdyttOvaZHf0?purpose=inline)

**Perceiver Resampler**

Learnable latent queries cross-attend vào chuỗi đầu vào, tạo số lượng latent đầu ra cố định.

| Tiêu chí                       | Q-Former                                          | Perceiver Resampler                                |
| ------------------------------ | ------------------------------------------------- | -------------------------------------------------- |
| Ý tưởng chính                  | Query-based feature extraction                    | Latent bottleneck                                  |
| Đầu ra                         | Một số query tokens                               | Một số latent tokens cố định                       |
| Khả năng kết hợp text          | Có thể thiết kế trực tiếp vào objective/attention | Thường cần module hoặc objective bổ sung           |
| Phù hợp với chuỗi video dài    | Có                                                | Có                                                 |
| Thích hợp làm prefix cho GPT-2 | Có                                                | Có                                                 |
| Điểm cần kiểm soát             | Độ phức tạp và cách huấn luyện query              | Việc latent có giữ đủ cấu trúc thời gian hay không |

Đối với bài toán này, mình không thấy lý do khoa học nào để mặc định Q-Former tốt hơn Perceiver Resampler. STaR cũng là một minh chứng rằng Perceiver Resampler có thể được sử dụng trong dense video captioning và tích hợp với GPT-2.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://journals.sagepub.com\&sz=32)

Sage Journals+1



## **5. Kiến trúc mình đề xuất cho E2E-Spot → GPT-2**

Mình sẽ không chọn phương án chỉ có `Linear(736, 768)`, cũng không chọn Q-Former đứng độc lập.

Phương án hợp lý nhất để bắt đầu là:

**Temporal Adapter + Query Resampler + Video–Text Alignment + GPT-2 Captioning.**

Cụ thể:

**1. E2E-Spot features**

# **43 × 736**

20 giây video · 43 frame · mỗi frame 736 chiều

**2. Feature Adapter**

LayerNorm → Linear Projection (736 → 768)

Temporal positional encoding

**3. Temporal Modeling**

Lightweight Temporal Transformer / TCN

Học tương tác giữa các frame, giữ diễn biến cục bộ và toàn cục

**4. Query-based Resampling**

**Q-Former hoặc Perceiver Resampler**

# **8 × 768**

8 latent/query tokens, mỗi token 768 chiều

**5. GPT-2 Visual Prefix**

[8 video tokens ; caption text tokens]

GPT-2 causal language modeling

**Generated football commentary**

### **5.1. Tại sao cần Temporal Adapter trước Q-Former?**

Mình không cho rằng cứ chiếu 736D lên 768D rồi đưa thẳng vào query resampler là đủ.

E2E-Spot có đặc điểm:

- Tần số 2.0833 FPS.
- Các vector liên tiếp thay đổi tương đối nhanh.
- Sự biến thiên tại mỗi frame có thể là một thay đổi quan trọng trong hoạt động, nhưng cũng có thể là dao động không có ý nghĩa ngữ nghĩa.
- Cửa sổ 20 giây được báo cáo là tối ưu hơn 30 giây trong thực nghiệm của bạn.&#x20;

  05_bao_cao_thuc_nghiem_v2_nb07_nb08.md



Vì vậy, Temporal Adapter có nhiệm vụ học quan hệ giữa các frame trước khi Q-Former thực hiện nén.

Một Temporal Transformer nhẹ là lựa chọn dễ kiểm chứng. TCN cũng đáng thử nếu bạn cần giảm chi phí tính toán.

Không nhất thiết phải thêm một Transformer lớn. Dữ liệu caption của bạn hiện tại không đủ để biện minh cho một bộ temporal encoder quá nặng.

### **5.2. Vì sao nên giữ nhiều query tokens thay vì chỉ một vector?**

Giả sử 8 query được huấn luyện tốt, chúng có thể học cách lấy những phần thông tin khác nhau từ chuỗi video.

Ví dụ về cách diễn giải mong muốn — không phải ý nghĩa được đảm bảo sẵn của từng query:

| Query | Nội dung có thể học     |
| ----- | ----------------------- |
| Q1    | Bối cảnh của pha bóng   |
| Q2    | Chuyển động của cầu thủ |
| Q3    | Diễn biến bóng          |
| Q4    | Hành động chính         |
| Q5    | Giai đoạn dẫn nhập      |
| Q6    | Kết quả hành động       |
| Q7    | Phản ứng sau sự kiện    |
| Q8    | Thông tin bổ trợ        |

Đây là một dạng latent factorization. Nhưng không nên gán cứng rằng Q1 là bối cảnh, Q2 là chuyển động... trừ khi bạn thiết kế supervision riêng cho từng query.

**Điểm quan trọng:** giữ cả chuỗi query output `[B, 8, 768]` làm prefix GPT-2, thay vì lấy mean của 8 query ngay sau resampler. Mean pooling sẽ làm giảm lợi thế của việc giữ nhiều latent tokens.

### **5.3. Phần quan trọng nhất: huấn luyện như thế nào để tạo ra ngữ nghĩa?**

Mình đề xuất kết hợp ba nhóm loss ban đầu, sau đó mở rộng nếu ablation chứng minh có ích.

**Loss 1 — Caption Generation Loss**

GPT-2 dự đoán caption dựa trên video prefix:

\\[ \mathcal{L}\_{cap} = -\sum\_{t=1}^{L} \log P(y_t\mid y\_{\<t},Z\_{\text{video}}) \\]

Đây là supervision trực tiếp nhất cho mục tiêu cuối cùng của hệ thống.

**Loss 2 — Video–Text Contrastive Loss**

Cho video embedding và caption embedding tương ứng một cặp positive. Các caption không tương ứng là negative.

\\[ \mathcal{L}\_{ITC} = -\log \frac{\exp(\operatorname{sim}(v_i,t_i)/\tau)} {\sum_j\exp(\operatorname{sim}(v_i,t_j)/\tau)} \\]

Mình đặc biệt khuyên bạn nghiên cứu cách tạo hard negatives:

- Một clip có pha chuyền bóng, caption nói về cú sút.
- Một clip có pha tranh chấp bóng, caption nói về pha phạm lỗi.
- Hai clip cùng có cầu thủ và bóng nhưng khác diễn biến hành động.

VideoCLIP và LocoMotion là hai tài liệu tốt để nghiên cứu cơ chế này.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

aclanthology.org+1



**Loss 3 — Event Classification Auxiliary Loss**

Dùng đầu ra adapter hoặc query features để dự đoán các nhóm sự kiện:

\\[ \mathcal{L}\_{event} = CE(\hat{c},c) \\]

Các nhãn có thể bắt đầu bằng chính bốn nhóm hiện có: `open_play`, `high_impact`, `set_piece`, `contextual`.

Mục tiêu không phải thay captioning bằng classification. Mục tiêu là duy trì sự phân biệt giữa các dạng sự kiện khi adapter bắt đầu học ngữ nghĩa ngôn ngữ.

Kết hợp:

\\[ \boxed{ \mathcal{L} = \lambda_1\mathcal{L}\_{cap} +\lambda_2\mathcal{L}\_{ITC} +\lambda_3\mathcal{L}\_{event} } \\]

Sau khi baseline ổn định, bạn có thể thêm:

- **ITM:** Video–Text Matching, học phân biệt cặp video–caption tương ứng hay không.
- **Temporal Order Loss:** phân biệt chuỗi diễn biến đúng thứ tự và chuỗi bị đảo trộn.
- **Distillation Loss:** học thêm từ teacher nếu tìm được mô hình video–language đủ phù hợp.

Không nên bật tất cả loss ngay từ đầu. Với số lượng mẫu hiện có, mô hình rất dễ học một tập hợp objective phức tạp nhưng không thực sự tổng quát hóa.

## **6. Một cải tiến đáng thử riêng cho dữ liệu SoccerNet của bạn: Pre-event và Post-event Queries**

Đây là phần mình thấy có thể tạo ra khác biệt thực nghiệm thú vị.

Báo cáo V2 cho thấy:

- `open_play` thiên về chuyển động trước thời điểm bình luận, với \\(\alpha=+0.0711\\).
- `high_impact` có \\(\alpha=+0.0178\\), gần cân bằng.
- `set_piece` có \\(\alpha=+0.0197\\), cũng gần cân bằng.
- Những mẫu `contextual` gần như không có hướng thời gian rõ ràng.&#x20;

  05_bao_cao_thuc_nghiem_v2_nb07_nb08.md



Điều đó gợi ý rằng không phải tất cả caption đều sử dụng thông tin quá khứ và tương lai theo cùng một cách.

Thay vì thiết kế tất cả query đều nhìn toàn bộ 43 frame giống nhau, bạn có thể nghiên cứu hai nhóm query:

**Temporal Query Groups**

**Pre-event**

# **Q₁–Q₄**

Tập trung vào [-10s, 0s]

Buildup, chuyền bóng, tiếp cận, triển khai pha bóng

**Post-event**

# **Q₅–Q₈**

Tập trung vào [0s, +10s]

Kết quả, phản ứng, bóng chết, tiếp tục trận đấu

**8 latent tokens**

Kết hợp thành video prefix cho GPT-2

Đây chỉ là thiết kế giả thuyết để ablation, không phải kết luận rằng mỗi nhóm query chắc chắn học được một chức năng riêng.

Mình muốn bạn so sánh:

1. 8 query cùng cross-attend vào toàn bộ 43 frame.
2. 4 pre-event queries và 4 post-event queries, mỗi nhóm có mask thời gian riêng.
3. 8 query cùng nhìn toàn chuỗi, nhưng được thêm temporal positional encoding để tự học sự khác biệt trước và sau.

Cách 1 là baseline. Cách 2 là inductive bias mạnh hơn. Cách 3 ít áp đặt hơn nhưng cần đủ dữ liệu để học.

Thêm một phép ablation cửa sổ `[-12s,+8s]` cũng hợp lý, bởi báo cáo V2 đã ghi nhận một số cửa sổ thiên quá khứ có kết quả tốt hơn thiên tương lai, dù cửa sổ đối xứng 20 giây vẫn là lựa chọn tốt nhất trên phép đo tổng thể.&#x20;

05_bao_cao_thuc_nghiem_v2_nb07_nb08.md



## **7. Điều cần cẩn thận: E2E-Spot không thể cung cấp mọi thông tin để viết caption**

Có một giới hạn mà mình muốn nhấn mạnh trước khi bạn triển khai.

E2E-Spot được tối ưu cho nhận diện và định vị sự kiện. Vì thế, ngay cả khi adapter chuyển đổi tốt feature của nó thành biểu diễn ngữ nghĩa, vẫn có những nội dung mà feature đó có thể không chứa đủ thông tin:

| Thông tin caption cần                   | E2E-Spot có thể đáp ứng? |
| --------------------------------------- | ------------------------ |
| Có một pha chuyền bóng                  | Có cơ sở để học          |
| Diễn biến chuyển động trước/sau sự kiện | Có cơ sở để học          |
| Có hành động dứt điểm hay tranh chấp    | Có cơ sở để học          |
| Tên cầu thủ cụ thể                      | Không nên kỳ vọng        |
| Cầu thủ thuộc đội nào                   | Không đảm bảo            |
| Số áo, danh tính cầu thủ                | Không đảm bảo            |
| Thông tin trên bảng tỷ số               | Không đảm bảo            |
| Khán giả, bình luận ngoài sân           | Có thể thiếu thông tin   |

Nếu mục tiêu là mô tả chính xác diễn biến hành động, E2E-Spot có thể là một nguồn feature tốt. Nhưng nếu muốn tạo bình luận đầy đủ như người thật, bạn có thể cần một nhánh appearance/position riêng, thông tin đội hình hoặc metadata trận đấu.

Điều này cũng được thể hiện trong hướng thiết kế của STaR: tác giả bổ sung thông tin vị trí cầu thủ và bối cảnh trận đấu, thay vì chỉ phụ thuộc vào video representation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://journals.sagepub.com\&sz=32)

Sage Journals



Đừng yêu cầu một bộ feature động học trả lời những câu hỏi mà nó chưa từng được huấn luyện để trả lời. Một chú hamster chạy nhanh không có nghĩa là nó nhớ được bảng tỷ số. :))

## **8. Kế hoạch thực nghiệm mình khuyên bạn triển khai**

Với dữ liệu hiện tại, mình sẽ không triển khai một kiến trúc phức tạp ngay. Bạn có 395 sự kiện, trong đó chỉ 255 mẫu train và 140 mẫu test theo match-level split. Đây là lượng dữ liệu khá hạn chế để huấn luyện một mô hình video-language lớn.&#x20;

05_bao_cao_thuc_nghiem_v2_nb07_nb08.md



Mình đề xuất thứ tự như sau:

### **Giai đoạn 1 — Establish baseline**

Giữ nguyên caption decoder và thay nguồn feature:

| Thí nghiệm | Feature processing                | Mục đích                     |
| ---------- | --------------------------------- | ---------------------------- |
| B0         | Baidu + pooling hiện tại          | Baseline gốc                 |
| B1         | E2E + Linear Projection + AVG     | Baseline đơn giản            |
| B2         | E2E + Linear Projection + MAX     | Kiểm tra tín hiệu nổi bật    |
| B3         | E2E + Linear Projection + NetVLAD | So sánh với pooling hiện tại |

Điều kiện quan trọng là giữ các yếu tố khác giống nhau: dữ liệu, cách chia tập, tokenizer, quá trình huấn luyện, decoding và metric.

### **Giai đoạn 2 — Thử nghiệm các kiến trúc temporal aggregation**

| Thí nghiệm | Kiến trúc                      | Câu hỏi cần trả lời                                           |
| ---------- | ------------------------------ | ------------------------------------------------------------- |
| T1         | Temporal TCN + AVG/MAX         | Có cần học temporal dynamics trước pooling không?             |
| T2         | Temporal Transformer + AVG/MAX | Attention giữa các frame có ích không?                        |
| T3         | Q-Former, 8 queries            | Query pooling có tốt hơn pooling thông thường không?          |
| T4         | Perceiver Resampler, 8 latents | Latent bottleneck có hiệu quả tương đương hoặc tốt hơn không? |

Ở giai đoạn này, giữ GPT-2 và cách huấn luyện tương đối ổn định. Đừng đồng thời thay cả backbone, pooling, decoder và loss, bởi khi kết quả tăng hoặc giảm bạn sẽ không biết nguyên nhân đến từ đâu.

### **Giai đoạn 3 — Thử nghiệm semantic alignment**

Đây mới là giai đoạn mình kỳ vọng có cải thiện đáng kể.

| Thí nghiệm | Objective                         | Ý nghĩa                                             |
| ---------- | --------------------------------- | --------------------------------------------------- |
| S1         | Caption CE                        | Kiểm tra khả năng tự học ngữ nghĩa qua sinh văn bản |
| S2         | Caption CE + ITC                  | Thêm căn chỉnh video–text                           |
| S3         | Caption CE + ITC + Event CE       | Bổ sung supervision cấp sự kiện                     |
| S4         | Caption CE + ITC + ITM + Event CE | Kiểm tra lợi ích của matching                       |
| S5         | S4 + Temporal Order               | Kiểm tra khả năng hiểu trình tự diễn biến           |

Mình sẽ ưu tiên S2 và S3 trước. Nếu chúng cho kết quả tốt, mới đầu tư vào các objective phức tạp hơn.

### **Giai đoạn 4 — Ablation temporal queries**

Sau khi tìm được phương án aggregation tốt nhất, thử:

- 4, 8 và 16 query tokens.
- Query nhìn toàn bộ chuỗi so với query tách pre-event/post-event.
- Cửa sổ 16s, 20s và 30s.
- Cửa sổ `[-10s,+10s]` so với `[-12s,+8s]`.

Báo cáo V2 đã đưa ra căn cứ tốt để chọn 20 giây làm điểm bắt đầu, nhưng hãy tiếp tục kiểm chứng trên chính tác vụ caption generation. Macro-F1 phân loại sự kiện không thể thay thế METEOR hoặc CIDEr.

### **Giai đoạn 5 — Đánh giá**

Không nên chỉ dựa vào một metric.

| Nhóm đánh giá              | Metric                                                        |
| -------------------------- | ------------------------------------------------------------- |
| Chất lượng caption         | METEOR, CIDEr, BLEU, ROUGE                                    |
| Nhận diện nội dung sự kiện | Macro-F1, Accuracy                                            |
| Video–text alignment       | Recall\@1, Recall\@5                                          |
| Khả năng giữ diễn biến     | Temporal/order accuracy, kiểm tra tính đúng đắn của hành động |
| Tổng quát hóa              | Kết quả trên các trận đấu chưa xuất hiện trong train          |

Tiếp tục giữ match-level split để tránh hiện tượng mô hình ghi nhớ màu áo, sân vận động và góc máy. Chia ngẫu nhiên theo từng sự kiện sẽ khiến kết quả dễ bị lạc quan giả tạo.

**Chiến lược huấn luyện:** đóng băng E2E-Spot backbone; trước tiên huấn luyện adapter và query resampler. Sau đó huấn luyện GPT-2 với caption loss, có thể dùng LoRA hoặc fine-tune có kiểm soát. So sánh cả chế độ đóng băng GPT-2 và fine-tune GPT-2, thay vì mặc định một chế độ là tốt nhất. Với dữ liệu nhỏ, tránh huấn luyện lại cả E2E backbone từ đầu.

## **9. Những công trình mình ưu tiên đọc**

Mình sắp theo mức độ gần với nút thắt bạn đang giải quyết, không phải theo thứ tự xuất bản.

| Ưu tiên | Công trình                         | Nên đọc để tìm hiểu                                                 |
| ------- | ---------------------------------- | ------------------------------------------------------------------- |
| 1       | **LocoMotion – ACCV 2024**         | Motion-focused video–language alignment, motion caption supervision |
| 2       | **BLIP-2 – ICML 2023**             | Q-Former, query bottleneck, các objective ITC/ITM/ITG               |
| 3       | **VideoCLIP – EMNLP 2021**         | Temporal contrastive learning, hard negatives                       |
| 4       | **STaR – ECAI 2025 / online 2026** | Multi-granular video representation, Perceiver Resampler, GPT-2     |
| 5       | **ActionCLIP – TNNLS 2025**        | Biểu diễn hành động được supervision bằng ngôn ngữ                  |
| 6       | **MotionGPT – NeurIPS 2023**       | Discrete motion tokens và motion-language modeling                  |
| 7       | **TeachText / CapDistill**         | Knowledge distillation và hierarchical semantic supervision         |

Nguồn đọc:

- [LocoMotion – ACCV 2024](https://openaccess.thecvf.com/content/ACCV2024/html/Doughty_LocoMotion_Learning_Motion-Focused_Video-Language_Representations_ACCV_2024_paper.html?utm_source=chatgpt.com) · [Full paper](https://arxiv.org/abs/2410.12018?utm_source=chatgpt.com)
- [BLIP-2](https://proceedings.mlr.press/v202/li23q/li23q.pdf?utm_source=chatgpt.com) · [Paper](https://proceedings.mlr.press/v202/li23q/li23q.pdf?utm_source=chatgpt.com)
- [VideoCLIP – ACL Anthology](https://aclanthology.org/2021.emnlp-main.544/?utm_source=chatgpt.com)
- [STaR – Full paper](https://journals.sagepub.com/doi/full/10.3233/FAIA251078?utm_source=chatgpt.com)
- [ActionCLIP](https://april.zju.edu.cn/wp-content/papercite-data/pdf/wang2025aclip.pdf?utm_source=chatgpt.com)
- [MotionGPT – NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3fbf0c1ea0716c03dea93bb6be78dd6f-Abstract-Conference.html?utm_source=chatgpt.com)
- [TeachText](https://openaccess.thecvf.com/content/ICCV2021/papers/Croitoru_TeachText_CrossModal_Generalized_Distillation_for_Text-Video_Retrieval_ICCV_2021_paper.pdf?utm_source=chatgpt.com) · [CapDistill](https://www.sciencedirect.com/science/article/pii/S0031320325008532?utm_source=chatgpt.com)

## **10. Kết luận: Có nên chỉ dùng Q-Former không?**

Khuyến nghị của mình

**Không. Mình khuyên dùng Q-Former hoặc Perceiver Resampler làm thành phần tổng hợp temporal feature, nhưng phải kết hợp với semantic supervision.**

Lý do:

- Q-Former giải quyết việc chọn lọc và nén chuỗi feature.
- Temporal Adapter xử lý quan hệ giữa các frame.
- Video–Text Alignment dạy feature video tương ứng với ngữ nghĩa caption.
- Caption Generation Loss dạy GPT-2 cách sử dụng các video tokens để sinh ngôn ngữ.

Trong hai lựa chọn Q-Former và Perceiver, mình nghiêng về **Q-Former làm baseline đầu tiên**, bởi DeLTA-Lab đã có sẵn lựa chọn pooling theo hướng này. Sau đó dùng Perceiver Resampler làm đối chứng kiến trúc. Không nên xây dựng lại từ đầu khi repo đã có một phần cơ sở để thử nghiệm.

**Phương án ưu tiên**

# **E2E-Spot → Temporal Adapter → Q-Former → GPT-2**

**Huấn luyện bằng:**

- Caption Generation Loss
- Video–Text Contrastive Loss
- Auxiliary Event Classification Loss

**Thông số khởi đầu:**

- Input: `43 × 736`
- Window: `20s`
- Query tokens: `8`
- Output: `8 × 768`
- GPT-2: visual soft-prefix conditioning

Mình muốn nhấn mạnh một điều về mặt nghiên cứu: **đừng đặt mục tiêu chứng minh Q-Former chuyển được 736D thành 768D. Hãy đặt mục tiêu chứng minh một bộ chuyển đổi temporal-to-semantic giúp feature chuyên biệt cho action spotting trở thành biểu diễn điều kiện hóa ngôn ngữ hiệu quả hơn.**

Đó mới là đóng góp có ý nghĩa.

Và có một giả thuyết nghiên cứu khá đẹp có thể phát triển từ đây:

> *Can motion-specialized video representations be transformed into language-grounded event representations through query-based temporal aggregation and motion-aware cross-modal alignment, without retraining the original action spotting backbone?*

Nói cách khác, bạn đang tìm cách biến một mô hình vốn giỏi nhận ra **khi nào hành động xảy ra** thành một hệ thống có thể diễn đạt **điều gì đã diễn ra và diễn biến ấy có ý nghĩa gì**.

Đây là hướng đáng làm hơn việc chỉ thay một lớp Linear rồi mong GPT-2 tự hiểu được bóng đá.