> From: https://chatgpt.com/c/6afd5fc4-9b3c-83ec-858e-86be4a7e12cb

# you asked

message time: 2026-11-18 15:20:30

bạn biết cái repo deltalab soccernet caption. thì đại loại là nó sử dụng baidu feature làm vector đầu vào nhưng có vấn đề là model baidu trích xuất video vector feature khá là nặng và mình tìm hiểu thì có một paper 2207 e2e spot sử dụng regnet-y gsm bi-gru khá nhẹ, tối ưu độ trễ 0.3ms, kết quả trong bài toán action spotting còn cao hơn baidu. nên là mình thử nghiệm thay đầu vào deltalab bằng e2e spot feature, thì kết quả gặp cái vấn đề đại loại là kiểu nhánh spotting thì tốt nhưng captioning thì chưa tốt lắm, chắc tại vốn dĩ bản chất vector feature của e2e nó tối ưu cho bài toán action spotting còn baidu nó nhiều chiều hơn nó có đặc trưng nhiều góc độ hơn. Thì mình đang muốn thêm vào kiến trúc mô hình của deltalab nhánh captioning một cái gì đó có tác dụng là đưa cái vector feature e2e nó chuyển sang đặc trưng phù hợp cho captioning hơn, có vẻ mỗi cái 8 query kia không đủ để làm điều đó. Mình mong không phải chỉnh từ tận e2e spot thế hơi tốn tài nguyên. Theo bạn nên cải tiến như nào, trước tiên bạn hãy đặt lại vấn đề mình đưa ra. sau đó tìm giải pháp theo một cách gọi là từ khóa diện rộng nghĩa là có thể là không chỉ trong soccernet hay nhánh video, nó chỉ đơn thuần là một cái giải pháp có mặt tương ứng với vấn đề có thể giải quyết (ví dụ như khi tác giả làm cái deltalab này người ta đặt ra vấn đề và tìm ra giải pháp blip vốn chẳng thực sự thuộc về lĩnh vực đó, mà nó vốn chỉ cho ảnh tĩnh thôi), mục đích của mình là muốn bạn tìm các giải pháp khả thi tốt nhất để đưa vào đây. nếu đc mình muốn 1. cải tiến recall của spotting 2. cải tiến toàn bộ captioining. Tìm kiếm trên mạng kết quả trả về mình muốn là 1. trình bày lại vấn đề 2. literavire các giải pháp (một cái bảng thôi không cần dài dòng) 3. phân tích bài toán đặt ra và phân tích các giải pháp => giải pháp nên áp dụng (ngắn gọn trọng tâm)

---

# chatgpt response

Mình sẽ đối chiếu kiến trúc và metric v4 trước, rồi rà literature theo các hướng rộng hơn video captioning: **feature adaptation, representation enrichment, cross-modal alignment, temporal attention và multi-task learning**. Mình sẽ tách rõ giải pháp nào xử lý được thiếu ngữ nghĩa của feature, giải pháp nào chỉ tăng recall spotting, và ưu tiên phương án không phải huấn luyện lại E2E-Spot.

Từ số liệu v4 đã có một dấu hiệu khá rõ: **spotting không hề sụp**, nhưng captioning giảm mạnh hơn nhiều. BLEU-4 từ `0.2506` xuống `0.1404`, ROUGE-L từ `0.3802` xuống `0.1785`; trong khi mAP\@30s là `0.4380`, cao hơn NetVLAD baseline `0.4240`\. Vì vậy mình sẽ không gộp hai vấn đề thành “feature E2E yếu”: cần tách **khả năng nhận diện sự kiện** khỏi **khả năng giữ lại chi tiết đủ để diễn đạt sự kiện**\.

Mình nghĩ hướng bạn đang tìm kiếm là đúng, nhưng có một điểm mình muốn phản biện ngay từ đầu: **vấn đề có thể không nằm ở việc 8 query quá ít, mà nằm ở việc 8 query đang phải học cách lấy thông tin ngữ nghĩa từ một không gian đặc trưng vốn không được thiết kế để phục vụ sinh ngôn ngữ.**

Mình đã đối chiếu kiến trúc v4, kết quả thực nghiệm, paper E2E-Spot và tìm thêm các hướng nghiên cứu từ vision-language learning, knowledge distillation, temporal modeling và video captioning.

# 1. Đặt lại vấn đề

## 1.1. Bản chất vấn đề

Hai loại feature đang phục vụ hai mục tiêu khác nhau\:

|  | E2E-Spot | Baidu |
|--------|--------|--------|
| Mục tiêu biểu diễn | Action spotting | Video understanding phục vụ nhiều tác vụ |
| Đặc trưng nổi bật | Motion, temporal cues, event discrimination | Visual/contextual information |
| Đặc điểm | 736d, 2 FPS | 8576d theo cấu hình bạn đang sử dụng |
| Thế mạnh | Nhận diện sự kiện, thời điểm | Cung cấp thông tin cho quá trình mô tả |
| Hạn chế | Không được tối ưu để biểu diễn đầy đủ ngữ nghĩa của câu caption | Chi phí trích xuất lớn |

Theo paper E2E-Spot, mục tiêu thiết kế của mạng là kết hợp local spatial-temporal features và long-term temporal reasoning để dự đoán các sự kiện chính xác theo thời gian. Nó không được huấn luyện với mục tiêu tối ưu sự tương quan giữa video representation và câu mô tả. fileciteturn0file3L85-L109

Trong kiến trúc hiện tại, bạn đã có\:

- Adapter: `736 → 768`\.
- Q-Former: 4 layers, 8 queries.
- Visual Projection: `768 → 768`\.
- GPT-2: 124M, full fine-tuning.

Đặc biệt, tài liệu kiến trúc cho biết Q-Former và Visual Projection của nhánh captioning được kế thừa từ checkpoint Baidu, trong khi Adapter được khởi tạo mới. fileciteturn0file0L122-L138 fileciteturn0file0L229-L238

Đây là một điểm đáng nghi ngờ: **bạn đang đưa một phân phối feature mới qua một bộ trích xuất query vốn đã học cách đọc phân phối feature cũ.**

Linear Adapter có thể biến đổi số chiều, phân phối và không gian biểu diễn ban đầu, nhưng không tự động đảm bảo giữ được những thông tin mà captioning cần.

## 1.2. Số liệu thực nghiệm xác nhận điều gì?

So sánh checkpoint Baidu và DeLTA + E2E-Spot Clean v4.

| Metric | Baidu | E2E v4 | Nhận xét |
|--------|--------|--------|--------|
| Spotting mAP\@30s | 0.1591 | **0.4380** | Tốt hơn |
| DVC Recall\@30s | 0.7847 | 0.7595 | Giảm nhẹ |
| DVC Precision\@30s | 0.4511 | 0.4380 | Giảm |
| DVC F1\@30s | 0.5729 | 0.5556 | Giảm |
| BLEU-4 | 0.2506 | 0.1404 | Giảm mạnh |
| METEOR | 0.2566 | 0.2397 | Giảm |
| ROUGE-L | 0.3802 | 0.1785 | Giảm rất mạnh |
| CIDEr | 0.3775 | 0.2398 | Giảm mạnh |

fileciteturn0file1L2-L54

Điều này cho thấy hai vấn đề độc lập\:

**Vấn đề A – Spotting\:** Mô hình có khả năng phân biệt sự kiện tương đối tốt, nhưng khả năng thu hồi sự kiện vẫn chưa đạt Baidu.

**Vấn đề B – Captioning\:** Biểu diễn thị giác chưa cung cấp đủ thông tin phù hợp cho GPT-2. Điều này có thể dẫn tới việc GPT-2 dựa nhiều vào prior ngôn ngữ hơn là nội dung video thực sự.

Cần lưu ý: 8576 chiều không mặc nhiên có nghĩa là giàu thông tin hơn 736 chiều. Điều quan trọng là feature chứa loại thông tin nào, được học bằng objective nào và có phù hợp với downstream task hay không.

---

# 2. Literature – những hướng giải pháp đáng chú ý

Mình chọn các công trình có cơ chế có thể chuyển giao sang bài toán của bạn, không giới hạn trong SoccerNet.

| Hướng nghiên cứu | Công trình tiêu biểu | Cơ chế giải quyết | Khả năng áp dụng |
|--------|--------|--------|--------|
| **Vision-Language Alignment** | BLIP-2 (ICML 2023) | Q-Former học cách lấy visual representation phù hợp với ngôn ngữ thông qua ITC, ITM và Image-Grounded Text Generation. | **Rất cao.** Đào tạo lại connector để đặc trưng E2E trở nên phù hợp với caption. |
| **Contrastive Learning** | VideoCLIP (EMNLP 2021) | Học tương quan giữa video và text bằng positive pairs và hard negative mining. | **Rất cao.** Ép feature video phân biệt được các caption có ý nghĩa gần nhau. |
| **Multi-granular Feature Fusion** | STaR (ECAI 2025 proceedings, công bố online 2026) | Kết hợp global context, local context và spatial information bằng Perceiver Resampler. | **Rất cao.** Giải quyết việc feature hiện tại thiếu thông tin ở nhiều cấp độ. |
| **Knowledge Distillation** | CapDistill – Dual-Hierarchical Knowledge Distillation for Video Captioning | Chuyển giao object-level, action-level và word-level knowledge từ teacher sang student. | **Rất cao.** Dùng Baidu làm teacher, E2E làm student. |
| **Multi-scale Temporal Modeling** | T-DEED (CVPRW 2024) | Temporal encoder-decoder, multi-scale temporal features, token discriminability và prediction offset. | **Rất cao cho spotting.** Có thể xây head nhẹ trên feature E2E có sẵn. |
| **Context-aware Supervision** | CALF (CVPR 2020) | Mã hóa ngữ cảnh trước và sau sự kiện thay vì chỉ giám sát timestamp đơn lẻ. | **Cao.** Có thể cải thiện khả năng phát hiện các sự kiện khó. |
| **Adaptive Feature Aggregation** | CLIP4Clip – các nghiên cứu về Excitation &amp; Aggregation | Recalibrate và tổng hợp frame-level representations thay vì chỉ mean pooling. | **Cao.** Giúp connector chọn frame quan trọng hơn cho caption. |

**Nguồn nghiên cứu\:**

- BLIP-2:  [proceedings.mlr.press](https://proceedings.mlr.press/v202/li23q/li23q.pdf?utm_source=chatgpt.com) [proceedings.mlr.press](https://proceedings.mlr.press/v202/li23q/li23q.pdf?utm_source=chatgpt.com)
- VideoCLIP:  [ACL Anthology](https://aclanthology.org/2021.emnlp-main.544/?utm_source=chatgpt.com)
- STaR:  [journals.sagepub.com](https://journals.sagepub.com/doi/full/10.3233/FAIA251078?utm_source=chatgpt.com) [journals.sagepub.com](https://journals.sagepub.com/doi/full/10.3233/FAIA251078?utm_source=chatgpt.com)
- CapDistill:  [sciencedirect.com](https://www.sciencedirect.com/science/article/pii/S0031320325008532?utm_source=chatgpt.com)
- T-DEED:  [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Xarles_T-DEED_Temporal-Discriminability_Enhancer_Encoder-Decoder_for_Precise_Event_Spotting_in_Sports_CVPRW_2024_paper.html?utm_source=chatgpt.com) [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Xarles_T-DEED_Temporal-Discriminability_Enhancer_Encoder-Decoder_for_Precise_Event_Spotting_in_Sports_CVPRW_2024_paper.pdf?utm_source=chatgpt.com)
- CALF:  [openaccess.thecvf.com](https://openaccess.thecvf.com/content_CVPR_2020/html/Cioppa_A_Context-Aware_Loss_Function_for_Action_Spotting_in_Soccer_Videos_CVPR_2020_paper.html?utm_source=chatgpt.com) [openaccess.thecvf.com](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cioppa_A_Context-Aware_Loss_Function_for_Action_Spotting_in_Soccer_Videos_CVPR_2020_paper.pdf?utm_source=chatgpt.com)
- CLIP4Clip:  [sciencedirect.com](https://www.sciencedirect.com/science/article/abs/pii/S0925231224006763?utm_source=chatgpt.com) [sciencedirect.com](https://www.sciencedirect.com/science/article/abs/pii/S0925231222008876?utm_source=chatgpt.com)

## Một số điểm đặc biệt đáng chú ý

**1\. BLIP-2 cho thấy Q-Former không đơn giản là một bộ pooling.**

BLIP-2 dùng 32 query trong cấu hình thí nghiệm của họ, nhưng điểm quan trọng hơn là Q-Former được huấn luyện bằng ba objective\:

- Image-Text Contrastive Learning.
- Image-Text Matching.
- Image-Grounded Text Generation.

Mục đích là buộc các query thu thập thông tin thị giác có liên quan đến văn bản, chứ không chỉ nén feature thành một số lượng token cố định.  [proceedings.mlr.press](https://proceedings.mlr.press/v202/li23q/li23q.pdf?utm_source=chatgpt.com)

**2\. STaR có một kết quả khá sát vấn đề của bạn.**

STaR kết hợp global và local context bằng Perceiver Resampler, đồng thời bổ sung spatial semantic information. Đáng chú ý, mô hình vẫn sử dụng **8 latent tokens**, nhưng cải thiện được cả recall lẫn chất lượng caption so với Delta trong thí nghiệm SoccerNet.

Điều này là bằng chứng khá tốt rằng 8 query không phải mặc nhiên là nút thắt. Chất lượng thông tin đưa vào query mới là điều cần quan tâm.  [journals.sagepub.com](https://journals.sagepub.com/doi/full/10.3233/FAIA251078?utm_source=chatgpt.com)

**3\. T-DEED là hướng đáng nghiên cứu cho spotting.**

Thay vì chỉ phân loại một cửa sổ thời gian, T-DEED xây dựng temporal encoder-decoder đa tỷ lệ, giữ các đặc trưng thời gian chi tiết và dự đoán cả vị trí sự kiện. Đây là ý tưởng có thể chuyển giao sang chuỗi feature E2E mà không cần thay đổi backbone.  [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Xarles_T-DEED_Temporal-Discriminability_Enhancer_Encoder-Decoder_for_Precise_Event_Spotting_in_Sports_CVPRW_2024_paper.html?utm_source=chatgpt.com)

---

# 3. Phân tích và lựa chọn giải pháp

Mình chia thành hai nhánh, bởi nếu chỉ thêm một module chung cho cả hai thì có thể làm giảm khả năng chuyên biệt hóa giữa spotting và captioning.

## 3.1. Cải thiện toàn bộ Captioning

Mình đề xuất kết hợp ba hướng\:

(Ưu tiên cao nhất) **A. Feature Distillation + Semantic Alignment**

Đây là hướng mình đánh giá có tiềm năng lớn nhất.

Bạn đang có một lợi thế: Baidu feature và checkpoint DeLTA cũ có thể sử dụng làm teacher trong quá trình huấn luyện, trong khi E2E-Spot là student.

Thay vì cố gắng biến 736 chiều thành 8576 chiều, hãy học cách để E2E feature mang được những thông tin có ích cho việc dự đoán caption.

Luồng đề xuất\:

```text
                 TRAINING ONLY
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
     Baidu Features            E2E Features
          │                         │
    Baidu Q-Former          Caption Adapter
          │                         │
          ▼                         ▼
    Teacher Tokens          Student Tokens
          │                         │
          └────────────┬────────────┘
                       ▼
              Knowledge Distillation
                       │
                Caption GPT-2
                       │
                       ▼
                 Ground Truth
```

Các loại loss nên thử\:

$$
\mathcal{L} =
\mathcal{L}_{caption}
+\lambda_1\mathcal{L}_{distill}
+\lambda_2\mathcal{L}_{contrastive}
$$

Trong đó\:

- `Caption Loss`\: Cross-Entropy hiện tại.
- `Distillation Loss`\: Học từ biểu diễn hoặc phân phối dự đoán của Baidu teacher.
- `Contrastive Loss`\: Kéo video representation gần caption đúng và xa những caption không phù hợp.

Mình ưu tiên **word-level/logit distillation và semantic representation distillation**, thay vì chỉ MSE giữa hai vector đầu vào.

Lý do: Hai hệ thống có không gian đặc trưng khác nhau. Bắt student tái tạo chính xác mọi chiều của Baidu có thể lãng phí năng lực vào những thông tin không cần thiết hoặc không thể suy ra từ E2E.

Đặc biệt, teacher chỉ xuất hiện khi training. Khi inference vẫn sử dụng E2E-Spot.

Cơ sở phương pháp: BLIP-2, VideoCLIP và hierarchical knowledge distillation.

**B. Multi-scale Temporal Feature Enrichment**

(Ưu tiên cao)

Đây là hướng mình muốn bổ sung trực tiếp vào kiến trúc DeLTA.

Hiện tại, captioning nhận 60 frame feature trong 30 giây rồi dùng 8 query để nén thông tin.

Thay vì chỉ tăng query lên 16 hoặc 32, hãy làm cho mỗi query có cơ hội tiếp cận nhiều mức thông tin hơn\:

**Đề xuất: Multi-scale Caption Connector**

**E2E Feature Sequence**

60 × 736

**Multi-scale Temporal Extractor**

**Local**

5s

**Mid**

15s

**Global**

30s

Temporal attention / Dilated 1D Conv / Pooling

**Perceiver Resampler / Q-Former**

Task-specific visual tokens

**GPT-2 Caption Decoder**

Ý tưởng\:

- Local: giữ những thay đổi ngắn hạn quanh sự kiện.
- Mid: giữ diễn biến pha bóng.
- Global: giữ ngữ cảnh chung của đoạn video.
- Resampler: học cách kết hợp những thông tin này thành các visual tokens phù hợp với caption.

Các branch này có thể thực hiện bằng 1D temporal convolution, dilated convolution và attention. Không cần chạy lại E2E-Spot.

Điểm quan trọng là bạn **không chỉ bổ sung thêm thông tin mà còn tạo ra những cách biểu diễn thông tin khác nhau cho cùng một đoạn video**\.

Đây là phần mình muốn lấy cảm hứng từ STaR và Perceiver Resampler.

**C. Text-Video Contrastive Alignment**

Hướng này bổ trợ cho hai hướng trên.

Vấn đề là Cross-Entropy chỉ yêu cầu mô hình dự đoán đúng câu caption theo thứ tự token. Nó không trực tiếp yêu cầu embedding video có ý nghĩa gần với embedding của câu mô tả.

Bạn có thể bổ sung một objective\:

$$
\mathcal{L}_{ITC}
=-\log
\frac{\exp(sim(v,t^+)/\tau)}
{\sum_j\exp(sim(v,t_j)/\tau)}
$$

Trong đó\:

- $v$\: embedding của video sau connector.
- $t^+$\: embedding của caption đúng.
- $t_j$\: embedding của các caption khác.
- $\tau$\: temperature.

Nên sử dụng hard negatives: các caption cùng loại sự kiện nhưng mô tả diễn biến khác nhau.

Ví dụ, các câu đều liên quan đến pha đá bóng nhưng khác nhau về hành động thực tế. Mô hình phải học phân biệt các đặc điểm video tương ứng, không chỉ nhận biết tất cả đều thuộc nhóm football.

### Kết luận về captioning

Thứ tự thử nghiệm mình lựa chọn\:

1. **Teacher Distillation\:** tận dụng Baidu để chuyển giao ngữ nghĩa.
2. **Multi-scale Feature Enrichment\:** tăng khả năng khai thác thông tin trong 736d.
3. **Contrastive Alignment\:** đưa embedding video gần với ngữ nghĩa của caption.

Mình không khuyên tăng số query ngay lúc này. Hãy giữ 8 query để làm baseline, sau đó mới thử 16 query khi đã có connector và objective mới.

Một giới hạn cần nhớ: nếu E2E thực sự không chứa thông tin như chữ trên bảng tỷ số, âm thanh hoặc vị trí đối tượng cụ thể, adapter không thể tự khôi phục những thông tin đó một cách đáng tin cậy. Muốn có chúng phải bổ sung nguồn thông tin khác. STaR giải quyết một phần vấn đề này bằng spatial feature extraction, nhưng đó là một nhánh tốn thêm tài nguyên.  [journals.sagepub.com](https://journals.sagepub.com/doi/full/10.3233/FAIA251078?utm_source=chatgpt.com)

---

## 3.2. Cải thiện Recall của Spotting

Ở đây mình đề xuất hai cấp độ.

**Cấp độ 1 – Cải thiện nhanh, không đổi kiến trúc**

Trong tài liệu v4, bạn đang sử dụng\:

- Score: $1-P(BG)$\.
- Max-pooling NMS với cửa sổ 30 giây.
- Global threshold được chọn từ validation.

fileciteturn0file0L142-L160

Mình muốn thử ba thay đổi\:

| Thay đổi | Tác dụng kỳ vọng |
|--------|--------|
| Class-wise threshold | Mỗi lớp có ngưỡng phù hợp với phân phối confidence riêng |
| Class-wise Soft-NMS | Giảm việc triệt tiêu các sự kiện gần nhau |
| Tối ưu F2 hoặc Recall tại một mức Precision tối thiểu | Ưu tiên recall thay vì cân bằng F1 |

Đặc biệt, cửa sổ NMS 30 giây có thể vô tình loại bỏ hai sự kiện khác nhau nhưng xảy ra gần nhau.

Bạn nên sweep suppression window: 5, 10, 15 và 30 giây, đồng thời thử không NMS.

Ngoài ra, nên kiểm tra việc dùng $1-P(BG)$ thay cho score riêng của từng lớp. Nếu muốn tìm đầy đủ sự kiện ở từng loại, class-wise scoring sẽ hợp lý hơn.

Lưu ý: thay đổi threshold thường làm thay đổi Precision/Recall/F1 tại operating point, chứ không tự động cải thiện mAP vốn được tính từ thứ hạng score.

**Cấp độ 2 – Thay đổi kiến trúc head**

(Đáng đầu tư nghiên cứu)

Mình thích hướng **T-DEED-inspired Temporal Multi-scale Head**\.

Hiện tại, thiết kế của bạn đang đưa một đoạn 30 giây qua Q-Former, sau đó Flatten 8 query tokens và phân loại thành 18 lớp.

Thay vào đó, có thể sử dụng chuỗi feature E2E làm đầu vào cho một temporal encoder-decoder nhẹ\:

```text
E2E Features (T × 736)
          │
          ▼
   Temporal Encoder
          │
     ┌────┼────┐
     ▼    ▼    ▼
   Scale Scale Scale
     1    2     4
     └────┼────┘
          ▼
    Feature Fusion
          │
          ▼
  Per-timepoint Head
      ┌───────┴────────┐
      ▼                ▼
 Class Heatmap    Time Offset
      │                │
      └───────┬────────┘
              ▼
        Event Prediction
```

Có hai điểm mình đặc biệt muốn học từ T-DEED\:

- Multi-scale temporal features: tránh bỏ lỡ những sự kiện ngắn hoặc có diễn biến khác nhau.
- Displacement prediction: dự đoán vị trí chính xác của sự kiện thay vì chỉ phân loại đoạn video.

Bạn cũng có thể thử Context-aware Loss của CALF: dùng ngữ cảnh xung quanh timestamp để tạo supervision mềm, thay vì chỉ coi một timestamp duy nhất là positive.

Điều thú vị là cả hai hướng này đều có thể triển khai trên **736d feature đã trích xuất**, không cần thay đổi RegNet-Y hay chạy lại GSM và GRU.  [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Xarles_T-DEED_Temporal-Discriminability_Enhancer_Encoder-Decoder_for_Precise_Event_Spotting_in_Sports_CVPRW_2024_paper.html?utm_source=chatgpt.com) [openaccess.thecvf.com](https://openaccess.thecvf.com/content_CVPR_2020/html/Cioppa_A_Context-Aware_Loss_Function_for_Action_Spotting_in_Soccer_Videos_CVPR_2020_paper.html?utm_source=chatgpt.com)

---

# 4. Giải pháp mình thực sự khuyên bạn áp dụng

Nếu phải chọn một kiến trúc mới để bắt đầu, mình sẽ chọn như sau\:

## Đề xuất: E2E-Spot + Multi-scale Semantic Connector

(Hướng ưu tiên)

**Nhánh Spotting**

Giữ E2E-Spot feature extractor, nhưng thay đổi head theo hướng temporal multi-scale prediction. Trong thời gian đầu, giữ nguyên head hiện tại để có baseline so sánh.

---

**Nhánh Captioning**

1. **Residual Feature Adapter**
   
   Chuyển 736d sang latent space phù hợp với captioning.
2. **Multi-scale Temporal Enrichment**
   
   Trích xuất local, mid và global temporal features.
3. **Perceiver Resampler / Q-Former**
   
   Tạo visual tokens có tính ngữ nghĩa phù hợp hơn.
4. **GPT-2**
   
   Giữ checkpoint ngôn ngữ đã học từ Baidu và tiếp tục fine-tune.

---

**Training Objectives**

$$
\mathcal L =
\mathcal L_{caption}
+\lambda_1\mathcal L_{distill}
+\lambda_2\mathcal L_{contrastive}
$$

Teacher Baidu chỉ tham gia training. Inference chỉ chạy E2E-Spot và captioning branch.

## Thứ tự thực nghiệm nên thực hiện

Mình không khuyên triển khai tất cả cùng lúc. Hãy chạy các thí nghiệm có thể phân biệt nguyên nhân.

| Experiment | Thay đổi | Mục tiêu |
|--------|--------|--------|
| E0 | Captioning trên GT timestamps | Xác định vấn đề nằm ở captioner hay spotting |
| E1 | Adapter mới + Q-Former, giữ 8 queries | Kiểm tra feature distribution mismatch |
| E2 | E1 + Multi-scale Temporal Enrichment | Kiểm tra lợi ích của multi-granular features |
| E3 | E2 + Contrastive Loss | Kiểm tra semantic alignment |
| E4 | E2/E3 + Baidu Teacher Distillation | Kiểm tra khả năng transfer ngữ nghĩa |
| S1 | Class-wise threshold + Soft-NMS | Tăng recall với chi phí thấp |
| S2 | Temporal multi-scale spotting head | Cải thiện khả năng phát hiện sự kiện |

E0 đặc biệt quan trọng: phải đánh giá captioning bằng Ground Truth timestamps trên validation/test tương ứng. Nếu captioning đã kém khi được cung cấp timestamp chuẩn, đừng đổ lỗi cho spotting.

---

## 5. Ba điều mình muốn bạn kiểm tra trước khi bắt tay làm

**Thứ nhất: Feature alignment.**

Tài liệu v4 ghi Baidu feature ở 1 FPS nhưng E2E feature ở 2 FPS. Trang SoccerNet DVC hiện mô tả bộ feature cung cấp ở 2 FPS, bao gồm feature Baidu. Hãy xác nhận chính xác phiên bản file bạn đang dùng trước khi distill, vì lệch timestamp sẽ làm sai quá trình ghép cặp teacher/student.  [Dense Video Captioning](https://www.soccer-net.org/tasks/dense-video-captioning?utm_source=chatgpt.com) fileciteturn0file0L17-L25

**Thứ hai: kiểm tra lại metric.**

Trong JSON kết quả, `Spotting_mAP@30s` và `DVC_Precision@30s` có giá trị giống hệt nhau đến toàn bộ 10 chữ số thập phân. Đây là dấu hiệu đáng kiểm tra trong evaluation script, dù chưa đủ để kết luận có lỗi. fileciteturn0file1L7-L20

**Thứ ba: đừng mặc định GPT-2 đã được fine-tune là connector đã học tốt.**

Một mô hình ngôn ngữ có thể tạo ra câu rất trôi chảy dù điều kiện thị giác không đủ tốt. Cần đánh giá mức độ phụ thuộc của caption vào video, không chỉ nhìn vào loss hoặc câu sinh ra có vẻ tự nhiên.

---

## Quan điểm cuối cùng

Mình xếp thứ tự ưu tiên như sau\:

| Ưu tiên | Giải pháp | Lý do |
|--------|--------|--------|
| 1 | **Baidu → E2E Knowledge Distillation** | Tận dụng tri thức của hệ thống cũ mà không cần Baidu lúc inference |
| 2 | **Multi-scale Semantic Connector** | Trực tiếp cải thiện khả năng biểu diễn dành cho captioning |
| 3 | **Text-Video Contrastive Alignment** | Học không gian đặc trưng gắn với ngữ nghĩa văn bản |
| 4 | **T-DEED-inspired Spotting Head** | Tăng khả năng phát hiện những sự kiện bị bỏ sót |
| 5 | Class-wise threshold + Soft-NMS | Cải thiện operating point với chi phí triển khai thấp |

**Nếu chỉ chọn một ý tưởng để đào sâu thành đóng góp nghiên cứu, mình chọn Multi-scale Semantic Connector kết hợp Teacher-Guided Distillation.**

Bởi nó giải quyết đúng bài toán trung tâm: làm thế nào để một feature extractor được tối ưu cho spotting vẫn có thể cun cấp biểu diễn giàu ngữ nghĩa cho một mô hình sinh ngôn ngữ, mà không cần hy sinh ưu thế tốc độ của E2E-Spot.

Đây là hướng có cơ sở từ BLIP-2, VideoCLIP và STaR, đồng thời phù hợp với kiến trúc hiện tại hơn việc thay toàn bộ backbone.

---

# you asked

message time: 2026-11-18 15:49:35

Mình nhầm ý là tăng precision những cái nó dự đoán là đúng chưa chắc đã là đúng như bạn thấy presicion đc có gần 50 trong khi recall là 7 mấy

---

# chatgpt response

À, vậy mình hiểu lại mục tiêu rồi. Bạn muốn **tăng Precision của Spotting**, không phải Recall.

Và thực ra đây là một vấn đề khá khác.

Với kết quả hiện tại\:

- Precision: 43.80% (DeLTA + E2E v4).
- Recall: 75.95%.
- F1: 55.56%.

Nghĩa là mô hình đã tìm được tương đối nhiều sự kiện thực tế, nhưng trong những gì nó dự đoán, vẫn có khá nhiều dự đoán sai.

Nói cách khác: **mô hình đang có xu hướng phát hiện hơi rộng tay (over-detection), tạo ra nhiều False Positives.**

Mục tiêu của bạn là giảm False Positives mà không làm mất quá nhiều True Positives.

$$
Precision=\frac{TP}{TP+FP}
$$

Đây là bài toán kiểm soát độ tin cậy của dự đoán, không đơn thuần là tăng khả năng nhận diện sự kiện.

## 1. Vậy cần thay đổi hướng nghiên cứu như thế nào?

Mình sẽ sửa lại mục tiêu\:

(Mục tiêu mới) **Precision-oriented Spotting**

| Mục tiêu | Hướng giải quyết |
|--------|--------|
| Giảm False Positive | Background discrimination |
| Phân biệt sự kiện thật và nhiễu | Hard Negative Mining |
| Xác định dự đoán đáng tin cậy | Confidence Calibration |
| Tránh dự đoán trùng lặp | Temporal NMS |
| Phân biệt từng loại sự kiện | Class-wise Classification |

## 2. Những giải pháp mình ưu tiên

| Giải pháp | Ý tưởng | Đánh giá |
|--------|--------|--------|
| **Hard Negative Mining** | Tập trung huấn luyện vào các đoạn video bị nhầm thành sự kiện nhưng thực tế là background. | Rất cao |
| **Background-aware Loss** | Tăng khả năng phân biệt background và event, thay vì chỉ tập trung phân loại event. | Rất cao |
| **Confidence Calibration** | Điều chỉnh confidence để xác suất dự đoán phản ánh độ tin cậy thực tế. | Cao |
| **Class-wise Threshold** | Mỗi loại sự kiện có ngưỡng dự đoán riêng. | Cao |
| **Temporal Context Verification** | Kiểm tra diễn biến trước và sau timestamp để xác nhận sự kiện. | Rất cao |
| **Temporal NMS** | Loại bỏ các dự đoán trùng lặp trong cùng một khoảng thời gian. | Cao |

Trong đó, mình đặc biệt thích hai hướng\:

- **Hard Negative Mining\:** Nếu mô hình liên tục nhầm các pha bóng thông thường thành sự kiện, hãy đưa chính những đoạn đó vào quá trình huấn luyện như hard negatives.
- **Temporal Context Verification\:** Không chỉ nhìn feature tại thời điểm dự đoán mà xem xét diễn biến xung quanh. Một sự kiện thực tế thường có quan hệ thời gian với những gì xảy ra trước và sau nó.

Hai hướng này có thể bổ sung cho nhau rất tốt.

## 3. Một điều cần sửa trong pipeline hiện tại

Hiện tại v4 chọn threshold bằng cách tối đa hóa F1 trên validation. fileciteturn0file0L142-L160

Nhưng nếu ưu tiên Precision, việc chọn threshold tối ưu F1 không còn phù hợp.

Mình đề xuất thử\:

$$
\max Precision
$$

với điều kiện\:

$$
Recall \geq 0.70
$$

Đồng thời vẽ Precision-Recall Curve để quan sát mức đánh đổi giữa hai metric.

Có một lưu ý: Precision, Recall của DVC và mAP của Spotting là những metric khác nhau. Không nên đánh đồng việc tăng threshold sẽ cải thiện mAP. Ngoài ra, kết quả hiện tại có Precision\@30s trùng chính xác với Spotting mAP\@30s, nên cần kiểm tra lại evaluation script.

## 4. Hướng mình muốn triển khai

Mình sẽ không vội thay architecture. Thứ tự hợp lý hơn\:

1. Kiểm tra các False Positive thực tế để xác định mô hình thường nhầm loại đoạn video nào.
2. Thử class-wise threshold và điều chỉnh NMS.
3. Thử Hard Negative Mining + Background-aware Loss.
4. Nếu vẫn chưa đủ, thêm Temporal Context Verification head.

**Mình muốn nhấn mạnh một điều\:** Bạn không cần một mô hình phát hiện được nhiều sự kiện hơn. Bạn cần một mô hình biết kiềm chế, chỉ đưa ra dự đoán khi có đủ bằng chứng.

Đó mới là hướng cải tiến phù hợp với mục tiêu Precision của bạn.

---

# you asked

message time: 2026-11-18 15:53:46

quay lại về vấn đề captioning, bạn đề ra cho mình 3 cái giải pháp&#x20;

1. **Teacher Distillation:** tận dụng Baidu để chuyển giao ngữ nghĩa.
2. **Multi-scale Feature Enrichment:** tăng khả năng khai thác thông tin trong 736d.
3. **Contrastive Alignment:** đưa embedding video gần với ngữ nghĩa của caption. nhưng mà mình có một cái yêu cầu đó chính là đối với mỗi giải pháp đưa ra phải có minh chứng rằng pipeline hiện tại cần giải pháp đó mới đc áp dụng mới đc đưa vào. ví dụ teacher distillation đúng, có dấu hiệu cho thấy baidu biển diễn về mặt phù hợp cho captioning hơn e2e, multi scal feature enrichment cái này mình nghe giải pháp thì hay nhưng mà liệu thực sự adapter đang không đáp ứng được, constractive cũng vậy. Kiểu mình bị lười thử nghiệm nhiều tốn thời gian, tốn tài nguyên, nên cứ cố gắng dựa vào kết quả trước đó để suy đoán trước đi. trình bày trọng tâm không dài lê thê

---

# chatgpt response

Mình sẽ không mặc định cả 3 giải pháp đều đáng làm. Đối chiếu với kết quả v4 và kiến trúc hiện tại, có một điểm khá rõ: **captioning đang mất chất lượng khi chuyển từ Baidu sang E2E-Spot, nhưng chưa có bằng chứng rằng nguyên nhân nằm ở số query hay thiếu multi-scale.**

## 1. Bằng chứng hiện tại nói gì?

| Chỉ số captioning | Baidu | E2E-Spot v4 | Mức thay đổi |
|--------|--------|--------|--------|
| BLEU-1 | 0.3964 | 0.2778 | \-30% |
| BLEU-4 | 0.2506 | 0.1404 | \-44% |
| METEOR | 0.2566 | 0.2397 | \-7% |
| ROUGE-L | 0.3802 | 0.1785 | \-53% |
| CIDEr | 0.3775 | 0.2398 | \-36% |

Điểm đáng chú ý: E2E-Spot vẫn giúp spotting tốt hơn Baidu ở mAP\@30s (**0.4380 so với 0.1591**\), nhưng captioning lại giảm trên cả 5 metric.

Điều này ủng hộ giả thuyết **E2E-Spot giữ thông tin hữu ích cho nhận diện hành động, nhưng biểu diễn của nó chưa đủ phù hợp với nhiệm vụ sinh câu**\. Tuy nhiên, nó chưa chứng minh rằng E2E thiếu ngữ nghĩa nói chung; có thể vấn đề nằm ở cách Adapter/Q-Former chuyển đổi đặc trưng, hoặc ở quá trình khởi tạo và fine-tune.

fileciteturn0file1

## 2. Đánh giá từng giải pháp

### 1. Teacher Distillation — (Nên ưu tiên)

**Bằng chứng cần giải pháp\:**

- Baidu captioning tốt hơn E2E-Spot trên toàn bộ metric.
- Pipeline hiện tại đã kế thừa GPT-2, Q-Former và Visual Projection từ checkpoint Baidu, nhưng vẫn giảm mạnh chất lượng caption.
- Điều này gợi ý rằng **chỉ kế thừa trọng số không đủ để chuyển giao tri thức từ không gian feature Baidu sang E2E-Spot**\.

**Suy luận\:** Q-Former và GPT-2 được khởi tạo từ Baidu, nhưng đầu vào đã thay đổi từ 8576d sang 736d. Mô hình phải học lại cách diễn giải visual prefix mới. Distillation có thể cung cấp tín hiệu giám sát bổ sung từ mô hình Baidu thay vì chỉ dựa vào caption ground truth.

Nghiên cứu CapDistill cũng sử dụng teacher-student để chuyển giao tri thức ngữ nghĩa cấp đối tượng, hành động và dự đoán từ ngữ sang student nhẹ hơn.  [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0031320325008532?utm_source=chatgpt.com)

**Cách áp dụng gọn nhất\:** dùng mô hình Baidu làm teacher, E2E-Spot làm student; distill phân phối dự đoán token của GPT-2 trên cùng clip, kết hợp với Cross-Entropy hiện tại.

**Kết luận\:** Có cơ sở thực nghiệm mạnh nhất trong ba giải pháp. Nên thử trước.

### 2. Multi-scale Feature Enrichment — (Chưa đủ bằng chứng)

**Bằng chứng hiện tại\:**

- E2E-Spot có 60 timestep × 736 chiều.
- Adapter chỉ chiếu 736 → 768, sau đó Q-Former 4 tầng với 8 query nén 60 timestep thành 8 visual tokens.
- Captioning giảm mạnh, đặc biệt ROUGE-L giảm từ 0.3802 xuống 0.1785.

Nhưng có một vấn đề: **chúng ta chưa biết thông tin bị mất ở Adapter hay Q-Former.**

Adapter hiện tại có Linear + LayerNorm + GELU. Nó không phải một bộ trích xuất temporal feature; nhiệm vụ chính là chuyển đổi không gian chiều. Q-Former mới là khối tổng hợp thông tin theo thời gian.

Việc giảm từ 60 timestep xuống 8 query không tự động chứng minh rằng 8 query không đủ. Q-Former vốn được thiết kế để tổng hợp thông tin qua cross-attention.

Nghiên cứu video captioning với BLIP-2 cũng cho thấy chỉ cần Q-Former được huấn luyện phù hợp đã có thể khai thác chuỗi frame để sinh caption, không nhất thiết phải bổ sung kiến trúc phức tạp.  [aclanthology.org](https://aclanthology.org/anthology-files/pdf/naacl/2025.naacl-short.26.pdf?utm_source=chatgpt.com) [aclanthology.org](https://aclanthology.org/2025.naacl-short.26.pdf?utm_source=chatgpt.com)

**Kết luận\:** Chưa nên thêm multi-scale. Chỉ cân nhắc nếu có bằng chứng Q-Former đang bỏ lỡ thông tin temporal, chẳng hạn caption sai hành động hoặc bỏ qua diễn biến xảy ra ở một phần clip. Nếu chưa có bằng chứng này, multi-scale chỉ là tăng độ phức tạp.

### 3. Contrastive Alignment — (Có cơ sở về kiến trúc, thiếu bằng chứng về nhu cầu)

**Bằng chứng hiện tại\:**

- Pipeline captioning sử dụng Masked Causal LM CrossEntropy.
- Không có loss riêng để kéo visual embedding gần với embedding ngữ nghĩa của caption.
- Trong khi đó, đầu vào E2E-Spot được huấn luyện chủ yếu phục vụ spotting, không phải video-text alignment.

Đây là một thiếu sót có thật về mặt mục tiêu huấn luyện. Tuy nhiên, **không có contrastive loss không đồng nghĩa với việc mô hình không thể học alignment**\. Cross-Entropy vẫn truyền gradient từ caption về Adapter và Q-Former.

Nghiên cứu video-language alignment cho thấy contrastive learning có thể hỗ trợ kết nối hai modality, nhưng điều đó chưa chứng minh nó sẽ cải thiện pipeline hiện tại.  [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0957417425044094?utm_source=chatgpt.com) [openaccess.thecvf.com](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_Distilling_Vision-Language_Models_on_Millions_of_Videos_CVPR_2024_paper.pdf?utm_source=chatgpt.com)

**Kết luận\:** Chưa nên triển khai ngay. Chỉ ưu tiên nếu kiểm tra cho thấy các clip có nội dung khác nhau nhưng embedding/caption prediction không phân biệt tốt về mặt ngữ nghĩa.

---

## 3. Quyết định cuối cùng: nên làm gì trước?

| Giải pháp | Bằng chứng hiện tại | Quyết định |
|--------|--------|--------|
| Teacher Distillation | Baidu tốt hơn E2E trên cả 5 metric captioning; chuyển trọng số đơn thuần chưa khôi phục được hiệu năng | **Làm trước** |
| Multi-scale Enrichment | Có bottleneck 60 → 8 tokens, nhưng chưa chứng minh bottleneck gây mất thông tin | Chưa làm |
| Contrastive Alignment | Pipeline thiếu loss alignment chuyên biệt, nhưng CE vẫn có thể học alignment | Để sau |

**Mình đề xuất chỉ triển khai một thay đổi trước: Teacher Distillation.**

Lý do: nó tận dụng chính mô hình Baidu mà bạn đã có, không cần xây thêm backbone, không cần thay đổi kiến trúc E2E-Spot. Đồng thời, đây là giải pháp có bằng chứng thực nghiệm sát nhất với vấn đề của bạn.

Một lưu ý quan trọng: kết quả hiện tại chưa chứng minh Baidu feature tốt hơn E2E feature một cách độc lập, vì hai hệ thống còn khác biệt ở quá trình huấn luyện và các thành phần khác. Nó chứng minh rằng **toàn bộ pipeline Baidu hiện tại đang tạo caption tốt hơn pipeline E2E v4**\. Distillation là giả thuyết hợp lý để kiểm tra tiếp, không phải kết luận đã được xác nhận.

Nếu chỉ có thời gian cho một lần thử, mình sẽ chọn distill **token-level logits**, giữ nguyên kiến trúc hiện tại và so sánh với v4. Chưa cần đụng đến số query, multi-scale hay thêm một nhánh contrastive nào cả.

---
Powered by [AI Exporter](https://saveai.net)