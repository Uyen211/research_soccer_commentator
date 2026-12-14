Chíp chíp. Mình tìm được một số nghiên cứu rất sát với vấn đề của bạn, trong đó có một paper tại ACL 2025 đề xuất hệ thống bình luận bóng đá vừa mô tả diễn biến trận đấu, vừa cung cấp thông tin bổ sung, đồng thời quyết định thời điểm thích hợp để sinh bình luận. Ngoài ra, mình cũng tìm được một dataset mở rộng trực tiếp từ SoccerNet có chứa lời bình luận được trích xuất từ âm thanh của các trận đấu.

## **1. Xác định bản chất vấn đề nghiên cứu**

SoccerNet-Caption thực chất giải quyết bài toán **Single-anchored Dense Video Captioning (SDVC)**, chưa phải bài toán bình luận bóng đá liên tục.

Dataset gốc có 36.894 câu bình luận trên 471 trận đấu, trung bình 78,33 câu/trận. Dữ liệu được thu thập từ bình luận văn bản trên Flashscore, không phải toàn bộ lời nói của bình luận viên trong video.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com\&sz=32)

openaccess.thecvf.com+1



Do đó, khoảng trống 60 giây mà bạn gặp phải không nhất thiết do mô hình Action Spotting hoạt động kém, mà có thể bắt nguồn từ chính cách xây dựng tập dữ liệu.

### **Pipeline hiện tại của bạn**

### **Pipeline mong muốn**

Minh họa mục tiêu tăng mật độ bình luận; không bắt buộc sinh câu theo chu kỳ cố định.

Có ba bài toán nhỏ cần giải quyết:

- **What to say:** Nói gì khi không có sự kiện quan trọng?
- **When to say:** Khi nào cần chèn bình luận bổ sung và khi nào nên im lặng?
- **How to say:** Làm thế nào để các câu liên kết với nhau, không lặp lại và không bịa thông tin?

Trong đó, hai bài toán đầu tiên mới là trọng tâm nghiên cứu cần bổ sung cho kiến trúc hiện tại của bạn.

## **2. Các paper nghiên cứu sát nhất với vấn đề**

### **2.1. Tổng hợp các paper**

Mình xếp theo mức độ phù hợp với bài toán lấp đầy khoảng trống bình luận, thay vì thứ hạng hội nghị hay năm công bố.

| Paper                                                                                                                                                                                     | Hướng giải quyết                                              | Mức phù hợp |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- | ----------- |
| [Live Football Commentary System Providing Background Information](https://aclanthology.org/2025.acl-demo.38/?utm_source=chatgpt.com) — ACL 2025                                          | Sinh bình luận liên tục, lựa chọn thời điểm và loại bình luận | 5/5         |
| [SoccerNet-Echoes](https://arxiv.org/abs/2405.07354?utm_source=chatgpt.com) — 2024                                                                                                        | Bổ sung dữ liệu lời bình luận thực tế trên SoccerNet          | 5/5         |
| [Visual and Memory-Augmented Soccer Commentary Generation](https://aclanthology.org/2026.acl-long.485/?utm_source=chatgpt.com) — ACL 2026                                                 | Làm giàu bình luận và khai thác ngữ cảnh sự kiện trước đó     | 5/5         |
| [Real-Time Generation of Game Video Commentary with Multimodal LLMs: Pause-Aware Decoding Approaches](https://aclanthology.org/2026.lrec-1.722/?utm_source=chatgpt.com) — LREC 2026       | Điều phối khoảng nghỉ giữa các câu bình luận                  | 5/5         |
| [T-DEED](https://arxiv.org/abs/2404.05392?utm_source=chatgpt.com) — CVPRW 2024                                                                                                            | Phát hiện những hành động bóng đá ở mức chi tiết              | 4.5/5       |
| [Designing for Automated Sports Commentary Systems](https://doi.org/10.1145/3639701.3656323?utm_source=chatgpt.com) — ACM IMX 2024                                                        | Điều phối hàng đợi bình luận theo mức độ ưu tiên              | 4.5/5       |
| [GOAL: A Challenging Knowledge-grounded Video Captioning Benchmark](https://arxiv.org/abs/2303.14655?utm_source=chatgpt.com) — CIKM 2023                                                  | Sinh bình luận dựa trên tri thức bên ngoài                    | 4/5         |
| [Reactive Content Selection in the Generation of Real-time Soccer Commentary](https://aclanthology.org/C98-2204/?utm_source=chatgpt.com) — COLING 1998                                    | Lựa chọn nội dung bình luận theo diễn biến trận đấu           | 4/5         |
| [Streaming Dense Video Captioning](https://arxiv.org/abs/2404.01297?utm_source=chatgpt.com) — CVPR 2024                                                                                   | Sinh caption trực tuyến với bộ nhớ giới hạn                   | 3.5/5       |
| [Streamlined Dense Video Captioning](https://openaccess.thecvf.com/content_CVPR_2019/html/Mun_Streamlined_Dense_Video_Captioning_CVPR_2019_paper.html?utm_source=chatgpt.com) — CVPR 2019 | Khai thác ngữ cảnh hình ảnh và ngôn ngữ của sự kiện trước     | 3.5/5       |

Mức độ phù hợp là đánh giá của mình dành riêng cho đề tài của bạn, không phải điểm thực nghiệm của các paper.

## **3. Phân tích những paper quan trọng nhất**

### **3.1. Live Football Commentary System Providing Background Information — ACL 2025**

Ưu tiên đọc đầu tiên

[Paper PDF](https://aclanthology.org/2025.acl-demo.38.pdf?utm_source=chatgpt.com) · [Trang công bố](https://aclanthology.org/2025.acl-demo.38/?utm_source=chatgpt.com)

Đây là nghiên cứu gần với mục tiêu triển khai thực tế của bạn nhất.

Các tác giả phân chia bình luận thành hai loại:

- **Play-by-play commentary:** Mô tả diễn biến đang xảy ra, kể cả những hành động thông thường như chuyền bóng, dẫn bóng.
- **Background information commentary:** Thông tin bổ sung về cầu thủ, đội bóng và các yếu tố ngoài hình ảnh hiện tại.

Kiến trúc của paper có thể khái quát như sau:

Khái quát kiến trúc của Mori et al., ACL 2025.

Điểm đáng chú ý trong nghiên cứu:

- Khoảng 18% lời bình luận chứa thông tin nền.
- Thông tin nền xuất hiện thường xuyên hơn khi trận đấu bị gián đoạn.
- Tác giả sử dụng T-DEED để phát hiện những hành động bóng ở mức chi tiết.
- Khoảng im lặng trung bình được sử dụng cho baseline là 2,14 giây.
- Thời điểm bình luận được lấy mẫu từ phân phối khoảng nghỉ thực tế thay vì cố định theo chu kỳ.

Tuy nhiên, F1 của mô-đun lựa chọn loại bình luận chỉ đạt 22,93% ngay cả khi sử dụng thời điểm bình luận ground truth. Đây vẫn là một vấn đề chưa được giải quyết tốt.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology+2



**Giá trị đối với đề tài:** Bạn có cơ sở khoa học để bổ sung một module điều phối bình luận, thay vì chỉ cố gắng tăng số lượng timestamp do Action Spotting sinh ra.

### **3.2. SoccerNet-Echoes — 2024**

[Paper](https://arxiv.org/abs/2405.07354?utm_source=chatgpt.com) · [GitHub](https://github.com/SoccerNet/sn-echoes?utm_source=chatgpt.com) · [Hugging Face](https://huggingface.co/datasets/SoccerNet/SN-echoes?utm_source=chatgpt.com)

Mình đánh giá đây là phát hiện quan trọng nhất về mặt dữ liệu.

SoccerNet-Echoes sử dụng Whisper để trích xuất lời nói của bình luận viên từ các video thuộc SoccerNet, cung cấp cả những bản dịch sang tiếng Anh.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



| Đặc điểm                 | SoccerNet-Caption           | SoccerNet-Echoes          |
| ------------------------ | --------------------------- | ------------------------- |
| Nguồn                    | Bình luận văn bản           | Lời bình luận trong video |
| Mật độ                   | Thưa                        | Có khả năng dày hơn nhiều |
| Timestamp                | Một điểm thời gian          | Start time, end time      |
| Nội dung                 | Các diễn biến được lựa chọn | Lời bình luận thực tế     |
| Hành động thông thường   | Hạn chế                     | Có                        |
| Phân tích, thông tin nền | Hạn chế                     | Có                        |
| Nhược điểm               | Thiếu nhãn giữa sự kiện     | Nhiễu ASR, lệch ngữ cảnh  |

Cấu trúc dữ liệu JSON trong repository chính thức gồm:

```
{
  "segments": {
    "0": [0.5, 4.2, "Commentary text"],
    "1": [5.1, 8.7, "Commentary text"]
  }
}
```

Dữ liệu được tổ chức theo giải đấu, mùa giải, trận đấu và hiệp đấu.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub

&#x20;Ví dụ JSON trên chỉ minh họa cấu trúc.



Điều đó có nghĩa là bạn có thể đối chiếu SoccerNet-Echoes với SoccerNet-Caption và các video feature hiện tại, sau khi kiểm tra sự trùng khớp của các trận đấu và hệ tọa độ thời gian.

### **Ý tưởng kết hợp hai dataset**

Nhãn gốc

Nhãn bổ sung sau khi lọc

**Bạn không nhất thiết phải tìm một dataset hoàn toàn mới rồi huấn luyện lại từ đầu.** Có thể xây dựng tập dữ liệu bổ sung cho những khoảng thời gian chưa được gán nhãn ngay trên SoccerNet.

Khó khăn là không phải mọi câu trong Echoes đều có thể suy luận từ video. Cần phân loại và loại bỏ những câu chứa thông tin mà mô hình đầu vào không thể quan sát được.

### **3.3. Visual and Memory-Augmented Soccer Commentary Generation — ACL 2026**

[Paper PDF](https://aclanthology.org/2026.acl-long.485.pdf?utm_source=chatgpt.com) · [GitHub — MIT License](https://github.com/JAIST-KnOWLab/Augmented_Soccer?utm_source=chatgpt.com)

Paper này mới được công bố vào tháng 7/2026. Các tác giả cũng chỉ ra hai hạn chế của SoccerNet-Caption:

- Caption quá ngắn so với lượng thông tin xuất hiện trong video.
- Các caption độc lập, thiếu khả năng liên kết diễn biến trước và sau.

Họ đề xuất các dataset và mô hình sau:

| Thành phần | Vai trò                                  |
| ---------- | ---------------------------------------- |
| SN-Short   | Bổ sung chi tiết ngữ nghĩa vào caption   |
| SN-Long    | Bổ sung ngữ cảnh từ các sự kiện trước    |
| MatchText  | Dataset tăng cường ở quy mô lớn          |
| MatchAware | Mô hình sinh bình luận có bộ nhớ sự kiện |

#### **Số từ trung bình trên mỗi bình luận**

SoccerNet-Caption

23.18

MatchTime

24.01

MatchText

34.97

SN-Short

35.1

SN-Long

57.81

Nguồn: Table 1, Sun et al., ACL 2026.

MatchAware truy xuất những sự kiện lịch sử liên quan để bổ sung ngữ cảnh cho câu bình luận hiện tại. Repository cũng có các module tăng cường dữ liệu và sinh bình luận theo ngữ cảnh, đồng thời đề cập đến việc sử dụng Baidu Feature.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology+1



**Lưu ý:** Nghiên cứu này làm giàu nội dung tại những sự kiện được gán nhãn, không trực tiếp đảm bảo lấp hết khoảng trống 60 giây. Nhưng rất phù hợp để xây dựng module bình luận dựa trên trí nhớ trận đấu.

### **3.4. Real-Time Generation of Game Video Commentary: Pause-Aware Decoding — LREC 2026**

[Paper](https://aclanthology.org/2026.lrec-1.722/?utm_source=chatgpt.com) · [arXiv](https://arxiv.org/abs/2603.02655?utm_source=chatgpt.com)

Nghiên cứu này tập trung vào vấn đề **khi nào nên sinh câu bình luận tiếp theo**.

Hai phương pháp được đề xuất:

| Phương pháp      | Nguyên lý                                                               |
| ---------------- | ----------------------------------------------------------------------- |
| Fixed Interval   | Sinh dự đoán theo khoảng thời gian cố định                              |
| Dynamic Interval | Điều chỉnh thời điểm dự đoán tiếp theo dựa trên thời lượng câu vừa sinh |

**Fixed Interval**

**Dynamic Interval**

Minh họa nguyên lý điều phối. Các khối màu biểu diễn thời lượng phát từng câu bình luận.

Thực nghiệm trên video game đua xe và đối kháng cho thấy phương án dynamic interval có khả năng bám sát thời điểm bình luận của con người hơn mà không cần fine-tune mô hình.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology



Bạn có thể kế thừa cơ chế điều phối này mà không cần thay thế GPT-2 hiện tại bằng MLLM.

### **3.5. T-DEED và SoccerNet Ball Action Spotting — CVPRW 2024**

[Paper](https://arxiv.org/abs/2404.05392?utm_source=chatgpt.com) · [GitHub T-DEED](https://github.com/arturxe2/T-DEED?utm_source=chatgpt.com) · [SoccerNet Spotting](https://github.com/SoccerNet/sn-spotting?utm_source=chatgpt.com)

Đây là hướng giải quyết khoảng trống bằng cách tăng khả năng nhận thức diễn biến trận đấu.

SoccerNet Ball Action Spotting 2024 cung cấp 12 loại hành động, bao gồm:

Pass

Drive

Header

High Pass

Out

Cross

Throw In

Shot

Ball Player Block

Successful Tackle

Free Kick

Goal

Những hành động như chuyền bóng, dẫn bóng, đánh đầu diễn ra thường xuyên hơn rất nhiều so với các sự kiện nổi bật.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+1



Bạn hoàn toàn có thể tổng hợp chuỗi các hành động nhỏ thành một câu bình luận có ý nghĩa thay vì mô tả từng hành động riêng lẻ.

Ví dụ, nếu nhận diện được các đường chuyền liên tiếp thuộc cùng đội, có thể sinh câu mô tả quá trình triển khai bóng. Tuy nhiên, muốn nhận định chính xác đội nào kiểm soát bóng hoặc đang tổ chức tấn công thì cần thêm thông tin về đội, vị trí và trạng thái trận đấu.

## **4. Tổng hợp bốn hướng giải quyết khoảng trống bình luận**

| Phương pháp                       | Nội dung được chèn                         | Dữ liệu cần thêm           | Chi phí tính toán dự kiến |
| --------------------------------- | ------------------------------------------ | -------------------------- | ------------------------- |
| Fine-grained Action Captioning    | Chuyền bóng, dẫn bóng, tranh chấp          | Ball Action Spotting       | Trung bình – cao          |
| Background Information Generation | Tiểu sử, thành tích, thông tin đội bóng    | Metadata, knowledge base   | Thấp – trung bình         |
| Memory-based Commentary           | Nhận xét, tổng hợp diễn biến đã xảy ra     | Lịch sử sự kiện và caption | Thấp                      |
| Dense Supervision Augmentation    | Học sinh bình luận tại các đoạn thiếu nhãn | SoccerNet-Echoes           | Trung bình                |

Bốn hướng này không loại trừ nhau. Ba hướng đầu xác định nguồn nội dung bình luận, còn hướng cuối giải quyết vấn đề dữ liệu huấn luyện.

## **5. Kiến trúc mình đề xuất cho đề tài của bạn**

Với pipeline DeltaLab đang sử dụng và mục tiêu near-realtime, mình không nghĩ bạn nên đập bỏ kiến trúc hiện tại. Thay vào đó, hãy phát triển thêm một **Context-aware Commentary Gap Filling Module**.

Kiến trúc đề xuất của mình, tổng hợp ý tưởng từ các nghiên cứu đã khảo sát.

### **Module 1 — Gap-aware Spotting**

Khác với Action Spotting gốc, module này không chỉ tìm thời điểm xảy ra sự kiện nổi bật, mà còn dự đoán thời điểm phù hợp để sinh bình luận bổ sung.

Đầu ra có thể gồm bốn trạng thái:

- `MAJOR_EVENT`: Sự kiện chính.
- `MINOR_EVENT`: Diễn biến thông thường.
- `CONTEXT_COMMENT`: Bình luận dựa trên ngữ cảnh.
- `SILENCE`: Không có nội dung đủ tin cậy để bình luận.

### **Module 2 — Filler Captioning**

Sinh nội dung dựa trên một hoặc nhiều nguồn: đặc trưng video hiện tại, lịch sử sự kiện, trạng thái trận đấu và tri thức bên ngoài nếu có.

Có thể thử tái sử dụng kiến trúc GPT-2 decoder hiện tại, nhưng cần huấn luyện với dữ liệu phù hợp cho nhiệm vụ mới.

### **Module 3 — Match Memory**

Lưu các sự kiện đã được nhận diện, các caption đã sinh, tỷ số đã xác thực và thống kê có thể tính toán từ những sự kiện trước đó.

Module này không nhất thiết phải là một neural network. Ban đầu hoàn toàn có thể sử dụng một cấu trúc dữ liệu đơn giản.

### **Module 4 — Commentary Scheduler**

Điều phối thời điểm xuất hiện câu bình luận, ưu tiên sự kiện chính, loại bỏ nội dung trùng lặp và tránh những câu không có đủ căn cứ.

Đây cũng là nơi kiểm soát mật độ bình luận.

## **6. Ví dụ đầu ra mong muốn**

Giả sử trong 60 giây, hệ thống ban đầu chỉ phát hiện hai sự kiện chính.

### **Bình luận sau khi bổ sung**

Ví dụ giả lập

1. **00:00**

   Sự kiện chính

   Tiền đạo tung cú sút nhưng thủ môn đã cản phá.
2. **00:08**

   Hành động nhỏ

   Đội phòng ngự đưa bóng trở lại khu vực giữa sân.
3. **00:17**

   Hành động nhỏ

   Các cầu thủ tiếp tục luân chuyển bóng.
4. **00:26**

   Match Memory

   Cơ hội nguy hiểm nhất trong những phút vừa qua vẫn là cú sút bị cản phá trước đó.
5. **00:38**

   Hành động nhỏ

   Bóng được triển khai sang hành lang cánh phải.
6. **00:49**

   Diễn biến hiện tại

   Hàng phòng ngự đang lùi về để bảo vệ khung thành.
7. **01:00**

   Sự kiện chính

   Trọng tài cho đội tấn công hưởng quả phạt góc.

Các câu bổ sung phải dựa trên dữ liệu thực sự quan sát hoặc truy xuất được. Không nên yêu cầu mô hình tự tưởng tượng diễn biến chỉ để giảm khoảng im lặng.

## **7. Hướng thực nghiệm phù hợp với tài nguyên của bạn**

Với giới hạn RAM 8GB và thời gian huấn luyện trên Kaggle, mình sẽ ưu tiên các thí nghiệm theo thứ tự sau:

| Thực nghiệm       | Phương pháp                                                 |
| ----------------- | ----------------------------------------------------------- |
| EXP-01 — Baseline | DeltaLab hiện tại                                           |
| EXP-02            | Sinh caption tại các khoảng cố định bằng mô hình hiện tại   |
| EXP-03            | Bổ sung supervision từ SoccerNet-Echoes đã lọc              |
| EXP-04            | EXP-03 + Match Memory                                       |
| EXP-05            | EXP-04 + Dynamic Commentary Scheduler                       |
| EXP-06            | Bổ sung Fine-grained Ball Action Spotting nếu đủ tài nguyên |

Trong đó, EXP-02 chỉ dùng làm baseline để kiểm tra liệu sinh caption thường xuyên hơn có thực sự hiệu quả hay chỉ làm tăng hallucination.

Ngoài các chỉ số đánh giá gốc của SoccerNet, bạn nên bổ sung:

| Chỉ số                      | Ý nghĩa                                                               |
| --------------------------- | --------------------------------------------------------------------- |
| Mean Inter-caption Interval | Khoảng cách trung bình giữa các caption                               |
| P95 Inter-caption Interval  | Đánh giá những khoảng trống dài bất thường                            |
| Commentary per Minute       | Mật độ bình luận                                                      |
| Silence Ratio               | Tỷ lệ thời gian không có lời bình luận, nếu tính được thời lượng phát |
| Grounding Accuracy          | Độ chính xác so với diễn biến thực tế                                 |
| Repetition Rate             | Tỷ lệ nội dung trùng lặp                                              |
| Event Coverage              | Khả năng bao phủ các diễn biến                                        |
| Inference Latency           | Độ trễ xử lý                                                          |

Đặc biệt, phải có tập ground truth bổ sung để đánh giá filler caption. Nếu chỉ dùng nhãn SoccerNet-Caption gốc thì một câu bình luận bổ sung dù đúng vẫn có thể bị tính thành false positive trong đánh giá spotting.

## **8. Kết luận hướng nghiên cứu nên chọn**

Nếu là đề tài của mình, mình sẽ tập trung vào ba tài nguyên sau trước:

**SoccerNet-Echoes (2024)**

Giải quyết vấn đề thiếu dữ liệu huấn luyện.

[Paper](https://arxiv.org/abs/2405.07354?utm_source=chatgpt.com) · [Repository](https://github.com/SoccerNet/sn-echoes?utm_source=chatgpt.com)

**MatchAware (ACL 2026)**

Giải quyết vấn đề thiếu ngữ cảnh và liên kết giữa các bình luận.

[Paper](https://aclanthology.org/2026.acl-long.485/?utm_source=chatgpt.com) · [Repository](https://github.com/JAIST-KnOWLab/Augmented_Soccer?utm_source=chatgpt.com)

**Live Football Commentary (ACL 2025)**

Giải quyết vấn đề lựa chọn thời điểm và nội dung bình luận.

[Paper](https://aclanthology.org/2025.acl-demo.38/?utm_source=chatgpt.com)

Tên hướng nghiên cứu có thể đặt là:

**Context-Aware Commentary Gap Filling for Continuous Soccer Video Captioning**

*Nghiên cứu phương pháp bổ sung bình luận dựa trên ngữ cảnh nhằm tăng tính liên tục trong bài toán sinh bình luận video bóng đá.*

Hiện mình đã xác minh được các paper và repository trọng tâm, nhưng chưa kiểm tra trực tiếp phân phối khoảng trống trong SoccerNet-Echoes, độ trùng khớp với feature bạn đang có hay khả năng chạy thực tế của các mô hình. Kiến trúc phía trên là đề xuất nghiên cứu, chưa phải kết quả đã được thực nghiệm.

Điều mình đặc biệt muốn bạn chú ý là **SoccerNet-Echoes**. Trước khi tiếp tục nghĩ đến RAG, Q-Former, các adapter hay một kiến trúc Transformer phức tạp, nên khảo sát dataset này trước. Bởi rất có thể vấn đề bạn đang cố giải quyết bằng kiến trúc mô hình thực chất bắt nguồn từ sự thiếu hụt của dữ liệu giám sát.