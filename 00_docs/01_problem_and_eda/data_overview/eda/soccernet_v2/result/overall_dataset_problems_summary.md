# TỔNG HỢP TOÀN BỘ CÁC VẤN ĐỀ CỦA BỘ DỮ LIỆU SOCCERNET-V2
## (Bản Tóm Tắt Dễ Hiểu Dành Cho Mọi Người - Không Dùng Từ Ngữ Chuyên Ngành Khó Hiểu)

> **Mục đích tài liệu:**  
> Tài liệu này tổng hợp ngắn gọn, trực diện và dễ hiểu toàn bộ các **vấn đề, cạm bẫy và sự thật ngầm hiểu** của bộ dữ liệu bóng đá SoccerNet-v2 sau 7 phần phân tích dữ liệu chuyên sâu (EDA).  
> Văn phong được thiết kế đơn giản để bất kỳ ai—dù không chuyên về toán học, lập trình hay trí tuệ nhân tạo—cũng có thể nắm bắt chính xác bộ dữ liệu này đang gặp phải những khó khăn gì.

---

## 📌 PHẦN 1: CÁC VẤN ĐỀ VỀ KỸ THUẬT VIDEO & THỜI GIAN PHÁT SÓNG

* **Chất lượng hình ảnh video khá mờ (Độ phân giải thấp 224p):**  
  Video trong tập dữ liệu đa phần có kích thước rất nhỏ ($398 \times 224$ điểm ảnh). Khi xem trên màn hình lớn, hình ảnh bị vỡ hạt, mờ nhòe, các chi tiết ở xa như số áo cầu thủ hay quả bóng bị mờ đục rất khó nhìn rõ.
* **Tỷ lệ khung hình bị lệch nhẹ:**  
  Video không hoàn toàn đúng chuẩn màn hình chữ nhật $16:9$ thông thường mà bị nén ngang mất $2$ điểm ảnh, khiến hình ảnh hơi bị co lại một chút xíu.
* **Âm thanh không đồng bộ:**  
  Một số video có âm thanh bình luận và tiếng khán giả, nhưng một số đoạn hoặc trận khác lại bị tắt tiếng hoàn toàn, khiến hệ thống không thể chỉ dựa vào âm thanh tiếng còi để đoán sự kiện.
* **Đồng hồ trận đấu bị trôi dạt so với thời lượng video:**  
  Thời gian trên đồng hồ truyền hình (ví dụ: Phút 45:00) không trùng khớp với số giây thực tế của tệp video (do có các đoạn chiếu lại đầu trận, chiếu khán đài, hoặc thời gian bù giờ ở cuối hiệp 1 và hiệp 2).

---

## 📌 PHẦN 2: CÁC VẤN ĐỀ VỀ SỐ LƯỢNG SỰ KIỆN & MẬT ĐỘ XUẤT HIỆN

* **Sự chênh lệch số lượng quá khủng khiếp giữa các loại sự kiện (Mất cân bằng lớp):**  
  - Có những sự kiện xảy ra liên tục như "Bóng đi hết đường biên" (`Ball out of play` có hơn **31.000 lần**).
  - Nhưng những sự kiện cực kỳ quan trọng quyết định trận đấu lại xuất hiện rất ít: "Bàn thắng" chỉ có khoảng **1.700 lần**, "Phạt đền" chỉ có **173 lần**, và "Thẻ đỏ gián tiếp" chỉ có đúng **46 lần** trên tổng số 500 trận đấu.  
  - Sự kiện phổ biến nhất nhiều gấp **gần 700 lần** so với sự kiện hiếm nhất!
* **Dữ liệu chủ yếu là "thời gian chết", sự kiện thật rất hiếm:**  
  Trong suốt 90 phút của một trận bóng, phần lớn thời gian bóng chỉ lăn qua lại ở giữa sân hoặc trận đấu bị gián đoạn. Trung bình phải mất từ ** vài phút** mới có một sự kiện đáng chú ý xảy ra.
* **Hiệp 2 luôn lộn xộn và dồn dập hơn Hiệp 1:**  
  Càng về cuối trận, cầu thủ hai đội càng thấm mệt, lối chơi trở nên quyết liệt hơn. Số lượng pha phạm lỗi, tranh cãi, thẻ vàng và các quyết định thay người tập trung dày đặc ở nửa cuối hiệp 2.

---

## 📌 PHẦN 3: CÁC VẤN ĐỀ VỀ KHÔNG GIAN, KÍCH THƯỚC VẬT THỂ & MÀU SẮC

* **Quả bóng quá nhỏ bé trên màn hình:**  
  Trên video 224p, quả bóng thực tế chỉ bé bằng một "hạt tiêu" (khoảng $12 \times 14$ điểm ảnh, chiếm chưa đầy $0.04\%$ diện tích màn hình).  
* **Bóng rất dễ bị nhìn nhầm thành các vật thể khác:**  
  Vì quả bóng quá nhỏ và có màu trắng/vàng, mắt người và máy tính rất dễ nhầm nó với: chấm phạt đền $11$m màu trắng trên sân, tất màu trắng của cầu thủ, hoặc các vệt sơn kẻ sân.
* **Bóng bị mờ biến mất khi sút mạnh (Motion Blur):**  
  Khi cầu thủ tung cú sút sấm sét hoặc thủ môn phất bóng dài, quả bóng bay với tốc độ rất cao, biến thành một vệt mờ trong suốt dài ngoẵng trên màn hình, khiến việc theo dõi quả bóng gần như bất khả thi.
* **Mặt cỏ xanh chiếm gần như toàn bộ khung hình:**  
  Khoảng $60\% - 75\%$ diện tích khung hình chỉ là màu cỏ xanh đơn điệu. Mọi chuyển động quan trọng của cầu thủ và bóng chỉ chiếm một góc rất nhỏ trên sân.
* **Nguy cơ khi cắt cúp ảnh ngẫu nhiên:**  
  Nếu vô tình cắt xén khung hình để đưa vào máy học, hệ thống sẽ cắt mất quả bóng, mất khung thành hoặc mất các vạch biên sân quan trọng.

---

## 📌 PHẦN 4: CÁC VẤN ĐỀ VỀ SỰ GIỐNG NHAU GIỮA CÁC SỰ KIỆN & DÂY CHUYỀN HÀNH ĐỘNG

* **Cùng một tên sự kiện nhưng hình ảnh mỗi lần lại một kiểu (Biến thiên nội lớp):**  
  Ví dụ sự kiện "Thay người": Có lúc màn hình chiếu bảng số điện tử của trọng tài bàn, có lúc chiếu cận cảnh hai cầu thủ bắt tay nhau, có lúc lại chiếu huấn luyện viên đang dặn dò cầu thủ ngoài đường biên. Ba hình ảnh này hoàn toàn khác nhau nhưng lại cùng chung một nhãn.
* **Hai sự kiện khác nhau nhưng hành động lại y hệt nhau (Dễ nhầm lẫn):**  
  - Cú sút trúng đích (`Shots on target`) và cú sút ra ngoài (`Shots off target`): Động tác cầu thủ chạy đà, vung chân dứt điểm là giống hệt nhau. Sự khác biệt duy nhất là quả bóng bay vào hay bay ra ngoài khung thành vài mét ở phía sau.
  - Pha phạm lỗi (`Foul`) và Thẻ vàng (`Yellow card`): Đều bắt đầu từ một pha va chạm ngã lăn lộn trên sân cỏ.
* **Các sự kiện luôn diễn ra theo dây chuyền nhân quả:**  
  Bóng đá luôn có logic nối tiếp: Sút bóng ra ngoài $\to$ Bóng đi hết biên; Phạm lỗi thô bạo $\to$ Rút thẻ vàng; Bị phạm lỗi trong vòng cấm $\to$ Phạt đền $\to$ Bàn thắng. Các sự kiện này nối đuôi nhau rất sát khiến việc tách bạch từng cái riêng rẽ rất phức tạp.

---

## 📌 PHẦN 5: CÁC VẤN ĐỀ VỀ ĐỘ DÀI THỜI GIAN & CHUYỂN ĐỘNG CỦA CẦU THỦ

* **Thời lượng diễn ra các sự kiện chênh lệch rất lớn:**  
  - Có những pha bóng chớp nhoáng chỉ diễn ra trong $2 - 4$ giây (như cú phá bóng giải nguy, cú sút xa).
  - Nhưng có những sự kiện kéo dài lê thê tới $15 - 20$ giây (như pha ăn mừng bàn thắng sau khi sút tung lưới, hoặc pha dàn xếp hàng rào đá phạt trực tiếp).
* **Sự kiện "nghiêng về phía trước" hay "bùng nổ phía sau":**  
  - Phạt góc (`Corner`): Phần lớn thời gian náo nhiệt nằm ở lúc cầu thủ đặt bóng, lùi lại quan sát, cầu thủ trong cấm địa xô đẩy kèm người (phía trước). Cú đá chỉ diễn ra tích tắc.
  - Bàn thắng (`Goal`) và Thẻ đỏ (`Red card`): Khoảnh khắc sút bóng hay phạm lỗi diễn ra rất nhanh, nhưng toàn bộ sự phấn khích, chạy ăn mừng, tranh cãi với trọng tài lại bùng nổ dữ dội ở $10 - 15$ giây phía sau.
* **Hiện tượng các sự kiện xuất hiện dồn dập (Chùm sự kiện):**  
  - Có tới **$25\%$ số sự kiện** trong toàn bộ giải đấu xảy ra cách nhau **chưa đầy $3.6$ giây**!
  - Thậm chí có tới **$10\%$ sự kiện** xảy ra cách nhau **chưa đầy $1.1$ giây** (ví dụ: Vừa sút bóng xong thì thủ môn đẩy bóng ra ngay lập tức, hoặc vừa va chạm phạm lỗi thì trọng tài giơ thẻ phạt ngay).
* **Rủi ro khi tua khung hình quá thưa:**  
  Nếu giảm bớt số lượng khung hình để máy chạy nhanh hơn (ví dụ chỉ lấy 6 hình mỗi giây), quả bóng sẽ bị hiện tượng "nhảy cóc" (biến mất ở chỗ này và đột ngột xuất hiện ở chỗ khác), làm mất hoàn toàn quỹ đạo bay liên tục.

---

## 📌 PHẦN 6: CÁC VẤN ĐỀ VỀ ĐIỂM NEO THỜI GIAN & SAI SỐ BẤM NÚT CỦA CON NGƯỜI

* **Hành động kéo dài nhiều giây nhưng dữ liệu chỉ đánh dấu đúng 1 tích tắc:**  
  Dữ liệu SoccerNet chỉ lưu một mốc thời gian duy nhất (tính bằng phần nghìn giây). Nhưng bóng đá là một chuỗi hành động chuyển động liên tục, không phải là một bức ảnh chụp cố định.
* **Người gán nhãn luôn có độ trễ và sự sai lệch tự nhiên (Độ rung sai số):**  
  - Con người khi xem video bấm nút gán nhãn luôn có độ trễ phản xạ tự nhiên của não bộ và ngón tay (mất khoảng $0.15 - 0.25$ giây, tương đương $4 - 6$ khung hình).
  - Đối với các pha đá bóng (`Shot`, `Penalty`): Người gán nhãn bắt khá chuẩn lúc chân chạm bóng.
  - Nhưng đối với các pha rút thẻ (`Yellow card`, `Red card`): Trọng tài giơ tấm thẻ đứng yên trên không trung suốt $2 - 3$ giây. Người này có thể bấm ở đầu giây thứ nhất, người kia bấm ở giây thứ hai. Độ lệch giữa những người gán nhãn có thể lên tới gần nửa giây!
* **Mâu thuẫn giữa luật bóng đá và thực tế gán nhãn:**  
  Ví dụ lỗi Việt vị (`Offside`): Theo luật là tính từ lúc đồng đội chuyền bóng. Nhưng trên tivi, máy quay chỉ quay tiền đạo nhận bóng. Vì vậy, người gán nhãn đành phải đánh dấu vào lúc tiền đạo chạm bóng hoặc lúc trọng tài biên căng cờ, lệch rất nhiều giây so với thời điểm chuyền bóng thật.
* **Rủi ro nếu bắt máy học chính xác từng khung hình:**  
  Nếu máy tính đoán lệch chỉ 1 khung hình ($0.04$ giây) mà đã bị coi là sai hoàn toàn thì máy tính sẽ bị "phạt oan", dẫn đến hoang mang và không thể học được.

---

## 📌 PHẦN 7: HIỆN TƯỢNG "MÙ THỊ GIÁC" KHI TIVI KHÔNG QUAY TỚI SỰ KIỆN (`not shown`)

* **Gần 1/5 sự kiện hoàn toàn KHÔNG CÓ TRÊN MÀN HÌNH TIVI (Chiếm 17.81%):**  
  Trong tổng số hơn 110.000 sự kiện, có tới gần **20.000 lần** sự kiện xảy ra trên sân thi đấu nhưng ống kính truyền hình đang quay đi hướng khác!
* **Những sự kiện bị "mù thị giác" nặng nề nhất:**  
  - **Giao bóng (`Kick-off`): Bị che khuất tới 72.6%!** (Cứ 4 lần giao bóng thì gần 3 lần tivi không chiếu). Lý do là vì khi một đội vừa ghi bàn, tivi mải quay cận cảnh cầu thủ ăn mừng, quay huấn luyện viên ngồi trong cabin, trong khi đội bạn ở dưới sân đã lặng lẽ giao bóng xong từ lâu.
  - **Phá bóng (`Clearance`): Bị che khuất tới 54.5%!** Hơn một nửa số pha phá bóng diễn ra ngoài khung hình của máy quay toàn cảnh.
  - **Đá phạt gián tiếp (`Indirect free-kick`): Bị che 45.5%** và **Ném biên (`Throw-in`): Bị che 28.9%** (chiếm gần 5.500 ca).
* **Màn hình thực tế lúc đó đang chiếu cảnh không liên quan:**  
  Khi sự kiện bị đánh dấu là "không hiển thị" (`not shown`), màn hình tivi lúc đó thực chất đang:
  1. Chiếu cảnh quay chậm (Replay) của pha bóng trước đó.
  2. Chiếu cận cảnh khuôn mặt cầu thủ đang thở dốc hoặc phân bua với nhau.
  3. Chiếu huấn luyện viên và khán giả trên khán đài.
* **Nguy cơ "dạy sai" cực kỳ tai hại cho máy tính:**  
  Nếu đưa các bức ảnh cận cảnh khuôn mặt cầu thủ đang cười hay huấn luyện viên ngồi trong cabin vào bắt máy tính học đó là "Giao bóng" (`Kick-off`), máy tính sẽ bị nhầm lẫn tai hại: Cứ mỗi lần nhìn thấy mặt huấn luyện viên hay cầu thủ cười là nó lại đoán trận đấu đang giao bóng!
* **Giới hạn không thể vượt qua của camera:**  
  Nếu một sự kiện diễn ra ngoài tầm nhìn của máy quay thì các điểm ảnh (pixel) hoàn toàn không chứa thông tin gì về sự kiện đó. Máy tính không thể "nhìn thấy" thứ mà camera không hề ghi lại.

---

## 🧭 BẢNG TỔNG KẾT NHANH 7 PHẦN: NHỮNG ĐIỀU CỐT LÕI CẦN GHI NHỚ

| Phần Phân Tích | Vấn Đề Lớn Nhất Của Tập Dữ Liệu | Hệ Quả Thực Tế Đối Với Bài Toán |
| :--- | :--- | :--- |
| **Phần 1: Video & Thời gian** | Hình ảnh mờ hạt (224p), đồng hồ trận đấu bị trôi lệch ở cuối hiệp. | Khó nhìn chi tiết nhỏ; không thể dùng đồng hồ tivi làm mốc chuẩn cố định. |
| **Phần 2: Mất cân bằng nhãn** | Nhãn phổ biến nhiều gấp gần 700 lần nhãn hiếm (Bàn thắng, Thẻ phạt rất ít). | Máy học rất dễ "lười biếng", chỉ chăm chăm đoán các nhãn phổ biến. |
| **Phần 3: Kích thước & Màu sắc** | Quả bóng quá bé (nhỏ hơn 0.04% màn hình), sân cỏ chiếm 75% màu xanh. | Bóng dễ bị mất dấu khi bay nhanh hoặc bị nhầm với chấm phạt đền 11m. |
| **Phần 4: Nhầm lẫn sự kiện** | Nhiều sự kiện hành động giống hệt nhau (Sút trúng vs Sút trượt). | Máy tính dễ bị bối rối giữa các pha bóng có hình thức tương đồng. |
| **Phần 5: Động học & Chùm biến cố** | 25% sự kiện xảy ra dồn dập trong vòng chưa đầy 3.6 giây. | Dễ xảy ra hiện tượng sự kiện nọ đè lấn lên sự kiện kia trong cùng một khung hình. |
| **Phần 6: Điểm neo & Sai số bấm nút** | Con người gán nhãn bị lệch từ vài khung hình đến nửa giây (đặc biệt là rút thẻ). | Đánh dấu cứng vào 1 tích tắc duy nhất sẽ trừng phạt oan những dự đoán đúng. |
| **Phần 7: Che khuất (not shown)** | Gần 18% sự kiện (riêng Giao bóng bị che 72%) hoàn toàn không có trên tivi. | Camera đang chiếu cảnh ăn mừng/HLV; ép máy học từ ảnh sẽ bị nhiễm độc dữ liệu. |
