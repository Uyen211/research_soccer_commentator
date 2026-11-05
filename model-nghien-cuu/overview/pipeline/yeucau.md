Đọc pipeline của sliterature_review\paper_summaries\group3\SF-2D3D.md, nhiệm vụ hiện tại là cải thiện hoàn toàn 100% pipeline đó cụ thể thì:
- Sẽ loại bỏ hoàn toàn LLM mà hoàn toàn dựa vào một nhánh decoder để mà sinh ra bình luận để giảm độ trễ.
- Độ trễ của pipeline tối đa rơi vào 5 phút (từ input đầu vào video đến khi ra kêt quả là bình luận)
- Thông thường thì các bình luận ví dụ như ở trong dataset thường cách nhau đến tận 60s, như vậy thì ở giữa cách khoảng trống thời gian đó thì cần phải bổ sung các bình luận khác xoay quanh dữ kiện trận đấu (nhờ vào embedding của các frame hiện tại, các bình luận, event trước đó...) hoặc là nói chuyện bên lề về các đội tuyển trong trận đấu sao cho khoảng cách thời gian giữa hai bình luận tối đa = 1-2s
- Các bình luận sau phải liên kết với bình luận trước

Luồng sẽ là như này: đây là bài toán mà video quay trực tuyến, thời gian thực giả dụ là ta được cung cấp video trước 5 phút so với thời gian thực được chiếu lên. Thì nhiệm vụ của ta là sinh ra các bình luận nhờ vào các sự kiện sau đó thì tính toán xem cần bổ sung các cái bình luận nào khác để cho khoảng cách thời gian giữa hai bình luận tối đa = 1-2s.


- trông ảnh khá là mờ phải xem nó có ảnh hưởng gì không
- góc quay thay đổi liên tục, lúc gần lúc xa
- có những cảnh quay là cảnh quay phát sóng lại


hiện tại đã xây dựng xong pipeline (cơ bản)
-> cần xem xét dataset tiềm năng có nhãn phù hợp đối với pipeline k
-> còn cần phải có những bước tiền xử lý gì
-> mô hình hiện tại cần phải thay đổi những gì để thỏa mãn với dataset đó