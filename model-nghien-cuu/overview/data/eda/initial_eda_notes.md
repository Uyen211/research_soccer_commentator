Bài toán của chúng ta là nhận diện sự kiện, người ta sẽ dựa vào đặc trưng không-thời gian để nhận diện được sự kiện. và để xem xét data có phù hợp với model không phải thực hiện khai phá dữ liệu để tìm hiểu về các vấn đề tiềm ẩn của data.

1. Cấu trúc và chất lượng dữ liệu
mỗi frame tìm hiểu về kích thước, tỷ lệ khung hình, độ phân giải
video....
nói chung là dữ liệu về mặt kỹ thuật số thô sơ của data

2. Phân phối nhãn và đặc điểm thị giác
Tỷ lệ phân phối dữa các nhãn trong data. Tỷ lệ bị che khuất. 
Kích thước các cái đối tượng sự kiện... Đại loại là khi cái sự kiện đó diễn ra/khoảng thời gian sự kiện đó diễn ra thì đặc trưng về mặt thị giác của các cái đối tượng tạo lên sự kiện như thế nào? rõ ràng hay không rõ ràng, có đặc điểm gì không các thứ.

3. biến thiên và độ khó
cùng một lớp nhưng liệu rằng có một cái sự khác nhau gì về mặt thị giác không? => xác định các nhóm dễ thất bại vì lý do biến thiên

4. khả năng biểu diễn và phân biệt
các lớp có đặc điểm thị giác tương tự nhau đến mức nào? các lớp nào tương tự nhau nhất?

5. tùy vào bài toán được đặt ra thì sẽ có cái sự khai phá thêm thông tin.
Ví dụ hai bài toán được đặt ra ở pipeline mà mình theo dõi: 
1. nhận diện sự kiện - đối với backbone regnet-y + gsm + biderection gru cần theo dõi thêm cái gì không?
- xem về kiến trúc regnet-y, data ban đầu của regnet-y khi finetune (lora) trên data new này có vấn đề gì cần quan tâm 
- gsm sẽ có một khoảng thời gian để các frame lân cận gộp thông tin, cần xem đối với mỗi sự kiện thì nó sẽ có dấu hiệu diễn ra từ khoảng frame nào và kết thúc ở khoảng frame nào....

2. bài toán về sinh bình luận
- cái này có một cái quan trọng ví dụ như là xem các sự kiện có sự xuất hiện cách nhau 1 khoảng thời gian như thế nào?.... 
không biết nữa xem xét tự thêm vào xem.