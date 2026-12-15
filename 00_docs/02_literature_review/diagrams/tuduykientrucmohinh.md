# Tư duy thiết kế sơ đồ kiến trúc mô hình

Nguyên tắc cốt lõi: Không vẽ những gì mô hình có, hãy vẽ cách mô hình vận hành.

Quy trình tư duy gồm 6 bước:

1\. Problem Decomposition – Phân rã bài toán: Xác định đầu vào, đầu ra và những thách thức cốt lõi mà mô hình cần giải quyết.

2\. Functional Decomposition – Phân rã chức năng: Chuyển các thách thức thành những nhóm chức năng xử lý, xác định vai trò của từng module.

3\. Data Flow Analysis – Phân tích luồng dữ liệu: Xác định dữ liệu đi vào, phép biến đổi, dữ liệu đi ra và kích thước tensor tại mỗi giai đoạn.

4\. Interaction Analysis – Phân tích tương tác: Làm rõ cách các module phối hợp: tuần tự, song song, hợp nhất đặc trưng, attention, skip connection...

5\. Mechanism Identification – Xác định cơ chế cốt lõi: Chọn những cơ chế quyết định khả năng giải quyết bài toán để biểu diễn chi tiết bằng cấu trúc, công thức hoặc minh họa riêng.

6\. Architecture Abstraction – Trừu tượng hóa kiến trúc: Chọn mức độ chi tiết phù hợp, phân cấp thành sơ đồ tổng thể và các sơ đồ phóng to, lược bỏ những thông tin không đóng góp vào việc hiểu kiến trúc.

### Nguyên tắc biểu diễn

| Thành phần      | Cần thể hiện                   |
| --------------- | ------------------------------ |
| Module          | Chức năng và vai trò           |
| Mũi tên         | Hướng truyền dẫn thông tin     |
| Nhánh           | Luồng xử lý song song          |
| Điểm hợp nhất   | Cơ chế kết hợp đặc trưng       |
| Tensor          | Cấu trúc và kích thước dữ liệu |
| Attention       | Cách tính và áp dụng trọng số  |
| Skip Connection | Quan hệ kết nối giữa các tầng  |

### Tiêu chuẩn của một sơ đồ tốt

- Structural Clarity: Cấu trúc kiến trúc rõ ràng.
- Data Traceability: Truy vết được luồng dữ liệu.
- Interaction Visibility: Nhìn thấy được sự tương tác giữa các module.
- Mechanism Transparency: Hiểu được cơ chế vận hành cốt lõi.
- Technical Fidelity: Phản ánh chính xác implementation.

Tư duy xuyên suốt

Bài toán → Chức năng → Dữ liệu → Tương tác → Cơ chế → Biểu diễn.

Sơ đồ không phải danh sách các module được nối bằng mũi tên, mà là bản đồ mô tả cách thông tin được biến đổi và phối hợp để tạo ra dự đoán.