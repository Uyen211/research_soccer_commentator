À, giờ mình hiểu chính xác ý bạn rồi. Và đúng là cách bạn nghĩ đơn giản hơn nhiều. Mình đã làm phức tạp hóa vấn đề ở câu trả lời trước.

**Bạn muốn giữ nguyên dataset SoccerNet-Caption của Baidu làm bộ dữ liệu chuẩn, chỉ thay visual feature Baidu bằng visual feature do E2E-Spot trích xuất.**

Cụ thể:

**Dataset gốc Baidu**

**SoccerNet-Caption**

- Danh sách trận đấu và split train/valid/test
- Baidu visual features
- Caption annotations
- Các thông tin và metadata liên quan

**Thay Baidu features bằng E2E-Spot features**

1. Lấy danh sách trận và split từ dataset gốc.
2. Tải video thô 224p đúng những trận đó.
3. Đưa video qua E2E-Spot.
4. Lưu feature theo đúng game ID và từng hiệp.

Dataset mới

**SoccerNet-Caption + E2E-Spot**

- Giữ nguyên caption annotations.
- Giữ nguyên train/valid/test split.
- Giữ nguyên metadata.
- Thay Baidu features bằng E2E-Spot features.

## **Vậy cần tải những gì?**

Chỉ cần tập trung vào ba nguồn:

| Nguồn                                                                                                                            | Lấy dữ liệu                                |
| -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| [SN-Features – Baidu](https://huggingface.co/datasets/SoccerNet/SN-Features/tree/baidu-soccer-embeddings?utm_source=chatgpt.com) | Làm nguồn xác định các trận và feature gốc |
| [SoccerNet Raw HQ – 224p](https://huggingface.co/datasets/SoccerNet/SoccerNet_raw_HQ/tree/videos-224p?utm_source=chatgpt.com)    | Video thô tương ứng train/valid/test       |
| [SN-Labels](https://huggingface.co/datasets/SoccerNet/SN-Labels?utm_source=chatgpt.com)                                          | Caption annotations                        |


**Có một chi tiết cần phân biệt:** README chính thức của SN-Features hướng dẫn `downloadDataTask(task="caption-2023", split=[...])` để tải dữ liệu theo split. Vì vậy, bạn không cần tự tạo split hay tự ghép danh sách trận từ nhiều nguồn.&#x20;

SoccerNet/SN-Features at main+1

