**SoccerNet-v2** là bước nhảy vọt quan trọng nhất trong hệ sinh thái SoccerNet, biến bộ dữ liệu từ bài toán gán nhãn 3 sự kiện đơn giản thành một benchmark toàn diện về cả **nội dung trận đấu (Action)**, **biên tập truyền hình (Camera Shot)** và **tương quan phát lại (Replay Grounding)**.

---

### 1. Quy mô và Đặc tính Kỹ thuật

* **Số lượng trận đấu:** **500 trận đấu đầy đủ (untrimmed matches)** từ 6 giải đấu lớn ở châu Âu (Ngoại hạng Anh, La Liga, Serie A, Bundesliga, Ligue 1, UEFA Champions League) thuộc các mùa giải 2014/2015 đến 2016/2017.
* **Tổng thời lượng:** Khoảng **764 giờ video**.
* **Tổng lượng annotation:** ~**300.000 nhãn** thời gian thủ công (gấp gần 50 lần so với 6.637 nhãn ở bản v1), trong đó riêng tác vụ Action Spotting có **110.458 sự kiện**.
* **Mật độ sự kiện:** Trung bình **221 sự kiện / trận** (xấp xỉ 1 hành động xuất hiện mỗi **25 giây**).
* **Định dạng video thô:**
* File gốc dạng `.mkv`, chuẩn khung hình cố định **25 fps**.
* Cung cấp 2 phiên bản độ phân giải: **HQ (720p)** và **LQ (224p)**.


* **Pre-extracted Features:** Được trích xuất sẵn từ backbone ResNet-152 (giảm chiều qua PCA hoặc giữ nguyên vector) với tần suất mẫu **1 vector/giây** hoặc **2 frame/giây**.
* **Phân chia tập dữ liệu (Data Split chuẩn):**
* Train: **300 trận** (60%)
* Validation: **100 trận** (20%)
* Test: **100 trận** (20%)
* *(Có thêm 50 trận ẩn độc lập dùng để chấm điểm trên Leaderboard / Challenge)*.



---

### 2. Danh sách 17 nhãn hành động (Action Spotting) và Tỷ lệ phân phối

Toàn bộ 110.458 hành động được chia thành **17 classes**. Dữ liệu phản ánh sự mất cân bằng tự nhiên (long-tail distribution) của một trận bóng đá thực tế:

| Nhóm hành động | Tên nhãn (Class) | Ý nghĩa sự kiện | Tỷ lệ ước tính trong Dataset |
| --- | --- | --- | --- |
| **Phổ biến cao**<br>

<br>*(Chiếm > 60% tổng nhãn)* | **Throw-in** | Ném biên | ~ 24% |
|  | **Clearance** | Phá bóng giải nguy | ~ 15% |
|  | **Foul** | Phạm lỗi | ~ 13% |
|  | **Ball out of play** | Bóng đi hết đường biên | ~ 11% |
| **Phổ biến trung bình**<br>

<br>*(Tình huống cố định & Dứt điểm)* | **Corner** | Phạt góc | ~ 6% |
|  | **Shots off target** | Sút chệch khung thành | ~ 6% |
|  | **Direct free-kick** | Đá phạt trực tiếp | ~ 5% |
|  | **Shots on target** | Sút trúng đích (bị cản phá/bắt gọn) | ~ 5% |
|  | **Substitution** | Thay người | ~ 4% |
|  | **Indirect free-kick** | Đá phạt gián tiếp | ~ 3% |
|  | **Offside** | Việt vị | ~ 2.5% |
|  | **Kick-off** | Giao bóng (đầu hiệp / sau bàn thắng) | ~ 2% |
| **Nhãn hiếm**<br>

<br>*(Tác động lớn đến kết quả trận đấu)* | **Yellow card** | Thẻ vàng | ~ 1.8% |
|  | **Goal** | Bàn thắng | ~ 1.3% |
|  | **Penalty** | Quả phạt đền | ~ 0.2% |
|  | **Red card** | Thẻ đỏ trực tiếp | ~ 0.08% |
|  | **Yellow $\to$ Red card** | Thẻ vàng thứ hai thành thẻ đỏ | ~ 0.04% |

> **Điểm đặc biệt (Visibility Tag):** Mỗi timestamp hành động trong SoccerNet-v2 được gắn thêm cờ nhị phân `shown` hoặc `unshown`.
> * *Shown:* Pha bóng được camera trực tiếp chiếu thấy.
> * *Unshown:* Hành động thực tế đã diễn ra trên sân nhưng truyền hình đang phát lại pha chiếu chậm (replay) hoặc cận cảnh nên người xem/mô hình phải **tự suy luận ngữ cảnh** (ví dụ: thủ môn đã phát bóng lên trong lúc màn hình đang chiếu replay pha sút hỏng).
> 
> 

---

### 3. Cấu trúc thư mục (File Hierarchy)

Dữ liệu được tổ chức phân cấp theo **Giải đấu $\to$ Mùa giải $\to$ Trận đấu**:

```text
SoccerNet/
└── [tên_giải_đấu]/                     # vd: england_epl, europe_uefa-champions-league
    └── [mùa_giải]/                     # vd: 2014-2015, 2015-2016
        └── [ngày] - [đội_nhà] - [đội_khách]/
            ├── 1_720p.mkv              # Video hiệp 1 (hoặc 1_224p.mkv)
            ├── 2_720p.mkv              # Video hiệp 2 (hoặc 2_224p.mkv)
            ├── 1_ResNet152.npy         # Feature vector hiệp 1 (nếu tải pre-extracted)
            ├── 2_ResNet152.npy         # Feature vector hiệp 2
            ├── Labels-v2.json          # File nhãn Action Spotting (17 classes)
            ├── Labels-cameras.json     # File nhãn Shot Boundary & Camera Type
            └── Labels-replays.json     # File nhãn Replay Grounding

```

---

### 4. Cấu trúc file nhãn `Labels-v2.json`

File JSON chứa danh sách các sự kiện theo từng hiệp đấu với các trường chính:

```json
{
  "UrlLocal": "england_epl/2015-2016/2015-08-08 - Chelsea - Swansea",
  "predictions": [
    {
      "gameTime": "1 - 22:45",       // Hiệp thi đấu - Phút:Giây trên đồng hồ trận đấu
      "label": "Goal",               // 1 trong 17 nhãn sự kiện
      "position": "1365000",         // Timestamp thực tế trong video file (đơn vị: mili-giây)
      "half": "1",                   // Hiệp 1 hoặc 2
      "visibility": "visible"        // "visible" (thấy trực tiếp) hoặc "unshown" (bị khuất/chiếu replay)
    }
  ]
}

```

* **Điểm neo tính toán:** Khi làm Dataloader, dùng trực tiếp trường `position` (chia $1000$ để ra giây hoặc nhân với $25$ để ra chỉ số frame chính xác).

