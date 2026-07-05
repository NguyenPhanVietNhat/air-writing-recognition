# Hướng dẫn chạy Air Writing App trên Windows

## 1. Chuẩn bị thư mục

Tạo 1 thư mục riêng, ví dụ `air_writing_app`, và đặt **cả 4 file sau vào cùng thư mục**:

```
air_writing_app/
├── air_writing_app.py         <- script chính
├── requirements.txt           <- danh sách thư viện
├── air_writing_model_v2.h5    <- model v2 (transfer learning từ UJI)
└── label_map_v2.json          <- label map v2 (62 classes: 0-9, A-Z, a-z)
```

> `hand_landmarker.task` (~7MB) sẽ được **tự động tải về** khi chạy app lần đầu, không cần chuẩn bị thủ công.

## 2. Kiểm tra phiên bản Python

Mở **Command Prompt** (cmd) hoặc **PowerShell**, gõ:

```bash
python --version
```

⚠️ **Lưu ý quan trọng:** MediaPipe hiện chỉ hỗ trợ chính thức **Python 3.9 – 3.12**.
Nếu máy bạn đang chạy **Python 3.13+**, bước cài `mediapipe` ở dưới có thể báo lỗi
"no matching distribution found". Nếu gặp trường hợp đó, cần cài thêm bản Python 3.11
song song (không cần gỡ bản hiện tại) — cứ báo mình nếu gặp lỗi này, mình sẽ hướng dẫn tiếp.

## 3. Tạo môi trường ảo (khuyên dùng, tránh xung đột thư viện)

Trong Command Prompt, `cd` vào đúng thư mục `air_writing_app`, sau đó:

```bash
python -m venv venv
venv\Scripts\activate
```

Sau lệnh này, đầu dòng lệnh sẽ hiện `(venv)` — nghĩa là đã kích hoạt thành công.

## 4. Cài đặt thư viện

```bash
pip install -r requirements.txt
```

Quá trình này mất khoảng 2-5 phút tùy tốc độ mạng (TensorFlow khá nặng, ~500MB).

## 5. Chạy ứng dụng

```bash
python air_writing_app.py
```

> Lần đầu chạy, app sẽ tự tải file `hand_landmarker.task` (~7MB) về thư mục hiện tại.
> Từ lần sau sẽ dùng file đã có sẵn, không cần tải lại.

Một cửa sổ webcam sẽ hiện lên.

## 6. Cách sử dụng

| Hành động | Cách làm |
|---|---|
| Viết (vẽ nét) | Giơ **1 ngón trỏ** lên, di chuyển trước camera |
| Nhấc bút (dừng vẽ) | Giơ **2 ngón** (trỏ + giữa) lên cùng lúc |
| Dự đoán ký tự | Nhấn phím **`p`** |
| Xóa canvas để viết lại | Nhấn phím **`c`** |
| Thoát chương trình | Nhấn phím **`q`** |

Kết quả dự đoán và độ tin cậy (%) hiển thị ở góc trên bên trái màn hình.

## 7. Các lỗi thường gặp

**Lỗi: `Không mở được webcam`**
→ Kiểm tra Settings Windows → Privacy → Camera → cho phép ứng dụng Desktop truy cập camera.
→ Đóng các app khác đang dùng camera (Zoom, Teams, trình duyệt...).

**Lỗi: `no matching distribution found for mediapipe`**
→ Python bạn dùng chưa được MediaPipe hỗ trợ (xem mục 2 ở trên).

**Model dự đoán sai nhiều / không nhận diện tốt**
→ Model được train trên UJI Pen Characters (nét bút cảm ứng) với accuracy 73.59%
   trên tập writer-independent — một số ký tự tương đồng hình dạng (ví dụ: 'l' và '1',
   'O' và '0') dễ bị nhầm lẫn. Vài mẹo cải thiện:
   - Viết chữ *to*, chiếm phần lớn khung hình
   - Viết chậm, nét rõ ràng, không nối liền các chữ
   - Giữ nền phía sau tay đơn giản, ánh sáng đủ để MediaPipe theo dõi tay chính xác
