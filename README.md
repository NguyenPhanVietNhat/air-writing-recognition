# ✍️ Air Writing Recognition System

Hệ thống nhận dạng chữ viết trong không khí (Air Writing) bằng ngón tay qua webcam realtime, sử dụng MediaPipe để tracking ngón tay và CNN (TensorFlow) để nhận dạng ký tự.

**Tác giả:** Nguyễn Phan Việt Nhật

---

## Demo

Người dùng giơ ngón tay trỏ trước webcam và vẽ ký tự trong không khí → hệ thống tracking quỹ đạo đầu ngón tay → nhận dạng ký tự realtime.

---

## Pipeline

```
Webcam
   ↓
MediaPipe Hand Landmarker → detect 21 keypoints bàn tay → lấy tọa độ đầu ngón tay trỏ
   ↓
Vẽ trajectory lên canvas theo chuyển động ngón tay
   ↓
Khi dừng vẽ → rasterize canvas → resize 28×28px
   ↓
CNN (TensorFlow) → phân loại 62 ký tự (0-9, A-Z, a-z)
   ↓
Hiển thị kết quả realtime trên màn hình
```

---

## Model

Dự án sử dụng **2 giai đoạn training**:

### Giai đoạn 1 — Train CNN baseline trên EMNIST
- **Dataset:** EMNIST Balanced (131,600 ảnh, 47 classes)
- **Model:** CNN tự xây dựng — 3 Conv Block + Dense head
- **Output:** `air_writing_model.h5` (dùng làm pretrained cho giai đoạn 2)

### Giai đoạn 2 — Transfer Learning trên UJI Pen Characters v2
- **Dataset:** UJI Pen Characters Version 2 (UCI ML Repository)
  - 7,440 mẫu sau lọc, 62 classes (0-9, A-Z, a-z)
  - Train: 4,216 mẫu | Val: 744 | Test: 2,480 (writer-independent)
- **Lý do đổi dataset:** EMNIST là chữ viết tay quét từ giấy (offline, nét dày). Air Writing là nét vẽ liên tục bằng ngón tay (online, nét mỏng) — UJI Pen Characters gần với use case thực tế hơn vì đây là dữ liệu thu bằng bút cảm ứng
- **Kỹ thuật:**
  - Giữ toàn bộ Conv layers đã học từ EMNIST (131k ảnh)
  - Thay Dense output layer: 47 → 62 classes
  - Fine-tune 2 giai đoạn: freeze Conv → train Dense head → unfreeze toàn bộ
  - Data augmentation mạnh (rotation, translation, zoom) để bù dataset nhỏ (~120 mẫu/class)
  - Hàm `rasterize_strokes` trong notebook **giống hệt** `preprocess_canvas` trong app → giảm domain gap tối đa
- **Output:** `air_writing_model_v2.h5` — model dùng trong app

### Kết quả

| | Giai đoạn 1 (EMNIST) | Giai đoạn 2 (UJI) |
|---|---|---|
| Dataset | 131,600 ảnh, 47 classes | 7,440 ảnh, 62 classes |
| Test Accuracy | ~85% (EMNIST balanced) | **73.59%** (writer-independent) |
| Test Loss | — | 0.8180 |
| Training | 30 epochs, EarlyStopping | 8 + 33 epochs, 2 giai đoạn |

> **Lưu ý về accuracy:** 73.59% trên tập writer-independent (người viết chưa từng thấy) với 62 classes là kết quả hợp lý — bài toán khó vì phong cách viết tay trong không khí khác nhau rất lớn giữa các người dùng.

---

## Cấu trúc dự án

```
air_writing/
├── notebook/
│   ├── air_writing_train_emnist.ipynb   # Giai đoạn 1: train CNN trên EMNIST
│   └── air_writing_train_uji.ipynb      # Giai đoạn 2: transfer learning trên UJI
├── air_writing_app.py                   # App chính — webcam realtime
├── label_map_v2.json                    # Mapping index → ký tự (62 classes)
├── HUONG_DAN.md                         # Hướng dẫn chi tiết sử dụng
├── requirements.txt
└── .gitignore
```

> ⚠️ **File model (`.h5`) không có trong repo** (kích thước lớn). `hand_landmarker.task` sẽ tự động tải về khi chạy app lần đầu. Xem hướng dẫn tạo lại model bên dưới.

---

## Cài đặt

```bash
# Tạo virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# Cài thư viện
pip install -r requirements.txt
```

---

## Tạo lại model từ đầu

**Bước 1:** Chạy `notebook/air_writing_train_emnist.ipynb` trên Google Colab (GPU T4)
→ Download `air_writing_model.h5`

**Bước 2:** Chạy `notebook/air_writing_train_uji.ipynb` trên Google Colab
→ Upload `air_writing_model.h5` khi được yêu cầu (Cell 6)
→ Download `air_writing_model_v2.h5` và `label_map_v2.json`

Đặt 2 file vào thư mục gốc của project.

---

## Chạy ứng dụng

```bash
python air_writing_app.py
```

> Lần đầu chạy, app sẽ tự tải `hand_landmarker.task` (~7MB). Từ lần sau sẽ dùng file đã có sẵn.

---

## Classes (62 ký tự)

```
Chữ số : 0 1 2 3 4 5 6 7 8 9
Hoa    : A B C D E F G H I J K L M N O P Q R S T U V W X Y Z
Thường : a b c d e f g h i j k l m n o p q r s t u v w x y z
```

---

## Tech Stack

| Thành phần | Công nghệ |
|---|---|
| Hand tracking | MediaPipe Hand Landmarker |
| Model training | TensorFlow / Keras |
| Computer vision | OpenCV |
| Transfer learning | EMNIST → UJI Pen Characters |
| Runtime | Python 3.9 – 3.12 |
