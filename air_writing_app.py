"""
Air Writing Recognition App
============================
Dùng webcam + MediaPipe (Tasks API mới) để theo dõi đầu ngón trỏ, cho phép
"viết" ký tự trong không khí, sau đó dùng model CNN (train trên EMNIST
Balanced) để nhận dạng ký tự vừa viết.

Cách dùng:
    - Đưa tay lên trước webcam, chỉ dùng NGÓN TRỎ để "viết"
    - Giơ CẢ NGÓN TRỎ + NGÓN GIỮA (2 ngón) để TẠM DỪNG vẽ (nhấc bút)
    - Nhấn phím:
        'p'  -> Dự đoán ký tự vừa viết
        'c'  -> Xóa canvas (viết lại)
        'q'  -> Thoát chương trình

Yêu cầu file (đặt cùng thư mục với script):
    - air_writing_model.h5   (model đã train)
    - label_map.json         (bảng ánh xạ label -> ký tự)

Lần chạy đầu tiên, script sẽ tự tải model theo dõi bàn tay của Google
(hand_landmarker.task, ~7MB) về cùng thư mục nếu chưa có.
"""

import cv2
import numpy as np
import json
import os
import time
import urllib.request
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ============================================================
# 1. CẤU HÌNH
# ============================================================
MODEL_PATH = "air_writing_model_v2.h5"
LABEL_MAP_PATH = "label_map_v2.json"

HAND_MODEL_PATH = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

CANVAS_WIDTH, CANVAS_HEIGHT = 640, 480
BRUSH_THICKNESS = 8

# Chỉ số landmark bàn tay (chuẩn 21 điểm MediaPipe, không đổi giữa các API)
INDEX_FINGER_TIP = 8
INDEX_FINGER_PIP = 6
MIDDLE_FINGER_TIP = 12
MIDDLE_FINGER_PIP = 10

# Các cặp điểm để vẽ khung xương bàn tay (thay cho mp_drawing cũ)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # ngón cái
    (0, 5), (5, 6), (6, 7), (7, 8),          # ngón trỏ
    (5, 9), (9, 10), (10, 11), (11, 12),     # ngón giữa
    (9, 13), (13, 14), (14, 15), (15, 16),   # ngón áp út
    (13, 17), (17, 18), (18, 19), (19, 20),  # ngón út
    (0, 17),
]


# ============================================================
# 2. TẢI MODEL BÀN TAY (nếu chưa có) + LOAD MODEL CNN + LABEL MAP
# ============================================================
def ensure_hand_model():
    if not os.path.exists(HAND_MODEL_PATH):
        print("Đang tải model theo dõi bàn tay (chỉ tải 1 lần)...")
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
        print("✅ Đã tải xong hand_landmarker.task")


def load_resources():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy '{MODEL_PATH}'. Hãy đặt file model cùng thư mục với script."
        )
    if not os.path.exists(LABEL_MAP_PATH):
        raise FileNotFoundError(
            f"Không tìm thấy '{LABEL_MAP_PATH}'. Hãy đặt file label map cùng thư mục với script."
        )

    print("Đang load model CNN...")
    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    label_map = {int(k): v for k, v in raw_map.items()}

    print("✅ Load model CNN + label map thành công")
    return model, label_map


# ============================================================
# 3. TIỀN XỬ LÝ ẢNH VẼ -> ĐẦU VÀO MODEL (28x28x1)
# ============================================================
def preprocess_canvas(canvas_gray):
    coords = cv2.findNonZero(canvas_gray)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)
    pad = 20
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(canvas_gray.shape[1], x + w + pad), min(canvas_gray.shape[0], y + h + pad)
    cropped = canvas_gray[y0:y1, x0:x1]

    h_c, w_c = cropped.shape
    size = max(h_c, w_c)
    square = np.zeros((size, size), dtype=np.uint8)
    y_off = (size - h_c) // 2
    x_off = (size - w_c) // 2
    square[y_off:y_off + h_c, x_off:x_off + w_c] = cropped

    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0

    return normalized.reshape(1, 28, 28, 1)


# ============================================================
# 4. MAIN LOOP
# ============================================================
def main():
    ensure_hand_model()
    model, label_map = load_resources()

    base_options = mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CANVAS_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CANVAS_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Không mở được webcam. Kiểm tra lại kết nối / quyền truy cập camera.")

    canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=np.uint8)
    prev_point = None
    smoothed_point = None
    SMOOTHING_ALPHA = 0.4  # nhỏ hơn = mượt hơn (nhưng trễ hơn) | 1.0 = tắt smoothing
    prediction_text = "Chua co du doan"
    confidence_text = ""
    start_time = time.time()

    print("\n=== AIR WRITING APP ===")
    print("Ngon tro: ve | 2 ngon (tro+giua): nhac but")
    print("Phim 'p': du doan | 'c': xoa | 'q': thoat\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (CANVAS_WIDTH, CANVAS_HEIGHT))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        drawing_mode = False
        finger_point = None

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]  # 21 điểm, mỗi điểm có .x .y (chuẩn hóa [0,1])
            h, w, _ = frame.shape

            # Vẽ khung xương bàn tay
            for (i, j) in HAND_CONNECTIONS:
                p1 = (int(hand[i].x * w), int(hand[i].y * h))
                p2 = (int(hand[j].x * w), int(hand[j].y * h))
                cv2.line(frame, p1, p2, (255, 255, 255), 1)
            for lm in hand:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (200, 200, 0), -1)

            index_tip = hand[INDEX_FINGER_TIP]
            index_pip = hand[INDEX_FINGER_PIP]
            middle_tip = hand[MIDDLE_FINGER_TIP]
            middle_pip = hand[MIDDLE_FINGER_PIP]

            index_up = index_tip.y < index_pip.y
            middle_up = middle_tip.y < middle_pip.y

            finger_point = (int(index_tip.x * w), int(index_tip.y * h))
            drawing_mode = index_up and not middle_up

        if finger_point is not None:
            # Exponential smoothing: giảm rung/giật do tay run hoặc MediaPipe bắt sai frame
            if smoothed_point is None:
                smoothed_point = finger_point
            else:
                sx = SMOOTHING_ALPHA * finger_point[0] + (1 - SMOOTHING_ALPHA) * smoothed_point[0]
                sy = SMOOTHING_ALPHA * finger_point[1] + (1 - SMOOTHING_ALPHA) * smoothed_point[1]
                smoothed_point = (int(sx), int(sy))

            cv2.circle(frame, smoothed_point, 8, (0, 255, 0) if drawing_mode else (0, 0, 255), -1)

            if drawing_mode:
                if prev_point is not None:
                    cv2.line(canvas, prev_point, smoothed_point, 255, BRUSH_THICKNESS)
                prev_point = smoothed_point
            else:
                prev_point = None
        else:
            prev_point = None
            smoothed_point = None

        canvas_color = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        canvas_color[:, :, 0] = 0
        display = cv2.addWeighted(frame, 0.6, canvas_color, 0.8, 0)

        cv2.putText(display, f"Du doan: {prediction_text} {confidence_text}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, "p: du doan | c: xoa | q: thoat",
                    (10, CANVAS_HEIGHT - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Air Writing Recognition", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('c'):
            canvas = np.zeros((CANVAS_HEIGHT, CANVAS_WIDTH), dtype=np.uint8)
            prediction_text = "Chua co du doan"
            confidence_text = ""
            print("🧹 Đã xóa canvas")
        elif key == ord('p'):
            processed = preprocess_canvas(canvas)
            if processed is None:
                print("⚠️ Chưa vẽ gì để dự đoán")
            else:
                preds = model.predict(processed, verbose=0)
                pred_idx = int(np.argmax(preds))
                conf = float(np.max(preds))
                char = label_map.get(pred_idx, "?")
                prediction_text = char
                confidence_text = f"({conf:.0%})"
                print(f"🔮 Dự đoán: '{char}'  (confidence: {conf:.2%})")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
