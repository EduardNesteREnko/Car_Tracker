import cv2
import math
import random
from ultralytics import YOLO
from collections import defaultdict, deque
import numpy as np

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture("videos/traffic.mp4")

if not cap.isOpened():
    print("Video not found")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
frames_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

print(f"FPS: {fps}")
print(f"Width: {width}")
print(f"Height: {height}")
print(f"Total frames: {frames_count}")

colors = {}
track_history = defaultdict(lambda: deque(maxlen=60))
line_y = 550
counted_ids = set()

while True:
    success, frame = cap.read()

    if not success:
        break
    frame = cv2.resize(frame, (1280, 720))
    #line_y = int(frame.shape[0] * 0.86)
    results = model.track(
        frame,
        classes=[2, 3, 5, 7],
        conf=0.4,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    cv2.line(
        frame,
        (0, line_y),
        (frame.shape[1] - 1, line_y),
        (0, 255, 255),
        3
    )

    cv2.rectangle(
        frame,
        (10, 10),
        (330, 70),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Vehicles: {len(counted_ids)}",
        (20, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    boxes = results[0].boxes

    if boxes.id is not None:
        for box in boxes:

            track_id = int(box.id.item())
            class_id = int(box.cls.item())

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            track_history[track_id].append((center_x, center_y))
            history = track_history[track_id]

            if len(history) >= 2:

                previous_y = history[-2][1]
                current_y = history[-1][1]

                if (previous_y < line_y <= current_y or
                        previous_y > line_y >= current_y):

                    if track_id not in counted_ids:
                        counted_ids.add(track_id)

            if track_id not in colors:
                colors[track_id] = (
                    random.randint(50, 255),
                    random.randint(50, 255),
                    random.randint(50, 255)
                )

            color = colors[track_id]

            points = np.array(track_history[track_id], dtype=np.int32)

            cv2.polylines(
                frame,
                [points],
                isClosed=False,
                color=color,
                thickness=2
            )

            label = f"{model.names[class_id]} ID: {track_id}"

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )
            cv2.circle(
                frame,
                (center_x, center_y),
                4,
                color,
                -1
            )
            if len(history) >= 20:
                old_x, old_y = history[-10]
                current_x, current_y = history[-1]

                dx = current_x - old_x
                dy = current_y - old_y

                distance = math.hypot(dx, dy)
                if distance > 5:
                    arrow_length = 50

                    end_x = int(current_x + dx / distance * arrow_length)
                    end_y = int(current_y + dy / distance * arrow_length)

                    cv2.arrowedLine(
                        frame,
                        (current_x, current_y),
                        (end_x, end_y),
                        color,
                        3,
                        cv2.LINE_AA,
                        tipLength=0.35
                    )

    cv2.imshow("Car Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    if cv2.getWindowProperty("Car Tracking", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()