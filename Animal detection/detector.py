from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolov8n.pt")

# Carnivorous animals
carnivores = [
    "bear",
    "cat",
    "dog"
]

# Supported animal classes
animal_classes = [
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe"
]


def process_frame(frame):

    results = model(frame)

    carnivore_count = 0

    detected_animals = []

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            label = model.names[cls]

            if label in animal_classes:

                detected_animals.append(label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                confidence = float(box.conf[0])

                # Carnivore logic
                if label in carnivores:

                    color = (0, 0, 255)
                    carnivore_count += 1

                else:

                    color = (0, 255, 0)

                # Draw box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                # Label
                text = f"{label} {confidence:.2f}"

                text_y = max(y1 - 10, 30)

                (text_width, text_height), _ = cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    2
                )

                cv2.rectangle(
                    frame,
                    (x1, text_y - text_height - 10),
                    (x1 + text_width, text_y),
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    text,
                    (x1, text_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

    return frame, carnivore_count, detected_animals