import cv2
import pandas as pd
from datetime import datetime
import pickle


recognizer = cv2.face.LBPHFaceRecognizer_create()

recognizer.read("Trainer/trainer.yml")


with open("Trainer/labels.pickle", "rb") as f:
    labels = pickle.load(f)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)


cam = cv2.VideoCapture(0)

attendance = []

marked = set()

print("Starting Attendance System...")

while True:

    ret, frame = cam.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        face = gray[y:y+h, x:x+w]

        face = cv2.resize(face, (200, 200))

        id, confidence = recognizer.predict(face)

       
        if confidence < 70:

            name = labels[id]

            
            if name not in marked:

                time_now = datetime.now().strftime("%H:%M:%S")

                attendance.append([name, time_now])

                marked.add(name)

                print(f"{name} marked present")

            
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"{name} ({round(confidence, 1)})",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        else:

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                "Unknown",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    cv2.imshow("Attendance System", frame)

    # EXIT KEY -> ENTER
    if cv2.waitKey(1) == 13:
        break


df = pd.DataFrame(
    attendance,
    columns=["Name", "Time"]
)

df.to_csv("attendance.csv", index=False)

print("\nAttendance Saved!")

cam.release()

cv2.destroyAllWindows()