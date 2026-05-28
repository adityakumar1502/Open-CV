import cv2
import numpy as np
import dlib
import time
from imutils import face_utils
from deepface import DeepFace


cap = cv2.VideoCapture(0)


detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")


sleep = 0
drowsy = 0
active = 0

status = ""
color = (0, 0, 0)

age = ""
last_age_time = 0
age_interval = 5   # predict age every 5 sec while sleeping



def compute(ptA, ptB):
    return np.linalg.norm(ptA - ptB)


def blinked(a, b, c, d, e, f):
    up = compute(b, d) + compute(c, e)
    down = compute(a, f)

    ratio = up / (2.0 * down)

    if ratio > 0.25:
        return 2       # open eye
    elif ratio > 0.21:
        return 1       # drowsy
    else:
        return 0       # closed eye


def predict_age(face_img):
    try:
        result = DeepFace.analyze(
            face_img,
            actions=['age'],
            enforce_detection=False,
            silent=True
        )

        if isinstance(result, list):
            return str(int(result[0]["age"]))
        else:
            return str(int(result["age"]))

    except:
        return "Unknown"



while True:
    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector(gray)

    face_frame = frame.copy()

    for face in faces:

        x1 = face.left()
        y1 = face.top()
        x2 = face.right()
        y2 = face.bottom()

       
        cv2.rectangle(face_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        landmarks = predictor(gray, face)
        landmarks = face_utils.shape_to_np(landmarks)

        # Left Eye
        left_blink = blinked(
            landmarks[36], landmarks[37],
            landmarks[38], landmarks[41],
            landmarks[40], landmarks[39]
        )

        # Right Eye
        right_blink = blinked(
            landmarks[42], landmarks[43],
            landmarks[44], landmarks[47],
            landmarks[46], landmarks[45]
        )

                 
        if left_blink == 0 or right_blink == 0:

            sleep += 1
            drowsy = 0
            active = 0

            if sleep > 6:
                status = "SLEEPING !!!"
                color = (255, 0, 0)

                # Predict age every few seconds
                current_time = time.time()

                if current_time - last_age_time > age_interval:

                    face_crop = frame[y1:y2, x1:x2]

                    if face_crop.size != 0:
                        age = predict_age(face_crop)
                        last_age_time = current_time

        elif left_blink == 1 or right_blink == 1:

            sleep = 0
            active = 0
            drowsy += 1

            if drowsy > 6:
                status = "DROWSY !"
                color = (0, 0, 255)

        else:

            drowsy = 0
            sleep = 0
            active += 1

            if active > 6:
                status = "ACTIVE :)"
                color = (0, 255, 0)

        cv2.putText(
            frame,
            status,
            (100, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            3
        )

        
        if status == "SLEEPING !!!":
            cv2.putText(
                frame,
                f"Age: {age}",
                (100, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

        
        for n in range(0, 68):
            (x, y) = landmarks[n]
            cv2.circle(face_frame, (x, y), 1, (255, 255, 255), -1)

    cv2.imshow("Frame", frame)
    cv2.imshow("Detector", face_frame)

    key = cv2.waitKey(1)

    # ESC KEY TO EXIT
    if key == 27:   
        break
    
cap.release()
cv2.destroyAllWindows()