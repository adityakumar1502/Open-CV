import cv2
import mediapipe as mp
import customtkinter as ctk
from PIL import Image, ImageTk
from datetime import datetime

current_hour = datetime.now().hour

if current_hour < 18 or current_hour >= 22:
    print("Application works only between 6 PM and 10 PM")
    exit()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Real-Time Sign Language Detector")
app.geometry("1000x700")

camera_on = False
cap = None

title = ctk.CTkLabel(
    app,
    text="REAL-TIME SIGN LANGUAGE DETECTOR",
    font=("Arial", 30, "bold")
)
title.pack(pady=20)

video_label = ctk.CTkLabel(app, text="")
video_label.pack(pady=20)

prediction_label = ctk.CTkLabel(
    app,
    text="Predicted Sign: None",
    font=("Arial", 25, "bold"),
    text_color="cyan"
)
prediction_label.pack(pady=10)

def detect_gesture(hand_landmarks):

    tips = [4, 8, 12, 16, 20]

    fingers = []

    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    for tip in tips[1:]:

        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    if fingers == [1,1,1,1,1]:
        return "HELLO"

    elif fingers == [0,0,0,0,0]:
        return "STOP"

    elif fingers == [1,0,0,0,0]:
        return "YES"

    elif fingers == [0,1,0,0,0]:
        return "ONE"

    elif fingers == [0,1,1,0,0]:
        return "PEACE"

    return "UNKNOWN"

def update_frame():

    global cap, camera_on

    if camera_on:

        ret, frame = cap.read()

        if ret:

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            prediction = "No Hand Detected"

            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    prediction = detect_gesture(hand_landmarks)

            prediction_label.configure(
                text=f"Predicted Sign: {prediction}"
            )

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            img = Image.fromarray(rgb_frame)

            img = img.resize((700, 500))

            imgtk = ImageTk.PhotoImage(image=img)

            video_label.imgtk = imgtk
            video_label.configure(image=imgtk)

        app.after(10, update_frame)

def start_camera():

    global cap, camera_on

    if not camera_on:

        cap = cv2.VideoCapture(0)

        camera_on = True

        update_frame()

def stop_camera():

    global cap, camera_on

    camera_on = False

    if cap:
        cap.release()

button_frame = ctk.CTkFrame(app)
button_frame.pack(pady=20)

start_btn = ctk.CTkButton(
    button_frame,
    text="Start Camera",
    command=start_camera,
    width=200,
    height=50,
    font=("Arial", 18, "bold")
)
start_btn.grid(row=0, column=0, padx=20)

stop_btn = ctk.CTkButton(
    button_frame,
    text="Stop Camera",
    command=stop_camera,
    width=200,
    height=50,
    font=("Arial", 18, "bold"),
    fg_color="red",
    hover_color="darkred"
)
stop_btn.grid(row=0, column=1, padx=20)

app.mainloop()