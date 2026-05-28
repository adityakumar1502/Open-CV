import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO
import os

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Car Colour Detection & Traffic Analysis")
app.geometry("1400x850")

model = YOLO("yolov8n.pt")

car_count_var = ctk.StringVar(value="Cars Detected: 0")
blue_car_var = ctk.StringVar(value="Blue Cars: 0")
people_count_var = ctk.StringVar(value="People Count: 0")

title = ctk.CTkLabel(
    app,
    text="Car Colour Detection & Traffic Analysis",
    font=("Arial", 34, "bold")
)

title.pack(pady=20)

main_frame = ctk.CTkFrame(app, corner_radius=20)
main_frame.pack(fill="both", expand=True, padx=20, pady=10)

def upload_image():

    path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    if path:
        process_image(path)

upload_btn = ctk.CTkButton(
    main_frame,
    text="Upload Traffic Image",
    font=("Arial", 22, "bold"),
    width=300,
    height=55,
    command=upload_image,
    corner_radius=15
)

upload_btn.pack(pady=20)

content_frame = ctk.CTkFrame(
    main_frame,
    fg_color="transparent"
)

content_frame.pack(
    fill="both",
    expand=True,
    padx=20,
    pady=10
)

left_frame = ctk.CTkFrame(
    content_frame,
    corner_radius=15
)

left_frame.pack(
    side="left",
    padx=20,
    pady=10,
    expand=True
)

right_frame = ctk.CTkFrame(
    content_frame,
    corner_radius=15
)

right_frame.pack(
    side="right",
    padx=20,
    pady=10,
    expand=True
)

input_text = ctk.CTkLabel(
    left_frame,
    text="Input Image",
    font=("Arial", 26, "bold")
)

input_text.pack(pady=15)

output_text = ctk.CTkLabel(
    right_frame,
    text="Detection Output",
    font=("Arial", 26, "bold")
)

output_text.pack(pady=15)

input_label = ctk.CTkLabel(left_frame, text="")
input_label.pack(padx=20, pady=20)

output_label = ctk.CTkLabel(right_frame, text="")
output_label.pack(padx=20, pady=20)

stats_frame = ctk.CTkFrame(
    main_frame,
    corner_radius=15
)

stats_frame.pack(pady=15)

car_label = ctk.CTkLabel(
    stats_frame,
    textvariable=car_count_var,
    font=("Arial", 22)
)

car_label.pack(pady=5)

blue_label = ctk.CTkLabel(
    stats_frame,
    textvariable=blue_car_var,
    font=("Arial", 22)
)

blue_label.pack(pady=5)

people_label = ctk.CTkLabel(
    stats_frame,
    textvariable=people_count_var,
    font=("Arial", 22)
)

people_label.pack(pady=5)

def detect_colour(crop):

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([140, 255, 255])

    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    blue_pixels = cv2.countNonZero(mask)

    total_pixels = crop.shape[0] * crop.shape[1]

    if total_pixels == 0:
        return False

    ratio = blue_pixels / total_pixels

    return ratio > 0.1

def process_image(path):

    image = cv2.imread(path)

    results = model(image)

    car_count = 0
    blue_car_count = 0
    people_count = 0

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            conf = float(box.conf[0])

            if conf < 0.5:
                continue

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            label = model.names[cls]

            if label in ["car", "truck", "bus"]:

                car_count += 1

                crop = image[y1:y2, x1:x2]

                is_blue = detect_colour(crop)

                if is_blue:

                    blue_car_count += 1

                    rect_color = (255, 0, 0)

                    text = "Blue Car"

                else:

                    rect_color = (0, 255, 255)

                    text = "Other Car"

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    rect_color,
                    3
                )

                cv2.putText(
                    image,
                    text,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    rect_color,
                    2
                )

            elif label == "person":

                people_count += 1

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    3
                )

                cv2.putText(
                    image,
                    "Person",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

    car_count_var.set(
        f"Cars Detected: {car_count}"
    )

    blue_car_var.set(
        f"Blue Cars: {blue_car_count}"
    )

    people_count_var.set(
        f"People Count: {people_count}"
    )

    os.makedirs("outputs", exist_ok=True)

    output_path = "outputs/output.jpg"

    cv2.imwrite(output_path, image)

    display_images(path, output_path)

def display_images(input_path, output_path):

    input_img = Image.open(input_path)

    input_img = input_img.resize((500, 400))

    input_photo = ImageTk.PhotoImage(input_img)

    input_label.configure(image=input_photo)

    input_label.image = input_photo

    output_img = Image.open(output_path)

    output_img = output_img.resize((500, 400))

    output_photo = ImageTk.PhotoImage(output_img)

    output_label.configure(image=output_photo)

    output_label.image = output_photo

app.mainloop()