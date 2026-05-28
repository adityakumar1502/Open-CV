import customtkinter as ctk
from tkinter import filedialog

from PIL import Image, ImageTk

import cv2

from detector import process_frame


ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")


app = ctk.CTk()

app.title("Animal Detection System")

app.geometry("1200x750")

title = ctk.CTkLabel(
    app,
    text="Animal Detection using YOLOv8",
    font=("Arial", 30, "bold")
)

title.pack(pady=20)


button_frame = ctk.CTkFrame(app)

button_frame.pack(pady=10)


# Image preview label
image_label = ctk.CTkLabel(
    app,
    text=""
)

image_label.pack(pady=20)


animals_label = ctk.CTkLabel(
    app,
    text="Detected Animals: None",
    font=("Arial", 18)
)

animals_label.pack(pady=5)


carnivore_label = ctk.CTkLabel(
    app,
    text="Carnivorous Animals Detected: 0",
    font=("Arial", 20, "bold"),
    text_color="red"
)

carnivore_label.pack(pady=10)


def display_frame(frame, carnivore_count, detected_animals):

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = Image.fromarray(frame_rgb)

    image.thumbnail((900, 500))

    image_tk = ImageTk.PhotoImage(image)

    image_label.configure(image=image_tk)

    image_label.image = image_tk

    
    animals_text = ", ".join(set(detected_animals))

    if animals_text == "":
        animals_text = "None"

    animals_label.configure(
        text=f"Detected Animals: {animals_text}"
    )

    carnivore_label.configure(
        text=f"Carnivorous Animals Detected: {carnivore_count}"
    )



def upload_image():

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )

    if not file_path:
        return

    frame = cv2.imread(file_path)

    processed_frame, carnivore_count, detected_animals = process_frame(frame)

    display_frame(
        processed_frame,
        carnivore_count,
        detected_animals
    )



def upload_video():

    file_path = filedialog.askopenfilename(
        filetypes=[("Video Files", "*.mp4 *.avi *.mov")]
    )

    if not file_path:
        return

    cap = cv2.VideoCapture(file_path)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        processed_frame, carnivore_count, detected_animals = process_frame(frame)

        display_frame(
            processed_frame,
            carnivore_count,
            detected_animals
        )

        app.update()

    cap.release()



image_button = ctk.CTkButton(
    button_frame,
    text="Upload Image",
    width=180,
    height=45,
    font=("Arial", 18, "bold"),
    command=upload_image
)

image_button.grid(row=0, column=0, padx=20)


video_button = ctk.CTkButton(
    button_frame,
    text="Upload Video",
    width=180,
    height=45,
    font=("Arial", 18, "bold"),
    command=upload_video
)

video_button.grid(row=0, column=1, padx=20)



app.mainloop()