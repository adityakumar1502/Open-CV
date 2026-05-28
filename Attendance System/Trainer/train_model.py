import cv2
import numpy as np
import os
from PIL import Image
import pickle


dataset_path = "cropped_faces"


recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []


label_map = {}

current_id = 0


for person_name in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person_name)

    # Assign ID
    label_map[current_id] = person_name

    
    for image_name in os.listdir(person_path):

        image_path = os.path.join(person_path, image_name)

        # Open image in grayscale
        img = Image.open(image_path).convert('L')

        image_np = np.array(img, 'uint8')

        faces.append(image_np)

        ids.append(current_id)

    current_id += 1


ids = np.array(ids)


recognizer.train(faces, ids)


os.makedirs("trainer", exist_ok=True)

#model
recognizer.save("trainer/trainer.yml")


with open("trainer/labels.pickle", "wb") as f:
    pickle.dump(label_map, f)

print("Model Trained Successfully!")

print("\nLabel Mapping:")
for key, value in label_map.items():
    print(f"{key} -> {value}")