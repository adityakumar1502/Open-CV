import cv2
import os

# Input dataset folder
dataset_path = "dataset"

# Output cropped faces folder
output_path = "cropped_faces"

# Create output folder if not exists
os.makedirs(output_path, exist_ok=True)

# Load face detector
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    'haarcascade_frontalface_default.xml'
)

# Loop through each person folder
for person in os.listdir(dataset_path):

    person_input_path = os.path.join(dataset_path, person)

    person_output_path = os.path.join(output_path, person)

    os.makedirs(person_output_path, exist_ok=True)

    count = 0

    # Loop through each image
    for image_name in os.listdir(person_input_path):

        image_path = os.path.join(person_input_path, image_name)

        img = cv2.imread(image_path)

        # Skip broken images
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        # Crop faces
        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            # Resize face
            face = cv2.resize(face, (200, 200))

            save_path = os.path.join(
                person_output_path,
                f"{count}.jpg"
            )

            cv2.imwrite(save_path, face)

            count += 1

    print(f"{person} completed")

print("Face Cropping Completed")