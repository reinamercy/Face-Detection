import cv2
import numpy as np
import os

# Initialize camera
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
if not cap.isOpened():
    print("ERROR: Camera not detected.")
    exit()

# Ensure data folder exists
dataset_path = './data/'
os.makedirs(dataset_path, exist_ok=True)

# Load face cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_alt.xml")

skip = 0
face_data = []
file_name = input("Enter the name of the person : ")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)
    if len(faces) == 0:
        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    faces = sorted(faces, key=lambda f: f[2] * f[3])
    x, y, w, h = faces[-1]
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

    offset = 10
    face_section = frame[y-offset:y+h+offset, x-offset:x+w+offset]
    face_section = cv2.resize(face_section, (100, 100), cv2.INTER_AREA)

    skip += 1
    if skip % 10 == 0:
        face_data.append(face_section)
        print(f"Captured {len(face_data)} images")

        # Stop after capturing 30 images
        if len(face_data) >= 30:
            print("Reached 30 images. Stopping capture.")
            break

    cv2.imshow("Frame", frame)
    cv2.imshow("Face Section", face_section)

    key_pressed = cv2.waitKey(1) & 0xFF
    if key_pressed == ord('q'):
        break

face_data = np.asarray(face_data)
face_data = face_data.reshape((face_data.shape[0], -1))
np.save(dataset_path + file_name + '.npy', face_data)
print(f"Data saved at {dataset_path + file_name + '.npy'}")

cap.release()
cv2.destroyAllWindows()
