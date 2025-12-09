import cv2
import os

person_name = "worker1"  # You can change this to your name
data_path = "dataset/" + person_name

if not os.path.exists(data_path):
    os.makedirs(data_path)

cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
total_images = 60  # Number of face images to collect

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]
        cv2.imwrite(f"{data_path}/{count}.jpg", face_img)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"Capturing: {count}/{total_images}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Capture Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= total_images:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Face data saved in: {data_path}")
