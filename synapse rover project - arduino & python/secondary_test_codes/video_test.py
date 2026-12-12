
import cv2
import time

URL = "http://192.168.43.116:8080/video"

cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)

# Give the stream a moment to initialize
time.sleep(1)

if not cap.isOpened():
    print("Cannot open stream. Check the URL.")
else:
    print("Camera connected!")

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Frame read failed. Reconnecting...")

            cap.release()
            time.sleep(2)
            cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)
            continue

        cv2.imshow("Rover Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
