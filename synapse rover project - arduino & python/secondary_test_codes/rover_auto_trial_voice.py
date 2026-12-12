
import cv2
import serial
import time
from ultralytics import YOLO
import json
import queue
import sounddevice as sd
import threading
from vosk import Model, KaldiRecognizer

# ==========================================
# CONFIGURATION
# ==========================================

CAMERA_URL = "http://192.168.43.116:8080/video"
ARDUINO_PORT = "COM4"
BAUD_RATE = 9600

MODEL_NAME = "yolo11n.pt"
CONFIDENCE = 0.40

STOP_DISTANCE_CM = 35.0
MAX_VALID_DISTANCE_CM = 350.0
SENSOR_TIMEOUT = 1.5

# ==========================================
# PHONE MICROPHONE / VOICE CONTROL
# ==========================================


VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"

voice_enabled = True
voice_queue = queue.Queue()
voice_stop_event = threading.Event()

voice_command = None
voice_until = 0.0
voice_status = "VOICE CONTROL ON"

# Negative/positive values rotate the camera image in opposite directions.
# Adjust this to straighten your camera.
ROTATION_DEGREES = -90.0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Duration of each short steering action.
TURN_DURATION = 0.30

# Recognized objects that may represent obstacles.
OBSTACLE_CLASSES = {
    "person", "bicycle", "car", "motorcycle",
    "bus", "truck", "boat", "bench", "dog", "cat",
    "chair", "couch", "potted plant", "backpack",
    "suitcase", "bottle", "cup", "book", "laptop",
    "tv", "sports ball", "bird", "horse", "wall"
}

# ==========================================
# INITIALIZE
# ==========================================

print("Loading AI model...")
model = YOLO(MODEL_NAME)

print("Connecting to Arduino...")
bt = serial.Serial(
    ARDUINO_PORT,
    BAUD_RATE,
    timeout=0.05
)

# Some boards reset when the serial connection opens.
time.sleep(2)
bt.reset_input_buffer()

print("Connecting to camera...")
cap = cv2.VideoCapture(CAMERA_URL)

if not cap.isOpened():
    try:
        bt.write(b"X")
        bt.close()
    except Exception:
        pass
    raise RuntimeError(
        "Camera connection failed. Check CAMERA_URL and your phone's stream."
    )

WINDOW_NAME = "Rover AI"

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    WINDOW_NAME,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ==========================================
# STATE
# ==========================================

autonomous = False
distance_cm = None
last_sensor_time = 0.0
last_request_time = 0.0
rx_buffer = ""

last_motion_command = None
turn_command = None
turn_until = 0.0
camera_failures = 0


# ==========================================
# SERIAL COMMUNICATION
# ==========================================

def send_motion(command):
    """Send motor commands only when they change."""
    global last_motion_command

    if command != last_motion_command:
        bt.write(command.encode("ascii"))
        last_motion_command = command


def read_sensor_messages():
    """Parse DATA,temp,humidity,gas,moisture,distance."""
    global rx_buffer, distance_cm, last_sensor_time

    waiting = bt.in_waiting

    if waiting:
        rx_buffer += bt.read(waiting).decode(
            "ascii", errors="ignore"
        )

    while "\n" in rx_buffer:
        line, rx_buffer = rx_buffer.split("\n", 1)
        line = line.strip()

        if not line.startswith("DATA,"):
            continue

        try:
            fields = line.split(",")

            if len(fields) != 6:
                continue

            new_distance = float(fields[5])

            if 2 <= new_distance <= MAX_VALID_DISTANCE_CM:
                distance_cm = new_distance
                last_sensor_time = time.monotonic()
            else:
                distance_cm = None
                last_sensor_time = 0.0

        except (ValueError, IndexError):
            continue


# ==========================================
# CAMERA PROCESSING
# ==========================================

def rotate_and_resize(frame):
    """Rotate the image to correct tilt and resize for processing."""
    height, width = frame.shape[:2]
    center = (width / 2, height / 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        ROTATION_DEGREES,
        1.0
    )

    rotated = cv2.warpAffine(
        frame,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_CONSTANT
    )

    return cv2.resize(
        rotated,
        (FRAME_WIDTH, FRAME_HEIGHT)
    )


def get_detections(result):
    """Extract detected object names, positions, and confidence."""
    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:
        confidence = float(box.conf[0])

        if confidence < CONFIDENCE:
            continue

        class_id = int(box.cls[0])
        label = model.names[class_id]

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        detections.append({
            "label": label,
            "confidence": confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "center_x": (x1 + x2) // 2,
            "area": max(0, x2 - x1) * max(0, y2 - y1)
        })

    return detections


def start_turn(command, now):
    """Start a short turn without blocking camera updates."""
    global turn_command, turn_until

    turn_command = command
    turn_until = now + TURN_DURATION


def choose_turn(detections, width):
    """
    Basic visual heuristic for choosing a turn.
    This is not a reliable map of free space.
    """
    middle = width // 2
    left_count = 0
    right_count = 0

    for obj in detections:
        if obj["label"] == "person":
            continue

        if obj["label"] not in OBSTACLE_CLASSES:
            continue

        if obj["center_x"] < middle:
            left_count += 1
        else:
            right_count += 1

    # Arduino mapping: A = left, D = right.
    return "A" if left_count <= right_count else "D"


# ==========================================
# MAIN LOOP
# ==========================================


# ==========================================
# VOICE RECOGNITION
# ==========================================

def interpret_voice(text):
    """Convert recognized speech into approved rover actions."""
    if not voice_enabled:
        return

    text = text.lower().strip()
    print("Heard:", text)

    if any(word in text.split() for word in ["stop", "halt"]):
        voice_queue.put("X")

    elif "autonomy off" in text or "manual mode" in text:
        voice_queue.put("AUTONOMY_OFF")

    elif "autonomy on" in text or "autonomous mode" in text:
        voice_queue.put("AUTONOMY_ON")

    elif "forward" in text:
        voice_queue.put("W")

    elif "backward" in text or "reverse" in text:
        voice_queue.put("S")

    elif "left" in text:
        voice_queue.put("A")

    elif "right" in text:
        voice_queue.put("D")

    elif "distance" in text:
        voice_queue.put("DISTANCE")



def microphone_worker():
    """Capture audio from the computer microphone and recognize it offline."""
    global voice_status

    try:
        model_voice = Model(VOSK_MODEL_PATH)
        recognizer = KaldiRecognizer(model_voice, 16000)

        print("Computer microphone starting...")
        voice_status = "VOICE CONTROL ON — LISTENING"

        # Use the computer's default microphone.
        with sd.RawInputStream(
            samplerate=16000,
            blocksize=4000,
            dtype="int16",
            channels=1
        ) as microphone:

            print("Computer microphone connected. Speak a command.")

            while not voice_stop_event.is_set():
                audio, overflowed = microphone.read(2000)

                if overflowed:
                    print("Microphone audio buffer overflow.")

                if not voice_enabled:
                    continue

                if recognizer.AcceptWaveform(bytes(audio)):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").strip()

                    if text:
                        interpret_voice(text)

    except Exception as error:
        voice_status = f"MICROPHONE ERROR: {error}"
        print("Computer microphone error:", error)



print("\nAutonomy OFF.")
print("M = autonomy | V = voice toggle | X = stop")
print("F = fullscreen | Q = quit")

microphone_thread = threading.Thread(
    target=microphone_worker,
    daemon=True
)
microphone_thread.start()

send_motion("X")

try:
    while True:

        # ----------------------------------
        # Read camera frame
        # ----------------------------------

        ret, raw_frame = cap.read()

        if not ret or raw_frame is None:
            send_motion("X")
            camera_failures += 1

            if camera_failures == 1:
                print("\nCamera frame lost. Rover stopped.")

            # Keep keyboard controls usable during a brief camera dropout.
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("x"):
                autonomous = False
                turn_command = None
                send_motion("X")

            elif key == ord("m"):
                autonomous = not autonomous
                turn_command = None
                send_motion("X")

            if camera_failures >= 30:
                print("Camera unavailable. Exiting safely.")
                break

            time.sleep(0.05)
            continue

        camera_failures = 0
        frame = rotate_and_resize(raw_frame)
        height, width = frame.shape[:2]
        now = time.monotonic()

        # ----------------------------------
        # Request sensor readings
        # ----------------------------------

        if now - last_request_time >= 0.25:
            bt.write(b"R")
            last_request_time = now

        read_sensor_messages()

        sensor_fresh = (
            distance_cm is not None
            and now - last_sensor_time < SENSOR_TIMEOUT
        )

        # ----------------------------------
        # AI object detection
        # ----------------------------------

        result = model.predict(
            frame,
            imgsz=320,
            conf=CONFIDENCE,
            device="cpu",
            verbose=False
        )[0]

        detections = get_detections(result)
        annotated = result.plot()

        # Approximate central forward region.
        x_left = int(width * 0.20)
        x_right = int(width * 0.80)
        y_top = int(height * 0.40)
        y_bottom = int(height * 0.95)

        cv2.rectangle(
            annotated,
            (x_left, y_top),
            (x_right, y_bottom),
            (0, 255, 255),
            2
        )

        # ----------------------------------
        # Identify objects
        # ----------------------------------

        # Stop rather than automatically approach a person.
        person_seen = any(
            obj["label"] == "person"
            for obj in detections
        )

        # Select the largest visible non-person obstacle-class object.
        targets = [
            obj for obj in detections
            if obj["label"] in OBSTACLE_CLASSES
            and obj["label"] != "person"
        ]

        target = (
            max(targets, key=lambda obj: obj["area"])
            if targets else None
        )

        center_obstacles = [
            obj for obj in detections
            if obj["label"] in OBSTACLE_CLASSES
            and obj["label"] != "person"
            and obj["x2"] > x_left
            and obj["x1"] < x_right
            and obj["y2"] > y_top
            and obj["y1"] < y_bottom
        ]
        # ----------------------------------
        # Process recognized voice commands
        # ----------------------------------

        while not voice_queue.empty():
            command = voice_queue.get_nowait()
            now = time.monotonic()

            if command == "AUTONOMY_ON":
                autonomous = True
                turn_command = None
                voice_command = None
                send_motion("X")
                voice_status = "AUTONOMY ENABLED"

            elif command == "AUTONOMY_OFF":
                autonomous = False
                turn_command = None
                voice_command = None
                send_motion("X")
                voice_status = "MANUAL MODE"

            elif command == "DISTANCE":
                if (
                    distance_cm is not None
                    and now - last_sensor_time < SENSOR_TIMEOUT
                ):
                    voice_status = f"Distance: {distance_cm:.1f} cm"
                    print(voice_status)
                else:
                    voice_status = "Distance reading unavailable"
                    print(voice_status)

            elif command in ("W", "S", "A", "D", "X"):
                # Manual voice commands take control from autonomy.
                autonomous = False
                turn_command = None

                voice_command = None if command == "X" else command

                # Brief movements, followed by an automatic stop.
                if command == "W" or command == "S":
                    voice_until = now + 0.7
                elif command == "A" or command == "D":
                    voice_until = now + TURN_DURATION
                else:
                    voice_until = now

                if command == "X":
                    send_motion("X")
                    voice_status = "VOICE STOP"
                else:
                    voice_status = f"VOICE COMMAND: {command}"

        # Stop short voice movements automatically.
        if voice_command is not None and now >= voice_until:
            voice_command = None



        # ----------------------------------
        # Autonomous decisions
        # ----------------------------------

        motion = "X"
        status = "AUTONOMY OFF"

        if not autonomous:
            turn_command = None

            if voice_command is not None and now < voice_until:
                motion = voice_command
                status = voice_status
            else:
                motion = "X"
                status = voice_status if voice_enabled else "AUTONOMY OFF"

        elif person_seen:
            motion = "X"
            turn_command = None
            status = "STOP: PERSON DETECTED"

        elif not sensor_fresh:
            motion = "X"
            turn_command = None
            status = "STOP: DISTANCE SENSOR INVALID"

        elif distance_cm <= STOP_DISTANCE_CM:
            # Stop at the ultrasonic safety threshold.
            # A short turn is allowed only after stopping.
            if turn_command is not None and now < turn_until:
                motion = turn_command
                status = (
                    "TURNING LEFT"
                    if motion == "A"
                    else "TURNING RIGHT"
                )
            else:
                turn_command = None
                motion = choose_turn(detections, width)
                start_turn(motion, now)
                status = "AVOIDING CLOSE OBSTACLE"

        elif (
            turn_command is not None
            and now < turn_until
        ):
            motion = turn_command
            status = (
                "TURNING LEFT"
                if motion == "A"
                else "TURNING RIGHT"
            )

        else:
            turn_command = None

            if target is not None:
                target_x = target["center_x"]

                # Steer toward the selected non-person object.
                if target_x < width * 0.40:
                    motion = "A"
                    start_turn(motion, now)
                    status = "STEERING LEFT TOWARD TARGET"

                elif target_x > width * 0.60:
                    motion = "D"
                    start_turn(motion, now)
                    status = "STEERING RIGHT TOWARD TARGET"

                elif center_obstacles:
                    # Object lies in the approximate forward region.
                    motion = "X"
                    status = "STOP: OBJECT IN FORWARD PATH"

                else:
                    motion = "W"
                    status = "APPROACHING NON-PERSON TARGET"

            elif center_obstacles:
                # Turn briefly and inspect the new camera view.
                motion = choose_turn(detections, width)
                start_turn(motion, now)
                status = "AVOIDING VISUAL OBSTACLE"

            else:
                motion = "W"
                status = "PATH CLEAR: MOVING FORWARD"

        send_motion(motion)

        # ----------------------------------
        # Display
        # ----------------------------------

        distance_text = (
            f"Distance: {distance_cm:.1f} cm"
            if sensor_fresh
            else "Distance: unavailable"
        )

        cv2.putText(
            annotated,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (0, 255, 0) if motion == "W" else (0, 0, 255),
            2
        )

        cv2.putText(
            annotated,
            distance_text,
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        cv2.putText(
            annotated,
            "M: autonomy | X: stop | F: fullscreen | Q: quit",
            (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        cv2.imshow(WINDOW_NAME, annotated)

        # ----------------------------------
        # Keyboard controls
        # ----------------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord("m"):
            autonomous = not autonomous
            turn_command = None
            send_motion("X")

            print(
                "\nAutonomy:",
                "ON" if autonomous else "OFF"
            )

        elif key == ord("v"):
            voice_enabled = not voice_enabled

            if not voice_enabled:
                voice_command = None
                autonomous = False
                send_motion("X")
                voice_status = "VOICE CONTROL OFF"
            else:
                voice_status = "VOICE CONTROL ON"

            print("\n" + voice_status)

        elif key == ord("x"):
            autonomous = False
            turn_command = None
            send_motion("X")
            print("\nRover stopped.")

        elif key == ord("f"):
            current_mode = cv2.getWindowProperty(
                WINDOW_NAME,
                cv2.WND_PROP_FULLSCREEN
            )

            if current_mode == cv2.WINDOW_FULLSCREEN:
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL
                )
            else:
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                )

        elif key == ord("q") or key == 27:
            autonomous = False
            send_motion("X")
            break

finally:
    
    voice_stop_event.set()

    try:
        microphone_thread.join(timeout=2)
    except Exception:
        pass
    # Attempt to stop the rover during shutdown.
    try:
        bt.write(b"X")
        bt.flush()
    except Exception:
        pass

    cap.release()
    cv2.destroyAllWindows()

    try:
        bt.close()
    except Exception:
        pass

    print("\nRover control stopped.")
