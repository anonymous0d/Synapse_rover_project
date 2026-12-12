import cv2
import serial
import time
from ultralytics import YOLO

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

# Calibrate these thresholds for your own sensors.
TEMP_MIN_C = 0.0
TEMP_MAX_C = 40.0
HUMIDITY_MAX_PERCENT = 90.0
GAS_ALERT_THRESHOLD = 400.0
HAZARD_SENSOR_TIMEOUT = 2.0

ROTATION_DEGREES = -90.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TURN_DURATION = 0.30

YOLO_INTERVAL = 0.24
YOLO_IMAGE_SIZE = 320

OBSTACLE_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "boat", "bench", "dog", "cat", "chair", "couch",
    "potted plant", "backpack", "suitcase", "bottle", "cup",
    "book", "laptop", "tv", "sports ball", "bird", "horse"
}

# ==========================================
# INITIALIZATION
# ==========================================

print("Loading YOLO model...", flush=True)
model = YOLO(MODEL_NAME)
print("YOLO model loaded.", flush=True)

print("Connecting to Arduino...", flush=True)
bt = serial.Serial(ARDUINO_PORT, BAUD_RATE, timeout=0.05)
time.sleep(2)
bt.reset_input_buffer()
print("Arduino connected.", flush=True)

# Use the same camera-opening method as the known-working program.
print("Connecting to camera...", flush=True)
cap = cv2.VideoCapture(CAMERA_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    try:
        bt.write(b"X")
        bt.close()
    except Exception:
        pass
    raise RuntimeError(
        "Camera connection failed. Check CAMERA_URL and the phone stream."
    )

print("Camera stream opened.", flush=True)

WINDOW_NAME = "Rover AI"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
)

# ==========================================
# STATE
# ==========================================

temperature_c = None
humidity_pct = None
gas_value = None
moisture_value = None

hazard_monitor_enabled = True
area_status = "AREA STATUS: WAITING FOR SENSOR DATA"
hazard_reason = ""

autonomous = False
distance_cm = None
last_sensor_time = 0.0
last_request_time = 0.0
rx_buffer = ""

last_motion_command = None
turn_command = None
turn_until = 0.0
avoid_phase = None
avoid_until = 0.0
camera_failures = 0

last_detections = []
last_result = None
last_yolo_time = 0.0


# ==========================================
# SERIAL / UI HELPERS
# ==========================================

def send_motion(command):
    """Send motor commands only when they change."""
    global last_motion_command
    if command != last_motion_command:
        bt.write(command.encode("ascii"))
        last_motion_command = command


def toggle_hazard_monitor(event, x, y, flags, param):
    global hazard_monitor_enabled, autonomous, turn_command, avoid_phase

    if FRAME_WIDTH - 205 <= x <= FRAME_WIDTH - 10 and 70 <= y <= 110:
        hazard_monitor_enabled = not hazard_monitor_enabled
        if hazard_monitor_enabled:
            autonomous = False
            turn_command = None
            avoid_phase = None
            send_motion("X")
        print(
            "Hazard Monitor:",
            "ON" if hazard_monitor_enabled else "OFF",
            flush=True
        )


cv2.setMouseCallback(WINDOW_NAME, toggle_hazard_monitor)


def read_sensor_messages():
    """Parse DATA,temp,humidity,gas,moisture,distance messages."""
    global rx_buffer, distance_cm, last_sensor_time
    global temperature_c, humidity_pct, gas_value, moisture_value

    waiting = bt.in_waiting
    if waiting:
        rx_buffer += bt.read(waiting).decode("ascii", errors="ignore")

    while "\n" in rx_buffer:
        line, rx_buffer = rx_buffer.split("\n", 1)
        line = line.strip()

        if not line.startswith("DATA,"):
            continue

        try:
            fields = line.split(",")
            if len(fields) != 6:
                continue

            temp, humidity, gas, moisture, distance = map(float, fields[1:])
            values = [temp, humidity, gas, moisture, distance]

            if not all(value == value and abs(value) != float("inf")
                       for value in values):
                continue

            temperature_c = temp
            humidity_pct = humidity
            gas_value = gas
            moisture_value = moisture

            if 2 <= distance <= MAX_VALID_DISTANCE_CM:
                distance_cm = distance
                last_sensor_time = time.monotonic()
            else:
                distance_cm = None
                last_sensor_time = 0.0

        except (ValueError, IndexError):
            continue


def evaluate_hazard(now):
    """Return environmental status and a safety-stop reason, if any."""
    if (
        last_sensor_time == 0.0
        or now - last_sensor_time >= HAZARD_SENSOR_TIMEOUT
        or any(value is None for value in (
            temperature_c, humidity_pct, gas_value, moisture_value, distance_cm
        ))
    ):
        return "AREA STATUS: UNKNOWN", "Sensor data missing or stale"

    problems = []
    if not TEMP_MIN_C <= temperature_c <= TEMP_MAX_C:
        problems.append("Temperature outside configured range")
    if not 0 <= humidity_pct <= HUMIDITY_MAX_PERCENT:
        problems.append("Humidity outside configured range")
    if gas_value >= GAS_ALERT_THRESHOLD:
        problems.append("Gas sensor alert")

    if problems:
        return "AREA STATUS: HAZARD ALERT", "; ".join(problems)

    return "AREA STATUS: NO CONFIGURED ALERTS", ""


# ==========================================
# CAMERA / DETECTION HELPERS
# ==========================================

def rotate_and_resize(frame):
    height, width = frame.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, ROTATION_DEGREES, 1.0)
    rotated = cv2.warpAffine(
        frame, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT
    )
    return cv2.resize(rotated, (FRAME_WIDTH, FRAME_HEIGHT))


def get_detections(result):
    detections = []
    if result.boxes is None:
        return detections

    for box in result.boxes:
        confidence = float(box.conf[0])
        if confidence < CONFIDENCE:
            continue

        class_id = int(box.cls[0])
        label = model.names[class_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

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
    global turn_command, turn_until
    turn_command = command
    turn_until = now + TURN_DURATION


def choose_turn(detections, width, height=480):
    """Estimate which side has fewer detected objects; not a safety guarantee."""
    left_score = 0.0
    right_score = 0.0
    image_area = max(1, width * height)

    for obj in detections:
        if obj["label"] not in OBSTACLE_CLASSES or obj["label"] == "person":
            continue

        box_area = max(0, obj["x2"] - obj["x1"]) * max(
            0, obj["y2"] - obj["y1"]
        )
        size_score = box_area / image_area
        near_score = 0.5 + 0.5 * (obj["y2"] / max(1, height))
        penalty = size_score * near_score

        if obj["center_x"] < width * 0.45:
            left_score += penalty
        if obj["center_x"] > width * 0.55:
            right_score += penalty

    if left_score > 0.25 and right_score > 0.25:
        return None
    return "A" if left_score <= right_score else "D"


# ==========================================
# MAIN LOOP
# ==========================================

print("\nAutonomy OFF.")
print("M = toggle autonomy | X = stop | F = fullscreen | Q = quit")
send_motion("X")

try:
    while True:
        # 1. Read a camera frame.
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            send_motion("X")
            camera_failures += 1
            if camera_failures == 1:
                print("\nCamera frame lost. Rover stopped.", flush=True)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("x"):
                autonomous = False
                turn_command = None
                avoid_phase = None
                send_motion("X")
            elif key == ord("m"):
                autonomous = not autonomous
                turn_command = None
                avoid_phase = None
                send_motion("X")

            if camera_failures >= 30:
                print("Camera unavailable. Exiting safely.", flush=True)
                break
            time.sleep(0.05)
            continue

        camera_failures = 0
        frame = rotate_and_resize(raw_frame)
        height, width = frame.shape[:2]
        now = time.monotonic()

        # 2. Poll Arduino and parse incoming sensor messages every loop.
        if now - last_request_time >= 0.25:
            bt.write(b"R")
            last_request_time = now
        read_sensor_messages()

        sensor_fresh = (
            distance_cm is not None
            and now - last_sensor_time < SENSOR_TIMEOUT
        )

        # 3. Run YOLO at a limited rate to keep the display responsive.
        if last_result is None or now - last_yolo_time >= YOLO_INTERVAL:
            last_result = model.predict(
                frame,
                imgsz=YOLO_IMAGE_SIZE,
                conf=CONFIDENCE,
                device="cpu",
                verbose=False,
                half=False
            )[0]
            last_detections = get_detections(last_result)
            last_yolo_time = time.monotonic()

        detections = last_detections
        annotated = last_result.plot(img=frame.copy())

        x_left = int(width * 0.20)
        x_right = int(width * 0.80)
        y_top = int(height * 0.40)
        y_bottom = int(height * 0.95)
        cv2.rectangle(
            annotated, (x_left, y_top), (x_right, y_bottom), (0, 255, 255), 2
        )

        # 4. Identify objects.
        person_seen = any(obj["label"] == "person" for obj in detections)

        targets = [
            obj for obj in detections
            if obj["label"] in OBSTACLE_CLASSES and obj["label"] != "person"
        ]
        target = max(targets, key=lambda obj: obj["area"]) if targets else None

        center_obstacles = [
            obj for obj in detections
            if obj["label"] in OBSTACLE_CLASSES
            and obj["x2"] > x_left and obj["x1"] < x_right
            and obj["y2"] > y_top and obj["y1"] < y_bottom
        ]

        # 5. Autonomous movement decisions.
        motion = "X"
        status = "AUTONOMY OFF"

        if not autonomous:
            turn_command = None
            avoid_phase = None
            status = "AUTONOMY OFF"

        elif person_seen:
            turn_command = None
            avoid_phase = None
            status = "STOP: PERSON DETECTED"

        elif not sensor_fresh:
            turn_command = None
            avoid_phase = None
            status = "STOP: DISTANCE SENSOR INVALID"

        elif distance_cm <= STOP_DISTANCE_CM:
            if avoid_phase is None:
                avoid_phase = "reverse"
                avoid_until = now + 0.35
                turn_command = None
                motion = "S"
                status = "REVERSING FROM OBSTACLE"

            elif avoid_phase == "reverse":
                if now < avoid_until:
                    motion = "S"
                    status = "REVERSING FROM OBSTACLE"
                else:
                    direction = choose_turn(detections, width, height)
                    if direction is None:
                        avoid_phase = None
                        motion = "X"
                        status = "STOP: BOTH SIDES LOOK BLOCKED"
                    else:
                        turn_command = direction
                        avoid_phase = "turn"
                        avoid_until = now + TURN_DURATION
                        motion = direction
                        status = (
                            "AVOIDING: TURN LEFT" if direction == "A"
                            else "AVOIDING: TURN RIGHT"
                        )

            elif avoid_phase == "turn":
                if now < avoid_until:
                    motion = turn_command
                    status = (
                        "AVOIDING: TURN LEFT" if motion == "A"
                        else "AVOIDING: TURN RIGHT"
                    )
                else:
                    avoid_phase = None
                    turn_command = None
                    motion = "X"
                    status = "STOP: RECHECKING DISTANCE"

        elif avoid_phase is not None:
            avoid_phase = None
            turn_command = None
            motion = "X"
            status = "OBSTACLE CLEARING: RECHECKING"

        elif turn_command is not None and now < turn_until:
            motion = turn_command
            status = "TURNING LEFT" if motion == "A" else "TURNING RIGHT"

        else:
            turn_command = None
            if target is not None:
                target_x = target["center_x"]
                if target_x < width * 0.40:
                    motion = "A"
                    start_turn(motion, now)
                    status = "STEERING LEFT TOWARD TARGET"
                elif target_x > width * 0.60:
                    motion = "D"
                    start_turn(motion, now)
                    status = "STEERING RIGHT TOWARD TARGET"
                elif center_obstacles:
                    motion = "X"
                    status = "STOP: OBJECT IN FORWARD PATH"
                else:
                    motion = "W"
                    status = "APPROACHING NON-PERSON TARGET"
            elif center_obstacles:
                direction = choose_turn(detections, width, height)
                if direction is None:
                    motion = "X"
                    status = "STOP: NO CLEAR SIDE ESTIMATED"
                else:
                    motion = direction
                    start_turn(motion, now)
                    status = "AVOIDING VISUAL OBSTACLE"
            else:
                motion = "W"
                status = "PATH CLEAR: MOVING FORWARD"

        # 6. Environmental monitor overrides motion.
        if hazard_monitor_enabled:
            area_status, hazard_reason = evaluate_hazard(now)
            if hazard_reason:
                motion = "X"
                autonomous = False
                turn_command = None
                avoid_phase = None
                status = "SAFETY STOP: " + hazard_reason
        else:
            area_status = "HAZARD MONITOR DISABLED"
            hazard_reason = ""

        send_motion(motion)

        # 7. Display information and handle keys every loop.
        distance_text = (
            f"Distance: {distance_cm:.1f} cm"
            if sensor_fresh else "Distance: unavailable"
        )

        cv2.putText(
            annotated, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.60,
            (0, 255, 0) if motion == "W" else (0, 0, 255), 2
        )
        cv2.putText(
            annotated, distance_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 2
        )
        cv2.putText(
            annotated, "M: autonomy | X: stop | F: fullscreen | Q: quit",
            (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (255, 255, 255), 1
        )

        button_color = (0, 150, 0) if hazard_monitor_enabled else (0, 0, 180)
        cv2.rectangle(
            annotated, (FRAME_WIDTH - 205, 70), (FRAME_WIDTH - 10, 110),
            button_color, -1
        )
        cv2.putText(
            annotated,
            "HAZARD MONITOR: " + ("ON" if hazard_monitor_enabled else "OFF"),
            (FRAME_WIDTH - 198, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
            (255, 255, 255), 1
        )
        cv2.putText(
            annotated, area_status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 0, 255) if hazard_reason else (0, 255, 0), 2
        )

        cv2.imshow(WINDOW_NAME, annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("m"):
            autonomous = not autonomous
            turn_command = None
            avoid_phase = None
            send_motion("X")
            print("\nAutonomy:", "ON" if autonomous else "OFF", flush=True)

        elif key == ord("x"):
            autonomous = False
            turn_command = None
            avoid_phase = None
            send_motion("X")
            print("\nRover stopped.", flush=True)

        elif key == ord("f"):
            current_mode = cv2.getWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN
            )
            target_mode = (
                cv2.WINDOW_NORMAL
                if current_mode == cv2.WINDOW_FULLSCREEN
                else cv2.WINDOW_FULLSCREEN
            )
            cv2.setWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, target_mode
            )

        elif key == ord("q") or key == 27:
            autonomous = False
            send_motion("X")
            break

finally:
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

