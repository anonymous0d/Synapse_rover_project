"""
Rover AI + Voice Control - CustomTkinter dashboard
--------------------------------------------------
Same logic as your YOLO + Vosk voice script, with a control panel instead of
the OpenCV window.

Install:
    pip install customtkinter pillow opencv-python pyserial ultralytics
    pip install sounddevice vosk
Also keep the Vosk model folder (vosk-model-small-en-us-0.15) next to this file.

Run:  python rover_voice_ui.py

Keys (window focused, not typing in a box):
    M autonomy   V voice on/off   X stop   F fullscreen
    W / A / S / D  manual drive (hold) while autonomy is OFF
    Esc  leave fullscreen

Voice phrases: "forward", "backward / reverse", "left", "right", "stop",
"autonomy on / autonomous mode", "autonomy off / manual mode", "distance".
"""

import json
import queue
import threading
import time
import tkinter as tk
from collections import deque
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from ultralytics import YOLO        
import cv2
import customtkinter as ctk
import serial
from PIL import Image, ImageTk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ==========================================
# CONFIGURATION (same values as the original script)
# ==========================================

DEFAULT_CAMERA_URL = "http://192.168.43.59:8080/video"
DEFAULT_ARDUINO_PORT = "COM6"
BAUD_RATE = 9600

MODEL_NAME = YOLO("yolo26n.pt") 
CONFIDENCE = 0.40

MAX_VALID_DISTANCE_CM = 350.0
SENSOR_TIMEOUT = 1.5

DEFAULT_VOSK_MODEL_PATH = r"C:\Users\anand\Desktop\main arduino files from arsh home\mainCodes\rover_camera_voice_gui.py"

ROTATION_DEGREES = -90.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TURN_DURATION = 0.30

# The current motor command is re-sent this often (seconds). Needed if your
# Arduino sketch has a failsafe timeout. Set to None to send only on change.
KEEPALIVE_S = 0.25

OBSTACLE_CLASSES = {
    # --- Pedestrians & Living Things ---
    "person", "dog", "cat", "bird", "horse", "cow", "sheep",

    # --- Standard Vehicles ---
    "bicycle", "car", "motorcycle", "bus", "truck", "boat",
    "train", "airplane",

    # --- Special & Work Vehicles ---
    "forklift", "stroller", "wheelchair", "scooter", "ambulance", 
    "fire truck", "police car",

    # --- Indoor Furniture & Decor ---
    "bench", "chair", "couch", "potted plant", "bed", "dining table", 
    "toilet",

    # --- Handheld & Personal Items ---
    "backpack", "suitcase", "bottle", "cup", "book", "laptop", 
    "tv", "sports ball", "umbrella", "handbag", "tie",

    # --- Outdoor Hazards & Infrastructure ---
    "wall", "door", "fence", "pillar", "pole", "traffic light", 
    "fire hydrant", "stop sign", "parking meter", "traffic cone", 
    "barricade", "debris", "hole"
}

# Editable from the UI
settings = {"stop_distance": 35.0}

# ==========================================
# THEME
# ==========================================

BG = "#0e1117"
CARD = "#171c26"
CARD_2 = "#1f2633"
TEXT = "#e6e9ef"
MUTED = "#8b93a5"
GREEN = "#22c55e"
RED = "#ef4444"
AMBER = "#f59e0b"
BLUE = "#3b82f6"
GRAY = "#4b5563"

MANUAL_NAMES = {
    "W": "MANUAL: FORWARD",
    "S": "MANUAL: BACKWARD",
    "A": "MANUAL: LEFT",
    "D": "MANUAL: RIGHT",
}
VOICE_NAMES = {
    "W": "FORWARD", "S": "BACKWARD", "A": "LEFT", "D": "RIGHT", "X": "STOP",
    "AUTONOMY_ON": "AUTONOMY ON", "AUTONOMY_OFF": "AUTONOMY OFF",
    "DISTANCE": "DISTANCE",
}


# Sensor graph configuration (ported from the first GUI)
MAX_GRAPH_POINTS = 120
GRAPH_OPTIONS = {
    "Temperature (°C)": "temp",
    "Humidity (%)": "humidity",
    "MQ-135 Gas": "gas",
    "Moisture": "moisture",
    "Distance (cm)": "distance",
}
GRAPH_LABELS = {
    "temp": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "gas": "MQ-135 Gas Reading",
    "moisture": "Moisture Reading",
    "distance": "Distance (cm)",
}
GRAPH_KEYS = list(GRAPH_OPTIONS.values())


# ==========================================
# HELPERS (ported from the original script)
# ==========================================

def rotate_and_resize(frame):
    height, width = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), ROTATION_DEGREES, 1.0)
    rotated = cv2.warpAffine(
        frame, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT
    )
    return cv2.resize(rotated, (FRAME_WIDTH, FRAME_HEIGHT))


def get_detections(result, names):
    detections = []
    if result.boxes is None:
        return detections

    for box in result.boxes:
        confidence = float(box.conf[0])
        if confidence < CONFIDENCE:
            continue

        label = names[int(box.cls[0])]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        detections.append({
            "label": label,
            "confidence": confidence,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "center_x": (x1 + x2) // 2,
            "area": max(0, x2 - x1) * max(0, y2 - y1),
        })
    return detections


def choose_turn(detections, width):
    """Basic heuristic: turn toward the side with fewer objects."""
    middle = width // 2
    left_count = 0
    right_count = 0

    for obj in detections:
        if obj["label"] == "person" or obj["label"] not in OBSTACLE_CLASSES:
            continue
        if obj["center_x"] < middle:
            left_count += 1
        else:
            right_count += 1

    return "A" if left_count <= right_count else "D"


# ==========================================
# ROVER CORE (runs in background threads)
# ==========================================

class RoverCore:
    def __init__(self, log_queue):
        self.log_queue = log_queue
        self.thread = None
        self.stop_event = threading.Event()
        self.running = False

        # connection state
        self.bt = None
        self.cap = None
        self.model = None
        self.arduino_ok = False
        self.camera_ok = False
        self.model_ok = False
        self.model_loading = False
        self.mic_ok = False
        self.mic_thread = None
        self.mic_stop = threading.Event()

        # sensors
        self.temperature_c = None
        self.humidity_pct = None
        self.gas_value = None
        self.moisture_value = None
        self.distance_cm = None
        self.last_sensor_time = 0.0
        self.sensor_fresh = False
        self.rx_buffer = ""

        # control
        self.autonomous = False
        self.manual_cmd = "X"
        self.manual_ts = 0.0
        self.ui_ts = 0.0
        self._reset_flag = False

        self.turn_command = None
        self.turn_until = 0.0
        self.last_cmd = None
        self.last_send = 0.0

        # voice
        self.voice_enabled = True
        self.voice_queue = queue.Queue()
        self.voice_command = None
        self.voice_until = 0.0
        self.voice_status = "VOICE CONTROL ON"
        self.voice_heard = ""
        self.voice_action = ""

        # display
        self.status = "DISCONNECTED"
        self.motion = "X"
        self.frame = None
        self.frame_id = 0

    # ---------- called from the UI thread ----------

    def log(self, message):
        self.log_queue.put(time.strftime("%H:%M:%S") + "   " + message)

    def start(self, port, url, vosk_path):
        if self.running:
            return
        self.stop_event.clear()
        self.running = True
        self.ui_ts = time.monotonic()
        self.thread = threading.Thread(
            target=self._run, args=(port, url, vosk_path), daemon=True
        )
        self.thread.start()

    def stop(self, wait=False):
        self.stop_event.set()
        self.mic_stop.set()
        if wait and self.thread is not None:
            self.thread.join(timeout=5)

    def request_autonomy(self, flag):
        self.autonomous = bool(flag)
        self._reset_flag = True

    def set_voice(self, flag):
        self.voice_enabled = bool(flag)
        if not flag:
            self.voice_command = None
            self.autonomous = False
            self._reset_flag = True
            self.voice_status = "VOICE CONTROL OFF"
        else:
            self.voice_status = "VOICE CONTROL ON"
        self.log("Voice control: " + ("ON" if flag else "OFF"))

    def set_manual(self, cmd):
        self.manual_cmd = cmd

    def heartbeat(self):
        """UI calls this every tick. If it stops, the rover stops itself."""
        now = time.monotonic()
        self.ui_ts = now
        if self.manual_cmd != "X":
            self.manual_ts = now

    # ---------- serial ----------

    def _send(self, cmd, force=False):
        if self.bt is None:
            return
        now = time.monotonic()
        changed = cmd != self.last_cmd
        stale = KEEPALIVE_S is not None and now - self.last_send >= KEEPALIVE_S
        if changed or force or stale:
            try:
                self.bt.write(cmd.encode("ascii"))
                self.last_cmd = cmd
                self.last_send = now
            except (serial.SerialException, OSError) as exc:
                self.log(f"Serial write failed: {exc}")
                self.arduino_ok = False
                self.stop_event.set()

    def _poll_arduino(self, now, state):
        try:
            if now - state["last_request"] >= 0.25:
                self.bt.write(b"R")
                state["last_request"] = now
            waiting = self.bt.in_waiting
            if waiting:
                self.rx_buffer += self.bt.read(waiting).decode("ascii", errors="ignore")
        except (serial.SerialException, OSError) as exc:
            self.log(f"Serial read failed: {exc}")
            self.arduino_ok = False
            self.stop_event.set()
            return

        while "\n" in self.rx_buffer:
            line, self.rx_buffer = self.rx_buffer.split("\n", 1)
            line = line.strip()
            if not line.startswith("DATA,"):
                continue
            try:
                fields = line.split(",")
                if len(fields) != 6:
                    continue
                temp, humidity, gas, moisture, distance = map(float, fields[1:])
                if all(v == v and abs(v) != float("inf")
                       for v in (temp, humidity, gas, moisture)):
                    self.temperature_c = temp
                    self.humidity_pct = humidity
                    self.gas_value = gas
                    self.moisture_value = moisture

                if 2 <= distance <= MAX_VALID_DISTANCE_CM:
                    self.distance_cm = distance
                    self.last_sensor_time = time.monotonic()
                else:
                    self.distance_cm = None
                    self.last_sensor_time = 0.0
            except (ValueError, IndexError):
                continue

    # ---------- voice ----------

    def _interpret_voice(self, text):
        if not self.voice_enabled:
            return
        text = text.lower().strip()
        self.voice_heard = text
        words = text.split()
        command = None

        if any(w in words for w in ("stop", "halt")):
            command = "X"
        elif "autonomy off" in text or "manual mode" in text:
            command = "AUTONOMY_OFF"
        elif "autonomy on" in text or "autonomous mode" in text:
            command = "AUTONOMY_ON"
        elif "forward" in text:
            command = "W"
        elif "backward" in text or "reverse" in text:
            command = "S"
        elif "left" in text:
            command = "A"
        elif "right" in text:
            command = "D"
        elif "distance" in text:
            command = "DISTANCE"

        self.voice_action = VOICE_NAMES.get(command, "not recognized")
        self.log(f'Heard: "{text}"  ->  {self.voice_action}')
        if command is not None:
            self.voice_queue.put(command)

    def _mic_worker(self, vosk_path):
        try:
            import sounddevice as sd
            from vosk import KaldiRecognizer, Model

            self.voice_status = "LOADING VOICE MODEL..."
            model_voice = Model(vosk_path)
            recognizer = KaldiRecognizer(model_voice, 16000)

            with sd.RawInputStream(
                samplerate=16000, blocksize=4000, dtype="int16", channels=1
            ) as microphone:
                self.mic_ok = True
                self.voice_status = "VOICE CONTROL ON - LISTENING"
                self.log("Microphone ready. Speak a command.")

                while not self.mic_stop.is_set():
                    audio, _overflowed = microphone.read(2000)
                    if not self.voice_enabled:
                        continue
                    if recognizer.AcceptWaveform(bytes(audio)):
                        text = json.loads(recognizer.Result()).get("text", "").strip()
                        if text:
                            self._interpret_voice(text)
        except Exception as exc:
            self.voice_status = f"MICROPHONE ERROR: {exc}"
            self.log(f"Microphone error: {exc}")
        finally:
            self.mic_ok = False

    # ---------- thread body ----------

    def _run(self, port, url, vosk_path):
        self.status = "CONNECTING..."
        try:
            self._open_resources(port, url)
            if not self.stop_event.is_set():
                self.mic_stop.clear()
                self.mic_thread = threading.Thread(
                    target=self._mic_worker, args=(vosk_path,), daemon=True
                )
                self.mic_thread.start()
                self._main_loop()
        except Exception as exc:
            self.log(f"ERROR: {exc}")
        finally:
            self._shutdown()

    def _open_resources(self, port, url):
        if self.model is None:
            self.model_loading = True
            self.log("Loading YOLO model (first time can take a while)...")
            from ultralytics import YOLO
            self.model = YOLO(MODEL_NAME)
            self.model_loading = False
            self.model_ok = True
            self.log("YOLO model loaded.")
        if self.stop_event.is_set():
            return

        self.log(f"Connecting to Arduino on {port}...")
        self.bt = serial.Serial(port, BAUD_RATE, timeout=0.05)
        time.sleep(2)
        self.bt.reset_input_buffer()
        self.arduino_ok = True
        self.log("Arduino connected.")
        if self.stop_event.is_set():
            return

        self.log("Connecting to camera...")
        self.cap = cv2.VideoCapture(url)
        if not self.cap.isOpened():
            raise RuntimeError(
                "Camera connection failed. Check the URL and the phone stream."
            )
        self.camera_ok = True
        self.log("Camera stream opened.")

    def _shutdown(self):
        self.mic_stop.set()
        try:
            if self.mic_thread is not None:
                self.mic_thread.join(timeout=2)
        except Exception:
            pass
        try:
            if self.bt is not None:
                self.bt.write(b"X")
                self.bt.flush()
        except Exception:
            pass
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        try:
            if self.bt is not None:
                self.bt.close()
        except Exception:
            pass

        self.bt = None
        self.cap = None
        self.arduino_ok = False
        self.camera_ok = False
        self.model_loading = False
        self.mic_ok = False
        self.autonomous = False
        self.voice_command = None
        self.motion = "X"
        self.last_cmd = None
        self.rx_buffer = ""
        self.status = "DISCONNECTED"
        self.voice_status = "VOICE CONTROL ON" if self.voice_enabled else "VOICE CONTROL OFF"
        self.frame = None
        self.frame_id += 1
        self.running = False
        self.log("Disconnected. Rover stopped.")

    def _main_loop(self):
        self.log("Ready. Autonomy is OFF.")
        self._send("X", force=True)

        state = {"last_request": 0.0}
        failures = 0

        while not self.stop_event.is_set():
            # 1. Camera frame
            ret, raw = self.cap.read()
            if not ret or raw is None:
                self._send("X")
                failures += 1
                self.status = "CAMERA FRAME LOST"
                if failures == 1:
                    self.log("Camera frame lost. Rover stopped.")
                if failures >= 30:
                    self.log("Camera unavailable. Disconnecting.")
                    break
                time.sleep(0.05)
                continue
            failures = 0

            frame = rotate_and_resize(raw)
            height, width = frame.shape[:2]
            now = time.monotonic()

            if self._reset_flag:
                self._reset_flag = False
                self.turn_command = None
                self.voice_command = None
                self._send("X", force=True)

            # 2. Sensors
            self._poll_arduino(now, state)
            self.sensor_fresh = (
                self.distance_cm is not None
                and now - self.last_sensor_time < SENSOR_TIMEOUT
            )

            # 3. YOLO
            result = self.model.predict(
                frame, imgsz=320, conf=CONFIDENCE, device="cpu", verbose=False
            )[0]
            detections = get_detections(result, self.model.names)
            annotated = result.plot()

            x_left = int(width * 0.20)
            x_right = int(width * 0.80)
            y_top = int(height * 0.40)
            y_bottom = int(height * 0.95)
            cv2.rectangle(
                annotated, (x_left, y_top), (x_right, y_bottom), (0, 255, 255), 2
            )

            # 4. Identify objects
            person_seen = any(o["label"] == "person" for o in detections)
            targets = [
                o for o in detections
                if o["label"] in OBSTACLE_CLASSES and o["label"] != "person"
            ]
            target = max(targets, key=lambda o: o["area"]) if targets else None
            center_obstacles = [
                o for o in targets
                if o["x2"] > x_left and o["x1"] < x_right
                and o["y2"] > y_top and o["y1"] < y_bottom
            ]

            # 5. Voice commands
            self._process_voice(now)
            if self.voice_command is not None and now >= self.voice_until:
                self.voice_command = None

            # 6. UI watchdog
            if self.autonomous and now - self.ui_ts > 2.0:
                self.autonomous = False
                self.turn_command = None
                self.log("UI not responding. Autonomy turned off.")

            # 7. Decide motion
            motion, status = self._decide(
                now, width, detections, person_seen, target, center_obstacles
            )

            self.motion = motion
            self.status = status
            self._send(motion)

            self.frame = annotated
            self.frame_id += 1

    def _process_voice(self, now):
        while not self.voice_queue.empty():
            command = self.voice_queue.get_nowait()
            now = time.monotonic()

            if command == "AUTONOMY_ON":
                self.autonomous = True
                self.turn_command = None
                self.voice_command = None
                self._send("X", force=True)
                self.voice_status = "AUTONOMY ENABLED"

            elif command == "AUTONOMY_OFF":
                self.autonomous = False
                self.turn_command = None
                self.voice_command = None
                self._send("X", force=True)
                self.voice_status = "MANUAL MODE"

            elif command == "DISTANCE":
                if self.distance_cm is not None and now - self.last_sensor_time < SENSOR_TIMEOUT:
                    self.voice_status = f"Distance: {self.distance_cm:.1f} cm"
                else:
                    self.voice_status = "Distance reading unavailable"
                self.log(self.voice_status)

            elif command in ("W", "S", "A", "D", "X"):
                # Voice movement takes control from autonomy.
                self.autonomous = False
                self.turn_command = None
                self.voice_command = None if command == "X" else command

                if command in ("W", "S"):
                    self.voice_until = now + 0.7
                elif command in ("A", "D"):
                    self.voice_until = now + TURN_DURATION
                else:
                    self.voice_until = now

                if command == "X":
                    self._send("X", force=True)
                    self.voice_status = "VOICE STOP"
                else:
                    self.voice_status = f"VOICE COMMAND: {command}"

    # ---------- decision logic (ported from the original) ----------

    def _start_turn(self, command, now):
        self.turn_command = command
        self.turn_until = now + TURN_DURATION

    def _decide(self, now, width, detections, person_seen, target, center_obstacles):
        if not self.autonomous:
            self.turn_command = None
            if now - self.manual_ts < 0.6 and self.manual_cmd != "X":
                return self.manual_cmd, MANUAL_NAMES.get(self.manual_cmd, "MANUAL")
            if self.voice_command is not None and now < self.voice_until:
                return self.voice_command, self.voice_status
            if self.voice_enabled and self.voice_status.startswith(("VOICE", "AUTONOMY", "MANUAL", "Distance")):
                return "X", self.voice_status
            return "X", "AUTONOMY OFF"

        if person_seen:
            self.turn_command = None
            return "X", "STOP: PERSON DETECTED"

        if not self.sensor_fresh:
            self.turn_command = None
            return "X", "STOP: DISTANCE SENSOR INVALID"

        if self.distance_cm <= settings["stop_distance"]:
            # Stop at the ultrasonic threshold; a short turn is allowed after.
            if self.turn_command is not None and now < self.turn_until:
                return self.turn_command, (
                    "TURNING LEFT" if self.turn_command == "A" else "TURNING RIGHT"
                )
            self.turn_command = None
            direction = choose_turn(detections, width)
            self._start_turn(direction, now)
            return direction, "AVOIDING CLOSE OBSTACLE"

        if self.turn_command is not None and now < self.turn_until:
            return self.turn_command, (
                "TURNING LEFT" if self.turn_command == "A" else "TURNING RIGHT"
            )

        self.turn_command = None

        if target is not None:
            target_x = target["center_x"]
            if target_x < width * 0.40:
                self._start_turn("A", now)
                return "A", "STEERING LEFT TOWARD TARGET"
            if target_x > width * 0.60:
                self._start_turn("D", now)
                return "D", "STEERING RIGHT TOWARD TARGET"
            if center_obstacles:
                return "X", "STOP: OBJECT IN FORWARD PATH"
            return "W", "APPROACHING NON-PERSON TARGET"

        if center_obstacles:
            direction = choose_turn(detections, width)
            self._start_turn(direction, now)
            return direction, "AVOIDING VISUAL OBSTACLE"

        return "W", "PATH CLEAR: MOVING FORWARD"


# ==========================================
# UI WIDGETS
# ==========================================

class StatusChip(ctk.CTkFrame):
    COLORS = {"ok": GREEN, "busy": AMBER, "off": GRAY}

    def __init__(self, master, name):
        super().__init__(master, fg_color="transparent")
        self._state = None
        self.dot = ctk.CTkLabel(
            self, text="●", text_color=GRAY, font=ctk.CTkFont(size=14)
        )
        self.dot.pack(side="left")
        ctk.CTkLabel(self, text=name, text_color=MUTED).pack(side="left", padx=(4, 0))

    def set(self, state):
        if state != self._state:
            self._state = state
            self.dot.configure(text_color=self.COLORS[state])


class SensorCard(ctk.CTkFrame):
    def __init__(self, master, title):
        super().__init__(master, fg_color=CARD_2, corner_radius=10)
        self._last = None
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            self, text=title, text_color=MUTED, font=ctk.CTkFont(size=12)
        ).grid(row=0, column=0, sticky="w", padx=12, pady=(8, 0))
        self.value = ctk.CTkLabel(
            self, text="--", font=ctk.CTkFont(size=20, weight="bold")
        )
        self.value.grid(row=0, column=1, sticky="e", padx=12, pady=(8, 0))
        self.bar = ctk.CTkProgressBar(self, height=6)
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(4, 10))
        self.bar.set(0)

    def set_value(self, fraction, text, color):
        fraction = min(max(fraction, 0.0), 1.0)
        key = (round(fraction, 2), text, color)
        if key == self._last:
            return
        self._last = key
        self.value.configure(text=text, text_color=color)
        self.bar.set(fraction)
        self.bar.configure(progress_color=color)


# ==========================================
# MAIN WINDOW
# ==========================================

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Rover AI + Voice Control")
        self.geometry("1320x880")
        self.minsize(1120, 740)
        self.configure(fg_color=BG)

        self.log_queue = queue.Queue()
        self.core = RoverCore(self.log_queue)

        self.keys_down = set()
        self.dpad_cmd = "X"
        self._photo = None
        self._last_frame_id = -1
        self._cache = {}

        # Live graph state
        self.graph_window = None
        self.graph_canvas = None
        self.graph_figure = None
        self.graph_axes = []
        self.graph_lines = {}
        self.graph_mode = None
        self.graph_selector = None
        self.graph_status = None
        self.graph_sample_times = deque(maxlen=MAX_GRAPH_POINTS)
        self.graph_sample_data = {
            key: deque(maxlen=MAX_GRAPH_POINTS) for key in GRAPH_KEYS
        }
        self.graph_start_time = None
        self.graph_last_sample = 0.0

        self._build_ui()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(40, self._tick)

    # ---------- layout ----------

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        header = ctk.CTkFrame(self, fg_color=CARD, corner_radius=12)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=14, pady=(14, 8))
        ctk.CTkLabel(
            header, text="ROVER AI", font=ctk.CTkFont(size=22, weight="bold")
        ).pack(side="left", padx=(16, 10), pady=10)
        ctk.CTkLabel(
            header, text="vision and voice control", text_color=MUTED
        ).pack(side="left")
        self.chip_voice = StatusChip(header, "Voice")
        self.chip_voice.pack(side="right", padx=(8, 16))
        self.chip_model = StatusChip(header, "Model")
        self.chip_model.pack(side="right", padx=8)
        self.chip_camera = StatusChip(header, "Camera")
        self.chip_camera.pack(side="right", padx=8)
        self.chip_arduino = StatusChip(header, "Arduino")
        self.chip_arduino.pack(side="right", padx=8)

        bar = ctk.CTkFrame(self, fg_color=CARD, corner_radius=12)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=14, pady=(0, 8))
        ctk.CTkLabel(bar, text="Arduino port", text_color=MUTED).pack(
            side="left", padx=(16, 6), pady=10
        )
        self.port_entry = ctk.CTkEntry(bar, width=80)
        self.port_entry.insert(0, DEFAULT_ARDUINO_PORT)
        self.port_entry.pack(side="left")
        ctk.CTkLabel(bar, text="Camera URL", text_color=MUTED).pack(
            side="left", padx=(16, 6)
        )
        self.url_entry = ctk.CTkEntry(bar, width=300)
        self.url_entry.insert(0, DEFAULT_CAMERA_URL)
        self.url_entry.pack(side="left")
        ctk.CTkLabel(bar, text="Vosk model", text_color=MUTED).pack(
            side="left", padx=(16, 6)
        )
        self.vosk_entry = ctk.CTkEntry(bar, width=210)
        self.vosk_entry.insert(0, DEFAULT_VOSK_MODEL_PATH)
        self.vosk_entry.pack(side="left")
        self.connect_btn = ctk.CTkButton(
            bar, text="Connect", width=120, command=self._toggle_connection
        )
        self.connect_btn.pack(side="right", padx=16)

        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=2, column=0, sticky="nsew", padx=(14, 7), pady=(0, 14))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)

        self.video_holder = ctk.CTkFrame(left, fg_color="#000000", corner_radius=12)
        self.video_holder.grid(row=0, column=0, sticky="nsew")
        self.video = tk.Label(
            self.video_holder, bg="#000000", fg=MUTED,
            text="No video\nPress Connect", font=("Segoe UI", 14),
        )
        self.video.place(relx=0.5, rely=0.5, anchor="center")

        self.log_box = ctk.CTkTextbox(
            left, height=130, fg_color=CARD, corner_radius=12,
            font=("Consolas", 12), wrap="word", state="disabled",
        )
        self.log_box.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        right = ctk.CTkScrollableFrame(self, width=380, fg_color="transparent")
        right.grid(row=2, column=1, sticky="ns", padx=(7, 14), pady=(0, 14))

        # action banner
        self.banner = ctk.CTkLabel(
            right, text="DISCONNECTED", fg_color=GRAY, corner_radius=10, height=54,
            wraplength=340, font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.banner.pack(fill="x", pady=(0, 4))
        self.motion_label = ctk.CTkLabel(
            right, text="Motor command: X", text_color=MUTED
        )
        self.motion_label.pack(pady=(0, 6))

        # modes
        mode = ctk.CTkFrame(right, fg_color=CARD, corner_radius=12)
        mode.pack(fill="x", pady=4)
        self.auto_switch = ctk.CTkSwitch(
            mode, text="Autonomous mode  (M)", progress_color=GREEN,
            command=self._on_auto_switch,
        )
        self.auto_switch.pack(anchor="w", padx=14, pady=(12, 6))
        self.voice_switch = ctk.CTkSwitch(
            mode, text="Voice control  (V)", progress_color=GREEN,
            command=self._on_voice_switch,
        )
        self.voice_switch.select()
        self.voice_switch.pack(anchor="w", padx=14, pady=(0, 12))

        # voice card
        voice = ctk.CTkFrame(right, fg_color=CARD, corner_radius=12)
        voice.pack(fill="x", pady=4)
        ctk.CTkLabel(
            voice, text="VOICE", text_color=MUTED, font=ctk.CTkFont(size=11)
        ).pack(anchor="w", padx=14, pady=(10, 0))
        self.voice_status_label = ctk.CTkLabel(
            voice, text="VOICE CONTROL ON", wraplength=340, justify="left",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.voice_status_label.pack(anchor="w", padx=14, pady=(2, 0))
        self.heard_label = ctk.CTkLabel(
            voice, text='Heard: --', wraplength=340, justify="left", text_color=TEXT
        )
        self.heard_label.pack(anchor="w", padx=14, pady=(4, 0))
        self.action_label = ctk.CTkLabel(
            voice, text="Command: --", text_color=MUTED
        )
        self.action_label.pack(anchor="w", padx=14, pady=(0, 4))
        ctk.CTkLabel(
            voice,
            text='Say: forward, backward, left, right, stop, autonomy on/off, distance',
            wraplength=340, justify="left", text_color=MUTED,
            font=ctk.CTkFont(size=11),
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # sensors
        sensors = ctk.CTkFrame(right, fg_color=CARD, corner_radius=12)
        sensors.pack(fill="x", pady=4)
        ctk.CTkLabel(
            sensors, text="SENSORS", text_color=MUTED, font=ctk.CTkFont(size=11)
        ).pack(anchor="w", padx=14, pady=(10, 4))
        self.card_temp = SensorCard(sensors, "Temperature")
        self.card_hum = SensorCard(sensors, "Humidity")
        self.card_gas = SensorCard(sensors, "Gas (MQ135 raw)")
        self.card_moist = SensorCard(sensors, "Moisture (raw)")
        self.card_dist = SensorCard(sensors, "Distance")
        for card in (self.card_temp, self.card_hum, self.card_gas,
                     self.card_moist, self.card_dist):
            card.pack(fill="x", padx=10, pady=(0, 6))

        # One button opens the sensor graph window.
        ctk.CTkButton(
            sensors,
            text="OPEN SENSOR GRAPHS",
            height=38,
            fg_color=BLUE,
            hover_color="#2563eb",
            command=self.open_graph_window,
        ).pack(fill="x", padx=10, pady=(2, 10))

        # manual drive
        manual = ctk.CTkFrame(right, fg_color=CARD, corner_radius=12)
        manual.pack(fill="x", pady=4)
        ctk.CTkLabel(
            manual, text="MANUAL DRIVE  (hold a button or W/A/S/D)",
            text_color=MUTED, font=ctk.CTkFont(size=11),
        ).pack(anchor="w", padx=14, pady=(10, 4))
        pad = ctk.CTkFrame(manual, fg_color="transparent")
        pad.pack(pady=(0, 6))
        self._drive_button(pad, "▲  W", "W", 0, 1)
        self._drive_button(pad, "◀  A", "A", 1, 0)
        self._drive_button(pad, "▶  D", "D", 1, 2)
        self._drive_button(pad, "▼  S", "S", 2, 1)
        ctk.CTkButton(
            pad, text="STOP  (X)", width=76, height=56, fg_color=RED,
            hover_color="#b91c1c", font=ctk.CTkFont(weight="bold"),
            command=self._emergency_stop,
        ).grid(row=1, column=1, padx=4, pady=4)
        ctk.CTkLabel(
            manual, text="Manual drive works only while autonomy is OFF.",
            text_color=MUTED, font=ctk.CTkFont(size=11),
        ).pack(pady=(0, 10))

        # settings
        sett = ctk.CTkFrame(right, fg_color=CARD, corner_radius=12)
        sett.pack(fill="x", pady=4)
        sett.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            sett, text="SETTINGS", text_color=MUTED, font=ctk.CTkFont(size=11)
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=14, pady=(10, 4))
        ctk.CTkLabel(sett, text="Stop distance (cm)", text_color=TEXT).grid(
            row=1, column=0, sticky="w", padx=14, pady=3
        )
        self.stop_entry = ctk.CTkEntry(sett, width=90)
        self.stop_entry.insert(0, str(settings["stop_distance"]))
        self.stop_entry.grid(row=1, column=1, sticky="e", padx=14, pady=3)
        ctk.CTkButton(
            sett, text="Apply", width=120, command=self._apply_settings
        ).grid(row=2, column=0, columnspan=2, pady=10)

        ctk.CTkLabel(
            right,
            text="M autonomy   V voice   X stop   F fullscreen   Esc exit fullscreen",
            text_color=MUTED, font=ctk.CTkFont(size=11), wraplength=340,
        ).pack(pady=(6, 0))

    def _drive_button(self, parent, text, cmd, row, col):
        btn = ctk.CTkButton(
            parent, text=text, width=76, height=56, fg_color=CARD_2,
            hover_color=BLUE, font=ctk.CTkFont(size=14, weight="bold"),
        )
        btn.grid(row=row, column=col, padx=4, pady=4)
        btn.bind("<ButtonPress-1>", lambda e: self._dpad(cmd))
        btn.bind("<ButtonRelease-1>", lambda e: self._dpad("X"))
        return btn

    # ---------- actions ----------

    def _toggle_connection(self):
        if self.core.running:
            self.core.stop()
            self.core.log("Disconnecting...")
            return
        port = self.port_entry.get().strip()
        url = self.url_entry.get().strip()
        vosk_path = self.vosk_entry.get().strip()
        if not port or not url:
            self.core.log("Enter the Arduino port and the camera URL first.")
            return
        self.core.start(port, url, vosk_path)

    def _set_autonomy(self, want):
        if want and not self.core.running:
            self.core.log("Connect first.")
            self.auto_switch.deselect()
            return
        self.core.request_autonomy(want)
        self.core.set_manual("X")
        self.core.log("Autonomy: " + ("ON" if want else "OFF"))

    def _on_auto_switch(self):
        self._set_autonomy(bool(self.auto_switch.get()))

    def _on_voice_switch(self):
        self.core.set_voice(bool(self.voice_switch.get()))

    def _emergency_stop(self):
        self.core.request_autonomy(False)
        self.core.set_manual("X")
        self.core.voice_command = None
        self.dpad_cmd = "X"
        self.core.log("Rover stopped.")

    def _dpad(self, cmd):
        self.dpad_cmd = cmd
        self._update_manual()

    def _update_manual(self):
        cmd = "X"
        for key in ("w", "s", "a", "d"):
            if key in self.keys_down:
                cmd = key.upper()
                break
        if self.dpad_cmd != "X":
            cmd = self.dpad_cmd
        self.core.set_manual(cmd)

    def _apply_settings(self):
        try:
            value = float(self.stop_entry.get())
        except ValueError:
            self.core.log("Invalid stop distance. Use a number.")
            return
        settings["stop_distance"] = value
        self.core.log(f"Stop distance set to {value:.0f} cm.")

    # ---------- keyboard ----------

    def _bind_keys(self):
        self.bind_all("<KeyPress>", self._on_key_press)
        self.bind_all("<KeyRelease>", self._on_key_release)
        self.bind("<FocusOut>", lambda e: self._release_all())

    def _typing(self):
        try:
            widget = self.focus_get()
        except Exception:
            return False
        return isinstance(widget, (tk.Entry, tk.Text))

    def _release_all(self):
        self.keys_down.clear()
        self.dpad_cmd = "X"
        self._update_manual()

    def _on_key_press(self, event):
        if self._typing():
            return
        key = event.keysym.lower()
        if key in self.keys_down:
            return  # auto-repeat
        self.keys_down.add(key)

        if key in ("w", "a", "s", "d"):
            self._update_manual()
        elif key == "m":
            self._set_autonomy(not self.core.autonomous)
        elif key == "v":
            if self.voice_switch.get():
                self.voice_switch.deselect()
            else:
                self.voice_switch.select()
            self._on_voice_switch()
        elif key == "x":
            self._emergency_stop()
        elif key == "f":
            self.attributes("-fullscreen", not self.attributes("-fullscreen"))
        elif key == "escape":
            self.attributes("-fullscreen", False)

    def _on_key_release(self, event):
        key = event.keysym.lower()
        self.keys_down.discard(key)
        if key in ("w", "a", "s", "d"):
            self._update_manual()

    # ---------- refresh loop ----------

    def _cfg(self, widget, **kwargs):
        key = id(widget)
        if self._cache.get(key) == kwargs:
            return
        self._cache[key] = dict(kwargs)
        widget.configure(**kwargs)

    def _tick(self):
        try:
            self._refresh()
        finally:
            self.after(40, self._tick)

    def _refresh(self):
        c = self.core
        c.heartbeat()

        if c.running:
            self._cfg(self.connect_btn, text="Disconnect", fg_color=RED,
                      hover_color="#b91c1c")
        else:
            self._cfg(self.connect_btn, text="Connect", fg_color=BLUE,
                      hover_color="#2563eb")

        self.chip_arduino.set("ok" if c.arduino_ok else ("busy" if c.running else "off"))
        self.chip_camera.set("ok" if c.camera_ok else ("busy" if c.running else "off"))
        self.chip_model.set(
            "ok" if c.model_ok else ("busy" if c.model_loading else "off")
        )
        if c.mic_ok and c.voice_enabled:
            self.chip_voice.set("ok")
        elif c.running and c.voice_enabled and not c.voice_status.startswith("MICROPHONE ERROR"):
            self.chip_voice.set("busy")
        else:
            self.chip_voice.set("off")

        if bool(self.auto_switch.get()) != c.autonomous:
            (self.auto_switch.select if c.autonomous else self.auto_switch.deselect)()
        if bool(self.voice_switch.get()) != c.voice_enabled:
            (self.voice_switch.select if c.voice_enabled
             else self.voice_switch.deselect)()

        # banner
        if not c.running:
            self._cfg(self.banner, text="DISCONNECTED", fg_color=GRAY)
        elif c.status.startswith(("STOP", "CAMERA")):
            self._cfg(self.banner, text=c.status, fg_color="#b91c1c")
        elif c.motion == "W":
            self._cfg(self.banner, text=c.status, fg_color="#15803d")
        elif c.motion != "X":
            self._cfg(self.banner, text=c.status, fg_color="#a16207")
        else:
            self._cfg(self.banner, text=c.status, fg_color="#374151")
        self._cfg(self.motion_label, text=f"Motor command: {c.motion}")

        # voice card
        v_color = RED if c.voice_status.startswith("MICROPHONE ERROR") else (
            GREEN if c.mic_ok and c.voice_enabled else TEXT
        )
        self._cfg(self.voice_status_label, text=c.voice_status, text_color=v_color)
        self._cfg(self.heard_label, text=f'Heard: "{c.voice_heard}"' if c.voice_heard else "Heard: --")
        self._cfg(self.action_label, text=f"Command: {c.voice_action}" if c.voice_action else "Command: --")

        self._refresh_sensors(c)
        self._record_graph_sample(c)

        if c.frame_id != self._last_frame_id:
            self._last_frame_id = c.frame_id
            self._show_frame(c.frame)

        self._drain_log()

    def _refresh_sensors(self, c):
        cards = (self.card_temp, self.card_hum, self.card_gas,
                 self.card_moist, self.card_dist)
        if not c.running:
            for card in cards:
                card.set_value(0, "--", MUTED)
            return

        t, h, g, m, d = (
            c.temperature_c, c.humidity_pct, c.gas_value,
            c.moisture_value, c.distance_cm,
        )

        if t is None:
            self.card_temp.set_value(0, "--", MUTED)
        else:
            self.card_temp.set_value(t / 50.0, f"{t:.1f} °C", TEXT)
        if h is None:
            self.card_hum.set_value(0, "--", MUTED)
        else:
            self.card_hum.set_value(h / 100.0, f"{h:.0f} %", TEXT)
        if g is None:
            self.card_gas.set_value(0, "--", MUTED)
        else:
            self.card_gas.set_value(g / 1023.0, f"{g:.0f}", TEXT)
        if m is None:
            self.card_moist.set_value(0, "--", MUTED)
        else:
            self.card_moist.set_value(m / 1023.0, f"{m:.0f}", TEXT)

        if d is None:
            self.card_dist.set_value(0, "--", MUTED)
        else:
            if d <= settings["stop_distance"]:
                color = RED
            elif d <= settings["stop_distance"] * 2:
                color = AMBER
            else:
                color = TEXT
            self.card_dist.set_value(d / MAX_VALID_DISTANCE_CM, f"{d:.0f} cm", color)

    # ---------- live sensor graphs ----------

    def _record_graph_sample(self, c):
        """Record sensor values once per second for the live graphs."""
        now = time.monotonic()
        if now - self.graph_last_sample < 1.0:
            return
        self.graph_last_sample = now

        if self.graph_start_time is None:
            self.graph_start_time = now
        self.graph_sample_times.append(now - self.graph_start_time)

        values = {
            "temp": c.temperature_c,
            "humidity": c.humidity_pct,
            "gas": c.gas_value,
            "moisture": c.moisture_value,
            "distance": c.distance_cm,
        }
        for key, value in values.items():
            try:
                self.graph_sample_data[key].append(float(value))
            except (TypeError, ValueError):
                self.graph_sample_data[key].append(float("nan"))

    def open_graph_window(self):
        if self.graph_window is not None:
            try:
                if self.graph_window.winfo_exists():
                    self.graph_window.deiconify()
                    self.graph_window.lift()
                    return
            except Exception:
                pass

        self.graph_window = ctk.CTkToplevel(self)
        self.graph_window.title("Rover Sensor Graphs")
        self.graph_window.geometry("1100x750")
        self.graph_window.minsize(750, 550)
        self.graph_window.configure(fg_color="#f3f6fb")

        toolbar = ctk.CTkFrame(
            self.graph_window, fg_color="#ffffff", corner_radius=12
        )
        toolbar.pack(fill="x", padx=12, pady=12)

        ctk.CTkLabel(
            toolbar, text="GRAPH VIEW", text_color="#1e293b",
            font=ctk.CTkFont(size=14, weight="bold")
        ).pack(side="left", padx=12, pady=10)

        self.graph_mode = ctk.CTkSegmentedButton(
            toolbar,
            values=["All Graphs", "Large Graph"],
            command=self.change_graph_mode,
        )
        self.graph_mode.pack(side="left", padx=12, pady=8)
        self.graph_mode.set("All Graphs")

        self.graph_selector = ctk.CTkComboBox(
            toolbar,
            values=list(GRAPH_OPTIONS.keys()),
            width=190,
            command=lambda _value: self.refresh_graphs(),
            state="disabled",
        )
        self.graph_selector.pack(side="left", padx=8, pady=8)
        self.graph_selector.set("Temperature (°C)")

        self.graph_status = ctk.CTkLabel(
            self.graph_window,
            text="Waiting for sensor samples...",
            text_color="#475569",
        )
        self.graph_status.pack(pady=(0, 5))

        self.build_graph_canvas()
        self.graph_window.protocol("WM_DELETE_WINDOW", self.close_graph_window)
        self.refresh_graphs()

    def build_graph_canvas(self):
        if self.graph_canvas is not None:
            try:
                self.graph_canvas.get_tk_widget().destroy()
            except Exception:
                pass
            self.graph_canvas = None

        mode = self.graph_mode.get() if self.graph_mode is not None else "All Graphs"
        self.graph_figure = Figure(figsize=(11, 7), dpi=100, facecolor="#ffffff")
        self.graph_axes = []
        self.graph_lines = {}

        if mode == "All Graphs":
            for index, key in enumerate(GRAPH_KEYS):
                ax = self.graph_figure.add_subplot(5, 1, index + 1)
                self.style_graph_axis(ax, GRAPH_LABELS[key])
                line, = ax.plot([], [], color="#2563eb", linewidth=1.8)
                self.graph_axes.append(ax)
                self.graph_lines[key] = line
            self.graph_figure.tight_layout(pad=1.4)
        else:
            ax = self.graph_figure.add_subplot(111)
            self.style_graph_axis(ax, GRAPH_LABELS["temp"])
            line, = ax.plot([], [], color="#2563eb", linewidth=2.4)
            self.graph_axes.append(ax)
            self.graph_lines["large"] = line
            self.graph_figure.tight_layout(pad=2.0)

        self.graph_canvas = FigureCanvasTkAgg(
            self.graph_figure, master=self.graph_window
        )
        self.graph_canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=12, pady=(0, 12)
        )

    @staticmethod
    def style_graph_axis(ax, label):
        ax.set_facecolor("#f8fafc")
        ax.set_ylabel(label, color="#334155", fontsize=9)
        ax.tick_params(axis="both", colors="#475569", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
        ax.grid(True, color="#e2e8f0", alpha=0.9)
        ax.set_xlabel("Elapsed time (seconds)", color="#475569")

    def change_graph_mode(self, _choice=None):
        if self.graph_mode is None:
            return
        self.graph_selector.configure(
            state="disabled" if self.graph_mode.get() == "All Graphs" else "normal"
        )
        self.build_graph_canvas()
        self.refresh_graphs()

    def refresh_graphs(self):
        window = self.graph_window
        if window is None:
            return
        try:
            if not window.winfo_exists():
                return
        except Exception:
            return
        if self.graph_canvas is None or self.graph_mode is None:
            return

        xs_all = list(self.graph_sample_times)
        keys = GRAPH_KEYS if self.graph_mode.get() == "All Graphs" else [
            GRAPH_OPTIONS.get(self.graph_selector.get(), "temp")
        ]

        for key in keys:
            ys_all = list(self.graph_sample_data[key])
            line_key = key if self.graph_mode.get() == "All Graphs" else "large"
            line = self.graph_lines.get(line_key)
            if line is None:
                continue
            ax = line.axes
            count = min(len(xs_all), len(ys_all))
            xs = xs_all[-count:] if count else []
            ys = ys_all[-count:] if count else []
            line.set_data(xs, ys)
            ax.set_ylabel(GRAPH_LABELS[key], color="#334155")
            ax.relim()
            ax.autoscale_view()
            if xs:
                right = max(xs[-1], 1.0)
                ax.set_xlim(max(0, right - 240), right + 1)

        total = len(xs_all)
        if self.graph_status is not None:
            self.graph_status.configure(
                text=f"LIVE • {total} recorded samples" if total
                else "Waiting for sensor samples..."
            )
        self.graph_canvas.draw_idle()
        window.after(500, self.refresh_graphs)

    def close_graph_window(self):
        if self.graph_window is not None:
            try:
                self.graph_window.destroy()
            except Exception:
                pass
        self.graph_window = None
        self.graph_canvas = None
        self.graph_figure = None
        self.graph_axes = []
        self.graph_lines = {}
        self.graph_selector = None
        self.graph_status = None
        self.graph_mode = None

    def _show_frame(self, frame):
        if frame is None:
            self.video.configure(image="", text="No video\nPress Connect")
            self._photo = None
            return

        avail_w = max(self.video_holder.winfo_width() - 8, 160)
        avail_h = max(self.video_holder.winfo_height() - 8, 120)
        scale = min(avail_w / FRAME_WIDTH, avail_h / FRAME_HEIGHT)
        size = (max(1, int(FRAME_WIDTH * scale)), max(1, int(FRAME_HEIGHT * scale)))

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if size != (FRAME_WIDTH, FRAME_HEIGHT):
            image = image.resize(size, Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(image)
        self.video.configure(image=self._photo, text="")

    def _drain_log(self):
        lines = []
        try:
            while True:
                lines.append(self.log_queue.get_nowait())
        except queue.Empty:
            pass
        if not lines:
            return
        self.log_box.configure(state="normal")
        for line in lines:
            self.log_box.insert("end", line + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ---------- shutdown ----------

    def _on_close(self):
        self.core.request_autonomy(False)
        self.core.stop(wait=True)
        self.destroy()


if __name__ == "__main__":
    App().mainloop()