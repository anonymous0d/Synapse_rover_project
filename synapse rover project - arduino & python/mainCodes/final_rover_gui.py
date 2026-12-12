import customtkinter as ctk
import serial
import serial.tools.list_ports
import time
import threading
import csv
from pynput import keyboard
from collections import deque
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import re
import speech_recognition as sr

# ============================================================
# CONFIG
# ============================================================

DEFAULT_BAUD = 9600
SENSOR_INTERVAL = 2.0
LOG_FILE = "sensor_log.csv"

# ============================================================
# APP SETUP
# ============================================================

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("ROVER // CONTROL")
app.geometry("1120x720")
app.minsize(950, 650)

# ============================================================
# STATE
# ============================================================

ser = None
running = True
connected = False
connecting = False
connection_generation = 0
serial_lock = threading.Lock()

last_servo_angle = None

pressed = set()
current_command = "X"
last_command_sent = ""
last_sensor_request = 0
# ============================================================
# VOICE CONTROL STATE
# ============================================================

mic_active = False
mic_stop_event = threading.Event()
mic_thread = None

sensor_values = {
    "temp": "--",
    "humidity": "--",
    "gas": "--",
    "moisture": "--",
    "distance": "--"
}

# ============================================================
# REAL-TIME GRAPH DATA
# ============================================================

MAX_GRAPH_POINTS = 120

sample_times = deque(maxlen=MAX_GRAPH_POINTS)

sample_data = {
    "temp": deque(maxlen=MAX_GRAPH_POINTS),
    "humidity": deque(maxlen=MAX_GRAPH_POINTS),
    "gas": deque(maxlen=MAX_GRAPH_POINTS),
    "moisture": deque(maxlen=MAX_GRAPH_POINTS),
    "distance": deque(maxlen=MAX_GRAPH_POINTS),
}

graph_start_time = None


# ============================================================
# UI HELPERS
# ============================================================

def ui_status(text, color):
    status_label.configure(text=text, text_color=color)

def ui_connection(text, color):
    connection_label.configure(text=text, text_color=color)

# ============================================================
# SERIAL / BLUETOOTH
# ============================================================

def get_ports():
    return [p.device for p in serial.tools.list_ports.comports()]

def refresh_ports():
    ports = get_ports()

    if not ports:
        port_menu.configure(values=["No COM ports found"])
        port_menu.set("No COM ports found")
        ui_status("NO COM PORTS FOUND", "#fbbf24")
        return

    port_menu.configure(values=ports)

    current = port_menu.get()
    if current not in ports:
        if "COM6" in ports:
            port_menu.set("COM6")
        else:
            port_menu.set(ports[0])

    if not connected:
        ui_status(f"READY • {port_menu.get()}", "#fbbf24")

def _set_connection_ui(port, state):
    if state == "connected":
        ui_connection(f"● CONNECTED  {port}", "#4ade80")
        ui_status("SYSTEM ONLINE", "#4ade80")
        connect_button.configure(state="disabled", text="CONNECTED")
        reconnect_button.configure(state="normal")
        disconnect_button.configure(state="normal")
        set_drive_buttons(True)
    elif state == "connecting":
        ui_status(f"CONNECTING TO {port}...", "#fbbf24")
        connect_button.configure(state="disabled", text="CONNECTING...")
        reconnect_button.configure(state="disabled")
        disconnect_button.configure(state="disabled")
        set_drive_buttons(False)
    elif state == "failed":
        ui_connection(f"● NOT CONNECTED  {port}", "#f87171")
        connect_button.configure(state="normal", text="CONNECT")
        reconnect_button.configure(state="normal")
        disconnect_button.configure(state="disabled")
        set_drive_buttons(False)
    elif state == "disconnected":
        ui_connection(f"● DISCONNECTED  {port}", "#f87171")
        connect_button.configure(state="normal", text="CONNECT")
        reconnect_button.configure(state="normal")
        disconnect_button.configure(state="disabled")
        set_drive_buttons(False)


def connect_serial():
    """Start Bluetooth connection in a worker thread so Tk never blocks."""
    global connecting, connection_generation

    if connected or connecting:
        return

    port = port_menu.get()
    if not port or port == "No COM ports found":
        ui_status("NO COM PORT SELECTED", "#f87171")
        return

    connecting = True
    connection_generation += 1
    generation = connection_generation
    _set_connection_ui(port, "connecting")

    threading.Thread(
        target=_connect_worker,
        args=(port, generation),
        daemon=True
    ).start()


def _connect_worker(port, generation):
    global ser, connected, connecting
    global last_command_sent, last_sensor_request

    new_ser = None
    try:
        # This is the potentially slow operation. It is deliberately NOT
        # performed on Tk's main thread.
        new_ser = serial.Serial(
            port=port,
            baudrate=DEFAULT_BAUD,
            timeout=0.05,
            write_timeout=0.2
        )

        # Give HC-05/Arduino a moment without freezing the GUI.
        time.sleep(0.8)

        if not running or generation != connection_generation:
            new_ser.close()
            return

        ser = new_ser
        connected = True
        connecting = False
        last_command_sent = ""
        last_sensor_request = 0

        app.after(0, lambda: _set_connection_ui(port, "connected"))

        threading.Thread(
            target=serial_reader,
            args=(generation, new_ser),
            daemon=True
        ).start()
        threading.Thread(
            target=control_loop,
            args=(generation, new_ser),
            daemon=True
        ).start()

    except Exception as e:
        if new_ser is not None:
            try:
                new_ser.close()
            except Exception:
                pass

        if generation == connection_generation:
            connected = False
            connecting = False
            ser = None
            app.after(0, lambda: _set_connection_ui(port, "failed"))
            app.after(
                0,
                lambda err=type(e).__name__: ui_status(
                    f"CONNECTION FAILED • {err}", "#f87171"
                )
            )


def reconnect_serial():
    # Invalidate every old connection thread first.
    disconnect_serial(silent=True)
    app.after(100, connect_serial)


def disconnect_serial(silent=False):
    global ser, connected, connecting
    global last_command_sent, last_sensor_request, connection_generation

    pressed.clear()
    connection_generation += 1
    connected = False
    connecting = False
    last_command_sent = ""
    last_sensor_request = 0

    old_ser = ser
    ser = None

    if old_ser is not None:
        try:
            with serial_lock:
                old_ser.write(b"X")
        except Exception:
            pass
        try:
            old_ser.close()
        except Exception:
            pass

    port = port_menu.get()
    _set_connection_ui(port, "disconnected")

    if not silent:
        ui_status("WAITING FOR BLUETOOTH", "#fbbf24")


def handle_disconnect(generation=None, local_ser=None):
    global connected, ser, connecting, connection_generation

    # Ignore a failure from an old connection after a newer connection exists.
    if generation is not None and generation != connection_generation:
        return

    connection_generation += 1
    connected = False
    connecting = False
    pressed.clear()

    if local_ser is None:
        local_ser = ser

    if ser is local_ser:
        ser = None

    try:
        if local_ser:
            local_ser.close()
    except Exception:
        pass

    app.after(0, lambda: _set_connection_ui(port_menu.get(), "failed"))
    app.after(
        0,
        lambda: ui_connection("● CONNECTION LOST", "#f87171")
    )
    app.after(
        0,
        lambda: ui_status(
            "BLUETOOTH LOST • RECONNECT AVAILABLE", "#f87171"
        )
    )

# ============================================================
# SERIAL READER
# ============================================================

def serial_reader(generation, local_ser):
    while running and connected and generation == connection_generation:
        try:
            line = local_ser.readline().decode(errors="ignore").strip()

            if not line:
                continue
            
            if line.startswith("DATA,"):
                print("RAW SENSOR DATA:", repr(line))

                parts = [part.strip() for part in line.split(",")]

                if len(parts) == 6:
                    _, t, h, gas, moist, dist = parts

                    sensor_values["temp"] = t
                    sensor_values["humidity"] = h
                    sensor_values["gas"] = gas
                    sensor_values["moisture"] = moist
                    sensor_values["distance"] = dist

                    app.after(0, update_sensor_ui)
                    log_sensor_data()
                else:
                    print("INVALID DATA FORMAT:", parts)

        except (serial.SerialException, OSError):
            handle_disconnect(generation, local_ser)
            break
        except Exception:
            # A malformed incoming line should never kill the GUI.
            continue

# ============================================================
# CONTROL LOOP
# ============================================================

def control_loop(generation, local_ser):
    global current_command
    global last_command_sent, last_sensor_request

    while running and connected and generation == connection_generation:
        cmd = "X"
        for key in ("w", "s", "a", "d"):
            if key in pressed:
                cmd = key.upper()
                break

        current_command = cmd

        try:
            with serial_lock:
                if cmd != last_command_sent:
                    local_ser.write(cmd.encode())
                    last_command_sent = cmd

                now = time.monotonic()
                if now - last_sensor_request >= SENSOR_INTERVAL:
                    local_ser.write(b"R")
                    last_sensor_request = now

        except (serial.SerialException, OSError):
            handle_disconnect(generation, local_ser)
            break

        time.sleep(0.05)

# ============================================================
# SENSOR UI
# ============================================================


def update_sensor_ui():
    global graph_start_time

    # Save one graph sample per received DATA packet.
    now = time.monotonic()

    if graph_start_time is None:
        graph_start_time = now

    sample_times.append(now - graph_start_time)

    for key in sample_data:
        try:
            sample_data[key].append(float(sensor_values[key]))
        except (TypeError, ValueError):
            sample_data[key].append(float("nan"))

    # Existing live sensor readings
    temp_value.configure(
        text=f"{sensor_values['temp']} °C"
    )

    humidity_value.configure(
        text=f"{sensor_values['humidity']} %"
    )

    gas_value.configure(
        text=sensor_values["gas"]
    )

    moisture_value.configure(
        text=sensor_values["moisture"]
    )

    distance_value.configure(
        text=f"{sensor_values['distance']} cm"
    )


# ============================================================
# CSV LOGGING
# ============================================================

def log_sensor_data():
    try:
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                time.strftime("%H:%M:%S"),
                sensor_values["temp"],
                sensor_values["humidity"],
                sensor_values["gas"],
                sensor_values["moisture"],
                sensor_values["distance"]
            ])
    except OSError:
        pass

# ============================================================
# KEYBOARD
# ============================================================

def on_key_press(key):
    try:
        if key.char:
            k = key.char.lower()

            if k in ("w", "a", "s", "d"):
                pressed.add(k)

            elif k == "x":
                send_stop()

    except AttributeError:
        pass

def on_key_release(key):
    try:
        if key.char:
            k = key.char.lower()

            if k in ("w", "a", "s", "d"):
                pressed.discard(k)

    except AttributeError:
        pass


def send_stop():
    global last_command_sent

    pressed.clear()

    local_ser = ser
    if connected and local_ser is not None:
        try:
            with serial_lock:
                local_ser.write(b"X")
            last_command_sent = "X"
        except (serial.SerialException, OSError):
            handle_disconnect(connection_generation, local_ser)



    
# ============================================================
# VOICE CONTROL
# ============================================================

def interpret_voice_command(sentence):
    text = sentence.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    print("VOICE HEARD:", text)

    # Stop commands have priority
    normalized = text.replace("'", "")

    stop_phrases = [
        "stop", "stop moving", "stop the rover",
        "halt", "freeze", "emergency stop",
        "don't move", "do not move", "stay still"
    ]

    if any(p.replace("'", "") in normalized for p in stop_phrases):
        return "X"

    # Reject negated directions
    if re.search(r"\b(don't|dont|do not|not|never)\b", text):
        return None

    # Direction phrases
    if any(p in text for p in [
        "forward", "forwards", "ahead", "go straight",
        "move forward", "go forward", "move ahead",
        "go ahead", "advance"
    ]):
        return "w"

    if any(p in text for p in [
        "backward", "backwards", "go back", "move back",
        "move backward", "reverse", "back up"
    ]):
        return "s"

    if any(p in text for p in [
        "left", "turn left", "move left", "left side"
    ]):
        return "a"

    if any(p in text for p in [
        "right", "turn right", "move right", "right side"
    ]):
        return "d"

    return 

def voice_worker():
    global mic_active

    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.6

    try:
        with sr.Microphone() as microphone:
            app.after(
                0,
                lambda: ui_status(
                    "CALIBRATING MICROPHONE...", "#fbbf24"
                )
            )

            recognizer.adjust_for_ambient_noise(
                microphone, duration=1
            )
            show_voice_text(
                "Microphone ready!\nListening for your command..."
            )
            print("MICROPHONE READY — SPEAK NOW")

            app.after(
                0,
                lambda: ui_status(
                    "VOICE CONTROL LISTENING", "#4ade80"
                )
            )

            while not mic_stop_event.is_set():
                try:
                    audio = recognizer.listen(
                        microphone,
                        timeout=1,
                        phrase_time_limit=4
                    )

                    if mic_stop_event.is_set():
                        break

                    sentence = recognizer.recognize_google(
                        audio, language="en-IN"
                    )
                    show_voice_text(
                    f"You said: {sentence}\n"
                    "Processing command..."
                    )

                    if mic_stop_event.is_set():
                        break

                    command = interpret_voice_command(sentence)

                    if command is not None:
                        command_names = {
                            "w": "FORWARD",
                            "s": "BACKWARD",
                            "a": "LEFT",
                            "d": "RIGHT",
                            "X": "STOP"
                        }

                        show_voice_text(
                            f"You said: {sentence}\n"
                            f"Recognized command: {command_names.get(command, 'UNKNOWN')}"
                        )

                    if command is None:
                        print("Voice command not recognized.")
                        continue

                    if not connected or ser is None:
                        print("Connect the rover first.")
                        continue

                    if command == "X":
                        send_stop()
                        print("VOICE: STOP")
                        continue

                    # Use the existing control loop.
                    # It remains the only regular movement sender.
                    duration = 0.35 if command in ("w", "s") else 0.25

                    pressed.clear()
                    pressed.add(command)

                    print("VOICE MOVEMENT:", command.upper())

                    deadline = time.monotonic() + duration

                    while (
                        time.monotonic() < deadline
                        and not mic_stop_event.is_set()
                        and connected
                    ):
                        time.sleep(0.02)

                    pressed.discard(command)

                    # Send stop after each voice movement
                    if connected:
                        send_stop()

                except sr.WaitTimeoutError:
                    continue

                except sr.UnknownValueError:
                    show_voice_text(
                        "Speech not understood.\nPlease speak again."
                    )
                    print("Couldn't understand. Try again.")

                except sr.RequestError as error:
                    print("Speech recognition error:", error)
                    if connected:
                        send_stop()
                    time.sleep(0.5)


    except Exception as error:
        error_message = f"{type(error).__name__}: {error}"
        print("MICROPHONE ERROR:", error_message)

        def show_mic_error():
            ui_status("MICROPHONE ERROR", "#f87171")
            show_voice_text(
                f"Microphone failed to start:\n{error_message}"
            )
            mic_button.configure(text="🎤 START VOICE")

        try:
            app.after(0, show_mic_error)
        except Exception:
            pass

    finally:
        if connected:
            send_stop()

        mic_active = False

        def reset_mic_button():
            mic_button.configure(text="🎤 START VOICE")
            if connected:
                ui_status("SYSTEM ONLINE", "#4ade80")
            else:
                ui_status("WAITING FOR BLUETOOTH", "#fbbf24")

        try:
            app.after(0, reset_mic_button)
        except Exception:
            pass


def toggle_voice_control():
    global mic_active, mic_thread

    if mic_active:
        mic_active = False
        mic_stop_event.set()
        pressed.clear()

        if connected:
            send_stop()

        mic_button.configure(text="🎤 START VOICE")
        ui_status("VOICE CONTROL STOPPING...", "#fbbf24")
        return

    if not connected or ser is None:
        ui_status("CONNECT BLUETOOTH FIRST", "#f87171")
        return

    mic_stop_event.clear()
    mic_active = True

    mic_button.configure(text="■ STOP VOICE")
    ui_status("STARTING MICROPHONE...", "#fbbf24")

    mic_thread = threading.Thread(
        target=voice_worker,
        daemon=True
    )
    mic_thread.start()



keyboard_listener = keyboard.Listener(
    on_press=on_key_press,
    on_release=on_key_release
)
keyboard_listener.start()

# ============================================================
# SERVO CONTROL — REVERSED ANGLE MAPPING
# ============================================================


def update_servo_preview(value):
    display_angle = round(float(value))
    actual_angle = 180 - display_angle

    servo_angle_label.configure(
        text=f"Selected: {display_angle}° | Servo: {actual_angle}°"
    )

    send_servo_position(actual_angle)




def send_servo_position(actual_angle):
    global last_servo_angle

    actual_angle = max(0, min(180, int(actual_angle)))

    if last_servo_angle is not None and abs(actual_angle - last_servo_angle) < 2:
        return

    local_ser = ser

    if connected and local_ser is not None:
        try:
            with serial_lock:
                local_ser.write(f"P{actual_angle}".encode("ascii"))
                local_ser.flush()

            last_servo_angle = actual_angle

        except (serial.SerialException, OSError):
            handle_disconnect(connection_generation, local_ser)
# ============================================================
# ON-SCREEN CONTROLS
# ============================================================

drive_buttons = []

def button_press(direction):
    if connected:
        pressed.add(direction)

def button_release(direction):
    pressed.discard(direction)


def create_direction_button(parent, text, row, column, direction):
    button = ctk.CTkButton(
        parent,
        text=text,
        width=105,
        height=70,
        corner_radius=18,
        font=ctk.CTkFont(size=26, weight="bold"),
        fg_color="#202938",
        hover_color="#2f3d52",
        command=lambda: None
    )

    button.grid(row=row, column=column, padx=8, pady=8)

    button.bind(
        "<ButtonPress-1>",
        lambda event, d=direction: button_press(d),
        add="+"
    )

    button.bind(
        "<ButtonRelease-1>",
        lambda event, d=direction: button_release(d),
        add="+"
    )

    return button

def set_drive_buttons(enabled):
    state = "normal" if enabled else "disabled"

    for button in drive_buttons:
        button.configure(state=state)

    stop_button.configure(
        state="normal" if enabled else "disabled"
    )

# ============================================================
# HEADER
# ============================================================

header = ctk.CTkFrame(
    app,
    height=80,
    corner_radius=0,
    fg_color="#111827"
)
header.pack(fill="x")

title_label = ctk.CTkLabel(
    header,
    text="ROVER",
    font=ctk.CTkFont(size=30, weight="bold")
)
title_label.pack(
    side="left",
    padx=(30, 10),
    pady=20
)

subtitle_label = ctk.CTkLabel(
    header,
    text="CONTROL SYSTEM",
    font=ctk.CTkFont(size=13, weight="bold"),
    text_color="#94a3b8"
)
subtitle_label.pack(side="left")

connection_label = ctk.CTkLabel(
    header,
    text="● WAITING FOR BLUETOOTH",
    font=ctk.CTkFont(size=13, weight="bold"),
    text_color="#fbbf24"
)
connection_label.pack(
    side="right",
    padx=30
)

# ============================================================
# CONNECTION BAR
# ============================================================

connection_bar = ctk.CTkFrame(
    app,
    corner_radius=0,
    fg_color="#0f172a"
)
connection_bar.pack(
    fill="x",
    padx=0,
    pady=0
)

port_label = ctk.CTkLabel(
    connection_bar,
    text="PORT",
    font=ctk.CTkFont(size=11, weight="bold"),
    text_color="#64748b"
)
port_label.pack(
    side="left",
    padx=(25, 8),
    pady=12
)

ports = get_ports()
if not ports:
    ports = ["COM6"]

port_menu = ctk.CTkComboBox(
    connection_bar,
    width=130,
    values=ports
)

if "COM6" in ports:
    port_menu.set("COM6")
else:
    port_menu.set(ports[0])

port_menu.pack(
    side="left",
    padx=5,
    pady=10
)

refresh_button = ctk.CTkButton(
    connection_bar,
    text="↻ REFRESH",
    width=105,
    height=34,
    corner_radius=10,
    command=refresh_ports
)
refresh_button.pack(
    side="left",
    padx=5
)

connect_button = ctk.CTkButton(
    connection_bar,
    text="CONNECT",
    width=110,
    height=34,
    corner_radius=10,
    fg_color="#2563eb",
    hover_color="#1d4ed8",
    command=connect_serial
)
connect_button.pack(
    side="left",
    padx=5
)

reconnect_button = ctk.CTkButton(
    connection_bar,
    text="↻ RECONNECT",
    width=120,
    height=34,
    corner_radius=10,
    fg_color="#374151",
    hover_color="#4b5563",
    command=reconnect_serial
)
reconnect_button.pack(
    side="left",
    padx=5
)

disconnect_button = ctk.CTkButton(
    connection_bar,
    text="DISCONNECT",
    width=120,
    height=34,
    corner_radius=10,
    fg_color="#dc2626",
    hover_color="#b91c1c",
    state="disabled",
    command=disconnect_serial
)
disconnect_button.pack(
    side="left",
    padx=5
)

# ============================================================
# MAIN LAYOUT
# ============================================================

main = ctk.CTkFrame(
    app,
    fg_color="transparent"
)
main.pack(
    fill="both",
    expand=True,
    padx=25,
    pady=20
)

main.grid_columnconfigure(0, weight=1)
main.grid_columnconfigure(1, weight=1)
main.grid_rowconfigure(0, weight=1)

# ============================================================
# CONTROL PANEL
# ============================================================

control_panel = ctk.CTkFrame(
    main,
    corner_radius=24,
    fg_color="#151c29"
)
control_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 12)
)

control_title = ctk.CTkLabel(
    control_panel,
    text="DRIVE CONTROL",
    font=ctk.CTkFont(size=19, weight="bold")
)
control_title.pack(pady=(25, 5))

control_hint = ctk.CTkLabel(
    control_panel,
    text="Keyboard W A S D  •  X = STOP",
    font=ctk.CTkFont(size=12),
    text_color="#64748b"
)
control_hint.pack(pady=(0, 15))

pad = ctk.CTkFrame(
    control_panel,
    fg_color="transparent"
)
pad.pack(expand=True)

pad.grid_columnconfigure(0, weight=1)
pad.grid_columnconfigure(1, weight=1)
pad.grid_columnconfigure(2, weight=1)

create_direction_button(pad, "▲", 0, 1, "w")
create_direction_button(pad, "◀", 1, 0, "a")
create_direction_button(pad, "▼", 1, 1, "s")
create_direction_button(pad, "▶", 1, 2, "d")

stop_button = ctk.CTkButton(
    control_panel,
    text="STOP",
    width=230,
    height=55,
    corner_radius=16,
    font=ctk.CTkFont(size=18, weight="bold"),
    fg_color="#dc2626",
    hover_color="#b91c1c",
    state="disabled",
    command=send_stop
)
stop_button.pack(pady=(10, 25))


# ============================================================
# VOICE TRANSCRIPT DISPLAY
# ============================================================

voice_transcript = ctk.CTkTextbox(
    control_panel,
    height=70,
    corner_radius=12,
    font=ctk.CTkFont(size=13),
    fg_color="#0f172a",
    text_color="#e2e8f0",
    wrap="word"
)

voice_transcript.pack(
    fill="x",
    padx=5,
    pady=(0,1)
)

voice_transcript.insert(
    "end",
    "Your recognized speech will appear here..."
)

voice_transcript.configure(state="disabled")


def show_voice_text(message):
    def update():
        voice_transcript.configure(state="normal")
        voice_transcript.delete("1.0", "end")
        voice_transcript.insert("end", message)
        voice_transcript.configure(state="disabled")

    try:
        app.after(0, update)
    except Exception:
        pass

# ============================================================
# MICROPHONE BUTTON
# ============================================================

mic_button = ctk.CTkButton(
    control_panel,
    text="🎤 START VOICE",
    width=230,
    height=48,
    corner_radius=16,
    font=ctk.CTkFont(size=15, weight="bold"),
    fg_color="#2563eb",
    hover_color="#1d4ed8",
    command=toggle_voice_control
)

mic_button.pack(pady=(0, 0))

# ============================================================
# SERVO MOTOR PANEL
# ============================================================

servo_panel = ctk.CTkFrame(
    control_panel,
    fg_color="#1c2533",
    corner_radius=16
)
servo_panel.pack(fill="x", padx=15, pady=(0, 15))

ctk.CTkLabel(
    servo_panel,
    text="SERVO MOTOR",
    font=ctk.CTkFont(size=14, weight="bold")
).pack(pady=(0, 4))

ctk.CTkLabel(
    servo_panel,
    text="0°  ←  REVERSED POSITION  →  180°",
    font=ctk.CTkFont(size=10),
    text_color="#94a3b8"
).pack(pady=0)

servo_slider = ctk.CTkSlider(
    servo_panel,
    from_=0,
    to=180,
    number_of_steps=180,
    command=update_servo_preview
)
servo_slider.set(90)
servo_slider.pack(fill="x", padx=20, pady=0)

servo_angle_label = ctk.CTkLabel(
    servo_panel,
    text="Selected: 90°  |  Servo: 90°",
    font=ctk.CTkFont(size=10, weight="bold")
)
servo_angle_label.pack(pady=10)


# ============================================================
# TELEMETRY + LIVE GRAPHS
# ============================================================

telemetry = ctk.CTkFrame(
    main,
    corner_radius=24,
    fg_color="#151c29"
)

telemetry.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=(12, 0)
)

telemetry_title = ctk.CTkLabel(
    telemetry,
    text="LIVE TELEMETRY",
    font=ctk.CTkFont(size=19, weight="bold")
)
telemetry_title.pack(pady=(12, 5))

# Tabs: current readings and live plots
telemetry_tabs = ctk.CTkTabview(
    telemetry,
    corner_radius=16,
    fg_color="#151c29"
)
telemetry_tabs.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=(0, 10)
)

readings_tab = telemetry_tabs.add("READINGS")
graphs_tab = telemetry_tabs.add("LIVE GRAPHS")







def sensor_card(parent, title):
    card = ctk.CTkFrame(
        parent,
        height=65,
        corner_radius=16,
        fg_color="#1c2533"
    )
    card.pack(fill="x", padx=8, pady=4)
    card.pack_propagate(False)

    ctk.CTkLabel(
        card,
        text=title.upper(),
        font=ctk.CTkFont(size=10, weight="bold"),
        text_color="#64748b"
    ).pack(anchor="w", padx=14, pady=(6, 0))

    value = ctk.CTkLabel(
        card,
        text="--",
        font=ctk.CTkFont(size=20, weight="bold")
    )
    value.pack(anchor="w", padx=14)

    return value


temp_value = sensor_card(readings_tab, "Temperature")
humidity_value = sensor_card(readings_tab, "Humidity")
gas_value = sensor_card(readings_tab, "Gas / MQ-135")
moisture_value = sensor_card(readings_tab, "Moisture")
distance_value = sensor_card(readings_tab, "Distance")

# ============================================================
# LARGE LIVE GRAPH IN A SEPARATE WINDOW
# ============================================================

import tkinter as tk

graph_window = None
graph_canvas = None
graph_figure = None
graph_ax = None
graph_line = None
graph_selector = None
graph_status = None

graph_options = {
    "Temperature (°C)": "temp",
    "Humidity (%)": "humidity",
    "MQ-135 Gas": "gas",
    "Moisture": "moisture",
    "Distance (cm)": "distance"
}



# ============================================================
# LIGHT THEME: ALL GRAPHS / LARGE GRAPH
# ============================================================

graph_window = None
graph_canvas = None
graph_figure = None
graph_axes = []
graph_lines = {}
graph_mode = None
graph_selector = None
graph_status = None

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


def open_graph_window():
    global graph_window, graph_canvas, graph_figure
    global graph_axes, graph_lines, graph_mode
    global graph_selector, graph_status

    if graph_window is not None:
        try:
            if graph_window.winfo_exists():
                graph_window.deiconify()
                graph_window.lift()
                return
        except Exception:
            pass

    graph_window = ctk.CTkToplevel(app)
    graph_window.title("Rover Sensor Graphs")
    graph_window.geometry("1100x750")
    graph_window.minsize(750, 550)
    graph_window.configure(fg_color="#f3f6fb")

    toolbar = ctk.CTkFrame(
        graph_window, fg_color="#ffffff", corner_radius=12
    )
    toolbar.pack(fill="x", padx=12, pady=12)

    ctk.CTkLabel(
        toolbar,
        text="GRAPH VIEW",
        text_color="#1e293b",
        font=ctk.CTkFont(size=14, weight="bold")
    ).pack(side="left", padx=12, pady=10)

    graph_mode = ctk.CTkSegmentedButton(
        toolbar,
        values=["All Graphs", "Large Graph"],
        command=change_graph_mode
    )
    graph_mode.pack(side="left", padx=12, pady=8)
    graph_mode.set("All Graphs")


    graph_selector = ctk.CTkComboBox(
        toolbar,
        values=list(GRAPH_OPTIONS.keys()),
        width=190,
        command=lambda _value: refresh_graphs(),
        state="readonly"
    )

    graph_selector.pack(side="left", padx=8, pady=8)
    graph_selector.set("Temperature (°C)")

    graph_status = ctk.CTkLabel(
        graph_window,
        text="Waiting for sensor samples...",
        text_color="#475569"
    )
    graph_status.pack(pady=(0, 5))

    build_graph_canvas()

    graph_window.protocol("WM_DELETE_WINDOW", close_graph_window)
    refresh_graphs()
    

#graph button####

graph_button = ctk.CTkButton(
    telemetry,
    text="OPEN LARGE LIVE GRAPH",
    height=40,
    command=open_graph_window
)
graph_button.pack(padx=10, pady=8)


######### to view graph in the telmetry too"""""::::::::::::


# Preview inside the main telemetry LIVE GRAPHS tab
preview_frame = ctk.CTkFrame(
    graphs_tab,
    fg_color="#ffffff",
    corner_radius=12
)
preview_frame.pack(fill="both", expand=True, padx=8, pady=8)

ctk.CTkLabel(
    preview_frame,
    text="Live sensor graphs",
    font=ctk.CTkFont(size=17, weight="bold"),
    text_color="#1e293b"
).pack(pady=(20, 8))

ctk.CTkLabel(
    preview_frame,
    text="Open the separate graph window to view all five graphs or enlarge one sensor.",
    wraplength=300,
    text_color="#475569"
).pack(padx=15, pady=8)

ctk.CTkButton(
    preview_frame,
    text="OPEN SENSOR GRAPHS",
    command=open_graph_window,
    fg_color="#2563eb",
    hover_color="#1d4ed8",
    text_color="#ffffff"
).pack(pady=15)





def build_graph_canvas():
    global graph_canvas, graph_figure, graph_axes, graph_lines

    if graph_canvas is not None:
        graph_canvas.get_tk_widget().destroy()
        graph_canvas = None

    mode = graph_mode.get() if graph_mode is not None else "All Graphs"

    graph_figure = Figure(
        figsize=(11, 7) if mode == "All Graphs" else (11, 7),
        dpi=100,
        facecolor="#ffffff"
    )

    graph_axes = []
    graph_lines = {}

    if mode == "All Graphs":
        for index, key in enumerate(GRAPH_KEYS):
            ax = graph_figure.add_subplot(5, 1, index + 1)
            style_graph_axis(ax, GRAPH_LABELS[key])
            line, = ax.plot([], [], color="#2563eb", linewidth=1.8)
            graph_axes.append(ax)
            graph_lines[key] = line

        graph_figure.tight_layout(pad=1.4)

    else:
        ax = graph_figure.add_subplot(111)
        style_graph_axis(ax, GRAPH_LABELS["temp"])
        line, = ax.plot([], [], color="#2563eb", linewidth=2.4)
        graph_axes.append(ax)
        graph_lines["large"] = line
        graph_figure.tight_layout(pad=2.0)

    graph_canvas = FigureCanvasTkAgg(
        graph_figure, master=graph_window
    )
    graph_canvas.get_tk_widget().pack(
        fill="both", expand=True, padx=12, pady=(0, 12)
    )


def style_graph_axis(ax, label):
    ax.set_facecolor("#f8fafc")
    ax.set_ylabel(label, color="#334155", fontsize=9)
    ax.tick_params(axis="both", colors="#475569", labelsize=8)

    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")

    ax.grid(True, color="#e2e8f0", alpha=0.9)
    ax.set_xlabel("Elapsed time (seconds)", color="#475569")


def change_graph_mode(_choice):
    mode = graph_mode.get()

    if mode == "All Graphs":
        graph_selector.configure(state="disabled")
    else:
        graph_selector.configure(state="normal")

    build_graph_canvas()
    refresh_graphs()


def refresh_graphs():
    if graph_window is None:
        return

    try:
        if not graph_window.winfo_exists():
            return
    except Exception:
        return

    if graph_canvas is None:
        return

    xs_all = list(sample_times)

    if graph_mode.get() == "All Graphs":
        for key in GRAPH_KEYS:
            ys = list(sample_data[key])
            line = graph_lines[key]
            ax = line.axes

            count = min(len(xs_all), len(ys))
            xs = xs_all[-count:] if count else []
            ys = ys[-count:] if count else []

            line.set_data(xs, ys)
            ax.relim()
            ax.autoscale_view()

            if xs:
                right = max(xs[-1], 1.0)
                ax.set_xlim(max(0, right - 240), right + 1)

    else:
        selected_key = GRAPH_OPTIONS.get(
            graph_selector.get(), "temp"
        )
        ys = list(sample_data[selected_key])
        line = graph_lines["large"]
        ax = line.axes

        count = min(len(xs_all), len(ys))
        xs = xs_all[-count:] if count else []
        ys = ys[-count:] if count else []

        ax.set_ylabel(
            GRAPH_LABELS[selected_key], color="#334155"
        )
        line.set_data(xs, ys)
        ax.relim()
        ax.autoscale_view()

        if xs:
            right = max(xs[-1], 1.0)
            ax.set_xlim(max(0, right - 240), right + 1)

    total = len(xs_all)
    if graph_status is not None:
        graph_status.configure(
            text=f"LIVE • {total} recorded samples"
            if total else "Waiting for sensor samples..."
        )

    graph_canvas.draw_idle()
    graph_window.after(500, refresh_graphs)


def close_graph_window():
    global graph_window, graph_canvas, graph_figure
    global graph_axes, graph_lines, graph_selector
    global graph_status, graph_mode

    if graph_window is not None:
        graph_window.destroy()

    graph_window = None
    graph_canvas = None
    graph_figure = None
    graph_axes = []
    graph_lines = {}
    graph_selector = None
    graph_status = None
    graph_mode = None


# ============================================================
# FOOTER
# ============================================================

footer = ctk.CTkFrame(
    app,
    height=45,
    corner_radius=0,
    fg_color="#111827"
)
footer.pack(fill="x")

status_label = ctk.CTkLabel(
    footer,
    text="WAITING FOR BLUETOOTH",
    font=ctk.CTkFont(size=12, weight="bold"),
    text_color="#fbbf24"
)
status_label.pack(
    side="left",
    padx=25
)

footer_info = ctk.CTkLabel(
    footer,
    text="HC-05  •  9600 BAUD  •  SENSOR POLL 2s",
    font=ctk.CTkFont(size=11),
    text_color="#64748b"
)
footer_info.pack(
    side="right",
    padx=25
)

# ============================================================
# CLEAN SHUTDOWN
# ============================================================

def close_app():
    global running, connected, ser, connection_generation

    running = False
    connection_generation += 1
    pressed.clear()

    local_ser = ser
    ser = None
    connected = False

    try:
        if local_ser is not None:
            with serial_lock:
                local_ser.write(b"X")
            local_ser.close()
    except Exception:
        pass

    try:
        keyboard_listener.stop()
    except Exception:
        pass

    app.destroy()

app.protocol("WM_DELETE_WINDOW", close_app)


app.after(500, refresh_graphs)


# ============================================================
# START
# ============================================================

app.mainloop()
