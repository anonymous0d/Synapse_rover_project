
import re
import time
import serial
import speech_recognition as sr

# ==========================================
# SETTINGS
# ==========================================

BLUETOOTH_PORT = "COM4"   # Change if your HC-05 uses another COM port
BAUD_RATE = 9600

FORWARD_TIME = 0.35
BACKWARD_TIME = 0.35
TURN_TIME = 0.25

# ==========================================
# BLUETOOTH CONNECTION
# ==========================================

print("Connecting to Arduino through HC-05...")

bt = serial.Serial(BLUETOOTH_PORT, BAUD_RATE, timeout=0.2)
time.sleep(2)
bt.reset_input_buffer()

def send_command(command):
    bt.write(command.encode("ascii"))
    bt.flush()

def move_for_a_moment(command, duration):
    send_command(command)
    time.sleep(duration)
    send_command("X")  # Stop after every short movement

# ==========================================
# INTERPRET WHAT YOU SAY
# ==========================================

def interpret_command(sentence):
    text = sentence.lower().strip()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = set(text.replace("'", "").split())

    print("You said:", text)

    # Stop commands have the highest priority
    stop_phrases = [
        "stop", "stop moving", "stop the rover",
        "halt", "freeze", "emergency stop",
        "don't move", "do not move", "stay still"
    ]

    normalized = text.replace("'", "")

    if any(p.replace("'", "") in normalized for p in stop_phrases):
        return "X"

    # Do not accidentally move on a negated command
    if (
        re.search(r"\b(don't|dont|do not|not|never)\b", text)
        or "dont" in words
    ):
        return None

    # Forward
    forward_phrases = [
        "forward", "forwards", "ahead", "go straight",
        "move forward", "go forward", "move ahead",
        "go ahead", "come forward", "advance"
    ]

    if any(p in text for p in forward_phrases):
        return "W"

    # Backward
    backward_phrases = [
        "backward", "backwards", "go back",
        "move back", "move backward", "reverse",
        "go in reverse", "back up"
    ]

    if any(p in text for p in backward_phrases):
        return "S"

    # Left
    left_phrases = [
        "left", "turn left", "move left",
        "left side", "go to the left"
    ]

    if any(p in text for p in left_phrases):
        return "A"

    # Right
    right_phrases = [
        "right", "turn right", "move right",
        "right side", "go to the right"
    ]

    if any(p in text for p in right_phrases):
        return "D"

    # Nothing matched
    return None

# ==========================================
# EXECUTE MOVEMENT
# ==========================================

def execute_command(command):
    if command == "X":
        send_command("X")
        print("ROVER STOPPED")
        return

    movements = {
        "W": ("FORWARD", FORWARD_TIME),
        "S": ("BACKWARD", BACKWARD_TIME),
        "A": ("LEFT", TURN_TIME),
        "D": ("RIGHT", TURN_TIME)
    }

    if command in movements:
        name, duration = movements[command]
        print("Moving:", name)

        move_for_a_moment(command, duration)

        print("Movement complete; motors stopped.")

# ==========================================
# LAPTOP MICROPHONE
# ==========================================

recognizer = sr.Recognizer()
recognizer.dynamic_energy_threshold = True
recognizer.pause_threshold = 0.6

def main():
    try:
        send_command("X")

        with sr.Microphone() as microphone:
            print("\nCalibrating laptop microphone...")
            recognizer.adjust_for_ambient_noise(
                microphone, duration=1
            )

            print("\nVOICE CONTROL READY!")
            print("Try: move forward, go back, turn left, turn right.")
            print("Say stop to stop. Press Ctrl+C to exit.")

            while True:
                try:
                    print("\nListening...")

                    audio = recognizer.listen(
                        microphone,
                        timeout=5,
                        phrase_time_limit=4
                    )

                    # Online speech recognition
                    sentence = recognizer.recognize_google(
                        audio,
                        language="en-IN"
                    )

                    command = interpret_command(sentence)

                    if command is None:
                        print("Command unclear or unsafe.")
                        print("Rover remains stopped.")
                        send_command("X")
                    else:
                        execute_command(command)

                except sr.WaitTimeoutError:
                    print("Didn't hear anything; listening again.")

                except sr.UnknownValueError:
                    print("Couldn't understand. Please repeat.")

                except sr.RequestError as error:
                    print("Speech recognition error:", error)
                    send_command("X")
                    time.sleep(1)

    except KeyboardInterrupt:
        print("\nClosing voice control...")

    finally:
        try:
            send_command("X")
            bt.close()
        except Exception:
            pass

        print("Voice control closed. Stop command sent.")

if __name__ == "__main__":
    main()
