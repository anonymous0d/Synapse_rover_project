# Synapse_rover
a rover that understands the environment around it. It helps us to view the same environment through different scientific perspectives. Autonomous functionality also exists with the help of artificial intelligence.



# 🤖 AI Rover

An Arduino-powered intelligent rover combining **AI object detection, voice control, environmental monitoring, and real-time robotics control.**

## ✨ Features

- 👁️ **Object Detection** — YOLO11n and OpenCV.
- 🎙️ **Voice Control** — Offline speech recognition using Vosk.
- 🛞 **Movement Control** — Arduino and HC-05 Bluetooth.
- 🌡️ **Sensor Monitoring** — Temperature, humidity, gas, moisture, and distance.
- 📊 **Live Dashboard** — CustomTkinter GUI with sensor graphs.
- 📷 **Live Camera** — Smartphone camera streaming.

## 🛠️ Tech Stack

`Python` `Arduino` `YOLO11n` `OpenCV` `Vosk` `CustomTkinter` `Matplotlib` `PySerial`

## 🔌 Hardware

- Arduino
- Motor driver and DC motors
- HC-05 Bluetooth module
- DHT11, MQ, soil moisture, and HC-SR04 sensors
- Smartphone camera

## 🚀 Installation

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Install dependencies:

```bash
pip install opencv-python ultralytics customtkinter matplotlib pyserial vosk sounddevice
```

Configure your camera URL, Arduino COM port, YOLO model, and Vosk model path.

Run the application:

```bash
python rover_camera_voice_gui_with_graph.py
```

## 📦 Build EXE

```bash
pip install pyinstaller
pyinstaller --onefile --windowed rover_camera_voice_gui_with_graph.py
```

## 🗺️ Roadmap

- [x] Arduino motor control
- [x] AI object detection
- [x] Offline voice recognition
- [x] Environmental monitoring
- [x] Sensor visualization
- [ ] Advanced autonomous navigation
- [ ] Improved obstacle avoidance

## ⚠️ Note

This is an experimental robotics project. Test in a controlled environment and verify hardware connections before operation.

## 👨‍💻 Author

**YOUR NAME**

---

<p align="center">
  <b>ENGINEERED TO EXPLORE. BUILT TO THINK. 🚀</b>
</p>
 _________________yeah i used a little ai for the thing but trust me it is a good experience when you write code yourself then you get tired so ai gets to work, but you dont like that so you code it by yourself anywayys....
