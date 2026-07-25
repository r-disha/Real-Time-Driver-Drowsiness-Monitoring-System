# Driver Drowsiness Alert System 🚗💤

A modern, real-time Desktop Application built with Python and CustomTkinter that monitors a driver's eyes to detect drowsiness and sounds an alarm to prevent accidents.

## 🌟 Features
* **Modern GUI**: A sleek Dark Mode desktop interface built with `customtkinter`.
* **Real-time Face Tracking**: Uses `dlib`'s 68 facial landmark predictor to accurately track facial features with zero lag.
* **Interactive Sliders**: Dynamically adjust the EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio) thresholds on the fly.
* **Audio Alarm**: Instantly sounds a loud alert using `pygame` if the driver's eyes remain closed.
* **Visual Overlays**: Displays live EAR and MAR values, face bounding boxes, and warning text directly on the video feed.

## 🛠️ Prerequisites
* Python 3.7+
* A working webcam
* **Windows Users**: Installing `dlib` requires CMake and Visual Studio C++ Build Tools.
  * [Download CMake](https://cmake.org/download/)
  * [Download VS Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (Select "Desktop development with C++")

## 📦 Installation

1. **Clone or Download the Repository**
2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Download the Facial Landmark Model**
   You need the `shape_predictor_68_face_landmarks.dat` file for `dlib` to work.
   * Download it from: [dlib.net/files](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
   * Extract the `.bz2` file and place the `.dat` file inside the `models/` directory in this project.
4. **Add an Alarm Sound**
   Ensure you have a valid audio file named `alarm.wav` inside the `sounds/` directory.

## 🚀 Usage

Run the main script to launch the Desktop Application:
```bash
python main.py
```

* **To Start**: Click the **Start Camera** button.
* **To Adjust Sensitivity**: Move the EAR and MAR sliders up or down.
* **To Quit**: Close the application window or click **Stop Camera**.

## 🧠 How it Works
The application calculates the **Eye Aspect Ratio (EAR)** based on the distances between specific facial landmarks around the eyes. If the EAR drops below a specific threshold (default `0.25`) for a set number of consecutive frames (default `20`), the system determines that the driver is falling asleep and triggers the alarm thread.
