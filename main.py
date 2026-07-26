import cv2
import dlib
import numpy as np
import threading
import pygame
import customtkinter as ctk
from PIL import Image
from imutils import face_utils

from utils.eye import eye_aspect_ratio
from utils.mouth import mouth_aspect_ratio

class DrowsinessApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window config
        self.title("Driver Drowsiness Alert System")
        self.geometry("1100x700")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
 
        # Config variables
        self.ear_threshold = 0.20
        self.ear_consec_frames = 20
        self.mar_threshold = 0.60
        
        self.counter = 0
        self.alarm_on = False
        self.is_running = False

        # Load Models
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")
        self.lStart, self.lEnd = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        self.rStart, self.rEnd = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        self.mStart, self.mEnd = (48, 68)

        # Audio setup
        pygame.mixer.init()

        # Build UI
        self.build_ui()
        
        # Camera
        self.cap = None

        # Bind 'q' key to safely quit the application
        self.bind("q", lambda event: self.on_closing())

    def build_ui(self):
        # Grid layout
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=250, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(5, weight=1)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="Drowsiness Alert", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        self.start_btn = ctk.CTkButton(self.sidebar, text="Start Camera", command=self.start_camera)
        self.start_btn.grid(row=1, column=0, padx=20, pady=10)

        self.stop_btn = ctk.CTkButton(self.sidebar, text="Stop Camera", command=self.stop_camera, fg_color="red", hover_color="darkred")
        self.stop_btn.grid(row=2, column=0, padx=20, pady=10)

        self.thresh_label = ctk.CTkLabel(self.sidebar, text=f"EAR Threshold: {self.ear_threshold:.2f}")
        self.thresh_label.grid(row=3, column=0, padx=20, pady=(20, 0))

        self.thresh_slider = ctk.CTkSlider(self.sidebar, from_=0.10, to=0.35, command=self.update_threshold)
        self.thresh_slider.set(self.ear_threshold)
        self.thresh_slider.grid(row=4, column=0, padx=20, pady=10)

        self.mar_thresh_label = ctk.CTkLabel(self.sidebar, text=f"MAR Threshold: {self.mar_threshold:.2f}")
        self.mar_thresh_label.grid(row=5, column=0, padx=20, pady=(20, 0))

        self.mar_thresh_slider = ctk.CTkSlider(self.sidebar, from_=0.40, to=0.90, command=self.update_mar_threshold)
        self.mar_thresh_slider.set(self.mar_threshold)
        self.mar_thresh_slider.grid(row=6, column=0, padx=20, pady=10)

        # Stats
        self.stats_frame = ctk.CTkFrame(self.sidebar)
        self.stats_frame.grid(row=8, column=0, padx=20, pady=20, sticky="s")
        
        self.ear_display = ctk.CTkLabel(self.stats_frame, text="EAR: 0.00", font=ctk.CTkFont(size=16))
        self.ear_display.pack(pady=5)
        
        self.mar_display = ctk.CTkLabel(self.stats_frame, text="MAR: 0.00", font=ctk.CTkFont(size=16))
        self.mar_display.pack(pady=5)

        self.status_display = ctk.CTkLabel(self.stats_frame, text="Status: OFF", text_color="gray", font=ctk.CTkFont(size=18, weight="bold"))
        self.status_display.pack(pady=10)

        # Main Video Frame
        self.video_label = ctk.CTkLabel(self, text="")
        self.video_label.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")

    def update_threshold(self, value):
        self.ear_threshold = float(value)
        self.thresh_label.configure(text=f"EAR Threshold: {self.ear_threshold:.2f}")

    def update_mar_threshold(self, value):
        self.mar_threshold = float(value)
        self.mar_thresh_label.configure(text=f"MAR Threshold: {self.mar_threshold:.2f}")

    def start_camera(self):
        if not self.is_running:
            self.cap = cv2.VideoCapture(0)
            self.is_running = True
            self.status_display.configure(text="Status: ACTIVE", text_color="green")
            self.update_frame()

    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        self.video_label.configure(image=None)
        self.ear_display.configure(text="EAR: 0.00")
        self.mar_display.configure(text="MAR: 0.00")
        self.status_display.configure(text="Status: OFF", text_color="gray")

    def play_alarm(self):
        pygame.mixer.music.load("sounds/alarm.wav")
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy() and self.alarm_on:
            pygame.time.Clock().tick(10)
        self.alarm_on = False

    def update_frame(self):
        if not self.is_running:
            return

        ret, frame = self.cap.read()
        if ret:
            # Mirror the frame horizontally so it acts like a real mirror
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (720, 540))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.detector(gray)
            
            current_ear = 0
            current_mar = 0
            drowsy = False

            for face in faces:
                shape = self.predictor(gray, face)
                shape = face_utils.shape_to_np(shape)

                # Eyes
                leftEye = shape[self.lStart:self.lEnd]
                rightEye = shape[self.rStart:self.rEnd]
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                ear = (leftEAR + rightEAR) / 2.0
                current_ear = ear

                leftHull = cv2.convexHull(leftEye)
                rightHull = cv2.convexHull(rightEye)
                cv2.drawContours(frame, [leftHull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [rightHull], -1, (0, 255, 0), 1)

                # Mouth
                mouth = shape[self.mStart:self.mEnd]
                mar = mouth_aspect_ratio(mouth)
                current_mar = mar
                mouthHull = cv2.convexHull(mouth)
                cv2.drawContours(frame, [mouthHull], -1, (255, 0, 0), 1)

                if mar > self.mar_threshold:
                    cv2.putText(frame, "YAWNING", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    # if not self.alarm_on:
                    #     self.alarm_on = True
                    #     threading.Thread(target=self.play_alarm, daemon=True).start()
                     

                # Detection
                if ear < self.ear_threshold:
                    self.counter += 1
                    cv2.putText(frame, "Eyes Closed", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                    if self.counter >= self.ear_consec_frames:
                        drowsy = True
                        cv2.putText(frame, "DROWSINESS ALERT!", (40, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                    if not self.alarm_on:
                         self.alarm_on = True
                         threading.Thread(target=self.play_alarm, daemon=True).start()
                else:
                    self.counter = 0

                # Bounding box
                x1, y1 = face.left(), face.top()
                x2, y2 = face.right(), face.bottom()
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Update sidebar stats
            self.ear_display.configure(text=f"EAR: {current_ear:.2f}")
            self.mar_display.configure(text=f"MAR: {current_mar:.2f}")
            
            if drowsy:
                self.status_display.configure(text="ALERT!", text_color="red")
            elif self.is_running:
                self.status_display.configure(text="ACTIVE", text_color="green")

            # Convert to CTkImage
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            ctk_image = ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(720, 540))
            
            self.video_label.configure(image=ctk_image)
            # Important: Keep a reference to the image to prevent garbage collection
            self.video_label.image = ctk_image

        # Schedule next frame
        if self.is_running:
            self.after(10, self.update_frame)

    def on_closing(self):
        self.stop_camera()
        pygame.mixer.music.stop()
        self.destroy()

if __name__ == "__main__":
    app = DrowsinessApp()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()