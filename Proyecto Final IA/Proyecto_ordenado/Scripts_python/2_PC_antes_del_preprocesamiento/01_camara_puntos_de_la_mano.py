# Primer programa (main.py): abre la camara y dibuja los 21 puntos de la mano.
# Uso: python 01_camara_puntos_de_la_mano.py   (Q para salir)

import cv2
import mediapipe as mp
import numpy as np
import time
import urllib.request
from pathlib import Path

modelo = Path("hand_landmarker.task")
if not modelo.exists():
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/"
        "hand_landmarker.task"
    )
    print("Descargando modelo...")
    urllib.request.urlretrieve(url, modelo)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(modelo)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    detector.close()
    raise RuntimeError("No se pudo abrir la camara")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
tiempo_anterior = time.monotonic()
ultimo_timestamp = -1
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(ultimo_timestamp + 1, int(time.monotonic() * 1000))
        ultimo_timestamp = timestamp
        resultado = detector.detect_for_video(imagen, timestamp)
        frame = cv2.flip(frame, 1)
        alto, ancho, _ = frame.shape
        vectores = []
        for mano in resultado.hand_landmarks:
            puntos = []
            caracteristicas = []
            for landmark in mano:
                x = ancho - 1 - int(landmark.x * ancho)
                y = int(landmark.y * alto)
                puntos.append((x, y))
                caracteristicas.extend([landmark.x, landmark.y, landmark.z])
            for inicio, fin in connections:
                cv2.line(frame, puntos[inicio], puntos[fin], (0, 255, 0), 2)
            for x, y in puntos:
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            vector = np.array(caracteristicas)
            vectores.append(vector)
        ahora = time.monotonic()
        fps = 1 / max(ahora - tiempo_anterior, 0.000001)
        tiempo_anterior = ahora
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Manos detectadas: {len(vectores)}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Detector de manos", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("c"):
            for i, vector in enumerate(vectores):
                print(f"\nMano {i + 1}:")
                print(vector)
                print("Caracteristicas:", len(vector))
        if tecla == ord("q"):
            break
finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
