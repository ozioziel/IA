# Comprueba que OpenCV y MediaPipe funcionan en el servidor.
# Uso: python 01_probar_mediapipe.py

import time
inicio = time.time()
print("Importando OpenCV...")
import cv2
print("OpenCV:", cv2.__version__)
print("Importando MediaPipe...")
import mediapipe as mp
print("MediaPipe:", mp.__version__)
print("Importando NumPy...")
import numpy as np
print("NumPy:", np.__version__)
print("Inicializando Holistic...")
with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0) as holistic:
    print("Probando procesamiento...")
    imagen = np.zeros((480, 640, 3), dtype=np.uint8)
    resultado = holistic.process(imagen)
    print("Holistic funciona correctamente")
print("Tiempo total:", round(time.time() - inicio, 2), "segundos")
