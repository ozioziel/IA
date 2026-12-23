import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import sklearn

BASE = Path(__file__).resolve().parent
UMBRAL = 0.65
CAMARA = 0

# Cargar el Random Forest exportado desde Colab.
paquete = joblib.load(BASE / 'random_forest.joblib')
modelo = paquete['modelo']
encoder = paquete['encoder']
features = paquete['features']
version = paquete.get('sklearn_version')
if version and version != sklearn.__version__:
    print(f'Advertencia: modelo entrenado con scikit-learn {version}; instalado: {sklearn.__version__}')
print('Letras disponibles:', ', '.join(map(str, encoder.classes_)))

columnas = [f'{eje}{i}' for i in range(21) for eje in ('x', 'y', 'z')]
conexiones = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]


def normalizar(landmarks, ancho, alto):
    # Exactamente la normalizacion usada para generar landmarks.csv.
    puntos = np.array([[p.x, p.y * alto / ancho, p.z] for p in landmarks])
    puntos = puntos - puntos[0]
    escala = np.max(np.linalg.norm(puntos, axis=1))
    if escala > 0:
        puntos = puntos / escala
    return puntos.flatten()


options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(BASE / 'hand_landmarker.task')
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(CAMARA)
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara.')

    ultimo_timestamp = -1
    anterior = time.monotonic()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            alto, ancho = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(ultimo_timestamp + 1, int(time.monotonic() * 1000))
            ultimo_timestamp = timestamp
            resultado = detector.detect_for_video(imagen, timestamp)

            # El espejo es SOLO visual; no modifica las entradas al modelo.
            frame = cv2.flip(frame, 1)
            texto = 'Muestra una mano'
            color = (0, 200, 255)

            if len(resultado.hand_landmarks) == 1:
                mano = resultado.hand_landmarks[0]
                vector = normalizar(mano, ancho, alto)
                # Conservar nombres y orden exactos del entrenamiento.
                X = pd.DataFrame([vector], columns=columnas)[features]
                probabilidades = modelo.predict_proba(X)[0]
                indice = int(np.argmax(probabilidades))
                confianza = float(probabilidades[indice])
                letra = str(encoder.inverse_transform([int(modelo.classes_[indice])])[0])
                if confianza >= UMBRAL:
                    texto = f'Letra: {letra} | {confianza:.0%}'
                    color = (0, 255, 0)
                else:
                    texto = f'Incierto: {letra} | {confianza:.0%}'

                puntos = [(ancho - 1 - int(p.x * ancho), int(p.y * alto)) for p in mano]
                for a, b in conexiones:
                    cv2.line(frame, puntos[a], puntos[b], (0, 255, 0), 2)
                for punto in puntos:
                    cv2.circle(frame, punto, 5, (0, 0, 255), -1)
            elif len(resultado.hand_landmarks) > 1:
                texto = 'Usa una sola mano'

            ahora = time.monotonic()
            fps = 1 / max(ahora - anterior, 1e-6)
            anterior = ahora
            cv2.rectangle(frame, (0, 0), (ancho, 95), (25, 25, 25), -1)
            cv2.putText(frame, texto, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            cv2.putText(frame, f'Random Forest | FPS: {fps:.1f} | Q: salir', (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow('Detector de senas', frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
