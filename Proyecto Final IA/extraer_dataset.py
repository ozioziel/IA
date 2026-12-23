
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path

DATASET = Path("dataset")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)


def normalizar(landmarks, ancho, alto):
    puntos = np.array([
        [p.x, p.y * alto / ancho, p.z]
        for p in landmarks
    ])

    # Muñeca como origen
    puntos = puntos - puntos[0]

    # Normalizar tamaño
    escala = np.max(
        np.linalg.norm(puntos, axis=1)
    )

    if escala > 0:
        puntos = puntos / escala

    return puntos.flatten()


registros = []
rechazadas = []

columnas = [
    f"{eje}{i}"
    for i in range(21)
    for eje in ["x", "y", "z"]
]

with mp.tasks.vision.HandLandmarker.create_from_options(
    options
) as detector:

    for carpeta in sorted(DATASET.iterdir()):

        if not carpeta.is_dir():
            continue

        etiqueta = carpeta.name
        cantidad = 0

        for archivo in carpeta.rglob("*"):

            if archivo.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".webp"
            ]:
                continue

            imagen = cv2.imread(str(archivo))

            if imagen is None:
                rechazadas.append(str(archivo))
                continue

            alto, ancho = imagen.shape[:2]

            rgb = cv2.cvtColor(
                imagen, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            resultado = detector.detect(mp_image)

            # Aceptar únicamente imágenes de una mano
            if len(resultado.hand_landmarks) != 1:
                rechazadas.append(str(archivo))
                continue

            vector = normalizar(
                resultado.hand_landmarks[0],
                ancho,
                alto
            )

            registros.append([
                *vector,
                etiqueta,
                str(archivo)
            ])

            cantidad += 1

        print(f"Letra {etiqueta}: {cantidad} muestras")


df = pd.DataFrame(
    registros,
    columns=columnas + ["label", "archivo"]
)

df.to_csv("landmarks.csv", index=False)

pd.DataFrame(
    rechazadas,
    columns=["archivo"]
).to_csv("imagenes_rechazadas.csv", index=False)

print("\nDataset generado")
print("Dimensiones:", df.shape)
print("Imagenes rechazadas:", len(rechazadas))
print(df["label"].value_counts())
