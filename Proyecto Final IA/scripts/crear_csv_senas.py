# Junta los tres archivos que salieron del servidor en un solo CSV.
# Cada fila es un fotograma de un video y cada columna una coordenada (redondeada a 4 decimales).
# Se guardan x, y. La z de MediaPipe es una profundidad estimada y no se usa en el notebook.
# Uso: python scripts/crear_csv_senas.py
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATOS = BASE / 'output_cotidiano_20'

# del cuerpo solo se guardan los puntos de la cintura para arriba que sirven para ubicar las manos
CUERPO = {'nariz': 0, 'hombro_izq': 11, 'hombro_der': 12, 'codo_izq': 13, 'codo_der': 14}

tablas = []
for parte in ['train', 'val', 'test']:
    d = np.load(DATOS / f'landmarks_{parte}.npz')
    X = d['X']                                  # (videos, 30 fotogramas, 225 coordenadas)
    n, t, _ = X.shape
    tabla = pd.DataFrame({
        'video': np.repeat([f'{parte}_{i:03d}' for i in range(n)], t),
        'palabra': np.repeat(d['y'], t),
        'participante': np.repeat(d['participantes'], t),
        'split': parte,
        'duracion': np.repeat(d['duration'].round(2), t),
        'fps': np.repeat(d['fps'].round(1), t),
        'fotograma': np.tile(np.arange(t), n)})
    X = X.reshape(n * t, 225)
    columnas = {}
    for mano, inicio in [('izq', 0), ('der', 63)]:
        for p in range(21):
            for k, eje in enumerate('xy'):
                columnas[f'{mano}_{eje}{p}'] = X[:, inicio + p * 3 + k]
    for nombre, p in CUERPO.items():
        for k, eje in enumerate('xy'):
            columnas[f'{nombre}_{eje}'] = X[:, 126 + p * 3 + k]
    tablas.append(pd.concat([tabla, pd.DataFrame(columnas).round(4)], axis=1))

df = pd.concat(tablas, ignore_index=True)
df.to_csv(BASE / 'senas_20_palabras.csv', index=False)
print(df.shape, round((BASE / 'senas_20_palabras.csv').stat().st_size / 1e6, 1), 'MB')
