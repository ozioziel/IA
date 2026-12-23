"""Crea una versión pequeña de los datos (canciones reales de DEAM) para probar el notebook completo.

Tiene los mismos archivos y columnas que los datos reales, pero solo unas 70 canciones. Sirve para comprobar que
todas las celdas funcionan; sus métricas no tienen valor experimental.

Uso:  python herramientas/crear_mini_prueba.py <carpeta de destino>
"""
import io, sys, zipfile
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
destino = Path(sys.argv[1])
destino.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(RAIZ / 'SonicMood_Dataset.zip') as z:
    canciones = pd.read_csv(z.open('dataset_sonicmood/canciones.csv'))
    ejemplos = [int(Path(n).stem) for n in z.namelist() if n.endswith('.mp3')]
    ids = set(ejemplos)
    # Los dos primeros pares repetidos y canciones de cada partición y emoción
    ids |= {175, 536, 296, 706}
    for particion, n in [('entrenamiento', 10), ('validación', 3), ('prueba', 2)]:
        for _, g in canciones[canciones['particion'] == particion].groupby('emocion_dominante'):
            ids |= set(g.sample(min(n, len(g)), random_state=1)['song_id'])
    with zipfile.ZipFile(destino / 'SonicMood_Dataset.zip', 'w') as salida:
        for nombre in z.namelist():
            if nombre.endswith('canciones.csv'):
                salida.writestr(nombre, canciones[canciones['song_id'].isin(ids)].to_csv(index=False))
            elif nombre.endswith('.parquet'):
                memoria = io.BytesIO()
                pd.read_parquet(io.BytesIO(z.read(nombre)), filters=[('song_id', 'in', sorted(ids))]).to_parquet(memoria)
                salida.writestr(nombre, memoria.getvalue())
            else:
                salida.writestr(nombre, z.read(nombre))

with zipfile.ZipFile(RAIZ / 'features.zip') as z, zipfile.ZipFile(destino / 'features.zip', 'w', zipfile.ZIP_DEFLATED) as s:
    for i in sorted(ids):
        s.writestr(f'features/{i}.csv', z.read(f'features/{i}.csv'))

with zipfile.ZipFile(RAIZ / 'DEAM_Annotations.zip') as z, \
        zipfile.ZipFile(destino / 'DEAM_Annotations.zip', 'w', zipfile.ZIP_DEFLATED) as s:
    for nombre in z.namelist():
        if not nombre.endswith('.csv'):
            continue
        if 'per each rater' in nombre:
            if Path(nombre).stem.isdigit() and int(Path(nombre).stem) in ids:
                s.writestr(nombre, z.read(nombre))
        else:
            t = pd.read_csv(z.open(nombre))
            s.writestr(nombre, t[t['song_id'].isin(ids)].to_csv(index=False))
print('Canciones:', len(ids), {p.name: f'{p.stat().st_size / 1e6:.0f} MB' for p in destino.glob('*.zip')})
