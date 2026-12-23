"""Comprueba que el dataset completo se puede aprender: entrena un Random Forest simple y lo compara con el azar.

Usa solo entrenamiento y validación. La partición de prueba ni se carga: se reserva para el notebook.

Uso:  python herramientas/comprobar_dataset.py
"""
import io, time, zipfile
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

RAIZ = Path(__file__).resolve().parent.parent
with zipfile.ZipFile(RAIZ / 'SonicMood_Dataset.zip') as z:
    t = pd.read_parquet(io.BytesIO(z.read('dataset_sonicmood/ventanas_5s.parquet')),
                        filters=[('particion', 'in', ['entrenamiento', 'validación'])])
t = t[t['tiempo_s'] % 1 == 0]                                  # una ventana por segundo
columnas = list(t.columns[7:])
ent, val = t[t['particion'] == 'entrenamiento'], t[t['particion'] == 'validación']
print('Entrenamiento:', len(ent), '| validación:', len(val), '| características:', len(columnas))
for nombre, modelo in [('Azar (clase más frecuente)', DummyClassifier()),
                       ('Random Forest', RandomForestClassifier(150, min_samples_leaf=10, class_weight='balanced',
                                                                n_jobs=-1, random_state=42))]:
    inicio = time.time()
    pred = modelo.fit(ent[columnas], ent['emocion']).predict(val[columnas])
    print(f'{nombre}: F1 macro = {f1_score(val["emocion"], pred, average="macro"):.3f} | '
          f'balanced accuracy = {balanced_accuracy_score(val["emocion"], pred):.3f} | {time.time() - inicio:.0f} s')
