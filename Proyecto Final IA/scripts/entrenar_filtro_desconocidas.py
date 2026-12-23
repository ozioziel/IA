"""Filtro de señas desconocidas para la app del celular.

El modelo final siempre responde una de las 20 palabras, aunque la persona haga otra seña. Este filtro
no reemplaza al modelo: solo calcula la probabilidad de que la seña NO sea una de las 20, para no hablar en ese caso.

- Señas conocidas: dataset de 20 palabras (output_cotidiano_20).
- Señas desconocidas: dataset anterior de 100 palabras (output), sin NIGHT1 porque está en ambos.
- 30 palabras desconocidas se apartan por completo: solo se usan en la prueba, para medir con señas nunca vistas.
- El umbral se elige con validación cruzada por participante. Prueba se usa una sola vez, al final.

Uso:  python scripts/entrenar_filtro_desconocidas.py [carpeta_salida]
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import preprocesamiento as pp

SALIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / 'app_android' / 'modelo'
SEMILLA = 42
ACEPTACION_MINIMA = 0.95      # el filtro debe dejar pasar al menos el 95% de las señas conocidas


def cargar(carpeta, parte):
    with np.load(BASE / carpeta / f'landmarks_{parte}.npz', allow_pickle=True) as z:
        return z['X'], z['y'].astype(str), z['participantes'].astype(str)


def caracteristicas(X):
    return np.concatenate([pp.preparar(X[i:i + 200]) for i in range(0, len(X), 200)])


def nuevo_filtro(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight='balanced', max_iter=2000))


# 1. palabras desconocidas: unas para entrenar y otras apartadas solo para la prueba
palabras = np.unique(cargar('output', 'train')[1])
palabras = palabras[palabras != 'NIGHT1']
apartadas = np.random.default_rng(SEMILLA).choice(palabras, 30, replace=False)

# 2. datos de desarrollo (train + val)
F, y, g = [], [], []
for carpeta, etiqueta in (('output_cotidiano_20', 0), ('output', 1)):
    for parte in ('train', 'val'):
        X, pal, part = cargar(carpeta, parte)
        if etiqueta:
            usar = (pal != 'NIGHT1') & ~np.isin(pal, apartadas)
            X, part = X[usar], part[usar]
        F.append(caracteristicas(X)); y.append(np.full(len(X), etiqueta)); g.append(part)
        del X
F, y, g = np.concatenate(F), np.concatenate(y), np.concatenate(g)
print(f'Desarrollo: {np.sum(y == 0)} conocidas, {np.sum(y == 1)} desconocidas, {len(np.unique(g))} participantes')

# 3. validación cruzada por participante para elegir C y el umbral
mejor = None
for C in (0.0001, 0.001, 0.01):
    p = np.zeros(len(y))
    for ent, val in GroupKFold(5).split(F, y, g):
        p[val] = nuevo_filtro(C).fit(F[ent], y[ent]).predict_proba(F[val])[:, 1]
    umbral = float(np.quantile(p[y == 0], ACEPTACION_MINIMA))
    rechazo = float(np.mean(p[y == 1] > umbral))
    print(f'C={C}: umbral {umbral:.3f} deja pasar 95% de conocidas y rechaza {rechazo:.1%} de desconocidas')
    if mejor is None or rechazo > mejor[2]:
        mejor = (C, umbral, rechazo)
C, umbral, rechazo_cv = mejor
filtro = nuevo_filtro(C).fit(F, y)

# 4. prueba: participantes nunca vistos
X, _, _ = cargar('output_cotidiano_20', 'test')
conocidas = filtro.predict_proba(caracteristicas(X))[:, 1]
X, pal, _ = cargar('output', 'test')
desconocidas = filtro.predict_proba(caracteristicas(X))[:, 1]
nueva, vista = np.isin(pal, apartadas), ~np.isin(pal, apartadas) & (pal != 'NIGHT1')
resumen = {'C': C, 'umbral': round(umbral, 4), 'cv_rechazo_desconocidas': round(rechazo_cv, 4),
           'prueba_conocidas_que_pasan': round(float(np.mean(conocidas <= umbral)), 4),
           'prueba_desconocidas_rechazadas': round(float(np.mean(desconocidas[vista] > umbral)), 4),
           'prueba_palabras_nunca_vistas_rechazadas': round(float(np.mean(desconocidas[nueva] > umbral)), 4),
           'palabras_apartadas': sorted(apartadas.tolist())}
print(json.dumps(resumen, indent=2, ensure_ascii=False))
SALIDA.mkdir(parents=True, exist_ok=True)
joblib.dump(filtro, SALIDA / 'filtro_desconocidas.joblib')
(SALIDA / 'filtro_desconocidas.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding='utf-8')
np.savez(SALIDA / 'probabilidades_prueba_filtro.npz', conocidas=conocidas, desconocidas=desconocidas, nueva=nueva, vista=vista)
