"""Convierte el modelo final del notebook en el archivo que lee la app (assets/modelo_senas.bin) y prepara datos de prueba.

Uso:  python scripts/exportar_modelo_android.py CARPETA_DEL_MODELO
      (la carpeta es Detector_Senas_Modelo_Final, la misma que genera el notebook)
      Con un segundo argumento 'val' los datos de prueba salen de validación (sirven para ajustar el detector).
"""
import json
import struct
import sys
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import preprocesamiento as pp

APP = BASE / 'app_android'
PARTE = sys.argv[2] if len(sys.argv) > 2 else 'test'
# textos que suenan bien al decirlos en voz alta
TEXTOS_VOZ = {'GOOD': 'Bien', 'ENGINEER': 'Ingeniero o ingeniera', 'HOW1': '¿Cómo?'}
carpeta = Path(sys.argv[1])
modelo = joblib.load(carpeta / 'modelo_final.joblib')
config = json.loads((carpeta / 'config_modelo.json').read_text(encoding='utf-8'))
traducciones = json.loads((carpeta / 'traducciones.json').read_text(encoding='utf-8'))
clases = [str(c) for c in joblib.load(carpeta / 'label_encoder.joblib').classes_]
filtro = joblib.load(APP / 'modelo' / 'filtro_desconocidas.joblib')
umbral_filtro = json.loads((APP / 'modelo' / 'filtro_desconocidas.json').read_text(encoding='utf-8'))['umbral']
umbral = next(float(v) for k, v in config.items() if 'umbral' in k.lower())

escalador, red = modelo.steps[0][1], modelo.steps[-1][1]
if hasattr(red, 'coefs_'):                                   # MLPClassifier de scikit-learn
    pesos, sesgos, activacion = red.coefs_, red.intercepts_, red.activation
elif hasattr(red, 'pesos_'):                                 # red propia
    pesos, sesgos, activacion = red.pesos_, red.bias_, red.activacion
else:
    raise SystemExit(f'La app solo sabe ejecutar redes neuronales y el modelo es {type(red).__name__}')
assert activacion in ('logistic', 'sigmoide', 'relu'), activacion
assert pesos[-1].shape[1] == len(clases)


def texto(s):
    b = s.encode('utf-8')
    return struct.pack('>H', len(b)) + b


def vector(v):
    return np.asarray(v, dtype='>f4').tobytes()


datos = [struct.pack('>I', 0x53454E41), texto(f'{type(red).__name__} {activacion}, {[int(w.shape[1]) for w in pesos[:-1]]} neuronas')]
datos.append(struct.pack('>i', len(clases)))
for c in clases:
    datos += [texto(c), texto(TEXTOS_VOZ.get(c, str(traducciones[c])))]
datos.append(struct.pack('>ffi', umbral, umbral_filtro, pesos[0].shape[0]))
datos += [vector(escalador.mean_), vector(escalador.scale_), struct.pack('>?', activacion == 'relu'), struct.pack('>i', len(pesos))]
datos += [struct.pack('>i', n) for n in [pesos[0].shape[0], *[w.shape[1] for w in pesos]]]
for w, b in zip(pesos, sesgos):
    datos += [vector(w.T), vector(b)]
esc_f, lr = filtro.steps[0][1], filtro.steps[-1][1]
datos += [vector(esc_f.mean_), vector(esc_f.scale_), vector(lr.coef_[0]), struct.pack('>f', lr.intercept_[0])]
(APP / 'assets').mkdir(exist_ok=True)
(APP / 'assets' / 'modelo_senas.bin').write_bytes(b''.join(datos))
print('Modelo:', type(red).__name__, activacion, '| umbral', umbral, '| umbral del filtro', umbral_filtro)

# datos de prueba: secuencias crudas y lo que responde Python, para comprobar que Java responde lo mismo
with np.load(BASE / 'output_cotidiano_20' / f'landmarks_{PARTE}.npz', allow_pickle=True) as z:
    X, y, part, dur = z['X'].astype(np.float32), z['y'].astype(str), z['participantes'].astype(str), z['duration'].astype(float)
F = pp.preparar(X)
P = modelo.predict_proba(F)
D = filtro.predict_proba(F)[:, 1]
orden = np.lexsort((np.arange(len(y)), part))
with open(APP / 'pruebas' / f'datos_{PARTE}.bin', 'wb') as f:
    f.write(struct.pack('>i', len(orden)))
    for i in orden:
        f.write(texto(y[i]) + texto(part[i]) + struct.pack('>f', dur[i]))
        f.write(vector(X[i].ravel()) + vector(F[i]) + vector(P[i]) + struct.pack('>f', D[i]))
print(f'{PARTE} en Python: accuracy', round(float(np.mean(np.array(clases)[P.argmax(1)] == y)), 4))
