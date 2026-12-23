"""Limpieza y extracción de características para el Random Forest de señas (ASL Citizen, 100 clases).

Lo usan el notebook de entrenamiento y camara_senas.py, para que los datos de la cámara
pasen exactamente por el mismo proceso que los de entrenamiento.

Entrada: array (N, 30, 225) = 30 frames x [mano izq 21x3 | mano der 21x3 | pose 33x3],
coordenadas normalizadas de MediaPipe Holistic, NaN = punto no detectado.
"""
import warnings

import numpy as np

VERSION = 1
T_RECORTE = 16          # frames tras recortar el tramo con manos
N_SEGMENTOS = 3         # trozos de tiempo para resumir el orden de la seña
POSE_PUNTOS = [0, 11, 12, 13, 14, 15, 16]   # nariz, hombros, codos, muñecas
POSE_PARES = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def separar(X):
    N, T, _ = X.shape
    return (X[:, :, 0:63].reshape(N, T, 21, 3).copy(),
            X[:, :, 63:126].reshape(N, T, 21, 3).copy(),
            X[:, :, 126:225].reshape(N, T, 33, 3).copy())


def unir(izq, der, pose):
    N, T = izq.shape[:2]
    return np.concatenate([izq.reshape(N, T, 63), der.reshape(N, T, 63), pose.reshape(N, T, 99)], -1)


def mano_dominante_izq(X):
    """True si la mano izquierda es la dominante: la que más frames aparece (empate: la que más se mueve)."""
    L, R = ~np.isnan(X[:, :, 0]), ~np.isnan(X[:, :, 63])
    nl, nr = L.sum(1), R.sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        ml = np.nan_to_num(np.nanmean(np.abs(np.diff(X[:, :, 0:2], axis=1)).sum(-1), 1))
        mr = np.nan_to_num(np.nanmean(np.abs(np.diff(X[:, :, 63:65], axis=1)).sum(-1), 1))
    return (nl > nr) | ((nl == nr) & (ml > mr))


def espejar(X, cuales):
    """Refleja horizontalmente los videos marcados: x -> 1-x e intercambia izquierda/derecha."""
    izq, der, pose = separar(X)
    m = np.asarray(cuales, dtype=bool)
    for parte in (izq, der, pose):
        parte[m, ..., 0] = 1 - parte[m, ..., 0]
    izq[m], der[m] = der[m].copy(), izq[m].copy()
    for a, b in POSE_PARES:
        tmp = pose[m, :, a].copy()
        pose[m, :, a] = pose[m, :, b]
        pose[m, :, b] = tmp
    return unir(izq, der, pose)


def interpolar_nan(serie):
    """Interpola linealmente los NaN de cada columna, solo entre valores conocidos."""
    out = serie.copy()
    t = np.arange(len(serie))
    for j in range(serie.shape[1]):
        ok = ~np.isnan(serie[:, j])
        if ok.sum() >= 2:
            dentro = (t >= t[ok][0]) & (t <= t[ok][-1])
            out[dentro, j] = np.interp(t[dentro], t[ok], serie[ok, j])
    return out


def recortar_y_remuestrear(X, T_out=T_RECORTE, margen=1):
    """Quita los frames de reposo (manos abajo, fuera de cuadro), rellena huecos y lleva a T_out frames.

    Devuelve (X_recortado, fraccion_del_video_que_ocupa_la_seña).
    """
    N, T, D = X.shape
    hay_mano = ~np.isnan(X[:, :, 0]) | ~np.isnan(X[:, :, 63])
    out = np.full((N, T_out, D), np.nan, dtype=np.float32)
    largo = np.zeros(N, dtype=np.float32)
    for i in range(N):
        idx = np.where(hay_mano[i])[0]
        a, b = (max(idx[0] - margen, 0), min(idx[-1] + margen, T - 1)) if len(idx) else (0, T - 1)
        tramo = X[i, a:b + 1].copy()
        for s in (slice(0, 63), slice(63, 126), slice(126, 225)):
            tramo[:, s] = interpolar_nan(tramo[:, s])
        src = np.linspace(0, len(tramo) - 1, T_out)
        lo = np.floor(src).astype(int)
        hi = np.minimum(lo + 1, len(tramo) - 1)
        w = (src - lo)[:, None]
        out[i] = tramo[lo] * (1 - w) + tramo[hi] * w
        largo[i] = (b - a + 1) / T
    return out, largo


def limpiar(X):
    """Paso 1: mano dominante a la derecha. Paso 2: recorte al tramo activo + relleno de huecos."""
    X = espejar(X, mano_dominante_izq(X))
    return recortar_y_remuestrear(X)


def frame_features(X):
    """Normaliza cada frame: forma de cada mano respecto a su muñeca y posición respecto a los hombros."""
    izq, der, pose = separar(X)
    N, T = izq.shape[:2]
    centro = (pose[:, :, 11] + pose[:, :, 12]) / 2
    ancho = np.linalg.norm(pose[:, :, 11, :2] - pose[:, :, 12, :2], axis=-1)
    ancho = np.where(ancho > 1e-6, ancho, np.nan)[..., None]
    partes = []
    for mano in (izq, der):
        muneca = mano[:, :, 0]
        tam = np.linalg.norm(mano[:, :, 9, :2] - muneca[:, :, :2], axis=-1)
        tam = np.where(tam > 1e-6, tam, np.nan)[..., None, None]
        partes += [((mano - muneca[:, :, None]) / tam).reshape(N, T, 63), (muneca - centro) / ancho]
    partes.append(((pose[:, :, POSE_PUNTOS] - centro[:, :, None]) / ancho[..., None]).reshape(N, T, -1))
    return np.concatenate(partes, -1)


def video_features(X, largo=None):
    """Resume cada video en un vector fijo: media, desv., mín., máx., media por segmento y velocidad."""
    F = frame_features(X)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        cols = [np.nanmean(F, 1), np.nanstd(F, 1), np.nanmin(F, 1), np.nanmax(F, 1)]
        for seg in np.array_split(np.arange(F.shape[1]), N_SEGMENTOS):
            cols.append(np.nanmean(F[:, seg], 1))
        cols.append(np.nanmean(np.abs(np.diff(F, axis=1)), 1))
    cols += [(~np.isnan(X[:, :, 0])).mean(1, keepdims=True), (~np.isnan(X[:, :, 63])).mean(1, keepdims=True)]
    if largo is not None:
        cols.append(np.asarray(largo, dtype=np.float32)[:, None])
    # Lo que siga faltando (p. ej. la segunda mano en señas de una mano) -> 0;
    # las columnas de 'detección' le indican al modelo que esa mano no estaba.
    return np.nan_to_num(np.concatenate(cols, 1).astype(np.float32), nan=0.0)


def nombres_features():
    """Nombres de las columnas de video_features (para importancias)."""
    base = ([f'izq_forma_{i}_{e}' for i in range(21) for e in 'xyz'] + [f'izq_pos_{e}' for e in 'xyz']
            + [f'der_forma_{i}_{e}' for i in range(21) for e in 'xyz'] + [f'der_pos_{e}' for e in 'xyz']
            + [f'pose_{p}_{e}' for p in POSE_PUNTOS for e in 'xyz'])
    stats = ['media', 'desv', 'min', 'max'] + [f'seg{k + 1}' for k in range(N_SEGMENTOS)] + ['vel']
    return [f'{s}:{b}' for s in stats for b in base] + ['det_izq', 'det_der', 'largo']


def preparar(X):
    """Pipeline completo: (N, 30, 225) crudo -> (N, D) características para el modelo."""
    Xc, largo = limpiar(np.asarray(X, dtype=np.float32))
    return video_features(Xc, largo)
