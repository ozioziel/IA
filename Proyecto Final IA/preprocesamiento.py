"""Preprocesamiento del detector de señas dinámicas (ASL Citizen, 20 palabras).

Este archivo lo usan el notebook del proyecto final y, después, el programa de la cámara.
Así la cámara aplica exactamente la misma limpieza y las mismas características que el entrenamiento.

Entrada: secuencias de landmarks de MediaPipe Holistic con forma (N, 30, 225):
    columnas   0-62  mano izquierda (21 puntos x, y, z)
    columnas  63-125 mano derecha  (21 puntos x, y, z)
    columnas 126-224 pose corporal (33 puntos x, y, z)
x, y están normalizadas al ancho y alto de la imagen; NaN = punto no detectado.
"""
import warnings

import numpy as np

VERSION = "2.0"

# ---------------------------------------------------------------- 1. configuración
T_ORIGINAL = 30          # fotogramas por video en el dataset
T_RECORTE = 16           # fotogramas tras recortar el tramo con actividad
MARGEN_RECORTE = 2       # fotogramas que se conservan antes y después de la actividad
MAX_HUECO = 3            # huecos internos más largos que esto NO se interpolan
ASPECTO = 4 / 3          # relación ancho/alto de los videos (640x480)

# índices de la mano (MediaPipe)
MUNECA = 0
PUNTAS = [4, 8, 12, 16, 20]                 # pulgar, índice, medio, anular, meñique
NUDILLOS = [2, 5, 9, 13, 17]                # base de cada dedo (MCP)
DEDOS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]

# índices de la pose (MediaPipe)
NARIZ, BOCA_IZQ, BOCA_DER = 0, 9, 10
HOMBRO_IZQ, HOMBRO_DER = 11, 12
CODO_IZQ, CODO_DER = 13, 14
MUNECA_IZQ, MUNECA_DER = 15, 16
PARES_POSE = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
              (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


# ---------------------------------------------------------------- 2. utilidades
def separar(X):
    """(N, T, 225) -> mano izquierda (N,T,21,3), mano derecha (N,T,21,3), pose (N,T,33,3)."""
    X = np.asarray(X, dtype=np.float32)
    N, T, _ = X.shape
    return (X[:, :, 0:63].reshape(N, T, 21, 3).copy(),
            X[:, :, 63:126].reshape(N, T, 21, 3).copy(),
            X[:, :, 126:225].reshape(N, T, 33, 3).copy())


def unir(izq, der, pose):
    N, T = izq.shape[:2]
    return np.concatenate([izq.reshape(N, T, 63), der.reshape(N, T, 63), pose.reshape(N, T, 99)], axis=-1)


def presencia_manos(X):
    """Máscaras (N, T): mano izquierda detectada, mano derecha detectada."""
    X = np.asarray(X)
    return ~np.isnan(X[:, :, 0]), ~np.isnan(X[:, :, 63])


def _sin_avisos():
    w = warnings.catch_warnings()
    w.__enter__()
    warnings.simplefilter("ignore", RuntimeWarning)
    return w


# ---------------------------------------------------------------- 3. limpieza
def mano_dominante_izquierda(X):
    """True si en el video la mano que más trabaja es la izquierda (más fotogramas detectada; empate: más movimiento)."""
    izq, der = presencia_manos(X)
    n_izq, n_der = izq.sum(1), der.sum(1)
    w = _sin_avisos()
    mov_izq = np.nan_to_num(np.nanmean(np.abs(np.diff(X[:, :, 0:2], axis=1)).sum(-1), 1))
    mov_der = np.nan_to_num(np.nanmean(np.abs(np.diff(X[:, :, 63:65], axis=1)).sum(-1), 1))
    w.__exit__(None, None, None)
    return (n_izq > n_der) | ((n_izq == n_der) & (mov_izq > mov_der))


def espejar(X, cuales):
    """Refleja horizontalmente los videos indicados: x -> 1 - x, y la mano izquierda pasa a ser la derecha.

    Se usa para que la mano dominante quede siempre en la misma posición (personas zurdas),
    no como aumento de datos.
    """
    izq, der, pose = separar(X)
    m = np.asarray(cuales, dtype=bool)
    for parte in (izq, der, pose):
        parte[m, ..., 0] = 1 - parte[m, ..., 0]
    izq[m], der[m] = der[m].copy(), izq[m].copy()
    for a, b in PARES_POSE:
        copia = pose[m, :, a].copy()
        pose[m, :, a] = pose[m, :, b]
        pose[m, :, b] = copia
    return unir(izq, der, pose)


def interpolar_huecos(serie, max_hueco=MAX_HUECO):
    """Interpola solo huecos internos cortos (<= max_hueco fotogramas) de una serie (T, columnas).

    Los huecos largos y los extremos se dejan como NaN: no se inventan manos ausentes.
    """
    serie = serie.copy()
    presente = ~np.isnan(serie[:, 0])
    idx = np.where(presente)[0]
    if len(idx) < 2:
        return serie
    for a, b in zip(idx[:-1], idx[1:]):
        hueco = b - a - 1
        if 0 < hueco <= max_hueco:
            pesos = np.arange(1, hueco + 1) / (hueco + 1)
            serie[a + 1:b] = serie[a] + pesos[:, None] * (serie[b] - serie[a])
    return serie


def tramo_activo(X, margen=MARGEN_RECORTE):
    """Inicio y fin (incluido) del tramo donde aparece alguna mano, con un margen para no perder la preparación."""
    izq, der = presencia_manos(X)
    hay = izq | der
    T = X.shape[1]
    inicio = np.zeros(len(X), dtype=int)
    fin = np.full(len(X), T - 1, dtype=int)
    for i, fila in enumerate(hay):
        idx = np.where(fila)[0]
        if len(idx):
            inicio[i], fin[i] = max(idx[0] - margen, 0), min(idx[-1] + margen, T - 1)
    return inicio, fin


def _remuestrear(tramo, T_out):
    """Lleva una serie (t, columnas) a T_out fotogramas. Si un vecino es NaN, el resultado queda NaN."""
    origen = np.linspace(0, len(tramo) - 1, T_out)
    bajo = np.floor(origen).astype(int)
    alto = np.minimum(bajo + 1, len(tramo) - 1)
    peso = (origen - bajo)[:, None]
    resultado = tramo[bajo] * (1 - peso) + tramo[alto] * peso
    exacto = peso[:, 0] < 1e-6                     # cuando cae justo en un fotograma, se copia tal cual
    resultado[exacto] = tramo[bajo[exacto]]
    return resultado


def limpiar(X, recortar=True, canonizar_mano=True, T_out=T_RECORTE, margen=MARGEN_RECORTE, max_hueco=MAX_HUECO):
    """Limpieza completa de un lote de secuencias.

    1. Mano dominante a la derecha (opcional).
    2. Interpolación de huecos internos cortos de cada mano.
    3. Recorte al tramo con actividad y remuestreo a T_out fotogramas (opcional).
    Devuelve (X_limpio, info) donde info tiene la fracción del video ocupada por la seña.
    """
    X = np.asarray(X, dtype=np.float32)
    if canonizar_mano:
        X = espejar(X, mano_dominante_izquierda(X))
    inicio, fin = tramo_activo(X, margen) if recortar else (np.zeros(len(X), int), np.full(len(X), X.shape[1] - 1))
    T_final = T_out if recortar else X.shape[1]
    salida = np.full((len(X), T_final, X.shape[2]), np.nan, dtype=np.float32)
    for i in range(len(X)):
        tramo = X[i, inicio[i]:fin[i] + 1].copy()
        for bloque in (slice(0, 63), slice(63, 126), slice(126, 225)):
            tramo[:, bloque] = interpolar_huecos(tramo[:, bloque], max_hueco)
        salida[i] = _remuestrear(tramo, T_final) if recortar else tramo
    info = {"fraccion_activa": ((fin - inicio + 1) / X.shape[1]).astype(np.float32),
            "inicio": inicio, "fin": fin}
    return salida, info


# ---------------------------------------------------------------- 4. características por fotograma
def _norma(v):
    return np.linalg.norm(v, axis=-1)


def _unitario(v):
    n = _norma(v)[..., None]
    return v / np.where(n > 1e-6, n, np.nan)


def _angulo(a, b, c):
    """Ángulo (radianes) en el punto b formado por a-b-c."""
    u, v = _unitario(a - b), _unitario(c - b)
    return np.arccos(np.clip(np.sum(u * v, axis=-1), -1, 1))


def referencias_cuerpo(pose):
    """Centro y ancho de hombros por fotograma; sirven para normalizar posiciones y distancias."""
    centro = (pose[:, :, HOMBRO_IZQ] + pose[:, :, HOMBRO_DER]) / 2
    ancho = _norma(pose[:, :, HOMBRO_IZQ, :2] - pose[:, :, HOMBRO_DER, :2])
    ancho = np.where(ancho > 1e-6, ancho, np.nan)
    return centro, ancho


def _corregir_aspecto(P):
    """Pasa x a la misma escala que y (los videos son 4:3) para que ángulos y distancias sean reales."""
    P = P.copy()
    P[..., 0] = P[..., 0] * ASPECTO
    return P


def caracteristicas_mano(mano, pose, lado):
    """Características de una mano en cada fotograma. lado = 'izq' o 'der'. Devuelve (N, T, k) y nombres."""
    mano, pose = _corregir_aspecto(mano), _corregir_aspecto(pose)
    centro, ancho = referencias_cuerpo(pose)
    muneca = mano[:, :, MUNECA]
    tam_mano = _norma(mano[:, :, 9] - muneca)                     # muñeca -> nudillo del dedo medio
    tam_mano = np.where(tam_mano > 1e-6, tam_mano, np.nan)[..., None]

    columnas, nombres = [], []
    # forma: puntos respecto a la muñeca, divididos por el tamaño de la mano
    forma = (mano - muneca[:, :, None]) / tam_mano[..., None]
    columnas.append(forma[:, :, 1:].reshape(*forma.shape[:2], -1))
    nombres += [f"{lado}_forma_p{p}_{e}" for p in range(1, 21) for e in "xyz"]
    # distancias entre puntas de dedos y apertura
    pares = [(4, 8), (4, 12), (8, 12), (12, 16), (16, 20), (4, 20)]
    for a, b in pares:
        columnas.append((_norma(mano[:, :, a] - mano[:, :, b]) / tam_mano[..., 0])[..., None])
        nombres.append(f"{lado}_dist_punta{a}_punta{b}")
    for p in PUNTAS:
        columnas.append((_norma(mano[:, :, p] - muneca) / tam_mano[..., 0])[..., None])
        nombres.append(f"{lado}_apertura_punta{p}")
    # flexión de los dedos: ángulos en cada articulación
    for d, (a, b, c, e) in enumerate(DEDOS):
        for (p0, p1, p2), art in (((MUNECA, a, b), "base"), ((a, b, c), "medio"), ((b, c, e), "punta")):
            columnas.append(_angulo(mano[:, :, p0], mano[:, :, p1], mano[:, :, p2])[..., None])
            nombres.append(f"{lado}_angulo_dedo{d + 1}_{art}")
    # orientación de la palma (normal) y dirección de la mano
    normal = _unitario(np.cross(mano[:, :, 5] - muneca, mano[:, :, 17] - muneca))
    direccion = _unitario(mano[:, :, 9] - muneca)
    columnas += [normal, direccion]
    nombres += [f"{lado}_palma_normal_{e}" for e in "xyz"] + [f"{lado}_direccion_{e}" for e in "xyz"]
    # posición respecto al cuerpo (centro de hombros, en anchos de hombro)
    columnas.append((muneca - centro) / ancho[..., None])
    nombres += [f"{lado}_pos_cuerpo_{e}" for e in "xyz"]
    boca = (pose[:, :, BOCA_IZQ] + pose[:, :, BOCA_DER]) / 2
    referencias = {"nariz": pose[:, :, NARIZ], "boca": boca,
                   "hombro_izq": pose[:, :, HOMBRO_IZQ], "hombro_der": pose[:, :, HOMBRO_DER], "pecho": centro}
    for nombre, punto in referencias.items():
        columnas.append((_norma(muneca[..., :2] - punto[..., :2]) / ancho)[..., None])
        nombres.append(f"{lado}_dist_{nombre}")
    return np.concatenate(columnas, axis=-1).astype(np.float32), nombres


def caracteristicas_frame(X):
    """Todas las características por fotograma: ambas manos, relación entre manos y brazos. (N, T, k)."""
    izq, der, pose = separar(X)
    f_izq, n_izq = caracteristicas_mano(izq, pose, "izq")
    f_der, n_der = caracteristicas_mano(der, pose, "der")
    pose_c, izq_c, der_c = _corregir_aspecto(pose), _corregir_aspecto(izq), _corregir_aspecto(der)
    centro, ancho = referencias_cuerpo(pose_c)
    entre = (der_c[:, :, MUNECA] - izq_c[:, :, MUNECA]) / ancho[..., None]
    sep = (_norma(der_c[:, :, MUNECA, :2] - izq_c[:, :, MUNECA, :2]) / ancho)[..., None]
    brazos = (pose_c[:, :, [CODO_IZQ, CODO_DER, MUNECA_IZQ, MUNECA_DER]] - centro[:, :, None]) / ancho[..., None, None]
    nombres = (n_izq + n_der + [f"entre_manos_{e}" for e in "xyz"] + ["separacion_manos"]
               + [f"brazo_{p}_{e}" for p in ("codo_izq", "codo_der", "muneca_izq", "muneca_der") for e in "xyz"])
    F = np.concatenate([f_izq, f_der, entre, sep, brazos.reshape(*brazos.shape[:2], -1)], axis=-1)
    return F, nombres


# ---------------------------------------------------------------- 5. características por video
def _primero_ultimo(F):
    """Primer y último valor no-NaN de cada columna a lo largo del tiempo."""
    valido = ~np.isnan(F)
    T = F.shape[1]
    i_primero = np.argmax(valido, axis=1)
    i_ultimo = T - 1 - np.argmax(valido[:, ::-1], axis=1)
    primero = np.take_along_axis(F, i_primero[:, None], 1)[:, 0]
    ultimo = np.take_along_axis(F, i_ultimo[:, None], 1)[:, 0]
    return primero, ultimo


def caracteristicas_video(X_limpio, fraccion_activa=None, n_segmentos=3):
    """Resume cada secuencia limpia en un vector fijo. Devuelve (N, D) y la lista de nombres."""
    F, nombres_f = caracteristicas_frame(X_limpio)
    w = _sin_avisos()
    bloques, nombres = [], []

    def agregar(valores, sufijo, cols=None):
        bloques.append(valores)
        nombres.extend(f"{n}__{sufijo}" for n in (cols if cols is not None else nombres_f))

    agregar(np.nanmean(F, 1), "media")
    agregar(np.nanstd(F, 1), "desv")
    agregar(np.nanmin(F, 1), "min")
    agregar(np.nanmax(F, 1), "max")
    for k, seg in enumerate(np.array_split(np.arange(F.shape[1]), n_segmentos)):
        agregar(np.nanmean(F[:, seg], 1), f"segmento{k + 1}")

    # movimiento: solo con posiciones y orientaciones (no con la forma completa)
    claves = ("_pos_cuerpo_", "_dist_", "_palma_normal_", "_direccion_", "entre_manos", "separacion", "brazo_")
    cols_mov = [i for i, n in enumerate(nombres_f) if any(c in n for c in claves) and "punta" not in n]
    nombres_mov = [nombres_f[i] for i in cols_mov]
    M = F[:, :, cols_mov]
    velocidad = np.diff(M, axis=1)
    aceleracion = np.diff(M, n=2, axis=1)
    inicio, final = _primero_ultimo(M)
    agregar(inicio, "inicio", nombres_mov)
    agregar(final, "final", nombres_mov)
    agregar(final - inicio, "desplazamiento", nombres_mov)
    agregar(np.nanmean(np.abs(velocidad), 1), "velocidad_media", nombres_mov)
    agregar(np.nanmax(np.abs(velocidad), 1), "velocidad_max", nombres_mov)
    agregar(np.nanmean(np.abs(aceleracion), 1), "aceleracion_media", nombres_mov)

    # trayectoria de cada muñeca: distancia recorrida y dirección neta del movimiento
    for lado in ("izq", "der"):
        idx = [nombres_f.index(f"{lado}_pos_cuerpo_{e}") for e in "xy"]
        P = F[:, :, idx]
        recorrido = np.nansum(_norma(np.diff(P, axis=1)), axis=1)
        ini, fin = _primero_ultimo(P)
        neto = fin - ini
        direccion = neto / np.where(_norma(neto) > 1e-6, _norma(neto), np.nan)[:, None]
        giro_palma = np.nansum(np.arccos(np.clip(np.sum(
            F[:, 1:, [nombres_f.index(f"{lado}_palma_normal_{e}") for e in "xyz"]] *
            F[:, :-1, [nombres_f.index(f"{lado}_palma_normal_{e}") for e in "xyz"]], -1), -1, 1)), 1)
        bloques.append(np.stack([recorrido, direccion[:, 0], direccion[:, 1], giro_palma], 1))
        nombres += [f"{lado}_recorrido", f"{lado}_direccion_neta_x", f"{lado}_direccion_neta_y", f"{lado}_giro_palma"]

    # detección: qué tanto aparece cada mano (no se inventan manos ausentes)
    izq, der = presencia_manos(X_limpio)
    bloques.append(np.stack([izq.mean(1), der.mean(1), (izq & der).mean(1)], 1))
    nombres += ["deteccion_izq", "deteccion_der", "deteccion_ambas"]
    if fraccion_activa is not None:
        bloques.append(np.asarray(fraccion_activa, dtype=np.float32)[:, None])
        nombres.append("fraccion_activa")
    w.__exit__(None, None, None)
    V = np.concatenate(bloques, axis=1).astype(np.float32)
    # lo que falta (mano no usada en la seña) queda en 0; las columnas de detección indican su ausencia
    return np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0), nombres


# ---------------------------------------------------------------- 6. variantes de características (para comparar)
def caracteristicas_crudas(X):
    """Línea base: estadísticas de las coordenadas originales, sin normalizar ni recortar."""
    w = _sin_avisos()
    X = np.asarray(X, dtype=np.float32)
    V = np.concatenate([np.nanmean(X, 1), np.nanstd(X, 1)], axis=1)
    w.__exit__(None, None, None)
    return np.nan_to_num(V, nan=0.0)


def caracteristicas_normalizadas_simples(X):
    """Versión anterior del proyecto: forma relativa a la muñeca + posición respecto a hombros, sin recorte."""
    izq, der, pose = separar(X)
    centro, ancho = referencias_cuerpo(pose)
    partes = []
    for mano in (izq, der):
        muneca = mano[:, :, 0]
        tam = _norma(mano[:, :, 9, :2] - muneca[:, :, :2])
        tam = np.where(tam > 1e-6, tam, np.nan)[..., None, None]
        partes += [((mano - muneca[:, :, None]) / tam).reshape(*mano.shape[:2], 63), (muneca - centro) / ancho[..., None]]
    F = np.concatenate(partes, -1)
    w = _sin_avisos()
    V = np.concatenate([np.nanmean(F, 1), np.nanstd(F, 1), np.nanmin(F, 1), np.nanmax(F, 1)], 1)
    w.__exit__(None, None, None)
    return np.nan_to_num(V, nan=0.0)


# ---------------------------------------------------------------- 7. pipeline completo
CONFIG_POR_DEFECTO = {"recortar": True, "canonizar_mano": True, "T_out": T_RECORTE,
                      "margen": MARGEN_RECORTE, "max_hueco": MAX_HUECO}


def preparar(X, config=None):
    """Secuencias crudas (N, 30, 225) -> matriz de características (N, D). Es lo que recibe el modelo."""
    cfg = {**CONFIG_POR_DEFECTO, **(config or {})}
    X_limpio, info = limpiar(X, **cfg)
    V, _ = caracteristicas_video(X_limpio, info["fraccion_activa"] if cfg["recortar"] else None)
    return V


def nombres_caracteristicas(config=None):
    cfg = {**CONFIG_POR_DEFECTO, **(config or {})}
    X = np.random.default_rng(0).random((1, T_ORIGINAL, 225)).astype(np.float32)
    X_limpio, info = limpiar(X, **cfg)
    return caracteristicas_video(X_limpio, info["fraccion_activa"] if cfg["recortar"] else None)[1]


# ---------------------------------------------------------------- 8. aumento de datos (solo entrenamiento)
def aumentar_secuencia(x, rng, rotacion_max=10, escala=(0.9, 1.1), traslacion=0.04, ruido=0.004,
                       velocidad=(0.85, 1.15), prob_perdida=0.3):
    """Genera una variante de una secuencia (30, 225) sin cambiar el significado de la seña.

    - rotación pequeña y cambio de escala alrededor del centro de los hombros
    - traslación de toda la persona (todos los puntos juntos)
    - ruido pequeño en los puntos detectados
    - cambio moderado de velocidad (remuestreo temporal)
    - pérdida de 1-2 fotogramas de una mano (simula fallos de detección)
    No se intercambian manos ni se espeja la imagen.
    """
    x = x.copy().reshape(len(x), 75, 3)
    pose = x[:, 25:]
    centro = np.nanmean((pose[:, HOMBRO_IZQ, :2] + pose[:, HOMBRO_DER, :2]) / 2, axis=0)
    if np.isnan(centro).any():
        centro = np.array([0.5, 0.5])
    ang = np.deg2rad(rng.uniform(-rotacion_max, rotacion_max))
    s = rng.uniform(*escala)
    xy = x[..., :2] - centro
    xy[..., 0] *= ASPECTO                              # rotar en coordenadas reales (4:3)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    xy = (xy @ rot.T) * s
    xy[..., 0] /= ASPECTO
    x[..., :2] = xy + centro + rng.uniform(-traslacion, traslacion, size=2)
    x[..., 2] *= s
    x += rng.normal(0, ruido, size=x.shape).astype(np.float32)   # NaN + ruido sigue siendo NaN
    # velocidad: se toma un tramo más corto o más largo del tiempo y se vuelve a 30 fotogramas
    T = len(x)
    factor = rng.uniform(*velocidad)
    largo = min(T, max(int(round(T / factor)), 10))
    inicio = rng.integers(0, T - largo + 1)
    origen = np.linspace(inicio, inicio + largo - 1, T) if factor >= 1 else np.clip(
        np.linspace(-(T / factor - T) / 2, T - 1 + (T / factor - T) / 2, T), 0, T - 1)
    x = x[np.rint(origen).astype(int)]
    # pérdida de detección en uno o dos fotogramas de una mano
    if rng.random() < prob_perdida:
        mano = rng.integers(0, 2)
        presentes = np.where(~np.isnan(x[:, mano * 21, 0]))[0]
        if len(presentes) > 4:
            for f in rng.choice(presentes, size=rng.integers(1, 3), replace=False):
                x[f, mano * 21:(mano + 1) * 21] = np.nan
    return x.reshape(T, 225).astype(np.float32)


def aumentar(X, y, grupos, n_variantes=4, semilla=0, **kwargs):
    """Devuelve originales + n_variantes por muestra. Las variantes conservan etiqueta, grupo y el índice del original."""
    rng = np.random.default_rng(semilla)
    X_aum, y_aum, g_aum, origen = [X], [y], [grupos], [np.arange(len(X))]
    for _ in range(n_variantes):
        X_aum.append(np.stack([aumentar_secuencia(x, rng, **kwargs) for x in X]))
        y_aum.append(y)
        g_aum.append(grupos)
        origen.append(np.arange(len(X)))
    es_sintetica = np.concatenate([np.zeros(len(X), bool)] + [np.ones(len(X), bool)] * n_variantes)
    return np.concatenate(X_aum), np.concatenate(y_aum), np.concatenate(g_aum), np.concatenate(origen), es_sintetica


# ---------------------------------------------------------------- 9. red neuronal sigmoide (implementada a mano)
from sklearn.base import BaseEstimator, ClassifierMixin


class RedNeuronalSigmoide(ClassifierMixin, BaseEstimator):
    """Perceptrón multicapa con capas ocultas sigmoides y salida Softmax, entrenado con backpropagation.

    Es la misma idea vista en clase: forward propagation, error (entropía cruzada),
    backpropagation y actualización de pesos con la tasa de aprendizaje. Usa mini-lotes,
    momentum y regularización L2 para controlar el sobreajuste. Hereda de BaseEstimator
    para poder usarla en Pipeline, GridSearchCV y guardarla con joblib.
    """

    def __init__(self, capas_ocultas=(128,), tasa_aprendizaje=0.05, epocas=300, tam_lote=64,
                 momentum=0.9, l2=1e-4, activacion="sigmoide", paciencia=30, fraccion_validacion=0.0,
                 semilla=0):
        self.capas_ocultas = capas_ocultas
        self.tasa_aprendizaje = tasa_aprendizaje
        self.epocas = epocas
        self.tam_lote = tam_lote
        self.momentum = momentum
        self.l2 = l2
        self.activacion = activacion
        self.paciencia = paciencia
        self.fraccion_validacion = fraccion_validacion
        self.semilla = semilla

    # --- funciones de activación
    def _act(self, z):
        if self.activacion == "relu":
            return np.maximum(z, 0)
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def _derivada(self, a):
        if self.activacion == "relu":
            return (a > 0).astype(a.dtype)
        return a * (1 - a)                                  # derivada de la sigmoide

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _forward(self, X):
        activaciones = [X]
        for W, b in zip(self.pesos_[:-1], self.bias_[:-1]):
            activaciones.append(self._act(activaciones[-1] @ W + b))
        activaciones.append(self._softmax(activaciones[-1] @ self.pesos_[-1] + self.bias_[-1]))
        return activaciones

    def _perdida(self, P, Y):
        return float(-np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)))

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.semilla)
        X = np.asarray(X, dtype=np.float64)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if X_val is None and self.fraccion_validacion > 0:
            perm = rng.permutation(len(X))
            n_val = int(len(X) * self.fraccion_validacion)
            val, ent = perm[:n_val], perm[n_val:]
            X_val, y_val, X, y_idx = X[val], self.classes_[y_idx[val]], X[ent], y_idx[ent]
        Y = np.eye(len(self.classes_))[y_idx]
        tamanos = [X.shape[1], *self.capas_ocultas, len(self.classes_)]
        # inicialización de pesos (Xavier para sigmoide, He para ReLU)
        self.pesos_, self.bias_ = [], []
        for n_in, n_out in zip(tamanos[:-1], tamanos[1:]):
            escala = np.sqrt((2.0 if self.activacion == "relu" else 1.0) / n_in)
            self.pesos_.append(rng.normal(0, escala, (n_in, n_out)))
            self.bias_.append(np.zeros(n_out))
        vel_W = [np.zeros_like(W) for W in self.pesos_]
        vel_b = [np.zeros_like(b) for b in self.bias_]
        self.historial_ = {"perdida_entrenamiento": [], "perdida_validacion": [],
                           "accuracy_entrenamiento": [], "accuracy_validacion": []}
        mejor, sin_mejora, mejores = np.inf, 0, None
        for epoca in range(self.epocas):
            orden = rng.permutation(len(X))
            for inicio in range(0, len(X), self.tam_lote):
                lote = orden[inicio:inicio + self.tam_lote]
                acts = self._forward(X[lote])
                delta = (acts[-1] - Y[lote]) / len(lote)            # error en la salida (softmax + entropía)
                for capa in range(len(self.pesos_) - 1, -1, -1):     # backpropagation
                    grad_W = acts[capa].T @ delta
                    grad_W += self.l2 * self.pesos_[capa]
                    grad_b = delta.sum(axis=0)
                    if capa > 0:
                        delta = (delta @ self.pesos_[capa].T) * self._derivada(acts[capa])
                    # actualización de pesos con momentum: v = momentum*v - tasa*gradiente ; W = W + v
                    vel_W[capa] *= self.momentum
                    vel_W[capa] -= self.tasa_aprendizaje * grad_W
                    vel_b[capa] = self.momentum * vel_b[capa] - self.tasa_aprendizaje * grad_b
                    self.pesos_[capa] += vel_W[capa]
                    self.bias_[capa] += vel_b[capa]
            P = self._forward(X)[-1]
            self.historial_["perdida_entrenamiento"].append(self._perdida(P, Y))
            self.historial_["accuracy_entrenamiento"].append(float(np.mean(P.argmax(1) == y_idx)))
            if X_val is not None:
                P_val = self.predict_proba(X_val)
                Y_val = (np.asarray(y_val)[:, None] == self.classes_[None]).astype(float)
                perdida_val = self._perdida(P_val, Y_val)
                self.historial_["perdida_validacion"].append(perdida_val)
                self.historial_["accuracy_validacion"].append(float(np.mean(self.classes_[P_val.argmax(1)] == y_val)))
                if perdida_val < mejor - 1e-4:
                    mejor, sin_mejora = perdida_val, 0
                    mejores = ([W.copy() for W in self.pesos_], [b.copy() for b in self.bias_], epoca)
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.paciencia:                  # parada temprana
                        break
        if mejores is not None:
            self.pesos_, self.bias_, self.mejor_epoca_ = mejores
        return self

    def predict_proba(self, X):
        return self._forward(np.asarray(X, dtype=np.float64))[-1]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ---------------------------------------------------------------- 10. inferencia (cámara en tiempo real)
def muestrear_30(frames, T=T_ORIGINAL):
    """Toma T fotogramas equiespaciados de una grabación de cualquier largo, igual que el extractor del dataset."""
    frames = np.asarray(frames, dtype=np.float32)
    idx = np.rint(np.linspace(0, len(frames) - 1, T)).astype(int)
    return frames[idx]


def predecir_secuencia(modelo, frames, clases, config=None, umbral=0.5, min_frames_mano=8):
    """Predice una seña a partir de los fotogramas grabados (lista o array (t, 225)).

    Devuelve un diccionario con la palabra, la confianza y si la predicción se acepta.
    Rechaza cuando hay pocas manos detectadas o la confianza es menor que el umbral.
    """
    frames = np.asarray(frames, dtype=np.float32)
    izq, der = ~np.isnan(frames[:, 0]), ~np.isnan(frames[:, 63])
    n_mano = int((izq | der).sum())
    if n_mano < min_frames_mano:
        return {"palabra": None, "confianza": 0.0, "aceptada": False, "motivo": "pocas manos detectadas",
                "top3": []}
    X = muestrear_30(frames)[None]
    proba = modelo.predict_proba(preparar(X, config))[0]
    orden = np.argsort(proba)[::-1]
    top3 = [(str(clases[i]), float(proba[i])) for i in orden[:3]]
    aceptada = bool(proba[orden[0]] >= umbral)
    return {"palabra": top3[0][0] if aceptada else None, "confianza": top3[0][1], "aceptada": aceptada,
            "motivo": "ok" if aceptada else "confianza baja", "top3": top3}
