"""Prueba en vivo del modelo de 100 señas (ASL Citizen) con la cámara.

Haz una seña frente a la cámara: cuando subes las manos empieza a grabar y,
cuando las bajas, el modelo predice la seña y la muestra traducida al español
(con las 3 opciones más probables).

Uso:
    python camara_senas.py
    python camara_senas.py --modelo output/random_forest_palabras.joblib --camara 0

Teclas:
    ESPACIO  empezar / terminar una grabación a mano (además del modo automático)
    A        activar / desactivar el modo automático
    Q / ESC  salir

Requiere: opencv-python, mediapipe (con mp.solutions), numpy, scikit-learn, joblib, pillow
y el archivo senas_pipeline.py en la misma carpeta.
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import sklearn

import senas_pipeline as SP

BASE = Path(__file__).resolve().parent

TRADUCCIONES = {
    'DOG1': 'perro', 'HURDLE/TRIP1': 'tropezar', 'BITE1': 'morder', 'BREAKFAST1': 'desayuno',
    'DEMAND1': 'exigir', 'DARK1': 'oscuro', 'MECHANIC1': 'mecánico', 'PARTY1': 'fiesta',
    'DECIDE1': 'decidir', 'WHATFOR1': '¿para qué?', 'ROCKINGCHAIR1': 'mecedora', 'DEAF1': 'sordo',
    'EDIT1': 'editar', 'DEVELOP1': 'desarrollar', 'RIVER1': 'río', 'FINE1': 'bien',
    'ELEVATOR1': 'ascensor', 'BELT1': 'cinturón', 'AXE1': 'hacha', 'BACKPACK1': 'mochila',
    'SHAVE1': 'afeitarse', 'CHRISTMAS1': 'Navidad', 'BEE1': 'abeja', 'PATIENT2': 'paciente',
    'BASKETBALL1': 'baloncesto', 'NOON1': 'mediodía', 'HALLOWEEN1': 'Halloween', 'LUNCH1': 'almuerzo',
    'EAT1': 'comer', 'TWINS1': 'gemelos', 'CANCER1': 'cáncer', 'DINNER1': 'cena',
    'CONFUSED1': 'confundido', 'RAZOR2': 'navaja de afeitar', 'MEAT1': 'carne', 'SQUEEZE': 'apretar',
    'MICROSCOPE1': 'microscopio', 'DRAG1': 'arrastrar', 'THEY1': 'ellos', 'SINK': 'lavabo',
    'MOVIE1': 'película', 'FLOAT1': 'flotar', 'LOCK1': 'cerrar con llave', 'DOWNSIZE1': 'reducir',
    'GUESS1': 'adivinar', 'KNIGHT1': 'caballero', 'JEWELRY': 'joyas', 'MAPLE': 'arce',
    'FOREIGNER1': 'extranjero', 'HOSPITAL1': 'hospital', 'BANDAGE': 'venda', 'SINCE': 'desde',
    'UNDERWEAR1': 'ropa interior', 'MICROSCOPE2': 'microscopio', 'SHOCKED': 'impactado',
    'AUTISM1': 'autismo', 'SWEATPANTS': 'pantalón deportivo', 'VOICE': 'voz',
    'PULLCONVINCE': 'convencer', 'INTUITIVE': 'intuitivo', 'PRESS': 'presionar', 'BABY2': 'bebé',
    'VLOG': 'vlog', 'UNCLE': 'tío', 'VOMIT': 'vomitar', 'RABBIT2': 'conejo', 'SWEATER2': 'suéter',
    'COMB2': 'peinarse', 'CLOSE': 'cerrar', 'SPECIAL1': 'especial', 'TYPE1': 'teclear',
    'BASEBALLCAP': 'gorra', 'SCARF2': 'bufanda', 'THIRD1': 'tercero', 'SAIL2': 'navegar a vela',
    'FLIP': 'voltear', 'GRAMMAR': 'gramática', 'TICKLE': 'hacer cosquillas',
    'SCROLLDOWN': 'desplazar hacia abajo', 'TOMATO': 'tomate', 'COPY': 'copiar', 'MYSELF': 'yo mismo',
    'TEACH1': 'enseñar', 'RIGHT3': 'correcto', 'TRACTOR': 'tractor', 'RHINO2': 'rinoceronte',
    'LETTUCE1': 'lechuga', 'TAIL1': 'cola', 'GOODYGOODYSHOEOPPOSITE': 'santurrón',
    'RESEARCH1': 'investigar', 'SHARK1': 'tiburón', 'SHARPEN2': 'afilar', 'METAL': 'metal',
    'NIGHT1': 'noche', 'LICKENVELOPE2': 'lamer un sobre', 'JOKE': 'broma', 'RECENT1': 'reciente',
    'WALK-TIGHTROPE-CL': 'caminar en la cuerda floja', 'OFFEND': 'ofender',
    'CHEESEGRATER': 'rallador de queso',
}


def traducir(gloss):
    return TRADUCCIONES.get(gloss, gloss.lower())


# ---------- dibujo de texto con tildes (OpenCV no dibuja á, é, ñ, ¿) ----------
try:
    from PIL import Image, ImageDraw, ImageFont
    _FUENTES = {}

    def _fuente(tam):
        if tam not in _FUENTES:
            for nombre in ('arial.ttf', 'segoeui.ttf', 'DejaVuSans.ttf'):
                try:
                    _FUENTES[tam] = ImageFont.truetype(nombre, tam)
                    break
                except OSError:
                    continue
            else:
                _FUENTES[tam] = ImageFont.load_default()
        return _FUENTES[tam]

    def textos(img, lineas):
        """lineas: lista de (texto, (x, y), tamaño, color_bgr)."""
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for texto, (x, y), tam, (b, g, r) in lineas:
            d.text((x, y), texto, font=_fuente(tam), fill=(r, g, b), stroke_width=2, stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
except ImportError:
    import unicodedata

    def textos(img, lineas):
        for texto, (x, y), tam, color in lineas:
            plano = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode()
            cv2.putText(img, plano, (x, y + tam), cv2.FONT_HERSHEY_SIMPLEX, tam / 32, (0, 0, 0), 4)
            cv2.putText(img, plano, (x, y + tam), cv2.FONT_HERSHEY_SIMPLEX, tam / 32, color, 2)
        return img


# ---------- landmarks: mismo formato que output/landmarks_*.npz ----------
def puntos(landmarks, n):
    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    if landmarks is not None:
        for i, p in enumerate(landmarks.landmark[:n]):
            xyz[i] = (p.x, p.y, p.z)
    return xyz


def vector_frame(r):
    """Resultado de Holistic -> vector de 225 (izq 63 | der 63 | pose 99), NaN si falta."""
    return np.concatenate([puntos(r.left_hand_landmarks, 21), puntos(r.right_hand_landmarks, 21),
                           puntos(r.pose_landmarks, 33)]).reshape(-1)


def a_30_frames(frames, T=30):
    """Muestrea T frames equiespaciados de la grabación, igual que el extractor del dataset."""
    idx = np.rint(np.linspace(0, len(frames) - 1, T)).astype(int)
    return np.stack([frames[i] for i in idx])[None].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', default=str(BASE / 'output' / 'random_forest_palabras.joblib'))
    ap.add_argument('--camara', type=int, default=0)
    ap.add_argument('--min-frames', type=int, default=12, help='frames mínimos con manos para predecir')
    args = ap.parse_args()

    paquete = joblib.load(args.modelo)
    modelo, encoder = paquete['modelo'], paquete['encoder']
    T = paquete.get('T', 30)
    if paquete.get('sklearn_version') not in (None, sklearn.__version__):
        print(f"Aviso: modelo entrenado con scikit-learn {paquete['sklearn_version']}, "
              f"tienes {sklearn.__version__}. Si falla al cargar, instala esa versión.")
    if paquete.get('pipeline_version') not in (None, SP.VERSION):
        print(f"Aviso: el modelo usa senas_pipeline v{paquete['pipeline_version']} y tienes v{SP.VERSION}.")
    print(f"Modelo cargado: {len(encoder.classes_)} señas. Resultados en test: {paquete.get('resultados', {}).get('test')}")

    cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        raise SystemExit(f'No se pudo abrir la cámara {args.camara}')

    previo = deque(maxlen=8)          # frames justo antes de subir las manos
    grabando, manual, auto, parar = False, False, True, False
    buffer, sin_manos = [], 0
    resultado, t_resultado = None, 0.0
    t_prev = time.time()

    dibujo = mp.solutions.drawing_utils
    H = mp.solutions.holistic
    with H.Holistic(static_image_mode=False, model_complexity=0, smooth_landmarks=True,
                    enable_segmentation=False, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Se procesa el frame SIN espejar (como los videos del dataset); solo la vista se espeja.
            r = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            v = vector_frame(r)
            hay_manos = r.left_hand_landmarks is not None or r.right_hand_landmarks is not None

            if grabando:
                buffer.append(v)
                sin_manos = 0 if hay_manos else sin_manos + 1
                fin_auto = auto and not manual and sin_manos >= 6
                if parar or fin_auto or len(buffer) > 300:
                    grabando, parar = False, False
                    frames_con_mano = sum(1 for f in buffer if not (np.isnan(f[0]) and np.isnan(f[63])))
                    if frames_con_mano >= args.min_frames:
                        X = a_30_frames(buffer, T)
                        proba = modelo.predict_proba(SP.preparar(X))[0]
                        top = np.argsort(proba)[::-1][:3]
                        resultado = [(encoder.classes_[modelo.classes_[i]], proba[i]) for i in top]
                        t_resultado = time.time()
                        print(' | '.join(f'{traducir(g)} ({g}) {p:.0%}' for g, p in resultado))
                    else:
                        print(f'Grabación muy corta ({frames_con_mano} frames con manos), se descarta.')
                    buffer = []
            elif auto and hay_manos:
                grabando, manual, sin_manos = True, False, 0
                buffer = list(previo) + [v]
            previo.append(v)

            # ---------- vista ----------
            for lm, con in ((r.left_hand_landmarks, H.HAND_CONNECTIONS),
                            (r.right_hand_landmarks, H.HAND_CONNECTIONS),
                            (r.pose_landmarks, H.POSE_CONNECTIONS)):
                if lm is not None:
                    dibujo.draw_landmarks(frame, lm, con)
            vista = cv2.flip(frame, 1)
            h, w = vista.shape[:2]
            ahora = time.time()
            fps, t_prev = 1 / max(ahora - t_prev, 1e-6), ahora

            lineas = [(f"{'● GRABANDO' if grabando else 'Esperando seña'}   "
                       f"auto: {'sí' if auto else 'no'}   {fps:.0f} fps", (10, 8), 20,
                       (0, 0, 255) if grabando else (200, 200, 200)),
                      ('ESPACIO grabar/parar · A auto · Q salir', (10, h - 30), 18, (200, 200, 200))]
            if resultado and ahora - t_resultado < 8:
                g, p = resultado[0]
                lineas.append((f'{traducir(g)}  {p:.0%}', (10, 40), 42, (80, 255, 80)))
                for k, (g2, p2) in enumerate(resultado[1:], 1):
                    lineas.append((f'{k + 1}. {traducir(g2)} ({g2}) {p2:.0%}', (10, 90 + 26 * k), 20, (230, 230, 230)))
                lineas.append((f'ASL: {g}', (10, 90), 20, (230, 230, 230)))
            vista = textos(vista, lineas)
            cv2.imshow('Señas ASL -> español', vista)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord('q'), 27):
                break
            if tecla == ord('a'):
                auto = not auto
            if tecla == ord(' '):
                if grabando:
                    parar = True              # cierra la grabación en el siguiente frame
                else:
                    grabando, manual, sin_manos, buffer = True, True, 0, list(previo)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
