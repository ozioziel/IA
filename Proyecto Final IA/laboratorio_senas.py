"""Laboratorio de señas: prueba en la PC el modelo final de 20 señas (ASL Citizen) y mira todo lo que hace.

Uso:
    python laboratorio_senas.py
    python laboratorio_senas.py --camara 1             otra cámara
    python laboratorio_senas.py --video grabacion.mp4  un video en lugar de la cámara

Pestañas:
    Cámara    haz una seña y baja las manos: muestra la palabra, las 20 probabilidades y el historial.
              Si eliges antes "Voy a hacer", cuenta tus aciertos.
    Comparar  muestra cómo hace la seña una persona del dataset, al lado de tu última seña.
    Modelo    aciertos por palabra en los videos de prueba.

Los intentos se guardan en laboratorio/ (intentos.csv y un .npz con los puntos de cada seña, sin imágenes).
"""
import argparse
import csv
import io
import json
import queue
import threading
import time
import tkinter as tk
import zipfile
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import ttk

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk

import preprocesamiento as pp

BASE = Path(__file__).resolve().parent
SALIDA = BASE / 'laboratorio'
PRUEBA = BASE / 'output_cotidiano_20' / 'landmarks_test.npz'
FONDO, PANEL, TEXTO, SUAVE = '#15181c', '#20252b', '#f2f0ea', '#9aa3ad'
VERDE, AMARILLO, ROJO, AZUL = '#6fd08c', '#f5c542', '#ef6b5b', '#6aa9e9'
ANCHO, ALTO = 560, 420                 # tamaño de la imagen en la ventana
MIN_FOTOGRAMAS_MANO = 4
AUDIOS = {'HELLO': 'hola', 'ENGINEER': 'ingeniero_o_ingeniera', 'THANKYOU': 'gracias', 'PLEASE': 'por_favor',
          'SORRY': 'perdon', 'BYE': 'adios', 'GOOD': 'bien', 'MORNING': 'manana', 'AFTERNOON': 'tarde',
          'NIGHT1': 'noche', 'HOW1': 'como', 'YOU': 'tu', 'ME': 'yo', 'YES': 'si', 'NO': 'no',
          'STUDENT': 'estudiante', 'UNIVERSITY': 'universidad', 'UNDERSTAND': 'entender', 'HELP': 'ayuda',
          'NEED': 'necesitar'}
MANO = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
CUERPO = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (9, 10),
          (0, 2), (0, 5), (2, 7), (5, 8)]


# ---------- modelo ----------
class Modelo:
    def __init__(self, ruta):
        with zipfile.ZipFile(ruta) as z:
            self.modelo = joblib.load(io.BytesIO(z.read('modelo_final.joblib')))
            self.clases = [str(c) for c in joblib.load(io.BytesIO(z.read('label_encoder.joblib'))).classes_]
            self.umbral = json.loads(z.read('config_modelo.json').decode('utf-8'))['umbral_confianza']
            self.es = json.loads(z.read('traducciones.json').decode('utf-8'))
        self.filtro, carpeta = None, BASE / 'app_android' / 'modelo'
        if (carpeta / 'filtro_desconocidas.joblib').exists():
            self.filtro = joblib.load(carpeta / 'filtro_desconocidas.joblib')
            texto = (carpeta / 'filtro_desconocidas.json').read_text(encoding='utf-8')
            self.umbral_filtro = json.loads(texto)['umbral']

    def predecir(self, secuencia):
        """secuencia: (t, 225). Devuelve todo lo que el laboratorio muestra."""
        X = pp.muestrear_30(np.asarray(secuencia, dtype=np.float32))
        izq, der = ~np.isnan(X[:, 0]), ~np.isnan(X[:, 63])
        r = {'X': X, 'izq': izq, 'der': der, 'con_mano': int((izq | der).sum()), 'proba': None, 'desconocida': None}
        if r['con_mano'] >= MIN_FOTOGRAMAS_MANO:
            F = pp.preparar(X[None])
            r['proba'] = self.modelo.predict_proba(F)[0]
            if self.filtro is not None:
                r['desconocida'] = float(self.filtro.predict_proba(F)[0, 1])
        return r


# ---------- dónde empieza y termina cada seña ----------
class DetectorSenas:
    """Encuentra dónde empieza y termina cada seña. Misma lógica que DetectorSenas.java de la app."""
    PAUSA_FIN, DURACION_MIN, DURACION_MAX = 0.35, 0.30, 5.0
    ANTES, DESPUES = 0.45, 0.80
    LIMITE_REPOSO = 1.0        # manos más abajo que esto (en anchos de hombro) están en reposo

    def __init__(self):
        self.memoria = deque()
        self.reiniciar()

    def reiniciar(self):
        self.memoria.clear()
        self.grabando, self.esperar_descanso = False, False
        self.inicio, self.ultima_mano, self.con_mano = 0.0, -1e9, 0

    def agregar(self, t, v, aspecto):
        """Agrega un fotograma (225 valores). Devuelve 30 x 225 cuando una seña terminó; si no, None."""
        v = v.copy()
        for ini in (0, 63):
            if not np.isnan(v[ini]) and not self._en_zona(v[ini + 1], v, aspecto):
                v[ini:ini + 63] = np.nan
        v = ajustar_aspecto(v, aspecto)
        hay_mano = not (np.isnan(v[0]) and np.isnan(v[63]))
        self.memoria.append((t, v))
        while len(self.memoria) > 2 and t - self.memoria[0][0] > self.DURACION_MAX + 2.5:
            self.memoria.popleft()

        if hay_mano:
            self.ultima_mano = t
            if self.esperar_descanso:
                return None
            if not self.grabando:
                self.grabando, self.inicio, self.con_mano = True, t, 0
            self.con_mano += 1
            if t - self.inicio >= self.DURACION_MAX:
                self.esperar_descanso = True
                return self._cerrar()
            return None
        if t - self.ultima_mano < self.PAUSA_FIN:
            return None
        self.esperar_descanso = False
        return self._cerrar() if self.grabando else None

    def _en_zona(self, y_muneca, v, aspecto):
        hombro_a, hombro_b = v[159:161], v[162:164]
        if np.isnan(hombro_a[0]):
            return False
        ancho = np.hypot((hombro_a[0] - hombro_b[0]) * aspecto, hombro_a[1] - hombro_b[1])
        return ancho > 1e-3 and (y_muneca - (hombro_a[1] + hombro_b[1]) / 2) / ancho < self.LIMITE_REPOSO

    def _cerrar(self):
        self.grabando = False
        if self.con_mano < 4 or self.ultima_mano - self.inicio < self.DURACION_MIN:
            return None
        return self._muestrear(self.inicio - self.ANTES, self.ultima_mano + self.DESPUES)

    def _muestrear(self, desde, hasta):
        m, salida, i = list(self.memoria), [], 0
        for t in np.linspace(desde, hasta, pp.T_ORIGINAL):
            while i < len(m) - 2 and m[i + 1][0] <= t:
                i += 1
            (ta, a), (tb, b) = m[i], m[min(i + 1, len(m) - 1)]
            w = 0 if tb == ta else min(1, max(0, (t - ta) / (tb - ta)))
            mezcla = a * (1 - w) + b * w
            x = np.where(np.isnan(mezcla), a if w < 0.5 else b, mezcla)
            if t < ta or t > tb:       # antes o después de lo grabado no se inventan manos
                x[:126] = np.nan
            salida.append(x)
        return np.array(salida, dtype=np.float32)


def ajustar_aspecto(v, aspecto):
    """El modelo se entrenó suponiendo imágenes 4:3; x y z se llevan a esa escala."""
    v = v.copy()
    v[0::3] *= aspecto / pp.ASPECTO
    v[2::3] *= aspecto / pp.ASPECTO
    return v


def puntos(landmarks, n):
    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    if landmarks is not None:
        for i, p in enumerate(landmarks.landmark[:n]):
            xyz[i] = (p.x, p.y, p.z)
    return xyz


class HiloCamara(threading.Thread):
    """Lee la cámara y calcula los puntos con MediaPipe sin congelar la ventana."""

    def __init__(self, fuente, es_video):
        super().__init__(daemon=True)
        self.fuente, self.es_video = fuente, es_video
        self.vista, self.senas, self.error = None, queue.Queue(), None
        self.fps, self.auto, self.parar = 0.0, True, False
        self.detector, self.manual, self.pedir_manual = DetectorSenas(), None, False
        self.manos = (False, False)

    @property
    def grabando(self):
        return self.manual is not None or self.detector.grabando

    def run(self):
        try:
            self._trabajar()
        except Exception as e:                         # el error se muestra en la ventana
            self.error = f'{type(e).__name__}: {e}'

    def _trabajar(self):
        import mediapipe as mp
        cap = cv2.VideoCapture(self.fuente)
        if not self.es_video:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            self.error = 'No se pudo abrir la cámara. Cierra otros programas que la usen\no prueba con --camara 1.'
            return
        fps_video = cap.get(cv2.CAP_PROP_FPS) or 25
        dibujo, H = mp.solutions.drawing_utils, mp.solutions.holistic
        n, previo, auto_previo = 0, time.time(), True
        # misma configuración de MediaPipe con la que se extrajo el dataset
        with H.Holistic(static_image_mode=False, model_complexity=0, smooth_landmarks=True, enable_segmentation=False,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            while not self.parar:
                ok, frame = cap.read()
                if not ok:
                    self.error = 'Terminó el video.' if self.es_video else 'La cámara dejó de enviar imagen.'
                    break
                n += 1
                ahora = time.time()
                t = n / fps_video if self.es_video else ahora
                dt, previo = max(ahora - previo, 1e-3), ahora
                if n > 2:
                    self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1 / dt
                aspecto = frame.shape[1] / frame.shape[0]
                # se procesa sin espejar, como los videos del dataset; solo la vista se espeja
                r = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                v = np.concatenate([puntos(r.left_hand_landmarks, 21), puntos(r.right_hand_landmarks, 21),
                                    puntos(r.pose_landmarks, 33)]).reshape(-1)
                self.manos = (r.left_hand_landmarks is not None, r.right_hand_landmarks is not None)

                if self.pedir_manual:
                    self.pedir_manual = False
                    if self.manual is None:
                        self.manual = []
                    else:
                        if self.manual:
                            self.senas.put((np.array(self.manual), 'manual'))
                        self.manual = None
                    self.detector.reiniciar()
                if self.auto != auto_previo:
                    auto_previo = self.auto
                    self.detector.reiniciar()
                if self.manual is not None:
                    self.manual.append(ajustar_aspecto(v, aspecto))
                elif self.auto:
                    secuencia = self.detector.agregar(t, v, aspecto)
                    if secuencia is not None:
                        self.senas.put((secuencia, 'automática'))

                for p, con in ((r.pose_landmarks, H.POSE_CONNECTIONS), (r.left_hand_landmarks, H.HAND_CONNECTIONS),
                               (r.right_hand_landmarks, H.HAND_CONNECTIONS)):
                    if p is not None:
                        dibujo.draw_landmarks(frame, p, con)
                self.vista = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
        cap.release()


# ---------- ventana ----------
class Laboratorio:
    def __init__(self, raiz, args):
        self.raiz, self.m = raiz, Modelo(args.modelo)
        self.ultima, self.foto, self.intentos, self.aciertos = None, None, 0, 0
        self.por_palabra = {c: [0, 0] for c in self.m.clases}
        raiz.title('Laboratorio de señas')
        raiz.configure(bg=FONDO)
        raiz.geometry(f'{min(1240, raiz.winfo_screenwidth() - 20)}x{min(740, raiz.winfo_screenheight() - 80)}+5+5')
        self._estilo()
        self.tabs = ttk.Notebook(raiz)
        self.tabs.pack(fill='both', expand=True)
        self._pestana_camara()
        self._pestana_comparar()
        self._pestana_modelo()
        self.hilo = HiloCamara(args.video or args.camara, bool(args.video))
        self.hilo.start()
        raiz.bind('<space>', lambda e: self.grabar())
        raiz.protocol('WM_DELETE_WINDOW', self.cerrar)
        self.ciclo()
        self.animar()

    def _estilo(self):
        s = ttk.Style()
        s.theme_use('clam')
        s.configure('.', background=FONDO, foreground=TEXTO, fieldbackground=PANEL, font=('Segoe UI', 10),
                    bordercolor=PANEL, lightcolor=PANEL, darkcolor=PANEL, arrowcolor=TEXTO)
        s.configure('TNotebook.Tab', padding=(16, 6), background=PANEL)
        s.map('TNotebook.Tab', background=[('selected', FONDO)], foreground=[('selected', AMARILLO)])
        s.configure('TButton', background=PANEL, padding=6)
        s.map('TButton', background=[('active', '#313841')])
        s.map('TCheckbutton', background=[('active', FONDO)])
        s.configure('TCheckbutton', indicatorbackground=PANEL, indicatorforeground=AMARILLO)
        s.configure('Treeview', background=PANEL, rowheight=22)
        s.map('Treeview', background=[('selected', '#3a4450')])
        s.configure('Treeview.Heading', background='#2b3138', foreground=TEXTO)
        s.configure('TCombobox', background=PANEL)
        s.map('TCombobox', fieldbackground=[('readonly', PANEL)], foreground=[('readonly', TEXTO)])
        for opcion, color in (('background', PANEL), ('foreground', TEXTO)):
            self.raiz.option_add(f'*TCombobox*Listbox.{opcion}', color)

    def _texto(self, padre, texto='', tam=10, color=TEXTO, negrita=False):
        return tk.Label(padre, text=texto, bg=FONDO, fg=color, anchor='w', justify='left',
                        font=('Segoe UI', tam, 'bold' if negrita else 'normal'))

    def _tabla(self, padre, columnas, alto):
        t = ttk.Treeview(padre, columns=[c[0] for c in columnas], show='headings', height=alto, takefocus=False)
        for clave, titulo, ancho in columnas:
            t.heading(clave, text=titulo, anchor='w')
            t.column(clave, width=ancho, anchor='w')
        for nombre, color in (('bien', VERDE), ('mal', ROJO), ('duda', AMARILLO)):
            t.tag_configure(nombre, foreground=color)
        t.pack(fill='both', expand=True)
        return t

    def _nombre(self, c):
        return f'{self.m.es[c]} ({c})'

    # --- pestaña 1: cámara
    def _pestana_camara(self):
        f = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(f, text='Cámara')
        izq, der = ttk.Frame(f), ttk.Frame(f)
        izq.pack(side='left', fill='y')
        der.pack(side='left', fill='both', expand=True, padx=(14, 0))

        self.estado = self._texto(izq, 'Abriendo cámara...', 12, AMARILLO, True)
        self.estado.pack(fill='x')
        self.video = tk.Canvas(izq, width=ANCHO, height=ALTO, bg='black', highlightthickness=0)
        self.video.pack(pady=6)
        self.datos = self._texto(izq, '', 10, SUAVE)
        self.datos.pack(fill='x')

        b = ttk.Frame(izq)
        b.pack(fill='x', pady=6)
        self.boton = ttk.Button(b, text='Grabar a mano (espacio)', command=self.grabar, takefocus=False)
        self.boton.pack(side='left')
        self.auto, self.voz = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        self.usar_filtro = tk.BooleanVar(value=False)
        for texto, var in (('Automático', self.auto), ('Voz', self.voz), ('Filtro de la app', self.usar_filtro)):
            ttk.Checkbutton(b, text=texto, variable=var, command=self.cambiar_opciones,
                            takefocus=False).pack(side='left', padx=8)

        u = ttk.Frame(izq)
        u.pack(fill='x')
        self.txt_umbral = self._texto(u)
        self.txt_umbral.pack(side='left')
        self.umbral = tk.DoubleVar(value=self.m.umbral)
        ttk.Scale(u, from_=0.2, to=0.99, variable=self.umbral, command=lambda _: self.cambiar_opciones(),
                  length=260, takefocus=False).pack(side='left', padx=8)

        v = ttk.Frame(izq)
        v.pack(fill='x', pady=6)
        self._texto(v, 'Voy a hacer:').pack(side='left')
        self.esperada = ttk.Combobox(v, state='readonly', width=26, takefocus=False,
                                     values=['(sin elegir)'] + [self._nombre(c) for c in self.m.clases])
        self.esperada.current(0)
        self.esperada.pack(side='left', padx=8)
        self.txt_aciertos = self._texto(v, '', 10, SUAVE)
        self.txt_aciertos.pack(side='left')

        self.palabra = self._texto(der, 'Haz una seña', 30, TEXTO, True)
        self.palabra.pack(fill='x')
        self.motivo = self._texto(der, 'Sube las manos, haz la seña y bájalas.', 10, SUAVE)
        self.motivo.pack(fill='x')
        self._texto(der, 'Fotogramas con mano detectada (arriba izquierda, abajo derecha)', 9, SUAVE).pack(fill='x', pady=(6, 0))
        self.tira = tk.Canvas(der, height=30, bg=FONDO, highlightthickness=0)
        self.tira.pack(fill='x')
        self.barras = tk.Canvas(der, height=330, bg=FONDO, highlightthickness=0)
        self.barras.pack(fill='x', pady=4)
        self.tabla = self._tabla(der, (('hora', 'Hora', 65), ('pred', 'Predicción', 160), ('conf', 'Confianza', 70),
                                       ('esp', 'Voy a hacer', 160), ('res', 'Resultado', 150)), 5)
        self.mostrar_umbral()

    def mostrar_umbral(self):
        self.txt_umbral.config(text=f'Umbral de confianza: {self.umbral.get():.2f}')

    def cambiar_opciones(self):
        self.mostrar_umbral()
        self.hilo.auto = self.auto.get()
        if self.ultima:
            self.mostrar(self.ultima)

    def grabar(self):
        self.hilo.pedir_manual = True

    def decidir(self, r):
        """Devuelve (clase, confianza, aceptada, motivo) según el umbral y el filtro."""
        if r['proba'] is None:
            return None, 0.0, False, f"Casi no se vieron las manos ({r['con_mano']} de 30 fotogramas)."
        i = int(np.argmax(r['proba']))
        c, p = self.m.clases[i], float(r['proba'][i])
        if p < self.umbral.get():
            return c, p, False, 'No segura: no llega al umbral.'
        if self.usar_filtro.get() and r['desconocida'] is not None and r['desconocida'] > self.m.umbral_filtro:
            return c, p, False, 'El filtro cree que no es una de las 20 señas.'
        return c, p, True, 'Aceptada.'

    def mostrar(self, r):
        c, p, aceptada, motivo = self.decidir(r)
        self.palabra.config(text='Sin manos' if c is None else f"{self.m.es[c]}{'' if aceptada else '?'}  {p:.0%}",
                            fg=VERDE if aceptada else AMARILLO)
        if r['desconocida'] is not None:
            motivo += f"  Probabilidad de seña desconocida: {r['desconocida']:.0%}"
        self.motivo.config(text=motivo)
        self.tira.delete('all')
        ancho = max(self.tira.winfo_width(), 300) / 30
        for k in range(30):
            for fila, hay in enumerate((r['izq'][k], r['der'][k])):
                self.tira.create_rectangle(k * ancho, 3 + fila * 14, (k + 1) * ancho - 2, 14 + fila * 14, width=0,
                                           fill=AZUL if hay else PANEL)
        self.dibujar_barras(r['proba'])

    def dibujar_barras(self, proba):
        lienzo = self.barras
        lienzo.delete('all')
        if proba is None:
            return
        x0 = 190
        largo = max(lienzo.winfo_width(), 400) - x0 - 60
        for fila, i in enumerate(np.argsort(proba)[::-1]):
            y = 8 + fila * 16
            lienzo.create_text(x0 - 8, y, text=self._nombre(self.m.clases[i]), anchor='e', font=('Segoe UI', 9),
                               fill=TEXTO if fila < 3 else SUAVE)
            lienzo.create_rectangle(x0, y - 5, x0 + largo, y + 5, fill=PANEL, width=0)
            lienzo.create_rectangle(x0, y - 5, x0 + largo * proba[i], y + 5, width=0, fill=AMARILLO if fila == 0 else AZUL)
            lienzo.create_text(x0 + largo + 8, y, text=f'{proba[i]:.1%}', anchor='w', fill=SUAVE, font=('Segoe UI', 9))
        xu = x0 + largo * self.umbral.get()
        lienzo.create_line(xu, 0, xu, 8 + 20 * 16, fill=ROJO, dash=(3, 3))

    def nueva_sena(self, secuencia, modo):
        r = self.ultima = self.m.predecir(secuencia)
        self.indice_mia = 0
        self.mostrar(r)
        c, p, aceptada, _ = self.decidir(r)
        k = self.esperada.current()
        esperada = self.m.clases[k - 1] if k > 0 else None
        resultado, marca = ('aceptada', '') if aceptada else ('no segura' if c else 'sin manos', 'duda')
        if c and esperada:
            bien = c == esperada
            self.intentos += 1
            self.aciertos += bien
            conteo = self.por_palabra[esperada]
            conteo[0] += bien
            conteo[1] += 1
            resultado = ('correcta' if bien else 'incorrecta') + ('' if aceptada else ', no segura')
            marca = 'bien' if bien else 'mal'
            self.txt_aciertos.config(text=f'Total {self.aciertos}/{self.intentos}   {self.m.es[esperada]}: {conteo[0]}/{conteo[1]}')
        ahora = datetime.now()
        self.tabla.insert('', 0, tags=(marca,), values=(ahora.strftime('%H:%M:%S'), self._nombre(c) if c else '-', f'{p:.0%}',
                                                       self._nombre(esperada) if esperada else '', resultado))
        self.guardar(ahora, r, c, p, aceptada, esperada, modo)
        if aceptada and self.voz.get():
            self.hablar(c)

    def guardar(self, ahora, r, c, p, aceptada, esperada, modo):
        SALIDA.mkdir(exist_ok=True)
        nombre = ahora.strftime('%Y%m%d_%H%M%S_%f')
        np.savez_compressed(SALIDA / f'{nombre}.npz', X=r['X'], esperada=esperada or '', predicha=c or '')
        archivo = SALIDA / 'intentos.csv'
        nuevo = not archivo.exists()
        with open(archivo, 'a', newline='', encoding='utf-8' if not nuevo else 'utf-8-sig') as f:
            w = csv.writer(f)
            if nuevo:
                w.writerow(['archivo', 'esperada', 'predicha', 'confianza', 'aceptada', 'umbral', 'prob_desconocida',
                            'fotogramas_con_mano', 'fps', 'grabacion'])
            w.writerow([nombre, esperada or '', c or '', round(p, 4), aceptada, round(self.umbral.get(), 2),
                        '' if r['desconocida'] is None else round(r['desconocida'], 4), r['con_mano'],
                        round(self.hilo.fps, 1), modo])

    def hablar(self, c):
        audio = BASE / 'app_android' / 'assets' / 'voz' / f'{AUDIOS.get(c)}.wav'
        try:
            import winsound
            if audio.is_file():
                winsound.PlaySound(str(audio), winsound.SND_FILENAME | winsound.SND_ASYNC)
        except (ImportError, RuntimeError):
            pass                                       # sin audio el resto sigue funcionando

    # --- pestaña 2: comparar
    def _pestana_comparar(self):
        f = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(f, text='Comparar con el dataset')
        self.X_ref = None
        if PRUEBA.exists():
            with np.load(PRUEBA, allow_pickle=True) as z:
                self.X_original, self.y_ref, self.dur_ref = z['X'], z['y'].astype(str), z['duration']
                aspectos = z['width'] / z['height']
            self.X_ref = np.stack([[ajustar_aspecto(v, a) for v in x] for x, a in zip(self.X_original, aspectos)])
        b = ttk.Frame(f)
        b.pack(fill='x')
        self._texto(b, 'Seña:').pack(side='left')
        self.elegida = ttk.Combobox(b, state='readonly', width=26, takefocus=False,
                                    values=[self._nombre(c) for c in self.m.clases])
        self.elegida.current(self.m.clases.index('HELLO'))
        self.elegida.pack(side='left', padx=8)
        self.elegida.bind('<<ComboboxSelected>>', lambda e: self.elegir_ejemplo(0))
        ttk.Button(b, text='Otra persona', command=lambda: self.elegir_ejemplo(self.n_ejemplo + 1),
                   takefocus=False).pack(side='left')
        self._texto(b, '   Aquí la imagen no se espeja: la mano derecha se ve a la izquierda.', 9, SUAVE).pack(side='left')
        c = ttk.Frame(f)
        c.pack(fill='both', expand=True, pady=8)
        self.lienzos, self.notas = [], []
        for k, titulo in enumerate(('Persona del dataset', 'Tu última seña')):
            col = ttk.Frame(c)
            col.grid(row=0, column=k, padx=8, sticky='n')
            self._texto(col, titulo, 12, AMARILLO, True).pack(fill='x')
            lienzo = tk.Canvas(col, width=ANCHO, height=ALTO, bg='#0c0e10', highlightthickness=0)
            lienzo.pack(pady=4)
            nota = self._texto(col)
            nota.pack(fill='x')
            self.lienzos.append(lienzo)
            self.notas.append(nota)
        self.indice_ref = self.indice_mia = self.n_ejemplo = 0
        self.ref = None
        self.elegir_ejemplo(0)

    def _resumen(self, r):
        if r['proba'] is None:
            return 'El modelo no vio suficientes manos.'
        return 'El modelo dice: ' + ', '.join(f'{self.m.es[self.m.clases[i]]} {r["proba"][i]:.0%}'
                                              for i in np.argsort(r['proba'])[::-1][:3])

    def elegir_ejemplo(self, n):
        if self.X_ref is None:
            self.notas[0].config(text='Falta output_cotidiano_20/landmarks_test.npz')
            return
        cuales = np.flatnonzero(self.y_ref == self.m.clases[self.elegida.current()])
        self.n_ejemplo = n % len(cuales)
        i = cuales[self.n_ejemplo]
        self.ref, self.indice_ref = self.X_ref[i], 0
        self.ms_ref = int(np.clip(self.dur_ref[i] / 30 * 1000, 40, 200))
        self.notas[0].config(text=f'Ejemplo {self.n_ejemplo + 1} de {len(cuales)}. {self._resumen(self.m.predecir(self.ref))}')

    def dibujar_puntos(self, lienzo, x):
        lienzo.delete('all')
        P = (x.reshape(75, 3)[:, :2] * (ANCHO, ALTO)).tolist()
        for ini, conexiones, color in ((42, CUERPO, SUAVE), (0, MANO, AZUL), (21, MANO, AMARILLO)):
            if np.isnan(P[ini][0]):
                continue
            for a, b in conexiones:
                lienzo.create_line(*P[ini + a], *P[ini + b], fill=color, width=2)
            if ini < 42:
                for px, py in P[ini:ini + 21]:
                    lienzo.create_oval(px - 2, py - 2, px + 2, py + 2, fill=TEXTO, width=0)

    def animar(self):
        espera = 80
        if self.tabs.index('current') == 1:
            if self.ref is not None:
                espera = self.ms_ref
                self.dibujar_puntos(self.lienzos[0], self.ref[self.indice_ref])
                self.indice_ref = (self.indice_ref + 1) % 30
            if self.ultima:
                self.dibujar_puntos(self.lienzos[1], self.ultima['X'][self.indice_mia])
                self.indice_mia = (self.indice_mia + 1) % 30
                self.notas[1].config(text=self._resumen(self.ultima))
            else:
                self.notas[1].config(text='Haz una seña frente a la cámara y aparecerá aquí.')
        self.raiz.after(espera, self.animar)

    # --- pestaña 3: modelo
    def _pestana_modelo(self):
        f = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(f, text='Modelo')
        if self.X_ref is None:
            self._texto(f, 'Falta output_cotidiano_20/landmarks_test.npz').pack()
            return
        # mismos datos que el notebook, sin el ajuste de proporción que se usa en vivo
        proba = self.m.modelo.predict_proba(pp.preparar(self.X_original))
        pred = np.array(self.m.clases)[proba.argmax(1)]
        self._texto(f, f'Accuracy en prueba: {np.mean(pred == self.y_ref):.1%}  ({len(pred)} videos de 11 personas '
                       'que el modelo nunca vio)', 13, AMARILLO, True).pack(fill='x', pady=(0, 8))
        t = self._tabla(f, (('p', 'Palabra', 220), ('a', 'Aciertos', 120), ('r', 'Porcentaje', 100),
                            ('c', 'Se confunde con', 420)), 20)
        for c in sorted(self.m.clases, key=lambda c: np.mean(pred[self.y_ref == c] == c)):
            suyas = pred[self.y_ref == c]
            bien = int(np.sum(suyas == c))
            otras, veces = np.unique(suyas[suyas != c], return_counts=True)
            t.insert('', 'end', tags=('mal' if bien / len(suyas) < 0.7 else '',),
                     values=(self._nombre(c), f'{bien} de {len(suyas)}', f'{bien / len(suyas):.0%}',
                             ', '.join(f'{self.m.es[o]} ({v})' for o, v in zip(otras, veces))))

    # --- refresco
    def ciclo(self):
        h = self.hilo
        while not h.senas.empty():
            self.nueva_sena(*h.senas.get())
        if h.vista is not None:
            alto, ancho = h.vista.shape[:2]
            k = min(ANCHO / ancho, ALTO / alto)
            self.foto = ImageTk.PhotoImage(Image.fromarray(h.vista).resize((int(ancho * k), int(alto * k))))
            self.video.delete('all')
            self.video.create_image(ANCHO // 2, ALTO // 2, image=self.foto)
            self.estado.config(fg=ROJO if h.grabando else VERDE, text='VIENDO SEÑA' if h.grabando
                               else 'Haz una seña' if h.auto else 'Pulsa espacio para grabar')
            lento = '   Va lento: cierra otros programas.' if 0 < h.fps < 8 else ''
            self.datos.config(text=f"{h.fps:.0f} imágenes por segundo   mano izquierda: {'sí' if h.manos[0] else 'no'}   "
                                   f"mano derecha: {'sí' if h.manos[1] else 'no'}{lento}")
        if h.error:
            self.estado.config(text=h.error, fg=ROJO)
        self.boton.config(text='Terminar grabación (espacio)' if h.manual is not None else 'Grabar a mano (espacio)')
        self.raiz.after(30, self.ciclo)

    def cerrar(self):
        self.hilo.parar = True
        self.hilo.join(timeout=3)
        self.raiz.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', default=str(BASE / 'Detector_Senas_Modelo_Final.zip'))
    ap.add_argument('--camara', type=int, default=0)
    ap.add_argument('--video', help='archivo de video en lugar de la cámara')
    args = ap.parse_args()
    raiz = tk.Tk()
    Laboratorio(raiz, args)
    raiz.mainloop()


if __name__ == '__main__':
    main()
