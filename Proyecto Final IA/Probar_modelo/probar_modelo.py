
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

modelo = joblib.load(Path(__file__).with_name('modelo_senas.joblib'))


def sigmoide(z):
    return 1 / (1 + np.exp(-z))


def puntos(landmarks, cuales):

    if landmarks is None:
        return np.full((len(cuales), 2), np.nan)
    return np.array([(landmarks.landmark[i].x, landmarks.landmark[i].y) for i in cuales])


def preparar(fotogramas):
    # los mismos pasos del notebook: de los fotogramas grabados a las 65 columnas
    # 1. se toman 30 fotogramas repartidos de inicio a fin
    indices = np.rint(np.linspace(0, len(fotogramas) - 1, 30)).astype(int)
    datos = np.array([fotogramas[i] for i in indices])      # 30 x 45 puntos x 2
    izq, der, cuerpo = datos[:, 0:21], datos[:, 21:42], datos[:, 42:45]

    # 2. la mano principal es la que aparece mas veces
    n_izq = np.sum(~np.isnan(izq[:, 0, 0]))
    n_der = np.sum(~np.isnan(der[:, 0, 0]))
    es_izquierda = n_izq > n_der
    mano = izq if es_izquierda else der
    otra_mano = min(n_izq, n_der) / 30

    # 3. se quitan los fotogramas sin mano o sin nariz
    sirve = ~np.isnan(mano[:, 0, 0]) & ~np.isnan(cuerpo[:, 0, 0])
    if sirve.sum() == 0:
        return None
    mano, cuerpo = mano[sirve], cuerpo[sirve]

    # 4. posicion respecto a los hombros
    nariz, hombro_izq, hombro_der = cuerpo[:, 0], cuerpo[:, 1], cuerpo[:, 2]
    centro = (hombro_izq + hombro_der) / 2
    ancho = np.abs(hombro_izq[:, 0] - hombro_der[:, 0])
    mano = (mano - centro[:, None]) / ancho[:, None, None]
    nariz = (nariz - centro) / ancho[:, None]
    if es_izquierda:                                        # se ve como en un espejo
        mano[:, :, 0] *= -1
        nariz[:, 0] *= -1

    # 5. medidas de la mano
    def distancia(a, b):
        return np.linalg.norm(mano[:, a] - mano[:, b], axis=1)

    tam = distancia(0, 9)
    medidas = pd.DataFrame({
        'mano_x': mano[:, 0, 0], 'mano_y': mano[:, 0, 1], 'tam_mano': tam,
        'largo_pulgar': distancia(0, 4) / tam, 'largo_indice': distancia(0, 8) / tam,
        'largo_medio': distancia(0, 12) / tam, 'largo_menique': distancia(0, 20) / tam,
        'sep_pulgar_indice': distancia(4, 8) / tam, 'sep_indice_medio': distancia(8, 12) / tam,
        'sep_medio_anular': distancia(12, 16) / tam, 'sep_anular_menique': distancia(16, 20) / tam,
        'dist_nariz': np.linalg.norm(mano[:, 8] - nariz, axis=1),
        'apunta_x': (mano[:, 9, 0] - mano[:, 0, 0]) / tam, 'apunta_y': (mano[:, 9, 1] - mano[:, 0, 1]) / tam,
        'palma_x': (mano[:, 5, 0] - mano[:, 17, 0]) / tam, 'palma_y': (mano[:, 5, 1] - mano[:, 17, 1]) / tam})

    # 6. outliers: se recortan con los limites calculados con train
    medidas = medidas.clip(modelo['limite_inferior'], modelo['limite_superior'], axis=1)

    # 7. una sola fila: promedio de inicio, medio y final, y desviacion
    parte = np.arange(len(medidas)) * 3 // len(medidas)
    promedios = medidas.groupby(parte).mean()
    fila = {'otra_mano': otra_mano}
    for nombre in medidas.columns:
        for numero, texto in enumerate(['inicio', 'medio', 'final']):
            fila[nombre + '_' + texto] = promedios[nombre].get(numero, np.nan)
        fila[nombre + '_std'] = medidas[nombre].std()
    fila = pd.Series(fila)[modelo['columnas']]
    return fila.fillna(modelo['mediana'])


def predecir(fotogramas):
    fila = preparar(fotogramas)
    if fila is None:
        return None
    x = (fila.values - modelo['media']) / modelo['escala']  # estandarizacion
    h = sigmoide(x @ modelo['W'] + modelo['bh'])            # capa oculta
    salida = sigmoide(h @ modelo['V'] + modelo['bs'])       # capa de salida
    return modelo['palabras'][salida.argmax()], salida.max()


def main():
    holistic = mp.solutions.holistic.Holistic(model_complexity=0)
    camara = cv2.VideoCapture(0)
    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not camara.isOpened():
        raise SystemExit('No se pudo abrir la camara')

    grabando, fotogramas, texto = False, [], 'ESPACIO para grabar'
    while True:
        ok, imagen = camara.read()
        if not ok:
            break
        if grabando:
            r = holistic.process(cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB))
            fotogramas.append(np.concatenate([puntos(r.left_hand_landmarks, range(21)),
                                              puntos(r.right_hand_landmarks, range(21)),
                                              puntos(r.pose_landmarks, [0, 11, 12])]))
            for mano in (r.left_hand_landmarks, r.right_hand_landmarks):
                mp.solutions.drawing_utils.draw_landmarks(imagen, mano, mp.solutions.holistic.HAND_CONNECTIONS)

        vista = cv2.flip(imagen, 1)                         # solo lo que se muestra va en espejo
        cv2.putText(vista, texto.replace('ñ', 'n'), (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255) if grabando else (0, 255, 0), 2)
        cv2.imshow('Modelo de senas', vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q') or cv2.getWindowProperty('Modelo de senas', cv2.WND_PROP_VISIBLE) < 1:
            break
        if tecla == ord(' '):
            if not grabando:
                grabando, fotogramas, texto = True, [], 'Grabando... ESPACIO para terminar'
            else:
                grabando = False
                resultado = predecir(fotogramas) if fotogramas else None
                texto = 'No se vio la mano' if resultado is None else resultado[0]
                print(texto, '' if resultado is None else '({:.2f})'.format(resultado[1]))

    camara.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
