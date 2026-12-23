"""SonicMood - extraccion de caracteristicas acusticas por ventana.

Este archivo se usa tanto en el entrenamiento como en la aplicacion en tiempo real.
Todas las caracteristicas se calculan solo con el audio de la ventana (pasado y presente).
"""
import numpy as np
import librosa

SR = 22050                  # frecuencia de muestreo (Hz), audio mono
N_FFT = 2048                # tamano de cada cuadro de analisis (~93 ms)
HOP = 735                   # salto entre cuadros: 735 muestras = 1/30 s
CUADROS_POR_SEGUNDO = SR / HOP   # 30 cuadros por segundo; 0.5 s = 15 cuadros exactos
N_MELS = 64
FMIN_PITCH, FMAX_PITCH = 65, 1000

NOTAS = ['C', 'Cs', 'D', 'Ds', 'E', 'F', 'Fs', 'G', 'Gs', 'A', 'As', 'B']
NOMBRES_LLD = (['rms_db', 'zcr', 'centroide', 'ancho_banda', 'rolloff', 'planitud']
               + [f'contraste_{i}' for i in range(7)]
               + [f'mfcc_{i}' for i in range(1, 14)]
               + [f'chroma_{n}' for n in NOTAS]
               + ['onset', 'pitch_f0', 'prop_graves', 'prop_medios', 'prop_agudos'])
ESTADISTICAS = ['media', 'desv', 'min', 'max', 'var']


def cuadros_en_ventana(segundos):
    """Cantidad de cuadros completos que caben en una ventana de audio."""
    return (int(round(segundos * SR)) - N_FFT) // HOP + 1


def nombres_caracteristicas():
    nombres = []
    for lld in NOMBRES_LLD:
        if lld == 'rms_db':
            continue
        nombres += [f'{lld}_{e}' for e in ESTADISTICAS]
    # Del volumen solo usamos medidas relativas (no el nivel absoluto)
    nombres += ['rms_db_desv', 'rms_db_var', 'rms_db_rango', 'tempo_bpm', 'fuerza_pulso']
    return nombres


def cargar_audio(ruta, duracion=None):
    y, _ = librosa.load(ruta, sr=SR, mono=True, duration=duracion)
    return y.astype(np.float32)


def calcular_lld(y):
    """Descriptores de bajo nivel por cuadro. Devuelve una matriz (cuadros x 43)."""
    y = np.asarray(y, dtype=np.float32)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, center=False))
    P = S ** 2
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP, center=False)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP, center=False)[0]
    centroide = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    ancho = librosa.feature.spectral_bandwidth(S=S, sr=SR)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)[0]
    planitud = librosa.feature.spectral_flatness(S=S)[0]
    contraste = librosa.feature.spectral_contrast(S=S, sr=SR, n_bands=6)
    mel = librosa.feature.melspectrogram(S=P, sr=SR, n_mels=N_MELS)
    log_mel = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=14)[1:]          # quitamos mfcc_0 (volumen)
    chroma = librosa.feature.chroma_stft(S=P, sr=SR, n_fft=N_FFT, tuning=0.0)
    onset = np.zeros(S.shape[1], dtype=np.float32)                  # fuerza de ataque (flujo espectral)
    onset[1:] = np.maximum(0, np.diff(log_mel, axis=1)).mean(axis=0)
    f0 = librosa.yin(y, fmin=FMIN_PITCH, fmax=FMAX_PITCH, sr=SR,
                     frame_length=N_FFT, hop_length=HOP, center=False)
    frecuencias = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    total = P.sum(axis=0) + 1e-12
    graves = P[frecuencias < 250].sum(axis=0) / total
    medios = P[(frecuencias >= 250) & (frecuencias < 2000)].sum(axis=0) / total
    agudos = P[frecuencias >= 2000].sum(axis=0) / total

    n = min(S.shape[1], len(rms), len(zcr), len(f0))
    filas = [20 * np.log10(rms[:n] + 1e-10), zcr[:n], centroide[:n], ancho[:n], rolloff[:n], planitud[:n]]
    filas += list(contraste[:, :n]) + list(mfcc[:, :n]) + list(chroma[:, :n])
    filas += [onset[:n], f0[:n], graves[:n], medios[:n], agudos[:n]]
    return np.vstack(filas).T.astype(np.float32)


def estimar_ritmo(onset):
    """Tempo aproximado (BPM) y fuerza del pulso usando la autocorrelacion de los ataques."""
    o = np.asarray(onset, dtype=np.float64)
    o = o - o.mean()
    lag_min = int(np.ceil(60 * CUADROS_POR_SEGUNDO / 200))      # 200 BPM
    lag_max = min(int(60 * CUADROS_POR_SEGUNDO / 40), len(o) - 1)  # 40 BPM
    if lag_max <= lag_min or np.allclose(o, 0):
        return 0.0, 0.0
    ac = np.correlate(o, o, mode='full')[len(o) - 1:]
    ac = ac / (ac[0] + 1e-12)
    lag = lag_min + int(np.argmax(ac[lag_min:lag_max + 1]))
    return 60 * CUADROS_POR_SEGUNDO / lag, float(ac[lag])


def agregar_ventana(lld):
    """Resume los cuadros de una ventana con media, desviacion, minimo, maximo y variacion."""
    lld = np.asarray(lld, dtype=np.float64)
    i_rms, i_onset = NOMBRES_LLD.index('rms_db'), NOMBRES_LLD.index('onset')
    columnas = [j for j in range(len(NOMBRES_LLD)) if j != i_rms]

    def resumen(M):
        variacion = np.abs(np.diff(M, axis=0)).mean(axis=0)
        return np.vstack([M.mean(axis=0), M.std(axis=0), M.min(axis=0), M.max(axis=0), variacion])

    estad = resumen(lld[:, columnas])                       # filas: media, desv, min, max, var
    pos_onset = columnas.index(i_onset)
    estad[:, pos_onset] = resumen(lld[1:, [i_onset]])[:, 0]  # el primer onset depende del cuadro anterior
    rms = lld[:, i_rms]
    extra = [rms.std(), np.abs(np.diff(rms)).mean(), rms.max() - rms.min()]
    extra += list(estimar_ritmo(lld[1:, i_onset]))
    return np.concatenate([estad.T.ravel(), extra]).astype(np.float32)


def extraer_caracteristicas(y_ventana):
    """Funcion principal para tiempo real: audio de la ventana -> vector de caracteristicas."""
    return agregar_ventana(calcular_lld(y_ventana))


def nivel_db(y):
    """Nivel RMS de la ventana en dBFS. Solo se usa para detectar silencio."""
    y = np.asarray(y, dtype=np.float64)
    return float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-10))


def suavizar(prob_anterior, prob_nueva, alpha):
    """Media movil exponencial: solo usa la prediccion actual y las anteriores."""
    if prob_anterior is None:
        return np.asarray(prob_nueva, dtype=float)
    return alpha * np.asarray(prob_nueva, dtype=float) + (1 - alpha) * np.asarray(prob_anterior, dtype=float)


def mezclar_color(probabilidades, colores_hex):
    """Mezcla los colores de las emociones usando las probabilidades como pesos."""
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colores_hex], dtype=float)
    p = np.asarray(probabilidades, dtype=float)
    p = p / (p.sum() + 1e-12)
    r, g, b = (p @ rgb).round().astype(int)
    return f'#{r:02X}{g:02X}{b:02X}'
