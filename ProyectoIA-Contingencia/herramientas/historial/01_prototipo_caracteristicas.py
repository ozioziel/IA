import numpy as np, librosa, time

SR = 22050
N_FFT = 2048
HOP = 735
FPS = SR / HOP
NOTAS = ['C', 'Cs', 'D', 'Ds', 'E', 'F', 'Fs', 'G', 'Gs', 'A', 'As', 'B']
NOMBRES_LLD = (['rms_db', 'zcr', 'centroide', 'ancho_banda', 'rolloff', 'planitud']
               + [f'contraste_{i}' for i in range(7)]
               + [f'mfcc_{i}' for i in range(1, 14)]
               + [f'chroma_{n}' for n in NOTAS]
               + ['onset', 'pitch_f0', 'prop_graves', 'prop_medios', 'prop_agudos'])


def calcular_lld(y, sr=SR):
    y = np.asarray(y, dtype=np.float32)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, center=False))
    P = S ** 2
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP, center=False)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP, center=False)[0]
    cen = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    con = librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=6)
    mel = librosa.feature.melspectrogram(S=P, sr=sr, n_mels=64)
    logmel = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)
    mfcc = librosa.feature.mfcc(S=logmel, n_mfcc=14)[1:]
    chroma = librosa.feature.chroma_stft(S=P, sr=sr, n_fft=N_FFT, tuning=0.0)
    onset = np.zeros(S.shape[1], dtype=np.float32)
    onset[1:] = np.maximum(0, np.diff(logmel, axis=1)).mean(axis=0)
    f0 = librosa.yin(y, fmin=65, fmax=1000, sr=sr, frame_length=N_FFT, hop_length=HOP, center=False)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    total = P.sum(axis=0) + 1e-12
    graves = P[freqs < 250].sum(axis=0) / total
    medios = P[(freqs >= 250) & (freqs < 2000)].sum(axis=0) / total
    agudos = P[freqs >= 2000].sum(axis=0) / total
    n = min(S.shape[1], len(rms), len(zcr), len(f0))
    filas = [20 * np.log10(rms[:n] + 1e-10), zcr[:n], cen[:n], bw[:n], roll[:n], flat[:n]]
    filas += list(con[:, :n]) + list(mfcc[:, :n]) + list(chroma[:, :n])
    filas += [onset[:n], f0[:n], graves[:n], medios[:n], agudos[:n]]
    return np.vstack(filas).T.astype(np.float32)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    t = np.arange(SR * 45) / SR
    y = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(len(t))
    t0 = time.time(); L = calcular_lld(y); print('45s', L.shape, time.time() - t0)
    t0 = time.time(); L5 = calcular_lld(y[:SR * 5]); print('5s', L5.shape, time.time() - t0)
    # exact alignment check: window [10,15]
    a, b = int(10 * FPS), None
    seg = calcular_lld(y[SR * 10:SR * 15])
    k0 = int(round(10 * FPS)); kn = seg.shape[0]
    print(np.abs(L[k0:k0 + kn] - seg).max(axis=0).round(5))
