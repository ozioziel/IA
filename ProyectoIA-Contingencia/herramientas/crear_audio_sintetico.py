# Crea MP3 sintéticos SOLO para probar que el notebook se ejecuta. No son datos reales.
import sys
import numpy as np, pandas as pd, soundfile as sf
from pathlib import Path

anot = Path(sys.argv[1])
destino = Path(sys.argv[2]); destino.mkdir(parents=True, exist_ok=True)
a = pd.read_csv(anot / 'annotations averaged per song/dynamic (per second annotations)/arousal.csv')
ids = a['song_id']
rng = np.random.default_rng(0)
elegidos = list(rng.choice(ids[ids < 2000], 46, replace=False)) + list(ids[ids > 2000][:4])
sr = 22050
for sid in elegidos:
    fila = a[a.song_id == sid].iloc[0, 1:].dropna()
    dur = 45.0 if sid < 2000 else min(float(fila.index[-1].split('_')[1][:-2]) / 1000 + 1.0, 90)
    t = np.arange(int(sr * dur)) / sr
    base = rng.uniform(110, 440)
    y = 0.2 * np.sin(2 * np.pi * base * t) * (1 + 0.5 * np.sin(2 * np.pi * rng.uniform(1, 3) * t))
    y += rng.uniform(0.01, 0.1) * rng.standard_normal(len(t))
    sf.write(destino / f'{sid}.mp3', y.astype(np.float32), sr, format='MP3')
print('creados', len(elegidos))
