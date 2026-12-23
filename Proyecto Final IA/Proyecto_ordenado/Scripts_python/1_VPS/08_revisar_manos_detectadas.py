# Mide en cuantos fotogramas se detectaron las manos.
# Uso: python 08_revisar_manos_detectadas.py

import numpy as np
from collections import Counter
import json
from pathlib import Path
p = Path('output/errores.jsonl')
if p.exists():
    errores = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    print('Motivos de error:', Counter(e['error'] for e in errores))
for split in ('train', 'val', 'test'):
    with np.load(f'output/landmarks_{split}.npz', allow_pickle=False) as d:
        mask = d['mask'].astype(bool)
        X = d['X']
        assert X.shape == (len(d['y']), 30, 225)
        assert mask.shape == (len(d['y']), 30, 75)
        assert np.array_equal(mask, np.isfinite(X.reshape(-1,30,75,3)).all(axis=-1))
        izquierda = mask[:, :, :21].all(axis=-1)
        derecha = mask[:, :, 21:42].all(axis=-1)
        alguna = izquierda | derecha
        cobertura = alguna.mean(axis=1)
        print('\n', split.upper())
        print('Videos:', len(cobertura))
        print('Sin manos en todos los frames (criterio original):', (~mask[:, :, :42].any(axis=(1,2))).sum())
        print('Sin ninguna mano completa:', (cobertura == 0).sum())
        print('Frames con mano izquierda completa: %.2f%%' % (100*izquierda.mean()))
        print('Frames con mano derecha completa: %.2f%%' % (100*derecha.mean()))
        print('Frames con al menos una mano completa: %.2f%%' % (100*alguna.mean()))
        print('Videos con manos completas en menos del 50%% de frames:', (cobertura < .5).sum())
        print('Videos con manos completas en al menos 80%% de frames:', (cobertura >= .8).sum())
        print('Clases:', len(np.unique(d['y'])))
