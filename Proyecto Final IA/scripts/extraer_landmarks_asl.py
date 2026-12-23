import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
# Permite ejecutar el archivo tanto desde scripts/ como desde el directorio raíz.
if not (ROOT / 'ASL_Citizen.zip').exists():
    ROOT = Path(__file__).resolve().parent
ZIP = ROOT / 'ASL_Citizen.zip'
OUT = ROOT / 'output'
CACHE = OUT / 'cache_holistic30_raw_v1'
SPLITS = ('train', 'val', 'test')
T = 30
N = 75
COLS = ['Participant ID', 'Video file', 'Gloss', 'split']


def metadata(z):
    path = OUT / 'metadata_100.csv'
    if path.exists():
        df = pd.read_csv(path, dtype=str)
    else:
        parts = []
        for split in SPLITS:
            with z.open(f'ASL_Citizen/splits/{split}.csv') as f:
                part = pd.read_csv(f, dtype=str)
            part['split'] = split
            parts.append(part)
        df = pd.concat(parts, ignore_index=True)
        counts = pd.crosstab(df['Gloss'], df['split'])
        eligible = counts[(counts[list(SPLITS)] > 0).all(axis=1)]
        selected = eligible.sort_values('train', ascending=False).head(100)
        df = df[df['Gloss'].isin(selected.index)].copy()
        selected.to_csv(OUT / 'clases_100.csv')
        df.to_csv(path, index=False)
    if df[COLS].isna().any().any():
        raise ValueError('Metadatos incompletos')
    df = df.drop_duplicates(subset=['split', 'Video file']).reset_index(drop=True)
    if df['Gloss'].nunique() != 100 or set(df['split']) != set(SPLITS):
        raise ValueError('Se esperaban 100 clases y tres particiones')
    if not (pd.crosstab(df['Gloss'], df['split'])[list(SPLITS)] > 0).all().all():
        raise ValueError('Hay clases ausentes en alguna particion')
    if df.groupby('Participant ID')['split'].nunique().max() > 1:
        raise ValueError('Un participante aparece en varias particiones')
    return df


def cache_path(row):
    key = hashlib.sha256(row['Video file'].encode()).hexdigest()
    return CACHE / row['split'] / (key + '.npz')


def write_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **data)
    tmp.replace(path)


def points(landmarks, count, pose=False):
    xyz = np.full((count, 3), np.nan, dtype=np.float32)
    visibility = np.full(count, np.nan, dtype=np.float32)
    if landmarks is not None:
        for i, p in enumerate(landmarks.landmark[:count]):
            xyz[i] = (p.x, p.y, p.z)
            if pose:
                visibility[i] = p.visibility
    return xyz, visibility


def extract(path, holistic):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError('No se pudo abrir el video')
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if count <= 0:
            count = 0
            while cap.grab():
                count += 1
            cap.release()
            cap = cv2.VideoCapture(str(path))
        if count <= 0:
            raise ValueError('Video sin fotogramas')
        indices = np.rint(np.linspace(0, count - 1, T)).astype(int)
        X = np.full((T, N, 3), np.nan, dtype=np.float32)
        vis = np.full((T, 33), np.nan, dtype=np.float32)
        holistic.reset()  # evita arrastrar el seguimiento de otro video
        current = -1
        previous = -2
        width = height = 0
        for t, target in enumerate(indices):
            if target == previous:
                X[t] = X[t-1]
                vis[t] = vis[t-1]
                continue
            while current < target:
                if not cap.grab():
                    raise ValueError(f'Video truncado en frame {current+1}')
                current += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError('No se pudo decodificar un fotograma')
            height, width = frame.shape[:2]
            r = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            left, _ = points(r.left_hand_landmarks, 21)
            right, _ = points(r.right_hand_landmarks, 21)
            pose, vis[t] = points(r.pose_landmarks, 33, pose=True)
            X[t] = np.concatenate((left, right, pose), axis=0)
            previous = target
        mask = np.isfinite(X).all(axis=-1)
        if not mask[:, :42].any():
            raise ValueError('No se detectaron manos en ningun fotograma')
        return dict(X=X.reshape(T, N*3), mask=mask, pose_visibility=vis,
                    frame_indices=indices, fps=np.float32(fps),
                    duration=np.float32(count / fps if fps > 0 else np.nan),
                    width=np.int32(width), height=np.int32(height))
    finally:
        cap.release()


def export(df):
    keys = ('X', 'mask', 'pose_visibility', 'frame_indices', 'fps', 'duration', 'width', 'height')
    for split in SPLITS:
        rows = []
        values = {k: [] for k in keys}
        for _, row in df[df['split'] == split].iterrows():
            p = cache_path(row)
            if not p.exists():
                continue
            with np.load(p, allow_pickle=False) as a:
                for k in keys:
                    values[k].append(a[k])
            rows.append(row)
        if not rows:
            print(f'{split}: sin muestras procesadas; no se exporta')
            continue
        meta = pd.DataFrame(rows)
        target = OUT / f'landmarks_{split}.npz'
        write_npz(target, **{k: np.stack(v) for k, v in values.items()},
                  y=meta['Gloss'].to_numpy(dtype=str),
                  participantes=meta['Participant ID'].to_numpy(dtype=str),
                  videos=meta['Video file'].to_numpy(dtype=str),
                  feature_names=np.array([f'{group}_{i}_{axis}' for group, n in [('left',21),('right',21),('pose',33)] for i in range(n) for axis in 'xyz']))
        print(f'{target.name}: {len(rows)} videos, {meta.Gloss.nunique()} clases, {target.stat().st_size/1e6:.1f} MB')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=0, help='Procesar como maximo N videos pendientes; 0 = todos')
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    with zipfile.ZipFile(ZIP) as z:
        df = metadata(z)
        print(f'{len(df)} videos, {df.Gloss.nunique()} clases')
        print(df['split'].value_counts().to_string())
        if not args.export_only:
            pending = [r for _, r in df.iterrows() if not cache_path(r).exists()]
            if args.limit > 0:
                pending = pending[:args.limit]
            start = time.monotonic()
            success = errors = 0
            with tempfile.TemporaryDirectory(prefix='asl_', dir=OUT) as tmp, mp.solutions.holistic.Holistic(
                static_image_mode=False, model_complexity=0,
                smooth_landmarks=True, enable_segmentation=False,
                min_detection_confidence=0.5, min_tracking_confidence=0.5
            ) as holistic:
                local = Path(tmp) / 'video.mp4'
                bar = tqdm(pending, unit='video', mininterval=15)
                for row in bar:
                    try:
                        name = 'ASL_Citizen/videos/' + Path(row['Video file']).name
                        with z.open(name) as src, local.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        data = extract(local, holistic)
                        write_npz(cache_path(row), **data)
                        success += 1
                    except Exception as e:
                        errors += 1
                        with (OUT / 'errores.jsonl').open('a', encoding='utf-8') as log:
                            log.write(json.dumps({'video': row['Video file'], 'split': row['split'], 'error': str(e)}, ensure_ascii=False) + '\n')
                    finally:
                        local.unlink(missing_ok=True)
                    bar.set_postfix(ok=success, errores=errors)
                    if success + errors == 100:
                        elapsed = time.monotonic() - start
                        tqdm.write(f'Primeros 100 intentos: {elapsed/60:.1f} min; ETA restante aprox. {(len(pending)-100)*elapsed/100/3600:.2f} h')
                    if errors >= 20 and success == 0:
                        raise RuntimeError('20 errores sin ningun exito; revisar output/errores.jsonl')
            print(f'Esta ejecucion: {success} correctos, {errors} errores')
        export(df)
        print('Archivos exportados. Los videos fallidos no se incluyen; revise el registro.')


if __name__ == '__main__':
    main()
