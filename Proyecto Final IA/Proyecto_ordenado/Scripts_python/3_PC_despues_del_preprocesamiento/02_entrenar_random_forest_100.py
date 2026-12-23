"""Entrena un Random Forest para reconocer 100 señas de ASL Citizen
a partir de los landmarks en output/landmarks_{train,val,test}.npz.

Cada video (30 frames x 225 valores, NaN = punto no detectado) se convierte
en un vector fijo de estadísticas por video, que es lo que necesita el RF.

Uso:
    python scripts/entrenar_random_forest.py
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "output"
SEMILLA = 42

# Puntos de la pose que se usan: nariz, hombros, codos y muñecas.
POSE_PUNTOS = [0, 11, 12, 13, 14, 15, 16]
N_SEGMENTOS = 3


def frame_features(X):
    """(N, T, 225) -> (N, T, F) con coordenadas normalizadas por frame."""
    N, T, _ = X.shape
    izq = X[:, :, 0:63].reshape(N, T, 21, 3)
    der = X[:, :, 63:126].reshape(N, T, 21, 3)
    pose = X[:, :, 126:225].reshape(N, T, 33, 3)

    # Referencia del cuerpo: centro y ancho de hombros.
    centro = (pose[:, :, 11] + pose[:, :, 12]) / 2
    ancho = np.linalg.norm(pose[:, :, 11, :2] - pose[:, :, 12, :2], axis=-1)
    ancho = np.where(ancho > 1e-6, ancho, np.nan)[..., None]

    partes = []
    for mano in (izq, der):
        muneca = mano[:, :, 0]
        tam = np.linalg.norm(mano[:, :, 9, :2] - muneca[:, :, :2], axis=-1)
        tam = np.where(tam > 1e-6, tam, np.nan)[..., None, None]
        forma = (mano - muneca[:, :, None]) / tam            # forma de la mano
        posicion = (muneca - centro) / ancho                 # dónde está respecto al cuerpo
        partes += [forma.reshape(N, T, 63), posicion]
    partes.append(((pose[:, :, POSE_PUNTOS] - centro[:, :, None]) / ancho[..., None]).reshape(N, T, -1))
    return np.concatenate(partes, axis=-1)


def video_features(X):
    """(N, T, 225) -> (N, D) estadísticas por video."""
    F = frame_features(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stats = [np.nanmean(F, 1), np.nanstd(F, 1), np.nanmin(F, 1), np.nanmax(F, 1)]
        for seg in np.array_split(np.arange(F.shape[1]), N_SEGMENTOS):
            stats.append(np.nanmean(F[:, seg], 1))           # orden temporal aproximado
        stats.append(np.nanmean(np.abs(np.diff(F, axis=1)), 1))  # cuánto se mueve
    detectada = [(~np.isnan(X[:, :, 0])).mean(1, keepdims=True),
                 (~np.isnan(X[:, :, 63])).mean(1, keepdims=True)]
    V = np.concatenate(stats + detectada, axis=1).astype(np.float32)
    # Rellenar NaN con 0 acelera mucho el RF; las columnas 'detectada' marcan la mano ausente.
    return np.nan_to_num(V, nan=0.0)


def cargar(split):
    d = np.load(OUT / f"landmarks_{split}.npz")
    return video_features(d["X"]), d["y"]


def evaluar(modelo, X, y, nombre):
    proba = modelo.predict_proba(X)
    pred = modelo.classes_[proba.argmax(1)]
    top1 = accuracy_score(y, pred)
    top5 = top_k_accuracy_score(y, proba, k=5, labels=modelo.classes_)
    print(f"  {nombre:<5} top-1 {top1:6.1%}   top-5 {top5:6.1%}   (n={len(y)})")
    return {"top1": round(float(top1), 4), "top5": round(float(top5), 4), "n": int(len(y))}


def main():
    t0 = time.time()
    Xtr, ytr = cargar("train")
    Xva, yva = cargar("val")
    Xte, yte = cargar("test")
    enc = LabelEncoder().fit(np.concatenate([ytr, yva, yte]))
    ytr, yva, yte = enc.transform(ytr), enc.transform(yva), enc.transform(yte)
    print(f"Features por video: {Xtr.shape[1]}  |  train {len(ytr)}, val {len(yva)}, test {len(yte)}  "
          f"({time.time() - t0:.1f}s)")

    # Búsqueda pequeña de hiperparámetros con val.
    mejor, mejor_cfg = -1, None
    for max_features in ("sqrt", 0.05):
        for min_samples_leaf in (1, 2):
            cfg = dict(n_estimators=300, max_features=max_features, min_samples_leaf=min_samples_leaf)
            m = RandomForestClassifier(**cfg, n_jobs=-1, random_state=SEMILLA, class_weight="balanced")
            m.fit(Xtr, ytr)
            acc = accuracy_score(yva, m.predict(Xva))
            print(f"  val {acc:6.1%}  <- {cfg}")
            if acc > mejor:
                mejor, mejor_cfg = acc, cfg

    # Modelo final: train + val, evaluado una sola vez en test.
    print(f"Mejor config: {mejor_cfg}. Reentrenando con train+val...")
    final = RandomForestClassifier(**mejor_cfg, n_jobs=-1, random_state=SEMILLA, class_weight="balanced")
    final.fit(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva]))
    res = {"config": mejor_cfg, "val_busqueda_top1": round(float(mejor), 4)}
    print("Resultados del modelo final:")
    res["train"] = evaluar(final, Xtr, ytr, "train")
    res["test"] = evaluar(final, Xte, yte, "test")

    joblib.dump({
        "modelo": final,
        "encoder": enc,
        "extractor": "scripts/entrenar_random_forest.py:video_features",
        "entrada": "array (N, 30, 225) de landmarks como en output/landmarks_*.npz",
        "sklearn_version": sklearn.__version__,
        "resultados": res,
    }, OUT / "random_forest_palabras.joblib", compress=3)
    (OUT / "resultados_random_forest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Guardado en output/random_forest_palabras.joblib  ({time.time() - t0:.0f}s en total)")


if __name__ == "__main__":
    main()
