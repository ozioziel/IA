# Cuenta cuantos videos tiene cada palabra en train, val y test.
# Uso: python 04_analizar_dataset.py

import zipfile
import pandas as pd
from pathlib import Path

Path("output").mkdir(exist_ok=True)
datasets = []
with zipfile.ZipFile("ASL_Citizen.zip") as z:
    for split in ["train", "val", "test"]:
        ruta = next(a for a in z.namelist() if a.endswith(f"/splits/{split}.csv"))
        with z.open(ruta) as archivo:
            df = pd.read_csv(archivo)
        df["split"] = split
        datasets.append(df)
        print(f"\n{split.upper()}")
        print("Videos:", len(df))
        print("Columnas:", df.columns.tolist())
        print(df.head())
df = pd.concat(datasets, ignore_index=True)
print("\nTOTAL DE VIDEOS:", len(df))
print("TOTAL DE SEÑAS:", df["Gloss"].nunique())
resumen = pd.crosstab(df["Gloss"], df["split"])
resumen["total"] = resumen.sum(axis=1)
resumen = resumen.sort_values("train", ascending=False)
resumen.to_csv("output/vocabulario.csv")
df.to_csv("output/metadata.csv", index=False)
print("\n100 SEÑAS CON MAS MUESTRAS DE ENTRENAMIENTO:")
print(resumen.head(100).to_string())
