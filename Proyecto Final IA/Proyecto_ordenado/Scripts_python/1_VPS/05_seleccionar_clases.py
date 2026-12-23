# Elige las 100 palabras con mas videos de entrenamiento.
# Uso: python 05_seleccionar_clases.py

import zipfile
import pandas as pd
from pathlib import Path

CANTIDAD_CLASES = 100
Path("output").mkdir(exist_ok=True)
datasets = []
with zipfile.ZipFile("ASL_Citizen.zip") as z:
    for split in ["train", "val", "test"]:
        ruta = f"ASL_Citizen/splits/{split}.csv"
        with z.open(ruta) as archivo:
            df = pd.read_csv(archivo)
        df["split"] = split
        datasets.append(df)
        print(f"{split}: {len(df)} videos")
metadata = pd.concat(datasets, ignore_index=True)
print("\nColumnas:", metadata.columns.tolist())
print("Total de videos:", len(metadata))
print("Total de clases:", metadata["Gloss"].nunique())
resumen = pd.crosstab(metadata["Gloss"], metadata["split"])
resumen["total"] = resumen.sum(axis=1)
candidatas = resumen[(resumen["train"] > 0) & (resumen["val"] > 0) & (resumen["test"] > 0)]
seleccionadas = candidatas.sort_values("train", ascending=False).head(CANTIDAD_CLASES)
metadata_100 = metadata[metadata["Gloss"].isin(seleccionadas.index)].copy()
resumen.to_csv("output/vocabulario.csv")
seleccionadas.to_csv("output/clases_100.csv")
metadata_100.to_csv("output/metadata_100.csv", index=False)
print("\n========== CLASES SELECCIONADAS ==========")
print(seleccionadas.to_string())
print("\n========== RESULTADOS ==========")
print("Clases:", len(seleccionadas))
print("Videos seleccionados:", len(metadata_100))
print(metadata_100["split"].value_counts())
print("\nArchivos generados correctamente")
