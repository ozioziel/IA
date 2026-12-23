# Muestra las columnas y las palabras con mas videos de los CSV que trae el ZIP.
# Uso: python 03_revisar_csv_del_zip.py

import zipfile
import pandas as pd
with zipfile.ZipFile("ASL_Citizen.zip") as z:
    for archivo in z.namelist():
        if archivo.lower().endswith(".csv"):
            print("\nARCHIVO:", archivo)
            with z.open(archivo) as f:
                df = pd.read_csv(f)
            print("Dimensiones:", df.shape)
            print("Columnas:", df.columns.tolist())
            print(df.head().to_string(index=False))
            if "Gloss" in df.columns:
                print("Cantidad de señas:", df["Gloss"].nunique())
                print("\nSeñas con más muestras:")
                print(df["Gloss"].value_counts().head(30))
