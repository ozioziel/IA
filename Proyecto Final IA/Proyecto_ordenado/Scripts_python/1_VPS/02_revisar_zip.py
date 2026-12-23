# Cuenta los archivos del ZIP de ASL Citizen sin descomprimirlo.
# Uso: python 02_revisar_zip.py   (en la carpeta donde esta ASL_Citizen.zip)

import zipfile
from collections import Counter
with zipfile.ZipFile("ASL_Citizen.zip") as z:
    archivos = z.namelist()
    print("Total de archivos:", len(archivos))
    print("\nTipos de archivos:")
    print(Counter(a.rsplit(".", 1)[-1] for a in archivos))
    print("\nArchivos CSV:")
    for a in archivos:
        if a.endswith(".csv"):
            print(a)
    print("\nPrimeros 15 archivos:")
    print("\n".join(archivos[:15]))
