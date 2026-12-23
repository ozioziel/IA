# Muestra las dimensiones de los archivos que genero el extractor.
# Uso: python 07_revisar_resultado.py

import numpy as np
for split in ["train", "val", "test"]:
    print("\n==========", split.upper(), "==========")
    with np.load(f"output/landmarks_{split}.npz") as datos:
        for clave in datos.files:
            print(clave, datos[clave].shape, datos[clave].dtype)
