# Servidor: versión 1 (100 palabras)

Servidor Oracle Cloud: Ubuntu 20.04, ARM64, 2 núcleos, 11 GiB de RAM. La IP y la llave no se incluyen; `IP_DEL_SERVIDOR` y `RUTA_DE_LA_LLAVE` son marcadores.

El ZIP de videos pesa 43 GB. En el servidor se sacan los puntos del cuerpo y a la laptop solo se traen esos puntos (unos 65 MB). El entrenamiento no se hizo en el servidor.

## 1. Preparar carpetas

```bash
mkdir -p ~/datasets/asl-citizen && cd ~/datasets/asl-citizen
mkdir -p scripts output logs
tmux new -s asl
```

`tmux` deja el proceso corriendo aunque se cierre la conexión (salir: Ctrl+B y luego D; volver: `tmux attach -t asl`).

## 2. Descargar ASL Citizen

```bash
wget -c --limit-rate=20m https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip
```

No se descomprime: el extractor lee los videos uno por uno desde el ZIP.

## 3. Instalar Python 3.11 y librerías

```bash
curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$PWD/.tools" sh
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
.tools/uv python install 3.11
.tools/uv venv --python 3.11 .venv
source .venv/bin/activate
.tools/uv pip install --only-binary=:all: "mediapipe==0.10.18" "numpy==1.26.4" \
    "opencv-contrib-python==4.11.0.86" pandas tqdm psutil
sudo apt-get install --no-install-recommends libgl1 libglib2.0-0
```

La última línea corrige el error `ImportError: libGL.so.1`.

## 4. Subir el extractor (desde la laptop)

```cmd
scp -i "RUTA_DE_LA_LLAVE" extraer_landmarks_asl.py ubuntu@IP_DEL_SERVIDOR:/home/ubuntu/datasets/asl-citizen/scripts/
```

## 5. Extraer los puntos

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 python -u scripts/extraer_landmarks_asl.py 2>&1 | tee -a logs/procesamiento.log
```

El script elige las 100 palabras con más videos de entrenamiento, toma 30 fotogramas de cada video y guarda 75 puntos por fotograma (21 de cada mano y 33 del cuerpo). Si se corta, al volver a ejecutarlo continúa donde quedó.

Salida obtenida:

```text
3469/3469 [2:04:50<00:00, 2.16s/video, errores=11, ok=3458]
landmarks_train.npz: 1799 videos, 100 clases, 33.7 MB
landmarks_val.npz: 366 videos, 100 clases, 6.8 MB
landmarks_test.npz: 1293 videos, 100 clases, 24.1 MB
```

Los 11 videos con error están en `errores.jsonl`.

## 6. Traer los resultados a la laptop

Los archivos se trajeron en `asl_citizen_100_landmarks.tar.gz`. El comando exacto no quedó registrado; este es equivalente:

```cmd
scp -i "RUTA_DE_LA_LLAVE" ubuntu@IP_DEL_SERVIDOR:/home/ubuntu/datasets/asl-citizen/output/landmarks_*.npz .
```
