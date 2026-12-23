# Parte 1 del generador: secciones 1 a 10
CELDAS = []


def md(texto):
    CELDAS.append(('markdown', texto.strip('\n')))


def code(texto):
    CELDAS.append(('code', texto.strip('\n')))


md(r'''
# SonicMood: reconocimiento de emociones musicales con Machine Learning

**Proyecto Final - Inteligencia Artificial**

Docente: MSc. Paola Alejandra Carranza Bravo

Estudiante: _[completar]_

Fecha: _[completar]_
''')

md(r'''
## 1. Introducción

La música transmite emociones que cambian a lo largo de una canción. En este proyecto entrenamos modelos de aprendizaje supervisado que reconocen esas emociones a partir de fragmentos cortos de audio.

El modelo final servirá después para un visualizador musical que cambia de colores según la emoción detectada en tiempo real.
''')

md(r'''
## 2. Objetivo general

Desarrollar un modelo de clasificación supervisada que reconozca cuatro estados emocionales en fragmentos musicales de pocos segundos, usando las anotaciones de valencia y activación del dataset DEAM.
''')

md(r'''
## 3. Objetivos específicos

- Analizar la estructura y calidad de las anotaciones, características y audios de DEAM.
- Construir cuatro clases emocionales a partir de la valencia y la activación.
- Extraer características acústicas por ventanas que también se puedan calcular en tiempo real.
- Entrenar y comparar modelos vistos en la materia: Perceptrón, KNN, Naive Bayes, Árbol de decisión, Random Forest y redes neuronales MLP.
- Probar técnicas no supervisadas (K-Means, clustering jerárquico, PCA y Apriori) para entender mejor los datos.
- Seleccionar el mejor modelo con datos de validación y evaluarlo una sola vez con datos de prueba.
- Exportar el modelo y su configuración para usarlos en una aplicación de escritorio.
''')

md(r'''
## 4. Justificación

Reconocer emociones en música tiene aplicaciones en recomendación musical, musicoterapia y experiencias visuales. Además, es un problema real con datos ruidosos y subjetivos, por lo que sirve para aplicar con cuidado todo el proceso de Machine Learning: análisis de datos, preprocesamiento, comparación de modelos y evaluación sin fuga de información.
''')

md(r'''
## 5. Descripción del problema

Es un problema de **clasificación supervisada multiclase**.

- **Entrada:** una ventana de audio de pocos segundos (por ejemplo, los últimos 5 segundos).
- **Salida:** la probabilidad de cada una de cuatro emociones.

Las cuatro clases se construyen con el modelo circunplejo de valencia y activación (arousal):

| Emoción | Valencia | Activación | Color |
|---|---|---|---|
| Euforia | Alta | Alta | `#EAB308` |
| Tensión | Baja | Alta | `#EF4444` |
| Melancolía | Baja | Baja | `#3B82F6` |
| Serenidad | Alta | Baja | `#22C55E` |

Estas cuatro clases las definimos nosotros a partir de las anotaciones. **No son categorías originales de DEAM.**

Como la aplicación final trabajará en tiempo real, el modelo solo puede usar el audio disponible hasta el instante de predicción.
''')

md(r'''
## 6. Descripción del dataset

Usamos **DEAM** (MediaEval Database for Emotional Analysis in Music), de la Universidad de Ginebra: https://cvml.unige.ch/databases/DEAM/

Según el manual oficial:

- Tiene 1802 piezas musicales libres de regalías (freemusicarchive.org, jamendo.com y MedleyDB).
- Las canciones 1 a 2000 (ediciones 2013 y 2014) son fragmentos de 45 segundos tomados de un punto aleatorio de la canción. Las canciones 2001 a 2058 (edición 2015) son canciones completas.
- Los audios están en MP3 a 44100 Hz.
- **Anotaciones dinámicas:** valencia y activación promedio entre anotadores, de -1 a +1, a 2 Hz (cada 0.5 s). Excluyen los primeros 15 segundos porque al inicio las anotaciones son inestables.
- **Anotaciones estáticas:** valoración de toda la canción en una escala de 1 a 9.
- **Características:** calculadas con openSMILE en ventanas de 500 ms.
- **Licencia:** Creative Commons No Comercial (BY-NC), para uso académico sin fines de lucro.

Archivos utilizados: `DEAM_Annotations.zip`, `features.zip` y `DEAM_audio.zip`.
''')

md(r'''
## 7. Importación de librerías

Primero instalamos las librerías que no vienen en Google Colab. Así el notebook se puede ejecutar desde cero.
''')

code(r'''
import importlib, subprocess, sys

def instalar_si_falta(modulo, paquete=None):
    try:
        importlib.import_module(modulo)
    except ImportError:
        print('Instalando', paquete or modulo, '...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', paquete or modulo], check=True)

for modulo in ['librosa', 'soundfile', 'mlxtend', 'seaborn', 'pyarrow', 'joblib']:
    instalar_si_falta(modulo)
''')

code(r'''
import os, io, re, json, time, copy, zipfile, shutil, warnings, platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import librosa
import librosa.display
import soundfile as sf
import sklearn
from IPython.display import display, Audio

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, RandomizedSearchCV
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import Perceptron
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report, log_loss,
                             silhouette_score, adjusted_rand_score)
from scipy.cluster.hierarchy import dendrogram, linkage
from mlxtend.frequent_patterns import apriori, association_rules

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
pd.set_option('display.max_columns', 40)
plt.rcParams['figure.dpi'] = 100
sns.set_style('whitegrid')

SEMILLA = 42
np.random.seed(SEMILLA)
print('Python', platform.python_version(), '| scikit-learn', sklearn.__version__, '| librosa', librosa.__version__)
''')

md(r'''
### Configuración del proyecto

En Colab, el dataset se guarda en el almacenamiento temporal (`/content/DEAM`). **Los archivos de DEAM no hace falta subirlos a mano:** la celda de descarga los obtiene de la página oficial.

Lo único que conviene subir es **`SonicMood_Dataset.zip`**, nuestro dataset ya unido y procesado (panel de archivos de Colab o `MyDrive/SonicMood`). Si no está, el notebook lo vuelve a calcular desde los audios, pero tarda cerca de una hora.

El almacenamiento temporal se borra al cerrar la sesión. Por eso usamos Google Drive solo para guardar los resultados intermedios (cache), que son los que más tardan en calcularse. Si no quieres usar Drive, cambia `USAR_GOOGLE_DRIVE` a `False`.
''')

code(r'''
EN_COLAB = 'google.colab' in sys.modules
USAR_GOOGLE_DRIVE = True

if EN_COLAB and USAR_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    CARPETA_DRIVE = Path('/content/drive/MyDrive/SonicMood')
else:
    CARPETA_DRIVE = None
carpeta_por_defecto = '/content/DEAM' if EN_COLAB else '.'

# Se pueden cambiar estas rutas si los archivos están en otro lugar
CARPETA_DATOS = Path(os.environ.get('SONICMOOD_DATOS', carpeta_por_defecto))
CARPETA_AUDIO = Path(os.environ.get('SONICMOOD_AUDIO', CARPETA_DATOS))
CARPETA_CACHE = Path(os.environ.get('SONICMOOD_CACHE', (CARPETA_DRIVE or CARPETA_DATOS) / 'cache_sonicmood'))
CARPETA_TRABAJO = Path('/content/sonicmood_trabajo' if EN_COLAB else 'trabajo_local')
CARPETA_SALIDA = Path('SonicMood_Modelo_Final')

# MODO_RAPIDO reduce las búsquedas de hiperparámetros (solo para pruebas)
MODO_RAPIDO = os.environ.get('SONICMOOD_RAPIDO', '0') == '1'
NUCLEOS = -1

for carpeta in [CARPETA_DATOS, CARPETA_CACHE, CARPETA_TRABAJO, CARPETA_SALIDA]:
    carpeta.mkdir(parents=True, exist_ok=True)
print('Datos:', CARPETA_DATOS.resolve())
print('Cache:', CARPETA_CACHE.resolve())
print('Modo rápido:', MODO_RAPIDO)
''')

md(r'''
### Dataset unificado

`SonicMood_Dataset.zip` se creó con el script `crear_dataset.py`. Une por `song_id` las anotaciones, las características calculadas desde los MP3 y los metadatos (artista, título y género).

- `canciones.csv`: una fila por canción, con su grupo y su partición.
- `ventanas_1s`, `3s`, `5s` y `10s.parquet`: una fila por cada instante anotado, con 215 características y su emoción.
- `audio_ejemplos/`: algunas canciones para escuchar y probar el modelo.
''')

code(r'''
def localizar_dataset():
    for base in [CARPETA_DATOS, CARPETA_DRIVE, Path('/content'), Path('.')]:
        if base is None:
            continue
        if (base / 'dataset_sonicmood' / 'ventanas_10s.parquet').exists():
            return base / 'dataset_sonicmood'
        archivo = base / 'SonicMood_Dataset.zip'
        if archivo.exists():
            assert zipfile.is_zipfile(archivo), f'{archivo} está incompleto: espera a que termine de subirse y repite esta celda.'
            zipfile.ZipFile(archivo).extractall(CARPETA_TRABAJO)
            return CARPETA_TRABAJO / 'dataset_sonicmood'
    return None

CARPETA_DATASET = localizar_dataset()
if CARPETA_DATASET is not None:
    metadatos = pd.read_csv(CARPETA_DATASET / 'canciones.csv')
    print('Dataset unificado encontrado:', len(metadatos), 'canciones')
    display(metadatos.head())
else:
    metadatos = None
    print('No se encontró SonicMood_Dataset.zip: las características se calcularán desde los audios (cerca de 1 hora).')
''')

md(r'''
### Descarga de los archivos originales de DEAM

Los archivos originales se usan en el EDA. Los descargamos desde la página oficial, o los copiamos desde `MyDrive/SonicMood` si ya están ahí. Los MP3 (1.3 GB) solo se descargan si no tenemos el dataset unificado, porque este ya trae las características y algunas canciones de ejemplo.
''')

code(r'''
import urllib.request

DESCARGAR_DATASET = EN_COLAB      # en una computadora local se usan los archivos que ya están en la carpeta
URL_DEAM = 'https://cvml.unige.ch/databases/DEAM/'

def descargar(url, destino):
    temporal = destino.with_name(destino.name + '.part')
    with urllib.request.urlopen(url, timeout=120) as respuesta, open(temporal, 'wb') as salida:
        total, leido, aviso = int(respuesta.headers['Content-Length']), 0, 0
        while bloque := respuesta.read(1 << 20):
            salida.write(bloque)
            leido += len(bloque)
            if leido / total >= aviso:
                print(f'  {leido / total:4.0%} de {total / 1e6:.0f} MB')
                aviso += 0.25
    assert leido == total, 'La descarga quedó incompleta, vuelve a ejecutar esta celda.'
    temporal.rename(destino)          # solo toma el nombre final si se descargó completo

if DESCARGAR_DATASET:
    archivos_deam = ['DEAM_Annotations.zip', 'features.zip'] + (['DEAM_audio.zip'] if CARPETA_DATASET is None else [])
    for nombre in archivos_deam:
        destino = CARPETA_DATOS / nombre
        if destino.exists():
            print(nombre, 'ya está disponible.')
        elif CARPETA_DRIVE and (CARPETA_DRIVE / nombre).exists():
            print('Copiando', nombre, 'desde Drive...')
            shutil.copy(CARPETA_DRIVE / nombre, destino)
        else:
            print('Descargando', nombre, '...')
            descargar(URL_DEAM + nombre, destino)
''')

md(r'''
Definimos las emociones y sus colores una sola vez para usarlos igual en todo el notebook.
''')

code(r'''
EMOCIONES = ['Euforia', 'Tensión', 'Melancolía', 'Serenidad']
COLORES = {'Euforia': '#EAB308', 'Tensión': '#EF4444', 'Melancolía': '#3B82F6', 'Serenidad': '#22C55E'}
COLOR_NEUTRAL = '#9CA3AF'
PALETA = [COLORES[e] for e in EMOCIONES]

fig, ax = plt.subplots(figsize=(7, 1))
for i, e in enumerate(EMOCIONES):
    ax.add_patch(plt.Rectangle((i, 0), 1, 1, color=COLORES[e]))
    ax.text(i + 0.5, 0.5, e, ha='center', va='center', color='white', fontweight='bold')
ax.set_xlim(0, 4); ax.axis('off'); plt.show()
''')

md(r'''
## 8. Carga de datos

Buscamos los archivos dentro de la carpeta de datos. Si están comprimidos, los descomprimimos una sola vez.
''')

code(r'''
def buscar_archivo(nombre, carpetas):
    for carpeta in carpetas:
        encontrados = sorted(Path(carpeta).rglob(nombre)) if Path(carpeta).exists() else []
        if encontrados:
            return encontrados[0]
    return None

# Anotaciones: carpeta descomprimida o zip
archivo_estatico = buscar_archivo('static_annotations_averaged_songs_1_2000.csv', [CARPETA_DATOS, CARPETA_TRABAJO])
if archivo_estatico is None:
    zip_anotaciones = buscar_archivo('DEAM_Annotations.zip', [CARPETA_DATOS])
    assert zip_anotaciones is not None, 'No se encontró DEAM_Annotations.zip en ' + str(CARPETA_DATOS)
    print('Descomprimiendo', zip_anotaciones.name)
    zipfile.ZipFile(zip_anotaciones).extractall(CARPETA_TRABAJO)
    archivo_estatico = buscar_archivo('static_annotations_averaged_songs_1_2000.csv', [CARPETA_TRABAJO])

CARPETA_ANOTACIONES = archivo_estatico.parent.parent.parent      # .../annotations
CARPETA_PROMEDIO = CARPETA_ANOTACIONES / 'annotations averaged per song'
CARPETA_POR_ANOTADOR = CARPETA_ANOTACIONES / 'annotations per each rater'
print('Anotaciones en:', CARPETA_ANOTACIONES)
for archivo in sorted(CARPETA_PROMEDIO.rglob('*.csv')):
    print('  ', archivo.relative_to(CARPETA_ANOTACIONES), '|', round(archivo.stat().st_size / 1024), 'KB')
''')

code(r'''
# Características de openSMILE: se leen directamente del zip para no ocupar espacio extra
zip_features = buscar_archivo('features.zip', [CARPETA_DATOS])
carpeta_features = None
if zip_features is None:
    muestra = buscar_archivo('2.csv', [CARPETA_DATOS])
    carpeta_features = muestra.parent if muestra is not None else None
print('features.zip:', zip_features, '| carpeta:', carpeta_features)

# Audio: carpeta con MP3 o zip que se descomprime en el disco local de Colab
def preparar_audio():
    if CARPETA_DATASET is not None:      # basta con las canciones de ejemplo del dataset unificado
        return {int(p.stem): p for p in (CARPETA_DATASET / 'audio_ejemplos').glob('*.mp3')}
    archivos = sorted(CARPETA_AUDIO.rglob('*.mp3')) if CARPETA_AUDIO.exists() else []
    if not archivos:
        archivos = sorted((CARPETA_TRABAJO / 'audio').rglob('*.mp3'))
    if not archivos:
        zips = [z for z in CARPETA_DATOS.glob('*.zip') if 'audio' in z.name.lower()]
        if zips:
            print('Descomprimiendo', zips[0].name, '(puede tardar 1 o 2 minutos)...')
            zipfile.ZipFile(zips[0]).extractall(CARPETA_TRABAJO / 'audio')
            archivos = sorted((CARPETA_TRABAJO / 'audio').rglob('*.mp3'))
    return {int(p.stem): p for p in archivos if p.stem.isdigit()}

rutas_audio = preparar_audio()
print('Archivos de audio encontrados:', len(rutas_audio))
if not rutas_audio:
    print('ATENCIÓN: no hay audio. Descarga DEAM_audio.zip y colócalo en', CARPETA_DATOS)
''')

md(r'''
### Anotaciones dinámicas

Cada fila es una canción y cada columna es un instante (`sample_15000ms` = segundo 15). Las convertimos a formato largo: una fila por canción e instante.
''')

code(r'''
carpeta_dinamica = CARPETA_PROMEDIO / 'dynamic (per second annotations)'
arousal_ancho = pd.read_csv(carpeta_dinamica / 'arousal.csv')
valence_ancho = pd.read_csv(carpeta_dinamica / 'valence.csv')
print('arousal.csv:', arousal_ancho.shape, '| valence.csv:', valence_ancho.shape)
display(arousal_ancho.iloc[:5, :8])
''')

code(r'''
def a_formato_largo(tabla, nombre):
    largo = tabla.melt(id_vars='song_id', var_name='columna', value_name=nombre)
    largo['tiempo_s'] = largo['columna'].str.extract(r'(\d+)ms')[0].astype(int) / 1000
    return largo.drop(columns='columna')

anot_arousal = a_formato_largo(arousal_ancho, 'arousal').dropna()
anot_valence = a_formato_largo(valence_ancho, 'valence').dropna()
anotaciones = anot_valence.merge(anot_arousal, on=['song_id', 'tiempo_s'], how='outer')
anotaciones = anotaciones.sort_values(['song_id', 'tiempo_s']).reset_index(drop=True)
print('Instantes anotados:', len(anotaciones))
display(anotaciones.head())
''')

md(r'''
### Anotaciones estáticas

Hay dos archivos con columnas diferentes. Revisamos sus nombres antes de unirlos (algunos tienen espacios al inicio).
''')

code(r'''
carpeta_estatica = CARPETA_PROMEDIO / 'song_level'
estatica_1 = pd.read_csv(carpeta_estatica / 'static_annotations_averaged_songs_1_2000.csv')
estatica_2 = pd.read_csv(carpeta_estatica / 'static_annotations_averaged_songs_2000_2058.csv')
print('Columnas archivo 1:', list(estatica_1.columns))
print('Columnas archivo 2:', list(estatica_2.columns))
estatica_1.columns = estatica_1.columns.str.strip()
estatica_2.columns = estatica_2.columns.str.strip()
columnas_comunes = ['song_id', 'valence_mean', 'valence_std', 'arousal_mean', 'arousal_std']
estaticas = pd.concat([estatica_1[columnas_comunes], estatica_2[columnas_comunes]], ignore_index=True)
print('Anotaciones estáticas:', estaticas.shape)
display(estaticas.head())
''')

md(r'''
### Características precalculadas de openSMILE

Cada archivo `features/<song_id>.csv` usa `;` como separador. Cada fila es una ventana de 500 ms y la primera columna (`frameTime`) es el tiempo.

Leer los 1802 archivos tarda unos minutos, por eso guardamos el resultado en un archivo Parquet. Solo guardamos los instantes hasta la última anotación de cada canción, que es lo que necesitamos.
''')

code(r'''
ultimo_tiempo = anotaciones.groupby('song_id')['tiempo_s'].max()

def leer_csv_features(song_id):
    if zip_features is not None:
        with zipfile.ZipFile(zip_features) as z:
            return pd.read_csv(io.BytesIO(z.read(f'features/{song_id}.csv')), sep=';')
    return pd.read_csv(carpeta_features / f'{song_id}.csv', sep=';')

archivo_cache_deam = CARPETA_CACHE / 'features_deam.parquet'
archivo_resumen_deam = CARPETA_CACHE / 'features_deam_resumen.csv'
if archivo_cache_deam.exists() and archivo_resumen_deam.exists():
    features_deam = pd.read_parquet(archivo_cache_deam)
    resumen_deam = pd.read_csv(archivo_resumen_deam)
    print('Características DEAM cargadas desde cache:', features_deam.shape)
else:
    if zip_features is not None:
        with zipfile.ZipFile(zip_features) as z:
            ids_features = sorted(int(Path(n).stem) for n in z.namelist() if n.endswith('.csv'))
    else:
        ids_features = sorted(int(p.stem) for p in carpeta_features.glob('*.csv'))
    partes, resumen = [], []
    inicio = time.time()
    for i, sid in enumerate(ids_features):
        tabla = leer_csv_features(sid)
        resumen.append({'song_id': sid, 'filas': len(tabla), 'tiempo_max': tabla['frameTime'].max(),
                        'paso': tabla['frameTime'].diff().median(),
                        'nulos': int(tabla.isna().sum().sum()),
                        'infinitos': int(np.isinf(tabla.select_dtypes('number')).sum().sum())})
        if sid in ultimo_tiempo.index:
            tabla = tabla[tabla['frameTime'] < ultimo_tiempo[sid]].copy()
            tabla.insert(0, 'song_id', sid)
            partes.append(tabla.astype({c: 'float32' for c in tabla.columns[2:]}))
        if (i + 1) % 300 == 0:
            print(f'  {i + 1}/{len(ids_features)} archivos leídos ({time.time() - inicio:.0f} s)')
    features_deam = pd.concat(partes, ignore_index=True)
    resumen_deam = pd.DataFrame(resumen)
    features_deam.to_parquet(archivo_cache_deam)
    resumen_deam.to_csv(archivo_resumen_deam, index=False)
    print('Características DEAM guardadas en cache:', features_deam.shape)

COLUMNAS_DEAM = [c for c in features_deam.columns if c not in ('song_id', 'frameTime')]
''')

md(r'''
## 9. Análisis exploratorio de datos (EDA)

### 9.1 Cantidad de datos y dimensiones

Primero revisamos la cantidad de datos que tenemos.
''')

code(r'''
ids_dinamicas = set(anotaciones['song_id'])
ids_estaticas = set(estaticas['song_id'])
ids_features = set(resumen_deam['song_id'])
ids_audio = set(rutas_audio) if CARPETA_DATASET is None else set(metadatos['song_id'])

print('Canciones con anotaciones dinámicas:', len(ids_dinamicas))
print('Canciones con anotaciones estáticas:', len(ids_estaticas))
print('Canciones con características openSMILE:', len(ids_features))
print('Canciones con archivo de audio:', len(ids_audio))
print('Instantes anotados (fragmentos de 0.5 s):', len(anotaciones))
print('Dimensión de la tabla de características DEAM:', features_deam.shape)
print('Cantidad de características acústicas DEAM:', len(COLUMNAS_DEAM))
''')

md(r'''
### 9.2 Columnas, tipos y primeros registros
''')

code(r'''
print('Tipos de datos de las anotaciones:')
print(anotaciones.dtypes)
print()
print('Tipos de datos de las características DEAM:')
print(features_deam.dtypes.value_counts())
display(features_deam.iloc[:5, :8])
''')

md(r'''
Los nombres de las características siguen el formato de openSMILE: `<descriptor>_sma[_de]_<funcional>`.

- `sma`: el descriptor está suavizado con media móvil.
- `_de`: es la derivada (delta) del descriptor.
- `amean` y `stddev`: media y desviación dentro de cada ventana de 500 ms.

Agrupamos las columnas por familia para entender qué información contienen.
''')

code(r'''
def familia_deam(columna):
    base = columna.replace('_sma_de', '').replace('_sma', '')
    base = re.sub(r'_(amean|stddev)$', '', base)
    base = re.sub(r'\[\d+\]', '', base)
    return base.replace('pcm_fftMag_', '').replace('pcm_', '')

familias = pd.Series([familia_deam(c) for c in COLUMNAS_DEAM]).value_counts()
print('Familias de descriptores:', len(familias))
display(familias.to_frame('columnas'))
''')

md(r'''
Las características DEAM incluyen MFCC, energía RMS, ZCR, pitch (F0), voz (jitter, shimmer, HNR), bandas espectrales y descriptores espectrales (centroide, entropía, flujo, roll-off, etc.). **No incluyen chroma, contraste espectral, ancho de banda ni tempo.** Esto lo tomamos en cuenta en la ingeniería de características.
''')

md(r'''
### 9.3 Estadísticas descriptivas de las anotaciones
''')

code(r'''
display(anotaciones[['valence', 'arousal']].describe().T)
display(estaticas[['valence_mean', 'arousal_mean', 'valence_std', 'arousal_std']].describe().T)
''')

md(r'''
Verificamos la escala real: las anotaciones dinámicas están entre -1 y 1, y las estáticas entre 1 y 9. Por eso el punto neutral es **0** en las dinámicas y **5** en las estáticas.
''')

md(r'''
### 9.4 Duración de las canciones y anotaciones por canción
''')

code(r'''
por_cancion = anotaciones.groupby('song_id').agg(inicio=('tiempo_s', 'min'), fin=('tiempo_s', 'max'),
                                                  instantes=('tiempo_s', 'size')).reset_index()
por_cancion['tipo'] = np.where(por_cancion['song_id'] > 2000, 'Canción completa (2015)', 'Fragmento 45 s (2013-2014)')
display(por_cancion.groupby('tipo')[['inicio', 'fin', 'instantes']].describe().T.round(1))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].hist(por_cancion['instantes'], bins=50, color='gray')
axes[0].set_title('Instantes anotados por canción'); axes[0].set_xlabel('Instantes (cada 0.5 s)')
axes[1].hist(resumen_deam['tiempo_max'], bins=50, color='gray')
axes[1].set_title('Duración cubierta por las características DEAM'); axes[1].set_xlabel('Segundos')
plt.tight_layout(); plt.show()
''')

md(r'''
La mayoría de canciones tienen 60 instantes anotados (del segundo 15 al 44.5). Las canciones completas tienen muchas más anotaciones, así que una sola de ellas aporta tantos ejemplos como varios fragmentos. Esto es importante al dividir los datos.
''')

md(r'''
### 9.5 Inventario y estado de los archivos de audio

Revisamos la duración, frecuencia de muestreo y canales de cada MP3. Si un archivo no se puede leer, lo marcamos como dañado.
''')

code(r'''
archivo_inventario = CARPETA_CACHE / 'inventario_audio.csv'

def revisar_audio(song_id, ruta):
    try:
        info = sf.info(str(ruta))
        return {'song_id': song_id, 'duracion_s': info.duration, 'frecuencia_hz': info.samplerate,
                'canales': info.channels, 'error': ''}
    except Exception:
        try:
            return {'song_id': song_id, 'duracion_s': librosa.get_duration(path=str(ruta)),
                    'frecuencia_hz': librosa.get_samplerate(str(ruta)), 'canales': np.nan, 'error': ''}
        except Exception as e:
            return {'song_id': song_id, 'duracion_s': np.nan, 'frecuencia_hz': np.nan,
                    'canales': np.nan, 'error': str(e)[:100]}

if CARPETA_DATASET is not None:           # la ficha de cada MP3 se guardó al crear el dataset
    inventario_audio = metadatos[['song_id', 'duracion_s', 'frecuencia_hz', 'canales', 'error']].fillna({'error': ''})
elif archivo_inventario.exists():
    inventario_audio = pd.read_csv(archivo_inventario).fillna({'error': ''})
else:
    inventario_audio = pd.DataFrame([revisar_audio(s, r) for s, r in rutas_audio.items()])
    inventario_audio.to_csv(archivo_inventario, index=False)

if len(inventario_audio):
    print('Archivos dañados o ilegibles:', (inventario_audio['error'] != '').sum())
    display(inventario_audio[['duracion_s', 'frecuencia_hz', 'canales']].describe().T.round(2))
    print('Frecuencias de muestreo:', inventario_audio['frecuencia_hz'].value_counts().to_dict())
    print('Canales:', inventario_audio['canales'].value_counts().to_dict())
''')

md(r'''
### 9.6 Correspondencia entre anotaciones, características y audio

Comprobamos que cada canción anotada tenga características y audio, y que la duración del audio cubra todas sus anotaciones.
''')

code(r'''
print('Anotadas sin características DEAM:', sorted(ids_dinamicas - ids_features)[:10], len(ids_dinamicas - ids_features))
print('Características DEAM sin anotaciones:', len(ids_features - ids_dinamicas))
print('Anotadas sin audio:', len(ids_dinamicas - ids_audio))
print('Audio sin anotaciones:', len(ids_audio - ids_dinamicas))
print('Con anotación dinámica pero sin estática:', len(ids_dinamicas - ids_estaticas))
print('Pasos de tiempo en las características DEAM:', resumen_deam['paso'].round(3).value_counts().to_dict())

if len(inventario_audio):
    cruce = por_cancion.merge(inventario_audio, on='song_id').merge(resumen_deam, on='song_id')
    cruce['audio_cubre_anotaciones'] = cruce['duracion_s'] >= cruce['fin'] + 0.5
    print('Canciones cuyo audio cubre todas sus anotaciones:', cruce['audio_cubre_anotaciones'].sum(), 'de', len(cruce))
    plt.figure(figsize=(5, 4))
    plt.scatter(cruce['duracion_s'], cruce['tiempo_max'] + 0.5, s=8, alpha=0.5, color='gray')
    limite = cruce['duracion_s'].max()
    plt.plot([0, limite], [0, limite], 'k--', lw=1)
    plt.xlabel('Duración del MP3 (s)'); plt.ylabel('Duración según características DEAM (s)')
    plt.title('Correspondencia audio - características'); plt.show()

    # Solo son comparables en el tiempo si ambas duraciones coinciden (tolerancia de 3 s)
    alineada = (cruce['duracion_s'] - cruce['tiempo_max']).abs() <= 3
    IDS_ALINEADAS = set(cruce.loc[alineada, 'song_id'])
    print('Canciones con características oficiales alineadas con el MP3:', len(IDS_ALINEADAS), 'de', len(cruce))
''')

md(r'''
Los puntos sobre la diagonal son canciones cuyas características oficiales y MP3 duran lo mismo. Los puntos por encima revelan un problema: en 743 canciones (todas con `song_id` hasta 1000) las características se calcularon sobre la **canción completa**, mientras que el MP3 y las anotaciones corresponden a un fragmento de 45 s que empieza en otro punto de la canción.

En esas canciones, el segundo 20 de las características no es el segundo 20 de las anotaciones. Por eso, cuando comparamos las características oficiales con las anotaciones usamos solo las canciones alineadas. Nuestras características no tienen este problema porque se calculan desde el mismo MP3 que escucharon los anotadores.
''')

md(r'''
### 9.7 Valores nulos, infinitos y duplicados
''')

code(r'''
print('Nulos en anotaciones dinámicas:')
print(anotaciones.isna().sum())
print('Nulos en anotaciones estáticas:', int(estaticas.isna().sum().sum()))
print('Nulos en archivos de características DEAM:', int(resumen_deam['nulos'].sum()))
print('Infinitos en archivos de características DEAM:', int(resumen_deam['infinitos'].sum()))
print('Instantes duplicados (canción, tiempo):', anotaciones.duplicated(['song_id', 'tiempo_s']).sum())
print('Filas de características duplicadas exactas:', features_deam.duplicated(COLUMNAS_DEAM).sum())

# Canciones posiblemente repetidas: mismo promedio de características
huella = features_deam.groupby('song_id')[COLUMNAS_DEAM].mean().round(4)
repetidas = huella[huella.duplicated(keep=False)]
print('Canciones con características promedio idénticas a otra:', len(repetidas))

# Grupo de cada canción: las canciones repetidas comparten grupo
codigo_huella = pd.util.hash_pandas_object(huella, index=False)
grupo_cancion = codigo_huella.groupby(codigo_huella).transform(lambda s: s.index.min())
if len(repetidas):
    pares = estaticas[estaticas['song_id'].isin(repetidas.index)].assign(grupo=lambda d: d['song_id'].map(grupo_cancion))
    display(pares.sort_values(['grupo', 'song_id'])[['grupo', 'song_id', 'valence_mean', 'arousal_mean']])
''')

md(r'''
Los pocos instantes con nulos aparecen porque en algunas canciones completas la valencia tiene una anotación menos que la activación al final.

Al comparar la "huella" acústica promedio encontramos canciones repetidas con distinto `song_id`: sus características oficiales, calculadas sobre la canción completa, son idénticas. Los MP3 no son iguales: son fragmentos distintos, y por eso sus anotaciones también cambian. En tres de los cuatro pares los metadatos indican artistas distintos, lo que sugiere un error en el propio DEAM. No las eliminamos, pero en la división de datos cada par irá siempre a la misma partición para evitar fuga de información.
''')

md(r'''
### 9.8 Distribución de valencia y activación
''')

code(r'''
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].hist(anotaciones['valence'].dropna(), bins=60, color='#8B5CF6', alpha=0.8)
axes[0].axvline(0, color='k', ls='--'); axes[0].set_title('Valencia dinámica (-1 a 1)')
axes[1].hist(anotaciones['arousal'].dropna(), bins=60, color='#F97316', alpha=0.8)
axes[1].axvline(0, color='k', ls='--'); axes[1].set_title('Activación dinámica (-1 a 1)')
axes[2].hist(estaticas['valence_mean'], bins=30, alpha=0.6, label='Valencia', color='#8B5CF6')
axes[2].hist(estaticas['arousal_mean'], bins=30, alpha=0.6, label='Activación', color='#F97316')
axes[2].axvline(5, color='k', ls='--'); axes[2].set_title('Anotaciones estáticas (1 a 9)'); axes[2].legend()
plt.tight_layout(); plt.show()
print('Media valencia dinámica:', round(anotaciones['valence'].mean(), 3),
      '| Media activación dinámica:', round(anotaciones['arousal'].mean(), 3))
''')

md(r'''
Las dos distribuciones se concentran cerca de 0 y tienen una media ligeramente positiva. Eso significa que hay muchos instantes cerca del punto neutral y que habrá más ejemplos con valencia y activación altas.
''')

md(r'''
### 9.9 Mapa emocional de cuatro cuadrantes

Cada punto es un instante anotado. Los colores corresponden al cuadrante donde cae.
''')

code(r'''
def asignar_emocion(valencia, activacion, umbral_valencia=0.0, umbral_activacion=0.0):
    valencia, activacion = np.asarray(valencia), np.asarray(activacion)
    alta_v, alta_a = valencia >= umbral_valencia, activacion >= umbral_activacion
    return np.select([alta_v & alta_a, ~alta_v & alta_a, ~alta_v & ~alta_a],
                     ['Euforia', 'Tensión', 'Melancolía'], default='Serenidad')

muestra = anotaciones.dropna().sample(min(15000, len(anotaciones.dropna())), random_state=SEMILLA)
colores_muestra = [COLORES[e] for e in asignar_emocion(muestra['valence'], muestra['arousal'])]
plt.figure(figsize=(6.5, 6.5))
plt.scatter(muestra['valence'], muestra['arousal'], c=colores_muestra, s=4, alpha=0.4)
plt.axhline(0, color='k', lw=1); plt.axvline(0, color='k', lw=1)
for texto, x, y in [('Euforia', 0.5, 0.8), ('Tensión', -0.5, 0.8), ('Melancolía', -0.5, -0.8), ('Serenidad', 0.5, -0.8)]:
    plt.text(x, y, texto, ha='center', fontsize=12, fontweight='bold', color=COLORES[texto])
plt.xlim(-1, 1); plt.ylim(-1, 1); plt.xlabel('Valencia'); plt.ylabel('Activación')
plt.title('Mapa emocional (instantes anotados)'); plt.show()
''')

md(r'''
Los puntos forman una nube diagonal: cuando la activación sube, la valencia también tiende a subir. Por eso Tensión (valencia baja y activación alta) y Serenidad (valencia alta y activación baja) tienen menos ejemplos.
''')

code(r'''
print('Correlación valencia - activación (dinámica):', round(anotaciones[['valence', 'arousal']].corr().iloc[0, 1], 3))

# Relación entre anotación estática y promedio de la dinámica
promedio_dinamico = anotaciones.groupby('song_id')[['valence', 'arousal']].mean()
comparacion_va = estaticas.set_index('song_id').join(promedio_dinamico, how='inner')
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, dim, color in [(axes[0], 'valence', '#8B5CF6'), (axes[1], 'arousal', '#F97316')]:
    r = comparacion_va[[f'{dim}_mean', dim]].corr().iloc[0, 1]
    ax.scatter(comparacion_va[f'{dim}_mean'], comparacion_va[dim], s=6, alpha=0.5, color=color)
    ax.set_xlabel(f'{dim} estática (1-9)'); ax.set_ylabel(f'{dim} dinámica promedio (-1 a 1)')
    ax.set_title(f'{dim}: correlación = {r:.2f}')
plt.tight_layout(); plt.show()
''')

md(r'''
Comparamos la anotación de toda la canción con el promedio de sus anotaciones por instante. Si la correlación es alta, ambas formas de anotar son coherentes y podemos confiar en las anotaciones dinámicas para entrenar.
''')

md(r'''
### 9.10 Subjetividad de las anotaciones

DEAM incluye las anotaciones de cada persona (un archivo por canción, una fila por anotador; 1058 archivos incluyen además una columna `WorkerId`). Calculamos cuánto difieren los anotadores entre sí en cada instante (desviación estándar entre anotadores).
''')

code(r'''
archivo_subjetividad = CARPETA_CACHE / 'subjetividad_anotadores.csv'
if archivo_subjetividad.exists():
    subjetividad = pd.read_csv(archivo_subjetividad)
else:
    filas = []
    for dim in ['valence', 'arousal']:
        for archivo in sorted((CARPETA_POR_ANOTADOR / 'dynamic (per second annotations)' / dim).glob('*.csv')):
            tabla = pd.read_csv(archivo)
            tabla = tabla[[c for c in tabla.columns if c.startswith('sample_')]]   # algunos archivos traen WorkerId
            filas.append({'song_id': int(archivo.stem), 'dimension': dim, 'anotadores': len(tabla),
                          'desviacion_media': float(np.nanmean(tabla.std(axis=0)))})
    subjetividad = pd.DataFrame(filas)
    subjetividad.to_csv(archivo_subjetividad, index=False)

display(subjetividad.groupby('dimension')[['anotadores', 'desviacion_media']].describe().round(3))
plt.figure(figsize=(7, 3.5))
for dim, color in [('valence', '#8B5CF6'), ('arousal', '#F97316')]:
    plt.hist(subjetividad.query('dimension == @dim')['desviacion_media'], bins=40, alpha=0.6, color=color, label=dim)
plt.xlabel('Desviación entre anotadores (escala -1 a 1)'); plt.legend()
plt.title('Desacuerdo entre anotadores por canción'); plt.show()
''')

md(r'''
La desviación entre anotadores es grande comparada con la distancia al punto neutral de muchos instantes. Esto muestra que las emociones musicales son subjetivas: una parte del error del modelo vendrá del propio desacuerdo humano.
''')

md(r'''
### 9.11 Artistas y géneros

Revisamos los metadatos. Nos interesa saber si hay artistas repetidos, porque sus canciones se parecen entre sí, y si la emoción cambia según el género.
''')

code(r'''
if metadatos is not None:
    por_artista = metadatos['artista'].str.lower().value_counts()
    print('Artistas distintos:', len(por_artista))
    print('Canciones cuyo artista tiene más de una canción:', int(por_artista[por_artista > 1].sum()), 'de', len(metadatos))

    # La edición 2013 tiene un solo género por canción; en 2014 vienen varios combinados
    genero_2013 = metadatos[metadatos['edicion'] == 2013]
    composicion = pd.crosstab(genero_2013['genero'], genero_2013['emocion_dominante'], normalize='index')[EMOCIONES]
    composicion.sort_values('Euforia').plot.barh(stacked=True, color=PALETA, figsize=(9, 4), width=0.75)
    plt.title('Emoción dominante según el género (edición 2013)'); plt.xlabel('Proporción de canciones'); plt.ylabel('')
    plt.legend(bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()
''')

md(r'''
Muchas canciones comparten artista. Si un artista estuviera en entrenamiento y en prueba, el modelo podría reconocer su estilo o la mezcla del disco en lugar de la emoción. Por eso dividiremos los datos por artista.
''')

md(r'''
### 9.12 Evolución temporal de las emociones
''')

code(r'''
ejemplos_tiempo = [int(s) for s in por_cancion.query('song_id < 2000')['song_id'].sample(2, random_state=1)]
ejemplos_tiempo += [int(s) for s in por_cancion.query('song_id > 2000')['song_id'].head(2)]
fig, axes = plt.subplots(len(ejemplos_tiempo), 1, figsize=(12, 2.4 * len(ejemplos_tiempo)), sharey=True)
for ax, sid in zip(axes, ejemplos_tiempo):
    datos = anotaciones.query('song_id == @sid').dropna()
    emociones_t = asignar_emocion(datos['valence'], datos['arousal'])
    ax.scatter(datos['tiempo_s'], np.full(len(datos), -0.95), c=[COLORES[e] for e in emociones_t], marker='s', s=12)
    ax.plot(datos['tiempo_s'], datos['valence'], color='#8B5CF6', label='Valencia')
    ax.plot(datos['tiempo_s'], datos['arousal'], color='#F97316', label='Activación')
    ax.axhline(0, color='k', lw=0.7); ax.set_ylim(-1, 1); ax.set_title(f'Canción {sid}')
axes[0].legend(loc='upper right'); axes[-1].set_xlabel('Tiempo (s)')
plt.tight_layout(); plt.show()

cambio = anotaciones.dropna().assign(emocion=lambda d: asignar_emocion(d['valence'], d['arousal']))
cambia = cambio.groupby('song_id')['emocion'].nunique() > 1
print(f'Canciones cuya emoción cambia de cuadrante en el tiempo: {cambia.mean():.1%}')
''')

md(r'''
La franja de colores inferior muestra el cuadrante en cada instante. Algunas canciones cambian de emoción a lo largo del tiempo. Por eso trabajamos con ventanas cortas en lugar de una sola etiqueta por canción.
''')

md(r'''
### 9.13 Características acústicas: varianza, valores atípicos y correlaciones

Con 260 columnas no se pueden graficar todas. Elegimos un subconjunto representativo: la media (`amean`) del descriptor principal de cada familia relacionada con energía, timbre, brillo y tono.
''')

code(r'''
representativas_deam = ['pcm_RMSenergy_sma_amean', 'pcm_zcr_sma_amean', 'F0final_sma_amean',
                        'pcm_fftMag_spectralCentroid_sma_amean', 'pcm_fftMag_spectralFlux_sma_amean',
                        'pcm_fftMag_spectralEntropy_sma_amean', 'pcm_fftMag_spectralRollOff50.0_sma_amean',
                        'pcm_fftMag_fband250-650_sma_amean', 'pcm_fftMag_mfcc_sma[1]_amean',
                        'pcm_fftMag_mfcc_sma[2]_amean', 'logHNR_sma_amean', 'audspec_lengthL1norm_sma_amean']
representativas_deam = [c for c in representativas_deam if c in COLUMNAS_DEAM]

varianzas = features_deam[COLUMNAS_DEAM].var()
print('Columnas con varianza cero:', (varianzas == 0).sum())
print('Columnas con varianza menor a 1e-6:', (varianzas < 1e-6).sum())
print(varianzas.sort_values().head(8).round(8))
''')

code(r'''
def porcentaje_atipicos(serie):
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return ((serie < q1 - 1.5 * iqr) | (serie > q3 + 1.5 * iqr)).mean() * 100

atipicos = pd.Series({c: porcentaje_atipicos(features_deam[c]) for c in COLUMNAS_DEAM})
print(f'Porcentaje medio de valores atípicos por columna (regla IQR): {atipicos.mean():.1f}%')
display(atipicos.sort_values(ascending=False).head(8).round(1).to_frame('% atípicos'))

datos_box = features_deam[representativas_deam]
datos_box = (datos_box - datos_box.median()) / (datos_box.quantile(0.75) - datos_box.quantile(0.25) + 1e-9)
plt.figure(figsize=(12, 4))
sns.boxplot(data=datos_box, color='lightgray', fliersize=1)
plt.xticks(rotation=60, ha='right'); plt.ylabel('Valor robusto (mediana / IQR)')
plt.title('Boxplots de características representativas (escala robusta)'); plt.show()
''')

md(r'''
Hay muchos valores atípicos, sobre todo en energía y flujo espectral. En audio esto es normal: un golpe de batería o un silencio producen valores extremos reales. Por eso no eliminamos atípicos; usamos escalado y modelos robustos como Random Forest.
''')

code(r'''
features_con_etiqueta = features_deam.assign(tiempo_s=lambda d: (d['frameTime'] * 2).round() / 2 + 0.5)
features_con_etiqueta = features_con_etiqueta[features_con_etiqueta['song_id'].isin(IDS_ALINEADAS)]   # ver sección 9.6
features_con_etiqueta = features_con_etiqueta.merge(anotaciones, on=['song_id', 'tiempo_s'])
matriz = features_con_etiqueta[representativas_deam + ['valence', 'arousal']].corr()
etiquetas = [c.replace('pcm_fftMag_', '').replace('_sma', '').replace('_amean', '') for c in matriz.columns]
plt.figure(figsize=(9, 7.5))
sns.heatmap(matriz, cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size': 7},
            xticklabels=etiquetas, yticklabels=etiquetas)
plt.title('Correlación entre características representativas y valencia/activación'); plt.show()

correlacion_total = features_con_etiqueta[COLUMNAS_DEAM].corr().abs().values
pares_altos = (np.triu(correlacion_total, 1) > 0.95).sum()
print('Pares de características DEAM con correlación absoluta > 0.95:', pares_altos)
for dim in ['valence', 'arousal']:
    corr_dim = features_con_etiqueta[COLUMNAS_DEAM].corrwith(features_con_etiqueta[dim]).abs()
    print(f'{dim}: correlación absoluta máxima = {corr_dim.max():.2f} ({corr_dim.idxmax()}), media = {corr_dim.mean():.2f}')
''')

md(r'''
Las dos últimas filas muestran qué características se relacionan con la valencia y la activación. Si la activación tiene correlaciones más altas que la valencia, será más fácil de predecir a partir del audio. Los pares con correlación mayor a 0.95 indican información repetida entre características.
''')

md(r'''
### 9.14 Forma de onda y espectrograma

Escuchamos y visualizamos una canción para entender la señal de entrada.
''')

code(r'''
if rutas_audio:
    sid_ejemplo = sorted(rutas_audio)[0]
    y_ejemplo, sr_ejemplo = librosa.load(rutas_audio[sid_ejemplo], sr=22050, mono=True, duration=45)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    librosa.display.waveshow(y_ejemplo, sr=sr_ejemplo, ax=axes[0], color='gray')
    axes[0].set_title(f'Forma de onda - canción {sid_ejemplo}')
    espectro = librosa.amplitude_to_db(np.abs(librosa.stft(y_ejemplo)), ref=np.max)
    img = librosa.display.specshow(espectro, sr=sr_ejemplo, x_axis='time', y_axis='log', ax=axes[1], cmap='magma')
    axes[1].set_title('Espectrograma (escala logarítmica de frecuencia)')
    fig.colorbar(img, ax=axes[1], format='%+2.0f dB')
    plt.tight_layout(); plt.show()
    display(Audio(y_ejemplo, rate=sr_ejemplo))
''')

md(r'''
La forma de onda muestra cómo cambia el volumen y el espectrograma muestra qué frecuencias suenan en cada momento. Estas dos representaciones son la base de las características acústicas.
''')

md(r'''
## 10. Limpieza de datos

A partir del EDA aplicamos estas decisiones:

- **Nulos:** eliminamos los instantes donde falta la valencia o la activación (no se puede construir la etiqueta).
- **Infinitos y duplicados:** se revisaron en el EDA; solo se elimina lo que realmente esté duplicado.
- **Valores atípicos:** no se eliminan porque representan eventos musicales reales.
- **Canciones sin audio o con audio dañado:** se excluyen y se informa cuántas son.
- **Columnas constantes:** se eliminan en el preprocesamiento, usando solo los datos de entrenamiento.
''')

code(r'''
antes = len(anotaciones)
anotaciones = anotaciones.dropna(subset=['valence', 'arousal'])
anotaciones = anotaciones.drop_duplicates(['song_id', 'tiempo_s']).reset_index(drop=True)
print('Instantes eliminados por nulos o duplicados:', antes - len(anotaciones))

audio_valido = set(inventario_audio.loc[inventario_audio['error'] == '', 'song_id']) if len(inventario_audio) else set()
canciones_utiles = sorted(set(anotaciones['song_id']) & audio_valido)
print('Canciones anotadas con audio válido:', len(canciones_utiles), 'de', anotaciones['song_id'].nunique())
print('Canciones excluidas por falta de audio o audio dañado:', anotaciones['song_id'].nunique() - len(canciones_utiles))
''')
