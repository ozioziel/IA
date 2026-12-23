# Bitácora técnica — Reconocimiento de lengua de señas

Proyecto de Inteligencia Artificial | 13–15 de diciembre de 2026 (actualizada con las fases 6 a 11)

## Alcance y estado

Esta bitácora reúne cronológicamente los comandos y códigos compartidos para el prototipo de letras estáticas y la ampliación a palabras dinámicas con ASL Citizen. Los scripts descargables `detectar_senas.py` y `extraer_landmarks_asl.py` se reproducen íntegramente desde sus archivos originales; las celdas del notebook original también se incluyen. Los bloques que se entregaron directamente en el chat se reproducen o reconstruyen a partir de ese texto. Se agrupan las repeticiones idénticas de comandos (por ejemplo, activar el entorno virtual o entrar al directorio). No constituye una exportación del historial real de la terminal del VPS: no tengo acceso a él y algunos comandos fueron sugeridos, no necesariamente ejecutados. Los ejemplos y las versiones históricas están separados de las instrucciones vigentes.

Las rutas con llaves privadas son marcadores; nunca se incluye el contenido de una llave. El ZIP y sus derivados deben manejarse conforme a la licencia del dataset. No se requieren modificaciones de Nginx, Docker ni del Python del sistema para el extractor.

## Fase 1. Prototipo estático en la computadora local

### 1. Crear el proyecto y el entorno virtual

Aísla dependencias del sistema. En macOS/Linux:

```bash
mkdir detector-senas
cd detector-senas
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mediapipe opencv-python numpy
```

En Windows PowerShell, la activación propuesta fue:

```powershell
.\.venv\Scripts\Activate.ps1
```

En Windows CMD se puede usar `.venv\Scripts\activate.bat`. Se recomendó Python 3.12 para este prototipo local.

### 2. `main.py` — cámara y MediaPipe Hand Landmarker

Detecta hasta dos manos, dibuja sus puntos, muestra FPS e imprime 63 coordenadas por mano al pulsar C. Descarga el modelo preentrenado si no existe. Q cierra el programa. Esta etapa todavía no clasifica letras.

```python
import cv2
import mediapipe as mp
import numpy as np
import time
import urllib.request
from pathlib import Path

modelo = Path("hand_landmarker.task")
if not modelo.exists():
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/"
        "hand_landmarker.task"
    )
    print("Descargando modelo...")
    urllib.request.urlretrieve(url, modelo)

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(modelo)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = mp.tasks.vision.HandLandmarker.create_from_options(options)
connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    detector.close()
    raise RuntimeError("No se pudo abrir la camara")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
tiempo_anterior = time.monotonic()
ultimo_timestamp = -1
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(ultimo_timestamp + 1, int(time.monotonic() * 1000))
        ultimo_timestamp = timestamp
        resultado = detector.detect_for_video(imagen, timestamp)
        frame = cv2.flip(frame, 1)
        alto, ancho, _ = frame.shape
        vectores = []
        for mano in resultado.hand_landmarks:
            puntos = []
            caracteristicas = []
            for landmark in mano:
                x = ancho - 1 - int(landmark.x * ancho)
                y = int(landmark.y * alto)
                puntos.append((x, y))
                caracteristicas.extend([landmark.x, landmark.y, landmark.z])
            for inicio, fin in connections:
                cv2.line(frame, puntos[inicio], puntos[fin], (0, 255, 0), 2)
            for x, y in puntos:
                cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            vector = np.array(caracteristicas)
            vectores.append(vector)
        ahora = time.monotonic()
        fps = 1 / max(ahora - tiempo_anterior, 0.000001)
        tiempo_anterior = ahora
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Manos detectadas: {len(vectores)}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Detector de manos", frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("c"):
            for i, vector in enumerate(vectores):
                print(f"\nMano {i + 1}:")
                print(vector)
                print("Caracteristicas:", len(vector))
        if tecla == ord("q"):
            break
finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
```

Ejecutar:

```bash
python main.py
```

Modelo descargable: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

### 3. Configuraciones iniciales de clasificación (ejemplos previos al notebook)

MLP sigmoidal (supervisado), con salida multiclase gestionada por scikit-learn:

```python
from sklearn.neural_network import MLPClassifier
modelo = MLPClassifier(hidden_layer_sizes=(64, 32), activation="logistic",
                       solver="adam", learning_rate_init=0.001,
                       max_iter=500, random_state=42)
modelo.fit(X_train, y_train)
```

Random Forest (supervisado), configuración sugerida inicial:

```python
from sklearn.ensemble import RandomForestClassifier
modelo = RandomForestClassifier(n_estimators=200, max_depth=20,
                                min_samples_leaf=2, random_state=42, n_jobs=-1)
```

Son ejemplos; requieren datos preparados. No implican que esos hiperparámetros fueran los ganadores.

### 4. `extraer_dataset.py` — generar el CSV desde las imágenes

Se organizaron imágenes por letras (`dataset/A-samples/`, `dataset/B-samples/`, etc.). El nombre de la carpeta es el target. Se aplica la corrección posterior `removesuffix("-samples")` para obtener solo la letra. El código inicial tenía `etiqueta = carpeta.name`.

```bash
pip install pandas
```

```python
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from pathlib import Path

DATASET = Path("dataset")
options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5
)

def normalizar(landmarks, ancho, alto):
    puntos = np.array([[p.x, p.y * alto / ancho, p.z] for p in landmarks])
    puntos = puntos - puntos[0]
    escala = np.max(np.linalg.norm(puntos, axis=1))
    if escala > 0:
        puntos = puntos / escala
    return puntos.flatten()

registros = []
rechazadas = []
columnas = [f"{eje}{i}" for i in range(21) for eje in ["x", "y", "z"]]
with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
    for carpeta in sorted(DATASET.iterdir()):
        if not carpeta.is_dir():
            continue
        etiqueta = carpeta.name.removesuffix("-samples")
        cantidad = 0
        for archivo in carpeta.rglob("*"):
            if archivo.suffix.lower() not in [".jpg", ".jpeg", ".png", ".webp"]:
                continue
            imagen = cv2.imread(str(archivo))
            if imagen is None:
                rechazadas.append(str(archivo))
                continue
            alto, ancho = imagen.shape[:2]
            rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            resultado = detector.detect(mp_image)
            if len(resultado.hand_landmarks) != 1:
                rechazadas.append(str(archivo))
                continue
            vector = normalizar(resultado.hand_landmarks[0], ancho, alto)
            registros.append([*vector, etiqueta, str(archivo)])
            cantidad += 1
        print(f"Letra {etiqueta}: {cantidad} muestras")
df = pd.DataFrame(registros, columns=columnas + ["label", "archivo"])
df.to_csv("landmarks.csv", index=False)
pd.DataFrame(rechazadas, columns=["archivo"]).to_csv("imagenes_rechazadas.csv", index=False)
print("\nDataset generado")
print("Dimensiones:", df.shape)
print("Imagenes rechazadas:", len(rechazadas))
print(df["label"].value_counts())
```

```bash
python extraer_dataset.py
```

Genera 63 coordenadas, `label` y `archivo`. La muñeca centrada en cero deja tres columnas constantes. No usar la ruta como predictor.

### 5. Primeros bloques de Google Colab (versiones manuales)

Estos son los bloques previos al notebook completo. Las correcciones se indican donde corresponde. No es necesario ejecutar ambas versiones, la manual y el notebook final, en el mismo entorno.

**Importar y explorar**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
sns.set_theme(style="whitegrid")
df = pd.read_csv("/content/landmarks.csv")
display(df.head())
print("Cantidad de registros:", df.shape[0])
print("Cantidad de columnas:", df.shape[1])
print("Columnas:", df.columns.tolist())
df.info()
display(df.describe().T)
print("Clases:", df["label"].unique())
print("Cantidad de clases:", df["label"].nunique())
display(df["label"].value_counts().sort_index())
```

**Distribución de clases y nulos**

```python
plt.figure(figsize=(14, 5))
sns.countplot(data=df, x="label", order=sorted(df["label"].unique()), color="steelblue")
plt.title("Distribución de imágenes por letra")
plt.xlabel("Letra")
plt.ylabel("Cantidad de muestras")
plt.show()
print("Total de valores nulos:", df.isnull().sum().sum())
display(df.isnull().sum())
plt.figure(figsize=(15, 5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Visualización de valores nulos")
plt.show()
```

**Limpieza, duplicados y contradicciones**

```python
antes = len(df)
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna().reset_index(drop=True)
print("Registros eliminados:", antes - len(df))
print("Registros restantes:", len(df))
features = [f"{eje}{i}" for i in range(21) for eje in ["x", "y", "z"]]
columnas_comparacion = features + ["label"]
print("Registros duplicados:", df.duplicated(subset=columnas_comparacion).sum())
antes = len(df)
df = df.drop_duplicates(subset=columnas_comparacion).reset_index(drop=True)
print("Duplicados eliminados:", antes - len(df))
print("Registros restantes:", len(df))
conflictos = df[df.duplicated(subset=features, keep=False)]
display(conflictos)
```

**Distribuciones, boxplots y correlación**

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, columna in zip(axes, ["x8", "y8", "z8"]):
    sns.histplot(df[columna], kde=True, ax=ax)
    ax.set_title(f"Distribución de {columna}")
plt.tight_layout()
plt.show()
plt.figure(figsize=(18, 6))
sns.boxplot(data=df[features])
plt.title("Distribución de las coordenadas")
plt.xticks(rotation=90)
plt.xlabel("Características")
plt.ylabel("Valor")
plt.show()
plt.figure(figsize=(20, 16))
sns.heatmap(df[features].corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Matriz de correlación de los landmarks")
plt.show()
```

**Reconstruir las manos por clase**

```python
conexiones = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
              (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
              (13,17),(17,18),(18,19),(19,20),(0,17)]
letras = sorted(df["label"].unique())
fig = plt.figure(figsize=(16, 4 * int(np.ceil(len(letras)/6))))
for i, letra in enumerate(letras):
    muestra = df[df["label"] == letra].iloc[0]
    puntos = muestra[features].to_numpy(dtype=float).reshape(21, 3)
    ax = fig.add_subplot(int(np.ceil(len(letras)/6)), 6, i + 1)
    ax.scatter(puntos[:, 0], -puntos[:, 1], color="red")
    for a, b in conexiones:
        ax.plot(puntos[[a,b],0], -puntos[[a,b],1], color="green")
    ax.set_title(f"Letra {letra}")
    ax.set_aspect("equal")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

**Separar target y variables**

La primera versión era `X = df.drop(columns=["label", "archivo"])` y `y = df["label"]`. Después se eliminaron las constantes. El error `NameError: name 'features_finales' is not defined` se corrigió ejecutando primero el siguiente bloque:

```python
features = [f"{eje}{i}" for i in range(21) for eje in ["x", "y", "z"]]
columnas_constantes = [col for col in features if df[col].nunique() <= 1]
features_finales = [col for col in features if col not in columnas_constantes]
print("Columnas eliminadas:", columnas_constantes)
print("Características restantes:", len(features_finales))
X = df[features_finales]
y = df["label"]
print("Dimensiones de X:", X.shape)
print("Dimensiones de y:", y.shape)
display(X.head())
display(y.head())
```

**LabelEncoder, división y escalado**

```python
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
equivalencias = pd.DataFrame({"Letra": encoder.classes_, "Valor": encoder.transform(encoder.classes_)})
display(equivalencias)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
df.to_csv("landmarks_limpio.csv", index=False)
```

**Random Forest inicial (supervisado), entrenamiento y predicción**

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import time
rf = RandomForestClassifier(n_estimators=100, criterion="entropy", max_depth=None,
                            max_features="sqrt", bootstrap=True, random_state=42, n_jobs=-1)
inicio = time.time()
rf.fit(X_train, y_train)
fin = time.time()
print("Modelo entrenado correctamente")
print("Tiempo de entrenamiento:", round(fin-inicio, 4), "segundos")
y_pred = rf.predict(X_test)
comparacion = pd.DataFrame({"Valor real": encoder.inverse_transform(y_test),
                            "Predicción": encoder.inverse_transform(y_pred)})
display(comparacion.head(20))
```

**Métricas y gráfica: corrección de `accuracy is not defined`**

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
y_pred = rf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
metricas = {"Accuracy": accuracy, "Precision": precision, "Recall": recall, "F1-score": f1}
plt.figure(figsize=(8, 5))
barras = plt.bar(metricas.keys(), metricas.values(), color=["steelblue", "orange", "green", "purple"])
plt.bar_label(barras, fmt="%.4f")
plt.ylim(0, 1.1)
plt.title("Rendimiento de Random Forest")
plt.ylabel("Puntuación")
plt.show()
```

**Reporte, matriz, árbol, importancia y sobreajuste**

```python
print(classification_report(y_test, y_pred, labels=np.arange(len(encoder.classes_)),
                            target_names=encoder.classes_, zero_division=0))
matriz = confusion_matrix(y_test, y_pred, labels=np.arange(len(encoder.classes_)))
plt.figure(figsize=(16, 12))
sns.heatmap(matriz, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.title("Matriz de confusión - Random Forest")
plt.xlabel("Letra predicha")
plt.ylabel("Letra real")
plt.show()
from sklearn.tree import plot_tree
plt.figure(figsize=(24, 12))
plot_tree(rf.estimators_[0], feature_names=X.columns.tolist(), class_names=encoder.classes_.tolist(),
          filled=True, rounded=True, max_depth=3, fontsize=8)
plt.title("Primer árbol de Random Forest")
plt.show()
importancias = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(10, 7))
importancias.head(15).sort_values().plot(kind="barh", color="steelblue")
plt.title("15 características más importantes")
plt.xlabel("Importancia")
plt.ylabel("Coordenada")
plt.show()
accuracy_train = rf.score(X_train, y_train)
accuracy_test = rf.score(X_test, y_test)
print(f"Accuracy entrenamiento: {accuracy_train:.4f}")
print(f"Accuracy prueba:         {accuracy_test:.4f}")
print(f"Diferencia:             {accuracy_train-accuracy_test:.4f}")
```

**Exportación del modelo inicial**

```python
import joblib
joblib.dump({"modelo": rf, "encoder": encoder, "features": features_finales}, "random_forest.joblib")
print("Modelo guardado correctamente")
from google.colab import files
files.download("random_forest.joblib")
```

### 6. Notebook completo original: `Detector_Senas_Random_Forest.ipynb`

Se entregó para evitar errores de ejecución fuera de orden. Incluye 45 celdas (código y Markdown), optimización, comparación de modelos y conclusiones. A continuación se conserva el contenido de todas sus celdas en orden, sin inventar resultados de entrenamiento.


#### Celda 1 (markdown)

# Proyecto final de Inteligencia Artificial
## Reconocimiento de señas estáticas mediante MediaPipe y Random Forest

### Introducción
El sistema busca clasificar letras o señas estáticas de una mano a partir de las coordenadas de 21 puntos de referencia obtenidos con MediaPipe. El problema es de clasificación multiclase supervisada. El alcance no incluye traducción de conversaciones ni reconocimiento temporal de movimientos.

### Objetivo general
Desarrollar y evaluar un clasificador de señas estáticas utilizando características de la mano extraídas mediante visión artificial.

### Objetivos específicos
- Explorar y depurar el dataset de coordenadas.
- Entrenar y optimizar Random Forest y comparar su desempeño con otros clasificadores.
- Analizar errores, importancia de características y agrupaciones de señas.
- Exportar el clasificador para integrarlo posteriormente en la cámara en tiempo real.

### Justificación
Utilizar puntos de referencia en lugar de píxeles reduce la dimensionalidad y permite entrenar modelos tradicionales sin GPU. El prototipo explora una aplicación de accesibilidad, sin pretender sustituir la interpretación de una lengua de señas.

**Uso en Colab:** sube `landmarks.csv` al panel Archivos y ejecuta las celdas en orden (Entorno de ejecución → Ejecutar todo). Si falta el CSV, se solicitará subirlo. Completa la fuente, lengua, licencia y participantes reales del dataset antes de entregar. No se presupone que todas las letras correspondan a señas estáticas válidas.

#### Celda 2 (markdown)

## 1. Importación de librerías y configuración

#### Celda 3 (code)

```python
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn
from IPython.display import display
from sklearn.model_selection import (train_test_split, StratifiedKFold,
    StratifiedGroupKFold, GridSearchCV, cross_validate)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix, silhouette_score,
    adjusted_rand_score)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

SEED = 42
sns.set_theme(style="whitegrid")
print("scikit-learn:", sklearn.__version__)
```

#### Celda 4 (markdown)

## 2. Carga del dataset

#### Celda 5 (code)

```python
ruta = Path("landmarks.csv")
if not ruta.exists():
    try:
        from google.colab import files
    except ImportError:
        raise FileNotFoundError("Coloca landmarks.csv junto al notebook.")
    archivos = files.upload()
    if "landmarks.csv" not in archivos:
        raise FileNotFoundError("Sube el archivo con el nombre landmarks.csv.")

df_original = pd.read_csv(ruta)
features = [f"{eje}{i}" for i in range(21) for eje in "xyz"]
faltantes = set(features + ["label"]) - set(df_original.columns)
if faltantes:
    raise ValueError(f"Faltan columnas: {sorted(faltantes)}")
df = df_original.copy()
display(df.head())
print("Dimensiones:", df.shape)
```

#### Celda 6 (markdown)

## 3. Exploración inicial (EDA)
Las 63 coordenadas son las variables independientes. `label` es el target. `archivo` y otros metadatos no son características predictoras.

#### Celda 7 (code)

```python
df.info()
display(df[features].describe().T)
print("Clases originales:", df["label"].nunique())
display(df["label"].value_counts(dropna=False).sort_index())
```

#### Celda 8 (markdown)

## 4. Valores faltantes, infinitos y etiquetas

#### Celda 9 (code)

```python
df[features] = df[features].apply(pd.to_numeric, errors="coerce")
df[features] = df[features].replace([np.inf, -np.inf], np.nan)
df["label"] = df["label"].astype("string").str.strip().str.replace(r"-samples$", "", regex=True)
df["label"] = df["label"].replace("", pd.NA)
print("Nulos por columna (solo las afectadas):")
nulos = df[features + ["label"]].isna().sum()
display(nulos[nulos > 0])
plt.figure(figsize=(14, 4))
sns.heatmap(df[features + ["label"]].isna(), cbar=False, cmap="viridis")
plt.title("Valores faltantes antes de la limpieza")
plt.show()
antes = len(df)
df = df.dropna(subset=features + ["label"]).copy()
print("Filas eliminadas por datos inválidos:", antes - len(df))
```

#### Celda 10 (markdown)

## 5. Duplicados y etiquetas contradictorias
Se excluye la ruta de la imagen de la comparación. Se retiran coordenadas idénticas con etiquetas contradictorias para revisión manual. Esto no detecta fotografías casi idénticas ni duplicados aproximados.

#### Celda 11 (code)

```python
antes = len(df)
df = df.drop_duplicates(subset=features + ["label"]).copy()
print("Duplicados exactos eliminados:", antes - len(df))
conflictos = df[df.duplicated(subset=features, keep=False)].copy()
print("Filas con coordenadas iguales y etiquetas diferentes:", len(conflictos))
if not conflictos.empty:
    display(conflictos[[c for c in ["label", "archivo"] if c in conflictos]].head(20))
    conflictos.to_csv("conflictos_etiquetas.csv", index=False)
    df = df.drop(index=conflictos.index)
df = df.reset_index(drop=True)
if df.empty or df["label"].nunique() < 2:
    raise ValueError("Se necesitan datos válidos de al menos dos clases.")
print("Dimensiones después de limpiar:", df.shape)
```

#### Celda 12 (markdown)

## 6. Distribución de clases

#### Celda 13 (code)

```python
conteo = df["label"].value_counts().sort_index()
display(conteo.to_frame("muestras"))
plt.figure(figsize=(14, 5))
ax = sns.countplot(data=df, x="label", order=conteo.index, color="steelblue")
for contenedor in ax.containers:
    ax.bar_label(contenedor, fontsize=8)
plt.title("Distribución de muestras por seña")
plt.xlabel("Etiqueta")
plt.ylabel("Muestras")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

#### Celda 14 (markdown)

## 7. Distribuciones, valores atípicos y correlaciones
No se eliminan automáticamente los valores atípicos: pueden corresponder a una seña válida.

#### Celda 15 (code)

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["x8", "y8", "z8"]):
    ax.hist(df[col], bins=25, color="steelblue", edgecolor="white")
    ax.set_title(f"Distribución de {col}")
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 6))
sns.boxplot(data=df[features], color="steelblue")
plt.xticks(rotation=90)
plt.title("Distribución de coordenadas")
plt.tight_layout()
plt.show()
```

#### Celda 16 (code)

```python
variables = [c for c in features if df[c].nunique() > 1]
plt.figure(figsize=(15, 12))
sns.heatmap(df[variables].corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlación entre coordenadas no constantes")
plt.tight_layout()
plt.show()
```

#### Celda 17 (markdown)

## 8. Reconstrucción de las manos desde el CSV
Se dibuja una muestra por clase en dos dimensiones; la coordenada Z se conserva en el entrenamiento.

#### Celda 18 (code)

```python
conexiones = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
              (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
              (13,17),(17,18),(18,19),(19,20),(0,17)]
letras = sorted(df["label"].unique())
filas = int(np.ceil(len(letras)/6))
fig, axes = plt.subplots(filas, 6, figsize=(16, 3*filas), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, letra in zip(axes.flat, letras):
    muestra = df[df["label"] == letra].iloc[0]
    puntos = muestra[features].to_numpy(dtype=float).reshape(21, 3)
    for a, b in conexiones:
        ax.plot(puntos[[a,b],0], -puntos[[a,b],1], color="green")
    ax.scatter(puntos[:,0], -puntos[:,1], color="red", s=12)
    ax.set_title(str(letra))
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()
```

#### Celda 19 (markdown)

## 9. Target, división de entrenamiento y prueba
Se reserva aproximadamente el 20% para la evaluación final. Si hay una columna de participante, se separan personas completas; de otro modo se aplica una división estratificada por filas, que no garantiza generalización a personas nuevas. El nombre de archivo no se utiliza como predictor. Se requiere un mínimo de ejemplos por clase para la validación cruzada.

#### Celda 20 (code)

```python
encoder = LabelEncoder()
y = df["label"].astype(str)
y_encoded = encoder.fit_transform(y)
X = df[features].copy()
display(pd.DataFrame({"Letra": encoder.classes_, "Valor": range(len(encoder.classes_))}))

# Cambiar manualmente si tu columna de participante tiene otro nombre.
col_grupo = next((c for c in ["participant_id", "signer_id", "participante", "persona"] if c in df.columns), None)
grupos = None
if col_grupo is not None and df[col_grupo].notna().all() and df[col_grupo].nunique() >= 3:
    grupos = df[col_grupo].astype(str).to_numpy()
    divisor = StratifiedGroupKFold(n_splits=min(5, len(np.unique(grupos))), shuffle=True, random_state=SEED)
    candidatos = [(tr, te) for tr, te in divisor.split(X, y_encoded, grupos)
                  if len(np.unique(y_encoded[tr])) == len(encoder.classes_) and len(np.unique(y_encoded[te])) == len(encoder.classes_)]
    if not candidatos:
        raise ValueError("No hay una partición por participantes que conserve todas las clases. Revisa los grupos.")
    idx_train, idx_test = min(candidatos, key=lambda par: abs(len(par[1])/len(df)-0.2))
    print("Separación por participantes:", col_grupo)
else:
    if conteo.min() < 3:
        raise ValueError("Hay clases con menos de tres muestras. Agrega ejemplos antes de entrenar.")
    n_test = max(int(np.ceil(0.2*len(df))), len(encoder.classes_))
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=n_test, random_state=SEED, stratify=y_encoded)
    print("Separación estratificada por filas; sin grupos de participantes válidos.")

X_train = X.iloc[idx_train].copy()
X_test = X.iloc[idx_test].copy()
y_train, y_test = y_encoded[idx_train], y_encoded[idx_test]
print("Entrenamiento:", X_train.shape, "Prueba:", X_test.shape)
print("Clases en train/test:", len(np.unique(y_train)), len(np.unique(y_test)))
if len(np.unique(y_train)) != len(encoder.classes_) or len(np.unique(y_test)) != len(encoder.classes_):
    raise ValueError("Alguna clase falta en la partición. Se necesitan más ejemplos.")
```

#### Celda 21 (markdown)

## 10. Eliminar características constantes y preparar validación cruzada
Se identifican las columnas constantes usando únicamente entrenamiento. Las coordenadas de la muñeca suelen ser cero por la normalización anterior. Los modelos sensibles a escala utilizan StandardScaler dentro de un Pipeline para ajustar el escalado en cada fold.

#### Celda 22 (code)

```python
columnas_constantes = [c for c in features if X_train[c].nunique() <= 1]
features_finales = [c for c in features if c not in columnas_constantes]
if not features_finales:
    raise ValueError("No hay coordenadas variables para entrenar.")
X = X[features_finales]
X_train, X_test = X_train[features_finales], X_test[features_finales]
print("Constantes eliminadas:", columnas_constantes)
print("Características finales:", len(features_finales))
min_clase = np.bincount(y_train).min()
if min_clase < 2:
    raise ValueError("Se necesitan al menos dos muestras de entrenamiento por clase para validación cruzada.")
if grupos is None:
    cv = list(StratifiedKFold(n_splits=min(5, int(min_clase)), shuffle=True, random_state=SEED).split(X_train, y_train))
else:
    g_train = grupos[idx_train]
    cv = None
    for k in range(min(5, len(np.unique(g_train)), int(min_clase)), 1, -1):
        splits = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED).split(X_train, y_train, g_train))
        if all(len(np.unique(y_train[a])) == len(encoder.classes_) and len(np.unique(y_train[b])) == len(encoder.classes_) for a,b in splits):
            cv = splits
            break
    if cv is None:
        raise ValueError("No se puede validar por participante conservando todas las clases. Agrega participantes.")
print("Folds de validación:", len(cv))
print("X_train:", X_train.shape, "y_train:", y_train.shape)
```

#### Celda 23 (markdown)

## 11. Random Forest (supervisado): modelo inicial
Cada árbol usa una muestra bootstrap y un subconjunto aleatorio de características candidatas en cada división. El criterio es entropía. La predicción combina las probabilidades de los árboles.

#### Celda 24 (code)

```python
rf = RandomForestClassifier(n_estimators=100, criterion="entropy", max_features="sqrt",
                            bootstrap=True, random_state=SEED, n_jobs=-1)
inicio = time.perf_counter()
rf.fit(X_train, y_train)
print(f"Entrenamiento inicial: {time.perf_counter()-inicio:.3f} s")
resultados_cv = cross_validate(rf, X_train, y_train, cv=cv,
                               scoring={"accuracy":"accuracy", "f1":"f1_macro"}, n_jobs=1)
print("Accuracy CV:", resultados_cv["test_accuracy"].mean())
print("F1 macro CV:", resultados_cv["test_f1"].mean())
```

#### Celda 25 (markdown)

## 12. Optimización de hiperparámetros (GridSearchCV)
La búsqueda utiliza solo entrenamiento y selecciona la configuración por F1 macro. La prueba queda intacta hasta la evaluación final.

#### Celda 26 (code)

```python
parametros = {"n_estimators": [100, 200], "max_depth": [None, 15, 25],
              "min_samples_leaf": [1, 2], "criterion": ["gini", "entropy"]}
busqueda = GridSearchCV(RandomForestClassifier(max_features="sqrt", bootstrap=True,
                         random_state=SEED, n_jobs=1), parametros, cv=cv,
                         scoring="f1_macro", n_jobs=-1, refit=True, error_score="raise")
inicio = time.perf_counter()
busqueda.fit(X_train, y_train)
rf_final = busqueda.best_estimator_
print("Mejores parámetros:", busqueda.best_params_)
print(f"Mejor F1 macro CV: {busqueda.best_score_:.4f}")
print(f"Tiempo de búsqueda: {time.perf_counter()-inicio:.2f} s")
display(pd.DataFrame(busqueda.cv_results_)[["params", "mean_test_score", "std_test_score"]].sort_values("mean_test_score", ascending=False).head(10))
```

#### Celda 27 (markdown)

## 13. Comparación de modelos supervisados
Se comparan configuraciones iniciales de KNN, árbol de decisión, Naive Bayes y MLP con las activaciones sigmoidal y ReLU. Se utilizan los mismos folds. El valor de RF optimizado está favorecido por la selección de hiperparámetros; no es una comparación anidada ni demuestra superioridad definitiva. El modelo a exportar en este notebook es Random Forest.

#### Celda 28 (code)

```python
k_vecinos = min(5, min(len(a) for a,b in cv))
modelos = {
    "Árbol de decisión": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k_vecinos)),
    "Naive Bayes gaussiano": make_pipeline(StandardScaler(), GaussianNB()),
    "MLP sigmoidal": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), activation="logistic", max_iter=500, random_state=SEED)),
    "MLP ReLU": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,32), activation="relu", max_iter=500, random_state=SEED))
}
filas_resultados = [{"Modelo":"Random Forest inicial", "Accuracy CV":resultados_cv["test_accuracy"].mean(),
                     "F1 macro CV":resultados_cv["test_f1"].mean(), "Desv. F1":resultados_cv["test_f1"].std()}]
for nombre, modelo in modelos.items():
    scores = cross_validate(modelo, X_train, y_train, cv=cv,
                            scoring={"accuracy":"accuracy", "f1":"f1_macro"}, n_jobs=1, error_score="raise")
    filas_resultados.append({"Modelo":nombre, "Accuracy CV":scores["test_accuracy"].mean(),
                             "F1 macro CV":scores["test_f1"].mean(), "Desv. F1":scores["test_f1"].std()})
mejor_cv = cross_validate(rf_final, X_train, y_train, cv=cv,
                           scoring={"accuracy":"accuracy", "f1":"f1_macro"}, n_jobs=1)
filas_resultados.append({"Modelo":"Random Forest optimizado", "Accuracy CV":mejor_cv["test_accuracy"].mean(),
                         "F1 macro CV":mejor_cv["test_f1"].mean(), "Desv. F1":mejor_cv["test_f1"].std()})
comparacion_cv = pd.DataFrame(filas_resultados).sort_values("F1 macro CV", ascending=False)
display(comparacion_cv.round(4))
ax = comparacion_cv.set_index("Modelo")[["Accuracy CV", "F1 macro CV"]].plot.barh(figsize=(10,5))
ax.set_xlim(0,1.05)
ax.set_title("Comparación supervisada en validación cruzada")
plt.tight_layout()
plt.show()
```

#### Celda 29 (markdown)

## 14. PCA y K-Means (no supervisados)
Análisis complementario sobre entrenamiento, sin emplear las etiquetas para ajustar el escalador, PCA o K-Means. Las letras se usan después solo para visualizar y medir coincidencias. Los grupos no equivalen necesariamente a letras.

#### Celda 30 (code)

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
pca = PCA(n_components=2)
proyeccion = pca.fit_transform(X_train_scaled)
k = len(encoder.classes_)
kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEED)
clusters = kmeans.fit_predict(X_train_scaled)
print("Varianza explicada PCA:", pca.explained_variance_ratio_.sum())
print("Inercia:", kmeans.inertia_)
if 1 < len(np.unique(clusters)) < len(clusters):
    print("Silhouette:", silhouette_score(X_train_scaled, clusters, sample_size=min(2000,len(clusters)), random_state=SEED))
print("ARI (comparación externa con etiquetas):", adjusted_rand_score(y_train, clusters))
fig, axes = plt.subplots(1,2,figsize=(15,5))
for ax, valores, titulo in [(axes[0],y_train,"PCA: etiquetas reales"),(axes[1],clusters,"PCA: grupos K-Means")]:
    ax.scatter(proyeccion[:,0],proyeccion[:,1],c=valores,cmap="turbo",s=14,alpha=.7)
    ax.set(title=titulo,xlabel="PC1",ylabel="PC2")
plt.tight_layout()
plt.show()
```

#### Celda 31 (markdown)

## 15. Clustering jerárquico (no supervisado)
Se usa una muestra aleatoria de hasta 300 filas de entrenamiento para que el dendrograma sea manejable. No se utiliza el target para construir los grupos.

#### Celda 32 (code)

```python
rng = np.random.default_rng(SEED)
indices = rng.choice(len(X_train_scaled), size=min(300,len(X_train_scaled)), replace=False)
muestra = X_train_scaled[indices]
Z = linkage(muestra, method="average", metric="euclidean")
plt.figure(figsize=(15,5))
dendrogram(Z, truncate_mode="lastp", p=30)
plt.title("Dendrograma: enlace promedio")
plt.ylabel("Distancia euclidiana")
plt.show()
if k < len(muestra):
    jerarquico = AgglomerativeClustering(n_clusters=k, linkage="average")
    grupos_jer = jerarquico.fit_predict(muestra)
    if 1 < len(np.unique(grupos_jer)) < len(muestra):
        print("Silhouette jerárquico:", silhouette_score(muestra, grupos_jer))
```

#### Celda 33 (markdown)

## 16. Evaluación final de Random Forest (supervisado)
Todas las métricas se calculan en esta celda para evitar errores de variables no definidas. Se utiliza el conjunto de prueba reservado.

#### Celda 34 (code)

```python
y_pred = rf_final.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
metricas = {"Accuracy":accuracy, "Precision":precision, "Recall":recall, "F1-score":f1}
for nombre, valor in metricas.items():
    print(f"{nombre}: {valor:.4f}")
plt.figure(figsize=(8,5))
barras = plt.bar(metricas.keys(), metricas.values(), color=["steelblue","orange","green","purple"])
plt.bar_label(barras, fmt="%.4f")
plt.ylim(0,1.1)
plt.title("Random Forest optimizado: métricas en prueba")
plt.ylabel("Puntuación")
plt.show()
print(f"Accuracy entrenamiento: {rf_final.score(X_train,y_train):.4f}")
print(f"Diferencia train-test: {rf_final.score(X_train,y_train)-accuracy:.4f}")
```

#### Celda 35 (markdown)

## 17. Reporte por clase y matriz de confusión

#### Celda 36 (code)

```python
etiquetas = np.arange(len(encoder.classes_))
print(classification_report(y_test,y_pred,labels=etiquetas,target_names=encoder.classes_,zero_division=0))
matriz = confusion_matrix(y_test,y_pred,labels=etiquetas)
plt.figure(figsize=(max(9,len(etiquetas)*.5),max(7,len(etiquetas)*.45)))
sns.heatmap(matriz,annot=True,fmt="d",cmap="Blues",xticklabels=encoder.classes_,yticklabels=encoder.classes_)
plt.title("Matriz de confusión - Random Forest")
plt.xlabel("Letra predicha")
plt.ylabel("Letra real")
plt.tight_layout()
plt.show()
comparacion = pd.DataFrame({"Real":encoder.inverse_transform(y_test),"Predicción":encoder.inverse_transform(y_pred)})
if "archivo" in df:
    comparacion["archivo"] = df.iloc[idx_test]["archivo"].to_numpy()
display(comparacion.head(15))
display(comparacion[comparacion["Real"] != comparacion["Predicción"]].head(20))
```

#### Celda 37 (markdown)

## 18. Interpretación del modelo: árbol e importancia de características
Se visualizan únicamente los primeros niveles de un árbol. La importancia por impureza indica qué variables contribuyen a las divisiones, no causalidad.

#### Celda 38 (code)

```python
plt.figure(figsize=(22,10))
plot_tree(rf_final.estimators_[0],feature_names=features_finales,class_names=encoder.classes_.tolist(),
          filled=True,rounded=True,max_depth=3,fontsize=8)
plt.title("Primer árbol del bosque (visualización truncada)")
plt.show()
importancias = pd.Series(rf_final.feature_importances_,index=features_finales).sort_values(ascending=False)
plt.figure(figsize=(10,6))
importancias.head(15).sort_values().plot.barh(color="steelblue")
plt.title("15 coordenadas con mayor importancia")
plt.xlabel("Importancia por impureza")
plt.tight_layout()
plt.show()
```

#### Celda 39 (markdown)

## 19. Guardar y exportar modelo y dataset
El archivo conserva el orden exacto de características y el codificador de etiquetas. Random Forest no requiere StandardScaler. Para la cámara, debe replicarse la normalización usada al extraer el CSV: corrección de aspecto, muñeca como origen y división por la mayor norma euclidiana de los puntos, si se utilizó el script anterior.

#### Celda 40 (code)

```python
df.to_csv("landmarks_limpio.csv", index=False)
joblib.dump({"modelo":rf_final, "encoder":encoder, "features":features_finales,
             "sklearn_version":sklearn.__version__}, "random_forest.joblib")
comparacion_cv.to_csv("comparacion_modelos.csv", index=False)
pd.DataFrame([metricas]).to_csv("metricas_random_forest.csv",index=False)
print("Archivos guardados:")
for nombre in ["landmarks_limpio.csv","random_forest.joblib","comparacion_modelos.csv","metricas_random_forest.csv"]:
    print(nombre, Path(nombre).stat().st_size, "bytes")
```

#### Celda 41 (markdown)

## 20. Comprobar predicción con el modelo exportado

#### Celda 42 (code)

```python
paquete = joblib.load("random_forest.joblib")
muestra = X_test.iloc[[0]][paquete["features"]]
pred = paquete["modelo"].predict(muestra)
print("Seña real:", encoder.inverse_transform(y_test[:1])[0])
print("Seña predicha:", paquete["encoder"].inverse_transform(pred)[0])
print("Probabilidad máxima del bosque:", paquete["modelo"].predict_proba(muestra).max())
# Para descargar desde Colab, descomenta estas dos líneas:
# from google.colab import files
# files.download("random_forest.joblib")
```

#### Celda 43 (markdown)

## 21. Resultados y conclusiones
El siguiente resumen utiliza exclusivamente los resultados calculados al ejecutar el notebook.

#### Celda 44 (code)

```python
print(f"Se analizaron {len(df_original)} registros originales y quedaron {len(df)} después de limpiar.")
print(f"Clases: {len(encoder.classes_)}. Características utilizadas: {len(features_finales)}.")
print(f"Random Forest obtuvo accuracy={accuracy:.4f} y F1 macro={f1:.4f} en prueba.")
print("Configuración seleccionada:", busqueda.best_params_)
print("Modelo con mayor F1 CV (comparación exploratoria):", comparacion_cv.iloc[0]["Modelo"])
print("Coordenada más importante:", importancias.index[0])
print("Evaluación:", "por participante" if grupos is not None else "por filas; generalización a personas nuevas no comprobada")
```

#### Celda 45 (markdown)

### Interpretación y reflexión final (completar tras ejecutar)
- Explicar las letras más confundidas usando el reporte y la matriz de confusión.
- Justificar si Random Forest es la elección final a partir de las métricas, la comparación y la facilidad de integración. Si otro modelo supera al bosque, reconocerlo y justificar la decisión o realizar una comparación final independiente.
- Describir qué se aprendió en la asignatura y qué técnicas ayudaron al proyecto.
- Proponer mejoras: más participantes, validación por persona, variaciones de iluminación, reconocimiento de señas dinámicas y pruebas reales de cámara.
- Añadir la procedencia, lengua de señas y licencia de los datos. No afirmar que se reconoce una lengua completa a partir de letras estáticas.

**Entrega:** después de ejecutar todas las celdas, revisar resultados y completar la reflexión. En Colab se puede imprimir el notebook como PDF desde el navegador; revisar que las gráficas y tablas no queden cortadas.

### 7. `detectar_senas.py` — reconocimiento local en tiempo real

Código original entregado y confirmado funcional por el usuario. Carga `random_forest.joblib`, usa `hand_landmarker.task`, normaliza las coordenadas igual que en el entrenamiento y muestra las predicciones. Ambos modelos deben estar junto al script.

```python
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import sklearn

BASE = Path(__file__).resolve().parent
UMBRAL = 0.65
CAMARA = 0

# Cargar el Random Forest exportado desde Colab.
paquete = joblib.load(BASE / 'random_forest.joblib')
modelo = paquete['modelo']
encoder = paquete['encoder']
features = paquete['features']
version = paquete.get('sklearn_version')
if version and version != sklearn.__version__:
    print(f'Advertencia: modelo entrenado con scikit-learn {version}; instalado: {sklearn.__version__}')
print('Letras disponibles:', ', '.join(map(str, encoder.classes_)))

columnas = [f'{eje}{i}' for i in range(21) for eje in ('x', 'y', 'z')]
conexiones = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)
]


def normalizar(landmarks, ancho, alto):
    # Exactamente la normalizacion usada para generar landmarks.csv.
    puntos = np.array([[p.x, p.y * alto / ancho, p.z] for p in landmarks])
    puntos = puntos - puntos[0]
    escala = np.max(np.linalg.norm(puntos, axis=1))
    if escala > 0:
        puntos = puntos / escala
    return puntos.flatten()


options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path=str(BASE / 'hand_landmarker.task')
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(CAMARA)
try:
    if not cap.isOpened():
        raise RuntimeError('No se pudo abrir la camara.')

    ultimo_timestamp = -1
    anterior = time.monotonic()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            alto, ancho = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(ultimo_timestamp + 1, int(time.monotonic() * 1000))
            ultimo_timestamp = timestamp
            resultado = detector.detect_for_video(imagen, timestamp)

            # El espejo es SOLO visual; no modifica las entradas al modelo.
            frame = cv2.flip(frame, 1)
            texto = 'Muestra una mano'
            color = (0, 200, 255)

            if len(resultado.hand_landmarks) == 1:
                mano = resultado.hand_landmarks[0]
                vector = normalizar(mano, ancho, alto)
                # Conservar nombres y orden exactos del entrenamiento.
                X = pd.DataFrame([vector], columns=columnas)[features]
                probabilidades = modelo.predict_proba(X)[0]
                indice = int(np.argmax(probabilidades))
                confianza = float(probabilidades[indice])
                letra = str(encoder.inverse_transform([int(modelo.classes_[indice])])[0])
                if confianza >= UMBRAL:
                    texto = f'Letra: {letra} | {confianza:.0%}'
                    color = (0, 255, 0)
                else:
                    texto = f'Incierto: {letra} | {confianza:.0%}'

                puntos = [(ancho - 1 - int(p.x * ancho), int(p.y * alto)) for p in mano]
                for a, b in conexiones:
                    cv2.line(frame, puntos[a], puntos[b], (0, 255, 0), 2)
                for punto in puntos:
                    cv2.circle(frame, punto, 5, (0, 0, 255), -1)
            elif len(resultado.hand_landmarks) > 1:
                texto = 'Usa una sola mano'

            ahora = time.monotonic()
            fps = 1 / max(ahora - anterior, 1e-6)
            anterior = ahora
            cv2.rectangle(frame, (0, 0), (ancho, 95), (25, 25, 25), -1)
            cv2.putText(frame, texto, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
            cv2.putText(frame, f'Random Forest | FPS: {fps:.1f} | Q: salir', (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow('Detector de senas', frame)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
finally:
    cap.release()
    cv2.destroyAllWindows()
```

```bash
pip install opencv-python mediapipe numpy pandas scikit-learn joblib
python detectar_senas.py
```

La configuración del umbral es `UMBRAL = 0.65` y la cámara `CAMARA = 0`. Es preferible instalar la misma versión de scikit-learn usada en Colab al cargar el archivo joblib.

## Fase 2. Diseño del reconocimiento dinámico

ASL Citizen: 83.399 videos, 2.731 clases de señas aisladas, 52 participantes. Las etiquetas son glosas de ASL, no oraciones en español ni señas bolivianas equivalentes automáticamente. Fuente del dataset: https://www.microsoft.com/en-us/download/details.aspx?id=105253

Se acordó seleccionar 100 clases, conservar train/val/test, extraer 30 fotogramas y 75 puntos (21 izquierda, 21 derecha, 33 postura). Cada secuencia tiene 225 coordenadas por fotograma y 6.750 valores en total. Las máscaras son necesarias para distinguir puntos ausentes de ceros reales.

### 8. Ejemplos de representación NPZ y EDA temporal (propuestos, no ejecutados aún)

El vector aplanado sirve para Random Forest/KNN/MLP; la matriz tridimensional para LSTM/GRU. El ejemplo original de exportación era:

```python
# Variables ilustrativas, requieren haber procesado los videos.
np.savez_compressed("asl_citizen_landmarks.npz", X=X, y=y,
                    participantes=participantes, splits=splits)
```

Ejemplo inicial de importación y tabla (el extractor final exporta tres NPZ, no este único archivo):

```python
import numpy as np
import pandas as pd
datos = np.load("/content/asl_citizen_landmarks.npz")
X = datos["X"]
y = datos["y"]
print(X.shape)
print(y.shape)
X_tabular = X.reshape(X.shape[0], -1)
columnas = [f"frame_{t}_feature_{f}" for t in range(X.shape[1]) for f in range(X.shape[2])]
df = pd.DataFrame(X_tabular, columns=columnas)
df["label"] = y
display(df.head())
display(df.describe().T)
display(df.isnull().sum())
print(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
display(df["label"].value_counts())
print(df.shape)
```

Ejemplo temporal:

```python
import matplotlib.pyplot as plt
plt.plot(X[0, :, 0], marker="o")
plt.title(f"Movimiento de la seña: {y[0]}")
plt.xlabel("Fotograma")
plt.ylabel("Coordenada")
plt.show()
```

Compresión:

```python
X = X.astype(np.float32)
np.savez_compressed("asl_citizen_landmarks.npz", X=X, y=y)
```

**Advertencia:** no aplicar `dropna()` indiscriminadamente en el dataset dinámico, pues NaN representa landmarks ausentes de forma esperada. Si se eliminan filas, mantener alineadas etiquetas, máscaras y metadatos. No mezclar las particiones oficiales.

## Fase 3. Preparar el VPS de Oracle Cloud

### 9. Diagnóstico inicial del servidor

Comandos de consulta de recursos y compatibilidad:

```bash
df -h
free -h
nproc
uname -m
lscpu
python3 --version
cat /etc/os-release
```

Resultados comunicados: 2 núcleos, ARM64 (`aarch64`), Ubuntu 20.04.6 LTS, Python del sistema 3.8.10, 11 GiB RAM (9,7 GiB inicialmente disponibles), disco de 194G con 181G inicialmente libres. No cambiar el Python del sistema.

### 10. Preparar carpetas y tmux

```bash
mkdir -p ~/datasets/asl-citizen
cd ~/datasets/asl-citizen
mkdir -p scripts output logs
tmux -V
```

Si faltaban herramientas, se sugirieron estas alternativas de instalación (solo si necesarias):

```bash
sudo apt install tmux wget unzip -y
sudo apt install tmux -y
```

Crear la sesión para descargar:

```bash
tmux new -s asl
```

### 11. Descargar ASL Citizen

Versión inicialmente propuesta (reanudable):

```bash
wget -c https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip
```

Versión con límite de descarga, utilizada posteriormente:

```bash
wget -c --limit-rate=20m https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip
```

Para salir sin detenerla: `Ctrl+B`, luego `D`. Para volver desde fuera de tmux:

```bash
tmux attach -t asl
```

No anidar una sesión dentro de otra; el aviso `sessions should be nested with care` indica que ya se está dentro de tmux. `tmux ls` lista las sesiones.

### 12. Instalar Python 3.11 aislado con uv

```bash
cd ~/datasets/asl-citizen
curl -LsSf https://astral.sh/uv/install.sh | \
env UV_UNMANAGED_INSTALL="$PWD/.tools" sh
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
.tools/uv python install 3.11
.tools/uv venv --python 3.11 .venv
source .venv/bin/activate
python --version
```

La versión instalada y comunicada fue Python 3.11.18. Este procedimiento deja intacto Python 3.8 del sistema.

### 13. Instalar dependencias ARM64

```bash
.tools/uv pip install --only-binary=:all: \
    "mediapipe==0.10.18" \
    "numpy==1.26.4" \
    "opencv-contrib-python==4.11.0.86" \
    pandas \
    tqdm \
    psutil
```

Prueba inicial:

```bash
python - <<'PY'
import mediapipe as mp
import cv2
import numpy as np
import pandas as pd
print("MediaPipe:", mp.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
with mp.solutions.holistic.Holistic(model_complexity=0) as holistic:
    print("Holistic funciona correctamente")
PY
```

### 14. Monitorización y diagnóstico general durante la descarga

Comandos individuales que se compartieron:

```bash
ls -lh ~/datasets/asl-citizen/ASL_Citizen.zip
watch -n 2 'ls -lh ~/datasets/asl-citizen/ASL_Citizen.zip'
htop
top
lsblk
df -h
systemctl list-units --type=service --state=running
docker ps -a
pm2 list
sudo ss -tulpn
ls -lah /etc/nginx/sites-enabled/
sudo du -xhd1 / 2>/dev/null | sort -hr
python3 --version
node --version
npm --version
docker --version
nginx -v
psql --version
git --version
```

`watch` y `top` son interactivos; cerrar con Ctrl+C o la tecla de salida apropiada. El comando `du` puede generar I/O; no ejecutarlo simultáneamente con tareas sensibles si no es necesario.

Bloque completo de inventario del VPS compartido después:

```bash
echo "========== SISTEMA OPERATIVO =========="
cat /etc/os-release
hostname
uptime
uname -a
echo "========== PROCESADOR =========="
lscpu
echo "========== MEMORIA RAM =========="
free -h
echo "========== ALMACENAMIENTO =========="
df -h
lsblk
echo "========== GPU =========="
lspci | grep -Ei 'vga|3d|display'
echo "========== SERVICIOS ACTIVOS =========="
systemctl list-units --type=service --state=running --no-pager
echo "========== CONTENEDORES DOCKER =========="
docker ps -a
echo "========== PROYECTOS PM2 =========="
pm2 list
echo "========== PUERTOS UTILIZADOS =========="
sudo ss -tulpn
echo "========== SITIOS NGINX =========="
ls -lah /etc/nginx/sites-enabled/
echo "========== TECNOLOGIAS INSTALADAS =========="
python3 --version
node --version
npm --version
java -version
docker --version
docker compose version
nginx -v
psql --version
mysql --version
git --version
echo "========== CONSUMO DE CPU =========="
ps -eo pid,comm,%cpu,%mem --sort=-%cpu | head -15
echo "========== CONSUMO DE RAM =========="
ps -eo pid,comm,%cpu,%mem --sort=-%mem | head -15
echo "========== USUARIOS CONECTADOS =========="
who
echo "========== FIN DEL DIAGNOSTICO =========="
```

### 15. Verificar el archivo descargado

```bash
cd ~/datasets/asl-citizen
ls -lh ASL_Citizen.zip
stat -c %s ASL_Citizen.zip
nice -n 15 unzip -tq ASL_Citizen.zip
unzip -Z1 ASL_Citizen.zip | head -30
unzip -Z1 ASL_Citizen.zip | head -20
unzip -Z1 ASL_Citizen.zip | grep -i '\.csv$'
df -h /
ls -lah
```

Tamaño esperado según la captura anterior: 45924134223 bytes. El listado real confirmó `ASL_Citizen/splits/{train,val,test}.csv` y `ASL_Citizen/videos/*.mp4`. El archivo apareció como 43G. No descomprimir todo.

También se propuso revisar el ZIP con Python:

```bash
source .venv/bin/activate
python - <<'PY'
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
PY
```

### 16. Solucionar `ImportError: libGL.so.1`

La comprobación individual mostró que Pandas funcionaba pero OpenCV y MediaPipe fallaban por una biblioteca gráfica ausente:

```bash
python --version
python -c "import mediapipe as mp; print(mp.__version__)"
python -c "import cv2; print(cv2.__version__)"
python -c "import pandas as pd; print(pd.__version__)"
```

Se simuló y ejecutó la instalación de dependencias del sistema:

```bash
sudo apt-get -s install --no-install-recommends libgl1 libglib2.0-0
sudo apt-get install --no-install-recommends libgl1 libglib2.0-0
```

Esta instalación sí modifica paquetes del sistema; no reemplaza Python. El usuario confirmó la instalación de libGL. La siguiente prueba fue interrumpida manualmente con Ctrl+C (`KeyboardInterrupt`), no por un fallo de importación comprobado:

```bash
python - <<'PY'
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0) as holistic:
    print("MediaPipe Holistic funciona correctamente")
PY
```

Pruebas posteriores para detectar en qué paso tardaba:

```bash
python -c "import cv2; print('OpenCV:', cv2.__version__)"
time python -u -c "import mediapipe as mp; print('MediaPipe:', mp.__version__)"
python -u - <<'PY'
import time
inicio = time.time()
print("Importando OpenCV...")
import cv2
print("OpenCV:", cv2.__version__)
print("Importando MediaPipe...")
import mediapipe as mp
print("MediaPipe:", mp.__version__)
print("Importando NumPy...")
import numpy as np
print("NumPy:", np.__version__)
print("Inicializando Holistic...")
with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=0) as holistic:
    print("Probando procesamiento...")
    imagen = np.zeros((480, 640, 3), dtype=np.uint8)
    resultado = holistic.process(imagen)
    print("Holistic funciona correctamente")
print("Tiempo total:", round(time.time() - inicio, 2), "segundos")
PY
```

La imagen negra solo verifica ejecución del motor, no capacidad de reconocer manos reales. El usuario confirmó que la prueba funcionó.

## Fase 4. Selección de clases y extracción temporal

### 17. Inspección inicial de los CSV del ZIP

Muestra columnas, ejemplos y conteos por glosa sin extraer los videos:

```bash
python - <<'PY'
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
PY
```

### 18. `scripts/analizar_dataset.py` — propuesta inicial de análisis

Este script fue sugerido antes de confirmar las rutas del ZIP. Guarda el inventario completo de metadatos y el número de videos por clase y partición.

```bash
nano scripts/analizar_dataset.py
```

```python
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
```

Guardar en nano con Ctrl+O, Enter, Ctrl+X. Ejecutar:

```bash
python scripts/analizar_dataset.py
```

Después de confirmar la estructura, también se ofreció esta alternativa directa en la terminal:

```bash
python - <<'PY'
import zipfile
import pandas as pd
datasets = []
with zipfile.ZipFile("ASL_Citizen.zip") as z:
    for split in ["train", "val", "test"]:
        ruta = f"ASL_Citizen/splits/{split}.csv"
        with z.open(ruta) as archivo:
            df = pd.read_csv(archivo)
        df["split"] = split
        datasets.append(df)
        print(f"\n========== {split.upper()} ==========")
        print("Dimensiones:", df.shape)
        print("Columnas:", df.columns.tolist())
        print(df.head().to_string(index=False))
df = pd.concat(datasets, ignore_index=True)
print("\n========== RESUMEN ==========")
print("Total de videos:", len(df))
print("Total de palabras:", df["Gloss"].nunique())
resumen = pd.crosstab(df["Gloss"], df["split"])
resumen["total"] = resumen.sum(axis=1)
resumen = resumen.sort_values("train", ascending=False)
print("\n========== 100 PALABRAS CON MAS DATOS ==========")
print(resumen.head(100).to_string())
resumen.to_csv("output/vocabulario.csv")
df.to_csv("output/metadata.csv", index=False)
print("\nArchivos generados correctamente")
PY
```

### 19. `scripts/seleccionar_clases.py` — seleccionar 100 clases

Conserva las clases presentes en las tres particiones y prioriza la cantidad de entrenamiento. No selecciona por frecuencia cotidiana. No se cambian los identificadores originales de glosa.

```bash
nano scripts/seleccionar_clases.py
```

```python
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
```

```bash
python scripts/seleccionar_clases.py
```

**Nota:** el extractor definitivo incluye su propio selector cuando no existe `metadata_100.csv`. En la ejecución final hubo 3.469 videos y 100 clases. El CSV comunicado tenía encabezado `Gloss,test,train,val`; por tanto, no se debe asumir un orden de columnas distinto. El conteo definitivo se toma del log de extracción.

### 20. `scripts/extraer_landmarks_asl.py` — extractor definitivo original

Código entregado como archivo descargable y ejecutado en el VPS. Extrae solo un video temporal por vez desde el ZIP, muestrea 30 fotogramas, reinicia el seguimiento entre videos, obtiene 21+21+33 puntos, guarda NaN y máscaras, registra fallos, conserva la división por participante y escribe la caché de forma atómica. El proceso se reanuda al omitir los archivos existentes. El siguiente bloque reproduce íntegramente el archivo original, sin incorporar correcciones posteriores no probadas.

```python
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
```

### 21. Transferencia del extractor desde la laptop

Primer comando sugerido (terminal Unix, con ruta e IP a completar):

```bash
scp ~/Downloads/extraer_landmarks_asl.py ubuntu@IP_DE_TU_VPS:~/datasets/asl-citizen/scripts/
```

En Windows CMD se obtuvo `No such file or directory` porque `~` no se expandió en la ruta local. Luego se encontró el archivo, pero faltaba indicar la llave privada (`Permission denied (publickey)`). Comandos reales del intento:

```cmd
cd Downloads
scp ./extraer_landmarks_asl.py ubuntu@155.181.181.169:~/datasets/asl-citizen/scripts/
```

Buscar nombres de llaves (sin mostrar contenido):

```cmd
dir "%USERPROFILE%\.ssh"
dir /b *.key *.pem *.ppk
```

Comando corregido con nombre de llave de ejemplo:

```cmd
scp -i "%USERPROFILE%\Downloads\ssh-key.key" extraer_landmarks_asl.py ubuntu@155.181.181.169:~/datasets/asl-citizen/scripts/
```

Versión final con rutas absolutas:

```cmd
scp -i "RUTA_DE_TU_LLAVE_PRIVADA" "C:\Users\jojoj\Downloads\extraer_landmarks_asl.py" ubuntu@155.181.181.169:/home/ubuntu/datasets/asl-citizen/scripts/
```

Cambiar `RUTA_DE_TU_LLAVE_PRIVADA` por la ruta real. La IP es la comunicada por el usuario; si se comparte públicamente la bitácora, conviene sustituirla por un marcador. Nunca compartir la llave.

Verificar el archivo desde el VPS:

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
ls -lh scripts/
ls -lh scripts/extraer_landmarks_asl.py
```

### 22. Lanzar el procesamiento de las 100 clases

Crear sesión persistente o nueva ventana si ya está dentro de tmux:

```bash
if [ -n "$TMUX" ]; then
    tmux new-window -n procesar
else
    tmux new -s asl-procesar
fi
```

Dentro de esa sesión, ejecutar una sola instancia del extractor:

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -o pipefail
nice -n 15 python -u scripts/extraer_landmarks_asl.py \
    2>&1 | tee -a logs/procesamiento.log
```

`nice` baja la prioridad relativa, no impone un límite duro de CPU. `tee` conserva el registro. Para desacoplar la sesión: Ctrl+B y luego D. El VPS continúa aunque se cierre SSH o se apague la laptop.

### 23. Revisar el progreso y reanudar si fuera necesario

```bash
cat ~/datasets/asl-citizen/output/clases_100.csv
pgrep -af extraer_landmarks_asl.py
tail -n 20 ~/datasets/asl-citizen/logs/procesamiento.log
tail -f ~/datasets/asl-citizen/logs/procesamiento.log
watch -n 5 'find ~/datasets/asl-citizen/output/cache_holistic30_raw_v1 -name "*.npz" | wc -l'
htop
tmux attach -t asl-procesar
```

`pgrep -af '[e]xtraer_landmarks_asl.py'` es una variante que evita encontrarse a sí misma en ciertos contextos. No iniciar una segunda instancia. `tail -f` y `watch` se detienen con Ctrl+C, sin detener el extractor que está en otra sesión.

Para reanudar, ejecutar de nuevo el comando de la sección 22 solo si el extractor no está activo. La caché evita repetir los videos ya procesados. Para exportar únicamente los resultados parciales, con el extractor detenido:

```bash
python scripts/extraer_landmarks_asl.py --export-only
```

El extractor también admite `--limit 100` para una prueba limitada (opción incluida en el código; en la ejecución real se decidió procesar todas las clases de una vez).

## Fase 5. Resultado de la extracción y transferencia a Colab

### 24. Comprobación completa después del procesamiento nocturno

```bash
cd ~/datasets/asl-citizen
echo "========== PROCESO ACTIVO =========="
pgrep -af '[e]xtraer_landmarks_asl.py'
echo "========== SESIONES TMUX =========="
tmux ls
echo "========== ULTIMO PROGRESO =========="
tail -n 20 logs/procesamiento.log
echo "========== VIDEOS PROCESADOS =========="
find output/cache_holistic30_raw_v1 -name "*.npz" | wc -l
echo "========== ARCHIVOS GENERADOS =========="
ls -lh output/*.npz
echo "========== ERRORES =========="
wc -l output/errores.jsonl
echo "========== MEMORIA RAM =========="
free -h
echo "========== ALMACENAMIENTO =========="
df -h /
echo "========== CARGA DEL SERVIDOR =========="
uptime
```

Resultados reales de la terminal compartida:

```text
3469/3469 [2:04:50<00:00, 2.16s/video, errores=11, ok=3458]
Esta ejecucion: 3458 correctos, 11 errores
landmarks_train.npz: 1799 videos, 100 clases, 33.7 MB
landmarks_val.npz: 366 videos, 100 clases, 6.8 MB
landmarks_test.npz: 1293 videos, 100 clases, 24.1 MB
Archivos exportados. Los videos fallidos no se incluyen; revise el registro.
```

- 3.458 videos exportados de 3.469 (99,68% de extracción exitosa, no accuracy de clasificación).
- 11 fallos (0,32%). 2 h 4 min 50 s de procesamiento.
- 64,6 MB comprimidos en total según los tamaños decimales informados por el extractor.
- Almacenamiento libre: 132G; RAM disponible: 9,4 GiB; carga promedio: 0,81 / 0,61 / 0,67. No había proceso extractor activo al consultar.
- No se ha entrenado aún el modelo dinámico en Colab.

### 25. Inspeccionar errores y dimensiones

```bash
cat ~/datasets/asl-citizen/output/errores.jsonl
```

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
python - <<'PY'
import numpy as np
for split in ["train", "val", "test"]:
    print("\n==========", split.upper(), "==========")
    with np.load(f"output/landmarks_{split}.npz") as datos:
        for clave in datos.files:
            print(clave, datos[clave].shape, datos[clave].dtype)
PY
```

Formas esperadas de X: train `(1799,30,225)`, val `(366,30,225)`, test `(1293,30,225)`. El orden original de puntos es mano izquierda 0–20, mano derecha 21–41 y postura 42–74. Cada punto tiene X/Y/Z. `mask` es `(N,30,75)` y conserva las detecciones. Los archivos contienen además `pose_visibility`, `frame_indices`, `fps`, `duration`, `width`, `height`, `y`, `participantes`, `videos`, `feature_names`.

### 26. Diagnóstico adicional de «no se detectaron manos en ninguno» (nuevo, pendiente de ejecución)

El usuario observó ese mensaje en el registro de errores. Si se refiere a las 11 entradas de `errores.jsonl`, la frase «No se detectaron manos en ningun fotograma» describe cada video rechazado, no todo el dataset. El extractor original contiene esta condición:

```python
mask = np.isfinite(X).all(axis=-1)
if not mask[:, :42].any():
    raise ValueError('No se detectaron manos en ningun fotograma')
```

Por eso el código no debería exportar ningún video sin al menos una mano detectada en algún fotograma. Sin embargo, un video aceptado aún puede tener demasiadas pérdidas de detección. Conviene medir la cobertura real en vez de asumir que todas las muestras son buenas. El siguiente bloque nuevo es de solo lectura; no vuelve a procesar ni elimina archivos:

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
python - <<'PY'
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
PY
```

Interpretación: si el conteo del criterio original es 0 en las tres particiones, se confirma que los 3.458 exportados tienen detecciones. Si la cobertura es baja, inspeccionar los videos y ajustar la extracción antes de entrenar. No es necesario repetir los 3.458 videos únicamente por los 11 fallidos. Las advertencias `Feedback manager requires a model with a single signature inference` no son fallos de detección por sí mismas.

### 27. Descargar archivos a Windows (paso propuesto, aún sin confirmar)

Desde CMD de la computadora local, no desde el VPS:

```cmd
scp -i "RUTA_DE_TU_LLAVE_PRIVADA" ubuntu@155.181.181.169:/home/ubuntu/datasets/asl-citizen/output/landmarks_*.npz "C:\Users\jojoj\Downloads"
```

Después subir los tres NPZ a Colab manteniendo sus particiones independientes. No es necesario descargar los 43 GiB de videos a la laptop.

### 28. Siguiente etapa: importación real de los tres NPZ (nuevo ejemplo, pendiente)

```python
import numpy as np
import pandas as pd
from pathlib import Path

particiones = {}
for split in ('train', 'val', 'test'):
    with np.load(Path('/content') / f'landmarks_{split}.npz', allow_pickle=False) as d:
        particiones[split] = {k: d[k] for k in d.files}
    print(split, particiones[split]['X'].shape)

train = particiones['train']
X_train = train['X']
y_train = train['y']
columnas = [f'f{t:02d}_{nombre}' for t in range(X_train.shape[1])
            for nombre in train['feature_names']]
df_train = pd.DataFrame(X_train.reshape(len(X_train), -1), columns=columnas)
df_train['label'] = y_train
display(df_train.head())
display(df_train['label'].value_counts())
```

No entrenar sin comprobar máscaras y valores faltantes. La normalización dinámica debe preservar desplazamientos de la mano respecto al cuerpo, y la inferencia deberá aplicar el mismo preprocesamiento. Ajustar imputación, escalado y modelos exclusivamente sobre entrenamiento; usar validación para elegir hiperparámetros y prueba solo para evaluación final. Este código no es todavía el notebook de entrenamiento dinámico.

## Inventario de archivos y estado al cierre

| Archivo | Función | Estado |
|---|---|---|
| main.py | Cámara y landmarks de una mano | Código del chat |
| extraer_dataset.py | Imágenes a CSV de coordenadas | Código del chat, con corrección de sufijo |
| landmarks.csv | Dataset estático | Generado por el usuario |
| Detector_Senas_Random_Forest.ipynb | EDA y entrenamiento estático | Notebook original reproducido |
| random_forest.joblib | Clasificador estático | Usuario confirmó que funciona con cámara |
| detectar_senas.py | Inferencia estática | Archivo original reproducido |
| ASL_Citizen.zip | Videos originales | Descargado en VPS |
| scripts/analizar_dataset.py | Explorar vocabulario | Propuesto |
| scripts/seleccionar_clases.py | Selección de 100 glosas | Propuesto; selector también incluido en extractor |
| scripts/extraer_landmarks_asl.py | Extraer secuencias | Archivo original ejecutado |
| output/clases_100.csv | Vocabulario seleccionado | Generado |
| output/metadata_100.csv | Etiquetas y metadatos | Generado según extractor |
| output/cache_holistic30_raw_v1/ | Caché por video | 3.458 archivos |
| output/errores.jsonl | Fallos por video | 11 entradas |
| output/landmarks_train.npz | Entrenamiento dinámico | 1.799 muestras |
| output/landmarks_val.npz | Validación dinámica | 366 muestras |
| output/landmarks_test.npz | Prueba dinámica | 1.293 muestras |
| logs/procesamiento.log | Registro de ejecución | Finalizado |

Pendientes: confirmar cobertura de landmarks, descargar NPZ, realizar EDA temporal, normalizar e imputar sin fuga de información, comparar clasificadores (Random Forest, KNN, MLP y otros supervisados; K-Means/PCA y jerárquico como análisis no supervisado), evaluar participantes no vistos e implementar reconocimiento dinámico. No confundir ASL con LSB ni reconocimiento de señas aisladas con traducción de oraciones completas.


---

# Actualización — 14 de diciembre de 2026 (tarde y noche)

Las fases siguientes se agregan sin modificar las anteriores. Convención usada desde aquí:

- **Ejecutado**: el comando o código se corrió y se indica el resultado obtenido.
- **Resultado confirmado**: valor leído de la salida real del código.
- **Propuesta / pendiente**: sugerencia que todavía no se ejecutó.

## Fase 6. Evaluación del dataset de 100 palabras y primer Random Forest

### 29. Inspección de `output/` (ejecutado)

Se revisaron los NPZ del dataset de 100 palabras con NumPy.

| Partición | Videos | Clases | Participantes | Videos por clase |
|---|---:|---:|---:|---|
| train | 1.799 | 100 | 32 | 16–24 |
| val | 366 | 100 | 5 | 2–6 |
| test | 1.293 | 100 | 11 | 8–20 |

Resultados confirmados:

- Claves de cada NPZ: `X (N,30,225)`, `mask (N,30,75)`, `pose_visibility`, `frame_indices`, `fps`, `duration`, `width`, `height`, `y`, `participantes`, `videos`, `feature_names`.
- Orden de columnas: mano izquierda (0–62), mano derecha (63–125), pose (126–224). Los puntos ausentes son `NaN`.
- Sin participantes compartidos entre particiones.
- Mano izquierda detectada en ~28% de los fotogramas, derecha en ~33%, pose en ~100%; alguna mano en ~43%.
- FPS distintos entre particiones (train 11–25, val ~30, test 15–26).

### 30. Primer Random Forest con estadísticas por video (ejecutado)

Archivos: `scripts/entrenar_random_forest.py` y `entrenar_random_forest_colab.ipynb`.

- Características: forma de cada mano relativa a la muñeca, posición de la muñeca respecto a los hombros, pose (nariz, hombros, codos, muñecas); por video: media, desviación, mínimo, máximo, media en 3 segmentos, velocidad media y fracción de detección (1.226 columnas).
- Problema encontrado: con valores `NaN` el Random Forest de scikit-learn era muy lento (más de 10 minutos sin terminar). Solución: rellenar con 0 y conservar las columnas de detección.
- Resultado confirmado (prueba rápida, 50 árboles): val 62,3% y test 57,6% top-1.

## Fase 7. EDA, limpieza y Random Forest de 100 palabras

### 31. Experimento de limpieza (ejecutado)

Random Forest de 300 árboles; búsqueda en val, modelo final con train+val y evaluación en test.

| Variante | Val top-1 | Test top-1 |
|---|---:|---:|
| Base (sin limpieza) | 69,1% | 66,0% |
| + corrección de manos cruzadas | 67,8% | 65,6% |
| + mano dominante (espejo) | 74,3% | 71,2% |
| + recorte al tramo con manos | 79,0% | 76,0% |
| Recorte sin espejo | 73,8% | 69,7% |
| Todo + descartar videos con pocas manos | 79,4% | 75,3% |

Decisión: usar espejo de la mano dominante + recorte; no corregir manos cruzadas ni descartar videos.

### 32. Notebook `EDA_y_entrenamiento_senas.ipynb` y módulo `senas_pipeline.py` (ejecutado en local, 727 s)

Resultados confirmados (test, 11 personas nuevas):

- Mismo Random Forest, solo train: datos crudos 64,6% → datos limpios 72,7%.
- Modelo final (train+val, 500 árboles, `max_features='sqrt'`, `min_samples_leaf=2`): **top-1 75,2%, top-3 88,2%, top-5 91,7%**.
- Archivos: `output/random_forest_palabras.joblib`, `output/resultados_random_forest.json`, `EDA_y_entrenamiento_senas_ejecutado.ipynb`.

### 33. Programa de cámara `camara_senas.py` (ejecutado por el usuario)

- Graba automáticamente cuando aparecen las manos y predice al bajarlas; muestra la traducción al español y las 3 opciones más probables.
- Prueba sin cámara (ejecutada): la cadena MediaPipe → limpieza → predicción → traducción funciona con secuencias simuladas.
- Prueba con cámara (ejecutada por el usuario, salida de la terminal): confianzas bajas (entre 3% y 52%), tendencia a predecir `TEACH1`,
  y muchas grabaciones descartadas por tener menos de 12 fotogramas con manos.
- Conclusión: con 100 palabras poco útiles y pocos ejemplos por palabra, el modelo no era confiable en vivo. Esto motivó reducir el vocabulario.

## Fase 8. Vocabulario cotidiano de 20 palabras

### 34. Segunda extracción (ejecutada por el usuario en el VPS)

Según lo informado por el usuario: 3.125 de 3.129 videos procesados para 100 palabras cotidianas (`output_cotidiano/`) y un subconjunto de 20 palabras.
En la computadora local solo está disponible el subconjunto de 20 palabras: `Version2/asl_citizen_20_landmarks.tar.gz`.
La carpeta `output_cotidiano/` (100 palabras cotidianas) no se encontró en el proyecto local.

```powershell
tar -xzf Version2/asl_citizen_20_landmarks.tar.gz      # crea output_cotidiano_20/ (no toca output/)
```

### 35. Inspección de `output_cotidiano_20/` (ejecutado)

| Partición | Videos | Participantes |
|---|---:|---:|
| train | 295 | 29 |
| val | 78 | 5 |
| test | 250 | 11 |
| Total | 623 | 45 |

Resultados confirmados:

- Misma estructura de claves y columnas que el dataset anterior; la máscara coincide con los `NaN`.
- 20 palabras: AFTERNOON, BYE, ENGINEER, GOOD, HELLO, HELP, HOW1, ME, MORNING, NEED, NIGHT1, NO, PLEASE, SORRY, STUDENT, THANKYOU, UNDERSTAND, UNIVERSITY, YES, YOU.
- Train: 13–17 videos por palabra; val: 3–5; test: 10–17.
- Sin participantes, videos ni coordenadas repetidas entre particiones.
- Detección: mano izquierda 22,5%, derecha 29,5%, alguna 40,5%, ambas 11,6%, pose 99,9% de los fotogramas.
- Duración: mediana 2,4 s; hay videos largos (hasta 22,1 s). FPS entre 15 y 31.
- Relación con el dataset anterior: la única palabra común es `NIGHT1`, y sus 39 videos son los mismos archivos con las mismas coordenadas.
  Por eso **no se unieron los datasets**. El participante `P41` aparece en train del nuevo dataset y no estaba en el anterior.

### 36. Nuevo módulo `preprocesamiento.py` (versión 2.0)

Contenido: configuración, limpieza (mano dominante, interpolación solo de huecos internos ≤ 3 fotogramas, recorte con margen de 2 fotogramas y remuestreo a 16),
características por fotograma (forma relativa a la muñeca, distancias entre dedos, apertura, 15 ángulos de flexión, normal de la palma, dirección de la mano,
posición respecto a los hombros, distancias a nariz, boca, hombros y pecho, relación entre manos, brazos), características por video (estadísticas,
3 segmentos, inicio/final, desplazamiento, velocidad, aceleración, recorrido, dirección neta, giro de la palma, detección y fracción activa; 1.788 columnas),
aumento de datos, red neuronal sigmoide propia (`RedNeuronalSigmoide`) y `predecir_secuencia` para la cámara.

Problema encontrado: la red neuronal en NumPy tardaba ~0,45 s por época. Solución: mini-lotes de 64 y actualización de pesos en el mismo arreglo (~0,21 s por época).

### 37. Experimentos preliminares en local (ejecutados)

Validación cruzada de 5 grupos por participante sobre train+val (373 videos). En estas pruebas preliminares también se miró test para orientar el diseño;
en el notebook final las decisiones se toman solo con validación cruzada.

| Características | Modelo | CV accuracy | Test accuracy |
|---|---|---:|---:|
| Crudas | Random Forest | 67,9% | 69,6% |
| Normalizadas (proyecto anterior) | Random Forest | 74,5% | 72,4% |
| Mejoradas sin recorte | Random Forest | 84,5% | 85,6% |
| Mejoradas sin mano dominante | Random Forest | 80,2% | 81,6% |
| Mejoradas completas | Random Forest | 82,8% | 87,2% |
| Mejoradas completas | SVM (C=10) | 82,0% | 86,0% |
| Mejoradas completas | MLP scikit-learn | 83,1% | 87,6% |
| Mejoradas completas | Red sigmoide propia | 85,5% | 89,6% |
| Mejoradas + 4 variantes de aumento | Random Forest | 85,0% | 89,2% |
| Mejoradas + 4 variantes de aumento | Red sigmoide propia | 87,7% | 89,6% |

Conclusión preliminar: la ingeniería de características es la mejora más grande; el aumento de datos ayuda poco pero de forma consistente.

### 38. Notebook final `Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb` (ejecutado en local, modo rápido)

Todo se comparó con validación cruzada de 5 grupos por participante (373 videos + 4 variantes por video solo en entrenamiento).

F1 macro en validación cruzada según las características:

| Características | RF sin aumento | RF con aumento | SVM sin aumento | SVM con aumento |
|---|---:|---:|---:|---:|
| Crudas | 66,7% | 67,3% | 55,5% | 58,1% |
| Normalizadas (versión anterior) | 74,1% | 75,9% | 67,5% | 71,2% |
| Mejoradas sin recorte | 84,8% | 83,4% | 76,9% | 77,8% |
| Mejoradas sin mano dominante | 81,2% | 82,8% | 78,8% | 80,5% |
| Mejoradas completas | 82,7% | 84,9% | 82,2% | 84,0% |

Modelos optimizados:

| Modelo | F1 macro (validación cruzada) | Accuracy en prueba (informativo) |
|---|---:|---:|
| Red neuronal sigmoide propia | 87,5% | 90,8% |
| **MLP de scikit-learn (elegido)** | **87,1%** | **88,8%** |
| Random Forest | 85,8% | 88,0% |
| SVM | 85,6% | 89,2% |
| KNN | 80,4% | 81,6% |
| Árbol de decisión | 70,4% | 74,0% |
| Naive Bayes | 62,7% | 65,6% |

Resultado confirmado del modelo elegido (capa oculta de 64 neuronas, activación logística): accuracy **88,8%**, balanced accuracy 88,7%,
F1 macro **88,6%**, F1 ponderado 88,7%. **No se alcanzó el objetivo de 90%.**

- Palabras más débiles: GOOD (F1 43,5%), THANKYOU (52,2%) y AFTERNOON (66,7%).
- 10 de los 28 errores son entre GOOD y THANKYOU; 5 son entre NIGHT1 y AFTERNOON.
- Con umbral de confianza 0,8 (elegido con validación cruzada) se acepta el 84% de las señas y de esas acierta el 94,8%.
- No supervisado: K-Means con mejor silhouette en k = 2 (0,30); con k = 20, ARI 0,46 y pureza 0,57. PC1 + PC2 explican 35,9%.

### 39. Cambio de regla de selección que se probó y se descartó (ejecutado)

Se deja registrado porque afecta la validez del resultado.

1. Regla original: entre los modelos optimizados, mejor F1 de validación cruzada; si hay menos de 1 punto de diferencia, el más rápido. Elige el MLP: 88,8% en prueba.
2. **Después de haber visto la tabla de prueba**, se probó otra regla (incluir también las versiones sin optimizar y desempatar a 0,5 puntos).
   Esa regla eligió la red propia, con 90,8% en prueba.
3. Se descartó y se volvió a la regla original: cambiar de regla conociendo la prueba infla el resultado. Además, el desempate dependía de 0,005 ms.

El resultado que se reporta es 88,8%. La diferencia con 90,8% son 5 videos de 250.

### 40. Problemas encontrados al ejecutar el notebook

| Problema | Solución |
|---|---|
| La búsqueda de Random Forest superó 30 minutos en una celda | Menos árboles y combinaciones en modo rápido |
| Una corrida se detuvo al pasar 1 hora en una celda, con la PC casi sin memoria | Se repitió sin límite de tiempo |
| Si ganaba la red propia, no se podía guardar: al recargar `preprocesamiento.py` cambiaba su clase | Se conserva la misma clase al recargar (sección 24) |

## Fase 9. App Android "Manos y Voz"

### 41. Qué hace (construido)

Carpeta `app_android/`. Reconoce las 20 señas con la cámara del celular, las dice en voz alta en español y las muestra en texto. También escucha a la otra
persona y pasa lo que dice a texto. Tiene modo normal y modo VR (pantalla dividida para casco). Funciona sin internet; solo pide cámara y micrófono.

- Puntos del cuerpo: MediaPipe Tasks Holistic. En una foto de prueba, los puntos de las manos coinciden con los de la versión usada para el dataset
  (diferencia media de 0,0005).
- Preprocesamiento y red neuronal reescritos en Java.
- Voz: la voz en español del celular o, si no hay, 43 audios grabados con Piper (es_MX).
- Escucha: Vosk en español. El micrófono se pausa mientras el celular habla.
- Frases: une palabras seguidas ("bien" + "mañana" → "Buenos días").

### 42. Filtro de señas desconocidas (ejecutado)

Problema: con umbral 0,8 el modelo aceptaba cerca del 22% de señas que no son ninguna de las 20, y el celular las diría en voz alta.
Se entrenó aparte una regresión logística (`scripts/entrenar_filtro_desconocidas.py`) que separa "una de las 20" de "otra seña", usando como desconocidas
las palabras del dataset anterior (sin NIGHT1). **No cambia el modelo final ni une los datasets:** solo decide si la app habla.

| En prueba, personas nuevas | Sin filtro | Con filtro |
|---|---:|---:|
| Desconocidas dichas por error (palabras vistas por el filtro) | 22,6% | 11,4% |
| Desconocidas dichas por error (30 palabras nunca vistas) | 21,6% | 13,5% |

El filtro deja pasar el 97,2% de las señas conocidas. Los datasets siguen sin tener ejemplos de reposo ni de movimientos que no son señas.

### 43. Pruebas realizadas en la PC (ejecutadas)

`app_android/pruebas/Probar.java` usa el mismo código que corre en el celular:

- Predicciones iguales a Python: 250 de 250 (diferencia máxima de probabilidad: 0,0000014).
- Misma palabra con el celular vertical u horizontal: 250 de 250.
- Cámara simulada con los videos de prueba seguidos, a 12 imágenes por segundo: de 250 señas, 176 dichas bien (70%), 9 dichas mal, 54 no dichas por
  duda o por el filtro y 11 no detectadas. Es un caso exigente, porque casi no hay pausa entre videos.
- La pausa para cerrar una seña (0,35 s) se eligió con validación.
- Audios de respaldo: un reconocedor de voz entendió casi todas las frases; las 12 palabras más cortas se comprobaron contra un vocabulario limitado.

**Pendiente: probar en un celular real.** La app compila y está firmada, pero no se ejecutó en un celular ni en un emulador.

## Estado e inventario actualizado

| Archivo | Uso | Estado |
|---|---|---|
| `Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb` | Notebook final para Colab | Ejecutado en local |
| `Detector_Senas_Dinamicas_20_Proyecto_Final_ejecutado.ipynb` | El mismo notebook con salidas y gráficos | Generado |
| `Detector_Senas_Modelo_Final.zip` | Modelo y preprocesamiento exportados | Generado, recarga comprobada |
| `preprocesamiento.py` | Limpieza, características, aumento, red propia e inferencia | Versión 2.0 |
| `output_cotidiano_20/` | Dataset de 20 palabras | En uso |
| `output/` | Dataset anterior de 100 palabras | Sin cambios |
| `app_android/` | Código de la app | Compila |
| `app_android/construido/ManosYVoz.apk` | App para instalar | Falta probar en celular |
| `scripts/entrenar_filtro_desconocidas.py` | Filtro de la app | Ejecutado |
| `scripts/exportar_modelo_android.py` | Pasa el modelo a la app | Ejecutado |
| `scripts/generar_voz_app.py` | Audios de respaldo | Ejecutado |

Propuestas (no ejecutadas):

- Probar la app con varias personas y medir aciertos en vivo.
- Grabar ejemplos propios de reposo, movimientos que no son señas y de las 20 palabras con el celular.
- Conseguir más ejemplos de GOOD, THANKYOU, AFTERNOON y NIGHT1.
- Probar un modelo temporal ligero (GRU o CNN 1D) y los puntos de la cara.
- Ampliar el vocabulario como experimento aparte.

Para completar personalmente: nombre, "Qué aprendí de la asignatura", sugerencias y conclusión final (secciones 28 a 30 del notebook).

# Actualización — 15 de diciembre de 2026

## Fase 10. Laboratorio con la cámara de la PC

### 44. Prueba del modelo de 20 palabras (ejecutada)

Se creó `laboratorio_senas.py` para probar el modelo del notebook largo con la cámara. En la primera sesión se registraron 120 intentos automáticos, de los que 58 fueron aceptados, a unas 14 imágenes por segundo. No se marcó qué palabra se hacía en cada intento, por lo que **no se puede calcular el porcentaje de aciertos con la cámara**.

## Fase 11. Dataset en CSV y notebook final

### 45. Por qué se rehízo el notebook

El notebook largo empezaba con un archivo comprimido y arreglos `.npz`, usaba 1.788 características por video y tenía pasos que no se vieron en clase. Se hizo uno nuevo siguiendo los ejemplos de la carpeta `Referencia/`: librerías, conexión del dataset, EDA con gráficos, limpieza y después cada modelo con su justificación.

### 46. Crear el CSV (ejecutado)

```powershell
python scripts/crear_csv_senas.py
```

Junta `landmarks_train.npz`, `landmarks_val.npz` y `landmarks_test.npz` de `output_cotidiano_20/` en `senas_20_palabras.csv`: 18.690 filas por 101 columnas, 6 MB. No limpia ni rellena nada. Los archivos originales no se modificaron.

### 47. Notebook `Reconocimiento_Senas_Proyecto_Final.ipynb` (ejecutado en la laptop)

- Se usa la mano que más aparece en cada video. De la otra solo se guarda cuánto tiempo se ve.
- Se eliminan los fotogramas sin mano: quedan 7.317 de 18.690, sin perder ningún video.
- La posición se mide respecto a los hombros y se calculan 17 medidas. `largo_anular` se elimina por su correlación con los dedos vecinos.
- Los outliers se reemplazan por el límite de 3 veces el IQR, calculado con train.
- Cada video queda en una fila de 65 columnas: promedio al inicio, al medio y al final, desviación estándar y `otra_mano`.

| Modelo | Accuracy val | Accuracy test | F1 test |
|---|---:|---:|---:|
| Red neuronal propia (32 neuronas, η = 0,05, 60 épocas) | 0,885 | 0,824 | 0,823 |
| Regresión logística (C = 1) | 0,859 | 0,792 | 0,793 |
| Random Forest (200 árboles) | 0,833 | 0,828 | 0,824 |
| KNN (K = 3) | 0,821 | 0,776 | 0,774 |
| Naive Bayes | 0,769 | 0,744 | 0,757 |
| Perceptrón | 0,769 | 0,736 | 0,737 |
| Árbol de decisión (max_depth = 8) | 0,692 | 0,712 | 0,712 |

El modelo se eligió con val, no con test. Con otros pesos iniciales, el accuracy de la red en val va de 0,846 a 0,885.

**Comparación con el notebook largo:** el nuevo baja de 88,8% a 82,4% en test. A cambio usa 65 columnas en vez de 1.788, no usa aumento de datos y solo tiene modelos vistos en clase.

### 48. Orden de los archivos (ejecutado)

- `Proyecto_ordenado/` reúne copias de las dos versiones por pasos.
- `Proyecto_ordenado/Scripts_python/` tiene cada programa por separado: los del VPS, los de la PC antes del preprocesamiento y los posteriores. Los del VPS, menos el extractor, se recuperaron de esta bitácora.

### 49. Pendiente

- Ejecutar el notebook nuevo en Colab con el CSV en Drive.
- Traer del servidor el script que extrajo las 20 palabras.
- El laboratorio y la app siguen usando el modelo del notebook largo.
- Completar personalmente "Qué aprendí de la asignatura", "Sugerencias de mejora" y "Conclusión final de la asignatura".
