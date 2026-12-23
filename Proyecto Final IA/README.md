# Reconocimiento de señas (ASL) — 20 palabras

Proyecto Final de Inteligencia Artificial. Se reconocen 20 señas aisladas de ASL usando la posición de la mano en el video.

## Notebook final

`Reconocimiento_Senas_Proyecto_Final.ipynb` parte de un solo archivo, `senas_20_palabras.csv`.

1. Subir `senas_20_palabras.csv` a Mi unidad de Google Drive.
2. Abrir el notebook en Colab.
3. Entorno de ejecución → **Ejecutar todas** y aceptar el permiso de Drive.

**Resultado:** red neuronal con los cálculos hechos en papel, accuracy 82,4% y F1 macro 82,3% en 11 personas que no participaron en el entrenamiento. Las palabras que más se confunden son "bien" y "gracias".

| Archivo | Descripción |
|---|---|
| `senas_20_palabras.csv` | Dataset: 18.690 fotogramas de 623 videos |
| `Reconocimiento_Senas_Proyecto_Final.ipynb` | Notebook para Colab |
| `Reconocimiento_Senas_Proyecto_Final_ejecutado.ipynb` | El mismo notebook ejecutado en la laptop, con gráficos. Solo cambia la celda que carga el CSV |
| `scripts/crear_csv_senas.py` | Crea el CSV desde los archivos del servidor |
| `Proyecto_ordenado/` | Todo el proyecto por pasos; empezar por `FLUJO_DEL_PROYECTO.md` |

Para explicar el proyecto completo, desde el servidor hasta el modelo, ver `Proyecto_ordenado/FLUJO_DEL_PROYECTO.md`.

---

# Versión anterior: notebook largo

Lo que sigue corresponde a `Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb`. Se conserva porque el laboratorio con cámara y la app usan su modelo.

## Resultado

Modelo final: red neuronal MLP (64 neuronas sigmoides). Con 11 personas que no participaron en el entrenamiento: **accuracy 88,8% y F1 macro 88,6%**. No se alcanzó el objetivo de 90%; las palabras más difíciles son GOOD, THANKYOU y AFTERNOON.

## Ejecutar el notebook en Google Colab

1. Abrir `Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb` en Colab (Archivo → Subir notebook).
2. Subir a `/content/` **uno** de estos dos:
   - `Version2/asl_citizen_20_landmarks.tar.gz` (recomendado, 11 MB; el notebook lo descomprime), o
   - la carpeta `output_cotidiano_20/` con `landmarks_train.npz`, `landmarks_val.npz`, `landmarks_test.npz`, `metadata_20.csv` y `clases_20.csv`.
3. Entorno de ejecución → **Ejecutar todas**. Las celdas deben ejecutarse en orden, porque `preprocesamiento.py` se escribe por partes.
4. Al final se descarga `Detector_Senas_Modelo_Final.zip`.

No hace falta subir `preprocesamiento.py`: el notebook lo crea. La carpeta `output/` (dataset anterior) es opcional; solo se usa para
comprobar que no hay videos repetidos con el dataset anterior.

`MODO_RAPIDO = True` (celda de configuración) usa búsquedas de hiperparámetros pequeñas. Con `False` las búsquedas son más grandes y tarda bastante más.

## Laboratorio: probar el modelo con la cámara de la PC

```
python laboratorio_senas.py
```

Muestra la cámara, las 20 probabilidades, el historial de intentos, una comparación con las personas del dataset y los aciertos por palabra. Guarda los intentos en `laboratorio/` (puntos del cuerpo, sin imágenes).

## Ejecutar en local

```
pip install -r requirements.txt
jupyter notebook Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb
```

Las rutas se pueden cambiar con variables de entorno: `SENAS_DATOS` (carpeta con los NPZ), `SENAS_TAR`, `SENAS_SALIDA` y `SENAS_ANTERIOR`.

## Contenido del ZIP exportado

| Archivo | Contenido |
|---|---|
| `modelo_final.joblib` | Modelo entrenado (incluye el escalador si el modelo lo usa) |
| `label_encoder.joblib` | Orden de las 20 clases |
| `preprocesamiento.py` | Limpieza, características, aumento y `predecir_secuencia` (mismo código del notebook) |
| `preprocesamiento.joblib` | Configuración del preprocesamiento y nombres de características |
| `config_modelo.json` | Modelo, hiperparámetros, clases, umbral de confianza, fotogramas y versiones |
| `config_mediapipe.json` | Configuración de MediaPipe Holistic y orden de los landmarks |
| `caracteristicas.json` | Nombres de las características en orden |
| `traducciones.json` | Equivalencias en español |
| `metricas.json` | Métricas de validación cruzada y de prueba |
| `requirements.txt` | Versiones usadas al entrenar |

Para usar el modelo fuera de Colab:

```python
import joblib, preprocesamiento as pp
modelo = joblib.load('modelo_final.joblib')
clases = joblib.load('label_encoder.joblib').classes_
resultado = pp.predecir_secuencia(modelo, fotogramas, clases, umbral=UMBRAL)   # fotogramas: array (t, 225)
```

Usar la misma versión de scikit-learn que figura en `config_modelo.json`.

## Archivos del proyecto

| Archivo | Descripción |
|---|---|
| `Detector_Senas_Dinamicas_20_Proyecto_Final.ipynb` | Notebook largo (20 palabras) |
| `Detector_Senas_Dinamicas_20_Proyecto_Final_ejecutado.ipynb` | El mismo notebook ejecutado en local, con salidas y gráficos |
| `Detector_Senas_Modelo_Final.zip` | Modelo final exportado por esa ejecución |
| `laboratorio_senas.py` | Laboratorio con cámara para la PC (modelo de 20 palabras) |
| `app_android/` | App para celular y casco VR; ver `app_android/README.md` |
| `preprocesamiento.py` | Módulo de preprocesamiento (lo genera también el notebook) |
| `output_cotidiano_20/` | Dataset de 20 palabras (extraído de `Version2/asl_citizen_20_landmarks.tar.gz`) |
| `output/` | Dataset anterior de 100 palabras (no se modifica) |
| `EDA_y_entrenamiento_senas.ipynb`, `senas_pipeline.py`, `camara_senas.py` | Versión anterior (100 palabras, Random Forest) |
| `Bitacora_Detector_Senas_actualizada.md` | Bitácora técnica con todas las fases |

Alcance: el modelo reconoce señas aisladas de ASL (no lengua de señas boliviana) y no traduce frases completas.
