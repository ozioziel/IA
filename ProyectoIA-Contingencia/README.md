# SonicMood: reconocimiento de emociones musicales

Proyecto final de Inteligencia Artificial. Entrenamos modelos que reconocen cuatro emociones (Euforia, Tensión, Melancolía y Serenidad) en ventanas cortas de audio. Usamos el dataset DEAM. El modelo queda preparado para funcionar en tiempo real en un visualizador musical.

## Archivos

| Archivo | Contenido |
|---|---|
| `SonicMood_Proyecto_Final_IA.ipynb` | Notebook principal (EDA, preprocesamiento, modelos, evaluación y exportación) |
| `SonicMood_Dataset.zip` | Dataset unificado, listo para subir a Colab |
| `pagina/index.html` | Página del proyecto (se abre con doble clic) |
| `Bitacora_SonicMood.md` | Registro cronológico de decisiones, problemas y soluciones |
| `README.md` | Este archivo |
| `herramientas/` | Scripts usados para crear el dataset, el notebook y la página (no se necesitan en Colab) |

## Dataset

`SonicMood_Dataset.zip` une las anotaciones de DEAM, 215 características calculadas desde los MP3 y los metadatos:

- `canciones.csv`: una fila por canción (artista, título, género, emoción dominante, grupo y partición).
- `ventanas_1s`, `3s`, `5s` y `10s.parquet`: una fila por cada instante anotado, con sus características y su emoción.
- `audio_ejemplos/`: algunas canciones para escuchar y probar el modelo.

Los archivos originales están en https://cvml.unige.ch/databases/DEAM/. El notebook descarga solo los que necesita.

## Ejecución en Google Colab

1. En Google Drive, crea la carpeta `SonicMood` y sube ahí `SonicMood_Dataset.zip`, sin descomprimir. También se puede subir al almacenamiento temporal de Colab (`/content`), pero se borra al cerrar la sesión.
2. Abre `SonicMood_Proyecto_Final_IA.ipynb` en Colab.
3. Ejecuta `Entorno de ejecución > Ejecutar todas` y acepta el permiso de Google Drive.
4. Al final se descarga `SonicMood_Modelo_Final.zip` con el modelo y su configuración.

El notebook descarga `features.zip` (601 MB) para el EDA. Si ya lo tienes, súbelo a la misma carpeta de Drive y lo copiará desde ahí.

Si falta `SonicMood_Dataset.zip`, el notebook descarga los MP3 (1.3 GB) y calcula las características. Eso agrega cerca de una hora.

Los resultados intermedios se guardan en `MyDrive/SonicMood/cache_sonicmood/`. Para no usar Drive, pon `USAR_GOOGLE_DRIVE = False`.

## Ejecución local (opcional)

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install numpy pandas scikit-learn matplotlib seaborn librosa soundfile joblib mlxtend pyarrow jupyter
```

```powershell
.venv\Scripts\jupyter notebook SonicMood_Proyecto_Final_IA.ipynb
```

Si ejecutas localmente, coloca `SonicMood_Dataset.zip`, `DEAM_Annotations.zip` y `features.zip` en la misma carpeta que el notebook.

## Contenido del paquete exportado

`SonicMood_Modelo_Final.zip` contiene:

- `modelo_final.joblib`: pipeline completo (imputación, selección de columnas, escalado y modelo).
- `preprocesamiento.joblib` y `label_encoder.joblib`.
- `sonicmood_caracteristicas.py`: el extractor de características, el mismo que se usó para entrenar.
- `caracteristicas.json`, `config_audio.json`, `metricas.json` y `requirements.txt`.

Ejemplo de uso en la futura aplicación:

```python
import joblib, sonicmood_caracteristicas as smc
modelo = joblib.load('modelo_final.joblib')
# buffer: últimos N segundos de audio mono a 22050 Hz (N = duracion_ventana_s en config_audio.json)
probabilidades = modelo.predict_proba(smc.extraer_caracteristicas(buffer)[None, :])[0]
```

## Licencia de los datos

DEAM se distribuye bajo licencia Creative Commons No Comercial (BY-NC). Este proyecto tiene fines académicos.
