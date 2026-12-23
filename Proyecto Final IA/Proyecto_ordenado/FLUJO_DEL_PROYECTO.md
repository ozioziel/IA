# Flujo del proyecto: reconocimiento de señas de ASL

El proyecto reconoce señas aisladas de ASL (lengua de señas americana) a partir de videos. No reconoce lengua de señas boliviana ni traduce frases completas.

La versión final usa 20 palabras. Antes se hizo una con 100 palabras, que se explica al final.

```text
1. VPS            Videos de ASL Citizen (ZIP de 43 GB)
                       |   MediaPipe: 30 fotogramas por video
                       v
                  landmarks_train.npz, landmarks_val.npz, landmarks_test.npz
                       |
2. PC                  |   crear_csv_senas.py
                       v
                  senas_20_palabras.csv   (una fila por fotograma)
                       |
3. COLAB               |   read_csv
                       v
                  EDA -> limpieza -> medidas de la mano -> una fila por video
                       |
                       v
                  Modelos -> métricas -> comparación -> modelo final
```

## Carpetas

| Carpeta | Qué contiene |
|---|---|
| `Scripts_python/` | Todos los programas de Python por separado: los del VPS y los de la PC, con un `LEEME.md` que explica cada uno |
| `Version_2_20_palabras/` | **La versión final** |
| `Version_1_100_palabras/` | La primera versión |

Dentro de cada versión están los pasos en orden: `1_servidor`, `2_dataset_preparado`, `3_notebook` y `4_modelo_y_resultados`. La versión 2 tiene además `5_laboratorio`, para probar las 20 palabras con la cámara.

## Paso 1. VPS: de videos a puntos

Se usó un servidor porque el dataset pesa 43 GB. El programa lee cada video del ZIP, toma 30 fotogramas repartidos y usa MediaPipe para ubicar 21 puntos de cada mano y 33 del cuerpo. Si una mano no se ve, se guarda como dato faltante (NaN).

El resultado son tres archivos `.npz`, uno para cada grupo. Ninguna persona está en más de un grupo.

| Grupo | Videos | Personas | Para qué se usa |
|---|---:|---:|---|
| train | 295 | 29 | Entrenar |
| val | 78 | 5 | Elegir hiperparámetros y modelo |
| test | 250 | 11 | Resultado final |

El script que extrajo estas 20 palabras se quedó en el servidor; ver `Version_2_20_palabras/1_servidor/comandos_servidor.md`. El de las 100 palabras, que hace lo mismo, está en `Scripts_python/1_VPS/06_extraer_landmarks_asl.py`.

## Paso 2. PC: de puntos a un CSV

Los `.npz` no se pueden abrir con `read_csv`, así que se juntaron en un solo archivo con `crear_csv_senas.py`:

```powershell
python scripts/crear_csv_senas.py
```

El resultado es `senas_20_palabras.csv`: 18.690 filas (623 videos por 30 fotogramas) y 101 columnas.

- 7 columnas son del video: `video`, `palabra`, `participante`, `split`, `duracion`, `fps` y `fotograma`.
- 84 columnas son las posiciones x, y de los 21 puntos de cada mano.
- 10 columnas son la nariz, los hombros y los codos.

Aquí no se limpia nada, los NaN siguen en el archivo. La limpieza se hace en el notebook para que se vea. La coordenada z no se guardó porque es una profundidad estimada y no se usa.

## Paso 3. Notebook: del CSV al modelo

Archivo: `Reconocimiento_Senas_Proyecto_Final.ipynb`

| Qué se hace | Por qué |
|---|---|
| EDA: palabras, personas, duración, valores faltantes | Para saber qué hay que limpiar |
| Elegir la mano principal | Para que la seña sea igual si la persona usa la derecha o la izquierda |
| Eliminar fotogramas sin mano (quedan 7.317) | Rellenarlos sería inventar una posición |
| Medir la posición respecto a los hombros | Para que no importe dónde está la persona en la imagen |
| Calcular 17 medidas de la mano | Se entienden mejor que 42 coordenadas |
| Duplicados, outliers (3 × IQR) y correlaciones | Igual que en los ejemplos de clase. Se quita `largo_anular` y quedan 16 medidas |
| Dividir el video en inicio, medio y final | Para no perder el movimiento |
| Escalar con `StandardScaler` | Para que todas las columnas pesen igual |

Al final queda una tabla de **623 filas (una por video) y 65 columnas**.

## Paso 4. Resultados

| Modelo | Hiperparámetro elegido con val | Accuracy val | Accuracy test |
|---|---|---:|---:|
| **Red neuronal (cálculos de papel)** | 32 neuronas, η = 0,05 | **0,885** | **0,824** |
| Regresión logística | C = 1 | 0,859 | 0,792 |
| Random Forest | 200 árboles | 0,833 | 0,828 |
| KNN | K = 3 | 0,821 | 0,776 |
| Naive Bayes | - | 0,769 | 0,744 |
| Perceptrón | - | 0,769 | 0,736 |
| Árbol de decisión | max_depth = 8 | 0,692 | 0,712 |

El modelo final es la red neuronal porque tiene el mejor accuracy en val. Random Forest acierta 1 video más en test, pero test no se usa para elegir. Lo que más se confunde es "bien" con "gracias".

## Cómo ejecutar el notebook en Colab

1. Subir `senas_20_palabras.csv` a Mi unidad de Google Drive.
2. Abrir `Reconocimiento_Senas_Proyecto_Final.ipynb` en Colab.
3. Entorno de ejecución → Ejecutar todas, y aceptar el permiso de Drive.

Tarda cerca de un minuto en la laptop. El servidor ya no hace falta.

## Versiones anteriores

**Versión 1, 100 palabras.** Se eligieron las palabras con más videos (3.458 en total) y se entrenó un Random Forest: 75,2% en test. Al probarla con la cámara las confianzas eran bajas (entre 3% y 52%) y muchas palabras eran poco útiles para conversar. Por eso se pasó a 20 palabras. Los dos datasets no se unieron.

**Versión 2, notebook largo.** Está en las carpetas `anterior/` de la versión 2. Usa los `.npz` directamente, 1.788 características por video, aumento de datos y más modelos, y llegó a 88,8% en test. El notebook nuevo tiene un accuracy menor (82,4%), pero usa 65 columnas que se pueden explicar y solo los modelos vistos en clase. El laboratorio con cámara y la app del celular todavía usan el modelo del notebook largo.

## Qué quedó fuera de esta carpeta

Aquí solo hay copias; los originales siguen en la carpeta principal del proyecto. Ahí también están `app_android/`, el primer prototipo de letras (`dataset/`, `landmarks.csv`) y `Bitacora_Detector_Senas_actualizada.md`, con el detalle de todo lo que se hizo.
