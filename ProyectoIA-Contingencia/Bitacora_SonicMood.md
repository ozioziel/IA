# Bitácora del proyecto SonicMood

Registro cronológico de las fases, comandos, decisiones, problemas y soluciones del proyecto. Se actualiza durante todo el desarrollo.

---

## Fase 1: preparación del notebook de entrenamiento (14/12/2026)

### 1.1 Inspección inicial de la carpeta

Archivos encontrados en la carpeta del proyecto:

| Archivo | Tamaño | Observación |
|---|---|---|
| `DEAM_Annotations.zip` | 4.7 MB | 3619 entradas |
| `features.zip` | 601.5 MB | 1802 CSV (`features/<song_id>.csv`) |
| `Sin confirmar 906909.crdownload` | 32 MB | Descarga incompleta de Chrome |

**Problema:** el archivo `.crdownload` no es el audio. Al leer las cabeceras del zip parcial se ve que contiene `features/258.csv`, `features/257.csv`, etc. Es una **segunda descarga, incompleta, de `features.zip`**. `DEAM_audio.zip` no está en la carpeta.

**Problema:** el disco `C:` tenía solo ~1.5 GB libres. Un intento de descomprimir `features.zip` (unos 1.8 GB descomprimido) falló con `No space left on device` y se borró la extracción parcial. **Solución:** el notebook lee los CSV directamente desde el zip, sin descomprimirlo.

Comandos usados (resumen):

```bash
python -c "import zipfile; ...namelist()..."   # listar contenido de los zip
python - <<EOF ... struct.unpack(...) EOF      # leer cabeceras del .crdownload
python -c "zipfile.ZipFile('DEAM_Annotations.zip').extractall('datos')"
```

### 1.2 Revisión de las anotaciones (datos reales verificados)

- `annotations averaged per song/dynamic (per second annotations)/arousal.csv` y `valence.csv`: 1802 filas (`song_id` 2 a 2058). Columnas `sample_15000ms` ... `sample_626500ms`.
- Frecuencia: 2 Hz (cada 500 ms), empezando en el segundo 15.
- 1744 canciones tienen 60 instantes (segundos 15 a 44.5). Las canciones 2001 a 2058 son completas y tienen hasta 1224 instantes.
- Escala dinámica observada: valencia entre -0.832 y 0.716, activación entre -0.772 y 0.898. Es coherente con el rango [-1, 1] del manual.
- En el formato largo hay 3 instantes sin activación y 4 sin valencia: al final de algunas canciones completas, un archivo tiene una columna más que el otro.
- Estáticas: `static_annotations_averaged_songs_1_2000.csv` (1744 canciones, columnas con espacio inicial: `' valence_mean'`) y `static_annotations_averaged_songs_2000_2058.csv` (58 canciones, con columnas adicionales de máximo y mínimo). Escala 1 a 9.
- Por anotador: hay un CSV por canción, con una fila por anotador y sin columna de identificador.
- No existe archivo de desviación estándar de las dinámicas promediadas, aunque el manual lo menciona.

Clases con umbral 0 (calculadas sobre los 130 002 instantes): Euforia 49.4%, Melancolía 21.2%, Tensión 15.7%, Serenidad 13.7%.
Instantes cerca del punto neutral: 22.7% con margen 0.05 y 41.0% con margen 0.10. El 29.1% de las canciones cambia de cuadrante en el tiempo.

### 1.3 Revisión de las características precalculadas

- 1802 CSV con separador `;`, 261 columnas: `frameTime` + 260 características.
- 130 descriptores (65 LLD de ComParE + sus deltas `_de`) × 2 funcionales (`amean`, `stddev`), en ventanas de 500 ms.
- Sin nulos ni infinitos en ningún archivo.
- Paso de 0.5 s en 1799 archivos; 3 archivos tienen paso 0.501.
- La mayoría tiene 88 filas (0 a 43.5 s); algunas canciones llegan a 626 s.
- No incluyen chroma, contraste espectral, ancho de banda ni tempo.

Documentación oficial consultada: la página de DEAM y el manual en PDF (`manual.pdf`). Datos confirmados en el manual: openSMILE, ventanas de 500 ms, MP3 a 44100 Hz, anotaciones dinámicas a 2 Hz en [-1, 1] sin los primeros 15 s, estáticas en [1, 9] y licencia CC BY-NC. El manual **no publica la configuración exacta de openSMILE**.

### 1.4 Decisión sobre las características para tiempo real

Se instaló `opensmile` (Python) en el entorno aislado y se compararon nombres. El conjunto `ComParE_2016` (LLD + deltas) tiene los mismos 130 descriptores. Solo cambia el nombre de los MFCC: `mfcc_sma[i]` en lugar de `pcm_fftMag_mfcc_sma[i]`.

No se pudo verificar que los **valores** coincidan, porque no hay audio disponible. Tampoco se conoce la alineación exacta de las ventanas.

**Decisión:**

1. Las características de DEAM se usan para el EDA y como modelo de referencia.
2. El modelo final usa características propias, calculadas con librosa desde los MP3. El extractor está en `sonicmood_caracteristicas.py`, que se escribe desde el notebook y se exporta con el modelo.
3. El notebook incluye una celda que compara openSMILE-Python con las características oficiales cuando el audio está disponible.

Diseño del extractor:

- 22050 Hz mono, `n_fft = 2048` y `hop = 735` (1/30 s). Así 0.5 s equivale exactamente a 15 cuadros y la rejilla de cuadros de la canción completa coincide con la de una ventana en vivo.
- `center=False` en todo, `top_db=None` en la escala dB y `tuning=0.0` en chroma, para que cada cuadro dependa solo de su propio audio.
- El onset (flujo espectral) del primer cuadro de cada ventana se descarta, porque depende del cuadro anterior.
- 43 descriptores por cuadro. En cada ventana se calculan media, desviación, mínimo, máximo y variación (|Δ| medio), más el rango, la desviación y la variación del nivel en dB, el tempo y la fuerza del pulso. Total: **215 características**.
- Se excluyen la media del nivel RMS y `mfcc_0`, para que el modelo no confunda volumen con emoción y sea robusto a la ganancia del micrófono.

Pruebas del extractor con audio sintético:

- Características de la ventana extraídas de la canción completa frente a las del buffer en vivo: diferencia máxima de ~1e-6 (solo redondeo) para ventanas de 1, 3, 5 y 10 s.
- Extracción en tiempo real: ~87 ms por ventana de 5 s, dentro del presupuesto de 500 ms.
- La primera versión de `agregar_ventana` (bucle por columna) tardaba 5.8 ms por ventana. Se vectorizó (1.8 ms) y se verificó que el resultado es idéntico (diferencia 0.0).

### 1.5 Entorno aislado

- Primer intento: `python -m venv .venv` + `pip install ...`. **Falló por falta de espacio en disco.**
- Solución: `python -m venv --system-site-packages .venv` (reutiliza numpy, pandas, scikit-learn y matplotlib ya instalados) e instalación solo de lo que faltaba, sin cache:

```powershell
.venv\Scripts\python -m pip install -q --no-cache-dir librosa opensmile seaborn pyarrow
```

Versiones: Python 3.10.0, scikit-learn 1.7.2, librosa 0.11.0, opensmile 2.6.0, mlxtend 0.23.4. No se modificó ninguna configuración global.

### 1.6 Construcción del notebook

El notebook `SonicMood_Proyecto_Final_IA.ipynb` se generó con un script de `nbformat` (fuera del proyecto) que escribe las celdas en orden. Tiene las 30 secciones pedidas.

Decisiones principales:

- **Etiqueta de cada ventana:** la emoción anotada en el instante final `t` de la ventana `[t - W, t]`. Solo se usa audio pasado y presente.
- **Umbral de clases:** 0 en valencia y activación (centro de la escala dinámica). Los instantes ambiguos no se eliminan; se informan y se evalúan por separado en la prueba.
- **División:** por canción, 70/15/15, estratificada por emoción dominante y tipo (fragmento o completa), con verificación de que no haya canciones compartidas.
- **Entrenamiento con una ventana por segundo** (las ventanas a 0.5 s se solapan casi totalmente). Validación y prueba con todas las ventanas a 0.5 s.
- **Tamaño de ventana** (1, 3, 5 y 10 s): se elige en validación con un Random Forest. Si una ventana más corta queda a menos de 0.01 de F1, se prefiere la más corta.
- **Modelos:** Dummy, Perceptrón, KNN, Gaussian NB, Árbol, Random Forest, MLP sigmoide y ReLU (entrenadas época por época con `partial_fit`, curvas y Early Stopping sobre validación), SVM RBF con muestra, y KNN + PCA.
- **Desbalance:** `class_weight` en los modelos que lo permiten, priors uniformes en NB y sobremuestreo solo del entrenamiento para la MLP.
- **No supervisado:** PCA, K-Means (codo, silhouette, ARI), clustering jerárquico (dendrograma con 300 ventanas) y Apriori (reglas hacia activación o valencia alta). Q-Learning solo se explica.
- **Optimización:** `RandomizedSearchCV` con `StratifiedGroupKFold` por canción para RF, KNN y MLP.
- **Selección:** F1 macro en validación; entre los modelos a menos de 0.01 del mejor, el de menor latencia. Si el elegido no da probabilidades, se calibra con validación.
- **Suavizado:** media móvil exponencial; α elegido en validación.
- **Silencio:** si el nivel RMS de la ventana es menor a -50 dBFS, se pasa al estado neutral (gris).
- **Exportación:** `SonicMood_Modelo_Final.zip` con el modelo, el extractor, la configuración, las métricas y los requisitos, más una prueba de recarga.

### 1.7 Prueba de ejecución local

Como no hay audio real, se generaron 50 MP3 sintéticos (tonos y ruido) con los `song_id` de 46 fragmentos y 4 canciones completas. Se guardaron en la carpeta temporal de la sesión. Con ellos se ejecutó el notebook completo, usando las anotaciones y las características DEAM reales, `MODO_RAPIDO=1` y variables de entorno para las rutas. **Estos resultados no tienen valor experimental:** solo sirven para comprobar que todas las celdas se ejecutan sin errores.

Comando de la prueba (PowerShell o bash, con el entorno `.venv`):

```bash
SONICMOOD_DATOS=<carpeta del proyecto> SONICMOOD_AUDIO=<audio sintético> SONICMOOD_CACHE=<cache temporal> SONICMOOD_RAPIDO=1 \
  .venv/Scripts/python herramientas/ejecutar_prueba.py <copia del notebook>.ipynb
```

**Ejecución 1: error.** En la sección 9.10 (subjetividad), `TypeError: could not convert string to float`. Causa: 1058 de los 1802 archivos por anotador tienen una columna `WorkerId` con texto y los otros 744 no. **Solución:** usar solo las columnas `sample_*`.

**Ejecución 2: correcta (300 s, 39 gráficos).** Comprobaciones con datos sintéticos:

- Características en vivo frente a las de la tabla de entrenamiento: diferencia máxima de 3.8e-06.
- Bajar el volumen al 25%: las probabilidades cambian como máximo 0.0003.
- Silencio insertado de 8 s: 15 actualizaciones detectadas como silencio (estado neutral).
- Latencia media de extracción + predicción: 35.5 ms (p95 = 65.7 ms), muy por debajo de los 500 ms disponibles.
- La recarga del modelo exportado da probabilidades idénticas.
- En la prueba se eligió una SVM, así que también se probó el camino de calibración de probabilidades con validación.
- La verificación de openSMILE se ejecutó, pero con audio sintético la comparación no tiene sentido: se debe revisar con el audio real.

**Hallazgo real en DEAM (sobre las características oficiales, no sobre el audio sintético):** hay 4 pares de canciones con características idénticas: 175=536, 296=706, 390=758 y 631=893. Tienen dos `song_id` distintos (corregido en 2.2: no siempre son la misma pieza), y sus anotaciones estáticas son distintas (por ejemplo, 175 tiene valencia 3.7 y 536 tiene 5.1). **Decisión:** no se eliminan. Se agrupan para que cada par quede siempre en la misma partición y en el mismo pliegue de validación cruzada, y se muestran en el EDA como ejemplo de subjetividad.

**Ejecución 3: correcta (287 s)**, con la división por grupos: 0 canciones compartidas entre particiones.

Después de la prueba se borraron la cache y el audio sintético para liberar espacio. Quedaban ~0.7 GB libres en `C:`.

### 1.8 Archivos del proyecto al cerrar la fase 1

- `SonicMood_Proyecto_Final_IA.ipynb`: 201 celdas (92 de código), sin salidas, sintaxis verificada y sin rutas absolutas.
- `README.md` y `Bitacora_SonicMood.md`.
- `herramientas/`: scripts usados para generar y probar el notebook (`generar_notebook.py`, `gen_nb_parte1..4.py`, `crear_audio_sintetico.py`, `ejecutar_prueba.py`) y una copia del extractor `sonicmood_caracteristicas.py`. Para regenerar el notebook: `python herramientas/generar_notebook.py SonicMood_Proyecto_Final_IA.ipynb`.
- `datos/annotations/`: anotaciones descomprimidas (para la inspección).
- `.venv/`: entorno aislado.

---

## Fase 2: dataset unificado, descarga automática y página (14 y 15/12/2026)

### 2.1 Cambio en la forma de cargar los datos

**Pregunta del equipo:** si el dataset se puede poner en el almacenamiento temporal de Colab en lugar de Drive.

**Decisión:** sí. Los datos van a `/content/DEAM` y Drive solo guarda la cache. El notebook descarga los archivos originales desde la página oficial. La función `descargar()` escribe en un archivo `.part` y comprueba el tamaño antes de darle el nombre final. Se probó con un servidor local: el archivo descargado tuvo el mismo MD5 que el original.

Enlaces verificados (respuesta HTTP 200, admiten lectura por partes):

| Archivo | Bytes |
|---|---|
| `DEAM_audio.zip` | 1 343 203 527 |
| `features.zip` | 601 522 797 |
| `DEAM_Annotations.zip` | 4 735 283 |
| `metadata.zip` | 344 760 |

### 2.2 Hallazgos y correcciones

Se leyó el índice de `DEAM_audio.zip` sin descargarlo completo (lectura por partes con HTTP Range). Contiene 1802 MP3 y sus números coinciden exactamente con las 1802 canciones anotadas.

1. **Corrección importante: 743 canciones están desalineadas.** Antes supusimos que las características oficiales, el MP3 y las anotaciones compartían el mismo eje de tiempo. Es falso para 743 canciones de la edición 2013 (`song_id` hasta 1000): sus características oficiales son de la canción completa, pero el MP3 y las anotaciones son de un fragmento de 45 s. **Solución:** el notebook detecta las canciones alineadas (diferencia de duración de hasta 3 s) y usa solo esas cuando compara las características oficiales con las anotaciones. El modelo final no se ve afectado, porque sus características se calculan desde el MP3.
2. **Corrección: los 4 pares repetidos no son el mismo MP3.** Sus características oficiales son idénticas, pero los MP3 son distintos. Además, en 3 de los 4 pares los metadatos indican artistas y títulos diferentes; solo 175 y 536 son claramente la misma canción. Parece un error de DEAM. Se mantiene la decisión de no eliminarlos y dejarlos siempre en la misma partición.
3. **Artistas repetidos.** Los metadatos cubren las 1802 canciones. Hay 948 artistas, y 1162 canciones comparten artista con otra. **Decisión:** la división pasa a ser por artista, no solo por canción.
4. En la edición 2013 el inicio del fragmento viene como `min.seg` (`0.48` = 48 s, `1.4` = 1 min 40 s). En 2014 esa columna no es coherente con fragmentos de 45 s, así que no se usa.

### 2.3 Creación del dataset

Script: `herramientas/crear_dataset.py`. Une por `song_id`:

1. Las anotaciones dinámicas (130 002 instantes, 7 eliminados por nulos, quedan 129 995).
2. Las 215 características calculadas desde cada MP3, para ventanas de 1, 3, 5 y 10 s.
3. Los metadatos: artista, título, género y edición.

Comandos:

```powershell
.venv\Scripts\python herramientas/crear_dataset.py --limite 60 --procesos 2   # prueba con 60 canciones
.venv\Scripts\python herramientas/crear_dataset.py --procesos 2               # dataset completo
.venv\Scripts\python herramientas/empaquetar_dataset.py                      # validar y crear el zip
```

El audio se lee de la página oficial directo a memoria, sin guardar los MP3, porque no había espacio en el disco. Se procesa en lotes de 40 canciones y se puede interrumpir y continuar.

**Problemas y soluciones:**

- **Disco casi lleno.** El espacio libre bajó de 1.8 GB a 50 MB durante la ejecución. La causa principal fue el archivo de paginación de Windows, que crece cuando falta memoria. Se detuvo el proceso y se continuó cuando se recuperó el espacio. El script ahora se detiene solo si queda muy poco espacio, y borra las partes temporales después de unirlas.
- **Tamaño.** Un lote de ventanas de 5 s pasó de 1.97 MB a 0.90 MB guardando las características con 14 bits de precisión (error relativo máximo de 0.003%) y la codificación `byte_stream_split` de Parquet.
- **La unión final duplicaba el espacio.** Cada tabla se arma en memoria, se verifica y solo entonces se borran sus partes.
- **División desequilibrada.** La primera división (`StratifiedGroupKFold` por artista) dejó Melancolía en 28.5% de la validación y 19.1% de la prueba. Se probó con 100 semillas, pero era muy lento. **Solución:** sortear los grupos 20 000 veces con una operación vectorizada y elegir el sorteo más equilibrado. Solo se miran etiquetas y cantidades, nunca resultados de modelos.

División final (por artista, 945 grupos, sin grupos compartidos):

| Partición | Canciones | Instantes | Euforia | Melancolía | Tensión | Serenidad |
|---|---|---|---|---|---|---|
| Entrenamiento | 1252 | 91 195 | 49.1% | 21.4% | 15.7% | 13.8% |
| Validación | 279 | 19 829 | 50.7% | 19.6% | 16.1% | 13.7% |
| Prueba | 271 | 18 971 | 49.5% | 21.9% | 15.4% | 13.2% |

**Resultado (validado con `empaquetar_dataset.py`):**

- 1802 canciones, 0 errores de lectura.
- 129 995 filas en cada tabla (1, 3, 5 y 10 s), igual al número de instantes anotados. Sin filas repetidas.
- 0 valores nulos o infinitos en las 215 características.
- La valencia, la activación y la emoción de cada fila coinciden con la anotación original.
- Ningún grupo (artista) está en dos particiones.
- `SonicMood_Dataset.zip`: 214.8 MB. Incluye 12 MP3 de ejemplo: 24, 32, 40, 43, 49, 51, 52, 83, 1001, 1003, 1004 y 2017.

El proceso se detuvo dos veces por falta de disco (en los lotes 21 y 43 de 46) y continuó sin perder datos. Para liberar espacio se borraron solo archivos creados por este proyecto: la cache de pip de la primera instalación, el audio sintético, las pruebas y la copia descomprimida de las anotaciones por anotador (siguen en `DEAM_Annotations.zip`). Al final, la carpeta de trabajo `dataset_sonicmood/` se borró porque todo está en el zip.

### 2.4 Cambios en el notebook

- Si encuentra `SonicMood_Dataset.zip`, usa sus ventanas y su división y no descarga los MP3. Si no lo encuentra, calcula todo desde los audios como antes.
- Nueva sección 9.11 (artistas y géneros). La 9.6 detecta las canciones desalineadas.
- Nueva comparación en 15.1: características propias contra oficiales, con las mismas canciones, la misma ventana y el mismo modelo.
- La comprobación de tiempo real (23.3) se expresa en desviaciones estándar.
- `metricas.json` incluye ahora el modelo elegido, la ventana y la matriz de confusión.

Para regenerar el notebook:

```powershell
.venv\Scripts\python herramientas/generar_notebook.py SonicMood_Proyecto_Final_IA.ipynb
```

**Prueba del notebook con canciones reales.** Como no había disco para ejecutarlo con las 1802 canciones, se creó un subconjunto real de 76 canciones con el mismo formato (`crear_mini_prueba.py`) y se ejecutó el notebook completo con `MODO_RAPIDO=1`. Las métricas de esta prueba no tienen valor experimental.

```powershell
.venv\Scripts\python herramientas/crear_mini_prueba.py <carpeta>/datos
.venv\Scripts\python herramientas/ejecutar_prueba.py <carpeta>/SonicMood_prueba.ipynb   # con SONICMOOD_DATOS, SONICMOOD_CACHE y SONICMOOD_RAPIDO=1
```

1. **Ejecución 1:** detenida a mano porque el disco bajó a 14 MB.
2. **Ejecución 2: error** en 23.3 (`'numpy.float32' object has no attribute 'to_numpy'`): se trató una matriz de NumPy como tabla. Corregido.
3. **Ejecución 3: completa (179 s).** Al revisar las salidas se encontraron dos problemas:
   - La verificación de openSMILE fallaba porque la librería repite el último cuadro del audio. Se quita el cuadro repetido.
   - El suavizado elegido (α = 0.05) tardaba unos 10 s en reaccionar. Ahora solo se consideran valores que reaccionan en menos de 3 s.
4. **Ejecución 4: completa (211 s, 42 gráficos).** Características en vivo frente a las del dataset: diferencia máxima de 0.0003 desviaciones estándar. Bajar el volumen al 25% cambia las probabilidades 0.0006 como máximo. Silencio de 8 s: 15 actualizaciones en estado neutral. El modelo recargado da probabilidades idénticas.

**Resultado de la verificación de openSMILE (dato real, canciones 1001, 1003 y 1004).** Al comparar las características oficiales con las que calcula la librería `opensmile`: correlación mediana de 0.631, error relativo mediano de 0.305 y solo 1.9% de las columnas con correlación mayor a 0.95. No son reproducibles con esta configuración y alineación. Esto confirma la decisión de usar el extractor propio.

**Comprobación del dataset completo (`comprobar_dataset.py`).** Random Forest simple con ventanas de 5 s, entrenado con 45 606 ventanas y evaluado en 9917 de validación: F1 macro de 0.445 y balanced accuracy de 0.456. La referencia que siempre predice la clase más frecuente tiene 0.168 y 0.250. La partición de prueba no se usó. Es solo una comprobación; los resultados del proyecto son los que dé el notebook en Colab.

**No probado:** el notebook en Google Colab, la búsqueda completa de hiperparámetros (`MODO_RAPIDO = False`) y la descarga de `features.zip` desde Colab.

### 2.5 Página del proyecto

`pagina/index.html` muestra el mapa de emociones con canciones reales, los datos, los hallazgos y los pasos para entrenar. Es un solo archivo. `herramientas/crear_datos_pagina.py` le agrega los datos reales. Los resultados del modelo aparecen como pendientes; después de entrenar se cargan con `metricas.json`.

### 2.6 Historial de scripts de Python

| Script (`herramientas/`) | Uso |
|---|---|
| `sonicmood_caracteristicas.py` | Extractor de las 215 características (entrenamiento y aplicación) |
| `crear_dataset.py` | Une anotaciones, audio y metadatos |
| `empaquetar_dataset.py` | Valida el dataset y crea `SonicMood_Dataset.zip` |
| `gen_nb_parte1.py` a `gen_nb_parte4.py` | Contenido de las celdas del notebook |
| `generar_notebook.py` | Arma el notebook |
| `crear_audio_sintetico.py` | Audios de prueba de la fase 1 |
| `ejecutar_prueba.py` | Ejecuta el notebook completo |
| `comprobar_dataset.py` | Comprueba que el dataset completo se puede aprender |
| `crear_mini_prueba.py` | Subconjunto real para probar el notebook |
| `crear_datos_pagina.py` | Datos de la página |
| `historial/01` a `05` | Prototipo del extractor, inspección del zip remoto y cambios aplicados al notebook |

Las ediciones pequeñas y las consultas cortas de inspección se hicieron con comandos de una sola vez, que no se guardaron como script. Sus resultados están en esta bitácora.

### Pendiente

- Entrenar en Google Colab con el dataset completo. Esto dará las métricas, la ventana elegida y el modelo final.
- Completar las secciones personales (27-29) y las conclusiones (26) con los resultados reales.
- Cargar `metricas.json` en la página.
- Fase 3: aplicación de escritorio con el paquete `SonicMood_Modelo_Final.zip`.
- `Sin confirmar 906909.crdownload` es una copia incompleta de `features.zip` y se puede borrar.
