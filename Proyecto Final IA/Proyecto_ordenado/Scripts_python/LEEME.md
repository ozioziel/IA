# Scripts de Python

Aquí está cada programa por separado, en el orden en que se usa. Son copias para explicar el proyecto; los originales siguen en la carpeta principal.

```text
1_VPS                               videos -> puntos de las manos y el cuerpo
2_PC_antes_del_preprocesamiento     puntos -> un solo archivo CSV
        |
        v
   Notebook (EDA, limpieza, modelos)
        |
        v
3_PC_despues_del_preprocesamiento   pruebas con la cámara y la app
```

## 1_VPS

Se corrieron en el servidor, dentro de `~/datasets/asl-citizen`, donde está `ASL_Citizen.zip`. La preparación del servidor está en `../Version_1_100_palabras/1_servidor/comandos_servidor.md`.

| Archivo | Para qué sirve | ¿Consta que se ejecutó? |
|---|---|---|
| `01_probar_mediapipe.py` | Comprueba que MediaPipe y OpenCV funcionan en el servidor | Sí |
| `02_revisar_zip.py` | Cuenta los archivos del ZIP sin descomprimirlo | No quedó registrado |
| `03_revisar_csv_del_zip.py` | Muestra las columnas y las palabras con más videos | No quedó registrado |
| `04_analizar_dataset.py` | Cuenta los videos de cada palabra en train, val y test | No quedó registrado |
| `05_seleccionar_clases.py` | Elige las 100 palabras con más videos | No quedó registrado. La lista que se usó la generó el script 06 |
| `06_extraer_landmarks_asl.py` | **El principal.** Lee cada video, toma 30 fotogramas y guarda los puntos de las manos y el cuerpo | Sí: 3.458 de 3.469 videos, en 2 h 4 min |
| `07_revisar_resultado.py` | Muestra las dimensiones de los archivos generados | No quedó registrado |
| `08_revisar_manos_detectadas.py` | Mide en cuántos fotogramas se vieron las manos | No quedó registrado |

El principal se ejecutó así:

```bash
cd ~/datasets/asl-citizen
source .venv/bin/activate
nice -n 15 python -u scripts/extraer_landmarks_asl.py 2>&1 | tee -a logs/procesamiento.log
```

**Falta un archivo:** el script con el que se extrajeron las 20 palabras de la versión 2 quedó en el servidor y no está en la PC. Para traerlo:

```cmd
scp -i "RUTA_DE_LA_LLAVE" "ubuntu@IP_DEL_SERVIDOR:/home/ubuntu/datasets/asl-citizen/scripts/*.py" .
```

## 2_PC_antes_del_preprocesamiento

| Archivo | Para qué sirve | Resultado |
|---|---|---|
| `01_camara_puntos_de_la_mano.py` | Primera prueba: abre la cámara y dibuja los 21 puntos de la mano | Solo muestra, no clasifica |
| `02_extraer_dataset_letras.py` | Primer prototipo, con fotos de letras: saca los puntos de cada foto | `landmarks.csv` |
| `03_crear_csv_senas.py` | **El que se usa en el proyecto final.** Junta los tres archivos del servidor en un solo CSV | `senas_20_palabras.csv`, 18.690 filas |

El tercero se ejecuta desde la carpeta principal del proyecto:

```powershell
python scripts/crear_csv_senas.py
```

## 3_PC_despues_del_preprocesamiento

| Archivo | Para qué sirve |
|---|---|
| `01_camara_letras.py` | Prueba con la cámara del primer prototipo (letras) |
| `senas_pipeline.py` | Limpieza de la versión 1 (100 palabras) |
| `02_entrenar_random_forest_100.py` | Primer Random Forest de la versión 1 |
| `03_camara_100_palabras.py` | Prueba con la cámara de la versión 1 |
| `preprocesamiento.py` | Limpieza del notebook largo de la versión 2. La usan el laboratorio y la app |
| `04_laboratorio_20_palabras.py` | Laboratorio para probar las 20 palabras con la cámara de la PC |
| `05_app_filtro_desconocidas.py` | Filtro de la app para no hablar con señas que no conoce |
| `06_app_exportar_modelo.py` | Pasa el modelo a la app del celular |
| `07_app_generar_voz.py` | Genera los audios de respaldo de la app |
| `08_app_construir_apk.py` | Construye el instalador de la app |

Estos programas necesitan otros archivos del proyecto, así que se ejecutan desde la carpeta principal con su nombre original.
