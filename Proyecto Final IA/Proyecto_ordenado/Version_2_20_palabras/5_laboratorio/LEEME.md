# Laboratorio con cámara (20 palabras)

Desde esta carpeta:

```
python laboratorio_senas.py
```

Se necesita tener instalado lo de `requirements.txt` (está en la carpeta principal del proyecto).

| Archivo o carpeta | Para qué sirve |
|---|---|
| `laboratorio_senas.py` | El programa: abre la cámara, reconoce la seña, muestra la palabra y la dice |
| `preprocesamiento.py` | Prepara los puntos igual que en el entrenamiento |
| `Detector_Senas_Modelo_Final.zip` | Modelo del **notebook largo anterior** (88,8% en test). No es la red neuronal del notebook nuevo (82,4%) |
| `output_cotidiano_20/landmarks_test.npz` | Señas del dataset para la pestaña de comparar |
| `app_android/modelo/` | Filtro para señas que no son ninguna de las 20 |
| `app_android/assets/voz/` | Audios `.wav` en español |
| `laboratorio/` | Intentos hechos con la cámara: solo puntos del cuerpo, sin imágenes |

## Cómo funciona la voz

1. El modelo devuelve la etiqueta en inglés, por ejemplo `THANKYOU`.
2. Si la seña fue aceptada y la casilla **Voz** está marcada, se busca esa etiqueta en el diccionario `AUDIOS`: `THANKYOU` → `gracias`.
3. Se reproduce `gracias.wav` con `winsound`, que viene con Python en Windows.

Los audios se generaron una sola vez con Piper, un programa gratuito que convierte texto en voz (voz `es_MX`, "ald"). Por eso funciona sin internet. El código está en `Scripts_python/3_PC_despues_del_preprocesamiento/07_app_generar_voz.py`.

Esta carpeta es una copia. Lo que se pruebe aquí se guarda en `laboratorio/` de esta carpeta, no en la original.
