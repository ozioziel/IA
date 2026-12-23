# Manos y Voz (app Android)

Traduce 20 señas de la lengua de señas americana (ASL) a voz y texto en español, y pasa a texto lo que dice la otra persona. Funciona sin internet, en modo normal o dentro de un casco VR para celular.

## Instalar

1. Copia `construido/ManosYVoz.apk` al celular (cable USB, Drive o WhatsApp).
2. Ábrelo. Android pedirá permitir la instalación desde esa aplicación: acéptalo.
3. Abre **Manos y Voz** y permite la cámara y el micrófono.

Requiere Android 8 o superior y unos 250 MB libres. La primera vez tarda un poco más porque prepara el reconocimiento de voz.

## Modo normal

- **Cámara frontal:** la pantalla mira a quien hace las señas. El celular dice en voz alta cada palabra y la muestra en amarillo. Lo que hable la otra persona aparece en marfil.
- **Cambiar cámara:** usa la trasera para apuntar a quien hace señas mientras tú ves la pantalla.
- **Escuchar:** enciende o apaga el micrófono.
- Toca un mensaje para volver a escucharlo.

Para que reconozca bien: encuadra de la cintura hacia arriba, con buena luz, y **baja las manos entre una seña y otra**.

## Modo VR

1. Toca **Modo VR** y coloca el celular en el casco. La cámara trasera debe quedar destapada.
2. Verás a la persona con los subtítulos en medio de la imagen. Las señas se escuchan por el parlante.
3. Toca la pantalla (o el botón del casco) para repetir lo último. Mantén presionado para salir.

Si la imagen se ve doble, cambia en **Ajustes** la distancia entre los lentes. Si marea, reduce el tamaño de la imagen y descansa.

Quien habla con el casco puesto no puede mostrar texto a la otra persona, porque la pantalla queda dentro del casco. Para una conversación en ambos sentidos conviene el modo normal, o un segundo celular con la app en modo normal.

## Cómo decide

1. MediaPipe Holistic ubica el cuerpo y las manos en cada imagen.
2. La seña empieza cuando aparece una mano y termina cuando las manos bajan 0,35 segundos.
3. Se calculan las mismas 1788 características que en el notebook y la red neuronal elige una de las 20 palabras.
4. Solo habla si la confianza supera el umbral y un filtro aparte no la marca como seña desconocida. Si duda, muestra las dos opciones más probables y pide repetir.
5. Junta palabras seguidas en frases: *bien + mañana* → "Buenos días"; *yo + necesitar + ayuda* → "Necesito ayuda". Las reglas están en `Frases.java`.

Mientras el celular habla, el micrófono se pausa para no transcribir su propia voz.

## Volver a construir el APK

Si el notebook genera un modelo nuevo:

```powershell
python scripts/exportar_modelo_android.py CARPETA/Detector_Senas_Modelo_Final
```

```powershell
python app_android/construir_apk.py
```

Necesita JDK 17 y el SDK de Android (`platforms/android-35` y `build-tools/35.0.0`). No usa Gradle. `scripts/generar_voz_app.py` solo hace falta si cambian las palabras o frases.

Para comprobar en la PC que el código del celular responde igual que Python:

```powershell
javac -encoding UTF-8 -d app_android/construido/pc app_android/src/com/proyecto/senas/nucleo/*.java app_android/src/com/proyecto/senas/Conversion.java app_android/pruebas/Probar.java
```

```powershell
java "-Dfile.encoding=UTF-8" -cp app_android/construido/pc Probar app_android/assets/modelo_senas.bin app_android/pruebas/datos_test.bin
```

## Límites

- Reconoce **ASL**, no lengua de señas boliviana, y solo 20 palabras sueltas.
- Puede equivocarse. No debe usarse para emergencias ni decisiones médicas o legales.
- GOOD y THANKYOU son casi la misma seña y son las que más se confunden.
- El filtro de señas desconocidas no es perfecto: algunas señas fuera de las 20 igual se dirán como una de ellas.

## Componentes libres

| Componente | Uso | Licencia |
| --- | --- | --- |
| MediaPipe Tasks 0.10.29 y modelo Holistic | puntos del cuerpo y las manos | Apache 2.0 |
| Vosk 0.3.75 y `vosk-model-small-es-0.42` | voz a texto en español | Apache 2.0 |
| Piper, voz es_MX "ald" | audios de respaldo | datos: Unlicense |
| Atkinson Hyperlegible | letra | OFL 1.1 |
| JNA, Guava, Flogger, Protobuf | librerías que usan las anteriores | Apache 2.0 / BSD |

`TasksStatsLoggerFactory` reemplaza una clase de MediaPipe para que no intente enviar estadísticas de uso. La app no pide permiso de internet.
