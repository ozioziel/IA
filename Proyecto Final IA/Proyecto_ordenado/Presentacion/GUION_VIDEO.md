# Guion para hablar sobre el video

El video dura 4:22. Lo que va entre paréntesis es una indicación, no se dice. Si te atrasas, pausa con la barra espaciadora.

La música ya baja sola después del inicio para que se escuche tu voz. Igual prueba el volumen en el aula antes de empezar.

| Minuto | Escena | Qué decir |
|---|---|---|
| 0:00 | La seña | (Calla 4 segundos.) ¿Alguien sabe qué les estoy diciendo? Al final les digo. |
| 0:12 | Título | Mi proyecto reconoce señas con aprendizaje supervisado. Ve un video y dice qué palabra es. |
| 0:22 | Problema, objetivo y justificación | Muchas personas sordas se comunican con señas, pero la mayoría no las entiende. Mi objetivo fue clasificar 20 señas. Elegí palabras de una conversación básica y usé coordenadas en lugar de imágenes, porque son números. |
| 0:41 | El camino | Este fue el camino: videos, puntos con MediaPipe, un CSV, limpieza, modelos y al final la voz. |
| 0:58 | Los datos | Usé 623 videos de 45 personas. Los dividí en train, val y test, y ninguna persona se repite entre los tres. |
| 1:12 | De video a puntos | MediaPipe encuentra 21 puntos en cada mano. De cada video tomé 30 fotogramas, y todo quedó en un CSV de 101 columnas. |
| 1:29 | Limpieza | Empecé con 18.690 filas. Quité los fotogramas sin mano, porque rellenarlos sería inventar. Al final quedó una fila por video: 623. |
| 1:46 | Movimiento | Una seña es movimiento. Por eso divido cada video en inicio, medio y final, y quedan 65 columnas. |
| 2:02 | Modelos | Probé 7 modelos. Los mejores fueron regresión logística, KNN, Random Forest y la red neuronal. |
| 2:22 | Red neuronal | La red recibe 65 medidas, pasa por 32 neuronas ocultas y tiene 20 salidas, una por palabra. Gana la más alta. |
| 2:38 | Cómo aprende | Responde, mide su error, lo reparte hacia atrás y corrige los pesos. Eso es backpropagation, y lo repite 60 épocas. |
| 2:55 | Cuál elegí | Val es el examen de práctica, con ese elijo, y ganó la red. Test es el examen final. Ahí Random Forest acertó un video más, pero test no se usa para elegir. |
| 3:14 | Resultado | Cada punto es un video de test. Con 11 personas que nunca vio, acertó 206 de 250: 82,4%. |
| 3:31 | Lo que confunde | Lo que más confunde es bien con gracias, porque se hacen casi igual. De 11 videos de gracias, a 5 los llamó bien. |
| 3:46 | Límites | Son señas americanas, no bolivianas. Solo conoce 20 palabras y no entiende frases. |
| 3:58 | En vivo | (Pausa aquí, en 4:05, y abre el laboratorio.) Ahora lo pruebo con la cámara, usando una versión anterior del modelo. |
| 4:10 | Cierre | ¿Y qué les decía al inicio? (Espera a que aparezca.) Gracias. |

## Detalles por si preguntan

- Las manos que se mueven son señas reales del dataset, dibujadas con los puntos de MediaPipe.
- En los datos, la limpieza y el resultado los 250 puntos guardan la proporción real. En el resultado, cada punto es un video de test.
- En la escena de la red se ven exactamente 65, 32 y 20 puntos. Las barras junto a las palabras son solo un ejemplo.
- En "Muchas personas hablan con señas" los puntos amarillos son una ilustración, no una estadística.
- La curva del error es la real del entrenamiento.
- La música se compuso con código, así que no tiene derechos de autor.

## Editar el video

El código está en `video_remotion/`. Se necesita Node: `npm install`, `npm run ver` para verlo y `npm run exportar` para crear el MP4.
