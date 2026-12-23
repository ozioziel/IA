# Guion para explicar el proyecto

Lo que está en bloque con barra (>) es para decirlo. Lo demás es para tenerlo claro. Sigue el orden del notebook `Reconocimiento_Senas_Proyecto_Final.ipynb`.

**Si hay poco tiempo:** partes 1, 2, 5, 7 y 9.

---

## 1. Presentación

> Mi proyecto reconoce 20 palabras en lengua de señas a partir de videos. Es un problema de clasificación supervisada: cada video ya tiene su palabra correcta y el modelo aprende a decir cuál de las 20 es.
>
> Las señas son americanas, ASL, porque el dataset es ASL Citizen. No reconoce la lengua de señas boliviana.

## 2. Antes del notebook: de los videos al CSV

| Evento | Para qué sirvió |
|---|---|
| 1. Conseguir el dataset ASL Citizen | Tiene videos de personas haciendo señas, con su palabra y con los grupos train, val y test ya separados |
| 2. Usar un servidor (VPS) | El ZIP pesa 43 GB |
| 3. Elegir las palabras | Primero se probaron 100 palabras. Con la cámara daba poca confianza, así que se pasó a 20 de uso cotidiano |
| 4. Pasar MediaPipe | Convierte cada video en números: la posición de las manos y del cuerpo |
| 5. Tomar 30 fotogramas por video | Para que todos los videos tengan la misma cantidad, duren lo que duren |
| 6. Guardar archivos `.npz` | Es el formato en que salieron los puntos del servidor |
| 7. Crear el CSV en la PC | Para juntar todo en un archivo que se lee con `read_csv` |

> Un modelo de los que vimos no puede recibir un video directamente, necesita números. Para eso usé MediaPipe, una librería que ya viene entrenada y ubica 21 puntos en cada mano.
>
> De cada video se tomaron 30 fotogramas repartidos. Después, con un programa en Python, junté todo en un CSV. Ahí no limpié nada, los datos faltantes siguen, porque la limpieza la hago en el notebook.

## 3. Los atributos del CSV

El archivo tiene **18.690 filas y 101 columnas**. Cada fila es un fotograma: 623 videos × 30 fotogramas.

### Datos del video (7 columnas)

| Columna | Qué es | ¿Se usa para predecir? |
|---|---|---|
| `video` | Identificador, por ejemplo `train_000` | No, sirve para juntar los fotogramas del mismo video |
| `palabra` | La seña. **Es el target** | Es lo que se predice |
| `participante` | La persona que hace la seña, por ejemplo `P1` | No, sirve para comprobar que nadie se repite entre grupos |
| `split` | Grupo: train, val o test | No, sirve para dividir los datos |
| `duracion` | Segundos que dura el video | No, solo se mira en el EDA |
| `fps` | Imágenes por segundo del video original | No |
| `fotograma` | Número de 0 a 29 | No directamente, indica el orden |

### Manos (84 columnas)

Son 21 puntos × 2 coordenadas (x, y) × 2 manos.

El nombre se lee así: `izq_x8` = mano **izq**uierda, coordenada **x**, punto **8** (la punta del índice). Las de la mano derecha empiezan con `der_`.

| Puntos | Parte de la mano |
|---|---|
| 0 | Muñeca |
| 1, 2, 3, 4 | Pulgar (4 es la punta) |
| 5, 6, 7, 8 | Índice (8 es la punta) |
| 9, 10, 11, 12 | Medio (12 es la punta) |
| 13, 14, 15, 16 | Anular (16 es la punta) |
| 17, 18, 19, 20 | Meñique (20 es la punta) |

### Cuerpo (10 columnas)

| Columnas | Para qué sirven |
|---|---|
| `nariz_x`, `nariz_y` | Medir si la mano está cerca de la cara |
| `hombro_izq_x`, `hombro_izq_y`, `hombro_der_x`, `hombro_der_y` | Son la referencia para saber dónde está la mano |
| `codo_izq_x`, `codo_izq_y`, `codo_der_x`, `codo_der_y` | Solo para dibujar los brazos en el EDA |

La **x** va de izquierda (0) a derecha (1). La **y** va de arriba (0) hacia abajo (1), o sea que un número menor significa más arriba.

> Tengo 101 columnas. Siete son datos del video, 84 son los puntos de las manos y 10 son del cuerpo. El target es `palabra`.

## 4. EDA

| Bloque | Qué se encontró |
|---|---|
| Videos por palabra | Entre 30 y 39 por palabra. Está balanceado, no hace falta SMOTE |
| Personas por grupo | train 29, val 5 y test 11. Ninguna se repite |
| Duración | La mitad de los videos dura entre 1,8 y 3,1 segundos. Uno dura 22 |
| Valores faltantes | Falta la mano izquierda en el 77% de los fotogramas y la derecha en el 70% |
| En qué momento faltan | Al inicio y al final, cuando la mano está abajo |
| Dibujo de una seña | Sirve para ver que los números realmente forman una mano |

> Lo más importante del EDA fueron los valores faltantes. Parecía un error, pero al graficarlo vi que las manos faltan sobre todo al inicio y al final del video, y aparecen en el medio, que es cuando se hace la seña.

## 5. Limpieza y transformación

| Paso | Por qué |
|---|---|
| Elegir la mano principal | Unas personas usan la derecha y otras la izquierda. Se toma la que más aparece |
| `otra_mano` | Guarda cuánto se ve la segunda mano, para separar señas de una y dos manos |
| Eliminar fotogramas sin mano | Rellenarlos con la media sería inventar una posición. Quedan 7.317 y no se pierde ningún video |
| Medir respecto a los hombros | Para que no importe dónde está la persona ni qué tan lejos |
| Calcular 17 medidas | Se entienden mejor que las coordenadas sueltas |
| Revisar duplicados | No había |
| Tratar outliers con IQR | Había valores muy grandes cuando la mano apunta a la cámara. Se reemplazan por el límite |
| Ver correlaciones | `largo_anular` tenía 0,96 con `largo_menique`, así que se eliminó. Quedan 16 medidas |

Las 17 medidas que se crearon:

| Medida | Qué indica |
|---|---|
| `mano_x`, `mano_y` | Dónde está la mano respecto a los hombros |
| `tam_mano` | Tamaño de la mano en la imagen |
| `largo_pulgar`, `largo_indice`, `largo_medio`, `largo_anular`, `largo_menique` | Si cada dedo está estirado o doblado |
| `sep_pulgar_indice`, `sep_indice_medio`, `sep_medio_anular`, `sep_anular_menique` | Qué tan separados están los dedos |
| `dist_nariz` | Qué tan cerca está el índice de la cara |
| `apunta_x`, `apunta_y` | Hacia dónde apunta la mano |
| `palma_x`, `palma_y` | Cómo está girada la palma |

> En vez de darle al modelo 42 coordenadas, calculé medidas que tienen sentido, por ejemplo si un dedo está estirado. Para eso usé la fórmula de distancia entre dos puntos.

## 6. Una fila por video y división de los datos

> El modelo necesita una fila por seña, pero yo tenía varias por video. Si sacaba solo el promedio perdía el movimiento, así que dividí cada video en inicio, medio y final.

- 16 medidas × 4 (inicio, medio, final y desviación estándar) + `otra_mano` = **65 columnas**.
- La desviación estándar indica cuánto se movió o cambió la mano.
- La tabla final tiene **623 filas, una por video**.
- `palabra` se convierte a un número del 0 al 19.
- `StandardScaler` deja las columnas en la misma escala. Se ajusta solo con train.

| Grupo | Videos | Para qué |
|---|---:|---|
| train | 295 | Aprender |
| val | 78 | Elegir hiperparámetros y modelo |
| test | 250 | Resultado final |

> No usé `train_test_split` porque mezclaría videos de la misma persona en train y en test, y el resultado saldría más alto de lo real.

## 7. Modelos

| Modelo | Cómo decide | Hiperparámetro | Val | Test |
|---|---|---|---:|---:|
| **Red neuronal** | Capas de neuronas con sigmoide | 32 neuronas, η = 0,05 | **88,5%** | 82,4% |
| Regresión logística | Suma con pesos y probabilidad | C = 1 | 85,9% | 79,2% |
| Random Forest | Junta muchos árboles | 200 árboles | 83,3% | 82,8% |
| KNN | Busca los videos más parecidos | K = 3 | 82,1% | 77,6% |
| Naive Bayes | Probabilidad con columnas independientes | - | 76,9% | 74,4% |
| Perceptrón | Una sola capa, separa con líneas rectas | - | 76,9% | 73,6% |
| Árbol de decisión | Hace preguntas hasta llegar a una palabra | profundidad 8 | 69,2% | 71,2% |

> Con cada modelo hice lo mismo: probé valores del hiperparámetro en validación, elegí el mejor y después lo medí en test.

**La red neuronal, paso a paso:**

1. **Hacia adelante:** se multiplica cada entrada por su peso, se suma el bias y se aplica la sigmoide.
2. **Error:** se compara la salida con lo esperado.
3. **Hacia atrás:** se calcula el delta, que dice cuánto influyó cada neurona en el error.
4. **Actualizar:** se corrige cada peso con η · delta · entrada.

> La red la programé con los mismos cálculos que hicimos en papel. Primero puse un ejemplo pequeño: la salida pasa de 0,678 a 0,691 y el error baja. Después hago lo mismo con 65 entradas, 32 neuronas ocultas y 20 salidas, una por palabra.

## 8. Métricas

- **Accuracy:** de todos los videos, cuántos acertó.
- **Precision:** cuando dice "hola", cuántas veces es "hola".
- **Recall:** de todos los "hola", cuántos encontró.
- **F1:** junta precision y recall.
- **Matriz de confusión:** muestra con qué palabra se confunde.

## 9. Resultado final

> Elegí la red neuronal porque tuvo el mejor accuracy en validación. En test acertó 206 de 250 videos, el 82,4%, con 11 personas que el modelo nunca vio. Adivinando al azar sería el 5%.
>
> Las que más se confunden son "bien" y "gracias", porque se hacen en el mismo lugar y con la mano parecida. En cambio "entender", "ingeniero", "no" y "si" no tuvieron errores.

**No supervisado:** K-Means y el dendrograma agrupan sin saber la palabra. También juntaron "bien" con "gracias", lo que coincide con los errores del modelo.

> Como limitaciones: son señas americanas, solo conoce 20 palabras, reconoce una palabra por video y necesita que se vea la mano.

---

## Preguntas que pueden hacer

**¿Por qué no elegiste Random Forest si en test sacó más?**
Acertó un solo video más (207 contra 206). El modelo se elige con val; si elijo con test, ese resultado ya no es una prueba justa.

**¿Por qué eliminaste tantas filas?**
Eran fotogramas donde no se detectó la mano. No se perdió ningún video.

**¿Qué es MediaPipe, lo entrenaste?**
No. Es una librería de Google ya entrenada que ubica los puntos. Lo que entrené es el modelo que decide la palabra.

**¿Por qué val da más que test?**
Val tiene solo 78 videos de 5 personas. Test tiene 11 personas, entonces hay más formas distintas de hacer la misma seña.

**¿Cómo se podría mejorar?**
Con más videos por palabra, y probando redes que leen los fotogramas en orden, como LSTM o GRU. No las probé.

**¿Qué pasa si hago una seña que no está?**
Igual responde una de las 20, porque no tiene la opción "no sé".
