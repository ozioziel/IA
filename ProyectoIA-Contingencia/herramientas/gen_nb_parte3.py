# Parte 3 del generador: secciones 15 a 18
from gen_nb_parte1 import md, code

md(r'''
## 15. Entrenamiento de modelos supervisados

### 15.1 Elección del tamaño de ventana

Antes de comparar modelos elegimos la duración de la ventana. Usamos un Random Forest sencillo, entrenado con las canciones de entrenamiento y evaluado con las de validación. También comparamos nuestras características con las oficiales de DEAM usando el mismo modelo.

Una ventana corta reacciona rápido a los cambios de la música, pero tiene menos información. Una ventana larga es más estable, pero tarda más en reaccionar.
''')

code(r'''
def preparar_xy(tabla, columnas, ids, paso_s=None):
    datos = tabla[tabla['song_id'].isin(ids)]
    if paso_s is not None:
        datos = datos[(np.round(datos['tiempo_s'] * 1000).astype(int) % int(paso_s * 1000)) == 0]
    etiquetas = asignar_emocion(datos['valence'], datos['arousal'], UMBRAL_VALENCIA, UMBRAL_ACTIVACION)
    return datos[columnas].to_numpy(dtype=np.float32), codificador.transform(etiquetas), datos.reset_index(drop=True)

def rf_rapido():
    return crear_pipeline(RandomForestClassifier(n_estimators=100, min_samples_leaf=5, class_weight='balanced_subsample',
                                                 n_jobs=NUCLEOS, random_state=SEMILLA))

comparacion_ventanas = []
for ventana in VENTANAS:
    inicio = time.time()
    tabla_v = construir_tabla(ventana, 1.0, sorted(ids_ent | ids_val))
    X_e, y_e, _ = preparar_xy(tabla_v, NOMBRES_CARACTERISTICAS, ids_ent)
    X_v, y_v, _ = preparar_xy(tabla_v, NOMBRES_CARACTERISTICAS, ids_val)
    pred = rf_rapido().fit(X_e, y_e).predict(X_v)
    comparacion_ventanas.append({'caracteristicas': 'Propias (librosa)', 'ventana_s': ventana,
                                 'f1_macro': f1_score(y_v, pred, average='macro'),
                                 'balanced_accuracy': balanced_accuracy_score(y_v, pred)})
    print(f'Ventana {ventana:>2} s: F1 macro = {comparacion_ventanas[-1]["f1_macro"]:.3f} ({time.time() - inicio:.0f} s)')

# Comparación justa con las características oficiales: mismas canciones (alineadas), misma ventana y mismo modelo
comparacion_origen = []
for origen, tabla_o, columnas_o in [('Propias (librosa)', tabla_5s, NOMBRES_CARACTERISTICAS),
                                    ('Oficiales DEAM (openSMILE)', tabla_deam_5s, COLUMNAS_DEAM)]:
    X_e, y_e, _ = preparar_xy(tabla_o, columnas_o, ids_ent & IDS_ALINEADAS, paso_s=1.0)
    X_v, y_v, _ = preparar_xy(tabla_o, columnas_o, ids_val & IDS_ALINEADAS, paso_s=1.0)
    pred = rf_rapido().fit(X_e, y_e).predict(X_v)
    comparacion_origen.append({'caracteristicas': origen, 'ventanas_validacion': len(y_v),
                               'f1_macro': f1_score(y_v, pred, average='macro'),
                               'balanced_accuracy': balanced_accuracy_score(y_v, pred)})
display(pd.DataFrame(comparacion_origen).round(3))

comparacion_ventanas = pd.DataFrame(comparacion_ventanas)
display(comparacion_ventanas.round(3))
''')

code(r'''
propias = comparacion_ventanas.query('caracteristicas == "Propias (librosa)"')
plt.figure(figsize=(7, 3.5))
plt.plot(propias['ventana_s'], propias['f1_macro'], 'o-', color='black')
plt.xlabel('Duración de la ventana (s)'); plt.ylabel('F1 macro en validación'); plt.xticks(VENTANAS)
plt.title('Efecto del tamaño de ventana'); plt.show()

# Regla: la mejor ventana; si otra más corta está a menos de 0.01, preferimos la más corta (reacciona más rápido)
mejor = propias['f1_macro'].max()
VENTANA_ELEGIDA = int(propias[propias['f1_macro'] >= mejor - 0.01]['ventana_s'].min())
print('Ventana elegida:', VENTANA_ELEGIDA, 's')
''')

md(r'''
Elegimos la ventana con mejor F1 macro en validación. Si una ventana más corta queda a menos de 0.01 de la mejor, preferimos la corta porque reacciona más rápido en tiempo real.

La primera tabla compara nuestras características con las oficiales de DEAM usando las mismas canciones. Si las oficiales fueran mucho mejores, sería una razón para invertir en reproducir exactamente openSMILE en la aplicación.
''')

md(r'''
### 15.2 Datos finales para los modelos
''')

code(r'''
tabla_final = tabla_5s if VENTANA_ELEGIDA == 5 else construir_tabla(VENTANA_ELEGIDA, 0.5, canciones_utiles)
tabla_final['emocion'] = asignar_emocion(tabla_final['valence'], tabla_final['arousal'], UMBRAL_VALENCIA, UMBRAL_ACTIVACION)

X_ent, y_ent, meta_ent = preparar_xy(tabla_final, NOMBRES_CARACTERISTICAS, ids_ent, paso_s=1.0)
X_val, y_val, meta_val = preparar_xy(tabla_final, NOMBRES_CARACTERISTICAS, ids_val)
X_prueba, y_prueba, meta_prueba = preparar_xy(tabla_final, NOMBRES_CARACTERISTICAS, ids_prueba)
grupos_ent = meta_ent['song_id'].map(GRUPO).to_numpy()   # canciones repetidas comparten grupo
print('Entrenamiento:', X_ent.shape, '| Validación:', X_val.shape, '| Prueba:', X_prueba.shape)
print('Clases en entrenamiento:', dict(zip(CLASES, np.bincount(y_ent, minlength=N_CLASES))))
''')

md(r'''
### 15.3 Función de evaluación

Todos los modelos se evalúan igual: se entrenan con el conjunto de entrenamiento y se miden con el de **validación**. El conjunto de prueba no se usa hasta la sección 20.

También medimos el tiempo de entrenamiento, el tiempo de inferencia y la latencia de predecir una sola ventana, porque la aplicación necesita responder cada 0.5 s.
''')

code(r'''
resultados = []
modelos = {}

def calcular_metricas(y_real, y_pred):
    return {'accuracy': accuracy_score(y_real, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_real, y_pred),
            'precision_macro': precision_score(y_real, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_real, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_real, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_real, y_pred, average='weighted', zero_division=0)}

def evaluar(nombre, modelo, X=None, y=None, segundos_entrenamiento=None):
    if segundos_entrenamiento is None:
        inicio = time.time()
        modelo.fit(X_ent if X is None else X, y_ent if y is None else y)
        segundos_entrenamiento = time.time() - inicio
    inicio = time.time()
    pred = modelo.predict(X_val)
    ms_por_ventana = (time.time() - inicio) / len(X_val) * 1000
    inicio = time.time()
    for _ in range(20):
        modelo.predict(X_val[:1])
    latencia_ms = (time.time() - inicio) / 20 * 1000
    fila = {'modelo': nombre, **calcular_metricas(y_val, pred),
            'entrenamiento_s': segundos_entrenamiento, 'inferencia_ms_por_ventana': ms_por_ventana,
            'latencia_1_ventana_ms': latencia_ms, 'tiene_probabilidades': hasattr(modelo, 'predict_proba')}
    fila.update({f'f1_{c}': v for c, v in zip(CLASES, f1_score(y_val, pred, average=None, labels=range(N_CLASES), zero_division=0))})
    resultados[:] = [r for r in resultados if r['modelo'] != nombre] + [fila]
    modelos[nombre] = modelo
    print(f"{nombre}: accuracy={fila['accuracy']:.3f} | balanced={fila['balanced_accuracy']:.3f} | "
          f"F1 macro={fila['f1_macro']:.3f} | entrenamiento={segundos_entrenamiento:.1f} s")
    return pred
''')

md(r'''
### 15.4 Modelo de referencia (DummyClassifier)

Comprobamos cuánto mejoran los modelos respecto a una clasificación básica: siempre la clase más frecuente, o al azar respetando las proporciones.
''')

code(r'''
evaluar('Dummy (más frecuente)', DummyClassifier(strategy='most_frequent'))
evaluar('Dummy (estratificado)', DummyClassifier(strategy='stratified', random_state=SEMILLA));
''')

md(r'''
### 15.5 Perceptrón

El Perceptrón es el modelo inicial de referencia. Calcula una suma ponderada de las características más un sesgo: `z = w·x + b`. Cada peso `w` indica cuánto aporta una característica y el sesgo `b` desplaza la frontera de decisión.

Para varias clases entrena un perceptrón por clase y elige la de mayor puntuación. Aprende corrigiendo los pesos solo cuando se equivoca: `w = w + η (y_real - y_pred) x`. Solo puede separar clases con fronteras lineales.
''')

code(r'''
evaluar('Perceptrón', crear_pipeline(Perceptron(max_iter=1000, class_weight='balanced', random_state=SEMILLA)));
''')

md(r'''
### 15.6 K-Nearest Neighbors (KNN)

KNN clasifica una ventana según las emociones de las `k` ventanas más parecidas del entrenamiento. Necesita escalado porque usa distancias: sin escalar, una característica en Hz (miles) dominaría sobre una proporción (0 a 1).

Probamos algunas combinaciones de vecinos, ponderación y distancia.
''')

code(r'''
for k, pesos, metrica in [(5, 'uniform', 'euclidean'), (25, 'distance', 'euclidean'), (25, 'distance', 'manhattan')]:
    evaluar(f'KNN (k={k}, {pesos}, {metrica})',
            crear_pipeline(KNeighborsClassifier(n_neighbors=k, weights=pesos, metric=metrica, n_jobs=NUCLEOS)))
''')

md(r'''
### 15.7 Naive Bayes Gaussiano

Usamos Gaussian Naive Bayes porque las características son continuas. Supone que, dentro de cada emoción, las características son independientes y siguen una distribución normal. Esa suposición no se cumple del todo (por ejemplo, centroide y rolloff están muy correlacionados), pero el modelo es muy rápido.

Usamos probabilidades previas iguales para no favorecer a la clase mayoritaria.
''')

code(r'''
evaluar('Naive Bayes', crear_pipeline(GaussianNB(priors=[1 / N_CLASES] * N_CLASES)));
''')

md(r'''
### 15.8 Árbol de decisión

Probamos diferentes profundidades, criterios de división y cantidades mínimas de muestras por hoja.
''')

code(r'''
for profundidad, criterio, minimo in [(5, 'gini', 50), (10, 'gini', 20), (10, 'entropy', 20), (None, 'gini', 1)]:
    evaluar(f'Árbol (prof={profundidad}, {criterio}, hoja={minimo})',
            crear_pipeline(DecisionTreeClassifier(max_depth=profundidad, criterion=criterio, min_samples_leaf=minimo,
                                                  class_weight='balanced', random_state=SEMILLA)))
''')

md(r'''
Un árbol sin límite de profundidad aprende el entrenamiento casi de memoria y suele empeorar en validación: es un ejemplo de sobreajuste.

Visualizamos los primeros niveles de un árbol para ver qué preguntas hace sobre el audio.
''')

code(r'''
arbol = modelos['Árbol (prof=5, gini, hoja=50)']
nombres_usados = np.array(NOMBRES_CARACTERISTICAS)[arbol.named_steps['varianza'].get_support()]
plt.figure(figsize=(18, 7))
plot_tree(arbol.named_steps['modelo'], max_depth=2, feature_names=nombres_usados, class_names=CLASES,
          filled=True, fontsize=8, impurity=False, proportion=True)
plt.title('Primeros niveles del árbol de decisión (valores escalados)'); plt.show()
''')

md(r'''
### 15.9 Random Forest

Random Forest combina muchos árboles entrenados con muestras y características aleatorias. Al votar entre todos, reduce el sobreajuste de un solo árbol. Es uno de los modelos principales del proyecto.
''')

code(r'''
evaluar('Random Forest (gini)', crear_pipeline(RandomForestClassifier(
    n_estimators=200, min_samples_leaf=5, criterion='gini', class_weight='balanced_subsample',
    n_jobs=NUCLEOS, random_state=SEMILLA)))
evaluar('Random Forest (entropy)', crear_pipeline(RandomForestClassifier(
    n_estimators=200, min_samples_leaf=5, criterion='entropy', class_weight='balanced_subsample',
    n_jobs=NUCLEOS, random_state=SEMILLA)));
''')

code(r'''
def importancia_rf(pipeline, cantidad=20, titulo='Importancia de características (Random Forest)'):
    nombres = np.array(NOMBRES_CARACTERISTICAS)[pipeline.named_steps['varianza'].get_support()]
    importancias = pd.Series(pipeline.named_steps['modelo'].feature_importances_, index=nombres).sort_values()
    importancias.tail(cantidad).plot.barh(figsize=(8, 6), color='gray')
    plt.title(titulo); plt.xlabel('Disminución media de impureza'); plt.show()
    return importancias

importancias_rf = importancia_rf(modelos['Random Forest (gini)'])
''')

md(r'''
### 15.10 Redes neuronales artificiales (MLP)

Un perceptrón multicapa tiene una capa de entrada, capas ocultas y una capa de salida:

- **Forward propagation:** cada neurona calcula `z = w·x + b` y aplica una función de activación. Con la **sigmoide**, `σ(z) = 1 / (1 + e^-z)`, la salida queda entre 0 y 1.
- **Salida Softmax:** convierte los cuatro valores finales en probabilidades que suman 1, una por emoción.
- **Error:** se mide con la entropía cruzada (log loss) entre las probabilidades y la emoción real.
- **Backpropagation:** el error se propaga hacia atrás para calcular cuánto contribuyó cada peso, y los pesos se actualizan con una tasa de aprendizaje.

Entrenamos época por época para graficar la pérdida y el accuracy. Usamos **Early Stopping**: si la pérdida de validación deja de mejorar durante varias épocas, paramos y nos quedamos con los mejores pesos. Así evitamos el sobreajuste, que ocurre cuando la red sigue mejorando en entrenamiento pero empeora con canciones nuevas.
''')

code(r'''
preprocesamiento_mlp = Pipeline(crear_pipeline(None).steps[:-1]).fit(X_ent)
X_ent_esc = preprocesamiento_mlp.transform(X_ent)
X_val_esc = preprocesamiento_mlp.transform(X_val)

def sobremuestrear(X, y, semilla=SEMILLA):
    """Repite ejemplos de las clases minoritarias hasta igualar a la mayoritaria (solo entrenamiento)."""
    rng = np.random.default_rng(semilla)
    maximo = np.bincount(y).max()
    indices = np.concatenate([rng.choice(np.where(y == c)[0], maximo, replace=True) for c in np.unique(y)])
    return X[indices], y[indices]

X_ent_bal, y_ent_bal = sobremuestrear(X_ent_esc, y_ent)
print('Entrenamiento después del sobremuestreo:', dict(zip(CLASES, np.bincount(y_ent_bal))))

def entrenar_mlp(capas, activacion, tasa=0.001, alpha=1e-4, epocas_max=150, paciencia=10, lote=256):
    red = MLPClassifier(hidden_layer_sizes=capas, activation=activacion, solver='adam', learning_rate_init=tasa,
                        alpha=alpha, batch_size=lote, random_state=SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    historial, mejor_perdida, mejor_red, sin_mejora = [], np.inf, None, 0
    inicio = time.time()
    for epoca in range(1, epocas_max + 1):
        orden = rng.permutation(len(X_ent_bal))
        red.partial_fit(X_ent_bal[orden], y_ent_bal[orden], classes=np.arange(N_CLASES))
        p_ent, p_val = red.predict_proba(X_ent_esc), red.predict_proba(X_val_esc)
        perdida_val = log_loss(y_val, p_val, labels=range(N_CLASES))
        historial.append({'epoca': epoca,
                          'perdida_entrenamiento': log_loss(y_ent, p_ent, labels=range(N_CLASES)),
                          'perdida_validacion': perdida_val,
                          'accuracy_entrenamiento': accuracy_score(y_ent, p_ent.argmax(1)),
                          'accuracy_validacion': accuracy_score(y_val, p_val.argmax(1))})
        if perdida_val < mejor_perdida - 1e-4:
            mejor_perdida, mejor_red, sin_mejora = perdida_val, copy.deepcopy(red), 0
        else:
            sin_mejora += 1
        if sin_mejora >= paciencia:
            break
    segundos = time.time() - inicio
    historial = pd.DataFrame(historial)
    mejor_epoca = int(historial['perdida_validacion'].idxmin()) + 1
    print(f'{activacion} {capas}: {len(historial)} épocas, mejor época = {mejor_epoca}, salida = {mejor_red.out_activation_}')
    return Pipeline(preprocesamiento_mlp.steps + [('modelo', mejor_red)]), historial, segundos

def graficar_historial(historial, titulo):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    axes[0].plot(historial['epoca'], historial['perdida_entrenamiento'], label='Entrenamiento')
    axes[0].plot(historial['epoca'], historial['perdida_validacion'], label='Validación')
    axes[0].set_title(f'Pérdida (log loss) - {titulo}'); axes[0].set_xlabel('Época'); axes[0].legend()
    axes[1].plot(historial['epoca'], historial['accuracy_entrenamiento'], label='Entrenamiento')
    axes[1].plot(historial['epoca'], historial['accuracy_validacion'], label='Validación')
    axes[1].set_title(f'Accuracy - {titulo}'); axes[1].set_xlabel('Época'); axes[1].legend()
    mejor = historial['perdida_validacion'].idxmin() + 1
    for ax in axes:
        ax.axvline(mejor, color='gray', ls='--')
    plt.tight_layout(); plt.show()
''')

code(r'''
mlp_sigmoide, historial_sigmoide, segundos = entrenar_mlp((128, 64), 'logistic')
graficar_historial(historial_sigmoide, 'MLP sigmoide (128, 64)')
evaluar('MLP sigmoide (128, 64)', mlp_sigmoide, segundos_entrenamiento=segundos);
''')

code(r'''
mlp_relu, historial_relu, segundos = entrenar_mlp((128, 64), 'relu')
graficar_historial(historial_relu, 'MLP ReLU (128, 64)')
evaluar('MLP ReLU (128, 64)', mlp_relu, segundos_entrenamiento=segundos);
''')

md(r'''
La línea punteada marca la época con menor pérdida de validación, que es la que se guarda. Cuando la pérdida de entrenamiento sigue bajando pero la de validación sube, la red empieza a sobreajustarse.

La sigmoide se satura en valores muy altos o muy bajos y su gradiente se hace pequeño, por eso suele aprender más lento que ReLU. Comparamos ambas con los mismos datos y la misma arquitectura.
''')

md(r'''
### 15.11 SVM (modelo complementario)

La SVM busca la frontera que separa las clases con el mayor margen posible. Con el kernel RBF puede formar fronteras no lineales. Su entrenamiento crece mucho con la cantidad de datos, así que la entrenamos con una muestra estratificada del entrenamiento.
''')

code(r'''
tamano_svm = min(8000, len(X_ent))
indices_svm, _ = train_test_split(np.arange(len(X_ent)), train_size=tamano_svm, stratify=y_ent, random_state=SEMILLA) \
    if tamano_svm < len(X_ent) else (np.arange(len(X_ent)), None)
evaluar('SVM RBF (muestra)', crear_pipeline(SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced',
                                                random_state=SEMILLA)),
        X=X_ent[indices_svm], y=y_ent[indices_svm]);
''')

md(r'''
## 16. Experimentación con modelos no supervisados

En esta sección no usamos las etiquetas para entrenar. Solo las usamos después, para ver si los grupos encontrados tienen relación con las emociones.

Trabajamos con una muestra del entrenamiento ya escalada para que los cálculos sean rápidos.
''')

code(r'''
rng = np.random.default_rng(SEMILLA)
indices_ns = rng.choice(len(X_ent_esc), min(10000, len(X_ent_esc)), replace=False)
X_ns, y_ns = X_ent_esc[indices_ns], y_ent[indices_ns]
emociones_ns = codificador.inverse_transform(y_ns)
print('Muestra para no supervisado:', X_ns.shape)
''')

md(r'''
### 16.1 PCA

PCA es una técnica de **reducción de dimensionalidad no supervisada**, no un clasificador. Busca nuevas direcciones (componentes) que conservan la mayor varianza posible.
''')

code(r'''
pca_completo = PCA(random_state=SEMILLA).fit(X_ent_esc)
varianza_acumulada = np.cumsum(pca_completo.explained_variance_ratio_)
componentes_90 = int(np.argmax(varianza_acumulada >= 0.90)) + 1

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(range(1, len(varianza_acumulada) + 1), varianza_acumulada, color='black')
axes[0].axhline(0.90, color='gray', ls='--'); axes[0].axvline(componentes_90, color='gray', ls='--')
axes[0].set_xlabel('Número de componentes'); axes[0].set_ylabel('Varianza explicada acumulada')
axes[0].set_title(f'{componentes_90} componentes explican el 90% de la varianza')

pca_2d = PCA(n_components=2, random_state=SEMILLA).fit(X_ent_esc)
puntos = pca_2d.transform(X_ns)
for emocion in EMOCIONES:
    m = emociones_ns == emocion
    axes[1].scatter(puntos[m, 0], puntos[m, 1], s=4, alpha=0.35, color=COLORES[emocion], label=emocion)
axes[1].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})')
axes[1].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})')
axes[1].set_title('Ventanas en 2D con PCA'); axes[1].legend(markerscale=4)
plt.tight_layout(); plt.show()
''')

md(r'''
En dos dimensiones las emociones se superponen bastante: solo con las dos direcciones de mayor varianza no se separan bien. Si los colores de activación alta y baja quedan a lados distintos, la activación está relacionada con las direcciones principales del audio.

Probamos también si reducir la dimensión con PCA mejora a KNN, que sufre cuando hay muchas características.
''')

code(r'''
knn_pca = Pipeline(crear_pipeline(None).steps[:-1] + [('pca', PCA(n_components=componentes_90, random_state=SEMILLA)),
                                                       ('modelo', KNeighborsClassifier(n_neighbors=25, weights='distance', n_jobs=NUCLEOS))])
evaluar(f'KNN + PCA ({componentes_90} comp.)', knn_pca);
''')

md(r'''
### 16.2 K-Means

Agrupamos las ventanas solo por sus características acústicas. Para elegir la cantidad de grupos usamos el método del codo (inercia) y el Silhouette Score.
''')

code(r'''
filas = []
for k in range(2, 11):
    kmeans = KMeans(n_clusters=k, n_init=5, random_state=SEMILLA).fit(X_ns)
    silueta = silhouette_score(X_ns, kmeans.labels_, sample_size=min(3000, len(X_ns)), random_state=SEMILLA)
    filas.append({'k': k, 'inercia': kmeans.inertia_, 'silhouette': silueta})
busqueda_k = pd.DataFrame(filas)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
axes[0].plot(busqueda_k['k'], busqueda_k['inercia'], 'o-', color='black'); axes[0].set_title('Método del codo')
axes[0].set_xlabel('k'); axes[0].set_ylabel('Inercia')
axes[1].plot(busqueda_k['k'], busqueda_k['silhouette'], 'o-', color='black'); axes[1].set_title('Silhouette Score')
axes[1].set_xlabel('k')
plt.tight_layout(); plt.show()
display(busqueda_k.round(3))
''')

code(r'''
kmeans_4 = KMeans(n_clusters=4, n_init=10, random_state=SEMILLA).fit(X_ns)
tabla_clusters = pd.crosstab(kmeans_4.labels_, emociones_ns, normalize='index')[EMOCIONES]
tabla_clusters.index = [f'Cluster {c}' for c in tabla_clusters.index]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
tabla_clusters.plot.bar(stacked=True, color=PALETA, ax=axes[0], width=0.7)
axes[0].set_title('Composición emocional de cada cluster (k=4)'); axes[0].set_ylabel('Proporción')
axes[0].legend(bbox_to_anchor=(1, 1), fontsize=8); axes[0].tick_params(axis='x', rotation=0)
axes[1].scatter(puntos[:, 0], puntos[:, 1], c=kmeans_4.labels_, cmap='tab10', s=4, alpha=0.4)
axes[1].set_title('Clusters de K-Means en el plano PCA'); axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2')
plt.tight_layout(); plt.show()
print('Índice de Rand ajustado entre clusters y emociones:', round(adjusted_rand_score(emociones_ns, kmeans_4.labels_), 3))
''')

md(r'''
El índice de Rand ajustado vale 0 cuando los clusters no tienen relación con las emociones y 1 cuando coinciden perfectamente. Un valor bajo indica que los grupos acústicos "naturales" (por ejemplo, por instrumentación o estilo) no coinciden directamente con las emociones. Por eso necesitamos aprendizaje supervisado.
''')

md(r'''
### 16.3 Clustering jerárquico

El clustering jerárquico une progresivamente los grupos más parecidos. Como es costoso, usamos una muestra de 300 ventanas.
''')

code(r'''
indices_jer = rng.choice(len(X_ns), min(300, len(X_ns)), replace=False)
enlaces = linkage(X_ns[indices_jer], method='ward')
plt.figure(figsize=(13, 4.5))
dendrogram(enlaces, truncate_mode='lastp', p=40, color_threshold=None, above_threshold_color='gray')
plt.title('Dendrograma (método de Ward, 300 ventanas)'); plt.xlabel('Grupos'); plt.ylabel('Distancia')
plt.show()

jerarquico = AgglomerativeClustering(n_clusters=4, linkage='ward').fit(X_ns[indices_jer])
display(pd.crosstab(jerarquico.labels_, emociones_ns[indices_jer], normalize='index')
        .reindex(columns=EMOCIONES, fill_value=0).round(2))
''')

md(r'''
La tabla muestra qué emociones caen en cada grupo jerárquico. Si un grupo tiene mayoría de Euforia y Tensión, agrupa música de activación alta, aunque la valencia esté mezclada.
''')

md(r'''
### 16.4 Reglas de asociación con Apriori

Discretizamos algunas características en "alto" (tercio superior del entrenamiento) y buscamos reglas del tipo *"si el brillo es alto y hay ataques fuertes → activación alta"*.

- **Soporte:** qué tan frecuente es la combinación.
- **Confianza:** de las veces que se cumple la condición, cuántas se cumple el resultado.
- **Lift:** cuánto más probable es el resultado cuando se cumple la condición (lift > 1 indica relación positiva).
''')

code(r'''
umbrales_apriori = {nombre: np.quantile(meta_ent[col], 2 / 3) for nombre, col in [
    ('brillo_alto', 'centroide_media'), ('graves_predominantes', 'prop_graves_media'),
    ('ataques_fuertes', 'onset_media'), ('tempo_alto', 'tempo_bpm'), ('dinamica_alta', 'rms_db_desv')]}
columnas_origen = {'brillo_alto': 'centroide_media', 'graves_predominantes': 'prop_graves_media',
                   'ataques_fuertes': 'onset_media', 'tempo_alto': 'tempo_bpm', 'dinamica_alta': 'rms_db_desv'}
transacciones = pd.DataFrame({nombre: meta_ent[columnas_origen[nombre]] >= umbral for nombre, umbral in umbrales_apriori.items()})
transacciones['activacion_alta'] = meta_ent['arousal'] >= UMBRAL_ACTIVACION
transacciones['valencia_alta'] = meta_ent['valence'] >= UMBRAL_VALENCIA

conjuntos = apriori(transacciones, min_support=0.05, use_colnames=True)
try:
    reglas = association_rules(conjuntos, metric='lift', min_threshold=1.1)
except TypeError:
    reglas = association_rules(conjuntos, len(transacciones), metric='lift', min_threshold=1.1)
objetivos = {'activacion_alta', 'valencia_alta'}
reglas = reglas[reglas['consequents'].apply(lambda c: set(c) <= objetivos and len(c) == 1)
                & reglas['antecedents'].apply(lambda a: not (set(a) & objetivos))]
reglas = reglas.assign(si=reglas['antecedents'].apply(lambda a: ' + '.join(sorted(a))),
                       entonces=reglas['consequents'].apply(lambda c: ', '.join(c)))
display(reglas.sort_values('lift', ascending=False)[['si', 'entonces', 'support', 'confidence', 'lift']].head(12).round(3))
print('Proporción base de activación alta:', round(transacciones['activacion_alta'].mean(), 3),
      '| de valencia alta:', round(transacciones['valencia_alta'].mean(), 3))
''')

md(r'''
Las reglas con lift mayor a 1 indican combinaciones acústicas que aparecen junto a una activación o valencia alta más de lo esperado. Hay que comparar la confianza con la proporción base: una regla solo aporta información si su confianza es claramente mayor.
''')

md(r'''
### 16.5 Q-Learning

Q-Learning es aprendizaje por refuerzo: un agente toma acciones en un entorno y aprende de recompensas a lo largo del tiempo. Nuestro problema no tiene acciones ni recompensas; tenemos ejemplos con su respuesta correcta (la emoción anotada). Por eso es un problema supervisado y Q-Learning no corresponde al problema principal.

Podría usarse en una versión futura, por ejemplo para que el visualizador aprenda qué animaciones prefiere cada usuario según su reacción.
''')

md(r'''
## 17. Optimización de hiperparámetros

Optimizamos los modelos priorizados: Random Forest, MLP y KNN. Usamos `RandomizedSearchCV` con **validación cruzada por grupos de canciones** (`StratifiedGroupKFold`), así las ventanas de una canción nunca están a la vez en entrenamiento y validación dentro de la búsqueda.

Para que la búsqueda sea razonable en Colab, usamos una ventana cada 2 segundos del entrenamiento y pocas combinaciones.
''')

code(r'''
mascara_busqueda = (np.round(meta_ent['tiempo_s'] * 1000).astype(int) % 2000) == 0
X_busqueda, y_busqueda, grupos_busqueda = X_ent[mascara_busqueda], y_ent[mascara_busqueda], grupos_ent[mascara_busqueda]
validacion_grupos = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
ITERACIONES = 2 if MODO_RAPIDO else 8
print('Ventanas usadas en la búsqueda:', len(X_busqueda), '| combinaciones por modelo:', ITERACIONES)

def buscar(nombre, pipeline, parametros, iteraciones=ITERACIONES):
    inicio = time.time()
    busqueda = RandomizedSearchCV(pipeline, parametros, n_iter=iteraciones, scoring='f1_macro', cv=validacion_grupos,
                                  n_jobs=NUCLEOS, random_state=SEMILLA, refit=False)
    busqueda.fit(X_busqueda, y_busqueda, groups=grupos_busqueda)
    tabla = pd.DataFrame(busqueda.cv_results_).sort_values('rank_test_score')
    columnas = [c for c in tabla.columns if c.startswith('param_')] + ['mean_test_score', 'std_test_score']
    print(f'{nombre}: búsqueda en {time.time() - inicio:.0f} s')
    display(tabla[columnas].head(5).round(4))
    return busqueda.best_params_
''')

code(r'''
parametros_rf = {'modelo__n_estimators': [100, 200, 300], 'modelo__max_depth': [None, 15, 25],
                 'modelo__min_samples_leaf': [1, 5, 10, 20], 'modelo__max_features': ['sqrt', 0.3],
                 'modelo__criterion': ['gini', 'entropy'], 'modelo__class_weight': ['balanced', 'balanced_subsample']}
mejores_rf = buscar('Random Forest', crear_pipeline(RandomForestClassifier(n_jobs=1, random_state=SEMILLA)), parametros_rf)
print('Mejores hiperparámetros RF:', mejores_rf)
''')

code(r'''
parametros_knn = {'modelo__n_neighbors': [5, 15, 25, 45, 75], 'modelo__weights': ['uniform', 'distance'],
                  'modelo__metric': ['euclidean', 'manhattan']}
mejores_knn = buscar('KNN', crear_pipeline(KNeighborsClassifier()), parametros_knn)
print('Mejores hiperparámetros KNN:', mejores_knn)
''')

code(r'''
parametros_mlp = {'modelo__hidden_layer_sizes': [(64,), (128,), (128, 64), (64, 32)],
                  'modelo__activation': ['logistic', 'relu'], 'modelo__alpha': [1e-4, 1e-3, 1e-2],
                  'modelo__learning_rate_init': [0.001, 0.003]}
mlp_busqueda = MLPClassifier(max_iter=100, early_stopping=True, n_iter_no_change=8, random_state=SEMILLA)
mejores_mlp = buscar('MLP', crear_pipeline(mlp_busqueda), parametros_mlp, iteraciones=2 if MODO_RAPIDO else 6)
print('Mejores hiperparámetros MLP:', mejores_mlp)
''')

md(r'''
Ahora entrenamos las versiones optimizadas con todo el conjunto de entrenamiento y las evaluamos con validación. La MLP optimizada se entrena con nuestro ciclo de épocas y Early Stopping.
''')

code(r'''
evaluar('Random Forest optimizado', crear_pipeline(RandomForestClassifier(n_jobs=NUCLEOS, random_state=SEMILLA))
        .set_params(**mejores_rf))
evaluar('KNN optimizado', crear_pipeline(KNeighborsClassifier(n_jobs=NUCLEOS)).set_params(**mejores_knn))

mlp_opt, historial_opt, segundos = entrenar_mlp(mejores_mlp['modelo__hidden_layer_sizes'], mejores_mlp['modelo__activation'],
                                                tasa=mejores_mlp['modelo__learning_rate_init'], alpha=mejores_mlp['modelo__alpha'])
graficar_historial(historial_opt, 'MLP optimizada')
evaluar('MLP optimizada', mlp_opt, segundos_entrenamiento=segundos);
''')

code(r'''
pares = [('Random Forest (gini)', 'Random Forest optimizado'), ('KNN (k=25, distance, euclidean)', 'KNN optimizado'),
         ('MLP sigmoide (128, 64)', 'MLP optimizada')]
tabla_res = pd.DataFrame(resultados).set_index('modelo')
display(pd.DataFrame([{'modelo': b.replace(' optimizado', '').replace(' optimizada', ''),
                       'F1 macro inicial': tabla_res.loc[a, 'f1_macro'], 'F1 macro optimizado': tabla_res.loc[b, 'f1_macro'],
                       'diferencia': tabla_res.loc[b, 'f1_macro'] - tabla_res.loc[a, 'f1_macro']} for a, b in pares]).round(4))
''')

md(r'''
La tabla muestra cuánto cambió cada modelo con la optimización. Una diferencia pequeña indica que los valores iniciales ya eran razonables o que el límite lo ponen los datos (por ejemplo, la subjetividad de las anotaciones) más que los hiperparámetros.
''')

md(r'''
## 18. Comparación de modelos

Comparamos los resultados para determinar qué modelo funciona mejor. Todas las métricas son de **validación**.
''')

code(r'''
comparacion = pd.DataFrame(resultados).sort_values('f1_macro', ascending=False).reset_index(drop=True)
columnas_tabla = ['modelo', 'accuracy', 'balanced_accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted',
                  'entrenamiento_s', 'inferencia_ms_por_ventana', 'latencia_1_ventana_ms']
display(comparacion[columnas_tabla].round(4))
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
orden = comparacion.sort_values('f1_macro')
axes[0].barh(orden['modelo'], orden['accuracy'], color='lightgray', label='Accuracy')
axes[0].barh(orden['modelo'], orden['balanced_accuracy'], color='gray', height=0.4, label='Balanced accuracy')
axes[0].set_title('Accuracy en validación'); axes[0].legend(loc='lower right')
axes[1].barh(orden['modelo'], orden['f1_weighted'], color='lightgray', label='F1 weighted')
axes[1].barh(orden['modelo'], orden['f1_macro'], color='black', height=0.4, label='F1 macro')
axes[1].set_title('F1-score en validación'); axes[1].legend(loc='lower right')
plt.tight_layout(); plt.show()
''')

code(r'''
f1_por_clase = comparacion.set_index('modelo')[[f'f1_{c}' for c in CLASES]]
f1_por_clase.columns = CLASES
plt.figure(figsize=(7, 7))
sns.heatmap(f1_por_clase[EMOCIONES], annot=True, fmt='.2f', cmap='Greys', cbar_kws={'label': 'F1'})
plt.title('F1 por emoción en validación'); plt.ylabel(''); plt.show()
''')

md(r'''
El mapa de calor muestra qué emociones reconoce mejor cada modelo. Normalmente la clase mayoritaria (Euforia) tiene el F1 más alto. Las clases con menos ejemplos y que comparten una dimensión con otras (por ejemplo, Tensión y Euforia comparten activación alta) son más difíciles.
''')

code(r'''
plt.figure(figsize=(8, 5))
sin_dummy = comparacion[~comparacion['modelo'].str.startswith('Dummy')]
plt.scatter(sin_dummy['latencia_1_ventana_ms'], sin_dummy['f1_macro'], color='black')
for _, fila in sin_dummy.iterrows():
    plt.annotate(fila['modelo'], (fila['latencia_1_ventana_ms'], fila['f1_macro']), fontsize=7,
                 xytext=(3, 3), textcoords='offset points')
plt.xscale('log'); plt.xlabel('Latencia para predecir una ventana (ms, escala log)'); plt.ylabel('F1 macro (validación)')
plt.title('Rendimiento vs. velocidad'); plt.show()
''')
