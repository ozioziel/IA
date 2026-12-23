# Parte 4 del generador: secciones 19 a 30
from gen_nb_parte1 import md, code

md(r'''
## 19. Selección del mejor modelo

Usamos solo las métricas de validación. El criterio es:

1. **F1 macro**, porque trata igual a las cuatro emociones aunque estén desbalanceadas.
2. Entre los modelos que quedan a menos de **0.01** del mejor F1 macro, elegimos el de **menor latencia**, porque la aplicación debe predecir cada 0.5 s.
3. El modelo debe entregar **probabilidades** para mezclar los colores. Si el elegido no las tiene, lo calibramos con el conjunto de validación.
''')

code(r'''
candidatos = comparacion[~comparacion['modelo'].str.startswith('Dummy')]
mejor_f1 = candidatos['f1_macro'].max()
cercanos = candidatos[candidatos['f1_macro'] >= mejor_f1 - 0.01].sort_values('latencia_1_ventana_ms')
display(cercanos[['modelo', 'f1_macro', 'balanced_accuracy', 'latencia_1_ventana_ms', 'tiene_probabilidades']].round(4))

NOMBRE_MODELO_FINAL = cercanos.iloc[0]['modelo']
modelo_final = modelos[NOMBRE_MODELO_FINAL]
print('Modelo seleccionado:', NOMBRE_MODELO_FINAL)

if not hasattr(modelo_final, 'predict_proba'):
    print('El modelo no entrega probabilidades: se calibra con validación (método sigmoide).')
    try:
        from sklearn.frozen import FrozenEstimator
        modelo_final = CalibratedClassifierCV(FrozenEstimator(modelo_final), method='sigmoid').fit(X_val, y_val)
    except ImportError:
        modelo_final = CalibratedClassifierCV(modelo_final, method='sigmoid', cv='prefit').fit(X_val, y_val)
''')

md(r'''
## 20. Evaluación final

### 20.1 Suavizado temporal

En tiempo real las predicciones cambian cada 0.5 s y pueden "parpadear". Aplicamos una **media móvil exponencial**, que solo usa la predicción actual y las anteriores:

`p_suavizada(t) = α · p(t) + (1 - α) · p_suavizada(t - 0.5 s)`

Un α pequeño da resultados más estables, pero el color tarda más en seguir a la música. Por eso solo consideramos valores que reaccionan en menos de 3 segundos (tiempo en que se incorpora el 63% de un cambio).

Elegimos α con las canciones de **validación**, no con las de prueba.
''')

code(r'''
def suavizar_por_cancion(probabilidades, meta, alpha):
    salida = np.zeros_like(probabilidades)
    for _, indices in meta.groupby('song_id').indices.items():
        orden = indices[np.argsort(meta['tiempo_s'].to_numpy()[indices])]
        anterior = None
        for i in orden:
            anterior = smc.suavizar(anterior, probabilidades[i], alpha)
            salida[i] = anterior
    return salida

prob_val = modelo_final.predict_proba(X_val)
filas = []
for alpha in [1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05]:
    pred = suavizar_por_cancion(prob_val, meta_val, alpha).argmax(1)
    reaccion = 0.0 if alpha == 1 else -0.5 / np.log(1 - alpha)
    filas.append({'alpha': alpha, 'reaccion_s': reaccion, 'f1_macro': f1_score(y_val, pred, average='macro'),
                  'balanced_accuracy': balanced_accuracy_score(y_val, pred)})
tabla_alpha = pd.DataFrame(filas)
display(tabla_alpha.round(4))
rapidos = tabla_alpha[tabla_alpha['reaccion_s'] < 3]
ALPHA_SUAVIZADO = float(rapidos.loc[rapidos['f1_macro'].idxmax(), 'alpha'])
print('α elegido:', ALPHA_SUAVIZADO, '(α = 1 significa sin suavizado)')
''')

md(r'''
Un α pequeño produce transiciones más suaves pero más lentas. Además del F1, para el visualizador conviene que el color no cambie bruscamente, por lo que el suavizado también tiene un objetivo visual.

### 20.2 Resultados en el conjunto de prueba

Ahora que el modelo, la ventana y el suavizado están decididos, evaluamos **una sola vez** con las canciones de prueba.
''')

code(r'''
prob_prueba = modelo_final.predict_proba(X_prueba)
pred_prueba = prob_prueba.argmax(1)
pred_prueba_suave = suavizar_por_cancion(prob_prueba, meta_prueba, ALPHA_SUAVIZADO).argmax(1)

metricas_prueba = pd.DataFrame([{'version': 'Sin suavizado', **calcular_metricas(y_prueba, pred_prueba)},
                                {'version': f'Con suavizado (α={ALPHA_SUAVIZADO})', **calcular_metricas(y_prueba, pred_prueba_suave)}])
referencia_dummy = calcular_metricas(y_prueba, np.full(len(y_prueba), np.bincount(y_ent).argmax()))
metricas_prueba = pd.concat([metricas_prueba, pd.DataFrame([{'version': 'Dummy (más frecuente)', **referencia_dummy}])])
display(metricas_prueba.set_index('version').round(4))
print(classification_report(y_prueba, pred_prueba_suave, target_names=CLASES, digits=3, zero_division=0))
''')

code(r'''
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
orden_idx = [CLASES.index(e) for e in EMOCIONES]
for ax, normalizar, titulo in [(axes[0], None, 'Matriz de confusión (cantidades)'),
                               (axes[1], 'true', 'Matriz de confusión (proporción por clase real)')]:
    matriz = confusion_matrix(y_prueba, pred_prueba_suave, labels=orden_idx, normalize=normalizar)
    sns.heatmap(matriz, annot=True, fmt='.2f' if normalizar else 'd', cmap='Greys', ax=ax,
                xticklabels=EMOCIONES, yticklabels=EMOCIONES, cbar=False)
    ax.set_xlabel('Emoción predicha'); ax.set_ylabel('Emoción real'); ax.set_title(titulo)
    for etiqueta in ax.get_xticklabels() + ax.get_yticklabels():
        etiqueta.set_color(COLORES[etiqueta.get_text()]); etiqueta.set_fontweight('bold')
plt.tight_layout(); plt.show()
''')

code(r'''
f1_clase = f1_score(y_prueba, pred_prueba_suave, average=None, labels=orden_idx)
plt.figure(figsize=(7, 3.5))
plt.bar(EMOCIONES, f1_clase, color=PALETA)
for i, v in enumerate(f1_clase):
    plt.text(i, v + 0.01, f'{v:.2f}', ha='center')
plt.ylim(0, 1); plt.ylabel('F1'); plt.title('F1 por emoción en prueba'); plt.show()

claros = ~((meta_prueba['valence'].abs() < MARGEN_NEUTRAL) | (meta_prueba['arousal'].abs() < MARGEN_NEUTRAL)).to_numpy()
print(f'Ventanas claras en prueba (fuera del margen {MARGEN_NEUTRAL}): {claros.mean():.1%}')
print('F1 macro en ventanas claras:', round(f1_score(y_prueba[claros], pred_prueba_suave[claros], average='macro'), 4))
print('F1 macro en ventanas ambiguas:', round(f1_score(y_prueba[~claros], pred_prueba_suave[~claros], average='macro'), 4))
''')

md(r'''
La matriz de confusión muestra qué emociones se confunden entre sí. Los errores entre emociones que comparten la misma activación (Euforia-Tensión o Serenidad-Melancolía) indican que el modelo detecta mejor la intensidad que lo positivo o negativo de la música.

La comparación entre ventanas claras y ambiguas muestra cuánto del error viene de instantes que están casi en el punto neutral.
''')

code(r'''
# Error de valencia y activación por separado: ¿qué dimensión se reconoce mejor?
activacion_alta = np.isin(codificador.inverse_transform(np.arange(N_CLASES)), ['Euforia', 'Tensión'])
valencia_alta = np.isin(codificador.inverse_transform(np.arange(N_CLASES)), ['Euforia', 'Serenidad'])
print('Accuracy de activación (alta/baja):', round(accuracy_score(activacion_alta[y_prueba], activacion_alta[pred_prueba_suave]), 4))
print('Accuracy de valencia (alta/baja):', round(accuracy_score(valencia_alta[y_prueba], valencia_alta[pred_prueba_suave]), 4))
''')

md(r'''
## 21. Interpretación del modelo

Usamos **importancia por permutación** sobre validación: desordenamos una característica y medimos cuánto baja el F1 macro. Si baja mucho, el modelo depende de esa característica. Este método funciona con cualquier modelo.
''')

code(r'''
indices_perm = np.random.default_rng(SEMILLA).choice(len(X_val), min(3000, len(X_val)), replace=False)
inicio = time.time()
permutacion = permutation_importance(modelo_final, X_val[indices_perm], y_val[indices_perm], scoring='f1_macro',
                                     n_repeats=3, random_state=SEMILLA, n_jobs=NUCLEOS)
print(f'Importancia por permutación calculada en {time.time() - inicio:.0f} s')
importancia = pd.Series(permutacion.importances_mean, index=NOMBRES_CARACTERISTICAS).sort_values()

def familia_propia(nombre):
    for prefijo in ['mfcc', 'chroma', 'contraste', 'prop', 'rms_db']:
        if nombre.startswith(prefijo):
            return prefijo
    return nombre.rsplit('_', 1)[0] if nombre not in ('tempo_bpm', 'fuerza_pulso') else 'ritmo'

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
importancia.tail(20).plot.barh(ax=axes[0], color='gray')
axes[0].set_title('20 características más importantes'); axes[0].set_xlabel('Disminución del F1 macro')
importancia.groupby(familia_propia).sum().sort_values().plot.barh(ax=axes[1], color='black')
axes[1].set_title('Importancia por familia de descriptores'); axes[1].set_xlabel('Suma de disminución del F1 macro')
plt.tight_layout(); plt.show()
''')

code(r'''
principales = list(importancia.tail(4).index[::-1])
fig, axes = plt.subplots(1, len(principales), figsize=(4 * len(principales), 3.5))
datos_ent = meta_ent.assign(emocion=codificador.inverse_transform(y_ent))
for ax, col in zip(np.atleast_1d(axes), principales):
    sns.boxplot(data=datos_ent, x='emocion', y=col, order=EMOCIONES, palette=PALETA, ax=ax, fliersize=1)
    ax.set_title(col); ax.set_xlabel(''); ax.tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()
''')

md(r'''
Estas cajas muestran cómo cambian las características más importantes entre emociones en el entrenamiento. Así podemos explicar el modelo en términos musicales: por ejemplo, si el brillo (centroide) o la fuerza de los ataques (onset) son mayores en emociones de activación alta.
''')

md(r'''
## 22. Predicción sobre fragmentos musicales

Elegimos canciones de prueba y vemos cómo cambia la predicción cada 0.5 s comparada con la anotación real.
''')

code(r'''
def predicciones_cancion(sid):
    mascara = (meta_prueba['song_id'] == sid).to_numpy()
    meta = meta_prueba[mascara].sort_values('tiempo_s')
    indices = meta.index.to_numpy()
    prob = prob_prueba[indices]
    prob_suave = suavizar_por_cancion(prob, meta.reset_index(drop=True), ALPHA_SUAVIZADO)
    return meta.reset_index(drop=True), prob, prob_suave

def graficar_cancion(sid):
    meta, prob, prob_suave = predicciones_cancion(sid)
    t = meta['tiempo_s'].to_numpy()
    reales = asignar_emocion(meta['valence'], meta['arousal'], UMBRAL_VALENCIA, UMBRAL_ACTIVACION)
    predichas = codificador.inverse_transform(prob_suave.argmax(1))
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, gridspec_kw={'height_ratios': [2, 2, 1]})
    axes[0].plot(t, meta['valence'], color='#8B5CF6', label='Valencia real')
    axes[0].plot(t, meta['arousal'], color='#F97316', label='Activación real')
    axes[0].axhline(0, color='k', lw=0.7); axes[0].set_ylim(-1, 1); axes[0].legend(loc='upper right')
    axes[0].set_title(f'Canción {sid}')
    orden_idx = [CLASES.index(e) for e in EMOCIONES]
    axes[1].stackplot(t, prob_suave[:, orden_idx].T, colors=PALETA, labels=EMOCIONES, alpha=0.9)
    axes[1].set_ylim(0, 1); axes[1].set_ylabel('Probabilidad'); axes[1].legend(loc='upper right', fontsize=8, ncol=4)
    for fila, (nombre, emociones) in enumerate([('Real', reales), ('Predicha', predichas)]):
        axes[2].scatter(t, np.full(len(t), fila), c=[COLORES[e] for e in emociones], marker='s', s=40)
    colores_mezcla = [smc.mezclar_color(p, COLORES_CLASES) for p in prob_suave]
    axes[2].scatter(t, np.full(len(t), 2), c=colores_mezcla, marker='s', s=40)
    axes[2].set_yticks([0, 1, 2]); axes[2].set_yticklabels(['Real', 'Predicha', 'Color mezclado'])
    axes[2].set_ylim(-0.5, 2.5); axes[2].set_xlabel('Tiempo (s)')
    plt.tight_layout(); plt.show()
    print('Accuracy en esta canción:', round(accuracy_score(reales, predichas), 3))

# Solo canciones cuyo MP3 tenemos, para poder escucharlas
dominante_prueba = canciones_prueba.set_index('song_id')['emocion_dominante']
dominante_prueba = dominante_prueba[dominante_prueba.index.isin(rutas_audio)]
ejemplos_prueba = []
for emocion in EMOCIONES:
    opciones = [s for s in dominante_prueba[dominante_prueba == emocion].index if s < 2000]
    if opciones:
        ejemplos_prueba.append(int(opciones[0]))
completas = [s for s in dominante_prueba.index if s > 2000]
if completas:
    ejemplos_prueba.append(int(completas[0]))
print('Canciones de ejemplo (prueba):', ejemplos_prueba)
''')

code(r'''
for sid in ejemplos_prueba[:2]:
    graficar_cancion(sid)
''')

md(r'''
La franja "Color mezclado" muestra el color que vería el usuario en el visualizador: no salta de una emoción a otra, sino que mezcla los cuatro colores según las probabilidades suavizadas.
''')

md(r'''
## 23. Reproducción de audio y visualización de predicciones

### 23.1 Canciones del conjunto de prueba

Para cada ejemplo se puede escuchar el audio dentro del notebook, ver su forma de onda y espectrograma, y comparar la emoción real con la predicha.
''')

code(r'''
def mostrar_ejemplo(sid, segundos=None):
    meta, prob, prob_suave = predicciones_cancion(sid)
    fin = float(meta['tiempo_s'].max()) if segundos is None else min(float(meta['tiempo_s'].max()), segundos)
    y = smc.cargar_audio(str(rutas_audio[sid]), duracion=fin)
    print(f'Canción {sid} | valencia media real = {meta["valence"].mean():.2f} | activación media real = {meta["arousal"].mean():.2f}')
    display(Audio(y, rate=smc.SR))
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    librosa.display.waveshow(y, sr=smc.SR, ax=axes[0], color='gray'); axes[0].set_title('Forma de onda')
    espectro = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    librosa.display.specshow(espectro, sr=smc.SR, x_axis='time', y_axis='log', ax=axes[1], cmap='magma')
    axes[1].set_title('Espectrograma')
    plt.tight_layout(); plt.show()
    ultimo = prob_suave[-1]
    print('Probabilidades al final:', {CLASES[i]: f'{ultimo[i]:.0%}' for i in np.argsort(-ultimo)})
    graficar_cancion(sid)

for sid in ejemplos_prueba[2:] if len(ejemplos_prueba) > 2 else ejemplos_prueba[:1]:
    mostrar_ejemplo(sid, segundos=60)
''')

md(r'''
### 23.2 Simulación en tiempo real con un archivo de audio nuevo

Simulamos la aplicación: el audio llega por partes y cada 0.5 s se toman **solo** los últimos segundos disponibles, se extraen las características con la misma función del entrenamiento, se predice y se suaviza.

Si `RUTA_AUDIO_NUEVO` es `None`, usamos una canción de prueba (el modelo nunca la vio). En Colab también se puede subir un archivo propio.
''')

code(r'''
RUTA_AUDIO_NUEVO = None          # por ejemplo: 'mi_cancion.mp3'
SUBIR_ARCHIVO_EN_COLAB = False
UMBRAL_SILENCIO_DB = -50.0       # nivel RMS de la ventana por debajo del cual se considera silencio

if EN_COLAB and SUBIR_ARCHIVO_EN_COLAB:
    from google.colab import files
    RUTA_AUDIO_NUEVO = list(files.upload().keys())[0]

if RUTA_AUDIO_NUEVO is None:
    sid_nuevo = ejemplos_prueba[0]
    RUTA_AUDIO_NUEVO = str(rutas_audio[sid_nuevo])
    print(f'Usamos la canción de prueba {sid_nuevo} como audio nuevo.')
y_nuevo = smc.cargar_audio(RUTA_AUDIO_NUEVO, duracion=60)
print(f'Duración cargada: {len(y_nuevo) / smc.SR:.1f} s')
''')

code(r'''
def simular_tiempo_real(y, ventana_s=VENTANA_ELEGIDA, paso_s=0.5, alpha=ALPHA_SUAVIZADO):
    muestras_ventana, muestras_paso = int(ventana_s * smc.SR), int(paso_s * smc.SR)
    prob_suave, filas = None, []
    for fin in range(muestras_ventana, len(y) + 1, muestras_paso):
        inicio = time.perf_counter()
        buffer = y[fin - muestras_ventana:fin]               # solo audio pasado y presente
        nivel = smc.nivel_db(buffer)
        if nivel < UMBRAL_SILENCIO_DB:
            prob = np.full(N_CLASES, 1 / N_CLASES)            # silencio: estado neutral
        else:
            prob = modelo_final.predict_proba(smc.extraer_caracteristicas(buffer)[None, :])[0]
        prob_suave = smc.suavizar(prob_suave, prob, alpha)
        latencia = (time.perf_counter() - inicio) * 1000
        filas.append({'tiempo_s': fin / smc.SR, 'nivel_db': nivel, 'silencio': nivel < UMBRAL_SILENCIO_DB,
                      'latencia_ms': latencia, **{c: p for c, p in zip(CLASES, prob_suave)}})
    return pd.DataFrame(filas)

tiempo_real = simular_tiempo_real(y_nuevo)
print(f'Predicciones realizadas: {len(tiempo_real)}')
print(f"Latencia por actualización (extracción + predicción): media = {tiempo_real['latencia_ms'].mean():.1f} ms, "
      f"percentil 95 = {tiempo_real['latencia_ms'].quantile(0.95):.1f} ms, máximo = {tiempo_real['latencia_ms'].max():.1f} ms")
print('Presupuesto disponible por actualización: 500 ms')
''')

code(r'''
def graficar_tiempo_real(tabla, titulo):
    t = tabla['tiempo_s'].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(12, 6), sharex=True, gridspec_kw={'height_ratios': [1, 2, 0.6]})
    axes[0].plot(t, tabla['nivel_db'], color='gray'); axes[0].axhline(UMBRAL_SILENCIO_DB, color='k', ls='--', lw=0.8)
    axes[0].set_ylabel('Nivel (dB)'); axes[0].set_title(titulo)
    axes[1].stackplot(t, tabla[EMOCIONES].to_numpy().T, colors=PALETA, labels=EMOCIONES, alpha=0.9)
    axes[1].set_ylim(0, 1); axes[1].set_ylabel('Probabilidad'); axes[1].legend(loc='upper right', ncol=4, fontsize=8)
    colores = [COLOR_NEUTRAL if s else smc.mezclar_color(fila[CLASES].to_numpy(float), COLORES_CLASES)
               for s, (_, fila) in zip(tabla['silencio'], tabla.iterrows())]
    axes[2].scatter(t, np.zeros(len(t)), c=colores, marker='s', s=60); axes[2].set_yticks([])
    axes[2].set_xlabel('Tiempo (s)'); axes[2].set_ylabel('Color')
    plt.tight_layout(); plt.show()

graficar_tiempo_real(tiempo_real, 'Simulación en tiempo real')
display(Audio(y_nuevo, rate=smc.SR))
''')

md(r'''
### 23.3 Comprobaciones para la aplicación

1. **Mismo preprocesamiento:** las características calculadas en tiempo real deben coincidir con las de la tabla de entrenamiento para los mismos instantes.
2. **Volumen:** si bajamos el volumen del audio, la emoción predicha no debería cambiar (no usamos el volumen absoluto).
3. **Silencio:** si se inserta silencio, el visualizador debe pasar al estado neutral.
''')

code(r'''
sid_control = ejemplos_prueba[0]
y_control = smc.cargar_audio(str(rutas_audio[sid_control]), duracion=float(ultimo_tiempo[sid_control]) + 1)
tabla_control = tabla_final[tabla_final['song_id'] == sid_control].sort_values('tiempo_s').head(10)
desviacion = np.asarray(X_ent).std(axis=0)
desviacion[desviacion == 0] = 1
diferencias = []
for _, fila in tabla_control.iterrows():
    t = fila['tiempo_s']
    buffer = y_control[int(round((t - VENTANA_ELEGIDA) * smc.SR)):int(round(t * smc.SR))]
    en_vivo = smc.extraer_caracteristicas(buffer)
    diferencias.append((np.abs(en_vivo - fila[NOMBRES_CARACTERISTICAS].to_numpy(np.float32)) / desviacion).max())
print('1) Diferencia máxima entre características en vivo y de entrenamiento:', f'{max(diferencias):.5f} desviaciones estándar')

prob_original = modelo_final.predict_proba(np.vstack([smc.extraer_caracteristicas(y_control[i:i + VENTANA_ELEGIDA * smc.SR])
                                                      for i in range(15 * smc.SR, 25 * smc.SR, smc.SR)]))
prob_bajo = modelo_final.predict_proba(np.vstack([smc.extraer_caracteristicas(0.25 * y_control[i:i + VENTANA_ELEGIDA * smc.SR])
                                                  for i in range(15 * smc.SR, 25 * smc.SR, smc.SR)]))
print('2) Diferencia máxima de probabilidades al bajar el volumen al 25%:', f'{np.abs(prob_original - prob_bajo).max():.4f}')

y_con_silencio = np.concatenate([y_nuevo[:20 * smc.SR], np.zeros(8 * smc.SR, dtype=np.float32), y_nuevo[20 * smc.SR:40 * smc.SR]])
tiempo_real_silencio = simular_tiempo_real(y_con_silencio)
print('3) Actualizaciones detectadas como silencio:', int(tiempo_real_silencio['silencio'].sum()))
graficar_tiempo_real(tiempo_real_silencio, 'Audio con 8 segundos de silencio insertados en el segundo 20')
''')

md(r'''
La pequeña diferencia de la comprobación 1 se debe solo al redondeo con que se guardó la tabla (precisión de 0.003%): el entrenamiento y la aplicación usan el mismo código. En la comprobación 2, un cambio mínimo indica que el volumen no decide la emoción. En la 3, durante el silencio el color pasa a gris (neutral) y luego vuelve a la música de forma gradual por el suavizado.
''')

md(r'''
## 24. Exportación del modelo

Guardamos todo lo necesario para que la aplicación reproduzca exactamente las predicciones:

- `modelo_final.joblib`: pipeline completo (imputación, selección, escalado y modelo).
- `preprocesamiento.joblib`: solo las transformaciones, por si se necesitan por separado.
- `label_encoder.joblib`: orden de las clases.
- `sonicmood_caracteristicas.py`: el extractor de características.
- `caracteristicas.json`, `config_audio.json`, `metricas.json` y `requirements.txt`.
''')

code(r'''
def obtener_pipeline(modelo):
    if isinstance(modelo, Pipeline):
        return modelo
    if hasattr(modelo, 'calibrated_classifiers_'):
        interno = modelo.calibrated_classifiers_[0].estimator
        return getattr(interno, 'estimator', interno)
    return modelo

if CARPETA_SALIDA.exists():
    shutil.rmtree(CARPETA_SALIDA)
CARPETA_SALIDA.mkdir(parents=True)

joblib.dump(modelo_final, CARPETA_SALIDA / 'modelo_final.joblib')
joblib.dump(Pipeline(obtener_pipeline(modelo_final).steps[:-1]), CARPETA_SALIDA / 'preprocesamiento.joblib')
joblib.dump(codificador, CARPETA_SALIDA / 'label_encoder.joblib')
shutil.copy('sonicmood_caracteristicas.py', CARPETA_SALIDA / 'sonicmood_caracteristicas.py')

with open(CARPETA_SALIDA / 'caracteristicas.json', 'w', encoding='utf-8') as f:
    json.dump({'cantidad': len(NOMBRES_CARACTERISTICAS), 'orden': NOMBRES_CARACTERISTICAS,
               'descriptores_por_cuadro': smc.NOMBRES_LLD, 'estadisticas_por_ventana': smc.ESTADISTICAS,
               'version_extractor': VERSION_EXTRACTOR}, f, ensure_ascii=False, indent=2)
print('Archivos guardados en', CARPETA_SALIDA)
''')

code(r'''
config_audio = {
    'frecuencia_muestreo_hz': smc.SR, 'canales': 1, 'formato_entrada': 'float32 entre -1 y 1',
    'duracion_ventana_s': VENTANA_ELEGIDA, 'intervalo_actualizacion_s': 0.5,
    'muestras_por_ventana': int(VENTANA_ELEGIDA * smc.SR), 'muestras_por_actualizacion': int(0.5 * smc.SR),
    'extraccion': {'archivo': 'sonicmood_caracteristicas.py', 'funcion': 'extraer_caracteristicas',
                   'n_fft': smc.N_FFT, 'hop_length': smc.HOP, 'n_mels': smc.N_MELS, 'center': False,
                   'pitch': {'algoritmo': 'yin', 'fmin': smc.FMIN_PITCH, 'fmax': smc.FMAX_PITCH},
                   'volumen_absoluto_excluido': True},
    'transformaciones': [n for n, _ in obtener_pipeline(modelo_final).steps[:-1]],
    'clases': CLASES, 'colores': {c: COLORES[c] for c in CLASES}, 'color_neutral': COLOR_NEUTRAL,
    'umbrales_clases': {'valencia': UMBRAL_VALENCIA, 'activacion': UMBRAL_ACTIVACION,
                        'escala_anotaciones': '[-1, 1] (anotaciones dinámicas DEAM)'},
    'decision': 'argmax de las probabilidades suavizadas',
    'suavizado': {'tipo': 'media movil exponencial', 'alpha': ALPHA_SUAVIZADO},
    'silencio': {'umbral_db': UMBRAL_SILENCIO_DB, 'probabilidades': 'uniformes (estado neutral)'},
    'modelo': NOMBRE_MODELO_FINAL,
    'hiperparametros': {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                        for k, v in obtener_pipeline(modelo_final).named_steps['modelo'].get_params().items()},
    'semilla': SEMILLA,
}
with open(CARPETA_SALIDA / 'config_audio.json', 'w', encoding='utf-8') as f:
    json.dump(config_audio, f, ensure_ascii=False, indent=2)

metricas = {
    'seleccion': 'F1 macro en validación; entre modelos a menos de 0.01 del mejor, el de menor latencia',
    'validacion': comparacion[columnas_tabla].round(4).to_dict(orient='records'),
    'prueba': metricas_prueba.round(4).to_dict(orient='records'),
    'modelo_final': NOMBRE_MODELO_FINAL,
    'ventana_s': int(VENTANA_ELEGIDA),
    'clases': list(CLASES),
    'matriz_confusion_prueba': confusion_matrix(y_prueba, pred_prueba_suave).tolist(),
    'comparacion_ventanas': comparacion_ventanas.round(4).to_dict(orient='records'),
    'latencia_tiempo_real_ms': {'media': round(tiempo_real['latencia_ms'].mean(), 2),
                                'p95': round(tiempo_real['latencia_ms'].quantile(0.95), 2)},
    'particiones': {'entrenamiento': len(ids_ent), 'validacion': len(ids_val), 'prueba': len(ids_prueba)},
}
with open(CARPETA_SALIDA / 'metricas.json', 'w', encoding='utf-8') as f:
    json.dump(metricas, f, ensure_ascii=False, indent=2, default=float)

paquetes = {'numpy': np.__version__, 'scikit-learn': sklearn.__version__, 'librosa': librosa.__version__,
            'soundfile': sf.__version__, 'joblib': joblib.__version__, 'scipy': importlib.import_module('scipy').__version__,
            'numba': importlib.import_module('numba').__version__, 'pandas': pd.__version__}
with open(CARPETA_SALIDA / 'requirements.txt', 'w') as f:
    f.write('\n'.join(f'{p}=={v}' for p, v in paquetes.items()) + '\n')
print(open(CARPETA_SALIDA / 'requirements.txt').read())
''')

md(r'''
### 24.1 Prueba de carga

Volvemos a cargar el modelo exportado y comprobamos que produce exactamente las mismas probabilidades.
''')

code(r'''
modelo_cargado = joblib.load(CARPETA_SALIDA / 'modelo_final.joblib')
codificador_cargado = joblib.load(CARPETA_SALIDA / 'label_encoder.joblib')
prob_cargado = modelo_cargado.predict_proba(X_prueba)
print('Probabilidades idénticas:', np.allclose(prob_cargado, prob_prueba, atol=1e-12))
print('Clases idénticas:', list(codificador_cargado.classes_) == CLASES)

archivo_zip = shutil.make_archive('SonicMood_Modelo_Final', 'zip', CARPETA_SALIDA)
print('Paquete creado:', archivo_zip, f'({Path(archivo_zip).stat().st_size / 1e6:.1f} MB)')
for archivo in sorted(CARPETA_SALIDA.iterdir()):
    print('  ', archivo.name)
if EN_COLAB:
    from google.colab import files
    files.download(archivo_zip)
''')

md(r'''
## 25. Limitaciones y posibles mejoras

**Limitaciones**

- Las emociones son subjetivas: los anotadores no siempre coinciden (sección 9.10) y muchos instantes están cerca del punto neutral.
- DEAM anota **emociones percibidas** (lo que la música expresa), no **emociones inducidas** (lo que siente quien escucha). El modelo no mide cómo se siente el usuario.
- Las anotaciones dinámicas tienen un retraso de reacción humano de algunos segundos respecto a la música.
- La mayoría de canciones son fragmentos de 45 s de música libre de regalías; los géneros y estilos no representan toda la música comercial.
- Las clases construidas con umbral 0 están desbalanceadas.
- Con micrófono, el ruido del ambiente, la reverberación y la calidad del micrófono cambian el espectro del audio; el modelo se entrenó con archivos MP3 limpios.

**Posibles mejoras**

- Más canciones y más anotadores, sobre todo de las clases con menos ejemplos.
- Aumento de datos con ruido o reverberación para hacer el modelo más robusto al micrófono.
- Reproducir exactamente la configuración de openSMILE de DEAM, si se publica.
- Probar redes que aprendan directamente del espectrograma (CNN) si se dispone de más datos y GPU.
- Predecir valencia y activación como regresión y construir las clases después.
''')

md(r'''
## 26. Conclusiones del proyecto

La siguiente celda resume automáticamente los resultados obtenidos en esta ejecución. Las conclusiones escritas deben basarse en estos valores.
''')

code(r'''
fila_val = comparacion.set_index('modelo').loc[NOMBRE_MODELO_FINAL]
fila_prueba = metricas_prueba.set_index('version').iloc[1]
print(f'- Canciones usadas: {len(canciones_utiles)} ({len(ids_ent)} entrenamiento, {len(ids_val)} validación, {len(ids_prueba)} prueba).')
print(f'- Ventana elegida: {VENTANA_ELEGIDA} s, actualizando cada 0.5 s; suavizado α = {ALPHA_SUAVIZADO}.')
print(f'- Modelo seleccionado: {NOMBRE_MODELO_FINAL} (F1 macro en validación = {fila_val["f1_macro"]:.3f}).')
print(f'- Prueba: accuracy = {fila_prueba["accuracy"]:.3f}, balanced accuracy = {fila_prueba["balanced_accuracy"]:.3f}, '
      f'F1 macro = {fila_prueba["f1_macro"]:.3f}.')
print(f'- Referencia Dummy en prueba: F1 macro = {referencia_dummy["f1_macro"]:.3f}.')
print(f'- Emoción mejor reconocida: {EMOCIONES[int(np.argmax(f1_clase))]}; peor reconocida: {EMOCIONES[int(np.argmin(f1_clase))]}.')
print(f'- Familia de descriptores más importante: {importancia.groupby(familia_propia).sum().idxmax()}.')
print(f'- Latencia media en tiempo real: {tiempo_real["latencia_ms"].mean():.1f} ms por actualización (presupuesto: 500 ms).')
''')

md(r'''
_[Completar después de ejecutar, usando los valores anteriores. Sugerencia de puntos a comentar:]_

- Qué modelo fue seleccionado y por qué (F1 macro, latencia y probabilidades).
- Cuánto mejora respecto al modelo Dummy.
- Qué emociones se reconocen mejor y cuáles se confunden, y si la activación se reconoce mejor que la valencia.
- Qué características acústicas fueron más importantes.
- Si el modelo cumple el tiempo disponible para funcionar en tiempo real.
''')

md(r'''
## 27. Qué aprendí de la asignatura

_[Completar con mis propias palabras.]_
''')

md(r'''
## 28. Sugerencias de mejora de la asignatura

_[Completar con mis propias palabras.]_
''')

md(r'''
## 29. Conclusión final de la asignatura

_[Completar con mis propias palabras.]_
''')

md(r'''
## 30. Referencias

- Aljanaki, A., Yang, Y.-H., y Soleymani, M. (2017). Developing a benchmark for emotional analysis of music. *PLOS ONE*, 12(3), e0173392.
- Soleymani, M., Aljanaki, A., y Yang, Y.-H. (2018). *DEAM: MediaEval Database for Emotional Analysis in Music* (manual). https://cvml.unige.ch/databases/DEAM/
- Eyben, F., Weninger, F., Gross, F., y Schuller, B. (2013). Recent developments in openSMILE, the Munich open-source multimedia feature extractor. *Proceedings of ACM Multimedia*, 835-838.
- Schuller, B. et al. (2013). The INTERSPEECH 2013 Computational Paralinguistics Challenge. *Proceedings of INTERSPEECH*.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161-1178.
- McFee, B. et al. (2015). librosa: Audio and music signal analysis in Python. *Proceedings of the 14th Python in Science Conference*.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- De Cheveigné, A., y Kawahara, H. (2002). YIN, a fundamental frequency estimator for speech and music. *JASA*, 111(4), 1917-1930.
''')
