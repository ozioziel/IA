# Parte 2 del generador: secciones 11 a 14
from gen_nb_parte1 import md, code, CELDAS
from pathlib import Path

MODULO = (Path(__file__).parent / 'sonicmood_caracteristicas.py').read_text(encoding='utf-8')

md(r'''
## 11. Ingeniería de características

### 11.1 ¿Por qué ventanas y no la canción completa?

La aplicación final recibirá audio en vivo y tendrá que predecir cada 0.5 segundos usando solo lo que ya sonó. Si entrenamos con características de toda la canción, el modelo aprendería con información que en tiempo real no existe (el futuro de la canción).

Por eso cada ejemplo de entrenamiento será una **ventana móvil**: los últimos `W` segundos de audio antes del instante `t`, con la etiqueta emocional anotada en ese instante `t`.
''')

md(r'''
### 11.2 ¿Podemos usar las características precalculadas de DEAM?

Las características de DEAM son adecuadas para trabajar en el tiempo (una fila cada 0.5 s). Pero para usarlas en la aplicación necesitamos calcular **exactamente** lo mismo sobre audio nuevo. Revisamos:

- El manual dice que se usó openSMILE con el conjunto de la Interspeech 2013 (ComParE), pero no publica el archivo de configuración exacto.
- La librería `opensmile` de Python incluye la versión **ComParE_2016**, con los mismos 130 descriptores pero algunos nombres distintos (por ejemplo `mfcc_sma` en lugar de `pcm_fftMag_mfcc_sma`).
- No se indica cómo se alinearon exactamente las ventanas de 500 ms.
- En 743 canciones se calcularon sobre la canción completa y no sobre el fragmento anotado (sección 9.6), así que no se pueden emparejar con sus anotaciones.

La siguiente celda compara, para algunas canciones alineadas, las características oficiales con las que calcula `opensmile` en Python. Así comprobamos si son reproducibles en vez de suponerlo.
''')

code(r'''
VERIFICAR_OPENSMILE = True
verificacion_opensmile = None

if VERIFICAR_OPENSMILE and rutas_audio:
    try:
        instalar_si_falta('opensmile')
        import opensmile
        smile_lld = opensmile.Smile(feature_set=opensmile.FeatureSet.ComParE_2016,
                                    feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
        smile_delta = opensmile.Smile(feature_set=opensmile.FeatureSet.ComParE_2016,
                                      feature_level=opensmile.FeatureLevel.LowLevelDescriptors_Deltas)
        filas = []
        for sid in sorted(IDS_ALINEADAS & set(rutas_audio))[:3]:
            y44, sr44 = librosa.load(rutas_audio[sid], sr=None, mono=True, duration=45)
            inicio = time.time()
            # openSMILE repite el último cuadro del audio: se quita antes de unir descriptores y deltas
            partes_lld = [s.process_signal(y44, sr44) for s in (smile_lld, smile_delta)]
            lld = pd.concat([x[~x.index.duplicated()] for x in partes_lld], axis=1, join='inner')
            segundos_proceso = time.time() - inicio
            inicio_cuadro = lld.index.get_level_values('start').total_seconds()
            lld.columns = ['pcm_fftMag_' + c if c.startswith('mfcc') else c for c in lld.columns]
            bloques = lld.groupby(np.floor(np.asarray(inicio_cuadro) / 0.5) * 0.5)
            propias = pd.concat([bloques.mean().add_suffix('_amean'), bloques.std().add_suffix('_stddev')], axis=1)
            oficiales = leer_csv_features(sid).set_index('frameTime')
            oficiales.index = (oficiales.index * 2).round() / 2
            comunes = propias.index.intersection(oficiales.index)
            columnas = [c for c in COLUMNAS_DEAM if c in propias.columns]
            for c in columnas:
                a, b = propias.loc[comunes, c], oficiales.loc[comunes, c]
                r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
                filas.append({'song_id': sid, 'columna': c, 'correlacion': r,
                              'error_relativo': float(np.mean(np.abs(a - b)) / (np.mean(np.abs(b)) + 1e-9))})
            print(f'Canción {sid}: {len(comunes)} ventanas comparadas, openSMILE tardó {segundos_proceso:.1f} s')
        verificacion_opensmile = pd.DataFrame(filas)
        print('Correlación mediana entre oficiales y recalculadas:', round(verificacion_opensmile['correlacion'].median(), 3))
        print('Columnas con correlación > 0.95:', f"{(verificacion_opensmile['correlacion'] > 0.95).mean():.1%}")
        print('Error relativo mediano:', round(verificacion_opensmile['error_relativo'].median(), 3))
        display(verificacion_opensmile.groupby('columna')['correlacion'].mean().sort_values().head(10).round(3).to_frame())
    except Exception as e:
        print('No se pudo completar la verificación con opensmile:', e)
''')

md(r'''
**Decisión.** Las características oficiales solo sirven para entrenar con las canciones alineadas, lo que deja fuera a más del 40% del dataset. Además, aunque la correlación sea alta en muchas columnas, si los valores no coinciden casi exactamente (error relativo cercano a 0 en todas), el modelo entrenado con las características oficiales recibiría en tiempo real números con otra escala o alineación. Las características oficiales tampoco incluyen chroma, contraste espectral ni tempo.

Por eso:

1. Usamos las características de DEAM para el **EDA** y como **modelo de referencia**.
2. Para el modelo final calculamos un **conjunto propio de características** desde los MP3, con una función que se usa igual en el entrenamiento y en la aplicación.
''')

md(r'''
### 11.3 Extractor propio de características

Guardamos el extractor en el archivo `sonicmood_caracteristicas.py`. El notebook lo importa y el mismo archivo se exporta con el modelo, así la aplicación usará exactamente el mismo código.

Decisiones principales:

- Audio mono a 22050 Hz.
- Cuadros de 2048 muestras (~93 ms) con un salto de 735 muestras (1/30 s). Con este salto, 0.5 s equivale exactamente a 15 cuadros, así los cuadros de la canción completa y los de una ventana en vivo coinciden.
- `center=False` en todos los cálculos para que ningún cuadro use audio fuera de la ventana.
- No usamos el volumen absoluto (media de RMS ni `mfcc_0`). El volumen depende del micrófono o del reproductor, no de la emoción. Del volumen solo guardamos medidas relativas: desviación, variación y rango dinámico.
''')

code('%%writefile sonicmood_caracteristicas.py\n' + MODULO)

code(r'''
import sonicmood_caracteristicas as smc
importlib.reload(smc)
NOMBRES_CARACTERISTICAS = smc.nombres_caracteristicas()
print('Descriptores por cuadro:', len(smc.NOMBRES_LLD))
print('Características por ventana:', len(NOMBRES_CARACTERISTICAS))
print(NOMBRES_CARACTERISTICAS[:12], '...')
''')

md(r'''
Estas son las características acústicas que pedimos analizar y cómo se obtienen:

| Característica | ¿En DEAM? | En nuestro extractor |
|---|---|---|
| MFCC | Sí (1-14) | `mfcc_1` a `mfcc_13` |
| Energía / RMS / Loudness | Sí (RMS) | Solo medidas relativas del nivel en dB |
| Pitch | Sí (F0) | `pitch_f0` con el algoritmo YIN |
| Centroide espectral | Sí | `centroide` |
| Contraste espectral | No | `contraste_0` a `contraste_6` |
| Ancho de banda espectral | No | `ancho_banda` |
| Chroma | No | `chroma_C` a `chroma_B` |
| Zero Crossing Rate | Sí | `zcr` |
| Frecuencias (graves/medios/agudos) | Parcial (bandas) | `prop_graves`, `prop_medios`, `prop_agudos` |
| Tempo y ritmo | No | `tempo_bpm`, `fuerza_pulso`, `onset` |

Para cada descriptor calculamos en la ventana la **media, desviación, mínimo, máximo y variación temporal** (promedio del cambio entre cuadros).
''')

md(r'''
### 11.4 Extracción de descriptores por canción

Si está nuestro dataset unificado, este paso ya está hecho y solo se lee el resultado.

Si no está, se calculan los descriptores de cada canción y se guardan en la cache por lotes de 200 canciones. Puede tardar cerca de una hora; si Colab se desconecta, continúa desde el último lote guardado.
''')

code(r'''
VERSION_EXTRACTOR = 'v1'

def procesar_cancion(sid, ruta, duracion):
    try:
        y = smc.cargar_audio(str(ruta), duracion=duracion)
        return sid, smc.calcular_lld(y), ''
    except Exception as e:
        return sid, None, str(e)[:120]

lld_por_cancion = {}
for archivo in sorted(CARPETA_CACHE.glob(f'lld_{VERSION_EXTRACTOR}_parte_*.npz')):
    with np.load(archivo) as datos:
        for clave in datos.files:
            lld_por_cancion[int(clave)] = datos[clave]
print('Canciones ya procesadas en cache:', len(lld_por_cancion))

archivo_errores = CARPETA_CACHE / f'errores_extraccion_{VERSION_EXTRACTOR}.csv'
errores_extraccion = pd.read_csv(archivo_errores) if archivo_errores.exists() else pd.DataFrame(columns=['song_id', 'error'])
pendientes = [s for s in canciones_utiles if s not in lld_por_cancion and s not in set(errores_extraccion['song_id'])]
if CARPETA_DATASET is not None:
    pendientes = []                    # las características ya están en el dataset unificado
print('Canciones pendientes:', len(pendientes))

inicio = time.time()
for i in range(0, len(pendientes), 200):
    lote = pendientes[i:i + 200]
    salida = joblib.Parallel(n_jobs=NUCLEOS)(
        joblib.delayed(procesar_cancion)(s, rutas_audio[s], float(ultimo_tiempo[s]) + 1.0) for s in lote)
    nuevos = {str(s): lld for s, lld, error in salida if lld is not None}
    numero = len(list(CARPETA_CACHE.glob(f'lld_{VERSION_EXTRACTOR}_parte_*.npz')))
    np.savez_compressed(CARPETA_CACHE / f'lld_{VERSION_EXTRACTOR}_parte_{numero:03d}.npz', **nuevos)
    lld_por_cancion.update({int(s): v for s, v in nuevos.items()})
    fallidos = pd.DataFrame([{'song_id': s, 'error': e} for s, lld, e in salida if lld is None])
    errores_extraccion = pd.concat([errores_extraccion, fallidos], ignore_index=True)
    errores_extraccion.to_csv(archivo_errores, index=False)
    print(f'  {min(i + 200, len(pendientes))}/{len(pendientes)} canciones ({time.time() - inicio:.0f} s)')

con_caracteristicas = set(metadatos.loc[metadatos['ventanas_5s'] > 0, 'song_id']) if CARPETA_DATASET is not None else set(lld_por_cancion)
canciones_utiles = [s for s in canciones_utiles if s in con_caracteristicas]
print('Canciones con descriptores:', len(canciones_utiles), '| errores de lectura:', len(errores_extraccion))
''')

md(r'''
### 11.5 Construcción de ventanas temporales

Para cada instante anotado `t` tomamos los cuadros que caen completamente en `[t - W, t]`. Así cada ejemplo solo usa audio pasado y presente.

Probamos ventanas de 1, 3, 5 y 10 segundos. Como las anotaciones empiezan en el segundo 15, incluso la ventana de 10 s siempre tiene audio disponible.
''')

code(r'''
VENTANAS = [1, 3, 5, 10]
anotaciones_por_cancion = {sid: g[['tiempo_s', 'valence', 'arousal']].to_numpy()
                           for sid, g in anotaciones.groupby('song_id')}

def ventanas_de_una_cancion(sid, lld, datos, ventana_s, paso_ms):
    n = smc.cuadros_en_ventana(ventana_s)
    filas, meta = [], []
    for t, v, a in datos:
        if int(round(t * 1000)) % paso_ms != 0:
            continue
        k0 = int(round((t - ventana_s) * smc.CUADROS_POR_SEGUNDO))
        if k0 < 0 or k0 + n > len(lld):
            continue
        filas.append(smc.agregar_ventana(lld[k0:k0 + n]))
        meta.append((sid, t, v, a))
    return filas, meta

def construir_tabla(ventana_s, paso_s, canciones):
    if CARPETA_DATASET is not None:
        tabla = pd.read_parquet(CARPETA_DATASET / f'ventanas_{ventana_s}s.parquet',
                                columns=['song_id', 'tiempo_s', 'valence', 'arousal'] + NOMBRES_CARACTERISTICAS)
        en_paso = (tabla['tiempo_s'] * 1000).round().astype(int) % int(paso_s * 1000) == 0
        return tabla[en_paso & tabla['song_id'].isin(canciones)].reset_index(drop=True)
    archivo = CARPETA_CACHE / f'tabla_{VERSION_EXTRACTOR}_v{ventana_s}s_p{int(paso_s * 1000)}ms.parquet'
    if archivo.exists():
        tabla = pd.read_parquet(archivo)
        if set(canciones) <= set(tabla['song_id']):
            return tabla[tabla['song_id'].isin(canciones)].reset_index(drop=True)
    salida = joblib.Parallel(n_jobs=NUCLEOS, batch_size=16)(
        joblib.delayed(ventanas_de_una_cancion)(s, lld_por_cancion[s], anotaciones_por_cancion[s],
                                                ventana_s, int(paso_s * 1000)) for s in canciones)
    filas = [f for fs, _ in salida for f in fs]
    meta = [m for _, ms in salida for m in ms]
    tabla = pd.DataFrame(np.vstack(filas), columns=NOMBRES_CARACTERISTICAS)
    tabla = pd.concat([pd.DataFrame(meta, columns=['song_id', 'tiempo_s', 'valence', 'arousal']), tabla], axis=1)
    tabla['song_id'] = tabla['song_id'].astype(int)
    tabla.to_parquet(archivo)
    return tabla

inicio = time.time()
tabla_5s = construir_tabla(5, 0.5, canciones_utiles)
print(f'Tabla con ventanas de 5 s: {tabla_5s.shape} ({time.time() - inicio:.0f} s)')
display(tabla_5s.iloc[:5, :10])
''')

md(r'''
### 11.6 Características DEAM por ventana (modelo de referencia)

Para comparar en igualdad de condiciones, también resumimos las características oficiales con la misma ventana: promediamos las filas de 500 ms que caen dentro de `[t - W, t)`. Solo usamos las canciones alineadas.
''')

code(r'''
def tabla_deam_por_ventana(ventana_s, canciones):
    n = int(ventana_s * 2)
    partes = []
    for sid, g in features_deam[features_deam['song_id'].isin(canciones)].groupby('song_id'):
        g = g.sort_values('frameTime')
        promedio = g[COLUMNAS_DEAM].rolling(n, min_periods=n).mean()
        promedio.insert(0, 'tiempo_s', (g['frameTime'].to_numpy() * 2).round() / 2 + 0.5)
        promedio.insert(0, 'song_id', sid)
        partes.append(promedio.dropna())
    return pd.concat(partes, ignore_index=True).merge(anotaciones, on=['song_id', 'tiempo_s'])

tabla_deam_5s = tabla_deam_por_ventana(5, sorted(set(canciones_utiles) & IDS_ALINEADAS))
print('Tabla DEAM con ventanas de 5 s:', tabla_deam_5s.shape)
''')

md(r'''
## 12. Construcción de las cuatro clases

Usamos el punto neutral de la escala dinámica (0) como umbral para valencia y activación:

- Valencia ≥ 0 y activación ≥ 0 → **Euforia**
- Valencia < 0 y activación ≥ 0 → **Tensión**
- Valencia < 0 y activación < 0 → **Melancolía**
- Valencia ≥ 0 y activación < 0 → **Serenidad**

Elegimos 0 porque es el centro teórico de la escala. Usar la mediana balancearía las clases, pero cambiaría el significado de "alta" y "baja".
''')

code(r'''
UMBRAL_VALENCIA = 0.0
UMBRAL_ACTIVACION = 0.0
anotaciones['emocion'] = asignar_emocion(anotaciones['valence'], anotaciones['arousal'], UMBRAL_VALENCIA, UMBRAL_ACTIVACION)
tabla_5s['emocion'] = asignar_emocion(tabla_5s['valence'], tabla_5s['arousal'], UMBRAL_VALENCIA, UMBRAL_ACTIVACION)

conteo = anotaciones['emocion'].value_counts().reindex(EMOCIONES)
fig, ax = plt.subplots(figsize=(7, 3.5))
barras = ax.bar(conteo.index, conteo.values, color=PALETA)
for b, v in zip(barras, conteo.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f'{v / conteo.sum():.1%}', ha='center', va='bottom')
ax.set_title('Distribución de las cuatro clases (instantes anotados)'); ax.set_ylabel('Instantes')
plt.show()
print('Razón de desbalance (clase mayor / clase menor):', round(conteo.max() / conteo.min(), 2))
''')

md(r'''
Las clases están desbalanceadas: Euforia tiene muchos más ejemplos que el resto. Un modelo que siempre diga "Euforia" tendría un accuracy engañoso, por eso usaremos también **balanced accuracy** y **F1 macro**.
''')

md(r'''
### 12.1 Instantes cercanos al punto neutral

Un instante con valencia 0.02 queda en "valencia alta", aunque en realidad es casi neutral. Medimos cuántos instantes están dentro de un margen alrededor de 0 en alguna de las dos dimensiones.
''')

code(r'''
filas = []
for margen in [0.02, 0.05, 0.10, 0.15]:
    cerca = (anotaciones['valence'].abs() < margen) | (anotaciones['arousal'].abs() < margen)
    filas.append({'margen': margen, 'instantes_ambiguos': int(cerca.sum()), 'porcentaje': f'{cerca.mean():.1%}'})
display(pd.DataFrame(filas))

MARGEN_NEUTRAL = 0.10
anotaciones['ambiguo'] = (anotaciones['valence'].abs() < MARGEN_NEUTRAL) | (anotaciones['arousal'].abs() < MARGEN_NEUTRAL)
display(pd.crosstab(anotaciones['emocion'], anotaciones['ambiguo'], normalize='index').reindex(EMOCIONES).round(3))
''')

md(r'''
**Estrategia:** no eliminamos los instantes ambiguos. Si los quitáramos, las métricas subirían artificialmente y el modelo no sabría qué hacer con música neutral, que sí aparecerá en la aplicación.

En cambio:

1. Entrenamos con todos los ejemplos.
2. Informamos las métricas de prueba también para el subconjunto "claro" (fuera del margen de 0.10), solo para entender el efecto.
3. En la aplicación, la mezcla de colores según probabilidades suaviza los casos dudosos de forma natural.
''')

md(r'''
## 13. Preprocesamiento

### 13.1 Revisión de las características propias

Antes de entrenar revisamos nulos, infinitos, columnas constantes y correlaciones de nuestras características.
''')

code(r'''
X_revision = tabla_5s[NOMBRES_CARACTERISTICAS]
print('Nulos:', int(X_revision.isna().sum().sum()))
print('Infinitos:', int(np.isinf(X_revision.to_numpy()).sum()))
print('Columnas constantes:', list(X_revision.columns[X_revision.std() == 0]))
print('Filas duplicadas exactas:', int(X_revision.duplicated().sum()))
display(X_revision.describe().T.sample(10, random_state=SEMILLA).round(3))
''')

code(r'''
representativas_propias = ['centroide_media', 'ancho_banda_media', 'contraste_3_media', 'zcr_media',
                           'mfcc_1_media', 'mfcc_2_media', 'chroma_A_media', 'onset_media',
                           'pitch_f0_media', 'prop_graves_media', 'rms_db_desv', 'tempo_bpm', 'fuerza_pulso']
matriz = tabla_5s[representativas_propias + ['valence', 'arousal']].corr()
plt.figure(figsize=(9, 7.5))
sns.heatmap(matriz, cmap='RdBu_r', center=0, annot=True, fmt='.2f', annot_kws={'size': 7})
plt.title('Correlación de características propias con valencia y activación'); plt.show()

fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
for ax, col in zip(axes, ['centroide_media', 'onset_media', 'rms_db_desv', 'tempo_bpm']):
    sns.boxplot(data=tabla_5s, x='emocion', y=col, order=EMOCIONES, palette=PALETA, ax=ax, fliersize=1)
    ax.set_title(col); ax.set_xlabel(''); ax.tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.show()
''')

md(r'''
Las cajas muestran si una característica cambia entre emociones. Si las cajas de Euforia y Tensión (activación alta) están por encima de las de Melancolía y Serenidad, esa característica ayuda a separar la activación. Separar la valencia suele ser más difícil.
''')

md(r'''
### 13.2 Transformaciones

Usamos un `Pipeline` para aplicar siempre las mismas transformaciones, en el mismo orden:

1. `SimpleImputer(median)`: por seguridad, si en tiempo real algún valor saliera nulo.
2. `VarianceThreshold`: elimina columnas constantes.
3. `StandardScaler`: normalizamos los datos porque las características tienen escalas diferentes (por ejemplo Hz y proporciones).

Todas se ajustan **solo con el conjunto de entrenamiento** dentro del pipeline.

Las etiquetas se codifican con `LabelEncoder`. Para el desbalance usamos `class_weight='balanced'` en los modelos que lo permiten y sobremuestreo solo del entrenamiento en la red neuronal.
''')

code(r'''
def crear_pipeline(modelo):
    return Pipeline([('imputador', SimpleImputer(strategy='median')),
                     ('varianza', VarianceThreshold(0.0)),
                     ('escalador', StandardScaler()),
                     ('modelo', modelo)])

codificador = LabelEncoder().fit(EMOCIONES)
CLASES = list(codificador.classes_)
COLORES_CLASES = [COLORES[c] for c in CLASES]
N_CLASES = len(CLASES)
print('Orden de las clases en el modelo:', dict(enumerate(CLASES)))
''')

md(r'''
## 14. División de entrenamiento, validación y prueba

Separamos las canciones para evitar que el modelo memorice fragmentos de una misma canción. Si una canción tuviera ventanas en entrenamiento y en prueba, el modelo vería casi el mismo audio en ambos lados (las ventanas se solapan) y las métricas serían falsamente altas.

Dividimos en 70% / 15% / 15%, buscando que cada parte tenga la misma proporción de emociones y de canciones completas. Además, estas canciones forman un mismo **grupo** y siempre caen juntas en la misma partición:

- Las del mismo **artista** (sección 9.11).
- Las canciones repetidas que encontramos en el EDA (sección 9.7).

Los grupos también se respetan en la validación cruzada.

La división está guardada en el dataset (`canciones.csv`), así que siempre es la misma. Para elegirla se sortearon los grupos 20 000 veces y se tomó el sorteo más equilibrado en cantidad de canciones y de instantes de cada emoción. Solo se miraron las etiquetas, nunca resultados de modelos.

Si no está el dataset, se usa `StratifiedGroupKFold` con 20 partes de ~5%: 3 para prueba, 3 para validación y 14 para entrenamiento.
''')

code(r'''
info_canciones = (tabla_5s.groupby('song_id')['emocion'].agg(lambda s: s.value_counts().index[0])
                  .rename('emocion_dominante').reset_index())
info_canciones['tipo'] = np.where(info_canciones['song_id'] > 2000, 'completa', 'fragmento')
if metadatos is not None:
    info_canciones = info_canciones.merge(metadatos[['song_id', 'artista', 'grupo', 'particion']], on='song_id')
else:
    # Sin metadatos solo podemos agrupar las canciones repetidas
    info_canciones['grupo'] = info_canciones['song_id'].map(grupo_cancion).fillna(info_canciones['song_id']).astype(int)
    info_canciones['particion'] = 'entrenamiento'
    estrato = info_canciones['emocion_dominante'] + '_' + info_canciones['tipo']
    divisor = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMILLA)
    for i, (_, indices) in enumerate(divisor.split(info_canciones, estrato, info_canciones['grupo'])):
        if i < 6:
            info_canciones.loc[indices, 'particion'] = 'prueba' if i < 3 else 'validación'

GRUPO = dict(zip(info_canciones['song_id'], info_canciones['grupo']))
assert (info_canciones.groupby('grupo')['particion'].nunique() == 1).all(), 'Un grupo quedó en dos particiones'
canciones_ent = info_canciones[info_canciones['particion'] == 'entrenamiento']
canciones_val = info_canciones[info_canciones['particion'] == 'validación']
canciones_prueba = info_canciones[info_canciones['particion'] == 'prueba']
ids_ent, ids_val, ids_prueba = set(canciones_ent['song_id']), set(canciones_val['song_id']), set(canciones_prueba['song_id'])

assert not (ids_ent & ids_val) and not (ids_ent & ids_prueba) and not (ids_val & ids_prueba)
print('Canciones o grupos (artista) compartidos entre particiones: 0')
print('Canciones -> entrenamiento:', len(ids_ent), '| validación:', len(ids_val), '| prueba:', len(ids_prueba))

def particion(sid):
    return 'entrenamiento' if sid in ids_ent else ('validación' if sid in ids_val else 'prueba')

resumen_particion = tabla_5s.assign(particion=tabla_5s['song_id'].map(particion))
display(pd.crosstab(resumen_particion['particion'], resumen_particion['emocion'], normalize='index')[EMOCIONES].round(3))
display(resumen_particion.groupby('particion').agg(ventanas=('song_id', 'size'), canciones=('song_id', 'nunique')))
''')

md(r'''
La tabla permite comprobar que las proporciones de cada emoción son parecidas en las tres particiones.

Las ventanas consecutivas (cada 0.5 s) se solapan casi por completo. Para entrenar usamos una ventana por segundo, lo que reduce la redundancia y el tiempo de cómputo. Para validar y probar usamos todas las ventanas cada 0.5 s, igual que en la aplicación.
''')
