def parche(archivo, cambios):
    s=open(archivo,encoding='utf-8').read()
    for a,b in cambios:
        assert s.count(a)==1,(archivo,s.count(a),a[:80]); s=s.replace(a,b)
    open(archivo,'w',encoding='utf-8',newline='\n').write(s)
def entre(archivo,a,b,nuevo):
    s=open(archivo,encoding='utf-8').read(); assert s.count(a)==1,a; i=s.index(a); j=s.index(b,i)
    open(archivo,'w',encoding='utf-8',newline='\n').write(s[:i]+nuevo+s[j:])

parche('gen_nb_parte1.py',[
("**No hace falta subirlo a mano:** la celda de descarga lo obtiene de la página oficial.\n",
"""**Los archivos de DEAM no hace falta subirlos a mano:** la celda de descarga los obtiene de la página oficial.

Lo único que conviene subir es **`SonicMood_Dataset.zip`**, nuestro dataset ya unido y procesado (panel de archivos de Colab o `MyDrive/SonicMood`). Si no está, el notebook lo vuelve a calcular desde los audios, pero tarda cerca de una hora.
"""),
("""            descargar(URL_DEAM + nombre, destino)
''')
""","""            descargar(URL_DEAM + nombre, destino)
''')

md(r'''
### Dataset unificado

`SonicMood_Dataset.zip` se creó con el script `crear_dataset.py`. Une por `song_id` las anotaciones, las características calculadas desde los MP3 y los metadatos (artista, título y género).
''')

code(r'''
def localizar_dataset():
    for base in [CARPETA_DATOS, CARPETA_DRIVE, Path('/content'), Path('.')]:
        if base is None:
            continue
        if (base / 'dataset_sonicmood' / 'canciones.csv').exists():
            return base / 'dataset_sonicmood'
        if (base / 'SonicMood_Dataset.zip').exists():
            zipfile.ZipFile(base / 'SonicMood_Dataset.zip').extractall(CARPETA_TRABAJO)
            return CARPETA_TRABAJO / 'dataset_sonicmood'
    return None

CARPETA_DATASET = localizar_dataset()
if CARPETA_DATASET is not None:
    metadatos = pd.read_csv(CARPETA_DATASET / 'canciones.csv')
    print('Dataset unificado encontrado:', len(metadatos), 'canciones')
    display(metadatos.head())
else:
    metadatos = None
    print('No se encontró SonicMood_Dataset.zip: las características se calcularán desde los audios (cerca de 1 hora).')
''')
"""),
("corresponden a un fragmento de 45 s tomado de un punto que no conocemos.","corresponden a un fragmento de 45 s que empieza en otro punto de la canción."),
("Los MP3 no son iguales: son fragmentos distintos de la misma canción, y por eso sus anotaciones también cambian. No las eliminamos, pero","Los MP3 no son iguales: son fragmentos distintos, y por eso sus anotaciones también cambian. En tres de los cuatro pares los metadatos indican artistas distintos, lo que sugiere un error en el propio DEAM. No las eliminamos, pero"),
("""md(r'''
### 9.11 Evolución temporal de las emociones
''')
""","""md(r'''
### 9.11 Artistas y géneros

Revisamos los metadatos. Nos interesa saber si hay artistas repetidos, porque sus canciones se parecen entre sí, y si la emoción cambia según el género.
''')

code(r'''
if metadatos is not None:
    por_artista = metadatos['artista'].str.lower().value_counts()
    print('Artistas distintos:', len(por_artista))
    print('Canciones cuyo artista tiene más de una canción:', int(por_artista[por_artista > 1].sum()), 'de', len(metadatos))

    # La edición 2013 tiene un solo género por canción; en 2014 vienen varios combinados
    genero_2013 = metadatos[metadatos['edicion'] == 2013]
    composicion = pd.crosstab(genero_2013['genero'], genero_2013['emocion_dominante'], normalize='index')[EMOCIONES]
    composicion.sort_values('Euforia').plot.barh(stacked=True, color=PALETA, figsize=(9, 4), width=0.75)
    plt.title('Emoción dominante según el género (edición 2013)'); plt.xlabel('Proporción de canciones'); plt.ylabel('')
    plt.legend(bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()
''')

md(r'''
Muchas canciones comparten artista. Si un artista estuviera en entrenamiento y en prueba, el modelo podría reconocer su estilo o la mezcla del disco en lugar de la emoción. Por eso dividiremos los datos por artista.
''')

md(r'''
### 9.12 Evolución temporal de las emociones
''')
"""),
("### 9.13 Forma de onda y espectrograma","### 9.14 Forma de onda y espectrograma"),
("### 9.12 Características acústicas: varianza","### 9.13 Características acústicas: varianza"),
])

parche('gen_nb_parte2.py',[
("""Calculamos los descriptores de cada canción una sola vez y los guardamos en la cache por lotes de 200 canciones. Si Colab se desconecta, al volver a ejecutar se continúa desde el último lote guardado.

En Colab, este paso puede tardar entre 20 y 40 minutos la primera vez.
""","""Si está nuestro dataset unificado, este paso ya está hecho y solo se lee el resultado.

Si no está, se calculan los descriptores de cada canción y se guardan en la cache por lotes de 200 canciones. Puede tardar cerca de una hora; si Colab se desconecta, continúa desde el último lote guardado.
"""),
("pendientes = [s for s in canciones_utiles if s not in lld_por_cancion and s not in set(errores_extraccion['song_id'])]\n",
"""pendientes = [s for s in canciones_utiles if s not in lld_por_cancion and s not in set(errores_extraccion['song_id'])]
if CARPETA_DATASET is not None:
    pendientes = []                    # las características ya están en el dataset unificado
"""),
("canciones_utiles = [s for s in canciones_utiles if s in lld_por_cancion]\n",
"""con_caracteristicas = set(metadatos['song_id']) if CARPETA_DATASET is not None else set(lld_por_cancion)
canciones_utiles = [s for s in canciones_utiles if s in con_caracteristicas]
"""),
("def construir_tabla(ventana_s, paso_s, canciones):\n","""def construir_tabla(ventana_s, paso_s, canciones):
    if CARPETA_DATASET is not None:
        tabla = pd.read_parquet(CARPETA_DATASET / f'ventanas_{ventana_s}s.parquet',
                                columns=['song_id', 'tiempo_s', 'valence', 'arousal'] + NOMBRES_CARACTERISTICAS)
        en_paso = (tabla['tiempo_s'] * 1000).round().astype(int) % int(paso_s * 1000) == 0
        return tabla[en_paso & tabla['song_id'].isin(canciones)].reset_index(drop=True)
"""),
])
entre('gen_nb_parte2.py',"Dividimos por canción (70% / 15% / 15%)","''')\n\ncode(","""Dividimos en 70% / 15% / 15%, estratificando por la emoción más frecuente de la canción y por su tipo (fragmento o canción completa). Además, estas canciones forman un mismo **grupo** y siempre caen juntas en la misma partición:

- Las del mismo **artista** (sección 9.11).
- Las canciones repetidas que encontramos en el EDA (sección 9.7).

Los grupos también se respetan en la validación cruzada.

Para dividir usamos `StratifiedGroupKFold` con 20 partes de ~5%: 3 para prueba, 3 para validación y 14 para entrenamiento. La división está guardada en el dataset para que siempre sea la misma.
""")
entre('gen_nb_parte2.py',"info_canciones['estrato'] =","ids_ent, ids_val, ids_prueba =","""if metadatos is not None:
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
""")
parche('gen_nb_parte2.py',[
("print('Canciones compartidas entre particiones: 0')","print('Canciones o grupos (artista) compartidos entre particiones: 0')"),
("Las proporciones de cada emoción son parecidas en las tres particiones, por lo que la validación y la prueba representan bien al entrenamiento.","La tabla permite comprobar que las proporciones de cada emoción son parecidas en las tres particiones."),
])
parche('gen_nb_parte4.py',[
("- Usar los metadatos de DEAM para separar también por artista.\n",""),
("solo las anotaciones" if False else "## 25. Limitaciones y posibles mejoras","## 25. Limitaciones y posibles mejoras"),
])
