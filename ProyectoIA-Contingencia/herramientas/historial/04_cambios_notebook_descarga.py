import re
def parche(archivo, cambios):
    s=open(archivo,encoding='utf-8').read()
    for a,b in cambios:
        assert s.count(a)==1,(archivo,s.count(a),a[:70]); s=s.replace(a,b)
    open(archivo,'w',encoding='utf-8',newline='\n').write(s)

parche('gen_nb_parte1.py',[
("""Aquí se configuran las carpetas. En Colab se usa Google Drive para guardar los datos y los resultados intermedios, así no se vuelven a calcular en cada sesión.

Coloca en `CARPETA_DATOS` los archivos `DEAM_Annotations.zip`, `features.zip` y `DEAM_audio.zip` (o sus carpetas ya descomprimidas).
""","""En Colab, el dataset se guarda en el almacenamiento temporal (`/content/DEAM`). **No hace falta subirlo a mano:** la celda de descarga lo obtiene de la página oficial.

El almacenamiento temporal se borra al cerrar la sesión. Por eso usamos Google Drive solo para guardar los resultados intermedios (cache), que son los que más tardan en calcularse. Si no quieres usar Drive, cambia `USAR_GOOGLE_DRIVE` a `False`.
"""),
("""    drive.mount('/content/drive')
    carpeta_por_defecto = '/content/drive/MyDrive/SonicMood'
elif EN_COLAB:
    carpeta_por_defecto = '/content'
else:
    carpeta_por_defecto = '.'
""","""    drive.mount('/content/drive')
    CARPETA_DRIVE = Path('/content/drive/MyDrive/SonicMood')
else:
    CARPETA_DRIVE = None
carpeta_por_defecto = '/content/DEAM' if EN_COLAB else '.'
"""),
("os.environ.get('SONICMOOD_CACHE', CARPETA_DATOS / 'cache_sonicmood'))","os.environ.get('SONICMOOD_CACHE', (CARPETA_DRIVE or CARPETA_DATOS) / 'cache_sonicmood'))"),
("for carpeta in [CARPETA_CACHE, CARPETA_TRABAJO, CARPETA_SALIDA]:","for carpeta in [CARPETA_DATOS, CARPETA_CACHE, CARPETA_TRABAJO, CARPETA_SALIDA]:"),
("""print('Modo rápido:', MODO_RAPIDO)
''')
""","""print('Modo rápido:', MODO_RAPIDO)
''')

md(r'''
### Descarga del dataset

Descargamos los tres archivos (unos 2 GB) desde la página oficial de DEAM. Si ya están en la carpeta de datos, no se vuelven a descargar. Si los subiste a `MyDrive/SonicMood`, se copian desde ahí.
''')

code(r'''
import urllib.request

DESCARGAR_DATASET = EN_COLAB      # en una computadora local se usan los archivos que ya están en la carpeta
URL_DEAM = 'https://cvml.unige.ch/databases/DEAM/'

def descargar(url, destino):
    temporal = destino.with_name(destino.name + '.part')
    with urllib.request.urlopen(url, timeout=120) as respuesta, open(temporal, 'wb') as salida:
        total, leido, aviso = int(respuesta.headers['Content-Length']), 0, 0
        while bloque := respuesta.read(1 << 20):
            salida.write(bloque)
            leido += len(bloque)
            if leido / total >= aviso:
                print(f'  {leido / total:4.0%} de {total / 1e6:.0f} MB')
                aviso += 0.25
    assert leido == total, 'La descarga quedó incompleta, vuelve a ejecutar esta celda.'
    temporal.rename(destino)          # solo toma el nombre final si se descargó completo

if DESCARGAR_DATASET:
    for nombre in ['DEAM_Annotations.zip', 'features.zip', 'DEAM_audio.zip']:
        destino = CARPETA_DATOS / nombre
        if destino.exists():
            print(nombre, 'ya está disponible.')
        elif CARPETA_DRIVE and (CARPETA_DRIVE / nombre).exists():
            print('Copiando', nombre, 'desde Drive...')
            shutil.copy(CARPETA_DRIVE / nombre, destino)
        else:
            print('Descargando', nombre, '...')
            descargar(URL_DEAM + nombre, destino)
''')
"""),
("""    plt.title('Correspondencia audio - características'); plt.show()
""","""    plt.title('Correspondencia audio - características'); plt.show()

    # Solo son comparables en el tiempo si ambas duraciones coinciden (tolerancia de 3 s)
    alineada = (cruce['duracion_s'] - cruce['tiempo_max']).abs() <= 3
    IDS_ALINEADAS = set(cruce.loc[alineada, 'song_id'])
    print('Canciones con características oficiales alineadas con el MP3:', len(IDS_ALINEADAS), 'de', len(cruce))
"""),
("""Si los puntos están sobre la diagonal, las características de openSMILE se calcularon sobre el mismo audio que tenemos. Esto confirma que las anotaciones, las características y los MP3 usan el mismo eje de tiempo.
""","""Los puntos sobre la diagonal son canciones cuyas características oficiales y MP3 duran lo mismo. Los puntos por encima revelan un problema: en 743 canciones (todas con `song_id` hasta 1000) las características se calcularon sobre la **canción completa**, mientras que el MP3 y las anotaciones corresponden a un fragmento de 45 s tomado de un punto que no conocemos.

En esas canciones, el segundo 20 de las características no es el segundo 20 de las anotaciones. Por eso, cuando comparamos las características oficiales con las anotaciones usamos solo las canciones alineadas. Nuestras características no tienen este problema porque se calculan desde el mismo MP3 que escucharon los anotadores.
"""),
("""Al comparar la "huella" acústica promedio encontramos canciones repetidas con distinto `song_id`: tienen exactamente las mismas características. Aun así, sus anotaciones estáticas no son iguales, porque las anotaron personas distintas. Esto es otra muestra de la subjetividad. No las eliminamos, pero""","""Al comparar la "huella" acústica promedio encontramos canciones repetidas con distinto `song_id`: sus características oficiales, calculadas sobre la canción completa, son idénticas. Los MP3 no son iguales: son fragmentos distintos de la misma canción, y por eso sus anotaciones también cambian. No las eliminamos, pero"""),
("""features_con_etiqueta = features_con_etiqueta.merge(anotaciones, on=['song_id', 'tiempo_s'])
""","""features_con_etiqueta = features_con_etiqueta[features_con_etiqueta['song_id'].isin(IDS_ALINEADAS)]   # ver sección 9.6
features_con_etiqueta = features_con_etiqueta.merge(anotaciones, on=['song_id', 'tiempo_s'])
"""),
])
parche('gen_nb_parte2.py',[
("- No se indica cómo se alinearon exactamente las ventanas de 500 ms.\n","- No se indica cómo se alinearon exactamente las ventanas de 500 ms.\n- En 743 canciones se calcularon sobre la canción completa y no sobre el fragmento anotado (sección 9.6), así que no se pueden emparejar con sus anotaciones.\n"),
("La siguiente celda compara, para algunas canciones,","La siguiente celda compara, para algunas canciones alineadas,"),
("for sid in sorted(set(rutas_audio) & ids_features)[:3]:","for sid in sorted(IDS_ALINEADAS)[:3]:"),
("**Decisión.** Aunque la correlación","**Decisión.** Las características oficiales solo sirven para entrenar con las canciones alineadas, lo que deja fuera a más del 40% del dataset. Además, aunque la correlación"),
("con otra escala o alineación. Además, las características oficiales no incluyen","con otra escala o alineación. Las características oficiales tampoco incluyen"),
("promediamos las filas de 500 ms que caen dentro de `[t - W, t)`.","promediamos las filas de 500 ms que caen dentro de `[t - W, t)`. Solo usamos las canciones alineadas."),
("tabla_deam_por_ventana(5, canciones_utiles)","tabla_deam_por_ventana(5, sorted(set(canciones_utiles) & IDS_ALINEADAS))"),
])
s=open('gen_nb_parte3.py',encoding='utf-8').read()
i=s.index("X_e, y_e, _ = preparar_xy(tabla_deam_5s"); j=s.index("comparacion_ventanas = pd.DataFrame(comparacion_ventanas)")
s=s[:i]+"""# Comparación justa con las características oficiales: mismas canciones (alineadas), misma ventana y mismo modelo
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

"""+s[j:]
open('gen_nb_parte3.py','w',encoding='utf-8',newline='\n').write(s)
parche('gen_nb_parte3.py',[
("""referencia = comparacion_ventanas.query('caracteristicas != "Propias (librosa)"')['f1_macro'].iloc[0]
plt.axhline(referencia, color='gray', ls='--', label='Oficiales DEAM (5 s)')
""",""),
("label='Propias')",")"),("plt.title('Efecto del tamaño de ventana'); plt.legend(); plt.show()","plt.title('Efecto del tamaño de ventana'); plt.show()"),
("La línea gris permite comparar nuestras características con las oficiales de DEAM. Si","La primera tabla compara nuestras características con las oficiales de DEAM usando las mismas canciones. Si"),
])
