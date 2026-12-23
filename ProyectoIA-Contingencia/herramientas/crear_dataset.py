"""Une los datos de DEAM en un solo dataset listo para entrenar (SonicMood).

Une tres fuentes usando `song_id`:
  1. Anotaciones dinámicas de valencia y activación (cada 0.5 s).
  2. Audio MP3 -> 215 características por ventana (sonicmood_caracteristicas.py).
  3. Metadatos: artista, título y género.

El audio se lee de DEAM_audio.zip si está en la carpeta del proyecto. Si no está, se lee por partes
desde la página oficial, directo a memoria, sin guardar los MP3 (el disco tenía poco espacio).

Uso:  python herramientas/crear_dataset.py [--procesos 2] [--limite 20] [--conservar-partes]
Si se interrumpe, al ejecutarlo otra vez continúa desde el último lote guardado.
"""
import argparse, csv, io, re, shutil, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'herramientas'))
import sonicmood_caracteristicas as smc  # noqa: E402

URL_DEAM = 'https://cvml.unige.ch/databases/DEAM/'
ANOTACIONES = RAIZ / 'datos' / 'annotations' / 'annotations averaged per song' / 'dynamic (per second annotations)'
METADATOS = RAIZ / 'datos' / 'metadata'
SALIDA = RAIZ / 'dataset_sonicmood'
PARTES = SALIDA / '_partes'
VENTANAS = [1, 3, 5, 10]
CANCIONES_POR_LOTE = 40
SEMILLA = 42
EMOCIONES = ['Euforia', 'Tensión', 'Melancolía', 'Serenidad']


# ---------------------------------------------------------------- 1. anotaciones
def cargar_anotaciones():
    def largo(dim):
        t = pd.read_csv(ANOTACIONES / f'{dim}.csv').melt('song_id', var_name='columna', value_name=dim).dropna()
        t['tiempo_s'] = t.pop('columna').str.extract(r'(\d+)ms')[0].astype(int) / 1000
        return t
    union = largo('valence').merge(largo('arousal'), on=['song_id', 'tiempo_s'], how='outer')
    completas = union.dropna().sort_values(['song_id', 'tiempo_s']).reset_index(drop=True)
    print(f'Anotaciones: {len(union)} instantes, {len(union) - len(completas)} eliminados por nulos')
    return completas


def asignar_emocion(v, a):
    return np.select([(v >= 0) & (a >= 0), (v < 0) & (a >= 0), (v < 0) & (a < 0)],
                     ['Euforia', 'Tensión', 'Melancolía'], default='Serenidad')


# ---------------------------------------------------------------- 2. metadatos
def cargar_metadatos():
    if not METADATOS.exists():
        datos = urllib.request.urlopen(URL_DEAM + 'metadata.zip', timeout=60).read()
        METADATOS.mkdir(parents=True)
        with zipfile.ZipFile(io.BytesIO(datos)) as z:
            for anio in (2013, 2014, 2015):
                (METADATOS / f'metadata_{anio}.csv').write_bytes(z.read(f'metadata/metadata_{anio}.csv'))
    # Cada edición usa columnas distintas: (artista, título, género, inicio del fragmento)
    columnas = {2013: (2, 3, 6, 4), 2014: (1, 3, 4, None), 2015: (3, 2, 5, None)}
    filas = []
    for anio, (i_art, i_tit, i_gen, i_ini) in columnas.items():
        with open(METADATOS / f'metadata_{anio}.csv', encoding='utf-8', newline='') as f:
            for r in list(csv.reader(f))[1:]:
                r = [x.strip() for x in r]
                if not r or not r[0].isdigit():
                    continue
                inicio = np.nan
                if i_ini is not None:                       # "0.48" = 0 min 48 s; "1.4" = 1 min 40 s
                    minutos, _, segundos = r[i_ini].partition('.')
                    inicio = int(minutos) * 60 + int(segundos.ljust(2, '0'))
                filas.append({'song_id': int(r[0]), 'edicion': anio, 'artista': re.sub(r'\s+', ' ', r[i_art]),
                              'titulo': re.sub(r'\s+', ' ', r[i_tit]), 'genero': r[i_gen], 'inicio_fragmento_s': inicio})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------- 3. audio
class ArchivoRemoto(io.RawIOBase):
    """Permite abrir un zip remoto leyendo solo las partes necesarias."""
    def __init__(self, url):
        self.url, self.pos, self.bytes_leidos = url, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            self.total = int(r.headers['Content-Length'])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, desplazamiento, desde=0):
        self.pos = {0: 0, 1: self.pos, 2: self.total}[desde] + desplazamiento
        return self.pos

    def rango(self, a, b):
        for intento in range(6):
            try:
                pedido = urllib.request.Request(self.url, headers={'Range': f'bytes={a}-{b}'})
                with urllib.request.urlopen(pedido, timeout=90) as r:
                    datos = r.read()
                if r.status == 206 and len(datos) == b - a + 1:
                    self.bytes_leidos += len(datos)
                    return datos
            except OSError as e:
                print('  reintento de red:', e, flush=True)
            time.sleep(5 * (intento + 1))
        raise RuntimeError('No se pudo leer el audio remoto')

    def readinto(self, b):
        if self.pos >= self.total or not len(b):
            return 0
        datos = self.rango(self.pos, min(self.total, self.pos + len(b)) - 1)
        b[:len(datos)] = datos
        self.pos += len(datos)
        return len(datos)


def abrir_audio(bloque=8 << 20):
    local = RAIZ / 'DEAM_audio.zip'
    if local.exists():
        print('Audio: zip local')
        return zipfile.ZipFile(local)
    print('Audio: lectura remota desde la página oficial (no se guardan los MP3)')
    return zipfile.ZipFile(io.BufferedReader(ArchivoRemoto(URL_DEAM + 'DEAM_audio.zip'), bloque))


def revisar_mp3(mp3):
    """Duración, frecuencia de muestreo y canales del archivo original."""
    info = sf.info(io.BytesIO(mp3))
    return {'duracion_s': round(info.duration, 2), 'frecuencia_hz': info.samplerate, 'canales': info.channels}


def procesar_cancion(sid, mp3, anot):
    """Un MP3 -> por cada ventana, la matriz de características de cada instante anotado."""
    try:
        info = revisar_mp3(mp3)
        y = smc.cargar_audio(io.BytesIO(mp3), duracion=float(anot[-1, 0]) + 1.0)
        lld = smc.calcular_lld(y)
    except Exception as e:
        return sid, None, {'error': f'{type(e).__name__}: {e}'[:150]}
    salida = {}
    for w in VENTANAS:
        n = smc.cuadros_en_ventana(w)
        meta, filas = [], []
        for t, v, a in anot:
            k0 = int(round((t - w) * smc.CUADROS_POR_SEGUNDO))
            if k0 >= 0 and k0 + n <= len(lld):
                meta.append((t, v, a))
                filas.append(smc.agregar_ventana(lld[k0:k0 + n]))
        if filas:
            salida[w] = (np.array(meta), np.vstack(filas))
    return sid, salida, {**info, 'error': ''}


def compactar(tabla):
    """Parquet con las características a 14 bits de mantisa (error relativo máximo 0.003 %): ocupa la mitad."""
    for c in smc.nombres_caracteristicas():
        bits = tabla[c].to_numpy(dtype='float32').view('uint32')
        tabla[c] = ((bits + (1 << 8)) >> 9 << 9).view('float32')
    return pa.Table.from_pandas(tabla, preserve_index=False)


OPCIONES_PARQUET = dict(compression='zstd', use_dictionary=['particion', 'emocion'],
                        use_byte_stream_split=smc.nombres_caracteristicas())


# ---------------------------------------------------------------- 4. grupos y particiones
def agregar_grupos_y_particion(canciones, anot):
    """Canciones del mismo artista o con características oficiales idénticas forman un grupo."""
    canciones = canciones.copy()
    clave = canciones['artista'].str.lower()
    grupo = canciones.groupby(clave)['song_id'].transform('min')
    padre = dict(zip(canciones['song_id'], grupo))
    for a, b in [(175, 536), (296, 706), (390, 758), (631, 893)]:      # pares hallados en el EDA (sección 9.7)
        ga, gb = padre[a], padre[b]
        padre = {s: (min(ga, gb) if g in (ga, gb) else g) for s, g in padre.items()}
    canciones['grupo'] = canciones['song_id'].map(padre)

    emocion = anot.assign(e=asignar_emocion(anot['valence'], anot['arousal'])).groupby('song_id')['e']
    canciones['emocion_dominante'] = canciones['song_id'].map(emocion.agg(lambda s: s.value_counts().index[0]))
    canciones['tipo'] = np.where(canciones['edicion'] == 2015, 'completa', 'fragmento')
    # Cantidades por grupo: instantes de cada emoción, canciones y canciones completas
    conteo = emocion.value_counts().unstack(fill_value=0)[EMOCIONES].reindex(canciones['song_id'])
    por_grupo = conteo.assign(canciones=1, completas=(canciones['tipo'] == 'completa').to_numpy())
    por_grupo = por_grupo.groupby(canciones['grupo'].to_numpy()).sum()
    valores, total = por_grupo.to_numpy(float), por_grupo.to_numpy(float).sum(0)

    # Se sortean los grupos 20 000 veces: los primeros forman la prueba (~15% de las canciones), los siguientes
    # la validación (~15%) y el resto el entrenamiento (~70%). Se queda el sorteo más equilibrado.
    # Solo se miran etiquetas y cantidades, nunca resultados de modelos.
    azar = np.random.default_rng(SEMILLA)
    mejor = (np.inf, None, None, None)
    for _ in range(20000):
        orden = azar.permutation(len(valores))
        acumulado = valores[orden].cumsum(0)
        a, b = np.searchsorted(acumulado[:, 4], [0.15 * total[4], 0.30 * total[4]])
        prueba, validacion = acumulado[a], acumulado[b] - acumulado[a]
        costo = max(np.abs(p / total - 0.15).max() for p in (prueba, validacion))
        if costo < mejor[0]:
            mejor = (costo, orden, a, b)
    costo, orden, a, b = mejor
    print(f'División: cada partición tiene 15% de todo, con una diferencia máxima de {costo * 100:.1f} puntos')
    nombre = np.full(len(valores), 'entrenamiento', dtype=object)
    nombre[orden[:a + 1]], nombre[orden[a + 1:b + 1]] = 'prueba', 'validación'
    canciones['particion'] = canciones['grupo'].map(dict(zip(por_grupo.index, nombre)))
    assert (canciones.groupby('grupo')['particion'].nunique() == 1).all()
    return canciones


# ---------------------------------------------------------------- programa principal
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--procesos', type=int, default=2)
    p.add_argument('--limite', type=int, default=0, help='procesar solo N canciones (prueba)')
    p.add_argument('--conservar-partes', action='store_true', help='no borrar los archivos temporales')
    args = p.parse_args()
    PARTES.mkdir(parents=True, exist_ok=True)
    inicio = time.time()

    anot = cargar_anotaciones()
    canciones = cargar_metadatos().merge(anot.groupby('song_id').size().rename('instantes'), on='song_id')
    assert len(canciones) == anot['song_id'].nunique(), 'Hay canciones anotadas sin metadatos'
    canciones = agregar_grupos_y_particion(canciones, anot)
    anot_por = {s: g[['tiempo_s', 'valence', 'arousal']].to_numpy() for s, g in anot.groupby('song_id')}

    audio = abrir_audio()
    miembros = {int(Path(i.filename).stem): i for i in audio.infolist() if i.filename.lower().endswith('.mp3')}
    sin_audio = sorted(set(canciones['song_id']) - set(miembros))
    print('Canciones anotadas:', len(canciones), '| sin audio:', sin_audio)

    # Se procesa en el orden del zip para leer el audio de forma continua
    orden = sorted((s for s in canciones['song_id'] if s in miembros), key=lambda s: miembros[s].header_offset)
    if args.limite:
        orden = orden[:args.limite]
    lotes = [orden[i:i + CANCIONES_POR_LOTE] for i in range(0, len(orden), CANCIONES_POR_LOTE)]

    def pendiente(k):
        marca = PARTES / f'registro_{k:03d}.csv'
        return not (marca.exists() and set(pd.read_csv(marca)['song_id']) == set(lotes[k]))

    # Dos hilos adelantan la descarga de los lotes siguientes mientras se calculan las características
    hilo = threading.local()

    def leer_lote(k):
        if not hasattr(hilo, 'zip'):
            hilo.zip = abrir_audio()
        return [hilo.zip.read(miembros[s]) for s in lotes[k]]   # zipfile comprueba el CRC de cada archivo

    faltan = [k for k in range(len(lotes)) if pendiente(k)]
    print('Lotes por procesar:', len(faltan), 'de', len(lotes), flush=True)
    with joblib.Parallel(n_jobs=args.procesos) as paralelo, ThreadPoolExecutor(2) as descargas:
        en_camino = {k: descargas.submit(leer_lote, k) for k in faltan[:3]}
        for n, k in enumerate(faltan):
            lote, marca = lotes[k], PARTES / f'registro_{k:03d}.csv'
            mp3 = en_camino.pop(k).result()
            if shutil.disk_usage(RAIZ).free < 50e6:
                descargas.shutdown(wait=False, cancel_futures=True)
                raise SystemExit('Queda muy poco disco. Libera espacio y vuelve a ejecutar: se continúa donde quedó.')
            if n + 3 < len(faltan):
                en_camino[faltan[n + 3]] = descargas.submit(leer_lote, faltan[n + 3])
            res = paralelo(joblib.delayed(procesar_cancion)(s, m, anot_por[s]) for s, m in zip(lote, mp3))
            for w in VENTANAS:
                buenos = [(s, r[w]) for s, r, _ in res if r and w in r]
                meta = np.vstack([np.column_stack([np.full(len(m), s), m]) for s, (m, _) in buenos])
                tabla = pd.DataFrame(np.vstack([x for _, (_, x) in buenos]), columns=smc.nombres_caracteristicas())
                tabla.insert(0, 'arousal', meta[:, 3]); tabla.insert(0, 'valence', meta[:, 2])
                tabla.insert(0, 'tiempo_s', meta[:, 1]); tabla.insert(0, 'song_id', meta[:, 0].astype(int))
                pq.write_table(compactar(tabla), PARTES / f'v{w}s_{k:03d}.parquet', **OPCIONES_PARQUET)
            pd.DataFrame([{'song_id': s, 'ventanas_5s': len(r[5][0]) if r and 5 in r else 0, **info}
                          for s, r, info in res]).to_csv(marca, index=False)
            print(f'lote {k + 1}/{len(lotes)} | {time.time() - inicio:.0f} s', flush=True)

    # Unión final: características + etiqueta + información de la canción
    registro = pd.concat([pd.read_csv(PARTES / f'registro_{k:03d}.csv') for k in range(len(lotes))])
    registro['error'] = registro['error'].fillna('')
    # Los primeros lotes se hicieron antes de guardar la ficha del MP3: se completa leyendo solo su inicio.
    # En esos fragmentos la duración leída ya es la real (el límite de lectura era 45.5 s).
    if 'duracion_leida_s' in registro:
        archivo_fichas = PARTES / 'fichas.csv'
        fichas = pd.read_csv(archivo_fichas) if archivo_fichas.exists() else pd.DataFrame(columns=['song_id'])
        sin_ficha = registro['frecuencia_hz'].isna() & (registro['error'] == '')
        faltan_ficha = sorted(set(registro.loc[sin_ficha, 'song_id']) - set(fichas['song_id']))

        def leer_ficha(s):
            if not hasattr(hilo, 'zip_corto'):
                hilo.zip_corto = abrir_audio(64 << 10)
            with hilo.zip_corto.open(miembros[s]) as archivo:
                return {'song_id': s, **revisar_mp3(archivo.read(64 << 10))}

        with ThreadPoolExecutor(4) as lectores:
            for i in range(0, len(faltan_ficha), 40):
                nuevas = pd.DataFrame(list(lectores.map(leer_ficha, faltan_ficha[i:i + 40])))
                fichas = pd.concat([fichas, nuevas], ignore_index=True)
                fichas.to_csv(archivo_fichas, index=False)
                print('fichas de MP3:', len(fichas), flush=True)
        registro = registro.set_index('song_id')
        fichas = fichas.set_index('song_id')
        for columna in ('frecuencia_hz', 'canales'):
            registro[columna] = registro[columna].fillna(fichas[columna])
        registro['duracion_s'] = registro['duracion_s'].fillna(registro['duracion_leida_s'])
        registro = registro.reset_index()
    registro = registro.drop(columns='duracion_leida_s', errors='ignore')
    info = canciones.merge(registro, on='song_id', how='left')
    info.sort_values('song_id').to_csv(SALIDA / 'canciones.csv', index=False, encoding='utf-8')
    for w in VENTANAS:
        # La unión se arma en memoria y se verifica. Solo entonces se borran las partes y se escribe el archivo,
        # para no necesitar el doble de disco.
        destino, escritor, memoria, filas = SALIDA / f'ventanas_{w}s.parquet', None, io.BytesIO(), 0
        partes = [PARTES / f'v{w}s_{k:03d}.parquet' for k in range(len(lotes))]
        if destino.exists() and not any(p.exists() for p in partes):
            continue                                                    # esta ventana ya se unió antes
        for parte in partes:
            t = pd.read_parquet(parte)
            filas += len(t)
            t.insert(4, 'emocion', asignar_emocion(t['valence'], t['arousal']))
            t = t.merge(info[['song_id', 'grupo', 'particion']], on='song_id')
            t['song_id'] = t['song_id'].astype('int32'); t['grupo'] = t['grupo'].astype('int32')
            lado = ['song_id', 'grupo', 'particion', 'tiempo_s', 'valence', 'arousal', 'emocion']
            pat = compactar(t[lado + smc.nombres_caracteristicas()].sort_values(['song_id', 'tiempo_s']))
            escritor = escritor or pq.ParquetWriter(memoria, pat.schema, **OPCIONES_PARQUET)
            escritor.write_table(pat)
        escritor.close()
        contenido = memoria.getvalue()
        assert pq.read_metadata(io.BytesIO(contenido)).num_rows == filas
        if not args.conservar_partes:
            for parte in partes:
                parte.unlink()
        destino.write_bytes(contenido)
        print(destino.name, round(len(contenido) / 1e6, 1), 'MB', filas, 'filas', flush=True)
    shutil.copy(RAIZ / 'herramientas' / 'sonicmood_caracteristicas.py', SALIDA)
    print('Errores de lectura:', (registro['error'] != '').sum(), '| tiempo total:', round(time.time() - inicio), 's')


if __name__ == '__main__':
    main()
