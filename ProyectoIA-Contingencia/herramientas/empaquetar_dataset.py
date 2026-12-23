"""Valida el dataset y lo empaqueta en SonicMood_Dataset.zip, listo para subir a Colab.

Además agrega unas pocas canciones en MP3 (audio_ejemplos/) para las secciones del notebook que reproducen
audio. Así Colab no necesita descargar los 1.3 GB de DEAM_audio.zip.

Uso:  python herramientas/empaquetar_dataset.py [--mover]
"""
import sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crear_dataset as cd
import sonicmood_caracteristicas as smc

DESTINO = cd.RAIZ / 'SonicMood_Dataset.zip'


def validar():
    info = pd.read_csv(cd.SALIDA / 'canciones.csv')
    anot = cd.cargar_anotaciones()
    print('Canciones:', len(info), '| errores de lectura:', info['error'].notna().sum())
    assert info['song_id'].is_unique and len(info) == anot['song_id'].nunique()
    assert (info.groupby('grupo')['particion'].nunique() == 1).all(), 'Un grupo quedó en dos particiones'
    for w in cd.VENTANAS:
        archivo = pq.ParquetFile(cd.SALIDA / f'ventanas_{w}s.parquet')
        faltantes, filas = 0, 0
        for i in range(archivo.num_row_groups):                # por partes, para usar poca memoria
            x = archivo.read_row_group(i, columns=smc.nombres_caracteristicas()).to_pandas().to_numpy()
            faltantes += int((~np.isfinite(x)).sum())
            filas += len(x)
        base = archivo.read(columns=['song_id', 'tiempo_s', 'valence', 'arousal', 'emocion', 'particion']).to_pandas()
        assert not base.duplicated(['song_id', 'tiempo_s']).any()
        # La etiqueta debe ser la de la anotación original del mismo instante
        cruce = base.merge(anot, on=['song_id', 'tiempo_s'], suffixes=('', '_orig'))
        assert len(cruce) == len(base) and np.allclose(cruce['valence'], cruce['valence_orig']) \
            and np.allclose(cruce['arousal'], cruce['arousal_orig'])
        assert (cd.asignar_emocion(base['valence'], base['arousal']) == base['emocion']).all()
        print(f'Ventana {w:>2} s: {filas} filas de {len(anot)} instantes | valores nulos o infinitos: {faltantes}')
    print(pd.crosstab(base['particion'], base['emocion'], normalize='index').round(3).to_string())
    print((base['particion'].value_counts(normalize=True)).round(3).to_dict())
    print(info['particion'].value_counts().to_dict(), '| grupos:', info['grupo'].nunique())
    return info


def elegir_ejemplos(info):
    """Canciones de prueba (dos fragmentos por emoción y una completa) y tres para comparar con openSMILE."""
    prueba = info[(info['particion'] == 'prueba') & (info['ventanas_5s'] > 0)]
    ids = [s for e in cd.EMOCIONES
           for s in prueba[(prueba['emocion_dominante'] == e) & (prueba['tipo'] == 'fragmento')]['song_id'].head(2)]
    completas = prueba[prueba['tipo'] == 'completa'].sort_values('duracion_s')
    ids += completas['song_id'].head(1).tolist()
    ids += info[(info['edicion'] == 2014) & (info['particion'] == 'entrenamiento')]['song_id'].head(3).tolist()
    return sorted(set(int(s) for s in ids))


if __name__ == '__main__':
    info = validar()
    ejemplos = elegir_ejemplos(info)
    carpeta = cd.SALIDA / 'audio_ejemplos'
    carpeta.mkdir(exist_ok=True)
    audio = cd.abrir_audio(1 << 20)
    for s in ejemplos:
        if not (carpeta / f'{s}.mp3').exists():
            (carpeta / f'{s}.mp3').write_bytes(audio.read(f'MEMD_audio/{s}.mp3'))
    print('Audios de ejemplo:', ejemplos)
    # Los archivos se pasan al zip de uno en uno. Con --mover, cada parquet se borra de la carpeta cuando su
    # copia en el zip ya está verificada (CRC), para no ocupar el doble de disco.
    archivos = [p for p in sorted(cd.SALIDA.rglob('*'))
                if p.is_file() and '_partes' not in p.parts and '__pycache__' not in p.parts]
    DESTINO.unlink(missing_ok=True)
    for p in archivos:
        nombre = (Path('dataset_sonicmood') / p.relative_to(cd.SALIDA)).as_posix()
        with zipfile.ZipFile(DESTINO, 'a', zipfile.ZIP_STORED) as z:      # parquet y mp3 ya están comprimidos
            z.write(p, nombre)
        with zipfile.ZipFile(DESTINO) as z:
            assert z.testzip() is None and z.getinfo(nombre).file_size == p.stat().st_size
        if '--mover' in sys.argv and p.suffix == '.parquet':
            p.unlink()
    print(DESTINO.name, round(DESTINO.stat().st_size / 1e6, 1), 'MB')
