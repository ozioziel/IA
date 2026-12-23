"""Prepara los datos reales que muestra la página del proyecto y los guarda dentro de pagina/index.html.

Uso:  python herramientas/crear_datos_pagina.py
"""
import json, re, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crear_dataset as cd

CANCIONES = [2013, 2011, 2003, 2043, 2042]      # completas y con cambios claros de emoción

anot = cd.cargar_anotaciones()
anot['emocion'] = cd.asignar_emocion(anot['valence'], anot['arousal'])
meta = cd.cargar_metadatos().merge(anot.groupby('song_id').size().rename('instantes'), on='song_id')
meta = cd.agregar_grupos_y_particion(meta, anot)
ficha = meta.set_index('song_id')

canciones = []
for s in CANCIONES:
    g = anot[anot['song_id'] == s].iloc[::2]     # un punto por segundo
    canciones.append({'id': s, 'titulo': ficha.titulo[s], 'artista': ficha.artista[s], 'inicio': g['tiempo_s'].iloc[0],
                      'v': g['valence'].round(3).tolist(), 'a': g['arousal'].round(3).tolist()})
con_particion = anot.merge(meta[['song_id', 'particion', 'grupo']], on='song_id')
por_artista = meta['artista'].str.lower().value_counts()
datos = {
    'canciones': canciones,
    'emociones': cd.EMOCIONES,
    'proporcion': anot['emocion'].value_counts(normalize=True).round(4).to_dict(),
    'instantes': len(anot), 'total_canciones': len(meta), 'grupos': int(meta['grupo'].nunique()),
    'artistas': len(por_artista), 'con_artista_repetido': int(por_artista[por_artista > 1].sum()),
    'cerca_del_neutro': round(float(((anot['valence'].abs() < 0.05) | (anot['arousal'].abs() < 0.05)).mean()), 4),
    'cambian_de_emocion': round(float((anot.groupby('song_id')['emocion'].nunique() > 1).mean()), 4),
    'particiones': {p: {'canciones': int((meta['particion'] == p).sum()), 'instantes': len(g),
                        **g['emocion'].value_counts(normalize=True).round(4).to_dict()}
                    for p, g in con_particion.groupby('particion')},
}
# Los datos van dentro del HTML para que la página funcione con doble clic, sin servidor
pagina = cd.RAIZ / 'pagina' / 'index.html'
html = pagina.read_text(encoding='utf-8')
texto = json.dumps(datos, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
html = re.sub(r'(<script id="datos" type="application/json">).*?(</script>)',
              lambda m: m.group(1) + texto + m.group(2), html, flags=re.S)
pagina.write_text(html, encoding='utf-8')
print({k: v for k, v in datos.items() if k != 'canciones'})
