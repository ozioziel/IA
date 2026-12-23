"""Graba con una voz libre (Piper, es_MX "ald") todo lo que la app puede decir cuando reconoce señas.

Así la app habla aunque el celular no tenga voz en español. Solo hace falta repetirlo si cambian las palabras o frases.
De cada texto se generan varias versiones y se guarda la que un reconocedor de voz (Vosk) entiende correctamente.
Uso:  python scripts/generar_voz_app.py RUTA_VOZ.onnx CARPETA_MODELO_VOSK     (requiere: pip install piper-tts vosk scipy)
Voz:  https://huggingface.co/rhasspy/piper-voices/tree/main/es/es_MX/ald/medium  (datos con licencia Unlicense)
"""
import json
import re
import struct
import sys
import unicodedata
import wave
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from piper import PiperVoice, SynthesisConfig
from scipy.signal import resample_poly
from vosk import KaldiRecognizer, Model, SetLogLevel

APP = Path(__file__).resolve().parents[1] / 'app_android'


def archivo(texto):
    """El mismo nombre que calcula Voz.java."""
    s = unicodedata.normalize('NFD', texto.lower())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.sub('[^a-z0-9]+', '_', s).strip('_') + '.wav'


def traducciones():
    d = (APP / 'assets' / 'modelo_senas.bin').read_bytes()
    pos = 4

    def cadena():
        nonlocal pos
        n = struct.unpack_from('>H', d, pos)[0]
        pos += 2 + n
        return d[pos - n:pos].decode('utf-8')
    cadena()
    n = struct.unpack_from('>i', d, pos)[0]
    pos += 4
    return [(cadena(), cadena())[1] for _ in range(n)]


reglas = re.findall(r'REGLAS\.put\("[^"]+", "([^"]+)"\)',
                    (APP / 'src/com/proyecto/senas/nucleo/Frases.java').read_text(encoding='utf-8'))
textos = sorted(set(traducciones() + reglas))
voz = PiperVoice.load(sys.argv[1])
salida = APP / 'assets' / 'voz'
salida.mkdir(parents=True, exist_ok=True)
SetLogLevel(-1)
oido = Model(sys.argv[2])
plano = lambda x: archivo(x)[:-4].replace('_o_', '_')


def generar(t, lento, variacion):
    final = t if t[-1] in '?!.' else t + '.'
    trozos = list(voz.synthesize(final, SynthesisConfig(length_scale=lento, noise_scale=variacion, noise_w_scale=variacion)))
    audio, sr = np.concatenate([c.audio_int16_array for c in trozos]).astype(np.float32), trozos[0].sample_rate
    fuerte = np.where(np.abs(audio) > 0.01 * np.abs(audio).max())[0]   # quita silencios de los extremos
    audio = audio[max(fuerte[0] - sr // 20, 0):fuerte[-1] + sr // 8]
    return audio / np.abs(audio).max() * 30000, sr


def reconocer(audio, sr, gramatica=None):
    a = resample_poly(audio * 0.6, 16000, sr)
    a = np.concatenate([np.zeros(8000), a, np.zeros(12000)]) + np.random.default_rng(0).normal(0, 15, len(a) + 20000)
    r = KaldiRecognizer(oido, 16000, json.dumps(gramatica, ensure_ascii=False)) if gramatica else KaldiRecognizer(oido, 16000)
    r.SetWords(True)
    r.AcceptWaveform(a.astype(np.int16).tobytes())
    return json.loads(r.FinalResult())


def entendido(audio, sr):
    return reconocer(audio, sr)['text']


# Palabras muy cortas: sueltas salen cortadas, así que se dicen dentro de una frase y se recorta la palabra.
# Se comprueban contra las demás palabras sueltas de la app, que es lo que hay que distinguir al oído.
CORTAS = {'No': 'no', 'Sí': 'sí', 'Yo': 'yo', 'Tú': 'tú', 'Hola': 'hola', 'Gracias': 'gracias', 'Ayuda': 'ayuda',
          'Noche': 'noche', '¿Cómo?': 'cómo', 'Por favor': 'por favor', 'Entiendo': 'entiendo', 'Ayúdame': 'ayúdame'}
SUELTAS = sorted(set(CORTAS.values()) | {'adiós', 'bien', 'perdón', 'tarde', 'mañana', 'estudiante', 'universidad', 'necesitar', 'entender'})


def recortar_de_frase(t):
    palabra = CORTAS[t]
    mejor = None
    frases = (f'Ella dice: {palabra}. Y también: {palabra}.', f'La palabra es {palabra}. Repito: {palabra}.', f'Dijo {palabra}, {palabra}, y {palabra}.')
    if palabra == 'cómo':
        frases = ('¿Cómo estás?', '¿Cómo te llamas?', '¿Cómo lo haces?')
    for frase in frases:
        for lento in (1.15, 1.3, 1.5):
            trozos = list(voz.synthesize(frase, SynthesisConfig(length_scale=lento, noise_scale=.4, noise_w_scale=.4)))
            audio, sr = np.concatenate([c.audio_int16_array for c in trozos]).astype(np.float32), trozos[0].sample_rate
            w = reconocer(audio, sr).get('result', [])
            partes = palabra.split()
            for i in range(len(w) - len(partes) + 1):
                if [x['word'] for x in w[i:i + len(partes)]] != partes:
                    continue
                a, b = w[i]['start'] - 0.5, w[i + len(partes) - 1]['end'] - 0.5    # 0.5 s de silencio añadido en reconocer
                trozo = audio[max(int((a - 0.03) * sr), 0):int((b + 0.06) * sr)].copy()
                borde = int(0.015 * sr)
                trozo[:borde] *= np.linspace(0, 1, borde)
                trozo[-borde * 3:] *= np.linspace(1, 0, borde * 3)
                trozo = np.concatenate([trozo / np.abs(trozo).max() * 30000, np.zeros(sr // 10, np.float32)])
                oido_t = reconocer(trozo, sr, SUELTAS + ['[unk]'])
                seguro = np.mean([x['conf'] for x in oido_t.get('result', [])] or [0])
                nota = float(seguro) if oido_t['text'] == palabra else 0.0
                if mejor is None or nota > mejor[0]:
                    mejor = (nota, trozo, sr, oido_t['text'])
    return mejor


def guardar(t, nota, audio, sr, oido_t):
    with wave.open(str(salida / archivo(t)), 'wb') as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(audio.astype(np.int16).tobytes())
    print(f'{t:38s} {len(audio) / sr:.2f} s  se entiende: "{oido_t}"  ({nota:.2f})', flush=True)


for t in textos:
    if len(sys.argv) > 3 and t not in sys.argv[3:]:                      # opcional: solo los textos indicados
        continue
    mejor = recortar_de_frase(t) if t in CORTAS else None
    if mejor is not None and mejor[0] > 0.5:
        guardar(t, *mejor)
        continue
    mejor = None
    for lento, variacion in [(1.1, .5), (1.25, .5), (1.25, .3), (1.4, .5), (1.4, .3), (1.6, .5), (1.6, .3), (1.8, .4)] * 3:
        audio, sr = generar(t, lento, variacion)
        oido_t = entendido(audio, sr)
        nota = SequenceMatcher(None, plano(t), plano(oido_t)).ratio()
        if len(audio) / sr < 0.45:                                     # demasiado corta para oírse bien en un celular
            nota -= 0.2
        if mejor is None or nota > mejor[0]:
            mejor = (nota, audio, sr, oido_t)
        if nota >= 0.999:
            break
    guardar(t, *mejor)
