"""Construye ManosYVoz.apk con las herramientas del SDK de Android, sin Gradle ni Android Studio.

Necesita: JDK 17, Android SDK (platforms/android-35 y build-tools/35.0.0) y haber ejecutado antes
scripts/exportar_modelo_android.py y scripts/generar_voz_app.py. Las librerías se descargan solas la primera vez.

Uso:  python app_android/construir_apk.py              (para celulares)
      python app_android/construir_apk.py --emulador   (para el emulador de la PC)
"""
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent
SDK = Path(os.environ.get('ANDROID_HOME') or Path.home() / 'AppData/Local/Android/Sdk')
BT, PLATAFORMA = SDK / 'build-tools/35.0.0', SDK / 'platforms/android-35/android.jar'
JAVA = Path(os.environ['JAVA_HOME']) / 'bin' if os.environ.get('JAVA_HOME') else None
SALIDA, DEPS, ASSETS = APP / 'construido', APP / 'dependencias', APP / 'assets'
EMULADOR = '--emulador' in sys.argv
ABIS = ['x86_64'] if EMULADOR else ['arm64-v8a', 'armeabi-v7a']

GOOGLE, CENTRAL = 'https://dl.google.com/dl/android/maven2/', 'https://repo1.maven.org/maven2/'
LIBRERIAS = [
    GOOGLE + 'com/google/mediapipe/tasks-vision/0.10.29/tasks-vision-0.10.29.aar',
    GOOGLE + 'com/google/mediapipe/tasks-core/0.10.29/tasks-core-0.10.29.aar',
    CENTRAL + 'com/alphacephei/vosk-android/0.3.75/vosk-android-0.3.75.aar',
    CENTRAL + 'net/java/dev/jna/jna/5.18.1/jna-5.18.1.aar',
    CENTRAL + 'com/google/guava/guava/27.0.1-android/guava-27.0.1-android.jar',
    CENTRAL + 'com/google/guava/failureaccess/1.0.1/failureaccess-1.0.1.jar',
    CENTRAL + 'com/google/flogger/flogger/0.6/flogger-0.6.jar',
    CENTRAL + 'com/google/flogger/flogger-system-backend/0.6/flogger-system-backend-0.6.jar',
    CENTRAL + 'com/google/protobuf/protobuf-javalite/4.26.1/protobuf-javalite-4.26.1.jar',
]
MODELOS = {
    'holistic_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task',
    'voz-es.zip': 'https://alphacephei.com/vosk/models/vosk-model-small-es-0.42.zip',
}
# clases de MediaPipe que enviarían estadísticas por internet: se reemplazan por la versión vacía de src/
QUITAR = {'com/google/mediapipe/tasks/core/logging/TasksStatsLoggerFactory.class',
          'com/google/mediapipe/tasks/core/logging/TasksStatsProtoLogger.class'}


def correr(*orden):
    r = subprocess.run([str(o) for o in orden], capture_output=True, text=True, encoding='utf-8', errors='replace')
    texto = (r.stdout + r.stderr).strip()
    if r.returncode:
        sys.exit(f'Falló {Path(str(orden[0])).name}:\n{texto[-6000:]}')
    return texto


def java(nombre):
    return JAVA / nombre if JAVA else nombre


def descargar(url, destino):
    if destino.exists():
        return
    print('Descargando', destino.name)
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_suffix(destino.suffix + '.parcial')
    with urllib.request.urlopen(url) as r, open(parcial, 'wb') as f:
        shutil.copyfileobj(r, f)
    parcial.replace(destino)


for url in LIBRERIAS:
    descargar(url, DEPS / url.rsplit('/', 1)[1])
for nombre, url in MODELOS.items():
    descargar(url, ASSETS / nombre)
for necesario in ('modelo_senas.bin', 'voz/hola.wav'):
    if not (ASSETS / necesario).exists():
        sys.exit(f'Falta assets/{necesario}: ejecuta antes los scripts de exportación')

tmp = SALIDA / 'tmp'
shutil.rmtree(tmp, ignore_errors=True)
(tmp / 'clases').mkdir(parents=True)
(tmp / 'jars').mkdir()

# 1. librerías: se separan las clases de Java y las librerías nativas
jars, nativas = [], []
for url in LIBRERIAS:
    f = DEPS / url.rsplit('/', 1)[1]
    if f.suffix == '.jar':
        jars.append(f)
        continue
    with zipfile.ZipFile(f) as z:
        jar = tmp / 'jars' / (f.stem + '.jar')
        jar.write_bytes(z.read('classes.jar'))
        nativas += [(f, n) for n in z.namelist() if n.endswith('.so') and n.split('/')[1] in ABIS]
    if 'tasks-core' in f.name:
        limpio = jar.with_name('tasks-core-sin-estadisticas.jar')
        with zipfile.ZipFile(jar) as a, zipfile.ZipFile(limpio, 'w', zipfile.ZIP_DEFLATED) as b:
            for n in a.namelist():
                if n not in QUITAR and not n.startswith('com/google/mediapipe/tasks/core/logging/TasksStatsProtoLogger$'):
                    b.writestr(n, a.read(n))
        jar.unlink()
        jar = limpio
    jars.append(jar)

# 2. recursos
print('Recursos')
correr(BT / 'aapt2.exe', 'compile', '--dir', APP / 'res', '-o', tmp / 'res.zip')
correr(BT / 'aapt2.exe', 'link', '-I', PLATAFORMA, '--manifest', APP / 'AndroidManifest.xml', '--java', tmp / 'gen',
       '-o', tmp / 'base.apk', '--auto-add-overlay', tmp / 'res.zip')

# 3. Java -> clases -> dex
print('Compilando')
fuentes = [*(APP / 'src').rglob('*.java'), *(tmp / 'gen').rglob('*.java')]
(tmp / 'fuentes.txt').write_text('\n'.join(f'"{f.as_posix()}"' for f in fuentes), encoding='utf-8')
avisos = correr(java('javac'), '-J-Xmx400m', '-J-Duser.language=en', '-encoding', 'UTF-8', '-source', '8', '-target', '8', '-Xlint:-options',
                '-bootclasspath', f'{PLATAFORMA}{os.pathsep}{BT / "core-lambda-stubs.jar"}', '-classpath', os.pathsep.join(map(str, jars)), '-d', tmp / 'clases', f'@{tmp / "fuentes.txt"}')
print(avisos[:1500])
with zipfile.ZipFile(tmp / 'jars' / 'app.jar', 'w') as z:
    for c in (tmp / 'clases').rglob('*.class'):
        z.write(c, c.relative_to(tmp / 'clases').as_posix())
print('Creando dex')
(tmp / 'dex').mkdir()
avisos = correr(java('java'), '-Xmx700m', '-cp', BT / 'lib/d8.jar', 'com.android.tools.r8.D8', '--release', '--min-api', '26',
                '--thread-count', '2', '--lib', PLATAFORMA, '--output', tmp / 'dex', tmp / 'jars' / 'app.jar', *jars)
print('\n'.join(sorted(set(re.findall(r'(?:Warning|Error).*', avisos))))[:1500])

# 4. APK: los audios y el modelo de puntos van sin comprimir porque Android los lee directo
print('Empaquetando')
sin_firmar = tmp / 'sin_firmar.apk'
shutil.copy(tmp / 'base.apk', sin_firmar)
with zipfile.ZipFile(sin_firmar, 'a', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for d in sorted((tmp / 'dex').glob('*.dex')):
        z.write(d, d.name)
    for a in sorted(ASSETS.rglob('*')):
        if a.is_file():
            modo = zipfile.ZIP_STORED if a.suffix in ('.wav', '.task', '.zip') else zipfile.ZIP_DEFLATED
            z.write(a, 'assets/' + a.relative_to(ASSETS).as_posix(), modo)
    for aar, n in nativas:
        with zipfile.ZipFile(aar) as o:
            z.writestr('lib/' + n.split('/', 1)[1], o.read(n))
correr(BT / 'zipalign.exe', '-f', '-P', '16', '4', sin_firmar, tmp / 'alineado.apk')
sin_firmar.unlink()

# 5. firma local de desarrollo (para instalar de forma manual, no para Google Play)
llave = APP / 'firma_desarrollo.keystore'
if not llave.exists():
    correr(java('keytool'), '-genkeypair', '-keystore', llave, '-storepass', 'android', '-keypass', 'android', '-alias', 'desarrollo',
           '-keyalg', 'RSA', '-keysize', '2048', '-validity', '10000', '-dname', 'CN=Manos y Voz')
apk = SALIDA / ('ManosYVoz_emulador.apk' if EMULADOR else 'ManosYVoz.apk')
correr(java('java'), '-Xmx300m', '-jar', BT / 'lib/apksigner.jar', 'sign', '--ks', llave, '--ks-pass', 'pass:android', '--v4-signing-enabled', 'false', '--out', apk, tmp / 'alineado.apk')
print(correr(java('java'), '-Xmx300m', '-jar', BT / 'lib/apksigner.jar', 'verify', '--verbose', '--min-sdk-version', '26', apk).split('\n')[0])
shutil.rmtree(tmp, ignore_errors=True)
print(f'Listo: {apk} ({apk.stat().st_size / 1e6:.0f} MB)')
