# Servidor: versión 2 (20 palabras)

Se usó el mismo servidor, el mismo ZIP de ASL Citizen y la misma instalación que en la versión 1 (ver `../../Version_1_100_palabras/1_servidor/comandos_servidor.md`).

## Qué se hizo

1. Se hizo otra extracción con 100 palabras cotidianas: 3.125 de 3.129 videos procesados (dato informado, carpeta `output_cotidiano/` del servidor).
2. De ahí se separaron 20 palabras: 623 videos, en `output_cotidiano_20/`.
3. Se trajo a la laptop solo el archivo de 20 palabras: `asl_citizen_20_landmarks.tar.gz`.

Los datos tienen el mismo formato que los de la versión 1. Los 39 videos de NIGHT1, la única palabra repetida, tienen las mismas coordenadas en las dos versiones.

## Qué falta

El script y los comandos exactos de esta segunda extracción **no están en la laptop**, así que no se reproducen aquí. Para buscarlos en el servidor:

```bash
ls -lh ~/datasets/asl-citizen/scripts ~/datasets/asl-citizen/logs
```

Para copiarlos, desde esta carpeta en la laptop:

```cmd
scp -i "RUTA_DE_LA_LLAVE" "ubuntu@IP_DEL_SERVIDOR:/home/ubuntu/datasets/asl-citizen/scripts/*.py" .
```

## Descomprimir en la laptop

```powershell
tar -xzf asl_citizen_20_landmarks.tar.gz
```
