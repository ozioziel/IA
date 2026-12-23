import os, sys, time, nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError
ruta = sys.argv[1]
nb = nbformat.read(ruta, as_version=4)
cliente = NotebookClient(nb, timeout=3000, kernel_name='python3', resources={'metadata': {'path': os.path.dirname(ruta)}})
t = time.time()
try:
    cliente.execute()
    print('OK', round(time.time() - t), 's')
except CellExecutionError as e:
    print('ERROR', str(e)[-3000:])
finally:
    nbformat.write(nb, ruta.replace('.ipynb', '_ejecutado.ipynb'))
