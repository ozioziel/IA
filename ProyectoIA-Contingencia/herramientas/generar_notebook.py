import sys
from pathlib import Path
import nbformat

sys.path.insert(0, str(Path(__file__).parent))
import gen_nb_parte1
import gen_nb_parte2  # noqa: F401
import gen_nb_parte3  # noqa: F401
import gen_nb_parte4  # noqa: F401

nb = nbformat.v4.new_notebook()
nb.metadata = {'colab': {'name': 'SonicMood_Proyecto_Final_IA.ipynb', 'provenance': []},
               'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
               'language_info': {'name': 'python'}}
for tipo, texto in gen_nb_parte1.CELDAS:
    nb.cells.append(nbformat.v4.new_markdown_cell(texto) if tipo == 'markdown' else nbformat.v4.new_code_cell(texto))

destino = Path(sys.argv[1])
nbformat.write(nb, destino)
print('Celdas:', len(nb.cells), '->', destino)
