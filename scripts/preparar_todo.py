"""Prepara todas las zonas de ../datos/zonas.json, varias a la vez (por defecto 3), con un registro por zona
en ../datos/registros/. Uso: python3 preparar_todo.py [n_procesos] [zona ...]"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
DAT = '/home/user/datos'
aqui = os.path.dirname(os.path.abspath(__file__))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
zonas = sys.argv[2:] or [z['id'] for z in json.load(open(os.path.join(DAT, 'zonas.json')))]
os.makedirs(os.path.join(DAT, 'registros'), exist_ok=True)


def una(z):
    with open(os.path.join(DAT, 'registros', z + '.log'), 'w') as log:
        r = subprocess.run([sys.executable, os.path.join(aqui, 'preparar.py'), z], stdout=log, stderr=subprocess.STDOUT)
    print(z, 'bien' if r.returncode == 0 else f'FALLO ({r.returncode})', flush=True)
    return z, r.returncode


with ThreadPoolExecutor(n) as ex:
    res = list(ex.map(una, zonas))
print('fallos:', [z for z, c in res if c])
