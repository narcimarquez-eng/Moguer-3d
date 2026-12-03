"""Descarga las fotos de fachada del Catastro de una lista de parcelas, a través de catastro.php del visor
de meteohuelva.es, despacio (una por segundo) para no cargar el servidor. Se puede cortar y volver a lanzar:
salta las que ya están. Uso: python3 descargar_fotos.py refs.json carpeta_destino"""
import json, os, sys, time, urllib.request, urllib.error
BASE = 'https://www.meteohuelva.es/moguer/visor/catastro.php?foto='
refs, dest = json.load(open(sys.argv[1])), sys.argv[2]
os.makedirs(dest, exist_ok=True)
hechas = fallos = 0
for i, ref in enumerate(refs):
    fn = os.path.join(dest, ref + '.jpg')
    if os.path.exists(fn) and os.path.getsize(fn) > 1000: continue
    if os.path.exists(fn + '.sin'): continue          # ya se pidió y el Catastro no la tiene
    for intento in range(3):
        try:
            with urllib.request.urlopen(BASE + ref, timeout=60) as r:
                datos = r.read(); tipo = r.headers.get('Content-Type', '')
            if 'image' in tipo and len(datos) > 1000:
                open(fn, 'wb').write(datos); hechas += 1
            else:
                open(fn + '.sin', 'w').write(tipo); fallos += 1
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:                    # el Catastro no tiene foto de esa parcela: no se reintenta
                open(fn + '.sin', 'w').write('404'); fallos += 1; break
            time.sleep(5 * (intento + 1))
        except Exception as e:
            time.sleep(5 * (intento + 1))
    else:
        fallos += 1
    time.sleep(1)
    if i % 50 == 0: print(f'{i}/{len(refs)} · {hechas} nuevas · {fallos} sin foto', flush=True)
print(f'fin: {hechas} nuevas, {fallos} sin foto', flush=True)
