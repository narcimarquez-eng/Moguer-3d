"""Fotos de fachada de las casas sueltas del fondo (las de casillas que no son zona: cortijos, naves y casas
de campo lejos del pueblo). Cada una va en la pared exterior que mejor mira al camino más cercano
(scripts/libre.py), enderezada y sin cielo. Añade 'fachadas' a demo/fondo.json; se lanza después de fondo.py."""
import base64, io, json, math, os, sys
import numpy as np
from PIL import Image, ImageFile
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, box
from shapely.strtree import STRtree
ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, os.path.dirname(__file__))
from enderezar import enderezar
from zonas import zonas
from libre import pared_libre
DAT = '/home/user/datos'
OUT = os.path.join(os.path.dirname(__file__), '..', 'demo', 'fondo.json')
F = json.load(open(OUT))
E0, N0, E1, N1 = F['utm']
ids = {(z['x'], z['y']) for z in json.load(open(os.path.join(DAT, 'zonas.json')))}
t = Transformer.from_crs(4326, 25829, always_xy=True)
vias = [LineString([t.transform(p['lon'], p['lat']) for p in e['geometry']])
        for e in json.load(open(os.path.join(DAT, 'osm_calles.json')))['elements']
        if 'highway' in e.get('tags', {}) and len(e.get('geometry', [])) >= 2]
vias = [v for v in vias if v.intersects(box(E0, N0, E1, N1))]
todas, por_ref = [], {}
for f in json.load(open(os.path.join(DAT, 'casas.geojson')))['features']:
    P = Polygon(f['geometry']['coordinates'][0])
    if not P.is_valid: continue
    todas.append(P)
    c = P.centroid; k = (int((c.x - 690047) // 300), int((c.y - 4125300) // 300))
    if k in ids or not (E0 < c.x < E1 and N0 < c.y < N1): continue
    ref = f['properties']['ref']
    if ref: por_ref.setdefault(ref, []).append((P, {'pl': f['properties']['plantas'] or 1}, f['geometry']['coordinates'][0]))
arbol = STRtree(todas)
PASO, nx, ny, Z = F['paso'], F['nx'], F['ny'], F['z']
cota = lambda x, y: Z[min(ny - 1, max(0, int((N1 - y) / PASO))) * nx + min(nx - 1, max(0, int((x - E0) / PASO)))]
fachadas = []
for ref, partes in sorted(por_ref.items()):
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not (os.path.exists(src) and os.path.getsize(src) > 1000): continue
    ar = pared_libre(partes, vias, todas, arbol)
    if not ar: continue
    pl = max(p[1]['pl'] for p in partes)
    r = enderezar(src)
    if r['ok']:
        z = zonas(r['img'], pl); img = z['rgba']
    else:
        # la foto no se puede poner de frente: va tal cual, sin el cielo
        r['img'] = Image.open(src).convert('RGB'); z = zonas(r['img'], pl); img = z['rgba']
    img.thumbnail((512, 512))
    buf = io.BytesIO(); img.save(buf, 'WEBP', quality=70)
    alto = float(z['v'][-1][1])
    ancho = sum(math.hypot(a[2] - a[0], a[3] - a[1]) for a in ar)
    asp = r['img'].width / r['img'].height
    veces = max(1, round(ancho / (asp * alto))) if ancho / (asp * alto) >= 1.5 else 1
    base = min(cota(x, y) for P, _, ring in partes for x, y in ring)
    fachadas.append({'ref': ref, 'segs': [[round(a[0], 2), round(a[1], 2), round(a[2], 2), round(a[3], 2)] for a in ar],
                     'n': [round(ar[0][4], 3), round(ar[0][5], 3)], 'b': round(base, 2), 'alto': round(alto, 2),
                     'veces': veces, 'img': base64.b64encode(buf.getvalue()).decode()})
F['fachadas'] = fachadas
json.dump(F, open(OUT, 'w'), separators=(',', ':'))
print('fondo: fotos en', len(fachadas), 'casas sueltas;', round(os.path.getsize(OUT) / 1e6, 1), 'MB')
