"""Prepara la escena de prueba de la calle Andalucía: relieve, ortofoto, casas y fotos de fachada.

Entrada (en ../datos, fuera del repositorio): mdt02_moguer.tif, casas.geojson, osm_calles.json,
orto_demo.jpg y fotos/<ref>.jpg. Salida: demo/escena.json, demo/orto.jpg y demo/fotos/<ref>.jpg.
Coordenadas locales: x = este, z = -norte, en metros desde el centro del recuadro; y = cota.
"""
import json, math, os, sys
import numpy as np, rasterio
from PIL import Image, ImageFile
from pyproj import Transformer
from shapely.geometry import LineString, Polygon
ImageFile.LOAD_TRUNCATED_IMAGES = True
DAT = sys.argv[1] if len(sys.argv) > 1 else '/home/user/datos'
OUT = os.path.join(os.path.dirname(__file__), '..', 'demo')
E0, N0, E1, N1 = 691367, 4127420, 691687, 4127740
CX, CY = (E0 + E1) / 2, (N0 + N1) / 2
CALLE = 265878799  # Calle Andalucía (OSM)

# --- relieve: rejilla de 2 m del MDT02
mdt = rasterio.open(os.path.join(DAT, 'mdt02_moguer.tif'))
win = rasterio.windows.from_bounds(E0, N0, E1, N1, mdt.transform)
Z = mdt.read(1, window=win).astype(float)          # filas de norte a sur
ny, nx = Z.shape
def cota(e, n):
    fx = (e - E0) / 2 - .5; fy = (N1 - n) / 2 - .5
    i = min(max(int(fx), 0), nx - 2); j = min(max(int(fy), 0), ny - 2)
    tx = min(max(fx - i, 0), 1); ty = min(max(fy - j, 0), 1)
    a = Z[j, i] * (1 - tx) + Z[j, i + 1] * tx; b = Z[j + 1, i] * (1 - tx) + Z[j + 1, i + 1] * tx
    return a * (1 - ty) + b * ty
# El MDT es de suelo desnudo, pero dentro de las manzanas puede quedar algo alto; las casas se
# apoyan en la cota mínima de su contorno.

# --- calle
t = Transformer.from_crs(4326, 25829, always_xy=True)
osm = json.load(open(os.path.join(DAT, 'osm_calles.json')))
calles = []
for e in osm['elements']:
    if 'highway' not in e['tags'] or e['tags']['highway'] in ('proposed',): continue
    pts = [t.transform(p['lon'], p['lat']) for p in e['geometry']]
    ls = LineString(pts)
    if ls.intersects(Polygon([(E0, N0), (E1, N0), (E1, N1), (E0, N1)])):
        calles.append({'id': e['id'], 'nombre': e['tags'].get('name', ''), 'tipo': e['tags']['highway'],
                       'p': [[round(x - CX, 2), round(-(y - CY), 2)] for x, y in pts], 'ls': ls})
L = next(c['ls'] for c in calles if c['id'] == CALLE)

# --- fotos: enderezadas de frente (scripts/enderezar.py), con su proporción y sus colores
sys.path.insert(0, os.path.dirname(__file__))
from enderezar import enderezar
from zonas import zonas
from elementos import detectar, construir, borrar_barandillas, tapar
from sintetica import nitidez, pintar, fachada_tipo
import trimesh
def recortar(ref, plantas):
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not os.path.exists(src): return None
    r = enderezar(src)
    if not r['ok'] or r.get('parcial'):   # foto que no se puede poner de frente: fachada tipo con sus colores (más abajo)
        return {'asp': None, 'pared': r['pared'], 'zocalo': r['zocalo'], 'ok': False}
    z = zonas(r['img'], plantas)              # cielo transparente, cornisa y forjados
    el = aplicar_edicion(ref, detectar(r['img'], z, plantas))   # balcones, huecos, rejas, cornisa
    # las barandillas van en 3D: se borran de la foto para que no se vean dobles
    limpia = borrar_barandillas(r['img'], el).convert('RGBA'); limpia.putalpha(z['rgba'].getchannel('A'))
    # lo marcado con «Tapar» en el editor (personas, coches…) se rellena con la fachada de al lado
    taps = [e for e in EDIC.get(ref, {}).get('elementos') or [] if e['tipo'] == 'tapar']
    if taps: limpia = tapar(limpia, taps, z)
    limpia.save(os.path.join(OUT, 'fotos', ref + '.webp'), quality=82)
    # foto borrosa: la cal y el zócalo se rehacen nítidos en Python (scripts/sintetica.py); la foto original
    # se queda aparte para poder compararlas en el visor
    borrosa, pxm, lv = nitidez(r['img'], z)
    extra = {'nitidez': round(float(lv)), 'px_m': round(float(pxm))}
    if borrosa:
        nueva, alto_z = pintar(limpia, z, el, r['aspecto'] * z['v'][-1][1])
        os.replace(os.path.join(OUT, 'fotos', ref + '.webp'), os.path.join(OUT, 'fotos', ref + '.foto.webp'))
        nueva.save(os.path.join(OUT, 'fotos', ref + '.webp'), quality=85)
        extra.update({'arreglada': True, 'zocalo_m': alto_z})
    return {'asp': round(r['aspecto'], 3) if r['aspecto'] else None, 'pared': r['pared'], 'zocalo': r['zocalo'],
            'ok': r['ok'], 'v': z['v'], 'hf': z['hf'], '_el': el, **extra}

# --- correcciones hechas a mano en el visor (botón «Editar casa»), descargadas de su base de datos
EDIC = {}
_ed = os.path.join(os.path.dirname(__file__), '..', 'datos', 'ediciones.json')   # correcciones hechas en el visor
if os.path.exists(_ed):
    for e in json.load(open(_ed)): EDIC[e['ref']] = e

def aplicar_edicion(ref, el):
    """Sustituye balcones, huecos y rejas detectados por los de la edición (la cornisa y las impostas se quedan)."""
    ed = EDIC.get(ref)
    if not ed or 'elementos' not in ed: return el
    out = [e for e in el if e['tipo'] in ('cornisa', 'imposta')]
    for e in ed['elementos']:
        if e['tipo'] == 'tapar': continue        # se aplica a la foto, no es un elemento 3D
        if e['tipo'] == 'balcon':
            out.append({'tipo': 'balcon', 'u0': e['u0'], 'u1': e['u1'], 'y': e['y0'], 'alto': round(e['y1'] - e['y0'], 2),
                        'vuelo': .5 if e.get('vuelo') is None else e['vuelo']})
        elif e['tipo'] == 'hueco':
            out.append({'tipo': 'hueco', 'clase': e.get('clase', 'ventana'), 'u0': e['u0'], 'u1': e['u1'], 'y0': e['y0'], 'y1': e['y1']})
            if e.get('clase') == 'puerta': out.append({'tipo': 'puerta', 'u0': e['u0'], 'u1': e['u1'], 'y0': 0, 'y1': e['y1']})
        elif e['tipo'] == 'reja':
            out.append({'tipo': 'reja', 'u0': e['u0'], 'u1': e['u1'], 'y0': e['y0'], 'y1': e['y1']})
    return out

# --- casas
casas = []
caja = Polygon([(E0, N0), (E1, N0), (E1, N1), (E0, N1)])
feats = json.load(open(os.path.join(DAT, 'casas.geojson')))['features']
por_ref = {}
for f in feats:
    ring = f['geometry']['coordinates'][0]
    P = Polygon(ring)
    if not P.is_valid or not caja.contains(P.centroid): continue
    pr = f['properties']
    base = min(cota(x, y) for x, y in ring)
    alto = 3.2 * (pr['plantas'] or 1) + (0.6 if (pr['plantas'] or 1) > 0 else 0)
    c = {'ref': pr['ref'], 'pl': pr['plantas'], 'b': round(base, 2), 'h': round(alto, 2),
         'r': [[round(x - CX, 2), round(-(y - CY), 2)] for x, y in ring[:-1]]}
    casas.append(c)
    if pr['ref'] and P.distance(L) < 8: por_ref.setdefault(pr['ref'], []).append((P.distance(L), c, ring))

# fachada a la calle: aristas de la parte más cercana, paralelas y pegadas a la calle
fotos = {}
n_fach = 0
piezas = []        # balcones, rejas, cornisas... de todas las fachadas (scripts/elementos.py)
cuenta = {}
from shapely.geometry import Point
for ref, partes in por_ref.items():
    partes.sort(key=lambda p: p[0])
    dmin = partes[0][0]
    # todas las partes de la parcela que dan a la calle (una parcela grande puede tener varias alas)
    segs = []; normales = {}
    for dpar, c, ring in partes:
        if dpar > dmin + 2.0: continue
        for k in range(len(ring) - 1):
            (x0, y0), (x1, y1) = ring[k], ring[k + 1]
            lon = math.hypot(x1 - x0, y1 - y0)
            if lon < 1.5: continue
            m = ((x0 + x1) / 2, (y0 + y1) / 2)
            d = L.distance(LineString([ring[k], ring[k + 1]]))
            # dirección de la calle junto a la arista
            sp = L.project(Point(m)); p0 = L.interpolate(max(sp - 3, 0)); p1 = L.interpolate(min(sp + 3, L.length))
            cx_, cy_ = p1.x - p0.x, p1.y - p0.y
            cosang = abs((x1 - x0) * cx_ + (y1 - y0) * cy_) / (lon * math.hypot(cx_, cy_) + 1e-9)
            if not (d < dpar + 1.5 and cosang > .85): continue
            # la arista, orientada de izquierda a derecha según se mira desde la calle
            (ax, ay), (bx, by) = ring[k], ring[k + 1]
            nx_, ny_ = -(by - ay) / lon, (bx - ax) / lon
            if L.distance(Point(m[0] + nx_, m[1] + ny_)) > L.distance(Point(m[0] - nx_, m[1] - ny_)): nx_, ny_ = -nx_, -ny_
            rx, ry = -ny_, nx_                      # derecha del que mira la fachada desde la calle
            if (bx - ax) * rx + (by - ay) * ry < 0: (ax, ay), (bx, by) = (bx, by), (ax, ay)
            a_l, b_l = [round(ax - CX, 2), round(-(ay - CY), 2)], [round(bx - CX, 2), round(-(by - CY), 2)]
            normales[(tuple(a_l), tuple(b_l))] = (nx_, -ny_)   # hacia la calle, en coordenadas locales
            segs.append(((ax + bx) / 2 * rx + (ay + by) / 2 * ry, [a_l, b_l], c))
    if not segs: continue
    segs.sort(key=lambda t: t[0])
    c0 = partes[0][1]                                  # la parte más cercana manda en plantas y suelo
    tam = recortar(ref, c0['pl'])
    if not tam: continue
    fotos[ref] = tam
    todos = [t[1] for t in segs]
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in todos)
    if not tam['ok']:
        # la foto no se puede poner de frente: fachada tipo dibujada en Python, con los colores de la foto
        img, V, hf, el = fachada_tipo(total, c0['pl'], tam['pared'], tam['zocalo'])
        el = aplicar_edicion(ref, el)
        img.save(os.path.join(OUT, 'fotos', ref + '.webp'), quality=85)
        tam.update({'ok': True, 'tipo': True, 'asp': round(total / V[-1][1], 3), 'v': V, 'hf': hf, '_el': el})
    # cada parte guarda sus aristas y dónde empiezan dentro de la fachada entera
    off = 0.0
    for _, seg, c in segs:
        L_ = math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
        if not c.get('f'): c['f'], c['fn'], c['fo'] = [], [], round(off, 3)
        c['f'].append(seg); c['fn'].append([round(v, 4) for v in normales[(tuple(seg[0]), tuple(seg[1]))]])
        c['ft'] = round(total, 3); c['foto'] = ref
        off += L_
    for _, _, c in segs: c['ft'] = round(total, 3)
    n_fach += 1
    # cuántas veces cabe la foto a lo largo de la fachada (con sus proporciones reales)
    ancho_foto = tam['asp'] * tam['v'][-1][1]
    tam['veces'] = round(total / ancho_foto) if total / ancho_foto >= 1.5 else 1
    # balcones, rejas, cornisa e impostas sacados de la foto, en 3D
    el = tam.pop('_el')
    tam['huecos'] = [{k: v for k, v in e.items() if k != 'tipo'} for e in el if e['tipo'] == 'hueco']
    tam['elementos'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if not k.startswith('_')}
                        for e in el if e['tipo'] in ('balcon', 'hueco', 'reja')]
    tam['elementos'] += [e for e in (EDIC.get(ref, {}).get('elementos') or []) if e['tipo'] == 'tapar']
    tam['editada'] = ref in EDIC
    for e in el: cuenta[e['tipo']] = cuenta.get(e['tipo'], 0) + 1
    piezas += construir(el, todos, c0['b'], tam['veces'], lambda a, b: normales[(tuple(a), tuple(b))], tam['pared'], tam['hf'])
    tam['n_elementos'] = len(el)

# fotos originales del Catastro (sin enderezar), para verlas en el editor, también las de casas sin fachada a la calle
os.makedirs(os.path.join(OUT, 'fotos', 'orig'), exist_ok=True)
originales = {}
for c in casas:
    ref = c['ref']
    if not ref or ref in originales: continue
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not os.path.exists(src): continue
    im = Image.open(src).convert('RGB'); im.thumbnail((900, 900)); im.save(os.path.join(OUT, 'fotos', 'orig', ref + '.jpg'), quality=80)
    originales[ref] = [im.width, im.height]

json.dump({'origen_utm': [CX, CY], 'epsg': 25829, 'caja': [E0 - CX, -(N1 - CY), E1 - CX, -(N0 - CY)],
           'mdt': {'nx': nx, 'ny': ny, 'paso': 2, 'z': [round(v, 2) for v in Z.ravel().tolist()]},
           'calles': [{k: v for k, v in c.items() if k != 'ls'} for c in calles],
           'casas': casas, 'fotos': fotos, 'originales': originales}, open(os.path.join(OUT, 'escena.json'), 'w'), separators=(',', ':'))
# GLB con todos los elementos (los colores de vértice del glTF van en lineal)
malla = trimesh.util.concatenate(piezas)
col = malla.visual.vertex_colors.astype(float)
col[:, :3] = ((col[:, :3] / 255) ** 2.2) * 255
malla.visual.vertex_colors = col.round().astype(np.uint8)
malla.export(os.path.join(OUT, 'elementos.glb'))            # para Godot, Unity, Blender...
# el mismo GLB en base64 dentro de un JSON, que es lo que carga la página (el visor de Claude no sirve .glb)
import base64
json.dump({'glb': base64.b64encode(open(os.path.join(OUT, 'elementos.glb'), 'rb').read()).decode()},
          open(os.path.join(OUT, 'elementos.glb.json'), 'w'))
print('elementos:', cuenta, '·', len(malla.faces), 'triángulos')
Image.open(os.path.join(DAT, 'orto_demo.jpg')).save(os.path.join(OUT, 'orto.jpg'), quality=85)
print(len(casas), 'partes de casa,', n_fach, 'con foto; rejilla', nx, 'x', ny)
