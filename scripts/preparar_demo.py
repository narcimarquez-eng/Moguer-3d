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
from enderezar import enderezar, esquina
from zonas import zonas
from elementos import detectar, construir, borrar_barandillas, tapar, zocalo_saliente, zocalo_3d
from sintetica import nitidez, nitidez_bordes, pintar, fachada_tipo, zocalo_de_foto, cal_de_foto, simular
import trimesh
def recortar(ref, plantas, clave=None, rango=None):
    """Endereza la foto de la parcela ref (o solo la franja rango, en una foto de esquina) y prepara la
    textura de la fachada clave (ref, o ref-2 para la segunda fachada de una esquina)."""
    clave = clave or ref
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not os.path.exists(src): return None
    r = enderezar(src, rango=rango)
    if not r['ok'] or r.get('parcial'):   # foto que no se puede poner de frente: fachada tipo con sus colores (más abajo)
        return {'asp': None, 'pared': r['pared'], 'zocalo': r['zocalo'], 'ok': False}
    z = zonas(r['img'], plantas)              # cielo transparente, cornisa y forjados
    el = aplicar_edicion(clave, detectar(r['img'], z, plantas))   # balcones, huecos, rejas, cornisa
    # las barandillas van en 3D: se borran de la foto para que no se vean dobles
    limpia = borrar_barandillas(r['img'], el).convert('RGBA'); limpia.putalpha(z['rgba'].getchannel('A'))
    # lo marcado con «Tapar» en el editor (personas, coches…) se rellena con la fachada de al lado
    taps = [e for e in EDIC.get(clave, {}).get('elementos') or [] if e['tipo'] == 'tapar']
    if taps: limpia = tapar(limpia, taps, z)
    limpia.save(os.path.join(OUT, 'fotos', clave + '.webp'), quality=82)
    # foto borrosa: la cal y el zócalo se rehacen nítidos en Python (scripts/sintetica.py); la foto original
    # se queda aparte para poder compararlas en el visor
    borrosa, pxm, lv = nitidez(r['img'], z)
    extra = {'nitidez': round(float(lv)), 'px_m': round(float(pxm))}
    # zócalo: altura y si sobresale (canto en su borde de arriba)
    _a = np.asarray(r['img'].convert('RGB')); zc = zocalo_de_foto(_a, z, el, cal_de_foto(_a, z))
    if zc:
        sal, contraste = zocalo_saliente(r['img'], z, zc['alto'])
        extra['zocalo_foto'] = {'alto': zc['alto'], 'sobresale': sal, 'contraste': round(contraste, 1)}
    nb = nitidez_bordes(r['img'], z); extra['nitidez_bordes'] = round(nb, 1)
    # muy mala: pocos píxeles por metro o bordes muy corridos. En el editor se puede forzar «foto» o «simulada».
    muy_mala = bool(pxm < 33 or nb < 100)
    modo = EDIC.get(clave, {}).get('modo')
    if modo == 'foto': muy_mala = False
    elif modo == 'simulada': muy_mala = True
    if muy_mala:
        # foto muy mala: la fachada se dibuja entera con sus colores y las medidas sacadas de ella
        nueva, supuestos = simular(limpia, z, el, r['pared'], r['aspecto'] * z['v'][-1][1])
        el += supuestos                              # huecos y balcones probables en plantas sin ninguno
        os.replace(os.path.join(OUT, 'fotos', clave + '.webp'), os.path.join(OUT, 'fotos', clave + '.foto.webp'))
        nueva.save(os.path.join(OUT, 'fotos', clave + '.webp'), quality=88)
        extra.update({'arreglada': True, 'simulada': True})
    elif borrosa:
        nueva, alto_z = pintar(limpia, z, el, r['aspecto'] * z['v'][-1][1])
        os.replace(os.path.join(OUT, 'fotos', clave + '.webp'), os.path.join(OUT, 'fotos', clave + '.foto.webp'))
        nueva.save(os.path.join(OUT, 'fotos', clave + '.webp'), quality=85)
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
otras = [(c['nombre'] or c['tipo'], c['ls']) for c in calles
         if c['id'] != CALLE and c['tipo'] not in ('footway', 'service', 'steps', 'path', 'track')]


def aristas_a(partes_ring, Lc, holgura=1.5):
    """Aristas de las partes que dan a la calle Lc, orientadas de izquierda a derecha según se miran desde la
    calle y ordenadas así, con su normal hacia la calle. partes_ring: [(distancia, casa, anillo UTM)]."""
    if not partes_ring: return [], {}
    dmin = min(p[0] for p in partes_ring)
    segs, normales = [], {}
    for dpar, c, ring in partes_ring:
        if dpar > dmin + 2.0: continue
        for k in range(len(ring) - 1):
            (x0, y0), (x1, y1) = ring[k], ring[k + 1]
            lon = math.hypot(x1 - x0, y1 - y0)
            if lon < 1.5: continue
            m = ((x0 + x1) / 2, (y0 + y1) / 2)
            d = Lc.distance(LineString([ring[k], ring[k + 1]]))
            sp = Lc.project(Point(m)); p0 = Lc.interpolate(max(sp - 3, 0)); p1 = Lc.interpolate(min(sp + 3, Lc.length))
            cx_, cy_ = p1.x - p0.x, p1.y - p0.y
            cosang = abs((x1 - x0) * cx_ + (y1 - y0) * cy_) / (lon * math.hypot(cx_, cy_) + 1e-9)
            if not (d < dpar + holgura and cosang > .85): continue
            (ax, ay), (bx, by) = ring[k], ring[k + 1]
            nx_, ny_ = -(by - ay) / lon, (bx - ax) / lon
            if Lc.distance(Point(m[0] + nx_, m[1] + ny_)) > Lc.distance(Point(m[0] - nx_, m[1] - ny_)): nx_, ny_ = -nx_, -ny_
            rx, ry = -ny_, nx_                      # derecha del que mira la fachada desde la calle
            if (bx - ax) * rx + (by - ay) * ry < 0: (ax, ay), (bx, by) = (bx, by), (ax, ay)
            a_l, b_l = [round(ax - CX, 2), round(-(ay - CY), 2)], [round(bx - CX, 2), round(-(by - CY), 2)]
            normales[(tuple(a_l), tuple(b_l))] = (nx_, -ny_)
            segs.append(((ax + bx) / 2 * rx + (ay + by) / 2 * ry, [a_l, b_l], c, (ax, ay, bx, by), (nx_, ny_)))
    segs.sort(key=lambda t: t[0])
    return segs, normales


def poner_fachada(clave, ref, segs, normales, c0, tam):
    """Reparte la fachada clave entre sus partes, calcula repeticiones y construye sus elementos en 3D."""
    global n_fach, piezas
    fotos[clave] = tam
    todos = [t[1] for t in segs]
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in todos)
    if not tam['ok']:
        # la foto no se puede poner de frente: fachada tipo dibujada en Python, con los colores de la foto
        img, V, hf, el = fachada_tipo(total, c0['pl'], tam['pared'], tam['zocalo'])
        el = aplicar_edicion(clave, el)
        img.save(os.path.join(OUT, 'fotos', clave + '.webp'), quality=85)
        tam.update({'ok': True, 'tipo': True, 'asp': round(total / V[-1][1], 3), 'v': V, 'hf': hf, '_el': el})
    off, por_parte = 0.0, {}
    for t in segs:
        seg, c = t[1], t[2]
        F = por_parte.get(id(c))
        if F is None:
            F = {'f': [], 'fn': [], 'fo': round(off, 3), 'foto': clave}
            por_parte[id(c)] = F; c.setdefault('fach', []).append(F)
        F['f'].append(seg); F['fn'].append([round(v, 4) for v in normales[(tuple(seg[0]), tuple(seg[1]))]])
        off += math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1])
    for F in por_parte.values(): F['ft'] = round(total, 3)
    n_fach += 1
    ancho_foto = tam['asp'] * tam['v'][-1][1]
    tam['veces'] = round(total / ancho_foto) if total / ancho_foto >= 1.5 else 1
    el = tam.pop('_el')
    tam['huecos'] = [{k: v for k, v in e.items() if k != 'tipo'} for e in el if e['tipo'] == 'hueco']
    tam['elementos'] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if not k.startswith('_')}
                        for e in el if e['tipo'] in ('balcon', 'hueco', 'reja')]
    tam['elementos'] += [e for e in (EDIC.get(clave, {}).get('elementos') or []) if e['tipo'] == 'tapar']
    tam['editada'] = clave in EDIC
    tam['ref'] = ref
    for e in el: cuenta[e['tipo']] = cuenta.get(e['tipo'], 0) + 1
    piezas += construir(el, todos, c0['b'], tam['veces'], lambda a, b: normales[(tuple(a), tuple(b))], tam['pared'], tam['hf'])
    tam['n_elementos'] = len(el)
    zf = tam.get('zocalo_foto')
    if zf and zf['sobresale']:
        puertas = [(e['u0'], e['u1']) for e in el if e['tipo'] == 'hueco' and e['y0'] < .3]
        piezas += zocalo_3d(puertas, zf['alto'], .04, tam['zocalo'], todos, c0['b'], tam['veces'], lambda a, b: normales[(tuple(a), tuple(b))])
        cuenta['zocalo saliente'] = cuenta.get('zocalo saliente', 0) + 1


casa_de = {}
for c in casas: casa_de.setdefault(c['ref'], []).append(c)
esquinas = {}
for ref, partes in por_ref.items():
    partes.sort(key=lambda p: p[0])
    segsA, normA = aristas_a(partes, L)
    if not segsA: continue
    c0 = partes[0][1]
    # ¿esquina? otra calle a la que la parcela da con al menos 6 m de fachada, y una foto con dos fachadas
    lado = None
    mejor = None; candidatas = []
    for nombre, Ls in otras:
        pr_ = []
        for c in casa_de.get(ref, []):
            r_ = [[x + CX, -z + CY] for x, z in c['r']]; r_.append(r_[0])
            d = Polygon(r_).distance(Ls)
            if d < 8: pr_.append((d, c, r_))
        sg, nm = aristas_a(pr_, Ls)
        lon = sum(math.hypot(t[3][2] - t[3][0], t[3][3] - t[3][1]) for t in sg)
        if lon >= 6:
            ang = math.degrees(math.atan2(sum(t[3][3] - t[3][1] for t in sg), sum(t[3][2] - t[3][0] for t in sg))) % 180
            candidatas.append((lon, nombre, sg, nm, ang))
            if not mejor or lon > mejor[0]: mejor = (lon, nombre, sg, nm)
    # una parcela que da a dos calles laterales en direcciones distintas (final de manzana): no se sabe qué
    # esquina sale en la foto, mejor no partirla
    candidatas.sort(key=lambda c_: -c_[0])
    if mejor and any(abs((c_[4] - candidatas[0][4] + 90) % 180 - 90) > 30 for c_ in candidatas[1:]): mejor = None
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    esq = esquina(src) if mejor and os.path.exists(src) else None
    if esq and not .2 < esq['x_rel'] < .8: esq = None      # arista pegada al borde: no es una esquina de verdad
    if esq:
        _, nombreB, segsB, normB = mejor
        # la esquina: los extremos más cercanos entre las dos fachadas; ¿la de Andalucía queda a la izquierda o a
        # la derecha de quien mira la esquina desde fuera? (en coordenadas este-norte)
        ptsA = [(t[3][0], t[3][1]) for t in segsA] + [(t[3][2], t[3][3]) for t in segsA]
        ptsB = [(t[3][0], t[3][1]) for t in segsB] + [(t[3][2], t[3][3]) for t in segsB]
        pa, pb = min(((p, q) for p in ptsA for q in ptsB), key=lambda pq: math.dist(*pq))
        C = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
        lejosA = max(ptsA, key=lambda p: math.dist(p, C)); lejosB = max(ptsB, key=lambda p: math.dist(p, C))
        nA = np.mean([t[4] for t in segsA], axis=0); nB = np.mean([t[4] for t in segsB], axis=0)
        v = -(nA + nB); der = (v[1], -v[0])
        a_izq = (lejosA[0] - C[0]) * der[0] + (lejosA[1] - C[1]) * der[1] < 0
        x = esq['x_rel']
        rA, rB = ((0, x + .02), (x - .02, 1)) if a_izq else ((x - .02, 1), (0, x + .02))
        esquinas[ref] = {'otra_calle': nombreB, 'andalucia_a_la': 'izquierda' if a_izq else 'derecha', 'arista': round(x, 3)}
        tamA = recortar(ref, c0['pl'], ref, rA)
        if tamA: poner_fachada(ref, ref, segsA, normA, c0, tamA)
        cB = segsB[0][2]
        tamB = recortar(ref, cB['pl'], ref + '-2', rB)
        if tamB:
            tamB['calle'] = nombreB
            poner_fachada(ref + '-2', ref, segsB, normB, cB, tamB)
        continue
    tam = recortar(ref, c0['pl'])
    if tam: poner_fachada(ref, ref, segsA, normA, c0, tam)
print('esquinas partidas:', esquinas)

# --- suelos de las calles (scripts/suelos.py): el dibujo de la calle Andalucía y adoquín en las demás
from suelos import textura_andalucia, textura_adoquin, anchos, cinta
casas_poly = [Polygon(f['geometry']['coordinates'][0]) for f in feats]
cerca = Polygon([(E0 - 30, N0 - 30), (E1 + 30, N0 - 30), (E1 + 30, N1 + 30), (E0 - 30, N1 + 30)])
casas_poly = [P for P in casas_poly if P.is_valid and P.intersects(cerca)]
suelos = []
for c in calles:
    if c['tipo'] in ('footway', 'service', 'proposed', 'track', 'path', 'steps', 'cycleway'): continue
    pts = [(x + CX, -z + CY) for x, z in c['p']]
    if len(pts) < 2: continue
    ancho, off = anchos(LineString(pts), casas_poly)
    modo = 'andalucia' if c['id'] == CALLE else 'adoquin'
    if modo == 'andalucia': ancho_and = ancho
    m = cinta(pts, ancho, off, cota, CX, CY, modo)
    if m: c['ancho'], c['off'] = ancho, off; suelos.append(m)
textura_andalucia(ancho_and).save(os.path.join(OUT, 'suelo_andalucia.jpg'), quality=85)
textura_adoquin().save(os.path.join(OUT, 'suelo_adoquin.jpg'), quality=85)
json.dump(suelos, open(os.path.join(OUT, 'suelos.json'), 'w'), separators=(',', ':'))
print('suelos:', len(suelos), 'calles; calle Andalucía de', ancho_and, 'm')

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
