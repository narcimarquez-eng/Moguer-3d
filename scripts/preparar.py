"""Prepara una zona del pueblo para el visor: relieve, ortofoto, casas, fachadas con su foto, balcones y
huecos en 3D, y el suelo de las calles. Es el proceso que se afinó en la calle Andalucía (preparar_demo.py)
generalizado a cualquier calle:
- cada parcela da a la calle de su fachada más larga; si da a otra con 6 m o más y la foto es de esquina,
  la foto se parte y cada lado va a su calle;
- la foto se endereza, se le quitan el cielo y la acera, se buscan plantas, balcones, huecos, rejas,
  cornisa y zócalo; si es borrosa se rehacen la cal y el zócalo, y si es muy mala o no la hay se simula la
  fachada con sus colores (o colores típicos) y medidas probables;
- suelos: el dibujo de cuadrados en la calle Andalucía, asfalto en carreteras y adoquín en las demás.
Uso: python3 preparar.py ID_ZONA   (las zonas están en ../datos/zonas.json)
Salida: demo/zonas/ID_ZONA/ (escena.json, orto.jpg, suelos.json, elementos.glb(.json), fotos/).
"""
import json, math, os, sys, urllib.request
import numpy as np, rasterio
from PIL import Image, ImageFile
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, Point
from shapely.strtree import STRtree
ImageFile.LOAD_TRUNCATED_IMAGES = True
DAT = '/home/user/datos'
ZONA = sys.argv[1]
ZZ = {z['id']: z for z in json.load(open(os.path.join(DAT, 'zonas.json')))}[ZONA]
OUT = os.path.join(os.path.dirname(__file__), '..', 'demo', 'zonas', ZONA)
os.makedirs(os.path.join(OUT, 'fotos', 'orig'), exist_ok=True)
MARGEN = 40
Z0, ZN0, Z1, ZN1 = ZZ['bbox']                                   # la zona
E0, N0, E1, N1 = Z0 - MARGEN, ZN0 - MARGEN, Z1 + MARGEN, ZN1 + MARGEN   # con margen (casas de alrededor)
CX, CY = (E0 + E1) / 2, (N0 + N1) / 2
ANDALUCIA = 'Calle Andalucía'
FACHADA_TIPOS = ('residential', 'tertiary', 'primary', 'secondary', 'unclassified', 'pedestrian', 'living_street',
                 'service', 'tertiary_link', 'primary_link', 'trunk', 'track')
ASFALTO = ('primary', 'secondary', 'trunk', 'primary_link')

# --- relieve: rejilla de 2 m del MDT02
mdt = rasterio.open(os.path.join(DAT, 'mdt02.tif'))       # la hoja 1000 entera (el recorte no llega al este)
win = rasterio.windows.from_bounds(E0, N0, E1, N1, mdt.transform)
Z = mdt.read(1, window=win, boundless=True, fill_value=mdt.nodata).astype(float)   # filas de norte a sur
if (Z == mdt.nodata).any():                     # fuera de la hoja (al oeste): la cota media de lo que sí hay
    Z[Z == mdt.nodata] = np.median(Z[Z != mdt.nodata]) if (Z != mdt.nodata).any() else 0
ny, nx = Z.shape
def cota(e, n):
    fx = (e - E0) / 2 - .5; fy = (N1 - n) / 2 - .5
    i = min(max(int(fx), 0), nx - 2); j = min(max(int(fy), 0), ny - 2)
    tx = min(max(fx - i, 0), 1); ty = min(max(fy - j, 0), 1)
    a = Z[j, i] * (1 - tx) + Z[j, i + 1] * tx; b = Z[j + 1, i] * (1 - tx) + Z[j + 1, i + 1] * tx
    return a * (1 - ty) + b * ty
# El MDT es de suelo desnudo, pero dentro de las manzanas puede quedar algo alto; las casas se
# apoyan en la cota mínima de su contorno.

# --- calles de la zona (con margen)
t = Transformer.from_crs(4326, 25829, always_xy=True)
osm = json.load(open(os.path.join(DAT, 'osm_calles.json')))
caja_m = Polygon([(E0, N0), (E1, N0), (E1, N1), (E0, N1)])
calles = []
for e in osm['elements']:
    if 'highway' not in e['tags'] or e['tags']['highway'] in ('proposed',) or len(e.get('geometry', [])) < 2: continue
    pts = [t.transform(p['lon'], p['lat']) for p in e['geometry']]
    ls = LineString(pts)
    if ls.intersects(caja_m):
        calles.append({'id': e['id'], 'nombre': e['tags'].get('name', ''), 'tipo': e['tags']['highway'],
                       'p': [[round(x - CX, 2), round(-(y - CY), 2)] for x, y in pts], 'ls': ls})
de_fachada = [c for c in calles if c['tipo'] in FACHADA_TIPOS]
arbol_calles = STRtree([c['ls'] for c in de_fachada])

# --- fotos: enderezadas de frente (scripts/enderezar.py), con su proporción y sus colores
sys.path.insert(0, os.path.dirname(__file__))
from enderezar import enderezar, esquina, arista_esquina
from zonas import zonas
from elementos import detectar, construir, borrar_barandillas, tapar, zocalo_saliente, zocalo_3d
from sintetica import nitidez, nitidez_bordes, pintar, fachada_tipo, zocalo_de_foto, cal_de_foto, simular
import trimesh
def recortar(ref, plantas, clave=None, rango=None):
    """Endereza la foto de la parcela ref (o solo la franja rango, en una foto de esquina) y prepara la
    textura de la fachada clave (ref, o ref-2 para la segunda fachada de una esquina)."""
    clave = clave or ref
    src = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not os.path.exists(src) or os.path.getsize(src) < 1000:
        # sin foto: fachada tipo con los colores más corrientes en Moguer (cal y zócalo gris)
        return {'asp': None, 'pared': [238, 236, 230], 'zocalo': [150, 142, 130], 'ok': False, 'sin_foto': True}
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

# --- casas: todas las del recuadro con margen; fachadas con foto solo para las de dentro de la zona
from iglesia import huella as _huella_iglesia, suelo as _suelo_iglesia
IGLESIA = _huella_iglesia().buffer(1.0)
APLANAR = []                                     # (polígono, cota): el terreno bajo las casas, a su altura
if IGLESIA.intersects(caja_m): APLANAR.append((IGLESIA, _suelo_iglesia()))
casas = []
caja_z = Polygon([(Z0, ZN0), (Z1, ZN0), (Z1, ZN1), (Z0, ZN1)])
feats = json.load(open(os.path.join(DAT, 'casas.geojson')))['features']
por_ref = {}
for f in feats:
    ring = f['geometry']['coordinates'][0]
    P = Polygon(ring)
    if not P.is_valid or not caja_m.contains(P.centroid): continue
    pr = f['properties']
    if IGLESIA.contains(P.centroid): continue            # bajo la iglesia va su modelo (scripts/iglesia.py)
    # la casa se apoya en la cota media de su contorno (en ladera, con la más baja quedaba medio enterrada);
    # el terreno de debajo se aplana a esa altura y los muros bajan hasta el punto más bajo (b0)
    cotas = [cota(x, y) for x, y in ring]
    base, base0 = float(np.median(cotas)), min(cotas)
    alto = 3.2 * (pr['plantas'] or 1) + (0.6 if (pr['plantas'] or 1) > 0 else 0)
    c = {'ref': pr['ref'], 'pl': pr['plantas'], 'b': round(base, 2), 'b0': round(base0, 2), 'h': round(alto, 2),
         'r': [[round(x - CX, 2), round(-(y - CY), 2)] for x, y in ring[:-1]]}
    APLANAR.append((P, base))
    _ct = P.centroid
    if not (Z0 <= _ct.x < Z1 and ZN0 <= _ct.y < ZN1): c['fuera'] = True     # misma regla que las casillas (borde de abajo e izquierdo dentro)
    casas.append(c)
    if pr['ref'] and not c.get('fuera'): por_ref.setdefault(pr['ref'], []).append((P, c, ring))

# fachada a la calle: aristas de la parte más cercana, paralelas y pegadas a la calle
fotos = {}
n_fach = 0
piezas = []        # balcones, rejas, cornisas... de todas las fachadas (scripts/elementos.py)
cuenta = {}
from shapely.geometry import Point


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
    if not segs: return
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


esquinas = {}
esquinas_tipo = {}
for ref, partes_P in por_ref.items():
    # las calles a las que da la parcela y cuánta fachada tiene a cada una
    cand = []
    vistos = set()
    for P, c, ring in partes_P:
        for i in arbol_calles.query(P.buffer(8)):
            if i in vistos: continue
            vistos.add(i)
    for i in vistos:
        cl = de_fachada[i]; Ls = cl['ls']
        pr_ = [(P.distance(Ls), c, ring) for P, c, ring in partes_P if P.distance(Ls) < 8]
        if not pr_: continue
        sg, nm = aristas_a(pr_, Ls)
        lon = sum(math.hypot(t_[3][2] - t_[3][0], t_[3][3] - t_[3][1]) for t_ in sg)
        if lon < 1.5: continue
        ang = math.degrees(math.atan2(sum(t_[3][3] - t_[3][1] for t_ in sg), sum(t_[3][2] - t_[3][0] for t_ in sg))) % 180
        cand.append((lon, cl['nombre'] or cl['tipo'], sg, nm, ang, cl))
    if not cand: continue
    # una misma calle puede venir en varios trozos de OSM: se junta por nombre
    cand.sort(key=lambda c_: -c_[0])
    lonA, nombreA, segsA, normA, angA, clA = cand[0]
    c0 = min(((P.distance(clA['ls']), c) for P, c, _ in partes_P), key=lambda q: q[0])[1]
    # Esquina por el plano: otra calle que dobla (más de 30° con la principal) con 2,5 m o más de fachada,
    # aunque se llame igual o no tenga nombre. Con tres calles (final de manzana) la foto se reparte con la
    # más larga de las otras; el resto de lados a la calle llevan fachada tipo con los colores de la casa.
    otras_c = [c_ for c_ in cand[1:] if c_[0] >= 2.5 and abs((c_[4] - angA + 90) % 180 - 90) > 30]
    mejor = otras_c[0] if otras_c else None
    src_f = os.path.join(DAT, 'fotos', ref + '.jpg')
    con_foto = os.path.exists(src_f) and os.path.getsize(src_f) > 1000
    esq = None
    if mejor and con_foto:
        # dónde está la arista en la foto: primero por los dos puntos de fuga; si no, por hacia dónde fugan
        # las líneas a cada lado (se sabe que es esquina, solo falta encontrarla)
        esq = esquina(src_f)
        if esq and not .2 < esq['x_rel'] < .8: esq = None
        if not esq:
            esq = arista_esquina(src_f, (.65, .12))
            if esq and not .1 < esq['x_rel'] < .9: esq = None
            if esq: esq['por'] = 'pendientes'
    usadas = set()
    def _marca(segs):
        for t_ in segs: usadas.add(tuple(np.round(t_[3], 1)))
    def _libres(segs):
        return [t_ for t_ in segs if tuple(np.round(t_[3], 1)) not in usadas]
    def _tipo(clave, nombre, segs, norm, colores):
        """Lado a otra calle sin foto: fachada tipo de Moguer con los colores y plantas de la casa."""
        segs = _libres(segs)
        if sum(math.hypot(t_[3][2] - t_[3][0], t_[3][3] - t_[3][1]) for t_ in segs) < 2.5: return
        cX = segs[0][2]
        tamX = {'asp': None, 'pared': list(colores['pared']), 'zocalo': list(colores['zocalo']), 'ok': False,
                'sin_foto': True, 'esquina': True, 'calle': nombre}
        poner_fachada(clave, ref, segs, norm, cX, tamX); _marca(segs)
    if esq:
        _, nombreB, segsB, normB, _, _ = mejor
        ptsA = [(t_[3][0], t_[3][1]) for t_ in segsA] + [(t_[3][2], t_[3][3]) for t_ in segsA]
        ptsB = [(t_[3][0], t_[3][1]) for t_ in segsB] + [(t_[3][2], t_[3][3]) for t_ in segsB]
        pa, pb = min(((p, q) for p in ptsA for q in ptsB), key=lambda pq: math.dist(*pq))
        C = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2)
        lejosA = max(ptsA, key=lambda p: math.dist(p, C))
        nA = np.mean([t_[4] for t_ in segsA], axis=0); nB = np.mean([t_[4] for t_ in segsB], axis=0)
        v = -(nA + nB); der = (v[1], -v[0])
        a_izq = (lejosA[0] - C[0]) * der[0] + (lejosA[1] - C[1]) * der[1] < 0
        x = esq['x_rel']
        rA, rB = ((0, x + .02), (x - .02, 1)) if a_izq else ((x - .02, 1), (0, x + .02))
        esquinas[ref] = {'calle': nombreA, 'otra_calle': nombreB, 'arista': round(x, 3), 'por': esq.get('por', 'fugas')}
        tamA = recortar(ref, c0['pl'], ref, rA)
        if tamA: tamA['calle'] = nombreA; poner_fachada(ref, ref, segsA, normA, c0, tamA); _marca(segsA)
        cB = segsB[0][2]
        tamB = recortar(ref, cB['pl'], ref + '-2', rB)
        if tamB: tamB['calle'] = nombreB; poner_fachada(ref + '-2', ref, _libres(segsB), normB, cB, tamB); _marca(segsB)
        colores = tamA or tamB
        extra_c = otras_c[1:]
    else:
        tam = recortar(ref, c0['pl'])
        if tam: tam['calle'] = nombreA; poner_fachada(ref, ref, segsA, normA, c0, tam); _marca(segsA)
        colores = tam
        if mejor: esquinas_tipo[ref] = mejor[1]
        extra_c = otras_c
    # los demás lados de la casa que dan a otra calle: su fachada con los colores de la foto
    for k, o in enumerate(extra_c):
        if colores: _tipo(ref + '-' + str(k + 2 + bool(esq)), o[1], o[2], o[3], colores)
print(ZONA, 'esquinas partidas:', len(esquinas), '(por pendientes: %d)' % sum(e['por'] == 'pendientes' for e in esquinas.values()),
      'esquinas con el otro lado dibujado:', len(esquinas_tipo))

# --- casas con foto que no dan de frente a ninguna calle (campo, chalés retranqueados, calles que no están en
# OpenStreetMap): la foto va en la pared exterior que mejor mira a la vía más cercana (scripts/libre.py)
from libre import pared_libre
_polys = [P for P, _ in APLANAR]; _arbol = STRtree(_polys)
_vias = [c['ls'] for c in calles]
puestas = {t_['ref'] for t_ in fotos.values()}
n_libres = 0
for ref, partes_P in por_ref.items():
    if ref in puestas: continue
    src_f = os.path.join(DAT, 'fotos', ref + '.jpg')
    if not (os.path.exists(src_f) and os.path.getsize(src_f) > 1000): continue
    ar = pared_libre(partes_P, _vias, _polys, _arbol)
    if not ar: continue
    segs, normales = [], {}
    for ax, ay, bx, by, nx_, ny_, c in ar:
        a_l, b_l = [round(ax - CX, 2), round(-(ay - CY), 2)], [round(bx - CX, 2), round(-(by - CY), 2)]
        normales[(tuple(a_l), tuple(b_l))] = (nx_, -ny_)
        segs.append((0, [a_l, b_l], c, (ax, ay, bx, by), (nx_, ny_)))
    c0 = ar[0][6]
    m = Point((ar[0][0] + ar[-1][2]) / 2, (ar[0][1] + ar[-1][3]) / 2)
    via = min(calles, key=lambda c_: c_['ls'].distance(m)) if calles else None
    tam = recortar(ref, c0['pl'])
    if tam:
        tam['calle'] = (via['nombre'] or via['tipo']) if via else ''; tam['libre'] = True
        poner_fachada(ref, ref, segs, normales, c0, tam); n_libres += 1
print(ZONA, 'fotos en la pared que mira a la vía (sin calle pegada):', n_libres)

# --- suelos de las calles (scripts/suelos.py): el dibujo de la calle Andalucía, asfalto en carreteras y
# adoquín en las demás. Las texturas son comunes a todas las zonas (demo/suelo_*.jpg).
from suelos import anchos, cinta
casas_poly = [Polygon(f['geometry']['coordinates'][0]) for f in feats]
cerca = caja_m.buffer(30)
casas_poly = [P for P in casas_poly if P.is_valid and P.intersects(cerca)]
suelos = []
for c in calles:
    if c['tipo'] in ('footway', 'service', 'proposed', 'track', 'path', 'steps', 'cycleway', 'construction'): continue
    pts = [(x + CX, -z + CY) for x, z in c['p']]
    ancho, off = anchos(LineString(pts), casas_poly)
    modo = 'andalucia' if c['nombre'] == ANDALUCIA and c['tipo'] == 'pedestrian' else 'asfalto' if c['tipo'] in ASFALTO else 'adoquin'
    # solo el trozo dentro del recuadro (fuera no hay terreno); el dibujo de la calle Andalucía sigue contando
    # desde el principio de la línea para que los cuadrados caigan en su sitio
    dentro = LineString(pts).intersection(caja_m.buffer(-1))
    trozos = list(getattr(dentro, 'geoms', [dentro])) if not dentro.is_empty else []
    for tr in trozos:
        if tr.geom_type != 'LineString' or tr.length < 1: continue
        m = cinta(list(tr.coords), ancho, off, cota, CX, CY, modo, inicio=LineString(pts).project(Point(tr.coords[0])))
        if m: c['ancho'], c['off'] = ancho, off; suelos.append(m)
json.dump(suelos, open(os.path.join(OUT, 'suelos.json'), 'w'), separators=(',', ':'))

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

# --- fachadas genéricas: muros que dan a una calle y no llevan foto (partes que no son la principal, calles
# traseras, parcelas sin foto en otra calle...). El visor les pone una fachada típica por plantas en su color.
arbol_casas = STRtree([P for P, _ in APLANAR])
polys_casas = [P for P, _ in APLANAR]
n_gen = 0
for c in casas:
    if c.get('fuera'): continue
    ya = {(tuple(a), tuple(b)) for F in c.get('fach', []) for a, b in F['f']}
    ya |= {(b, a) for a, b in ya}
    r = [(x + CX, -z + CY) for x, z in c['r']]
    P = Polygon(r)
    if not P.is_valid: continue
    fg = []
    for k in range(len(r)):
        (ax, ay), (bx, by) = r[k], r[(k + 1) % len(r)]
        a_l, b_l = tuple(c['r'][k]), tuple(c['r'][(k + 1) % len(r)])
        if (a_l, b_l) in ya: continue
        lon = math.hypot(bx - ax, by - ay)
        if lon < 2.5: continue
        nx_, ny_ = (by - ay) / lon, -(bx - ax) / lon
        mx, my = (ax + bx) / 2, (ay + by) / 2
        if P.contains(Point(mx + nx_ * .5, my + ny_ * .5)): nx_, ny_ = -nx_, -ny_    # normal hacia fuera
        fuera_p = Point(mx + nx_ * 1.5, my + ny_ * 1.5)
        if any(polys_casas[i].contains(fuera_p) for i in arbol_casas.query(fuera_p)): continue   # medianera
        cerca = [de_fachada[i] for i in arbol_calles.query(Point(mx, my).buffer(9))]
        ok = False
        for cl in cerca:
            Ls = cl['ls']
            if Ls.distance(Point(mx, my)) > 9: continue
            sp = Ls.project(Point(mx, my)); p0 = Ls.interpolate(max(sp - 3, 0)); p1 = Ls.interpolate(min(sp + 3, Ls.length))
            dx, dy = p1.x - p0.x, p1.y - p0.y
            if abs((bx - ax) * dx + (by - ay) * dy) / (lon * math.hypot(dx, dy) + 1e-9) < .8: continue
            if Ls.distance(Point(mx + nx_, my + ny_)) < Ls.distance(Point(mx, my)): ok = True; break
        if ok: fg.append([list(a_l), list(b_l), round(nx_, 3), round(-ny_, 3)])
    if fg: c['fg'] = fg; n_gen += len(fg)
print(ZONA, 'fachadas genéricas:', n_gen)

# --- el terreno bajo cada casa (y bajo la iglesia), aplanado a su altura
for P, b in APLANAR:
    a0, b0, a1, b1 = P.bounds
    i0, i1 = max(0, int((a0 - E0) / 2)), min(nx - 1, int((a1 - E0) / 2) + 1)
    j0, j1 = max(0, int((N1 - b1) / 2)), min(ny - 1, int((N1 - b0) / 2) + 1)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            if Z[j, i] > b - .1 and P.contains(Point(E0 + (i + .5) * 2, N1 - (j + .5) * 2)): Z[j, i] = b - .1

json.dump({'origen_utm': [CX, CY], 'epsg': 25829, 'caja': [E0 - CX, -(N1 - CY), E1 - CX, -(N0 - CY)],
           'mdt': {'nx': nx, 'ny': ny, 'paso': 2, 'z': [round(v, 2) for v in Z.ravel().tolist()]},
           'calles': [{k: v for k, v in c.items() if k != 'ls'} for c in calles],
           'casas': casas, 'fotos': fotos, 'originales': originales, 'zona': ZZ}, open(os.path.join(OUT, 'escena.json'), 'w'), separators=(',', ':'))
# GLB con todos los elementos (los colores de vértice del glTF van en lineal)
malla = trimesh.util.concatenate(piezas) if piezas else trimesh.Trimesh()
malla.merge_vertices()
col = malla.visual.vertex_colors.astype(float)
col[:, :3] = ((col[:, :3] / 255) ** 2.2) * 255
malla.visual.vertex_colors = col.round().astype(np.uint8)
malla.export(os.path.join(OUT, 'elementos.glb'))            # para Godot, Unity, Blender...
# el mismo GLB en base64 dentro de un JSON, que es lo que carga la página (el visor de Claude no sirve .glb)
import base64
import gzip
json.dump({'gz': base64.b64encode(gzip.compress(open(os.path.join(OUT, 'elementos.glb'), 'rb').read(), 9)).decode()},
          open(os.path.join(OUT, 'elementos.glb.json'), 'w'))      # comprimido: la página lo descomprime
print('elementos:', cuenta, '·', len(malla.faces), 'triángulos')
# ortofoto PNOA del recuadro con margen, a 25 cm
fo = os.path.join(DAT, 'orto', ZONA + '.jpg'); os.makedirs(os.path.dirname(fo), exist_ok=True)
PXM = 4 if ZZ.get('fachadas', 0) >= 25 else 2       # las zonas de las afueras, con la ortofoto a 50 cm
if not os.path.exists(fo):
    url = ('https://www.ign.es/wms-inspire/pnoa-ma?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=OI.OrthoimageCoverage'
           f'&STYLES=&CRS=EPSG:25829&BBOX={E0},{N0},{E1},{N1}&WIDTH={int((E1 - E0) * PXM)}&HEIGHT={int((N1 - N0) * PXM)}&FORMAT=image/jpeg')
    import time
    for intento in range(4):                      # el IGN a veces devuelve un 502: se reintenta
        try:
            datos = urllib.request.urlopen(url, timeout=180).read()
            if datos[:2] == b'\xff\xd8': open(fo, 'wb').write(datos); break
        except Exception as e:
            print('ortofoto: reintento', intento + 1, e)
        time.sleep(10 * (intento + 1))
Image.open(fo).save(os.path.join(OUT, 'orto.jpg'), quality=78)
print(ZONA, len(casas), 'partes de casa,', n_fach, 'fachadas; rejilla', nx, 'x', ny)
