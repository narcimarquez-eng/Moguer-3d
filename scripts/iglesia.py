"""Coloca el modelo de la iglesia de Santa María de la Granada (glb hecho a mano) en su sitio.

El modelo está a escala reducida (el cuerpo de la iglesia mide 1,17 × 2,05 unidades: nave a lo largo de Z, torre
en +Z y lado -X, cúpula hacia -Z). Se ajusta a la huella de OpenStreetMap (60,8 × 34 m): escala 29,5, la torre
al suroeste y la cúpula al noreste, como en la ortofoto. Escribe demo/iglesia.json (el glb en base64 y dónde
va) y da huella() para quitar las casas del Catastro que caen debajo.
"""
import base64, json, math, os
import numpy as np, rasterio
from pyproj import Transformer
from shapely.geometry import Polygon, box
from shapely import affinity
DAT = '/home/user/datos'
GLB = os.path.join(DAT, 'modelos', 'iglesia_granada.glb')
ESCALA = 29.5
M0 = (-0.1, -0.192)                       # centro del cuerpo de la iglesia en el modelo (x, z)
SUELO_MODELO = 0.027                       # altura del suelo de la iglesia en el modelo
OCULTAR = ('IG_Plaza', 'IG_Palmera', 'IG_Farola')   # la plaza del modelo y lo que hay en ella: ya lo pone el pueblo


def _osm():
    t = Transformer.from_crs(4326, 25829, always_xy=True)
    for e in json.load(open(os.path.join(DAT, 'osm_calles.json')))['elements']:
        if e.get('type') == 'way' and e.get('tags', {}).get('name') == 'Iglesia de Santa María de la Granada':
            return Polygon([t.transform(p['lon'], p['lat']) for p in e['geometry']])


def colocacion():
    P = _osm(); R = P.minimum_rotated_rectangle; c = list(R.exterior.coords)
    lados = [(math.dist(c[i], c[i + 1]), (c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1])) for i in range(2)]
    _, (ux, uy) = max(lados); n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    if ux < 0: ux, uy = -ux, -uy                         # el eje largo hacia el noreste (la cúpula)
    E, N = R.centroid.x, R.centroid.y
    return E, N, ux, uy


def a_utm(x, z):
    E, N, ux, uy = colocacion(); xp, zp = x - M0[0], z - M0[1]
    return E + ESCALA * (xp * uy - zp * ux), N + ESCALA * (-xp * ux - zp * uy)


def huella():
    """La iglesia, la sacristía y los patios con su tapia, en UTM: lo que el modelo ocupa en el suelo."""
    partes = [(-0.71, -1.22, 0.52, 0.94), (0.48, 0.5, 0.77, 0.55), (0.48, -1.235, 1.435, -0.05), (0.48, -0.07, 0.77, 0.55)]
    from shapely.ops import unary_union
    return unary_union([Polygon([a_utm(x, z) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]) for x0, z0, x1, z1 in partes])


def suelo():
    mdt = rasterio.open(os.path.join(DAT, 'mdt02.tif'))
    H = huella(); E, N, _, _ = colocacion()
    vals = [v[0] for v in mdt.sample([(E, N)] + [tuple(p) for p in H.exterior.coords])]
    return float(np.median(vals))


if __name__ == '__main__':
    E, N, ux, uy = colocacion()
    out = os.path.join(os.path.dirname(__file__), '..', 'demo', 'iglesia.json')
    json.dump({'utm': [round(E, 2), round(N, 2)], 'giro': round(math.atan2(-ux, uy), 5), 'escala': ESCALA,
               'centro_modelo': [M0[0], SUELO_MODELO, M0[1]], 'suelo': round(suelo(), 2), 'ocultar': OCULTAR,
               'huella': [[round(x, 2), round(y, 2)] for x, y in huella().exterior.coords],
               'glb': base64.b64encode(open(GLB, 'rb').read()).decode()}, open(out, 'w'), separators=(',', ':'))
    print('iglesia en', round(E, 1), round(N, 1), 'giro', round(math.degrees(math.atan2(-ux, uy)), 1), '°, suelo', round(suelo(), 2),
          'm, huella', round(huella().area), 'm²,', round(os.path.getsize(out) / 1e6, 1), 'MB')
