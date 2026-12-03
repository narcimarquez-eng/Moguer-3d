"""Suelos de las calles: el dibujo de la calle Andalucía y el adoquinado del resto.

- textura_andalucia(ancho): un tramo de la calle Andalucía de 5,2 m de largo (el paso del dibujo, medido en
  la ortofoto) por todo su ancho: losas claras de 40 cm con sus juntas y, en rojizo oscuro, el contorno de
  un cuadrado de 3,6 m alineado con la calle (entre uno y otro quedan 1,6 m), un cuadrado macizo de 80 cm
  en su centro. Junto a las fachadas, solo losa.
- textura_adoquin(): 2 × 2 m de adoquín de granito gris en hiladas a lo ancho de la calle, cada pieza con
  su tono, con juntas oscuras.
- anchos(calle, casas): ancho de la calle entre fachadas y cuánto se aparta su eje de la línea de
  OpenStreetMap, midiendo a cada lado hasta la casa más cercana.
Las texturas van en coordenadas de la calle: u a lo largo (se repite), v a lo ancho.
"""
import math
import numpy as np, cv2
from PIL import Image
from shapely.geometry import LineString, Point

PX = 100                                  # píxeles por metro
PERIODO = 5.2                              # paso de los cuadrados de la calle Andalucía (ortofoto)
LADO = 3.6                                 # lado de cada cuadrado
FASE = 2.75                                # dónde caen los cuadrados a lo largo de la línea de OSM (ortofoto)
LOSA = np.array([205, 200, 190], np.float32)
JUNTA = np.array([168, 162, 152], np.float32)
ROJO = np.array([122, 70, 58], np.float32)


def _ruido(h, w, s, a, rng):
    n = rng.standard_normal((h, w)).astype(np.float32)
    if s: n = cv2.GaussianBlur(n, (0, 0), s); n /= n.std() + 1e-6
    return n * a


def textura_andalucia(ancho=7.2, semilla=3):
    rng = np.random.default_rng(semilla)
    W, H = int(PERIODO * PX), int(ancho * PX)
    img = np.tile(LOSA, (H, W, 1)) + (_ruido(H, W, 0, 4, rng) + _ruido(H, W, 25, 4, rng))[..., None]
    # losas de 40 cm: cada una con un tono y juntas
    L = int(.4 * PX)
    for y in range(0, H, L):
        for x in range(0, W, L):
            img[y:y + L, x:x + L] *= 1 + rng.normal(0, .025)
    img[::L] = JUNTA; img[:, ::L] = JUNTA
    # cuadrados alineados con la calle, de 3,6 m de lado y separados 1,6 m (5,2 m de paso), medidos en la
    # ortofoto; banda de 22 cm y un cuadrado macizo de 80 cm en el centro
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    s_ = np.abs((xx - W / 2) / PX); t_ = np.abs((yy - H / 2) / PX)      # metros desde el centro del tramo
    lado, banda = LADO, .22
    cheb = np.maximum(s_, t_)
    img[(cheb <= lado / 2) & (cheb >= lado / 2 - banda)] = ROJO
    img[cheb <= .4] = ROJO
    img += _ruido(H, W, 1, 3, rng)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def textura_adoquin(semilla=5):
    """2 m × 2 m: hiladas de adoquines de 10 × 20 cm (20 a lo ancho de la calle), juntas oscuras."""
    rng = np.random.default_rng(semilla)
    T = 2 * PX; img = np.zeros((T, T, 3), np.float32)
    base = np.array([148, 146, 140], np.float32)
    aw, al = int(.2 * PX), int(.1 * PX)                      # a lo ancho (v) 20 cm, a lo largo (u) 10 cm
    for i, x in enumerate(range(0, T, al)):                  # cada hilada, a lo largo
        off = (aw // 2) if i % 2 else 0
        for y in range(-off, T, aw):
            tono = base * (1 + rng.normal(0, .07))           # cada piedra, un gris
            y0, y1 = max(0, y), min(T, y + aw)
            img[y0:y1, x:x + al] = tono
            # piedra algo abombada: más clara en el centro
            img[y0 + 2:y1 - 2, x + 2:x + al - 2] *= 1.04
            img[y0:y1, x:x + 1] = img[y0:y1, x + al - 1:x + al] = 70
            img[y0:y0 + 1, x:x + al] = 70
    img += _ruido(T, T, 0, 5, rng)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def anchos(linea, casas_poly, paso=4.0, maximo=12.0):
    """(ancho, desplazamiento) de una calle: a cada paso, la distancia a la primera casa a izquierda y derecha
    (perpendicular a la calle). El ancho es la mediana de la suma; el desplazamiento, cuánto hay que mover el
    eje hacia la izquierda (+) para que quede entre las dos fachadas."""
    L = linea.length
    if L < 1: return 5.0, 0.0
    izq, der = [], []
    for s in np.arange(paso / 2, L, paso):
        p = linea.interpolate(s); q = linea.interpolate(min(L, s + .5)); o = linea.interpolate(max(0, s - .5))
        dx, dy = q.x - o.x, q.y - o.y; n = math.hypot(dx, dy) or 1
        nx, ny = -dy / n, dx / n
        for lado, lista in ((1, izq), (-1, der)):
            rayo = LineString([(p.x, p.y), (p.x + lado * nx * maximo, p.y + lado * ny * maximo)])
            d = maximo
            for c in casas_poly:
                if c.intersects(rayo):
                    d = min(d, Point(p.x, p.y).distance(c.intersection(rayo)))
            lista.append(d)
    if not izq: return 5.0, 0.0                  # calle más corta que un paso: ancho corriente
    a, b = float(np.median(izq)), float(np.median(der))
    if a >= maximo and b >= maximo: return 6.0, 0.0
    if a >= maximo: a = min(b, 4.0)
    if b >= maximo: b = min(a, 4.0)
    return round(min(14, max(3, a + b)), 2), round((a - b) / 2, 2)


def cinta(puntos_utm, ancho, off, cota, CX, CY, modo, paso=1.5, inicio=0.0):
    """Malla de la calle: una cinta a lo largo de la línea de OpenStreetMap, movida off metros a la izquierda,
    de ancho metros, siguiendo el relieve (cota). Devuelve pos (x, y, z locales), uv e índices.
    modo 'andalucia': u en rombos (se repite), v de 0 a 1 a lo ancho; 'adoquin': u y v en tramos de 2 m."""
    ln = LineString(puntos_utm); L = ln.length
    if L < .5: return None
    ss = list(np.arange(0, L, paso)) + [L]
    pos, uv, idx = [], [], []
    vs = np.linspace(-ancho / 2, ancho / 2, 5)
    for i, s in enumerate(ss):
        p = ln.interpolate(s); a = ln.interpolate(max(0, s - .7)); b = ln.interpolate(min(L, s + .7))
        dx, dy = b.x - a.x, b.y - a.y; n = math.hypot(dx, dy) or 1
        nx, ny = -dy / n, dx / n                             # izquierda
        for v in vs:
            E, N = p.x + nx * (off + v), p.y + ny * (off + v)
            pos += [round(E - CX, 3), round(cota(E, N) + .03, 3), round(-(N - CY), 3)]
            if modo == 'andalucia': uv += [(s + inicio - FASE) / PERIODO + .5, (v + ancho / 2) / ancho]
            else: uv += [(s + inicio) / 2.0, (v + ancho / 2) / 2.0]
        if i:
            k = len(vs)
            for j in range(k - 1):
                a0, a1, b0, b1 = (i - 1) * k + j, (i - 1) * k + j + 1, i * k + j, i * k + j + 1
                idx += [a0, b0, a1, a1, b0, b1]
    return {'modo': modo, 'pos': pos, 'uv': [round(x, 4) for x in uv], 'idx': idx}


def textura_asfalto(semilla=7):
    """2 × 2 m de asfalto: gris oscuro con grano de árido y algo de manchas."""
    rng = np.random.default_rng(semilla)
    T = 2 * PX
    img = np.full((T, T, 3), 78, np.float32) + (_ruido(T, T, 0, 9, rng) + _ruido(T, T, 12, 6, rng))[..., None]
    arido = rng.random((T, T)) > .985
    img[arido] += 35
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


if __name__ == '__main__':
    import os, sys
    dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'demo')
    textura_andalucia(8.07).save(os.path.join(dest, 'suelo_andalucia.jpg'), quality=85)
    textura_adoquin().save(os.path.join(dest, 'suelo_adoquin.jpg'), quality=85)
    textura_asfalto().save(os.path.join(dest, 'suelo_asfalto.jpg'), quality=85)
