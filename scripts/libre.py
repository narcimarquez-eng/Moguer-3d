"""Fachada de una casa con foto que no tiene ninguna pared pegada y paralela a una calle (casas del campo,
chalés retranqueados, calles que no están en OpenStreetMap): la pared exterior (no medianera) que mejor mira
al camino o calle más cercano, sea del tipo que sea, y las que siguen en su misma línea."""
import math
from shapely.geometry import Point


def pared_libre(partes, calles_ls, casas_poly, arbol_casas, larga_min=2.5):
    """partes: [(poligono, casa, anillo UTM)]; calles_ls: [LineString] (todas las vías); casas_poly y
    arbol_casas: todas las casas (para saber si una pared es medianera). Devuelve la lista de aristas
    [(ax, ay, bx, by, nx, ny, casa)] de la fachada, orientadas de izquierda a derecha mirándolas desde fuera,
    o [] si la casa no tiene ninguna pared exterior."""
    aristas = []
    for P, c, ring in partes:
        for k in range(len(ring) - 1):
            (ax, ay), (bx, by) = ring[k], ring[k + 1]
            lon = math.hypot(bx - ax, by - ay)
            if lon < 1.0: continue
            nx, ny = (by - ay) / lon, -(bx - ax) / lon
            mx, my = (ax + bx) / 2, (ay + by) / 2
            if P.contains(Point(mx + nx * .3, my + ny * .3)): nx, ny = -nx, -ny      # normal hacia fuera
            fuera = Point(mx + nx * 1.5, my + ny * 1.5)
            if any(casas_poly[i].contains(fuera) for i in arbol_casas.query(fuera)): continue   # medianera
            aristas.append([ax, ay, bx, by, nx, ny, c, lon, mx, my])
    if not aristas: return []
    def puntua(a):
        ax, ay, bx, by, nx, ny, c, lon, mx, my = a
        m = Point(mx, my)
        if calles_ls:
            L = min(calles_ls, key=lambda l: l.distance(m)); d = L.distance(m)
            q = L.interpolate(L.project(m)); vx, vy = q.x - mx, q.y - my; n = math.hypot(vx, vy) or 1
            mira = (nx * vx + ny * vy) / n                    # 1: mira de frente a la vía
        else:
            d, mira = 100.0, 0.0
        return lon * (1 + 2 * max(mira, 0)) / (1 + d / 25)
    mejor = max((a for a in aristas if a[7] >= larga_min), key=puntua, default=None)
    if mejor is None: mejor = max(aristas, key=lambda a: a[7])
    ax, ay, bx, by, nx, ny = mejor[:6]
    # las paredes exteriores en la misma línea y mirando igual forman la fachada
    linea = [a for a in aristas if a[4] * nx + a[5] * ny > .97
             and abs((a[8] - ax) * nx + (a[9] - ay) * ny) < 1.0]
    rx, ry = -ny, nx                                          # derecha del que mira la fachada desde fuera
    out = []
    for a in linea:
        a0, a1, b0, b1 = a[0], a[1], a[2], a[3]
        if (b0 - a0) * rx + (b1 - a1) * ry < 0: a0, a1, b0, b1 = b0, b1, a0, a1
        out.append((a0, a1, b0, b1, a[4], a[5], a[6]))
    out.sort(key=lambda s: ((s[0] + s[2]) / 2) * rx + ((s[1] + s[3]) / 2) * ry)
    return out
