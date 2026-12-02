"""Balcones, rejas, cornisas e impostas de una fachada, sacados de su foto y construidos en 3D.

detectar(img, z, plantas) busca en la foto enderezada (con las zonas de zonas.py):
- Balcones: en cada planta alta, la franja de algo menos de un metro por encima del forjado. Donde hay
  balcón esa franja está ocupada por la barandilla y el hueco oscuro de la puerta balconera; donde hay
  una ventana normal, por debajo del alféizar hay pared. Las columnas oscuras seguidas dan el ancho de
  cada balcón (sueltos o corridos).
- Huecos de la planta baja: zonas oscuras con forma de rectángulo. Las que llegan al suelo son puertas;
  las que empiezan más arriba son ventanas, que en Moguer llevan casi siempre reja saliente.
- Cornisa: la línea de cornisa de zonas.py, con el color de la foto en esa franja.
- Impostas: líneas de forjado muy marcadas (moldura entre plantas).
Todo en coordenadas de la foto: u de 0 a 1 a lo ancho y alturas en metros sobre el suelo.

construir(elems, segs, base, veces, normal) pone los elementos sobre los tramos de la fachada 3D y
devuelve mallas de trimesh (con color por vértice), listas para exportar a GLB.
"""
import math
import numpy as np, cv2, trimesh

HIERRO = [28, 28, 30, 255]


def fila_a_metros(z, h):
    """Función fila de la foto -> metros sobre el suelo, con los puntos de control de zonas.py."""
    v = np.array(z['v'])
    filas = (1 - v[:, 0]) * (h - 1)
    orden = np.argsort(filas)
    return lambda y: float(np.interp(y, filas[orden], v[orden, 1]))


def detectar(img, z, plantas):
    a = np.asarray(img.convert('RGB')); h, w = a.shape[:2]
    gris = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tope = z['filas']['tope']; lineas = z['filas']['lineas']; cornisa = z['filas']['cornisa']
    fachada = np.arange(h)[:, None] >= tope[None, :]
    pared = np.percentile(gris[fachada], 70) if fachada.any() else 200
    oscuro = (cv2.blur(gris, (3, 3)) < pared * .55) & fachada
    # persianas y contraventanas: no son oscuras, pero tienen otro color que la cal o un rayado de lamas
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    claros = fachada & (gris > np.percentile(gris[fachada], 55)) if fachada.any() else fachada
    ref_lab = np.median(lab[claros], axis=0) if claros.any() else np.array([235, 128, 128], np.float32)
    dist = np.linalg.norm(cv2.blur(lab, (5, 5)) - ref_lab, axis=2)
    gy_ = np.abs(cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3)); gx_ = np.abs(cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3))
    lamas = cv2.blur(((gy_ > 10) & (gx_ < 10)).astype(np.float32), (9, 9))
    persiana = ((dist > 30) | (lamas > .28)) & fachada & ~oscuro
    m = fila_a_metros(z, h)
    px_m = (lineas[0] - lineas[-1]) / max(1e-6, z['hf'])   # píxeles por metro (en vertical)
    escala_u = 1 / w
    elems = []

    gx_all = np.abs(cv2.Sobel(gris, cv2.CV_32F, 1, 0, ksize=3)) > 45
    # --- balcones de las plantas altas
    for k in range(1, len(lineas) - 1):
        y = lineas[k]; fh = lineas[k] - lineas[k + 1]
        y0, y1 = int(y - .30 * fh), int(y - .04 * fh)
        if y1 <= y0 + 2: continue
        dens = oscuro[y0:y1].mean(0)
        dens = np.convolve(dens, np.ones(5) / 5, mode='same')
        # barrotes: muchas rayas verticales seguidas en la franja
        barrotes = np.convolve(gx_all[y0:y1].mean(0), np.ones(9) / 9, mode='same')
        on = (dens > .22) | (barrotes > .2)
        on = cv2.morphologyEx(on.astype(np.uint8).reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, max(3, int(.25 * px_m))), np.uint8)).ravel() > 0
        for x0, x1 in tramos(on):
            ancho_m = (x1 - x0) / px_m
            if ancho_m < .6: continue
            # dónde está la barandilla en la foto: filas seguidas con barrotes en ese ancho
            r0, r1 = max(0, int(y - .65 * fh)), min(h, int(y + .25 * fh))
            fil = np.convolve(gx_all[r0:r1, x0:x1].mean(1) + oscuro[r0:r1, x0:x1].mean(1) * .5, np.ones(3) / 3, mode='same')
            run = max(tramos(fil > .2), key=lambda t: t[1] - t[0], default=None)
            ybar, alto = y, 1.0
            if run:
                top, bot = r0 + run[0], r0 + run[1]
                if .5 < (bot - top) / px_m < 1.5: ybar, alto = bot, m(top) - m(bot)
            margen = .15 * px_m
            elems.append({'tipo': 'balcon', 'u0': max(0, (x0 - margen) * escala_u), 'u1': min(1, (x1 + margen) * escala_u),
                          'y': m(ybar), 'alto': round(min(1.2, max(.8, alto)), 2), 'vuelo': .5 if ancho_m < 3 else .6,
                          '_px': (int(x0), int(x1), int(ybar - alto * px_m), int(ybar))})

    # --- huecos de cada planta: ventanas, puertas balconeras y puertas
    balcones = [e for e in elems if e['tipo'] == 'balcon']
    for k in range(len(lineas) - 1):
        pb0, pb1 = lineas[k + 1], lineas[k]
        mask = np.zeros_like(oscuro); mask[pb0:pb1] = oscuro[pb0:pb1]
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, yy, ww, hh, area = st[i]
            if ww / px_m < .45 or hh / px_m < .7 or ww / px_m > 3.5: continue
            if area / (ww * hh) < .45: continue
            abajo_m = m(yy + hh); arriba_m = m(yy)
            if arriba_m - abajo_m > 3.2 or arriba_m - abajo_m < .6: continue
            u0, u1 = x * escala_u, (x + ww) * escala_u
            if k == 0 and abajo_m < .35:
                # ¿llega de verdad al suelo? En una puerta lo de abajo es del mismo color que el resto del
                # hueco; bajo una ventana hay zócalo o pared. Si no es puerta, se busca dónde empieza el hueco.
                cx0, cx1 = x + ww // 4, x + 3 * ww // 4
                fila_m = lambda mm: int(round((1 - np.interp(mm, [p[1] for p in z['v']], [p[0] for p in z['v']])) * (h - 1)))
                arriba_col = np.median(a[fila_m(min(arriba_m - .2, 1.8)):fila_m(1.0), cx0:cx1].reshape(-1, 3), 0) if fila_m(1.0) > fila_m(min(arriba_m - .2, 1.8)) else None
                if arriba_col is not None:
                    base_col = lambda mm, c0, c1: np.median(a[fila_m(mm + .1):fila_m(mm) + 1, c0:c1].reshape(-1, 3), 0)
                    dif = lambda mm: np.linalg.norm(base_col(mm, cx0, cx1) - arriba_col)
                    # el zócalo del resto de la fachada (fuera del hueco), a la misma altura
                    fuera = np.ones(w, bool); fuera[max(0, x - 5):x + ww + 5] = False
                    franja = a[fila_m(.3):fila_m(.1) + 1][:, fuera].reshape(-1, 3)
                    zoc_col = np.median(franja, 0) if len(franja) else arriba_col
                    abajo = base_col(.15, cx0, cx1)
                    es_ventana = np.linalg.norm(abajo - zoc_col) + 10 < np.linalg.norm(abajo - arriba_col)
                    if es_ventana or dif(.15) > 45:          # abajo es zócalo o pared: ventana
                        alfeizar = next((mm for mm in np.arange(.2, 1.6, .05) if dif(mm) < 30), .9)
                        abajo_m = round(float(alfeizar), 2)
            # ¿tiene barrotes? (muchas rayas verticales dentro del hueco): entonces lleva reja en 3D
            barras = gx_all[yy:yy + hh, x:x + ww].mean() if hh > 0 and ww > 0 else 0
            if k == 0:
                if abajo_m < .35:
                    clase, abajo_m = 'puerta', 0.0
                    elems.append({'tipo': 'puerta', 'u0': u0, 'u1': u1, 'y0': 0, 'y1': arriba_m})
                    if barras > .22:                         # ventana de reja hasta el suelo
                        elems.append({'tipo': 'reja', 'u0': (x - 2) * escala_u, 'u1': (x + ww + 2) * escala_u,
                                      'y0': .12, 'y1': arriba_m + .05})
                else:
                    clase = 'ventana'
                    elems.append({'tipo': 'reja', 'u0': (x - 2) * escala_u, 'u1': (x + ww + 2) * escala_u,
                                  'y0': abajo_m - .05, 'y1': arriba_m + .05})
            else:
                bal = next((bb for bb in balcones if bb['u0'] <= (u0 + u1) / 2 <= bb['u1'] and abs(abajo_m - bb['y']) < .6), None)
                if bal: clase, abajo_m = 'balconera', bal['y']
                else: clase = 'ventana'
            elems.append({'tipo': 'hueco', 'clase': clase, 'u0': u0, 'u1': u1, 'y0': round(abajo_m, 2), 'y1': round(arriba_m, 2)})

    # --- puertas balconeras que no salen enteras (los barrotes las parten): el hueco oscuro sobre cada balcón
    for bb in balcones:
        if any(e['tipo'] == 'hueco' and e['clase'] == 'balconera' and bb['u0'] <= (e['u0'] + e['u1']) / 2 <= bb['u1'] for e in elems):
            continue
        x0, x1, ytop, ybot = bb['_px']
        r0 = max(0, int(ytop - 1.4 * px_m))
        zona = oscuro[r0:ytop, x0:x1]
        if zona.size == 0: continue
        for c0, c1 in tramos(np.convolve(zona.mean(0), np.ones(5) / 5, mode='same') > .35):
            if (c1 - c0) / px_m < .5: continue
            filas = zona[:, c0:c1].mean(1) > .4
            if not filas.any(): continue
            arriba = r0 + int(np.argmax(filas))
            alto_m = m(arriba) - bb['y']
            if 1.2 < alto_m < 3.0:
                elems.append({'tipo': 'hueco', 'clase': 'balconera', 'u0': (x0 + c0) * escala_u, 'u1': (x0 + c1) * escala_u,
                              'y0': round(bb['y'], 2), 'y1': round(m(arriba), 2)})

    huecos_px = []
    def ya_hay(u0, u1, y0, y1):
        for e in elems:
            if e['tipo'] != 'hueco': continue
            if min(u1, e['u1']) - max(u0, e['u0']) > .3 * (u1 - u0) and min(y1, e['y1']) - max(y0, e['y0']) > .3 * (y1 - y0): return True
        return False

    # --- ventanas de las plantas altas con la persiana o la contraventana cerrada
    for k in range(1, len(lineas) - 1):
        pb0, pb1 = lineas[k + 1], lineas[k]
        mask = np.zeros(oscuro.shape, np.uint8); mask[pb0:pb1] = persiana[pb0:pb1]
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 7), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, yy, ww, hh, area = st[i]
            wm, hm = ww / px_m, hh / px_m
            if not (.5 < wm < 2.2 and .9 < hm < 2.6) or hh < ww * .9 or area / (ww * hh) < .6: continue
            u0, u1, y0m, y1m = x * escala_u, (x + ww) * escala_u, round(m(yy + hh), 2), round(m(yy), 2)
            if ya_hay(u0, u1, y0m, y1m): continue
            bal = next((bb for bb in balcones if bb['u0'] <= (u0 + u1) / 2 <= bb['u1'] and abs(y0m - bb['y']) < .6), None)
            elems.append({'tipo': 'hueco', 'clase': 'balconera' if bal else 'ventana', 'persiana': True,
                          'u0': u0, 'u1': u1, 'y0': round(bal['y'], 2) if bal else y0m, 'y1': y1m})

    # --- todo balcón tiene su puerta: si no se ha visto (persiana bajada), una del ancho del balcón
    for bb in balcones:
        if any(e['tipo'] == 'hueco' and e['clase'] == 'balconera' and bb['u0'] <= (e['u0'] + e['u1']) / 2 <= bb['u1'] for e in elems):
            continue
        ancho_u = bb['u1'] - bb['u0']; ancho_m = ancho_u * w / px_m
        if ancho_m > 3.2: continue                      # balcón corrido: sus puertas no se pueden adivinar
        hueco_u = min(ancho_u * .7, 1.1 * px_m / w)
        c = (bb['u0'] + bb['u1']) / 2
        elems.append({'tipo': 'hueco', 'clase': 'balconera', 'supuesta': True, 'u0': c - hueco_u / 2, 'u1': c + hueco_u / 2,
                      'y0': round(bb['y'], 2), 'y1': round(min(bb['y'] + 2.2, z['hf'] - .4), 2)})

    # --- cornisa, con el color de la foto en esa franja
    yc = int(cornisa)
    franja = a[max(0, yc - int(.25 * px_m)):yc + 2].reshape(-1, 3)
    color = np.median(franja, 0) if len(franja) else np.array([235, 232, 225])
    g = min(1.45, 240 / max(color.max(), 1)); color = np.clip(color * g, 0, 255)
    elems.append({'tipo': 'cornisa', 'y': m(yc), 'color': [int(c) for c in color]})

    # --- impostas: líneas de forjado muy marcadas
    from zonas import perfil_horizontal
    p = perfil_horizontal(a, tope)
    for k in range(1, len(lineas) - 1):
        if p[lineas[k]] > .45: elems.append({'tipo': 'imposta', 'y': m(lineas[k])})
    return elems


def tramos(on):
    out, x0 = [], None
    for x, v in enumerate(list(on) + [False]):
        if v and x0 is None: x0 = x
        if not v and x0 is not None: out.append((x0, x)); x0 = None
    # unir tramos separados por menos de 6 píxeles (barrotes con mucho hueco)
    j = []
    for t in out:
        if j and t[0] - j[-1][1] < 6: j[-1] = (j[-1][0], t[1])
        else: j.append(t)
    return j


# ------------------------------------------------------------------ geometría

def caja(p0, eu, en, ey, du, dn, dy, color):
    """Caja con un vértice en p0 y aristas du·eu, dn·en, dy·ey (ejes de la fachada)."""
    m = trimesh.creation.box(extents=[1, 1, 1])
    v = m.vertices + .5
    m.vertices = p0 + np.outer(v[:, 0] * du, eu) + np.outer(v[:, 1] * dn, en) + np.outer(v[:, 2] * dy, ey)
    # si los ejes de la fachada van al revés (según hacia dónde mire), la caja queda vuelta del revés:
    # se le da la vuelta a las caras para que se vean las de fuera
    if np.dot(np.cross(eu * du, en * dn), ey * dy) < 0: m.invert()
    m.visual.vertex_colors = np.tile(color, (len(m.vertices), 1))
    return m


def perfil(p0, eu, en, ey, largo, pts, color):
    """Moldura: extrusión de un perfil [(vuelo, altura), ...] a lo largo de eu."""
    pts = list(pts)
    V, F = [], []
    for i, (a_, b_) in enumerate(pts):
        V.append(p0 + en * a_ + ey * b_); V.append(p0 + eu * largo + en * a_ + ey * b_)
    for i in range(len(pts) - 1):
        a0, a1, b0, b1 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        F += [[a0, a1, b1], [a0, b1, b0]]
    # tapas de los extremos
    n = len(pts)
    for i in range(1, n - 1):
        F.append([0, 2 * i, 2 * (i + 1)]); F.append([1, 2 * (i + 1) + 1, 2 * i + 1])
    m = trimesh.Trimesh(vertices=np.array(V), faces=np.array(F), process=False)
    if m.volume < 0: m.invert()                  # caras hacia fuera
    m.visual.vertex_colors = np.tile(color, (len(V), 1))
    return m


def placa(p0, ea, eb, la, lb, color):
    """Rectángulo plano (2 triángulos) de la·ea por lb·eb: barrotes finos, que de frente se ven igual que una
    caja y pesan seis veces menos."""
    V = np.array([p0, p0 + ea * la, p0 + ea * la + eb * lb, p0 + eb * lb])
    m = trimesh.Trimesh(vertices=V, faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False)
    m.visual.vertex_colors = np.tile(color, (4, 1))
    return m


def barandilla(p0, eu, en, ey, largo, vuelo, alto=1.0):
    """Barandilla de hierro de un balcón: pasamanos, barra baja y barrotes cada 12 cm, con laterales."""
    piezas = []
    g = .025
    frente = p0 + en * (vuelo - .04)
    piezas.append(caja(frente + ey * (alto - .04), eu, en, ey, largo, .05, .04, HIERRO))
    piezas.append(caja(frente + ey * .08, eu, en, ey, largo, .03, .03, HIERRO))
    for s in np.arange(.05, largo - .02, .12):
        piezas.append(placa(frente + eu * s, eu, ey, g, alto - .04, HIERRO))
    for lado in (0, largo - .04):            # laterales
        base = p0 + eu * lado
        piezas.append(caja(base + ey * (alto - .04), eu, en, ey, .04, vuelo, .04, HIERRO))
        for d in np.arange(.08, vuelo - .04, .12):
            piezas.append(placa(base + en * d, en, ey, g, alto - .04, HIERRO))
    return piezas


def reja(p0, eu, en, ey, largo, alto, vuelo=.14):
    """Reja de ventana saliente (cierro): marco y barrotes verticales y horizontales."""
    piezas = []
    g = .022
    f = p0 + en * vuelo
    for s in np.arange(0, largo + 1e-6, .11):
        piezas.append(placa(f + eu * min(s, largo - g), eu, ey, g, alto, HIERRO))
    for t in np.linspace(0, alto - g, max(3, int(alto / .35) + 1)):
        piezas.append(placa(f + ey * t, eu, ey, largo, g, HIERRO))
    for lado in (0, largo - g):
        piezas.append(caja(p0 + eu * lado, eu, en, ey, g, vuelo, g, HIERRO))
        piezas.append(caja(p0 + eu * lado + ey * (alto - g), eu, en, ey, g, vuelo, g, HIERRO))
    return piezas


def construir(elems, segs, base, veces, normal_de, pared, alto_tejado):
    """Coloca los elementos sobre los tramos de la fachada.

    segs: tramos [[ax, az], [bx, bz]] ordenados de izquierda a derecha según se mira desde la calle.
    veces: cuántas veces se repite la foto a lo largo de la fachada.
    normal_de(a, b): vector unitario (x, z) hacia la calle.
    """
    largos = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]; total = sum(largos)
    ey = np.array([0., 1., 0.])
    piezas = []
    pared = list(pared) + [255]
    sombra = [int(c * .82) for c in pared[:3]] + [255]

    def en_fachada(s):
        """Distancia s a lo largo de la fachada -> (tramo, punto 3D, eu, en)."""
        acc = 0
        for (a, b), L in zip(segs, largos):
            if s <= acc + L + 1e-6 or (a, b) == segs[-1]:
                t = (s - acc) / L
                eu = np.array([b[0] - a[0], 0, b[1] - a[1]]) / L
                nx, nz = normal_de(a, b)
                return np.array([a[0] + (b[0] - a[0]) * t, base, a[1] + (b[1] - a[1]) * t]), eu, np.array([nx, 0, nz]), acc + L - s
            acc += L

    def tramos_u(u0, u1):
        """Los trozos de fachada (en metros) que ocupa [u0, u1] de la foto, con sus repeticiones."""
        for r in range(veces):
            s0 = (r + u0) / veces * total; s1 = (r + u1) / veces * total
            # partir por tramos de fachada para que cada pieza vaya recta
            acc = 0
            for L in largos:
                a_, b_ = max(s0, acc), min(s1, acc + L)
                if b_ - a_ > .2: yield a_, b_
                acc += L

    for e in elems:
        t = e['tipo']
        if t == 'cornisa':
            # moldura a todo lo largo: filete, cuarto bocel y vuelo, rematando en la azotea
            y = e['y']; col = list(e['color']) + [255]
            for s0, s1 in tramos_u(0, 1):
                p, eu, en, _ = en_fachada(s0)
                prof = [(0, -.28), (.06, -.26), (.1, -.18), (.2, -.08), (.26, -.02), (.26, .06), (0, .06)]
                piezas.append(perfil(p + ey * y, eu, en, ey, s1 - s0, prof, col))
        elif t == 'imposta':
            for s0, s1 in tramos_u(0, 1):
                p, eu, en, _ = en_fachada(s0)
                piezas.append(perfil(p + ey * e['y'], eu, en, ey, s1 - s0, [(0, -.1), (.06, -.08), (.06, .02), (0, .04)], pared))
        elif t == 'balcon':
            for s0, s1 in tramos_u(e['u0'], e['u1']):
                p, eu, en, _ = en_fachada(s0); L = s1 - s0; v = e['vuelo']
                losa = p + ey * (e['y'] - .12)
                piezas.append(caja(losa, eu, en, ey, L, v, .12, sombra))           # losa de mármol o ladrillo
                piezas.append(perfil(losa + en * 0, eu, en, ey, L, [(0, -.12), (v * .6, -.06), (v, 0)], sombra))  # moldura bajo la losa
                piezas += barandilla(losa + ey * .12, eu, en, ey, L, v, e.get('alto', 1.0))
        elif t == 'reja':
            for s0, s1 in tramos_u(e['u0'], e['u1']):
                p, eu, en, _ = en_fachada(s0)
                piezas += reja(p + ey * e['y0'], eu, en, ey, s1 - s0, e['y1'] - e['y0'])
                piezas.append(caja(p + ey * (e['y0'] - .06), eu, en, ey, s1 - s0, .18, .06, sombra))  # poyete
        elif t == 'hueco' and e['clase'] == 'ventana':
            for s0, s1 in tramos_u(e['u0'], e['u1']):
                p, eu, en, _ = en_fachada(s0)
                piezas.append(caja(p - eu * .05 + ey * (e['y0'] - .06), eu, en, ey, s1 - s0 + .1, .08, .06, sombra))  # alféizar
        elif t == 'puerta':
            for s0, s1 in tramos_u(e['u0'], e['u1']):
                p, eu, en, _ = en_fachada(s0)
                piezas.append(caja(p, eu, en, ey, s1 - s0, .2, .04, sombra))       # escalón de entrada
    return piezas


def borrar_barandillas(img, elems):
    """Quita de la foto las barandillas que ya están en 3D: rellena sus barrotes con lo que los rodea."""
    from PIL import Image
    a = np.asarray(img.convert('RGB')).copy()
    gris = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    mask = np.zeros(gris.shape, np.uint8)
    for e in elems:
        if e['tipo'] != 'balcon' or '_px' not in e: continue
        x0, x1, y0, y1 = e['_px']
        y0, y1 = max(0, y0), min(a.shape[0], y1 + 2)
        trozo = gris[y0:y1, x0:x1].astype(np.float32)
        if trozo.size == 0: continue
        claro = np.percentile(trozo, 85)
        d = (trozo < claro * .7).astype(np.uint8)
        hueco = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # la puerta balconera se queda
        mask[y0:y1, x0:x1] = ((d > 0) & (hueco == 0)).astype(np.uint8) * 255
    if not mask.any(): return img
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return Image.fromarray(cv2.inpaint(a, mask, 4, cv2.INPAINT_TELEA))


def tapar(img, rects, z):
    """Quita de la foto lo marcado con la herramienta «Tapar» del editor (personas, coches, toldos…).

    rects: [{'u0','u1','y0','y1'}] con u de 0 a 1 a lo ancho y alturas en metros. Cada recuadro se rellena
    con el trozo de fachada de al lado (a la izquierda o a la derecha, el que tenga más foto libre), a la
    misma altura: en una calle las plantas bajas se repiten, así que queda mucho mejor que difuminar.
    Los bordes se funden con un relleno suave de pocos píxeles."""
    from PIL import Image
    if not rects: return img
    rgba = img.mode == 'RGBA'
    a = np.asarray(img.convert('RGBA' if rgba else 'RGB')).copy(); h, w = a.shape[:2]
    V = np.array(z['v']); o = np.argsort(V[:, 1])
    fila = lambda m: int(round((1 - np.interp(m, V[o, 1], V[o, 0])) * (h - 1)))
    tapado = np.zeros((h, w), bool)
    cajas = []
    for r in rects:
        x0, x1 = int(max(0, r['u0']) * w), int(min(1, r['u1']) * w)
        y0, y1 = fila(r['y1']), fila(r['y0']) + 1
        y0, y1 = max(0, y0), min(h, y1)
        if x1 - x0 < 2 or y1 - y0 < 2: continue
        cajas.append((x0, x1, y0, y1)); tapado[y0:y1, x0:x1] = True
    for x0, x1, y0, y1 in cajas:
        ancho = x1 - x0
        opciones = []
        for dx in (-ancho, ancho, -2 * ancho, 2 * ancho):
            sx0, sx1 = x0 + dx, x1 + dx
            if sx0 < 0 or sx1 > w: continue
            libre = 1 - tapado[y0:y1, sx0:sx1].mean()
            opciones.append((libre - abs(dx) / (4 * w), dx))
        if not opciones: continue
        dx = max(opciones)[1]
        a[y0:y1, x0:x1, :3] = a[y0:y1, x0 + dx:x1 + dx, :3]
    # fundir los bordes
    borde = np.zeros((h, w), np.uint8)
    for x0, x1, y0, y1 in cajas:
        borde[max(0, y0 - 3):y1 + 3, max(0, x0 - 3):x1 + 3] = 255
        borde[y0 + 3:y1 - 3, x0 + 3:x1 - 3] = 0
    rgb = cv2.inpaint(np.ascontiguousarray(a[..., :3]), borde, 3, cv2.INPAINT_TELEA)
    a[..., :3] = rgb
    return Image.fromarray(a, 'RGBA' if rgba else 'RGB')


def vuelo_zocalo(img, z, elems, giro, alto_z):
    """Cuánto sobresale el zócalo de la pared, por triangulación con el ángulo de la cámara.

    La foto está enderezada para el plano de la pared. Un zócalo que sobresale p metros queda en otro plano,
    más cerca de la cámara, y en la foto enderezada se ve corrido de lado p·tan(giro), donde giro es el
    ángulo entre la cámara y la fachada (sale al enderezar). Junto a cada puerta, el canto del zócalo y la
    jamba de la pared de encima deberían estar en la misma vertical: lo que se desplazan da el vuelo.
    Devuelve (vuelo en metros o None, número de medidas)."""
    if not giro or giro < 12 or not alto_z: return None, 0
    a = np.asarray(img.convert('RGB')); h, w = a.shape[:2]
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    m2f = lambda m: int(round((1 - np.interp(m, [p[1] for p in z['v']], [p[0] for p in z['v']])) * (h - 1)))
    l = z['filas']['lineas']; px_m = (l[0] - l[-1]) / z['hf']
    zoc = (m2f(alto_z * .85), m2f(.08)); enc = (m2f(alto_z + 1.0), m2f(alto_z + .25))
    if zoc[1] - zoc[0] < 3 or enc[1] - enc[0] < 3: return None, 0
    win = int(.3 * px_m); medidas = []
    for e in elems:
        if e['tipo'] != 'hueco' or e['y0'] > .3: continue          # huecos que bajan hasta el suelo (cortan el zócalo)
        for xb in (e['u0'] * w, e['u1'] * w):
            x0, x1 = int(max(0, xb - win)), int(min(w, xb + win))
            if x1 - x0 < 6: continue
            pz = gx[zoc[0]:zoc[1], x0:x1].mean(0); pe = gx[enc[0]:enc[1], x0:x1].mean(0)
            if pz.max() < 25 or pe.max() < 25: continue                # sin canto claro
            dx = (int(np.argmax(pz)) - int(np.argmax(pe))) / px_m      # metros en el plano de la pared
            medidas.append(abs(dx) / math.tan(math.radians(giro)))
    if len(medidas) < 2: return None, len(medidas)
    v = float(np.median(medidas))
    return (round(min(v, .15), 3) if v >= .01 else 0.0), len(medidas)


def zocalo_saliente(img, z, alto_z, libre=None):
    """¿Sobresale el zócalo? Si sobresale, en su borde de arriba hay un canto: una línea fina más clara (le da
    el sol por encima) o más oscura (su sombra sobre el zócalo) que la pared de encima y el zócalo de debajo.
    Un zócalo pintado a ras pasa de un color al otro sin esa línea. Devuelve (sobresale, contraste)."""
    a = np.asarray(img.convert('RGB')).astype(np.float32); h, w = a.shape[:2]
    g = a.mean(2)
    if libre is not None: g = g[:, libre]
    y = int(round((1 - np.interp(alto_z, [p[1] for p in z['v']], [p[0] for p in z['v']])) * (h - 1)))
    l = z['filas']['lineas']; px_m = (l[0] - l[-1]) / z['hf']
    k = max(3, int(.06 * px_m))
    if y - 3 * k < 0 or y + 3 * k >= h: return False, 0.0
    perfil = np.median(g[y - 3 * k:y + 3 * k], axis=1)
    centro = perfil[2 * k:4 * k]; arriba = perfil[:2 * k].mean(); abajo = perfil[4 * k:].mean()
    canto = max(centro.max() - max(arriba, abajo), min(arriba, abajo) - centro.min())
    return bool(canto > 12), float(canto)


def zocalo_3d(piezas_u, alto, vuelo, color, segs, base, veces, normal_de):
    """Zócalo que sobresale: su cara de arriba (el canto) y sus extremos, a lo largo de la fachada salvo en
    las puertas. La cara de delante sigue siendo la foto (para no perder su textura)."""
    largos = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in segs]; total = sum(largos)
    ey = np.array([0., 1., 0.]); out = []
    col = list(color) + [255]; tope = [min(255, int(c * 1.12)) for c in color] + [255]
    acc = 0
    for (a, b), L in zip(segs, largos):
        eu = np.array([b[0] - a[0], 0, b[1] - a[1]]) / L; nx, nz = normal_de(a, b); en = np.array([nx, 0, nz])
        p0 = np.array([a[0], base, a[1]])
        # tramos de este segmento sin puertas
        cortes = [(0.0, L)]
        for r in range(veces):
            for u0, u1 in piezas_u:
                s0 = (r + u0) / veces * total - acc; s1 = (r + u1) / veces * total - acc
                nuevos = []
                for c0, c1 in cortes:
                    if s1 <= c0 or s0 >= c1: nuevos.append((c0, c1)); continue
                    if s0 > c0: nuevos.append((c0, s0))
                    if s1 < c1: nuevos.append((s1, c1))
                cortes = nuevos
        for c0, c1 in cortes:
            if c1 - c0 < .15: continue
            out.append(caja(p0 + eu * c0 + ey * (alto - .03), eu, en, ey, c1 - c0, vuelo, .03, tope))   # canto de arriba
            for sx in (c0, c1 - .02):
                out.append(caja(p0 + eu * sx, eu, en, ey, .02, vuelo, alto - .03, col))           # extremos
        acc += L
    return out
