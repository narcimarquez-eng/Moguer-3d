"""Endereza una foto de fachada del Catastro para verla de frente y saca sus colores.

Las fotos están hechas desde la acera y en diagonal. Se buscan los segmentos rectos de la foto
(LSD de OpenCV) y, con RANSAC, el punto de fuga de las verticales (esquinas, jambas, bajantes) y el
de las horizontales de la fachada principal (cornisas, balcones, dinteles). Con los dos puntos de
fuga y una focal (deducida de que las dos direcciones son perpendiculares, o supuesta si no se puede)
se conoce el giro de la cámara respecto a la fachada, y con él la homografía que la pone de frente,
con sus proporciones reales. Se recorta a la zona donde hay líneas de la fachada.

enderezar(ruta) -> dict con 'img' (PIL, enderezada y recortada), 'aspecto' (ancho/alto real),
'pared' y 'zocalo' (RGB), 'ok' (si se pudo enderezar) y 'motivo'.
"""
import math
import numpy as np, cv2
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

rng = np.random.default_rng(7)


def segmentos(gris):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    s = lsd.detect(gris)[0]
    if s is None: return np.zeros((0, 4))
    s = s.reshape(-1, 4)
    lon = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    return s[lon > max(gris.shape) * 0.03]


def homog(s):
    p = np.c_[s[:, 0:2], np.ones(len(s))]; q = np.c_[s[:, 2:4], np.ones(len(s))]
    return np.cross(p, q)


def ransac_fuga(s, iters=1500, tol_deg=1.5):
    """Punto de fuga (homogéneo) que explica más longitud de segmentos, y la máscara de los que lo explican."""
    if len(s) < 4: return None, np.zeros(len(s), bool)
    L = homog(s); lon = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    mid = (s[:, 0:2] + s[:, 2:4]) / 2; dirs = (s[:, 2:4] - s[:, 0:2]) / lon[:, None]
    tol = math.radians(tol_deg); mejor, mpeso, mmask = None, 0, None
    pr = lon / lon.sum()
    for _ in range(iters):
        i, j = rng.choice(len(s), 2, replace=False, p=pr)
        v = np.cross(L[i], L[j])
        if np.abs(v).max() < 1e-12: continue
        mask = consistentes(v, mid, dirs, tol)
        peso = lon[mask].sum()
        if peso > mpeso: mejor, mpeso, mmask = v, peso, mask
    if mejor is None: return None, np.zeros(len(s), bool)
    # ajuste final: punto que minimiza la distancia a todas las rectas consistentes
    A = L[mmask] / np.linalg.norm(L[mmask][:, :2], axis=1)[:, None]
    _, _, vt = np.linalg.svd(A * lon[mmask][:, None])
    v = vt[-1]
    return v, consistentes(v, mid, dirs, tol)


def consistentes(v, mid, dirs, tol):
    if abs(v[2]) > 1e-9:
        d = v[:2] / v[2] - mid
        n = np.linalg.norm(d, axis=1) + 1e-9; d = d / n[:, None]
    else:
        d = np.tile(v[:2] / (np.linalg.norm(v[:2]) + 1e-12), (len(mid), 1))
    c = np.abs((d * dirs).sum(1))
    return c > math.cos(tol)


def colores(img):
    a = np.asarray(img).reshape(-1, 3).astype(np.float32)
    h = img.height
    arr = np.asarray(img).astype(np.float32)
    alto = arr[int(h * .1):int(h * .75)].reshape(-1, 3)
    alto = alto[(alto.sum(1) > 60)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, cen = cv2.kmeans(alto[::7].copy(), 3, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    cuenta = np.bincount(lab.ravel(), minlength=3)
    # la pared es el grupo grande más claro (las casas de Moguer son casi todas encaladas)
    orden = sorted(range(3), key=lambda k: -(cuenta[k] * (0.5 + cen[k].mean() / 255)))
    pared = cen[orden[0]]
    # la foto suele estar en sombra o subexpuesta: se aclara sin cambiar el tono (cal, albero, almagra)
    g = min(1.45, 238 / max(pared.max(), 1))
    pared = np.clip(pared * g, 0, 255)
    bajo = arr[int(h * .86):int(h * .97)].reshape(-1, 3)
    zocalo = np.median(bajo, axis=0) * g if len(bajo) else pared * .7
    zocalo = np.clip(zocalo, 0, 255)
    return [int(x) for x in pared], [int(x) for x in zocalo]


def recorte_simple(im):
    a = np.asarray(im).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cielo = (b > r + 25) & (b > 110)
    w = a.shape[1]; c0, c1 = int(w * .12), int(w * .88)
    frac = cielo[:, c0:c1].mean(axis=1); top = 0
    for y in range(a.shape[0] // 2):
        if frac[y] < .25: top = y; break
    return im.crop((c0, top, c1, int(a.shape[0] * .9)))


def tramos_bool(on):
    out, x0 = [], None
    for x, v in enumerate(list(on) + [False]):
        if v and x0 is None: x0 = x
        if not v and x0 is not None: out.append((x0, x)); x0 = None
    return out


def _enderezar(ruta, ancho_salida=768, area_min=.4, rango=None):
    """rango=(x0, x1): usar solo las líneas de esa franja de la foto (fracciones del ancho), para enderezar
    por separado cada fachada de una foto de esquina."""
    im = Image.open(ruta).convert('RGB'); im.thumbnail((1280, 1280))
    a = np.asarray(im); h, w = a.shape[:2]
    gris = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    s = segmentos(gris)
    if rango:
        mx = (s[:, 0] + s[:, 2]) / 2 / w
        s = s[(mx >= rango[0]) & (mx <= rango[1])]
    ang = np.degrees(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])) % 180
    vert = s[np.abs(ang - 90) < 20]; hor = s[np.abs(ang - 90) > 25]

    def falla(motivo):
        r = recorte_simple(im); p, z = colores(r)
        return {'img': r, 'aspecto': None, 'pared': p, 'zocalo': z, 'ok': False, 'motivo': motivo}

    vv, mv = ransac_fuga(vert)
    vh, mh = ransac_fuga(hor)
    if vv is None or mv.sum() < 4: return falla('pocas verticales')

    def rectificar(vh, mh):
        c = np.array([w / 2, h / 2])

        def ki(f): return np.linalg.inv(np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]]))
        f = None
        if abs(vv[2]) > 1e-9 and abs(vh[2]) > 1e-9:
            f2 = -np.dot(vv[:2] / vv[2] - c, vh[:2] / vh[2] - c)
            if f2 > 0 and 0.5 * w < math.sqrt(f2) < 2.5 * w: f = math.sqrt(f2)
        if f is None: f = 0.9 * max(w, h)
        Ki = ki(f); K = np.linalg.inv(Ki)
        r2 = Ki @ vv; r2 /= np.linalg.norm(r2)
        if r2[1] < 0: r2 = -r2                       # hacia abajo en la imagen
        r1 = Ki @ vh; r1 -= r2 * np.dot(r1, r2); r1 /= np.linalg.norm(r1)
        if r1[0] < 0: r1 = -r1                       # hacia la derecha
        r3 = np.cross(r1, r2)
        if r3[2] < 0: return ('orientación imposible')
        giro = math.degrees(math.acos(min(1, abs(r3[2]))))
        if giro > 70: return (f'fachada demasiado de lado ({giro:.0f}°)')
        H = K @ np.column_stack([r1, r2, r3])        # (s, t, 1) del plano de la fachada -> imagen
        Hi = np.linalg.inv(H)

        def plano(p):
            q = np.c_[p, np.ones(len(p))] @ Hi.T
            return q[:, :2] / q[:, 2:3]
        ph = plano(np.r_[hor[mh][:, 0:2], hor[mh][:, 2:4]])
        pv = plano(np.r_[vert[mv][:, 0:2], vert[mv][:, 2:4]])
        s0, s1 = np.percentile(ph[:, 0], [3, 97])
        t0 = np.percentile(ph[:, 1], 2)
        t1 = max(np.percentile(pv[:, 1], 98), np.percentile(ph[:, 1], 98))
        ds, dt = s1 - s0, t1 - t0
        if ds <= 0 or dt <= 0: return ('recuadro vacío')
        s0 -= ds * .02; s1 += ds * .02; t0 -= dt * .12; t1 += dt * .02  # margen arriba para ver la silueta contra el cielo
        asp = (s1 - s0) / (t1 - t0)
        if not 0.25 < asp < 6: return (f'proporción rara ({asp:.2f})')
        W = ancho_salida; Hh = int(round(W / asp))
        if Hh > 1400: Hh = 1400; W = int(round(Hh * asp))
        S = np.array([[(s1 - s0) / W, 0, s0], [0, (t1 - t0) / Hh, t0], [0, 0, 1]])
        M = H @ S                                    # píxel de salida -> píxel de la foto
        out = cv2.warpPerspective(a, M, (W, Hh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT)
        val = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, Hh), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
        # quitar bordes sin foto: se va comiendo el lado con más hueco hasta que casi no queda
        ok_ = val > 0
        y0, y1, x0, x1 = 0, Hh, 0, W
        while True:
            r = ok_[y0:y1, x0:x1]
            if r.size == 0 or (~r).mean() < .004: break
            lados = [(~r[0]).mean(), (~r[-1]).mean(), (~r[:, 0]).mean(), (~r[:, -1]).mean()]
            k = int(np.argmax(lados)); paso = max(1, int((y1 - y0 if k < 2 else x1 - x0) * .01))
            if k == 0: y0 += paso
            elif k == 1: y1 -= paso
            elif k == 2: x0 += paso
            else: x1 -= paso
        if (y1 - y0) * (x1 - x0) < area_min * W * Hh: return ('se sale de la foto')
        out = out[y0:y1, x0:x1]
        img = Image.fromarray(out)
        p, z = colores(img)
        return {'img': img, 'aspecto': img.width / img.height, 'pared': p, 'zocalo': z, 'ok': True, 'giro': float(giro),
                'motivo': f'giro {giro:.0f}°, focal {f / w:.2f}·ancho'}

    motivo = 'pocas horizontales'
    if vh is not None and mh.sum() >= 5:
        r = rectificar(vh, mh)
        if isinstance(r, dict): return r
        motivo = r
        if 'se sale' in r and area_min > .15:   # foto muy de lado: vale un recorte más pequeño, pero de frente
            r2 = _enderezar(ruta, ancho_salida, .15, rango)
            if r2['ok'] and not r2.get('parcial'):
                r2['motivo'] = 'recorte pequeño; ' + r2['motivo']; return r2
    # plan B: enderezar solo las verticales (lo que más se nota) y dejar las horizontales como en la foto
    vh2 = np.array([1., 0., 0.])
    lon = np.hypot(hor[:, 2] - hor[:, 0], hor[:, 3] - hor[:, 1]) + 1e-9
    mh2 = consistentes(vh2, (hor[:, 0:2] + hor[:, 2:4]) / 2, (hor[:, 2:4] - hor[:, 0:2]) / lon[:, None], math.radians(6))
    if mh2.sum() >= 3:
        r = rectificar(vh2, mh2)
        if isinstance(r, dict):
            # las horizontales siguen en perspectiva: quedarse con el trozo donde la fachada está casi de frente
            # (donde sus líneas horizontales no se inclinan más de 7°)
            b = np.asarray(r['img']); g2 = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY); s2 = segmentos(g2)
            if len(s2):
                an = np.degrees(np.arctan2(s2[:, 3] - s2[:, 1], s2[:, 2] - s2[:, 0]))
                an = (an + 90) % 180 - 90
                horiz = np.abs(an) < 40
                mx = (s2[:, 0] + s2[:, 2]) / 2; lo = np.hypot(s2[:, 2] - s2[:, 0], s2[:, 3] - s2[:, 1])
                nb = 12; bw = b.shape[1] / nb; buena = np.zeros(nb, bool)
                for k in range(nb):
                    sel_ = horiz & (mx >= k * bw) & (mx < (k + 1) * bw)
                    if lo[sel_].sum() > 0:
                        o = np.argsort(an[sel_]); cw = np.cumsum(lo[sel_][o])
                        med = an[sel_][o][np.searchsorted(cw, cw[-1] / 2)]
                        buena[k] = abs(med) < 6
                run = max(tramos_bool(buena), key=lambda t: t[1] - t[0], default=None)
                if run and run[1] - run[0] >= 4:
                    x0, x1 = int(run[0] * bw), int(run[1] * bw)
                    if x1 - x0 > b.shape[1] * .3:
                        r['img'] = Image.fromarray(b[:, x0:x1]); r['aspecto'] = r['img'].width / r['img'].height
                        r['pared'], r['zocalo'] = colores(r['img'])
            r['motivo'] = f'solo verticales ({motivo}); ' + r['motivo']; r['parcial'] = True
            return r
        motivo += '; ' + r
    return falla(motivo)


if __name__ == '__main__':
    import sys, os, glob
    from PIL import ImageDraw
    fs = sorted(glob.glob(os.path.join(sys.argv[1], '*.jpg')))
    W, Hc = 260, 200; filas = []
    for fn in fs:
        r = enderezar(fn)
        print(os.path.basename(fn)[:7], r['ok'], r['motivo'], r['pared'], r['zocalo'])
        a = Image.open(fn).convert('RGB'); a.thumbnail((W, Hc)); b = r['img'].copy(); b.thumbnail((W, Hc))
        fila = Image.new('RGB', (W * 2 + 60, Hc + 16), 'white'); fila.paste(a, (0, 0)); fila.paste(b, (W + 10, 0))
        d = ImageDraw.Draw(fila); d.rectangle([2 * W + 20, 10, 2 * W + 50, 40], fill=tuple(r['pared']))
        d.rectangle([2 * W + 20, 50, 2 * W + 50, 80], fill=tuple(r['zocalo']))
        d.text((2, Hc + 2), os.path.basename(fn)[:7] + ('  ' + r['motivo']), fill='black')
        filas.append(fila)
    cols = 2; rows = (len(filas) + cols - 1) // cols
    hoja = Image.new('RGB', (cols * filas[0].width, rows * filas[0].height), 'white')
    for i, f in enumerate(filas): hoja.paste(f, ((i % cols) * f.width, (i // cols) * f.height))
    hoja.save(sys.argv[2], quality=80)


def esquina(ruta):
    """¿Salen en la foto dos fachadas de una esquina? Busca un segundo punto de fuga horizontal con las
    líneas que no explica el primero y la columna de la foto que mejor separa las líneas de uno y otro
    (la arista de la esquina). Devuelve None o {'x': columna en la foto original, 'izq': vp, 'der': vp,
    'peso': reparto}: 'izq' es el punto de fuga de la fachada que sale a la izquierda de la arista."""
    im = Image.open(ruta).convert('RGB'); im.thumbnail((1280, 1280))
    a = np.asarray(im); h, w = a.shape[:2]
    s = segmentos(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    ang = np.degrees(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])) % 180
    hor = s[np.abs(ang - 90) > 25]
    if len(hor) < 12: return None
    v1, m1 = ransac_fuga(hor)
    if v1 is None: return None
    resto = hor[~m1]
    v2, m2 = ransac_fuga(resto)
    if v2 is None or m2.sum() < 5: return None
    lon = lambda q: np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    p1, p2 = lon(hor[m1]).sum(), lon(resto[m2]).sum()
    if p2 < .25 * p1: return None                  # la segunda fachada apenas sale
    # los dos puntos de fuga tienen que estar a lados distintos (fachadas que se ven en direcciones opuestas)
    def lado(v):
        if abs(v[2]) < 1e-9: return np.sign(v[0])
        return np.sign(v[0] / v[2] - w / 2)
    if lado(v1) == lado(v2): return None
    x1 = (hor[m1][:, 0] + hor[m1][:, 2]) / 2; x2 = (resto[m2][:, 0] + resto[m2][:, 2]) / 2
    l1, l2 = lon(hor[m1]), lon(resto[m2])
    # la columna que deja más longitud de líneas de cada fachada en su lado
    mejor, xc = -1, None
    for x in np.linspace(w * .1, w * .9, 81):
        for izq, der in ((x1, x2), (x2, x1)):
            li, ld = (l1, l2) if izq is x1 else (l2, l1)
            sc = li[izq < x].sum() + ld[der >= x].sum()
            if sc > mejor: mejor, xc, orden = sc, x, (izq is x1)
    if mejor < .8 * (p1 + p2): return None          # no hay una arista que las separe bien
    vi, vd = (v1, v2) if orden else (v2, v1)
    escala = Image.open(ruta).size[0] / w
    return {'x': float(xc * escala), 'x_rel': float(xc / w), 'izq': vi, 'der': vd, 'peso': [float(p1), float(p2)]}


def suelo_en_foto(img):
    """Fila de la foto enderezada donde la fachada toca el suelo (por debajo sale la acera).

    Las verticales de la fachada (jambas, esquinas, bajantes, cantos de puertas) acaban en el suelo: la
    fila candidata es donde acaba la mayoría de ellas. Se afina con la línea horizontal más marcada cerca
    de ahí (el encuentro de la pared o el zócalo con la acera). Devuelve la fila o None si no sale suelo."""
    a = np.asarray(img.convert('RGB')); h, w = a.shape[:2]
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    s = segmentos(g)
    if len(s) == 0: return None
    ang = np.degrees(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])) % 180
    ver = s[(np.abs(ang - 90) < 8)]
    if len(ver) < 4: return None
    fondo = np.maximum(ver[:, 1], ver[:, 3]); lon = np.abs(ver[:, 3] - ver[:, 1])
    sel = fondo > h * .45                         # solo las que bajan por la mitad de abajo
    if sel.sum() < 3: return None
    o = np.argsort(fondo[sel]); cw = np.cumsum(lon[sel][o])
    cand = float(fondo[sel][o][np.searchsorted(cw, cw[-1] * .8)])   # donde acaba el 80 % (por longitud)
    if cand > h * .97: return None                # las verticales llegan al borde: no sale acera
    gy = np.abs(cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))
    perfil = cv2.GaussianBlur((gy > 30).mean(1).reshape(-1, 1).astype(np.float32), (1, 3), 0).ravel()
    # se afina con la línea horizontal más marcada cerca de ahí
    lo, hi = int(max(h * .45, cand - .06 * h)), int(min(h - 1, cand + .05 * h))
    fila = lo + int(np.argmax(perfil[lo:hi])) if hi > lo else int(cand)
    if perfil[fila] < .15: fila = int(cand)
    if fila < h * .72: fila = int(h * .72)        # nunca se quita más de un cuarto largo de la foto
    return fila if fila < h * .97 else None


def enderezar(ruta, ancho_salida=768, area_min=.4, rango=None, cortar_suelo=True):
    """Endereza la foto (ver _enderezar) y la recorta por la línea del suelo: así la fachada empieza en el
    suelo y la acera de debajo no queda pintada en la pared."""
    r = _enderezar(ruta, ancho_salida, area_min, rango)
    if cortar_suelo and r['ok'] and not r.get('parcial'):
        y = suelo_en_foto(r['img'])
        if y:
            r['img'] = r['img'].crop((0, 0, r['img'].width, y + 1))
            r['aspecto'] = r['img'].width / r['img'].height
            r['pared'], r['zocalo'] = colores(r['img'])
            r['suelo_cortado'] = int(y)
    return r


def arista_esquina(ruta, umbral=(.72, .12)):
    """Columna de la arista en la foto de una casa que ya se sabe (por el plano) que es de esquina.

    Mirada desde fuera, la fachada de la izquierda de la arista fuga hacia la izquierda y la de la derecha
    hacia la derecha: por encima del horizonte sus líneas horizontales (aleros, cornisas, balcones) bajan
    hacia fuera, por debajo (zócalo, acera) suben hacia fuera. Se busca a la vez la fila del horizonte y la
    columna que mejor deja cada línea en el lado hacia el que fuga. Devuelve None si la foto no lo deja claro
    (sale una sola fachada) o {'x_rel', 'acuerdo', 'izq', 'der'} (izq/der: metros relativos de líneas)."""
    im = Image.open(ruta).convert('RGB'); im.thumbnail((1280, 1280))
    a = np.asarray(im); h, w = a.shape[:2]
    s = segmentos(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    if len(s) < 10: return None
    dx, dy = s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]
    ang = np.degrees(np.arctan2(dy, dx)); ang = (ang + 90) % 180 - 90          # -90..90, 0 = horizontal
    sel = (np.abs(ang) > 2.5) & (np.abs(ang) < 40)                            # inclinadas, no verticales
    s, ang = s[sel], ang[sel]
    if len(s) < 8: return None
    lon = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    xm, ym = (s[:, 0] + s[:, 2]) / 2, (s[:, 1] + s[:, 3]) / 2
    pend = np.tan(np.radians(ang))                    # dy/dx en la imagen (y hacia abajo)
    mejor = None
    for h0 in np.linspace(h * .3, h * .85, 23):
        # hacia el horizonte: por encima se baja (y crece), por debajo se sube. Fuga a la izquierda si para
        # acercarse al horizonte hay que ir hacia la izquierda.
        arriba = ym < h0
        izq = np.where(arriba, pend < 0, pend > 0)
        # las líneas muy cerca del horizonte casi no dicen nada
        peso = lon * np.clip(np.abs(ym - h0) / (h * .08), 0, 1)
        tot = peso.sum()
        if tot <= 0: continue
        for x in np.linspace(w * .03, w * .97, 95):
            bien = peso[(xm < x) & izq].sum() + peso[(xm >= x) & ~izq].sum()
            sc = bien / tot
            if mejor is None or sc > mejor[0]:
                pi = peso[(xm < x) & izq].sum() / tot; pd = peso[(xm >= x) & ~izq].sum() / tot
                mejor = (sc, x, h0, pi, pd)
    if mejor is None: return None
    sc, x, h0, pi, pd = mejor
    # tienen que salir las dos fachadas, con bastantes líneas cada una, y la columna explicarlas casi todas
    if umbral and (sc < umbral[0] or min(pi, pd) < umbral[1]): return None
    return {'x_rel': float(x / w), 'acuerdo': round(float(sc), 3), 'izq': round(float(pi), 3),
            'der': round(float(pd), 3), 'horizonte': round(float(h0 / h), 3)}
