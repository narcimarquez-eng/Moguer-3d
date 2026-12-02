"""Rehace en Python, nítidas, las partes lisas de una fachada borrosa: la cal y el zócalo.

Una foto borrosa (movida, o con pocos píxeles por metro) se amplía a unos 100 px por metro y:
- la pared encalada se sustituye por un enlucido dibujado (color de la cal de la foto, con grano fino
  y manchas suaves), multiplicado por la luz de la foto a gran escala, para que conserve las sombras
  de balcones y cornisas;
- el zócalo se sustituye por uno dibujado con su altura, su color y su textura, sacados de la franja
  baja de la foto: si la muestra tiene juntas repetidas (piedra, azulejo, ladrillo) se pintan piezas
  del tamaño medido, cada una con su tono; si no, zócalo pintado con grano y una moldura arriba;
- todo lo demás (puertas, ventanas, persianas, rótulos, rejas, recercados) se queda de la foto,
  ampliada y enfocada, así no se pierde nada que la detección no haya visto.

La imagen sale con la misma distribución que la foto (u de 0 a 1 a lo ancho, v según los puntos de
control de zonas.py), así que en el visor sustituye a la foto sin tocar la geometría.
"""
import numpy as np, cv2
from PIL import Image

PX_M = 100


def nitidez(img, z):
    """(borrosa, px_por_metro, nitidez): nitidez = varianza del laplaciano a 40 px/m."""
    a = np.asarray(img.convert('RGB')); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    l = z['filas']['lineas']; pxm = (l[0] - l[-1]) / z['hf']
    k = 40 / pxm
    gs = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    lv = cv2.Laplacian(gs, cv2.CV_64F).var()
    return bool(lv < 140 or pxm < 42), pxm, lv


def nitidez_bordes(img, z):
    """Nitidez medida solo donde hay bordes (jambas, rejas, molduras), a 40 px/m: una pared lisa y blanca no
    la baja. Es la pendiente media del borde: alta si los bordes son netos, baja si están corridos."""
    a = np.asarray(img.convert('RGB')); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    l = z['filas']['lineas']; pxm = (l[0] - l[-1]) / z['hf']
    k = 40 / pxm
    if k < 1: g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    gf = g.astype(np.float32)
    mag = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0), cv2.Sobel(gf, cv2.CV_32F, 0, 1))
    bordes = cv2.Canny(g, 40, 100) > 0
    if bordes.sum() < 50: return 0.0
    return float(np.median(mag[bordes]))


def _vde(V):
    V = np.array(V); o = np.argsort(V[:, 1])
    return lambda m: float(np.interp(m, V[o, 1], V[o, 0]))


def _grano(h, w, sigma, amp, rng):
    n = rng.standard_normal((h, w)).astype(np.float32)
    if sigma > 0: n = cv2.GaussianBlur(n, (0, 0), sigma); n /= n.std() + 1e-6
    return n * amp


def _lab(a): return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def cal_de_foto(a, z):
    """Color de la cal tal como sale en la foto (sin aclarar): lo claro de las plantas de la fachada."""
    h = a.shape[0]; l = z['filas']['lineas']
    tope = z['filas']['tope']
    zona = np.zeros(a.shape[:2], bool); zona[l[-1]:l[0]] = True
    zona &= np.arange(h)[:, None] >= tope[None, :]
    lab = _lab(a); L = lab[..., 0]
    sel = zona & (L >= np.percentile(L[zona], 60)) if zona.any() else zona
    return np.median(a[sel], 0).astype(np.float32) if sel.any() else np.array([225, 225, 222], np.float32)


def zocalo_de_foto(a, z, elems, cal):
    """Altura (m), color y muestra del zócalo: las filas de abajo que no son del color de la cal."""
    h, w = a.shape[:2]
    V = np.array(z['v']); o = np.argsort(V[:, 0])
    metros_de_fila = lambda y: float(np.interp(1 - y / (h - 1), V[o, 0], V[o, 1]))
    fila_de_metros = lambda m: (1 - _vde(z['v'])(m)) * (h - 1)
    libre = np.ones(w, bool)                     # columnas sin huecos que bajen hasta el zócalo
    for e in elems:
        if e['tipo'] == 'hueco' and e['y0'] < 1.0: libre[max(0, int(e['u0'] * w) - 2):int(e['u1'] * w) + 3] = False
    if libre.sum() < w * .12: return None
    # cal = mismo tono que la cal (a, b de Lab) y no mucho más oscura: la sombra no la cambia de tono
    lab = _lab(a); ref = _lab(cal[None, None, :])[0, 0]
    croma = np.hypot(lab[..., 1] - ref[1], lab[..., 2] - ref[2])
    pix_cal = (croma < 9) & (lab[..., 0] > .6 * ref[0])
    suelo = h - 1; tope = int(fila_de_metros(1.5))
    # de arriba abajo: la cal sigue hasta que empiezan varias filas seguidas de otro color (el zócalo);
    # así no se confunde la acera gris de abajo con la cal
    es_cal = [pix_cal[y, libre].mean() > .5 for y in range(tope, suelo)]
    y_cal, seguidas = None, 0
    for i, c in enumerate(es_cal):
        if c: y_cal, seguidas = tope + i, 0
        elif y_cal is not None:
            seguidas += 1
            if seguidas >= max(4, int(.08 * (suelo - tope))): break
    if y_cal is None: return None
    alto = metros_de_fila(y_cal)
    if alto < .25: return None
    y0 = y_cal + 2; y1 = suelo - max(2, int(.04 * (suelo - y_cal)))
    if y1 - y0 < 4: return None
    trozo = a[y0:y1][:, libre]
    # solo zócalos con color (almagra, barro, albero, azulejo): los grises se confunden con la acera
    con_color = (croma[y0:y1][:, libre] > 10)
    if con_color.mean() < .25: return None
    color = np.median(trozo[con_color], 0).astype(np.float32)
    return {'alto': round(min(alto, 1.5), 2), 'color': color, 'trozo': trozo}


def _juntas(trozo, px_m):
    """Tamaño de pieza (ancho, alto) en metros si la muestra del zócalo tiene juntas repetidas."""
    g = cv2.cvtColor(trozo.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    if g.std() < 8 or min(g.shape) < 10: return None
    out = []
    for eje in (1, 0):
        perfil = np.abs(np.diff(g, axis=eje)).mean(axis=1 - eje); perfil = perfil - perfil.mean()
        if len(perfil) < 16: out.append(None); continue
        ac = np.correlate(perfil, perfil, 'full')[len(perfil) - 1:]; ac /= ac[0] + 1e-6
        lo = max(3, int(.12 * px_m)); hi = min(len(ac) - 1, int(.8 * px_m))
        if hi <= lo: out.append(None); continue
        k = lo + int(np.argmax(ac[lo:hi]))
        out.append(k / px_m if ac[k] > .25 else None)
    return out if any(out) else None


def pintar(img_rgba, z, elems, ancho_m, semilla=1):
    rng = np.random.default_rng(semilla)
    foto = np.asarray(img_rgba.convert('RGB'))
    alfa = np.asarray(img_rgba.getchannel('A')) if img_rgba.mode == 'RGBA' else np.full(foto.shape[:2], 255, np.uint8)
    hf_, wf_ = foto.shape[:2]
    ytop = z['v'][-1][1]
    W = int(min(2048, max(256, ancho_m * PX_M))); H = int(min(2048, max(256, ytop * PX_M)))
    vde = _vde(z['v']); fila = lambda m: int(round((1 - vde(m)) * (H - 1)))
    px_m_foto = (z['filas']['lineas'][0] - z['filas']['lineas'][-1]) / z['hf']

    # foto ampliada y enfocada
    up = cv2.resize(foto, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    up = np.clip(up + .9 * (up - cv2.GaussianBlur(up, (0, 0), 2.2)), 0, 255)

    cal = cal_de_foto(foto, z)
    zc = zocalo_de_foto(foto, z, elems, cal)

    # --- dónde hay cal lisa: color parecido a la cal y sin bordes (a la resolución de la foto)
    lab = _lab(foto)
    lb = cv2.GaussianBlur(lab, (0, 0), 1.2); rc = _lab(cal[None, None, :])[0, 0]
    dcal = np.hypot(lb[..., 1] - rc[1], lb[..., 2] - rc[2]) * 1.6 + np.clip(.62 * rc[0] - lb[..., 0], 0, None)
    g = cv2.cvtColor(foto, cv2.COLOR_RGB2GRAY).astype(np.float32)
    borde = cv2.GaussianBlur(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 1.5)
    m_cal = np.clip((22 - dcal) / 8, 0, 1) * np.clip((60 - borde) / 30, 0, 1)
    if zc: m_cal[int((1 - vde(zc['alto'])) * (hf_ - 1)):] = 0
    m_cal = cv2.resize(cv2.GaussianBlur(m_cal, (0, 0), .8), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]

    # luz de la foto a gran escala (sombras de balcones, cornisas, el sol)
    # (en luminosidad lineal de la imagen, no en L de Lab, para no oscurecer la cal)
    gl = cv2.GaussianBlur(foto.astype(np.float32).mean(2), (0, 0), max(2, .25 * px_m_foto))
    luz = cv2.resize(gl / max(1, float(cal.mean())), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    luz = np.clip(luz, .55, 1.15)

    # enlucido dibujado
    enl = cal[None, None, :] * luz * 1.04 + (_grano(H, W, 14, 1.2, rng) + _grano(H, W, .7, 1.1, rng))[..., None]
    out = up * (1 - m_cal) + enl * m_cal

    # --- zócalo dibujado
    if zc:
        zy = fila(zc['alto']); hz = H - zy; c = zc['color']
        bloque = np.tile(c, (hz, W, 1)) + _grano(hz, W, 1.0, 3.5, rng)[..., None]
        piezas = _juntas(zc['trozo'], px_m_foto)
        if piezas:
            pw = (piezas[0] or .3) * PX_M; ph = (piezas[1] or (hz / PX_M)) * PX_M
            yy, fil = 0, 0
            while yy < hz:
                xx = -(pw / 2 if fil % 2 else 0)
                while xx < W:
                    x0, x1 = int(max(0, xx)), int(min(W, xx + pw)); y0, y1 = int(yy), int(min(hz, yy + ph))
                    bloque[y0:y1, x0:x1] *= 1 + rng.normal(0, .045)          # cada pieza, un tono
                    bloque[y0:y1, x0:x0 + 2] *= .8; bloque[y0:y0 + 2, x0:x1] *= .8
                    xx += pw
                yy += ph; fil += 1
        bloque[:4] = c * 1.1; bloque[4:7] = c * .8                  # moldura de remate
        # solo donde la foto tiene zócalo (no en puertas ni en lo que tape)
        rz = _lab(c[None, None, :])[0, 0]
        dz = np.hypot(lb[..., 1] - rz[1], lb[..., 2] - rz[2]) * 1.4 + np.abs(lb[..., 0] - rz[0]) * .4
        m_z = cv2.resize(np.clip((26 - dz) / 10, 0, 1), (W, H))[zy:, :, None]
        luz_z = luz[zy:] / max(.6, float(np.median(luz[zy:])))
        out[zy:] = out[zy:] * (1 - m_z) + bloque * np.clip(luz_z, .7, 1.2) * m_z

    out = np.clip(out, 0, 255).astype(np.uint8)
    a = cv2.resize(alfa, (W, H), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(np.dstack([out, a]), 'RGBA'), (zc['alto'] if zc else None)


def fachada_tipo(ancho_m, plantas, pared, zocalo, semilla=1):
    """Fachada dibujada para una casa cuya foto no sirve: en vez de dejarla en blanco, una fachada típica
    de Moguer con sus colores. Planta baja con puerta en el centro y ventanas con reja a los lados; en las
    plantas altas, una balconera con balcón por vano. Vanos de unos 3,2 m. Devuelve la imagen (RGBA, con
    la misma convención que las fotos), los puntos de control v<->metros, la altura hasta la cornisa y
    los elementos (en el formato de elementos.detectar, así salen también en 3D y se pueden editar)."""
    rng = np.random.default_rng(semilla)
    plantas = max(1, int(plantas or 1))
    hf = 3.2 * plantas; ytop = hf + .8
    W = int(min(2048, max(256, ancho_m * PX_M))); H = int(min(2048, max(256, ytop * PX_M)))
    fila = lambda m: int(round((1 - m / ytop) * (H - 1)))
    col = lambda u: int(round(u * (W - 1)))
    pared = np.array(pared, np.float32); zoc = np.array(zocalo, np.float32)
    out = np.tile(pared, (H, W, 1)) + (_grano(H, W, 14, 1.2, rng) + _grano(H, W, .7, 1.1, rng))[..., None]
    out[fila(.8):] = zoc + _grano(H - fila(.8), W, 1, 3, rng)[..., None]
    out[fila(.8) - 4:fila(.8)] = zoc * 1.08
    out[fila(hf + .05):fila(hf - .3)] = pared * .92; out[fila(hf - .3) - 3:fila(hf - .3)] = pared * .7
    n = max(1, round(ancho_m / 3.2)); el = []
    madera = np.array([92, 60, 38], np.float32); vid = np.array([38, 46, 56], np.float32); marco = np.array([236, 234, 228], np.float32)

    def hueco(u0, u1, y0, y1, clase):
        x0, x1, ya, yb = col(u0), col(u1), fila(y1), fila(y0)
        if clase == 'puerta':
            out[ya:yb, x0:x1] = madera; mid = (x0 + x1) // 2; out[ya:yb, mid - 1:mid + 1] = madera * .55
        else:
            out[ya:yb, x0:x1] = marco; m = max(3, int(.06 * PX_M)); mid = (x0 + x1) // 2
            for xa, xb in ((x0 + m, mid - m // 2), (mid + m // 2, x1 - m)):
                out[ya + m:yb - m, xa:xb] = vid * np.linspace(1.35, .85, max(1, yb - ya - 2 * m))[:, None, None]
        el.append({'tipo': 'hueco', 'clase': clase, 'u0': u0, 'u1': u1, 'y0': y0, 'y1': y1})

    for i in range(n):
        c = (i + .5) / n; du = lambda m: m / ancho_m
        if i == n // 2:
            hueco(c - du(.6), c + du(.6), 0, 2.5, 'puerta'); el.append({'tipo': 'puerta', 'u0': c - du(.6), 'u1': c + du(.6), 'y0': 0, 'y1': 2.5})
        else:
            hueco(c - du(.55), c + du(.55), .9, 2.4, 'ventana')
            el.append({'tipo': 'reja', 'u0': c - du(.6), 'u1': c + du(.6), 'y0': .85, 'y1': 2.45})
        for k in range(1, plantas):
            y = 3.2 * k + .05
            hueco(c - du(.5), c + du(.5), y, y + 2.2, 'balconera')
            el.append({'tipo': 'balcon', 'u0': c - du(.8), 'u1': c + du(.8), 'y': y, 'alto': 1.0, 'vuelo': .5})
    el.append({'tipo': 'cornisa', 'y': hf, 'color': [int(v) for v in np.clip(pared * .95, 0, 255)]})
    img = Image.fromarray(np.dstack([np.clip(out, 0, 255).astype(np.uint8), np.full((H, W), 255, np.uint8)]), 'RGBA')
    return img, [[0.0, 0.0], [round(hf / ytop, 4), hf], [1.0, ytop]], hf, el


def simular(img_rgba, z, elems, pared, ancho_m, semilla=1):
    """Para una foto muy mala: la fachada se dibuja entera en Python con lo que se ha podido sacar de ella.

    Misma distribución que la foto (u a lo ancho, v según sus puntos de control), así que la geometría, los
    balcones en 3D y el editor siguen valiendo, y se puede comparar con la foto. Se dibuja:
    - la pared con el color de la cal (aclarado) y un enlucido fino;
    - el zócalo con su altura y color (de la foto si se ve; si no, 70 cm del color de la franja baja);
    - cornisa e impostas;
    - cada hueco detectado: recercado si en la foto el borde tiene otro color; puertas de madera con
      cuarterones; ventanas y balconeras con marco y cristales; persianas con lamas.
    El contorno de arriba (pretil, remates) se copia de la foto."""
    rng = np.random.default_rng(semilla)
    foto = np.asarray(img_rgba.convert('RGB'))
    alfa_f = np.asarray(img_rgba.getchannel('A')) if img_rgba.mode == 'RGBA' else np.full(foto.shape[:2], 255, np.uint8)
    hf_, wf_ = foto.shape[:2]
    ytop = z['v'][-1][1]
    W = int(min(2048, max(256, ancho_m * PX_M))); H = int(min(2048, max(256, ytop * PX_M)))
    vde = _vde(z['v'])
    fila = lambda m: int(round((1 - vde(m)) * (H - 1))); col = lambda u: int(round(u * (W - 1)))
    filaF = lambda m: int(round((1 - vde(m)) * (hf_ - 1))); colF = lambda u: int(round(u * (wf_ - 1)))
    pared = np.array(pared, np.float32)
    cal = cal_de_foto(foto, z); gan = float(np.clip(pared.mean() / max(1, cal.mean()), 1, 1.6))
    out = np.tile(pared, (H, W, 1)) + (_grano(H, W, 14, 1.4, rng) + _grano(H, W, .7, 1.2, rng))[..., None]
    # zócalo
    zc = zocalo_de_foto(foto, z, elems, cal)
    if zc: alto_z, cz = zc['alto'], np.clip(zc['color'] * gan, 0, 255)
    else:
        bajo = foto[int(hf_ * .9):].reshape(-1, 3)
        cz = np.clip(np.median(bajo, 0) * gan * .92, 0, 255) if len(bajo) else pared * .85
        alto_z = .7
    zy = fila(alto_z)
    out[zy:] = cz + _grano(H - zy, W, 1, 3, rng)[..., None]
    out[max(0, zy - 4):zy] = np.minimum(255, cz * 1.1); out[zy:zy + 2] = cz * .8
    for e in elems:
        if e['tipo'] == 'cornisa':
            cc = np.clip(np.array(e['color'], np.float32), 0, 255)
            out[fila(e['y'] + .02):fila(e['y'] - .3)] = cc; out[fila(e['y'] - .3) - 3:fila(e['y'] - .3)] = cc * .7
        elif e['tipo'] == 'imposta':
            out[fila(e['y'] + .04):fila(e['y'] - .1)] = pared * .93; out[fila(e['y'] - .1) - 2:fila(e['y'] - .1)] = pared * .75
    madera0 = np.array([92, 60, 38], np.float32); vid = np.array([38, 46, 56], np.float32)
    # plantas sin ningún hueco: se completan con lo más probable (vanos de unos 3,2 m: puerta en el centro y
    # ventanas con reja en la planta baja; balconera con balcón en las altas). Salen también en 3D.
    nuevos = []
    hf = z['hf']; plantas = max(1, round(hf / 3.2)); n = max(1, round(ancho_m / 3.2))
    for k in range(plantas):
        y0p, y1p = 3.2 * k, 3.2 * (k + 1)
        if any(e['tipo'] == 'hueco' and y0p - .2 <= e['y0'] < y1p - .5 for e in elems): continue
        for i in range(n):
            c = (i + .5) / n; du = lambda m: m / ancho_m
            if k == 0 and i == n // 2:
                nuevos += [{'tipo': 'hueco', 'clase': 'puerta', 'u0': c - du(.6), 'u1': c + du(.6), 'y0': 0.0, 'y1': 2.5},
                           {'tipo': 'puerta', 'u0': c - du(.6), 'u1': c + du(.6), 'y0': 0, 'y1': 2.5}]
            elif k == 0:
                nuevos += [{'tipo': 'hueco', 'clase': 'ventana', 'u0': c - du(.55), 'u1': c + du(.55), 'y0': .9, 'y1': 2.4},
                           {'tipo': 'reja', 'u0': c - du(.6), 'u1': c + du(.6), 'y0': .85, 'y1': 2.45}]
            else:
                y = y0p + .05
                nuevos += [{'tipo': 'hueco', 'clase': 'balconera', 'u0': c - du(.5), 'u1': c + du(.5), 'y0': y, 'y1': y + 2.2},
                           {'tipo': 'balcon', 'u0': c - du(.8), 'u1': c + du(.8), 'y': y, 'alto': 1.0, 'vuelo': .5}]
    for e in nuevos: e['supuesto'] = True
    elems = list(elems) + nuevos
    for e in elems:
        if e['tipo'] != 'hueco': continue
        x0, x1, y0, y1 = col(e['u0']), col(e['u1']), fila(e['y1']), fila(e['y0'])
        if x1 - x0 < 4 or y1 - y0 < 4: continue
        fx0, fx1, fy0, fy1 = colF(e['u0']), colF(e['u1']), filaF(e['y1']), filaF(e['y0'])
        dentro = foto[fy0:fy1, fx0:fx1].reshape(-1, 3)
        cint = np.median(dentro, 0).astype(np.float32) * gan if len(dentro) else madera0
        b = max(2, int(.12 * (fx1 - fx0)))
        anillo = np.concatenate([foto[max(0, fy0 - b):fy0, fx0:fx1].reshape(-1, 3), foto[fy0:fy1, max(0, fx0 - b):fx0].reshape(-1, 3),
                                 foto[fy0:fy1, fx1:fx1 + b].reshape(-1, 3)])
        if len(anillo) > 10:
            ca = np.clip(np.median(anillo, 0).astype(np.float32) * gan, 0, 255)
            if np.linalg.norm(ca - pared) > 40:                       # recercado de color (albero, almagra…)
                r_ = int(.12 * PX_M); out[max(0, y0 - r_):y1, max(0, x0 - r_):min(W, x1 + r_)] = ca
        if e['clase'] == 'puerta':
            madera = cint if cint.mean() < 150 else madera0
            out[y0:y1, x0:x1] = madera; mid = (x0 + x1) // 2; out[y0:y1, mid - 1:mid + 1] = madera * .55
            for xa, xb in ((x0, mid), (mid, x1)):
                for ya, yb in ((y0, (y0 + y1) // 2), ((y0 + y1) // 2, y1)):
                    m = max(3, (xb - xa) // 6); out[ya + m:yb - m, xa + m:xb - m] = madera * .82
        elif e.get('persiana') or (np.linalg.norm(cint - pared) < 60 and cint.mean() > 120):
            out[y0:y1, x0:x1] = cint
            for yy in range(y0, y1, max(3, int(.045 * PX_M))): out[yy:yy + 1, x0:x1] = cint * .72
        else:
            marco = np.array([236, 234, 228], np.float32); out[y0:y1, x0:x1] = marco
            m = max(3, int(.06 * PX_M)); mid = (x0 + x1) // 2
            for xa, xb in ((x0 + m, mid - m // 2), (mid + m // 2, x1 - m)):
                if xb <= xa or y1 - y0 <= 2 * m: continue
                out[y0 + m:y1 - m, xa:xb] = vid * np.linspace(1.35, .85, y1 - y0 - 2 * m)[:, None, None]
                n_p = 3 if e['clase'] == 'balconera' else 2
                for k in range(1, n_p):
                    yk = y0 + m + (y1 - y0 - 2 * m) * k // n_p; out[yk - 1:yk + 1, xa:xb] = marco
            if e['clase'] == 'ventana': out[y1:y1 + int(.05 * PX_M), max(0, x0 - 6):x1 + 6] = pared * .82
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([out, cv2.resize(alfa_f, (W, H), interpolation=cv2.INTER_LINEAR)]), 'RGBA'), nuevos
