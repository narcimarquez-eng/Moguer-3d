"""Divide una fachada enderezada en zonas: cielo, pretil de la azotea y plantas.

- Cielo: píxeles azules (o muy claros y lisos en la parte alta) unidos al borde de arriba. Por cada
  columna, el cielo llega hasta la primera fila a partir de la cual hay fachada seguida (así un cable
  o una farola no cortan el cielo). El cielo se vuelve transparente: el muro 3D acaba donde acaba la
  casa en la foto, con la forma real del pretil, las cornisas y los remates.
- Cornisa: la línea horizontal más marcada justo debajo de la silueta. Lo que hay por encima es el
  pretil de la azotea (o el alero).
- Plantas: con el número de plantas del Catastro se buscan las líneas de forjado (vuelo de los
  balcones, impostas) cerca de donde caerían si todas las plantas midieran igual.

zonas(img, plantas) -> dict con 'rgba' (PIL RGBA), 'v' (lista de [v, metros]: v de la textura, 0 abajo
y 1 arriba, y la altura en metros sobre el suelo), 'hf' (altura hasta la cornisa), 'filas' (para el
dibujo de comprobación) y 'cielo' (fracción de la foto que era cielo).
"""
import numpy as np, cv2
from PIL import Image

ALTO_PLANTA = 3.2


def mascara_cielo(a):
    h, w = a.shape[:2]
    f = a.astype(np.int16); r, g, b = f[..., 0], f[..., 1], f[..., 2]
    gris = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    var = cv2.blur(gris * gris, (7, 7)) - cv2.blur(gris, (7, 7)) ** 2
    liso = var < 40
    azul = (b - r > 14) & (b > 95) & (b >= g)
    claro = (r > 225) & (g > 225) & (b > 225) & liso
    claro[int(h * .4):] = False                 # cielo blanco solo arriba (las paredes encaladas también son blancas)
    negro = (r < 8) & (g < 8) & (b < 8)          # esquinas sin foto que deja el enderezado
    cand = (azul | claro | negro).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(cand, connectivity=4)
    arriba = set(np.unique(lab[0])) - {0}
    cielo = np.isin(lab, list(arriba))
    # por columnas: el cielo baja hasta que empieza fachada seguida (al menos 4 % del alto)
    tope = np.zeros(w, int); run = max(4, int(h * .04))
    for x in range(w):
        col = ~cielo[:, x]; y = 0
        while y < h:
            if col[y] and col[y:y + run].all(): break
            y += 1
        tope[x] = y
    # suavizado ligero de la silueta (quita dientes de un píxel)
    if w > 5:
        pad = np.pad(tope, 2, mode='edge')
        tope = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1).astype(int)
    return tope


def perfil_horizontal(a, tope):
    gris = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(gris, cv2.CV_32F, 0, 1, ksize=3))
    h, w = gris.shape
    filas = np.arange(h)[:, None]
    gy[filas < tope[None, :] + 2] = 0           # solo la fachada
    # una línea de forjado o de cornisa cruza casi toda la fachada: se cuenta qué parte del ancho tiene borde
    borde = (gy > 40).mean(1)
    return cv2.GaussianBlur(borde.reshape(-1, 1).astype(np.float32), (1, 5), 0).ravel()


def zonas(img, plantas):
    a = np.asarray(img.convert('RGB')); h, w = a.shape[:2]
    plantas = max(1, int(plantas or 1))
    tope = mascara_cielo(a)
    cielo = tope.mean() / h
    s_alto = int(np.percentile(tope, 20))       # donde empieza la casa (lo más alto, sin remates sueltos)
    s_med = int(np.median(tope))
    p = perfil_horizontal(a, tope)
    suelo = h - 1
    # cornisa: línea fuerte en la parte alta de la fachada, por debajo de la silueta
    lo, hi = s_med, min(h - 1, s_med + int((suelo - s_med) * .28))
    cornisa = lo + int(np.argmax(p[lo:hi])) if hi > lo + 2 else s_med
    if p[cornisa] < .25: cornisa = s_med        # sin una línea clara: no hay pretil, la casa acaba en la silueta
    # forjados entre la cornisa y el suelo
    lineas = [suelo]
    paso = (suelo - cornisa) / plantas
    for k in range(1, plantas):
        esperado = suelo - k * paso
        a0, a1 = int(esperado - paso * .22), int(esperado + paso * .22)
        a0 = max(a0, cornisa + 3); a1 = min(a1, lineas[-1] - 3)
        y = a0 + int(np.argmax(p[a0:a1])) if a1 > a0 else int(esperado)
        if p[y] < .18: y = int(esperado)        # sin línea clara, reparto igual
        lineas.append(y)
    lineas.append(cornisa)
    hf = ALTO_PLANTA * plantas
    escala = hf / max(1, suelo - cornisa)       # metros por píxel (para el pretil)
    v = [[round(1 - y / (h - 1), 4), round(k * ALTO_PLANTA, 2)] for k, y in enumerate(lineas)]
    arriba = min(s_alto, cornisa)
    if arriba < cornisa:
        v.append([round(1 - arriba / (h - 1), 4), round(hf + min(2.5, (cornisa - arriba) * escala), 2)])
    if arriba > 0:
        v.append([1.0, round(v[-1][1] + arriba * escala, 2)])
    # textura con el cielo transparente
    alfa = (np.arange(h)[:, None] >= tope[None, :]).astype(np.uint8) * 255
    alfa = cv2.GaussianBlur(alfa, (3, 3), 0)
    rgba = Image.fromarray(np.dstack([a, alfa]), 'RGBA')
    return {'rgba': rgba, 'v': v, 'hf': hf, 'cielo': round(float(cielo), 3),
            'filas': {'tope': tope, 'cornisa': cornisa, 'lineas': lineas, 'arriba': arriba}}


def dibujo(img, z):
    """Foto con las zonas pintadas: cielo en rojo, pretil en amarillo, forjados en verde."""
    a = np.asarray(img.convert('RGB')).copy(); h, w = a.shape[:2]
    t = z['filas']['tope']
    for x in range(w):
        a[:t[x], x] = (a[:t[x], x] * .35 + np.array([230, 40, 40]) * .65).astype(np.uint8)
    c = z['filas']['cornisa']
    for x in range(w):
        if t[x] < c: a[t[x]:c, x] = (a[t[x]:c, x] * .6 + np.array([250, 210, 40]) * .4).astype(np.uint8)
    for y in z['filas']['lineas']:
        y = min(max(int(y), 1), h - 2); a[y - 1:y + 2] = [40, 200, 60]
    return Image.fromarray(a)
