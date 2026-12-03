"""Empaqueta las fotos de cada zona en unos pocos JSON (imágenes en base64) para publicar la página sin miles
de archivos sueltos: fotos.json (texturas de fachada), fotos_foto.json (fotos originales de las fachadas
mejoradas o simuladas, para comparar) y fotos_orig.json (las fotos del Catastro, a 480 px, para el editor).
Uso: python3 empaquetar.py [zona ...]"""
import base64, glob, io, json, os, sys
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
RAIZ = os.path.join(os.path.dirname(__file__), '..', 'demo', 'zonas')
zonas = sys.argv[1:] or sorted(os.listdir(RAIZ))
for z in zonas:
    d = os.path.join(RAIZ, z, 'fotos')
    fot, com, ori = {}, {}, {}
    # calidades pensadas para que el pueblo entero quepa en una página (256 MB como mucho)
    def webp(f, q, mx):
        im = Image.open(f); im.thumbnail((mx, mx)); buf = io.BytesIO(); im.save(buf, 'WEBP', quality=q)
        return base64.b64encode(buf.getvalue()).decode()
    for f in sorted(glob.glob(os.path.join(d, '*.webp'))):
        n = os.path.basename(f)
        if n.endswith('.foto.webp'): com[n[:-10]] = webp(f, 55, 512)
        else: fot[n[:-5]] = webp(f, 72, 900)
    for f in sorted(glob.glob(os.path.join(d, 'orig', '*.jpg'))):
        im = Image.open(f).convert('RGB'); im.thumbnail((320, 320)); buf = io.BytesIO(); im.save(buf, 'JPEG', quality=55)
        ori[os.path.basename(f)[:-4]] = base64.b64encode(buf.getvalue()).decode()
    for nombre, datos in (('fotos.json', fot), ('fotos_foto.json', com), ('fotos_orig.json', ori)):
        json.dump(datos, open(os.path.join(RAIZ, z, nombre), 'w'), separators=(',', ':'))
    tam = lambda n: os.path.getsize(os.path.join(RAIZ, z, n)) / 1e6
    print(z, f"fotos {tam('fotos.json'):.1f} MB, comparar {tam('fotos_foto.json'):.1f} MB, catastro {tam('fotos_orig.json'):.1f} MB")
