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
        if n.endswith('.foto.webp'): com[n[:-10]] = webp(f, 50, 400)
        else: fot[n[:-5]] = webp(f, 72, 900)
    for f in sorted(glob.glob(os.path.join(d, 'orig', '*.jpg'))):
        im = Image.open(f).convert('RGB'); im.thumbnail((256, 256)); buf = io.BytesIO(); im.save(buf, 'JPEG', quality=48)
        ori[os.path.basename(f)[:-4]] = base64.b64encode(buf.getvalue()).decode()
    for nombre, datos in (('fotos.json', fot), ('fotos_foto.json', com), ('fotos_orig.json', ori)):
        json.dump(datos, open(os.path.join(RAIZ, z, nombre), 'w'), separators=(',', ':'))
    tam = lambda n: os.path.getsize(os.path.join(RAIZ, z, n)) / 1e6
    print(z, f"fotos {tam('fotos.json'):.1f} MB, comparar {tam('fotos_foto.json'):.1f} MB, catastro {tam('fotos_orig.json'):.1f} MB")

# --- tres archivos por zona (la página admite como mucho 512): base.json (escena, ortofoto y suelos: lo que
# se usa también para las zonas vecinas), detalle.json (balcones y fotos de fachada) y extra.json (fotos para
# comparar y del Catastro, que se piden cuando hacen falta)
for z in zonas:
    d = os.path.join(RAIZ, z)
    L = lambda n: json.load(open(os.path.join(d, n)))
    base = {'escena': L('escena.json'), 'suelos': L('suelos.json'),
            'orto': base64.b64encode(open(os.path.join(d, 'orto.jpg'), 'rb').read()).decode()}
    det = {'elementos': L('elementos.glb.json'), 'fotos': L('fotos.json')}
    ext = {'comparar': L('fotos_foto.json'), 'orig': L('fotos_orig.json')}
    for n, o in (('base.json', base), ('detalle.json', det), ('extra.json', ext)):
        json.dump(o, open(os.path.join(d, n), 'w'), separators=(',', ':'))
