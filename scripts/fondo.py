"""Fondo de todo el recuadro: relieve del MDT02 cada 10 m con la ortofoto encima y las casas sueltas de las
casillas que no son zona. El visor lo dibuja por debajo de las zonas, así no quedan huecos entre ellas (las
casillas con menos de 5 edificios, que no son zona) y se ve el paisaje alrededor.
Salida: demo/fondo.json (el visor lo lee una vez y lo coloca según el origen de la zona abierta)."""
import base64, io, json, os, time, urllib.request
import numpy as np, rasterio
from rasterio.windows import from_bounds
from PIL import Image
from shapely.geometry import Polygon
DAT = '/home/user/datos'
OUT = os.path.join(os.path.dirname(__file__), '..', 'demo', 'fondo.json')
zonas = json.load(open(os.path.join(DAT, 'zonas.json')))
E0 = min(z['bbox'][0] for z in zonas) - 300; N0 = min(z['bbox'][1] for z in zonas) - 300
E1 = max(z['bbox'][2] for z in zonas) + 300; N1 = max(z['bbox'][3] for z in zonas) + 300
PASO = 10
mdt = rasterio.open(os.path.join(DAT, 'mdt02.tif'))
nx, ny = int((E1 - E0) / PASO), int((N1 - N0) / PASO)
Z = mdt.read(1, window=from_bounds(E0, N0, E1, N1, mdt.transform), out_shape=(ny, nx), boundless=True,
             fill_value=mdt.nodata, resampling=rasterio.enums.Resampling.average).astype(float)
Z[Z <= -1000] = np.nan
Z = np.where(np.isnan(Z), np.nanmedian(Z), Z)
# ortofoto a 50 cm (máx. 4096 px de lado), por trozos si hace falta
W, H = min(4096, int((E1 - E0) / 2)), min(4096, int((N1 - N0) / 2))
url = ('https://www.ign.es/wms-inspire/pnoa-ma?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=OI.OrthoimageCoverage'
       f'&STYLES=&CRS=EPSG:25829&BBOX={E0},{N0},{E1},{N1}&WIDTH={W}&HEIGHT={H}&FORMAT=image/jpeg')
for i in range(4):
    try:
        dat = urllib.request.urlopen(url, timeout=300).read()
        if dat[:2] == b'\xff\xd8': break
    except Exception as e: print('ortofoto, reintento', e)
    time.sleep(10)
buf = io.BytesIO(); Image.open(io.BytesIO(dat)).convert('RGB').save(buf, 'JPEG', quality=72)
# casas de las casillas que no son zona
ids = {(z['x'], z['y']) for z in zonas}
sueltas = []
for f in json.load(open(os.path.join(DAT, 'casas.geojson')))['features']:
    P = Polygon(f['geometry']['coordinates'][0])
    if not P.is_valid: continue
    c = P.centroid; k = (int((c.x - 690047) // 300), int((c.y - 4125300) // 300))
    if k in ids or not (E0 < c.x < E1 and N0 < c.y < N1): continue
    ring = f['geometry']['coordinates'][0][:-1]
    pl = f['properties']['plantas'] or 1
    fx = lambda x, y: Z[min(ny - 1, max(0, int((N1 - y) / PASO))), min(nx - 1, max(0, int((x - E0) / PASO)))]
    sueltas.append({'r': [[round(x, 1), round(y, 1)] for x, y in ring], 'b': round(float(min(fx(x, y) for x, y in ring)), 2),
                    'h': round(3.2 * pl + .6, 2)})
json.dump({'utm': [E0, N0, E1, N1], 'paso': PASO, 'nx': nx, 'ny': ny, 'z': [round(v, 1) for v in Z.ravel().tolist()],
           'orto': base64.b64encode(buf.getvalue()).decode(), 'sueltas': sueltas}, open(OUT, 'w'), separators=(',', ':'))
print('fondo', nx, 'x', ny, 'ortofoto', W, 'x', H, round(len(buf.getvalue()) / 1e6, 1), 'MB;', len(sueltas), 'casas sueltas;',
      round(os.path.getsize(OUT) / 1e6, 1), 'MB')
