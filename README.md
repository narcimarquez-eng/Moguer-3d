# Moguer 3D

Recreación en 3D del pueblo de Moguer (Huelva) para usarla en juegos.

## Prueba: calle Andalucía

`demo/` es una primera prueba en un recuadro de 320 × 320 m alrededor de la calle Andalucía:

- Relieve del MDT02 (2 m) con la ortofoto PNOA encima.
- 574 partes de edificio del Catastro, con su altura según el número de plantas. Las azoteas y los tejados llevan la ortofoto.
- 26 casas de la calle Andalucía con su **foto de fachada del Catastro** pegada en el muro que da a la calle. Las fotos se recortan solas (cielo arriba, suelo y bordes) y se reparten por todo el ancho de la fachada.

Se abre con `demo/index.html` desde un servidor web (no funciona abriendo el archivo directamente, porque carga `escena.json` y las fotos). Botones: **A pie** (WASD o flechas y arrastrar para mirar) o **Desde el aire**, y **Fotos** para comparar con los muros en blanco. Capturas en `demo/capturas/`.

`scripts/preparar_demo.py` genera `demo/escena.json`, `demo/orto.jpg` y `demo/fotos/` a partir de los datos descargados.

## Datos

- `datos/mdt02_moguer.tif`: recorte del MDT02 (ver `datos/LEEME.md`). El original completo está en la release `MDT02Moguer`.
- Casas y fotos de fachada: Dirección General del Catastro, pedidas a través de `catastro.php` del visor de meteohuelva.es.
- Calles: © colaboradores de OpenStreetMap, licencia ODbL.
- Ortofoto PNOA y MDT02: © Instituto Geográfico Nacional de España, licencia CC BY 4.0.
- three.js (`demo/vendor/`), licencia MIT.
