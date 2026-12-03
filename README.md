# Moguer 3D

Recreación en 3D del pueblo de Moguer (Huelva) para usarla en juegos.

## Todo el pueblo

El pueblo está dividido en 130 zonas de 300 × 300 m (`demo/zonas.json`): todas las casillas con al menos 5 edificios del Catastro, el 98,6 % de las casas, con 3.981 fotos de fachada (de 4.146 parcelas con referencia; las demás no tienen foto en el Catastro). Las que no tienen calle con nombre llevan el del paraje más cercano. El visor (`demo/index.html`) tiene un menú y un mapa para elegir la zona (la dirección `#z5-7` abre esa zona directamente) y carga también las 8 zonas de alrededor en versión ligera (relieve con ortofoto y casas con su color), para que el pueblo se vea seguido.

Para rehacerlo todo:

1. `scripts/descargar_fotos.py refs.json fotos/`: baja las fotos de fachada, una por segundo (se puede cortar y volver a lanzar).
2. `scripts/preparar_todo.py 4`: prepara las 130 zonas, 4 a la vez (`scripts/preparar.py <zona>` hace una). Es el proceso de la calle Andalucía generalizado: cada parcela va a la calle de su fachada más larga, las esquinas se sacan del plano (ver más abajo), las casas sin foto llevan una fachada tipo, cada casa se asienta a la cota de su huella (el terreno se aplana debajo, para que ninguna quede enterrada), las paredes que dan a la calle y no tienen foto llevan una fachada genérica (zócalo, ventana con reja, balconera con balcón), y el suelo es el dibujo de cuadrados en la calle Andalucía, asfalto en las carreteras y adoquín en el resto. La salida va a `demo/zonas/<zona>/`, que no se guarda en el repositorio.
3. `scripts/iglesia.py`: coloca el modelo de la iglesia de Santa María de la Granada (`datos/modelos/iglesia_granada.glb`) sobre su planta de OpenStreetMap, a escala y girada, y escribe `demo/iglesia.json`; `preparar.py` quita las parcelas del Catastro que caen dentro y aplana el terreno a su cota.
4. `scripts/fondo.py`: el fondo de todo el recuadro (relieve cada 10 m con la ortofoto y las casas sueltas de las casillas que no son zona), que el visor dibuja por debajo de las zonas para que no queden huecos entre ellas.
5. `scripts/empaquetar.py`: comprime las fotos y junta cada zona en tres archivos (`base.json`: escena, ortofoto y suelos; `detalle.json`: balcones y fotos de fachada; `extra.json`: fotos para comparar y del editor), para que el pueblo entero quepa en una página (256 MB y 512 archivos como mucho).

## Prueba: calle Andalucía

`demo/` es una primera prueba en un recuadro de 320 × 320 m alrededor de la calle Andalucía:

- Relieve del MDT02 (2 m) con la ortofoto PNOA encima.
- 574 partes de edificio del Catastro, con su altura según el número de plantas. Las azoteas y los tejados llevan la ortofoto.
- 26 casas de la calle Andalucía con su **foto de fachada del Catastro** pegada en el muro que da a la calle.
  - Las fotos se **enderezan** (`scripts/enderezar.py`): se buscan las líneas rectas de la foto, los puntos de fuga de las verticales y de las horizontales de la fachada, y con ellos el giro de la cámara; la foto se pone de frente con sus proporciones reales y se recorta a la fachada. Sale bien en 25 de las 26; la otra se recorta sin enderezar. Comparación en `demo/capturas/fotos_enderezadas.jpg`.
  - Si la fachada es bastante más larga que lo que sale en la foto (a la altura de la casa), la foto se **repite** en lugar de estirarse.
  - El resto de muros de la casa se pintan con el **color de pared y de zócalo** sacado de su foto.
  - Cada foto se divide **por zonas** (`scripts/zonas.py`): el **cielo** se vuelve transparente, así que el muro acaba con la silueta real del pretil, las cornisas y los remates; por debajo de la silueta se busca la **cornisa** (lo de encima es el pretil de la azotea) y, con el número de plantas del Catastro, las líneas de los **forjados** (vuelo de los balcones, impostas). Cada planta de la foto se coloca a la altura de su planta en 3D (3,2 m por planta) y la azotea queda a la altura de la cornisa. Comprobación en `demo/capturas/zonas.jpg` (rojo: cielo; amarillo: pretil; verde: plantas).
  - Si una foto no se puede enderezar entera, se intenta con un recorte más pequeño; si tampoco, la casa lleva una **fachada tipo** dibujada en Python (`sintetica.fachada_tipo`) con los colores de su foto y sus plantas: puerta y ventanas con reja abajo, balconera con balcón por vano arriba. Se corrige con el editor como las demás.
  - Una parcela que da a la calle con **varias partes** (alas) lleva la foto repartida a lo largo de todas ellas.
  - **Esquinas**: que una casa es de esquina se sabe por el plano: la parcela da también a otra calle que dobla (más de 30° con la principal) con 2,5 m o más de fachada, tenga el nombre que tenga. Entonces se busca la arista en la foto, primero por los dos puntos de fuga horizontales (`enderezar.esquina`) y, si no salen, por hacia dónde fugan las líneas a cada lado (`enderezar.arista_esquina`: mirando una esquina desde fuera, la fachada de la izquierda fuga a la izquierda y la de la derecha a la derecha). Cada lado se endereza por separado y va a su calle (`<ref>-2`); qué lado es cuál sale de la geometría, mirando la esquina desde fuera. Si la foto solo enseña una fachada, va a la calle principal y el otro lado lleva una fachada dibujada con los colores y las plantas de esa casa (zócalo, puerta, rejas, balcones), igual que el tercer lado en las casas de final de manzana (`<ref>-3`). En todo el pueblo, 362 esquinas con la foto partida (79 encontradas por las pendientes) y 456 con el otro lado dibujado.
  - **Zócalos que sobresalen** (`elementos.zocalo_saliente`, `elementos.vuelo_zocalo`): se intentó medir el vuelo por triangulación (el canto del zócalo junto a las puertas se ve corrido respecto a la jamba de encima, vuelo = desplazamiento / tan(giro de la cámara)), pero con 40–100 px/m un vuelo normal de 3–5 cm son 1–3 píxeles: no se puede medir. Se usa en su lugar el canto del borde de arriba (una línea fina más clara o más oscura que la pared y el zócalo): si está, el zócalo sobresale y se le pone en 3D un canto y unos extremos de 4 cm de vuelo (la cara de delante sigue siendo la foto). Solo se detectan zócalos con color; en esta calle sale uno saliente (la 1678402).
- **La fachada empieza en el suelo** (`enderezar.suelo_en_foto`): en la foto enderezada se busca dónde acaba la mayoría de las verticales de la fachada (jambas, esquinas, puertas) y se afina con la línea horizontal más marcada de alrededor; por debajo es acera y se recorta. Así la acera no queda pintada en la pared y las alturas de las plantas cuadran. Comprobación en `demo/capturas/linea_del_suelo.jpg`. Los huecos de la planta baja con barrotes que bajan hasta el suelo (ventanas de reja hasta el suelo) llevan su reja en 3D.
- **Fotos muy malas: la casa se simula** (`sintetica.simular`): si la foto tiene muy pocos píxeles por metro o los bordes muy corridos, la fachada se dibuja entera en Python con los colores y medidas sacados de la foto: cal, zócalo (altura y color), cornisa e impostas, y cada hueco detectado con su recercado, puerta de cuarterones, ventana con marco y cristales o persiana con lamas. Las plantas en las que no se ha visto ningún hueco se completan con lo más probable (puerta en el centro y ventanas con reja abajo, balconera con balcón arriba, en vanos de 3,2 m), y salen también en 3D. En el editor, «Fachada: automática / foto / simulada» lo fuerza casa por casa.
- **Suelo de las calles** (`scripts/suelos.py`): cada calle es una cinta que sigue el relieve, con el ancho medido entre las fachadas de uno y otro lado. La calle Andalucía lleva su dibujo, medido en la ortofoto: losas claras de 40 cm y, en rojizo oscuro, cuadrados de 3,6 m alineados con la calle, separados 1,6 m (un cuadrado cada 5,2 m), con un cuadrado macizo de 80 cm en el centro, puestos donde caen de verdad. Las demás calles, adoquín de granito gris en hiladas.
- **Fachadas borrosas rehechas en Python** (`scripts/sintetica.py`): se mide la nitidez de cada foto (varianza del laplaciano a 40 px/m) y sus píxeles por metro; si es borrosa (10 de las 25 de esta calle), se amplía a 100 px/m y se rehacen nítidas las partes lisas: la **cal** (su color en la foto, con grano de enlucido y la luz y las sombras de la foto) y el **zócalo** con color (almagra, barro, albero, azulejo): su altura, su color y su textura, con piezas del tamaño de las juntas medidas si las tiene y moldura de remate. Puertas, ventanas, rótulos y todo lo demás se queda de la foto, enfocado. En el visor, el botón **Borrosas** cambia entre la versión de Python y la foto original (`fotos/<ref>.foto.webp`). Comparación en `demo/capturas/borrosa_antes_despues.jpg`.
- **Balcones, rejas, cornisas e impostas en 3D** (`scripts/elementos.py`), sacados de cada foto:
  - Balcones: en cada planta alta se mira la franja de algo menos de un metro sobre el forjado; donde hay barandilla (barrotes verticales) o hueco de puerta balconera, hay balcón. Sale su ancho, sueltos o corridos, y luego se busca en la foto dónde empieza y acaba su barandilla, para poner la losa y la barandilla 3D a esa altura. Se construyen con losa, moldura por debajo y barandilla de barrotes con pasamanos y laterales, y la barandilla pintada se borra de la foto (se rellena con lo que la rodea) para que no se vea doble.
  - Ventanas, puertas balconeras y puertas: los huecos oscuros de cada planta (y, sobre cada balcón, el hueco que dejan ver los barrotes). En las plantas altas también las ventanas con la **persiana o la contraventana cerrada**, que no son oscuras: se buscan por su color distinto de la cal o por el rayado horizontal de las lamas. Todo balcón lleva su puerta; si no se ve (persiana bajada), se pone una del ancho del balcón. En el visor se abren en el muro: el fondo va metido 22–30 cm con su trozo de foto y los cuatro lados del hueco en el color de la casa en sombra. Las ventanas llevan alféizar.
  - Planta baja: los huecos oscuros con forma de rectángulo; los que llegan al suelo son puertas (con escalón) y los demás ventanas con reja saliente y poyete.
  - Cornisa con moldura a todo lo largo, del color de la foto en esa franja; impostas entre plantas donde la línea es muy marcada.
  - Las cajas se orientan siempre con las caras hacia fuera (antes, según hacia dónde mirase la fachada, algunas losas y barrotes salían vueltos del revés y se veían torcidos). Se exportan en `demo/elementos.glb` (para Godot, Unity, Blender…) y en `demo/elementos.glb.json` (el mismo GLB en base64, que es lo que carga la página: el visor de artefactos de Claude no sirve `.glb` ni deja pedir direcciones `data:`). Detección en `demo/capturas/elementos_detectados.jpg` (azul: balcones; magenta: ventanas; celeste: puertas balconeras; naranja: puertas).

Se abre con `demo/index.html` desde un servidor web (no funciona abriendo el archivo directamente, porque carga `escena.json` y las fotos). Botones: **A pie** (WASD o flechas y arrastrar para mirar) o **Desde el aire**, y **Fotos** para comparar con los muros en blanco. Capturas en `demo/capturas/`.

Las dependencias de los scripts están en `scripts/requirements.txt`. `scripts/preparar_demo.py` genera `demo/escena.json`, `demo/orto.jpg` y `demo/fotos/` a partir de los datos descargados.

### Editar casas a mano

En el visor, **Editar casa** y luego tocar una casa abre un panel con:

- su **referencia catastral** (botón para copiarla y enlace a la Sede del Catastro);
- su **foto enderezada** con los balcones, ventanas, balconeras, puertas y rejas detectados, en recuadros de colores: se pueden mover, estirar por las esquinas, borrar, cambiar de tipo, añadir nuevos (botón de «Añadir» y arrastrar sobre la foto) o volver a lo detectado;
- **Tapar**: un recuadro sobre lo que estorba en la foto (una persona, un coche, un toldo); al rehacer la escena se borra y se rellena con el trozo de fachada de al lado, a la misma altura (`elementos.tapar`);
- la **foto original del Catastro** de la parcela y las de las parcelas **cercanas** (a menos de 45 m), para ver mejor la casa o elegir otra foto para ella;
- una **nota**.

**Guardar** la deja en la base de datos de la página (colección `ediciones`, un documento por referencia), de donde se lee para rehacer la casa; si la página no tiene base de datos, se guarda en el navegador. **Copiar** y **Descargar** dan la edición en JSON para pasarla por otro lado.

Para aplicarlas: las ediciones van en `datos/ediciones.json` de este repositorio (una lista con los documentos) y se vuelve a ejecutar `scripts/preparar_demo.py`: en las casas editadas, los balcones, huecos y rejas son los de la edición (la cornisa y las impostas siguen siendo las detectadas). La foto elegida de otra parcela y la nota quedan guardadas, pero todavía no se aplican solas.

## Datos

- `datos/mdt02_moguer.tif`: recorte del MDT02 (ver `datos/LEEME.md`). El original completo está en la release `MDT02Moguer`.
- Casas y fotos de fachada: Dirección General del Catastro, pedidas a través de `catastro.php` del visor de meteohuelva.es.
- Calles: © colaboradores de OpenStreetMap, licencia ODbL.
- Ortofoto PNOA y MDT02: © Instituto Geográfico Nacional de España, licencia CC BY 4.0.
- three.js (`demo/vendor/`), licencia MIT.
