# sombras

[English](README.en.md) | Español

Estudio de sombras para un proyecto solar en cubierta usando datos LiDAR PNOA gratuitos (IGN/CNIG, España).

![Certified non-human](assets/certified-non-human-transparent-256px.png)

Ejemplo de animación de sombras de un día (`sombras video --date ...`):

[![Animación de sombras](assets/sombras-poster.jpg)](https://github.com/enlavin/malasombra/raw/main/assets/sombras.mp4)

Las coordenadas (WGS84 grados decimales, longitud negativa en España) se dan en cada ejecución mediante `--lat/--long` o las variables de entorno `SOMBRA_LAT`/`SOMBRA_LONG`. Radio de estudio por defecto: 200 m (configurable con `--radius`).

## Pipeline

```text
export SOMBRA_LAT=37.176 SOMBRA_LONG=-3.598   # o pasa --lat/--long en cada comando
sombras fetch          # descubre + descarga teselas LiDAR LAZ de PNOA (~140 MB cada una) en ~/.cache/sombras/pnoa
sombras dsm            # DTM + DSM a 0,5 m a partir de retornos de suelo/todos (~/.cache/sombras/dsm)
sombras roof           # segmenta el edificio que contiene el punto, ajusta planos del tejado (inclinación/acimut/área)
sombras catastro       # obtiene la parcela catastral española del punto (refcat, polígono, uso, superficies)
sombras video --date 2025-12-21            # animación de sombras de un día (24 fotogramas, horarios)
sombras video --year 2025 --res 1.0        # animación de todo el año, un fotograma por hora (8760 fotogramas)
sombras video --month 2026-10:2027-03 --hour 12   # rango horario fijo abarcando varios años
sombras image --year 2025 --hour 13:00 --res 1.0  # un PNG por día a hora fija (para dashboards)
sombras image --date 2025-06-21 --hour 9-18      # un PNG por hora coincidente de ese día
sombras image --month 2025-06 --res 1.0          # 24 JPEG por día (cada hora) durante el mes
sombras image --date 2025-06-21 --step-min 180   # cada timestep del día (sin --hour)
sombras yield --year 2025 --res 1.0        # resumen anual de insolación, sin vídeo
sombras ortho                              # vuelca el mapa base ortofoto como PNG (debug)
```

`sombras catastro` consulta la parcela catastral bajo el punto GPS mediante los
servicios gratuitos de la Dirección General del Catastro (REST OVC Coordinates
para el refcat, WFS CP de INSPIRE para el polígono en UTM 30N, REST DNP para
uso/superficie construida/año). Los resultados se cachean en
`~/.cache/sombras/catastro`. Cuando existe un informe `roof_*.json` de la misma
ubicación en el directorio de salida, también muestra la cobertura
tejado-vs-parcela (superficie construida sobre superficie de parcela, fracción
del contorno LiDAR dentro de la parcela). El servicio cubre toda España
**excepto País Vasco y Navarra** (con catastros propios); ahí termina con un
aviso — usa `--house` en su lugar. `--catastro` en `video` e `image` dibuja el
contorno de la parcela en verde bajo el contorno del tejado.

La cartografía catastral suele llevar un desfase de georreferenciación
sistemático (1–5 m) respecto a PNOA/LiDAR. Por defecto la parcela se ajusta
automáticamente a los bordes de la ortofoto: una traslación pura sobre una
ventana de ±6 m se puntúa por la magnitud del gradiente de la ortofoto bajo el
contorno de la parcela; si la mejor puntuación no es claramente superior a la
sin desplazar, o hay un pico competidor casi tan fuerte (manzanas densas con
bordes compartidos), el ajuste se rechaza con un aviso y la parcela se deja
sin desplazar. `--parcel-shift DX,DY` (metros, UTM E/N, en `catastro`, `video`
e `image`) aplica una traslación manual y anula el ajuste automático; el
desplazamiento aplicado y los diagnósticos del ajuste se guardan en el informe
`catastro_*.json`.

Opciones de vídeo: `--step-min` (minutos por fotograma, 60 por defecto), `--fps`, `--res` (resolución de la malla en m; en modo año funciona bien 1.0 por defecto), `--incidence` (colorea los tejados soleados por el ángulo de incidencia solar calculado a partir de la pendiente por píxel del DSM: verde = perpendicular, amarillo ≈ 45°, rojo = rasante, gris = sol detrás de la pendiente; la barra de etiquetas muestra el ángulo de incidencia medio del tejado en estudio), `--ortho` (renderiza el suelo con ortofoto PNOA en lugar de la base de sombreado).

Por defecto el suelo se renderiza como una base de sombreado sencilla; pasa `--ortho` para renderizarlo con ortofoto PNOA (WMTS de IGN sin clave, ~15–30 cm/px, la misma infraestructura CNIG que los datos LiDAR; los edificios conservan el tinte para que el contorno y el coloreado por incidencia sigan siendo legibles). Las teselas de ortofoto se mosaican sobre la malla del DSM y se cachean en `~/.cache/sombras/ortho` (con clave por ubicación + radio + resolución, validada contra la geometría de la malla; `sombras ortho` vuelca el mapa cacheado). Si el WMTS no responde, el renderizado vuelve a la base de sombreado con un aviso. Nota: las fechas de captura de ortofoto y LiDAR pueden diferir, por lo que obra nueva puede aparecer en la imagen pero no en el DSM.

`--building-contrast` (video e image) escala el contraste visual del color
ficticio de los edificios frente al suelo (1.0 = aspecto por defecto, >1 hace
que los edificios resalten, <1 los aplana hacia el fondo). Es puramente
estético: las sombras, el coloreado por incidencia y los cálculos de rendimiento
no se ven afectados. Los valores no por defecto añaden un sufijo `_c<factor>`
a los nombres de fichero de salida para que los renders no colisionen.

`--annotate SPEC` (video e image, repetible) dibuja gráficos superpuestos en
cada fotograma. SPEC es uno de:

```text
rect    CX,CY,W,H    [COLOR [WIDTH]]    # rectángulo hueco
ellipse CX,CY,RX,RY  [COLOR [WIDTH]]    # elipse hueca
arrow   X1,Y1,X2,Y2  [COLOR [WIDTH]]    # punta de flecha en (X2,Y2)
```

Las coordenadas son metros, desplazamientos este/norte desde el centro del
estudio (negativo = oeste/sur, misma convención que `--parcel-shift`). COLOR es
`R,G,B[,A]` con alfa en 0-1 (como `--catastro-color`), `#RRGGBB[AA]` o un color
con nombre (blanco por defecto ~90% opaco); WIDTH es el grosor del trazo en
píxeles de salida (3 por defecto). Las anotaciones se dibujan en el orden dado
y añaden un sufijo `_ann` a los nombres de fichero de salida.

```bash
sombras video --date 2025-12-21 \
  --annotate "rect 8,6,14,10 #ffd400 4" \
  --annotate "ellipse -6,-8,3,3 lime" \
  --annotate "arrow 20,-15,9,-3 red 4"
```

Opciones de sombras image: `--hour` (hora local fija `HH[:MM]` o rango `HH-HH`, misma semántica que `video`; `--month` sin `--hour` toma por defecto las 24 horas de cada día; con `--date`/`--year`, omitir `--hour` renderiza cada timestep `--step-min` del día), `--step-min`, `--res`, `--incidence`, `--ortho`. Las imágenes se escriben como JPEG (calidad 90) en una jerarquía por fechas — `YYYY/mm/DD/HH.jpg` (p. ej. `output/2025/06/01/13.jpg`), para que ninguna carpeta acumule cientos de ficheros; los fotogramas fuera de hora en punto reciben `HH-MM.jpg` (p. ej. `13-30.jpg`).

Las salidas van a `output/` por defecto; se puede anular por ejecución con `--out DIR` o la variable `SOMBRA_OUT`.

Cada comando imprime líneas `==>` de paso y barras de progreso en vivo (porcentaje + ETA; las descargas muestran MB + velocidad). Con salida canalizada degrada a líneas periódicas.

## Salidas (`output/`, ver `--out` / `SOMBRA_OUT`)

- `roof_<latXX.XXXXX_lonYY.YYYYY>.json` — polígono del contorno del edificio (UTM), planos del tejado (inclinación, acimut, área)
- `shadow_<date|year>_r<radius>_<lat-long>.mp4` — animación de sombras; superposición de marca de tiempo y posición solar; contorno cian = tejado en estudio
- `yield_<year>_r<radius>_<lat-long>.json` — insolación anual por plano (kWh/m²) con sombreado, generación estimada a PR 0,80

Las salidas dependientes de coordenadas incorporan una etiqueta `latXX.XXXXX_lonYY.YYYYY` (5 decimales ≈ 1 m) para que los ficheros de distintas ubicaciones nunca colisionen.

## Notas

- **Las claves de caché incluyen ubicación, radio, resolución y una firma de las teselas fuente** (nombres/tamaños/mtimes). Reejecutar con otra `--lat/--long/--radius` crea entradas de caché separadas; si una tesela se vuelve a descargar o un fichero de caché está corrupto o no coincide, se detecta y se reconstruye. Solo se leen las teselas que intersecan el bbox del estudio.
- La descarga de teselas usa un flujo con Chromium sin cabeza (el endpoint de CNIG exige un token reCAPTCHA v3 verificado por servidor); si la automatización falla, se imprimen instrucciones de descarga manual. Las descargas pasan por un fichero `.part` que solo se renombra al completarse.
- Motor de sombras: lanzamiento de rayos por fotograma (modo día) o mapa de horizonte cacheado (modo año, sectores de 2°).
- La irradiancia usa el modelo de cielo despejado (Ineichen) — espera cifras un ~15–25 % menores en el mundo real por la meteorología; multiplica en consecuencia.
