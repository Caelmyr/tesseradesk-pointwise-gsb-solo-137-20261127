# Tessera Desk

Tessera Desk is a local image workbench for architectural mosaic conservation. It keeps uploaded source photographs, image-derived findings, annotated views, physical replacement outlines and stock tickets on a single board. The bundled North landing scene is synthetic training material.

## Start

With Docker and Compose, run `docker compose up --build --wait` and open `http://127.0.0.1:19943/`. The service publishes only on loopback. Run `docker compose down` to stop it. The `boards` volume contains board data and is retained by a normal shutdown. Set `TESSERA_PORT` to change the host port.

For local development, use Python 3.11 and install the versions in `requirements.txt` into a virtual environment. Run `PYTHON_BIN=.venv/bin/python PORT=19943 ./start.sh`. The default native data directory is `.tessera-data`. `TESSERA_DATA` can point at a separate writable directory.

## Work with photographs

- Choose **Open demo** or create a board and add PNG, JPEG or WebP source photographs. Select a source thumbnail, click the image to mark points, and move them into a tool with **Use points**. Demo tools offer editable presets. The displayed image coordinate system starts at the upper left, with X increasing rightward and Y increasing downward.
- **Photo geometry** provides source scale, a planar orthophoto from ordered control marks, line and area measurement, repeated-photo registration, comparison views and a two-photo mosaic. Select **Use as working image** on a compatible result to work in that image's coordinates. Artifacts can be viewed separately without changing the working input.
- **Colour and materials** provides neutral card calibration, robust swatches, material comparison in CIEDE2000, local colour maps and evidence from repeated photography and cleaning tests. The **Inspect a cleaning trial** tool also keeps a reusable layered cleaning sheet: it reads the A/B stratigraphy cards from the outside in (supported red and blue stain layers, stopping at the first gold original-glaze cell), chooses one legal whole-piece gel order within three rounds and two packs per gel, saves the original layer codes, adopted gel order and per-area handover, and on reopen verifies a separately uploaded return contact sheet round by round (gel swept and the layer actually lifted at each area). Transparent card cells, missing gold glaze or unphotographed required rounds hold the sheet for review; gold recorded as lifted soil, skipped layers, swapped rounds or extra sweeps reject the return.
- **Tile and grout** provides manual and inferred joint guides, tile-by-tile inventories, mortar coverage, cross-sectional joint widths and repair strip checks. A passing dry fit can be opened in the strip cutting-list tool to generate stock lengths.
- **Surface condition** locates photographic evidence of hairline cracks, pale deposits, glare, focus changes and worn glaze. Registered images of the same patch under three or more lamp directions can produce a relative relief estimate and simulated raking views.
- **Replacement workshop** separates the traced replacement shape from its photographed stock. Mark donor flaws, choose a single fitting position, then issue its cut to update the remaining donor surface. Full-scale PDF templates include a measured check bar. Issued parts can be inspected against the traced template.
- **Field marks** preserves source coordinates, priority and review history. **Evidence** opens saved results, shows issued cut tickets, and exports a portable evidence ZIP. Its local ZIP verifier reports checked member hashes and shape. Saved analyses also offer full CSV tables.

## Image and measurement limits

The desk accepts still JPEG, PNG and WebP images up to 22 MB, 3,800 pixels on a side and eight million pixels overall. Source downloads preserve the original bytes. Working views use EXIF orientation. Alpha below 255 denotes unsupported evidence. A board allows up to 72 source photos and 700 results. Individual operations use lower limits according to the working grid, image footprint or number of controls. Analysis endpoints admit at most two simultaneous image jobs.

The plane tool assumes a roughly flat mosaic and explicit physical dimensions. Tile guides, feature maps, and light estimates are review aids. Reflective glazes can violate the diffuse-light relief model. Colour values depend on capture lighting and calibration. Pattern scans use sampled correlation. Stock and strip fitting use sampled masks and real-photo support; check printed scale and the actual available material before cutting.

Saved photo bytes are addressed by content hash. Board metadata, versions, issued cuts and saved operation snapshots are stored in SQLite. Evidence packages are review exports. Their manifest verifies the packaged contents, and the workspace data directory is the backup source for editing again.
