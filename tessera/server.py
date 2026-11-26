from functools import wraps
from io import BytesIO
import json
import logging
import os
from pathlib import Path
from threading import BoundedSemaphore

from flask import Flask, Response, jsonify, request, send_file, send_from_directory
from werkzeug.exceptions import HTTPException

from . import VERSION, operations, reporting, survey
from .imaging import MAX_UPLOAD, WorkbenchError, integer, string
from .storage import Repository, source_name

BASE = Path(__file__).resolve().parents[1]

AREAS = {
    'Photo geometry': {
        'orthophoto': ('Rectify a panel', operations.orthophoto_action),
        'measure': ('Measure a line or outline', operations.measure_action),
        'scale': ('Set a photo scale', operations.calibration_action),
        'registration': ('Register a repeat photo', operations.registration_action),
        'registration-probe': ('Probe both original photos', operations.registered_probe_action),
        'panel-mosaic': ('Assemble two panel photos', operations.montage_action),
        'photo-probe': ('Read color at a point', operations.probe_action),
        'outline-mask': ('Cut out photographic evidence', operations.transparency_action),
        'ruler-consensus': ('Compare physical rulers', operations.ruler_consensus_action),
        'line-acceptance': ('Verify a marked dimension', operations.line_acceptance_action),
        'edge-span': ('Inspect image edge transitions', operations.edge_span_action),
        'registration-sampling': ('Review paired photo sampling', operations.registration_sampling_action),
        'connection-evidence': ('Review shared evidence along a line', operations.connected_evidence_action),
    },
    'Colour and materials': {
        'grey-card': ('Correct a gray card', operations.grey_card_action),
        'swatches': ('Collect colour swatches', operations.swatches_action),
        'material-match': ('Compare replacement samples', operations.match_action),
        'palette': ('Map the panel palette', operations.palette_action),
        'colour-delta': ('Measure colour change', operations.colour_delta_action),
        'colour-hotspots': ('Find changed colour patches', operations.colour_hotspots_action),
        'cleaning': ('Inspect a cleaning trial', operations.cleaning_action),
    },
    'Tile and grout': {
        'tile-grid': ('Locate tile joints', operations.grid_action),
        'tile-inventory': ('Inventory visible tiles', operations.inventory_action),
        'tile-probe': ('Inspect an inventoried tile', operations.tile_probe_action),
        'grout-map': ('Review grout by section', operations.grout_matrix_action),
        'grout-transect': ('Measure a grout line', operations.grout_transect_action),
        'grout-strip-fit': ('Dry-fit a grout repair strip', operations.strip_fit_action),
        'grout-strip-plan': ('Cut a grout repair strip', operations.strip_plan_action),
        'mortar-colour': ('Read mortar colour along a line', operations.grout_colour_action),
        'motif-search': ('Find repeat motifs', operations.pattern_action),
        'repeat-spacing': ('Measure motif spacing', operations.spacing_action),
    },
    'Surface condition': {
        'crack-map': ('Trace candidate cracks', operations.crack_action),
        'deposit-map': ('Map deposits and staining', operations.stain_action),
        'condition-outline': ('Measure a condition area', operations.polygon_action),
        'raking-survey': ('Recover relative relief', operations.raking_action),
        'relief-profile': ('Section a relief map', operations.relief_section_action),
        'straightedge-gap': ('Measure straightedge gap', operations.straightedge_action),
        'straightedge-check': ('Check straightedge clearance', operations.straightedge_action),
        'virtual-light': ('Relight a mapped surface', operations.relight_action),
        'relief-patches': ('Find steep relief patches', operations.slope_regions_action),
        'capture-review': ('Check photographic coverage', operations.capture_action),
        'glare-review': ('Locate likely glare', operations.glare_action),
        'ruler-review': ('Check photographed ruler marks', operations.ruler_action),
        'sample-review': ('Check reference patches', operations.patch_compare_action),
        'trace-change': ('Compare hand-traced damage', operations.trace_change_action),
        'change-witness': ('Recheck stable photo witnesses', operations.change_witness_action),
        'texture-direction': ('Read glazed texture direction', operations.texture_direction_action),
        'texture-map': ('Map surface texture', operations.surface_texture_action),
        'texture-frequency': ('Measure repeating surface texture', operations.texture_frequency_action),
        'glaze-loss': ('Measure glaze edge loss', operations.glaze_loss_action),
    },
    'Replacement workshop': {
        'template-trace': ('Trace a replacement piece', operations.template_action),
        'stock-trace': ('Trace available donor stock', operations.donor_action),
        'stock-fitting': ('Place a piece on donor stock', operations.stock_fit_action),
        'stock-remainder': ('Review unused donor stock', operations.remainder_action),
        'print-template': ('Print a full-size pattern', operations.print_action),
        'cut-inspect': ('Inspect a cut replacement', operations.cut_inspect_action),
        'cut-ticket': ('Print a stock issue ticket', operations.cut_ticket_action),
    },
    'Survey reports': {
        'mark-register': ('Map recorded conditions', operations.mark_register_action),
        'condition-report': ('Prepare a condition survey', operations.condition_report_action),
        'photo-contact': ('Make a photo contact sheet', operations.contact_action),
        'source-audit': ('Audit evidence fingerprints', operations.audit_action),
        'repair-zones': ('Review repair zones', operations.repair_zones_action),
        'material-takeoff': ('Estimate repair materials', operations.material_takeoff_action),
        'zone-proof': ('Make repair zone evidence', operations.zone_proof_action),
    },
}
ACTIONS = {key: details for group in AREAS.values() for key, details in group.items()}
SURVEY_ALIASES = ('raking-consensus', 'raking-heights', 'height-consensus', 'consistent-heights',
                  'height-fusion', 'surface-fusion', 'relief-fusion', 'multi-light-relief',
                  'tile-relief', 'relief-map')
for alias in SURVEY_ALIASES:
    ACTIONS.setdefault(alias, ('Recover consistent relief', operations.raking_action))

for alias in ('straightedge', 'straightedge-gap', 'straight-edge-check', 'straight-edge-gap',
              'straightedge-gap-check', 'straightedge-measurement', 'straight-ruler-check',
              'ruler-straightedge', 'two-foot-check', 'two-foot-gap',
              'relief-straightedge', 'profile-straightedge', 'ruler-gap', 'ruler-clearance',
              'gap-under-ruler', 'gap-under-straightedge', 'maximum-gap',
              'tile-straightedge', 'tile-warp', 'tile-warp-check', 'tile-lippage',
              'edge-warp', 'edge-warp-check', 'warp-check', 'warped-edge-check',
              'warp-edge-check', 'lippage', 'lippage-check', 'feeler-gauge', 'clearance-check'):
    ACTIONS.setdefault(alias, ('Check straightedge clearance', operations.straightedge_action))


def payload():
    value = request.get_json()
    if not isinstance(value, dict):
        raise WorkbenchError('Send a JSON object for this request.')
    return value


def attachment(blob, name, media):
    return send_file(BytesIO(blob), mimetype=media, as_attachment=True, download_name=name, max_age=0)


def public_operation(result):
    entry = {**result}
    entry['row_total'] = len(entry['data_rows'])
    board = result['board']
    key = result['id']
    for artifact in entry.get('artifacts', []):
        artifact['url'] = f'/api/boards/{board}/results/{key}/files/{artifact["name"]}'
    entry['csv_url'] = f'/api/boards/{board}/results/{key}/table.csv'
    entry['is_image_view'] = entry['kind'] in operations.VIEW_PRODUCTS
    if entry['is_image_view']:
        name = operations.VIEW_PRODUCTS[entry['kind']]
        entry['view_url'] = f'/api/boards/{board}/results/{key}/files/{name}'
    return entry


def public_photo(record):
    info = {**record}
    root = f'/api/boards/{record["board"]}/photos/{record["id"]}'
    info['url'] = f'{root}/image.png'
    info['preview_url'] = f'{root}/preview.png'
    info['original_url'] = f'{root}/original'
    return info


def create_app(data_path=None):
    app = Flask(__name__, static_folder=None)
    app.config['MAX_CONTENT_LENGTH'] = max(reporting.MAX_ARCHIVE, MAX_UPLOAD * 5) + 1024 * 1024
    app.json.ensure_ascii = False
    repo = Repository(data_path or os.environ.get('TESSERA_DATA', BASE / '.tessera-data'))
    app.extensions['tessera'] = repo
    gate = BoundedSemaphore(value=2)

    def heavy(function):
        @wraps(function)
        def limited(*args, **kwargs):
            if not gate.acquire(blocking=False):
                return jsonify(error='Two image jobs are already running. Please retry when one finishes.'), 429
            try:
                return function(*args, **kwargs)
            finally:
                gate.release()
        return limited

    @app.after_request
    def security_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        return response

    @app.errorhandler(WorkbenchError)
    def validation_error(error):
        return jsonify(error=str(error)), 422

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith('/api/') or request.path == '/health':
            return jsonify(error=error.description), error.code
        return error

    @app.get('/')
    def home():
        return send_from_directory(BASE / 'web', 'index.html', max_age=0)

    @app.get('/web/<path:name>')
    def web_files(name):
        return send_from_directory(BASE / 'web', name, max_age=0)

    @app.get('/health')
    def health():
        with repo.connection() as connection:
            connection.execute('SELECT count(*) FROM boards').fetchone()
        return jsonify(ok=True, product='Tessera Desk', version=VERSION)

    @app.get('/api/tools')
    def tools():
        groups = {group: [{'id': tool, 'label': item[0]} for tool, item in items.items()] for group, items in AREAS.items()}
        return jsonify(groups=groups, mark_categories=survey.CATEGORIES, mark_states=survey.STATES, priorities=survey.PRIORITIES)

    @app.get('/api/boards')
    def list_boards():
        return jsonify(boards=repo.list_boards())

    @app.post('/api/boards')
    def create_board():
        body = payload()
        return jsonify(board=repo.create_board(body.get('title'), body.get('notes', ''))), 201

    @app.post('/api/demo')
    @heavy
    def create_demo():
        source = BASE / 'examples'
        demo = json.loads((source / 'demo.json').read_text(encoding='utf-8'))
        board = repo.create_board(demo['title'], demo['notes'])
        inputs = [((source / item['file']).read_bytes(), item['title'], item['file'], 'synthetic demo') for item in demo['photos']]
        photos = repo.add_photos(board['id'], inputs)
        aliases = {alias['key']: item['id'] for alias, item in zip(demo['photos'], photos)}
        for mark in demo.get('marks', []):
            survey.register_mark(repo, board['id'], {**mark, 'photo': aliases[mark['photo']]})
        return jsonify(board=board, photos=[public_photo(item) for item in photos], demo=aliases), 201

    @app.get('/api/boards/<board>')
    def board_data(board):
        data = repo.get_board(board)
        photos = [public_photo(record) for record in repo.list_photos(board)]
        output = repo.list_operations(board)
        return jsonify(board=data, photos=photos, results=output, cuts=repo.list_cuts(board), marks=repo.list_observations(board))

    @app.patch('/api/boards/<board>')
    def rename_board(board):
        current = repo.get_board(board)
        update = payload()
        data = repo.update_board(board, update.get('title', current['title']), update.get('notes', current['notes']))
        return jsonify(board=data)

    @app.post('/api/boards/<board>/photos')
    @heavy
    def upload_photo(board):
        assets = request.files.getlist('photos')
        if not 1 <= len(assets) <= 5:
            raise WorkbenchError('Select one to five photo files at a time.')
        custom = request.form.get('title')
        prepared = [(asset.stream.read(MAX_UPLOAD + 1), custom if len(assets) == 1 else None, asset.filename, 'uploaded') for asset in assets]
        result = [public_photo(record) for record in repo.add_photos(board, prepared)]
        return jsonify(photos=result), 201

    @app.get('/api/boards/<board>/photos/<photo>/image.png')
    def photo_image(board, photo):
        record = repo.get_photo(board, photo)
        return send_file(repo.blob(record['image_sha']), mimetype='image/png', max_age=120, conditional=True)

    @app.get('/api/boards/<board>/photos/<photo>/preview.png')
    def photo_preview(board, photo):
        data = repo.photo_preview(board, photo)
        response = Response(data, mimetype='image/png')
        response.cache_control.private = True
        response.cache_control.max_age = 120
        return response

    @app.get('/api/boards/<board>/photos/<photo>/original')
    def photo_original(board, photo):
        record = repo.get_photo(board, photo)
        return send_file(repo.blob(record['original_sha']), as_attachment=True, mimetype='application/octet-stream',
                         download_name=source_name(record['filename']), max_age=0)

    @app.post('/api/boards/<board>/results')
    @heavy
    def compute(board):
        body = payload()
        repo.get_board(board)
        kind = body.get('type')
        if not isinstance(kind, str) or kind not in ACTIONS:
            raise WorkbenchError('Choose an available workbench operation.')
        title, runner = ACTIONS[kind]
        custom_title = body.get('title')
        if custom_title:
            title = string(custom_title, 'Analysis label', 100)
        context = operations.OperationContext(repo, board, body)
        try:
            result = runner(context)
        except (KeyError, IndexError, TypeError) as exc:
            logging.getLogger(__name__).info('Unusable %s operation settings: %s', kind, type(exc).__name__)
            raise WorkbenchError('Check that all settings and coordinates are complete.') from exc
        settings = {**context.settings, '_view': body.get('view'), '_photo': body.get('photo')}
        data = repo.save_operation(board, kind, title, context.sources, settings, result.rows, result.details, result.artifacts)
        return jsonify(result=public_operation(data)), 201

    @app.get('/api/boards/<board>/results/<result>')
    def get_result(board, result):
        return jsonify(result=public_operation(repo.get_operation(board, result)))

    @app.get('/api/boards/<board>/results/<result>/files/<name>')
    def result_file(board, result, name):
        path, artifact = repo.artifact(board, result, name)
        media = {'png': 'image/png', 'pdf': 'application/pdf', 'json': 'application/json', 'csv': 'text/csv', 'zip': 'application/zip'}[name.rsplit('.', 1)[-1]]
        download = request.args.get('download') == '1' or media not in {'image/png', 'application/json'}
        return send_file(path, mimetype=media, as_attachment=download, download_name=name, etag=artifact['sha'], max_age=120)

    @app.get('/api/boards/<board>/results/<result>/table.csv')
    def result_csv(board, result):
        item = repo.get_operation(board, result)
        return attachment(reporting.table_csv(item['data_rows']), f'{item["kind"]}.csv', 'text/csv')

    @app.post('/api/boards/<board>/cuts')
    @heavy
    def confirm_cut(board):
        result = survey.cut_confirmation(repo, board, payload())
        return jsonify(**result), 201 if result['created'] else 200

    @app.get('/api/boards/<board>/marks/<mark>')
    def get_mark(board, mark):
        return jsonify(mark=repo.get_observation(board, mark))

    @app.post('/api/boards/<board>/marks')
    def create_mark(board):
        return jsonify(mark=survey.register_mark(repo, board, payload())), 201

    @app.patch('/api/boards/<board>/marks/<mark>')
    def update_mark(board, mark):
        return jsonify(mark=survey.change_mark(repo, board, mark, payload()))

    @app.get('/api/boards/<board>/evidence.zip')
    @heavy
    def package_board(board):
        zipped, details = reporting.make_archive(repo, board, request.args.get('originals', 'yes') != 'no')
        response = attachment(zipped, f'tessera-{board}.zip', 'application/zip')
        response.headers['X-Tessera-Result-Count'] = str(details['analyses'])
        return response

    @app.post('/api/evidence/verify')
    @heavy
    def verify_package():
        uploaded = request.files.get('archive')
        if uploaded is None:
            raise WorkbenchError('Choose a package to verify.')
        rows, diagnostics = reporting.open_evidence_package(uploaded.stream.read(reporting.MAX_ARCHIVE + 1))
        return jsonify(details=diagnostics, rows=rows)

    return app
