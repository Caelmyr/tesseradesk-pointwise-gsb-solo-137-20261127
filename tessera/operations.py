from dataclasses import dataclass, field

import numpy as np

from . import appearance, condition, fabrication, fieldcheck, geometry, layout, pattern, raking, reporting, survey
from .imaging import WorkbenchError, box, color_tuple, encode_frame, integer, number, option, point, string, values


@dataclass
class Result:
    rows: list = field(default_factory=list)
    details: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)


@dataclass
class ImageView:
    frame: object
    source: str
    plane: object = None
    based_on: str = ''
    to_source: np.ndarray | None = None

    def size_mm(self, settings):
        if self.plane:
            return self.plane.mm_x, self.plane.mm_y
        mm = number(settings.get('mm_per_pixel', 1.0), 'Millimeters per pixel', 0.001, 300)
        return mm, mm

    def position_on_source(self, coordinates):
        if self.plane:
            return self.plane.source_at(coordinates)
        if self.to_source is not None:
            return geometry.apply_homography(self.to_source, coordinates)
        return coordinates


VIEW_PRODUCTS = {
    'orthophoto': 'orthophoto.png', 'grey-card': 'calibrated.png', 'registration': 'aligned.png',
    'panel-mosaic': 'panel-mosaic.png', 'outline-mask': 'traced-object.png',
}


class OperationContext:
    def __init__(self, repo, board, payload):
        self.repo = repo
        self.board = board
        self.payload = payload
        self.settings = payload.get('settings', {})
        if not isinstance(self.settings, dict):
            raise WorkbenchError('Supply result settings as an object.')
        self.sources = []
        self.frames = {}

    def photo(self, asset):
        if asset not in self.frames:
            self.frames[asset] = self.repo.photo_frame(self.board, asset)
            self.sources.append(asset)
        return self.frames[asset]

    def saved(self, key, kind=None):
        data = self.repo.get_operation(self.board, key, kind)
        self.sources.extend(data['source_ids'])
        return data

    def base(self):
        asset = self.payload.get('photo')
        selected = self.payload.get('view')
        if selected:
            data = self.saved(selected)
            kind = data['kind']
            if kind not in VIEW_PRODUCTS:
                raise WorkbenchError('Select a result with a reusable photo view.')
            frame = self.repo.artifact_frame(self.board, selected, VIEW_PRODUCTS[kind])
            primary = data['details'].get('primary_photo', data['source_ids'][0])
            parent_data = data['details']
            scale = None
            transformation = None
            if kind == 'orthophoto':
                scale = geometry.plane_from_saved(parent_data['plane'])
            elif kind == 'registration':
                primary = parent_data['comparison_photo']
                transformation = np.asarray(parent_data['matrix'], dtype=float)
            elif kind == 'panel-mosaic':
                transformation = np.asarray(parent_data['to_reference'], dtype=float)
            elif kind == 'outline-mask':
                dx, dy = parent_data['source_bounds'][:2]
                transformation = np.asarray([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=float)
            return ImageView(frame, primary, scale, selected, transformation)
        return ImageView(self.photo(asset), asset)

    def area(self, frame, name='box'):
        limit = [0, 0, frame.width, frame.height]
        return box(self.settings.get(name, limit), frame.shape, 2)

    def pair(self):
        selection = self.settings.get('registration')
        if selection:
            record = self.saved(selection, 'registration')
            primary = record['details']['primary_photo']
            transform = np.asarray(record['details']['matrix'], dtype=float)
            source = record['details']['comparison_photo']
            before = self.photo(primary)
            aligned = self.repo.artifact_frame(self.board, selection, 'aligned.png')
            return before, aligned, primary, source, transform
        view = self.base()
        source = self.settings.get('comparison')
        other = self.photo(source)
        if other.shape != view.frame.shape:
            raise WorkbenchError('Pair images with a saved registration when their canvases differ.')
        return view.frame, other, view.source, source, np.eye(3)

    def grid(self, frame):
        existing = self.settings.get('grid')
        if existing:
            saved = self.saved(existing)
            data = saved['details'].get('grid')
            if not isinstance(data, dict):
                raise WorkbenchError('Choose a saved grid or tile inventory.')
            if self.payload.get('view') != saved.get('settings', {}).get('_view'):
                raise WorkbenchError('Use the same source view that was used to make the grid.')
            if not self.payload.get('view') and self.payload.get('photo') != saved['details'].get('primary_photo'):
                raise WorkbenchError('Use the same photograph that was used to make the grid.')
            return layout.manual_grid(frame, data['vertical'], data['horizontal'])
        return layout.manual_grid(frame, self.settings.get('vertical'), self.settings.get('horizontal'))

    def surface(self):
        record = self.settings.get('surface')
        if record:
            result = self.saved(record, 'raking-survey')
            settings = result['settings']
        else:
            settings = self.settings
        lamps = settings.get('lamps')
        lamp_settings = values(lamps, 'Lamp photos', 3, 8)
        specifications = []
        frames = []
        for item in lamp_settings:
            if not isinstance(item, dict):
                raise WorkbenchError('Provide a photograph, bearing and elevation for every lamp.')
            photo_id = item.get('photo')
            if not photo_id or item.get('missing') is True or item.get('available') is False:
                continue
            frames.append(self.photo(photo_id))
            specifications.append(item)
        if len(specifications) < 3:
            raise WorkbenchError('At least three real photographs from different lamp directions are required.')
        view = frames[0]
        footprint = settings.get('box', [0, 0, view.width, view.height])
        local = box(footprint, view.shape, minimum=5, name='Raking area')
        scale = number(settings.get('mm_per_pixel', 1), 'Millimeters per pixel', 0.001, 300)
        max_error = settings.get('max_error', 0.1)
        surface_options = {}
        for key in ('version', 'surface_version', 'mode', 'surface_mode', 'reconstruction_mode', 'reading_mode',
                    'priority', 'preset', 'strategy', 'fusion', 'profile',
                    'detail', 'variant', 'choice', 'style', 'tradeoff', 'preference', 'edge_mode', 'coverage_mode',
                    'preserve_edges', 'preserve_steep_edges', 'edge_priority', 'steep_edges', 'sharp_edges',
                    'maximize_coverage', 'coverage_priority', 'more_coverage', 'readable', 'smoothing',
                    'integration_tolerance', 'integration_tolerance_mm', 'edge_tolerance', 'edge_tolerance_mm',
                    'height_tolerance', 'height_tolerance_mm', 'consistency_tolerance', 'consistency_tolerance_mm',
                    'allowed_error', 'allowable_error',
                    'slope_tolerance', 'slope_error', 'tolerance'):
            if key in settings:
                surface_options[key] = settings[key]
        surface, rows, details = raking.recover_surface(
            frames, specifications, local, (scale, scale), max_error, **surface_options)
        return surface, rows, details, (scale, scale), frames[0]


def opt_bool(settings, name, default=False):
    value = settings.get(name, default)
    if type(value) is not bool:
        raise WorkbenchError(f'{name.replace("_", " ").capitalize()} must be on or off.')
    return value


def orthophoto_action(ctx):
    frame_id = ctx.payload.get('photo')
    source = ctx.photo(frame_id)
    settings = ctx.settings
    controls = values(settings.get('controls', []), 'Check marks', 0, 12)
    if any(not isinstance(item, dict) or set(item) != {'source', 'mm'} for item in controls):
        raise WorkbenchError('Each check mark needs a source point and an in-plane millimeter point.')
    plane = geometry.build_plane(source, settings.get('corners'), settings.get('width_mm'), settings.get('height_mm'),
                                 settings.get('density', 2.0), controls)
    new_frame = geometry.orthophoto(source, plane)
    if new_frame.valid.sum() < 25:
        raise WorkbenchError('The resulting plane has too little opaque image evidence.')
    projected = plane.source_at(plane.plane_points)
    rows = []
    for index, (raw, estimated, xy) in enumerate(zip(plane.source_points, projected, plane.plane_points), 1):
        rows.append({'mark': index, 'observed_source': raw.tolist(), 'projected_source': np.round(estimated, 3).tolist(),
                     'plane_xy': np.round(xy, 3).tolist(), 'error_px': round(float(np.linalg.norm(estimated - raw)), 4)})
    details = {'plane': plane.metadata(), 'valid_pixels': int(new_frame.valid.sum()), 'support': round(float(new_frame.valid.mean()), 5), 'primary_photo': frame_id}
    return Result(rows, details, {'orthophoto.png': encode_frame(new_frame), 'perspective-marks.png': geometry.rectification_preview(source, plane)})


def measure_action(ctx):
    settings = ctx.settings
    view = ctx.base()
    is_closed = opt_bool(settings, 'closed')
    points_value = settings.get('points')
    rows, details, overlay = geometry.measure_path(view.frame, points_value, plane=view.plane, millimeter_per_pixel=settings.get('mm_per_pixel', 1), closed=is_closed)
    if view.to_source is not None:
        for row in rows:
            mapped = view.position_on_source(np.array([row['x'], row['y']]))
            row['source_x'], row['source_y'] = np.round(mapped, 3).tolist()
    details.update({'primary_photo': view.source, 'working_view': view.based_on, 'dimensions_mm_per_pixel': list(view.size_mm(settings))})
    return Result(rows, details, {'measurement.png': overlay})


def calibration_action(ctx):
    view = ctx.base()
    setts = ctx.settings
    rows, details, overlay = geometry.reference_distance(view.frame, setts.get('first'), setts.get('second'), setts.get('length_mm'))
    return Result(rows, {**details, 'primary_photo': view.source}, {'scale-marks.png': overlay})


def registration_action(ctx):
    base_id = ctx.payload.get('photo')
    first = ctx.photo(base_id)
    other_id = ctx.settings.get('comparison')
    second = ctx.photo(other_id)
    if base_id == other_id:
        raise WorkbenchError('Choose two different source photos for registration.')
    options = ctx.settings
    aligned, overlap, rows, details = geometry.registration(first, second, options.get('points_first'), options.get('points_second'), options.get('method', 'perspective'))
    artifacts = geometry.compare_registered(first, aligned, overlap, options.get('split', 0.5), options.get('checker', 28), options.get('opacity', 0.5))
    details.update({'primary_photo': base_id, 'comparison_photo': other_id})
    return Result(rows, details, artifacts)


def registered_probe_action(ctx):
    saved = ctx.saved(ctx.settings.get('registration'), 'registration')
    first_id = saved['details']['primary_photo']
    second_id = saved['details']['comparison_photo']
    first = ctx.photo(first_id)
    second = ctx.photo(second_id)
    transform = np.asarray(saved['details']['matrix'], dtype=float)
    xy = ctx.settings.get('point')
    row = geometry.registration_probe(first, second, transform, xy)
    _, primary = condition.inspect_point(first, xy, 0)
    artifacts = {'first-probe.png': primary}
    if row['overlap']:
        _, compared = condition.inspect_point(second, row['compare_xy'], 0)
        artifacts['comparison-probe.png'] = compared
    return Result([row], {'registration': saved['id'], 'primary_photo': first_id, 'comparison_photo': second_id}, artifacts)


def montage_action(ctx):
    saved = ctx.saved(ctx.settings.get('registration'), 'registration')
    base = saved['details']['primary_photo']
    compared = saved['details']['comparison_photo']
    original = ctx.photo(base)
    other = ctx.photo(compared)
    matrix = np.asarray(saved['details']['matrix'])
    settings = ctx.settings
    rows, details, output = pattern.mosaic_pair(original, other, matrix, settings.get('method', 'vertical seam'), settings.get('seam', .5), settings.get('feather', 24))
    details.update({'registration': saved['id'], 'primary_photo': base, 'comparison_photo': compared})
    return Result(rows, details, output)


def grey_card_action(ctx):
    view = ctx.base()
    rows, details, artifacts = appearance.profile_image(view.frame, ctx.settings.get('card'), ctx.settings.get('target', 155))
    details['primary_photo'] = view.source
    return Result(rows, details, artifacts)


def swatches_action(ctx):
    view = ctx.base()
    swatches = appearance.take_swatches(view.frame, ctx.settings.get('swatches'))
    rows = [sample.row() for sample in swatches]
    return Result(rows, {'regions': len(swatches), 'primary_photo': view.source}, {
        'swatch-board.png': appearance.swatch_board(swatches), 'sample-boxes.png': appearance.annotate_swatches(view.frame, swatches),
    })


def match_action(ctx):
    view = ctx.base()
    data = ctx.settings
    rows, summary, output = appearance.compare_materials(view.frame, data.get('swatches'), data.get('materials'), data.get('tolerance', 8))
    summary['primary_photo'] = view.source
    return Result(rows, summary, output)


def palette_action(ctx):
    view = ctx.base()
    area = ctx.area(view.frame)
    data = ctx.settings
    swatches = appearance.extract_palette(view.frame, area, data.get('colors', 6), data.get('min_fraction', 0.04))
    rows, details, map_image = appearance.palette_map(view.frame, area, swatches, data.get('tolerance', 14))
    details['primary_photo'] = view.source
    return Result(rows, details, {'discovered-colours.png': appearance.swatch_board(swatches, 'Observed colour families'), 'palette-classification.png': map_image})


def colour_delta_action(ctx):
    base, aligned, first_id, second_id, transform = ctx.pair()
    rows, details, output = appearance.compare_colour_photos(base, aligned, ctx.area(base), ctx.settings.get('difference', 3.5))
    details.update({'primary_photo': first_id, 'comparison_photo': second_id, 'to_comparison': transform.tolist()})
    return Result(rows, details, output)


def cleaning_action(ctx):
    base, aligned, first_id, second_id, transform = ctx.pair()
    settings = ctx.settings
    rows, details, output = appearance.compare_cleaning(base, aligned, settings.get('areas'), settings.get('control'),
                                                        settings.get('max_control_change', 5), settings.get('min_lightening', 3))
    details.update({'primary_photo': first_id, 'comparison_photo': second_id, 'registration': settings.get('registration')})
    return Result(rows, details, output)


def colour_hotspots_action(ctx):
    base, aligned, first_id, second_id, transform = ctx.pair()
    settings = ctx.settings
    rows, details, output = appearance.colour_hotspots(base, aligned, ctx.area(base), settings.get('difference', 8), settings.get('minimum_area', 14))
    details.update({'primary_photo': first_id, 'comparison_photo': second_id, 'to_comparison': transform.tolist()})
    return Result(rows, details, {'visible-patches.png': output})


def grid_action(ctx):
    view = ctx.base()
    frame = view.frame
    options = ctx.settings
    strategy = option(options.get('mode', 'automatic'), ('automatic', 'manual'), 'Grid mode')
    output = {}
    if strategy == 'automatic':
        area = ctx.area(frame)
        grid, table, chart = layout.infer_grid(frame, area, options.get('min_pitch', 18), options.get('max_pitch', 68),
                                              options.get('tone', 'dark'), options.get('min_support', 0.65))
        output['grout-response.png'] = chart
    else:
        grid = layout.manual_grid(frame, options.get('vertical'), options.get('horizontal'))
        table = [{'axis': axis, 'position_px': position} for axis, lines in (('vertical', grid.vertical), ('horizontal', grid.horizontal)) for position in lines]
    output = {'tile-guides.png': layout.draw_grid(frame, grid), **output}
    return Result(table, {'grid': grid.metadata(), 'primary_photo': view.source}, output)


def inventory_action(ctx):
    view = ctx.base()
    options = ctx.settings
    grid = ctx.grid(view.frame)
    sx, sy = view.size_mm(options)
    palette_data = options.get('materials')
    rows, details, guides = layout.inventory_cells(view.frame, grid, options.get('edge_inset', 0.14), options.get('min_support', 0.65),
                                                   palette_data, options.get('tolerance', 8), sx, sy)
    if palette_data:
        details['material_counts'] = layout.material_grid(rows, appearance.read_material_palette(palette_data))
    details['primary_photo'] = view.source
    return Result(rows, details, {'tile-inventory.png': guides,
                                  'colour-layout.png': layout.grid_completion_sheet(rows, len(grid.vertical) - 1, len(grid.horizontal) - 1, 'Tile-by-tile reference')})


def tile_probe_action(ctx):
    result = ctx.saved(ctx.settings.get('inventory'), 'tile-inventory')
    view = ctx.base()
    if view.source != result['details']['primary_photo'] or view.based_on != (result['settings'].get('_view') or ''):
        raise WorkbenchError('Choose the photo view used for this tile inventory.')
    selected = point(ctx.settings.get('point'), 'Tile location', view.frame.shape)
    tile = layout.nearest_tile(result['data_rows'], selected)
    if tile is None:
        raise WorkbenchError('The probe is outside the tile grid.')
    position = view.position_on_source(selected)
    row, view_artifact = condition.inspect_point(view.frame, selected.tolist(), ctx.settings.get('radius', 3), position)
    row.update({'tile': tile['id'], 'material': tile.get('material'), 'evidence': tile['evidence'], 'status': tile['status']})
    return Result([row], {'inventory': result['id'], 'tile_record': tile}, {'tile-probe.png': view_artifact})


def grout_matrix_action(ctx):
    view = ctx.base()
    grid = ctx.grid(view.frame)
    data = ctx.settings
    colour = color_tuple(data.get('expected', [66, 67, 62]))
    rows, details, product = layout.classify_fill_evidence(view.frame, grid, data.get('half_width', 3), colour, data.get('tolerance', 10), data.get('min_support', 0.64))
    details.update({'primary_photo': view.source, 'grid': grid.metadata()})
    return Result(rows, details, {'grout-segments.png': product})


def grout_transect_action(ctx):
    view = ctx.base()
    params = ctx.settings
    rows, details, preview = condition.grout_transects(view.frame, params.get('points'), view.size_mm(params), params.get('step', 3), params.get('reach', 11),
                                                       params.get('tone', 'dark'), params.get('contrast', 12), params.get('min_width', 2))
    for row in rows:
        row['source_center'] = np.round(view.position_on_source(np.array(row['center'])), 3).tolist()
    chart = condition.section_chart(rows, 'width_mm', 'mm', details['required_width_mm'], 'Grout width along the marked line')
    details.update({'primary_photo': view.source, 'working_view': view.based_on})
    return Result(rows, details, {'grout-cross-sections.png': preview, 'width-chart.png': chart})


def crack_action(ctx):
    view = ctx.base()
    settings = ctx.settings
    mask = None
    if settings.get('grid') or settings.get('vertical'):
        grid = ctx.grid(view.frame)
        mask = layout.map_grout_mask(view.frame, grid, settings.get('exclude_grout_px', 7))
    region = ctx.area(view.frame)
    rows, details, output = condition.crack_map(view.frame, region.plain(), view.size_mm(settings), settings.get('radius', 4),
                                                settings.get('contrast', 21), settings.get('minimum_area', 12), settings.get('max_width', 6), mask)
    details['primary_photo'] = view.source
    return Result(rows, details, output)


def stain_action(ctx):
    view = ctx.base()
    data = ctx.settings
    rows, details, output = condition.stain_map(view.frame, ctx.area(view.frame).plain(), view.size_mm(data), data.get('radius', 11),
                                                data.get('contrast', 9), data.get('chroma_limit', 25), data.get('minimum_area', 35), data.get('tone', 'pale'))
    details['primary_photo'] = view.source
    return Result(rows, details, output)


def polygon_action(ctx):
    view = ctx.base()
    details, image = condition.study_polygon(view.frame, ctx.settings.get('points'), view.size_mm(ctx.settings))
    details['primary_photo'] = view.source
    return Result([details.copy()], details, {'condition-outline.png': image})


def probe_action(ctx):
    view = ctx.base()
    xy = point(ctx.settings.get('point'), 'Photo probe', view.frame.shape)
    row, image = condition.inspect_point(view.frame, xy.tolist(), ctx.settings.get('radius', 3), view.position_on_source(xy))
    return Result([row], {'primary_photo': view.source}, {'point-probe.png': image})


def _selected_donor(ctx):
    item = ctx.saved(ctx.settings.get('donor'), 'stock-trace')
    stock = fabrication.donor_from_metadata(item['details']['donor'])
    frame = ctx.photo(stock.photograph)
    return item, stock, frame


def template_action(ctx):
    view = ctx.base()
    settings = ctx.settings
    template, rows, details, trace = fabrication.template_fabrication(view.frame, settings.get('name', 'Replacement piece'), settings.get('points'),
                                                                       view.size_mm(settings), settings.get('allowance', 0.5), view.source)
    for row, mapped in zip(rows, view.position_on_source(template.points_px)):
        row['source_x'], row['source_y'] = np.round(mapped, 3).tolist()
    details.update({'primary_photo': view.source, 'template': template.metadata(), 'working_view': view.based_on})
    return Result(rows, details, {'template-trace.png': trace})


def donor_action(ctx):
    asset = ctx.payload.get('photo')
    frame = ctx.photo(asset)
    settings = ctx.settings
    donor, details, preview = fabrication.make_donor(frame, settings.get('name', 'Donor panel'), settings.get('points'), settings.get('exclude', []),
                                                      settings.get('mm_per_pixel', 1), asset)
    return Result([details], {'donor': donor.metadata(), 'primary_photo': asset, 'stock_supported_px': details['supported_pixels']}, {'usable-donor.png': preview})


def stock_fit_action(ctx):
    item, donor, frame = _selected_donor(ctx)
    saved = ctx.saved(ctx.settings.get('template'), 'template-trace')
    template = fabrication.template_from_metadata(saved['details']['template'])
    previous = [cut['placement'] for cut in ctx.repo.list_cuts(ctx.board, item['id'])]
    settings = ctx.settings
    rows, details, preview = fabrication.fitting_candidates(frame, template, donor, previous, settings.get('angles', [0, 90, 180, 270]), settings.get('resolution', 1.5))
    details.update({'donor': item['id'], 'template': saved['id'], 'primary_photo': donor.photograph})
    return Result(rows, details, {'stock-placement.png': preview})


def remainder_action(ctx):
    item, donor, frame = _selected_donor(ctx)
    issued_cuts = ctx.repo.list_cuts(ctx.board, item['id'])
    details, files = fabrication.stock_remainder(frame, donor, [item['placement'] for item in issued_cuts], ctx.settings.get('resolution', 1.5))
    details.update({'donor': item['id'], 'primary_photo': donor.photograph})
    rows = [{'ticket': cut['id'], 'name': cut['name'], 'issued_at': cut['issued_at'], 'footprint_mm': cut['placement']['donor_vertices_mm']} for cut in issued_cuts]
    return Result(rows, details, files)


def print_action(ctx):
    item = ctx.saved(ctx.settings.get('template'), 'template-trace')
    template = fabrication.template_from_metadata(item['details']['template'])
    settings = ctx.settings
    details, output = fabrication.printable_template(template, settings.get('title', 'Conservation cutting template'), settings.get('paper', 'a4'),
                                                      opt_bool(settings, 'landscape'), settings.get('margin', 12), settings.get('grid_step', 10))
    details.update({'template': item['id'], 'primary_photo': template.photograph})
    return Result([], details, output)


def transparency_action(ctx):
    view = ctx.base()
    if view.based_on:
        raise WorkbenchError('Make a new image cutout from a source photograph.')
    details, output = fabrication.tracing_transparency(view.frame, ctx.settings.get('points'), ctx.settings.get('padding', 8))
    details['primary_photo'] = view.source
    return Result([], details, output)


def pattern_action(ctx):
    view = ctx.base()
    options = ctx.settings
    rows, details, output = pattern.search_repeats(view.frame, options.get('template_box'), ctx.area(view.frame, 'search_box').plain(),
                                                   options.get('rotations', [0, 90, 180, 270]), options.get('scales', [1.0]), options.get('threshold', .66),
                                                   options.get('minimum_evidence', .7), options.get('result_limit', 24))
    details['primary_photo'] = view.source
    return Result(rows, details, output)


def spacing_action(ctx):
    view = ctx.base()
    coordinates = ctx.settings.get('centers')
    previous = ctx.settings.get('repeat_search')
    if previous:
        saved = ctx.saved(previous, 'motif-search')
        if (saved['details'].get('primary_photo') != view.source or (saved['settings'].get('_view') or '') != view.based_on):
            raise WorkbenchError('Use the same source view as the motif search.')
        coordinates = [row['center'] for row in saved['data_rows'][:35]]
    rows, details, output = pattern.repeat_spacing(view.frame, coordinates, view.size_mm(ctx.settings), ctx.settings.get('tolerance', 5))
    return Result(rows, {**details, 'primary_photo': view.source}, {'repeat-directions.png': output})


def raking_action(ctx):
    surface, rows, details, scale, _ = ctx.surface()
    details['mm_per_pixel'] = scale[0]
    return Result(rows, details, raking.surface_figures(surface))


def relief_section_action(ctx):
    surface, _, details, scale, _ = ctx.surface()
    settings = ctx.settings
    straightedge_tolerance = None
    for key in ('straightedge_tolerance_mm', 'straightedge_tolerance', 'gap_tolerance_mm',
                'height_tolerance_mm', 'height_tolerance', 'tolerance_mm', 'tolerance',
                'allowed_error', 'allowable_error'):
        if settings.get(key) is not None:
            straightedge_tolerance = settings.get(key)
            break
    rows, report, chart = raking.gradient_sections(
        surface, settings.get('points'), scale, settings.get('step', 3), straightedge_tolerance)
    report.update({'surface': settings.get('surface'), 'surface_evidence': details['coverage'],
                   'surface_version': details.get('version', surface.version)})
    artifacts = {'gradient-section.png': chart}
    straightedge = raking.straightedge_gap(
        surface, settings.get('points'), scale, straightedge_tolerance,
        source_offset=raking.region_origin(surface.region))
    straightedge_chart = straightedge.pop('chart', None)
    if straightedge_chart is not None:
        artifacts['straightedge-gap.png'] = straightedge_chart
    report['straightedge'] = straightedge
    report['straightedge_status'] = straightedge['status']
    report['max_gap_mm'] = straightedge['max_gap_mm']
    for key in ('gap_mm', 'maximum_gap_mm', 'max_clearance_mm', 'max_gap', 'gap',
                'common_datum', 'measurable', 'clearance_measurable', 'reason', 'reason_code'):
        report[key] = straightedge.get(key)
    report['straightedge_gap_mm'] = straightedge['max_gap_mm']
    return Result(rows, report, artifacts)


def straightedge_action(ctx):
    settings = ctx.settings
    points_value = settings.get('points', settings.get('section_points', settings.get('line')))
    profile_ref = None
    for key in ('profile', 'relief_profile', 'profile_result', 'section', 'section_result', 'relief_result'):
        if settings.get(key):
            profile_ref = settings.get(key)
            break
    if profile_ref and (points_value is None or not settings.get('surface')):
        record = ctx.saved(profile_ref)
        saved_settings = record.get('settings', {})
        if points_value is None:
            points_value = saved_settings.get('points', saved_settings.get('section_points'))
        if not settings.get('surface') and saved_settings.get('surface'):
            settings['surface'] = saved_settings['surface']
    surface, _, details, scale, _ = ctx.surface()
    tolerance = None
    for key in ('tolerance_mm', 'straightedge_tolerance_mm', 'gap_tolerance_mm',
                'height_tolerance_mm', 'height_tolerance', 'tolerance',
                'allowed_error', 'allowable_error'):
        if settings.get(key) is not None:
            tolerance = settings.get(key)
            break
    report = raking.straightedge_gap(
        surface, points_value, scale, tolerance, source_offset=raking.region_origin(surface.region))
    chart = report.pop('chart', None)
    rows = [{'check': 'straightedge', **{key: value for key, value in report.items()
                                         if key not in ('foot_source_xy', 'max_gap_xy', 'blocking_xy')}}]
    report.update({'surface': settings.get('surface'), 'surface_version': details.get('version', surface.version),
                   'surface_evidence': details['coverage'],
                   'straightedge_gap_mm': report.get('max_gap_mm')})
    artifacts = {'straightedge-gap.png': chart} if chart is not None else {}
    return Result(rows, report, artifacts)


def relight_action(ctx):
    surface, _, _, _, _ = ctx.surface()
    detail, model = raking.relight(surface, ctx.settings.get('azimuth', 35), ctx.settings.get('elevation', 30), ctx.settings.get('strength', 1))
    return Result([], detail, {'relit-surface.png': model})


def slope_regions_action(ctx):
    surface, _, _, scale, frame = ctx.surface()
    rows, details, output = raking.slope_regions(frame, surface, ctx.settings.get('angle', 14), ctx.settings.get('minimum_area', 12), scale)
    return Result(rows, details, {'steep-surface.png': output})


def capture_action(ctx):
    view = ctx.base()
    s = ctx.settings
    rows, details, image = fieldcheck.capture_focus(view.frame, ctx.area(view.frame).plain(), s.get('columns', 7), s.get('rows', 5),
                                                    s.get('min_focus', 7), s.get('min_evidence', .7), s.get('max_clipping', .1))
    details['primary_photo'] = view.source
    return Result(rows, details, image)


def glare_action(ctx):
    view = ctx.base()
    s = ctx.settings
    rows, details, image = fieldcheck.glare_search(view.frame, ctx.area(view.frame).plain(), s.get('luma', 222), s.get('chroma', 13),
                                                   s.get('minimum_area', 10), s.get('contrast', 8))
    details['primary_photo'] = view.source
    return Result(rows, details, {'glare-patches.png': image})


def ruler_action(ctx):
    view = ctx.base()
    s = ctx.settings
    rows, details, art = fieldcheck.ruler_quality(view.frame, s.get('points'), s.get('tone', 'dark'), s.get('min_spacing', 9),
                                                  s.get('contrast', 19), s.get('spacing_mm', 10))
    details['primary_photo'] = view.source
    return Result(rows, details, art)


def patch_compare_action(ctx):
    view = ctx.base()
    rows, details, art = fieldcheck.inspect_samples(view.frame, ctx.settings.get('samples'), ctx.settings.get('tolerance', 6))
    details['primary_photo'] = view.source
    return Result(rows, details, {'reference-patches.png': art})


def mark_register_action(ctx):
    asset = ctx.payload.get('photo')
    frame = ctx.photo(asset)
    markers = ctx.repo.list_observations(ctx.board, asset)
    s = ctx.settings
    mm = number(s.get('mm_per_pixel', 1), 'Millimeters per pixel', 0.001, 300)
    rows, details, overview = survey.condition_register(frame, markers, (mm, mm), s.get('states', list(survey.STATES)), s.get('categories', list(survey.CATEGORIES)))
    details['primary_photo'] = asset
    return Result(rows, details, {'condition-register.png': overview})


def condition_report_action(ctx):
    asset = ctx.payload.get('photo')
    frame = ctx.photo(asset)
    photo = ctx.repo.get_photo(ctx.board, asset)
    markers = ctx.repo.list_observations(ctx.board, asset)
    s = ctx.settings
    if opt_bool(s, 'open_only'):
        markers = [item for item in markers if item['status'] != 'closed']
    rows, details, output = survey.report_condition(frame, markers, s.get('title', 'Condition survey'), s.get('notes', ''), photo['title'], s.get('max_marks', 60))
    details['primary_photo'] = asset
    return Result(rows, details, output)


def contact_action(ctx):
    candidates = ctx.repo.list_photos(ctx.board)
    requested = ctx.settings.get('photos')
    if requested:
        selection = set(values(requested, 'Contact sheet photos', 1, 72))
        candidates = [item for item in candidates if item['id'] in selection]
    ctx.sources.extend(item['id'] for item in candidates)
    rows, details, output = reporting.photo_contact_sheet(ctx.repo, ctx.board, candidates, ctx.settings.get('title', 'Site photo contact sheet'))
    return Result(rows, details, output)


def audit_action(ctx):
    rows, details = reporting.audit_sources(ctx.repo, ctx.board)
    return Result(rows, details, {'source-receipt.json': reporting.json_bytes({'details': details, 'files': rows})})


def ruler_consensus_action(ctx):
    from . import metrology
    view = ctx.base()
    s = ctx.settings
    rows, details, image = metrology.combine_rulers(view.frame, s.get('rulers'), s.get('model', 'uniform'), s.get('evidence', .8), s.get('allowed_error', .05))
    details['primary_photo'] = view.source
    return Result(rows, details, {'ruler-agreement.png': image})


def line_acceptance_action(ctx):
    from . import metrology
    view = ctx.base()
    s = ctx.settings
    scale = view.size_mm(s)
    if s.get('ruler_result'):
        saved = ctx.saved(s['ruler_result'], 'ruler-consensus')
        if saved['details']['primary_photo'] != view.source or (saved['settings'].get('_view') or '') != view.based_on:
            raise WorkbenchError('Check the dimension in the same view used to combine the rulers.')
        scale = saved['details']['dimension_mm_per_px']
    rows, details, image = metrology.verify_line_dimensions(view.frame, s.get('points'), scale, s.get('expected_mm'), s.get('tolerance_mm'))
    for row in rows:
        row['source_start'] = np.round(view.position_on_source(np.array(row['start'])), 3).tolist()
        row['source_finish'] = np.round(view.position_on_source(np.array(row['finish'])), 3).tolist()
    return Result(rows, {**details, 'primary_photo': view.source}, {'dimension-check.png': image})


def edge_span_action(ctx):
    from . import metrology
    view = ctx.base()
    s = ctx.settings
    rows, details, image = metrology.edge_span(view.frame, s.get('points'), view.size_mm(s), s.get('threshold', 7))
    return Result(rows, {**details, 'primary_photo': view.source}, {'edge-observations.png': image})


def strip_fit_action(ctx):
    from . import grout_tools
    view = ctx.base()
    s = ctx.settings
    rows, details, art = grout_tools.evaluate_clearance(view.frame, s.get('points'), view.size_mm(s), s)
    details.update({'primary_photo': view.source, 'view': view.based_on})
    for row in rows:
        row['source_footprint'] = np.round(view.position_on_source(np.asarray(row['strip_footprint'])), 3).tolist()
    return Result(rows, details, art)


def strip_plan_action(ctx):
    from . import grout_tools
    s = ctx.settings
    fit = ctx.saved(s.get('fit'), 'grout-strip-fit')
    view = ctx.base()
    if view.source != fit['details']['primary_photo'] or view.based_on != fit['details']['view']:
        raise WorkbenchError('Use the photograph view from the strip dry fit.')
    rows, details, overlay = grout_tools.stripe_repair_plan(view.frame, fit, s.get('maximum_length', 80), s.get('end_allowance', 2))
    for row in rows:
        row['start_original_xy'] = np.round(view.position_on_source(np.asarray(row['start_source_xy'])), 3).tolist()
        row['end_original_xy'] = np.round(view.position_on_source(np.asarray(row['end_source_xy'])), 3).tolist()
    return Result(rows, {**details, 'primary_photo': view.source}, {'strip-cutting-list.png': overlay})


def grout_colour_action(ctx):
    from . import grout_tools
    s = ctx.settings
    view = ctx.base()
    rows, details, image = grout_tools.grout_colour_profile(view.frame, s.get('points'), view.size_mm(s), s.get('reach', 6), s.get('step', 2),
                                                           s.get('expected', [75, 71, 61]))
    return Result(rows, {**details, 'primary_photo': view.source}, {'mortar-band.png': image})


def trace_change_action(ctx):
    from . import change
    first, aligned, left, right, matrix = ctx.pair()
    original = ctx.photo(right)
    s = ctx.settings
    nominal = number(s.get('mm_per_pixel', 1), 'Millimeters per pixel', .01, 500)
    rows, details, art = change.compare_traces(first, aligned, original, s.get('before'), s.get('after'), matrix, (nominal, nominal))
    return Result(rows, {**details, 'primary_photo': left, 'comparison_photo': right}, art)


def change_witness_action(ctx):
    from . import change
    first, aligned, left, right, matrix = ctx.pair()
    rows, details, art = change.witness_survey(first, aligned, matrix, ctx.settings.get('witnesses'), ctx.settings.get('threshold', 8))
    return Result(rows, {**details, 'primary_photo': left, 'comparison_photo': right}, {'recheck-witnesses.png': art})


def registration_sampling_action(ctx):
    from . import change
    first, _, left, right, matrix = ctx.pair()
    original = ctx.photo(right)
    s = ctx.settings
    rows, details, art = change.sampling_budget(first, original, matrix, ctx.area(first).plain(), s.get('minimum', .5), s.get('maximum', 2), s.get('minimum_area', 12))
    return Result(rows, {**details, 'primary_photo': left, 'comparison_photo': right}, art)


def connected_evidence_action(ctx):
    from . import change
    first, aligned, left, right, matrix = ctx.pair()
    rows, details, art = change.connection_evidence(first, aligned, matrix, ctx.settings.get('points'), ctx.settings.get('step', 5))
    return Result(rows, {**details, 'primary_photo': left, 'comparison_photo': right}, {'matched-evidence-line.png': art})


def texture_direction_action(ctx):
    from . import texture
    view = ctx.base()
    s = ctx.settings
    rows, details, art = texture.texture_regions(view.frame, s.get('boxes'), s.get('smoothing', 1.2), s.get('coherence', .18))
    return Result(rows, {**details, 'primary_photo': view.source}, {'glaze-direction.png': art})


def surface_texture_action(ctx):
    from . import texture
    view = ctx.base()
    s = ctx.settings
    rows, details, art = texture.surface_texture_map(view.frame, ctx.area(view.frame).plain(), s.get('threshold', 6), s.get('smoothing', 1.2),
                                                     s.get('window', 9), s.get('minimum_area', 13))
    return Result(rows, {**details, 'primary_photo': view.source}, art)


def texture_frequency_action(ctx):
    from . import texture
    view = ctx.base()
    s = ctx.settings
    scale = float(np.sqrt(np.prod(view.size_mm(s))))
    rows, details, art = texture.texture_frequency(view.frame, ctx.area(view.frame).plain(), s.get('period', [4, 60]), s.get('radius', 12), s.get('peaks', 6), scale)
    return Result(rows, {**details, 'primary_photo': view.source}, art)


def glaze_loss_action(ctx):
    from . import texture
    view = ctx.base()
    s = ctx.settings
    rows, details, art = texture.chip_depth(view.frame, s.get('points'), view.size_mm(s), s.get('step', 3), s.get('reach', 18),
                                           s.get('tolerance', 11), s.get('glaze_samples'))
    return Result(rows, {**details, 'primary_photo': view.source}, art)


def _repair_areas(ctx, view):
    areas = ctx.settings.get('areas')
    selected = ctx.settings.get('zones')
    if selected:
        data = ctx.saved(selected, 'repair-zones')
        if data['details']['primary_photo'] != view.source or view.based_on:
            raise WorkbenchError('Use the original zone photograph to make a repair product.')
        areas = [{'name': row['zone'], 'polygon': row['geometry']} for row in data['details']['zones']]
    return areas


def repair_zones_action(ctx):
    from . import repairs
    view = ctx.base()
    if view.based_on:
        raise WorkbenchError('Mark repair zones on an original photograph to compare with field records.')
    conditions = ctx.repo.list_observations(ctx.board, view.source)
    rows, details, image = repairs.conditions_by_zone(view.frame, ctx.settings.get('areas'), conditions, view.size_mm(ctx.settings), ctx.settings.get('minimum_evidence', .8))
    return Result(rows, {**details, 'primary_photo': view.source}, {'repair-conditions.png': image})


def material_takeoff_action(ctx):
    from . import repairs
    view = ctx.base()
    if view.based_on:
        raise WorkbenchError('Use the original photograph from the repair zones and tile inventory.')
    settings = ctx.settings
    recorded = ctx.saved(settings.get('inventory'), 'tile-inventory')
    if recorded['details']['primary_photo'] != view.source or recorded['settings'].get('_view'):
        raise WorkbenchError('The tile inventory must come from this same source photograph.')
    areas = _repair_areas(ctx, view)
    rows, details, artifacts = repairs.material_takeoff(view.frame, areas, recorded['data_rows'], view.size_mm(settings),
                                                         settings.get('minimum_tile', .34), settings.get('stock_allowance', .08))
    return Result(rows, {**details, 'primary_photo': view.source, 'inventory': recorded['id']}, artifacts)


def zone_proof_action(ctx):
    from . import repairs
    view = ctx.base()
    details = ctx.settings
    rows, report, photos = repairs.photo_zone_proof(view.frame, _repair_areas(ctx, view), view.size_mm(details),
                                                    details.get('minimum_evidence', .8), details.get('padding', 45))
    return Result(rows, {**report, 'primary_photo': view.source}, photos)


def _cut_record(ctx):
    key = ctx.settings.get('cut')
    matches = [cut for cut in ctx.repo.list_cuts(ctx.board) if cut['id'] == key]
    if not matches:
        raise WorkbenchError('Choose a previously issued cut ticket.')
    return matches[0]


def cut_inspect_action(ctx):
    from . import cutcheck
    issued = _cut_record(ctx)
    saved = ctx.saved(issued['template'], 'template-trace')
    template = fabrication.template_from_metadata(saved['details']['template'])
    frame = ctx.photo(ctx.payload.get('photo'))
    s = ctx.settings
    rows, details, artifacts = cutcheck.compare_cut_piece(frame, template, s.get('points'), s.get('photo_witnesses'), s.get('template_witnesses'),
                                                           s.get('mm_per_pixel', 1), s.get('resolution', 2), s.get('max_loss', 1),
                                                           s.get('max_extra', 1), s.get('max_residual', .5))
    details.update({'cut': issued['id'], 'template': saved['id'], 'primary_photo': ctx.payload.get('photo')})
    return Result(rows, details, artifacts)


def cut_ticket_action(ctx):
    from . import cutcheck
    issued = _cut_record(ctx)
    stock = ctx.saved(issued['donor'], 'stock-trace')
    origin = ctx.saved(issued['template'], 'template-trace')
    donor = fabrication.donor_from_metadata(stock['details']['donor'])
    template = fabrication.template_from_metadata(origin['details']['template'])
    frame = ctx.photo(donor.photograph)
    details, artifacts = cutcheck.issue_ticket(frame, donor, template, issued, ctx.settings.get('note', ''))
    details.update({'primary_photo': donor.photograph, 'fit': issued['fit']})
    return Result([], details, artifacts)
