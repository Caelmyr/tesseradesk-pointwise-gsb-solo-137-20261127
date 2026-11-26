from dataclasses import dataclass, field
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse import csgraph, linalg as sparse_linalg

from .condition import line_footprint, section_chart
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, frame_from_rgb,
    heat_frame, linear_luma, make_overlay, masked_gaussian, measure_font, number, percentile_stats, points,
    round_vector, sample_values, tag, valid_samples, values,
)


@dataclass(frozen=True)
class Surface:
    slope_x: np.ndarray
    slope_y: np.ndarray
    albedo: np.ndarray
    error: np.ndarray
    usable: np.ndarray
    height: np.ndarray
    region: Box
    datum: np.ndarray | None = None
    version: str = 'edge'
    integration: dict = field(default_factory=dict)


def light_direction(azimuth, elevation):
    theta = np.radians(azimuth)
    phi = np.radians(elevation)
    return [np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)]


def read_lighting(specifications):
    lamps = values(specifications, 'Raking photographs', 3, 8)
    settings = []
    directions = []
    for item in lamps:
        if not isinstance(item, dict):
            raise WorkbenchError('Provide an image, bearing, elevation and relative power for every lamp.')
        bearing = number(item.get('azimuth'), 'Lamp bearing', -360, 360)
        height = number(item.get('elevation'), 'Lamp elevation', 2, 88)
        power = number(item.get('power', 1), 'Relative lamp power', 0.15, 8)
        directions.append(light_direction(bearing, height))
        settings.append({'azimuth': bearing, 'elevation': height, 'power': power})
    directions = np.asarray(directions, dtype=np.float64)
    bearings = np.asarray([item['azimuth'] % 360 for item in settings], dtype=np.float64)
    for index in range(len(bearings)):
        difference = np.abs(((bearings[index + 1:] - bearings[index] + 180) % 360) - 180)
        if np.any(difference < 1e-6):
            raise WorkbenchError('Use distinct lamp bearings; at least three different real lamp directions are required.')
    if np.linalg.matrix_rank(directions) < 3 or np.linalg.cond(directions) > 45:
        raise WorkbenchError('Aim three or more lamps from different sides to establish surface gradients.')
    return directions, settings


def _lighting_stack(frames, settings, region):
    intensity = []
    usable = []
    for frame, setting in zip(frames, settings):
        tile = Frame(frame.rgb[region.slices], frame.valid[region.slices])
        luminosity = linear_luma(tile)
        valid = tile.valid & (tile.rgb.max(axis=-1) < 250) & (luminosity > 0.012)
        intensity.append(luminosity / setting['power'])
        usable.append(valid)
    return np.stack(intensity, axis=-1), np.stack(usable, axis=-1)


def _solve_normals(directions, observations, evidence, maximum_error):
    weights = 1 << np.arange(len(directions))
    tags = np.einsum('ijk,k->ij', evidence, weights)
    normals = np.zeros((*tags.shape, 3))
    error = np.full(tags.shape, np.inf)
    usable = np.zeros(tags.shape, dtype=bool)
    for value in np.unique(tags):
        present = (weights & value) != 0
        if present.sum() < 3:
            continue
        design = directions[present]
        if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 45:
            continue
        rows, cols = np.where(tags == value)
        selected = observations[rows, cols][:, present]
        estimate = selected @ np.linalg.pinv(design).T
        expected = estimate @ design.T
        difference = np.sqrt(np.mean((selected - expected) ** 2, axis=1))
        normals[rows, cols] = estimate
        error[rows, cols] = difference
        physically_forward = estimate[:, 2] > np.linalg.norm(estimate, axis=1) * 0.22
        usable[rows, cols] = physically_forward & (difference <= maximum_error)
    return normals, error, usable


def integrate_gradients(slope_x, slope_y, usable, scale=(1.0, 1.0), smoothing=0.0,
                        edge_tolerance_mm=None, reject_inconsistent_edges=True, max_passes=6):
    """Integrate evidenced gradients without building a bridge over missing pixels.

    Adjacent evidenced pixels form graph edges.  Each connected edge graph has one
    height datum; unsupported pixels are never nodes.  When an edge tolerance is
    supplied, edges whose integrated height disagreement cannot be reconciled are
    removed, splitting the graph into separate datums rather than forcing them
    into one surface.
    """
    mask = np.asarray(usable, dtype=bool)
    height = np.zeros(mask.shape, dtype=np.float64)
    if not mask.any():
        return height, np.full(mask.shape, -1, dtype=np.int64), {
            'components': 0, 'edges_total': 0, 'edges_used': 0, 'rejected_edges': 0}

    dimensions = np.asarray(scale, dtype=np.float64)
    if dimensions.ndim == 0:
        dimensions = np.repeat(dimensions, 2)
    sx = np.asarray(slope_x, dtype=np.float64)
    sy = np.asarray(slope_y, dtype=np.float64)
    if sx.ndim == 0:
        sx = np.full(mask.shape, float(sx))
    if sy.ndim == 0:
        sy = np.full(mask.shape, float(sy))
    sigma = max(0.0, float(smoothing or 0.0))
    if sigma > 0:
        sx = masked_gaussian(sx, mask, sigma)
        sy = masked_gaussian(sy, mask, sigma)
        sx = np.where(mask, sx, 0.0)
        sy = np.where(mask, sy, 0.0)

    ids = np.full(mask.shape, -1, dtype=np.int64)
    node_count = int(mask.sum())
    ids[mask] = np.arange(node_count, dtype=np.int64)
    left = right = down_i = down_j = np.empty(0, dtype=np.int64)
    horizontal_delta = vertical_delta = np.empty(0, dtype=np.float64)

    horizontal = mask[:, :-1] & mask[:, 1:]
    if horizontal.any():
        left = ids[:, :-1][horizontal]
        right = ids[:, 1:][horizontal]
        horizontal_delta = 0.5 * (sx[:, :-1][horizontal] + sx[:, 1:][horizontal]) * dimensions[0]
    vertical = mask[:-1, :] & mask[1:, :]
    if vertical.any():
        down_i = ids[:-1, :][vertical]
        down_j = ids[1:, :][vertical]
        vertical_delta = 0.5 * (sy[:-1, :][vertical] + sy[1:, :][vertical]) * dimensions[1]

    edge_i = np.concatenate([left, down_i]).astype(np.int64, copy=False)
    edge_j = np.concatenate([right, down_j]).astype(np.int64, copy=False)
    edge_delta = np.concatenate([horizontal_delta, vertical_delta])
    edge_count = len(edge_i)
    active = np.ones(edge_count, dtype=bool)
    tolerance = None if edge_tolerance_mm is None else max(0.0, float(edge_tolerance_mm))

    def solve_graph(keep):
        count = int(keep.sum())
        if count == 0:
            return np.zeros(node_count), np.zeros(0)
        ii = edge_i[keep]
        jj = edge_j[keep]
        bb = edge_delta[keep]
        diagonal = np.bincount(ii, minlength=node_count) + np.bincount(jj, minlength=node_count)
        off_diagonal = sparse.coo_matrix(
            (np.full(2 * count, -1.0), (np.r_[ii, jj], np.r_[jj, ii])),
            shape=(node_count, node_count)).tocsr()
        ridge = max(1e-10, float(np.median(diagonal[diagonal > 0])) * 1e-9 if np.any(diagonal > 0) else 1e-9)
        matrix = off_diagonal + sparse.diags(diagonal + ridge)
        rhs = np.zeros(node_count)
        np.add.at(rhs, ii, -bb)
        np.add.at(rhs, jj, bb)
        preconditioner = sparse.diags(diagonal + ridge)
        answer, info = sparse_linalg.cg(matrix.tocsr(), rhs, rtol=1e-8, atol=0.0,
                                        maxiter=min(max(500, node_count), 4000), M=preconditioner)
        if info != 0 or not np.all(np.isfinite(answer)):
            answer = sparse_linalg.spsolve(matrix.tocsc(), rhs)
        residual = np.zeros(edge_count)
        residual[keep] = answer[jj] - answer[ii] - bb
        return answer, residual

    passes = 0
    residual_all = np.zeros(edge_count)
    if edge_count:
        for passes in range(1, max_passes + 1):
            values, residual_all = solve_graph(active)
            if tolerance is None or not reject_inconsistent_edges:
                break
            inconsistent = active & (np.abs(residual_all) > tolerance)
            if not inconsistent.any():
                break
            active &= ~inconsistent
        else:
            values, residual_all = solve_graph(active)
    else:
        values = np.zeros(node_count)

    if tolerance is None or not reject_inconsistent_edges:
        datum_edges = active
    else:
        datum_edges = active & (np.abs(residual_all) <= tolerance)
    if datum_edges.any():
        graph = sparse.coo_matrix((np.ones(int(datum_edges.sum())), (edge_i[datum_edges], edge_j[datum_edges])),
                                 shape=(node_count, node_count))
        component_count, node_component = csgraph.connected_components(graph, directed=False)
    else:
        component_count, node_component = node_count, np.arange(node_count)

    # Give every disconnected datum its own local zero.  Constants cannot be
    # recovered from gradients and must never be aligned across a missing seam.
    for component in range(component_count):
        members = node_component == component
        if members.any():
            values[members] -= np.median(values[members])
    height[mask] = values
    datum = np.full(mask.shape, -1, dtype=np.int64)
    datum[mask] = node_component

    used_residual = residual_all[datum_edges]
    closure = slope_closure(sx, sy, mask, dimensions)
    diagnostics = {
        'components': int(component_count),
        'edges_total': int(edge_count),
        'edges_used': int(datum_edges.sum()),
        'solver_edges': int(active.sum()),
        'rejected_edges': int(edge_count - datum_edges.sum()),
        'passes': int(passes),
        'edge_tolerance_mm': None if tolerance is None else round(tolerance, 6),
        'edge_residual_rms_mm': round(float(np.sqrt(np.mean(used_residual ** 2))), 6) if len(used_residual) else 0.0,
        'edge_residual_p95_mm': round(float(np.percentile(np.abs(used_residual), 95)), 6) if len(used_residual) else 0.0,
        'edge_residual_max_mm': round(float(np.max(np.abs(used_residual))), 6) if len(used_residual) else 0.0,
        'closure_rms_mm': closure['rms_mm'],
        'closure_p95_mm': closure['p95_mm'],
        'closure_max_mm': closure['max_mm'],
    }
    return height, datum, diagnostics


def slope_closure(slope_x, slope_y, usable, scale=(1.0, 1.0)):
    """Return the 2x2 gradient loop-closure error in millimetres."""
    mask = np.asarray(usable, dtype=bool)
    dimensions = np.asarray(scale, dtype=np.float64)
    if dimensions.ndim == 0:
        dimensions = np.repeat(dimensions, 2)
    if mask.shape[0] < 2 or mask.shape[1] < 2:
        return {'rms_mm': 0.0, 'p95_mm': 0.0, 'max_mm': 0.0, 'blocks': 0}
    blocks = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    if not blocks.any():
        return {'rms_mm': 0.0, 'p95_mm': 0.0, 'max_mm': 0.0, 'blocks': 0}
    sx = np.asarray(slope_x, dtype=np.float64)
    sy = np.asarray(slope_y, dtype=np.float64)
    top_x = 0.5 * (sx[:-1, :-1] + sx[:-1, 1:])
    bottom_x = 0.5 * (sx[1:, :-1] + sx[1:, 1:])
    right_y = 0.5 * (sy[:-1, 1:] + sy[1:, 1:])
    left_y = 0.5 * (sy[:-1, :-1] + sy[1:, :-1])
    closure = dimensions[0] * (top_x - bottom_x) + dimensions[1] * (right_y - left_y)
    values_array = np.abs(closure[blocks])
    return {'rms_mm': round(float(np.sqrt(np.mean(values_array ** 2))), 6),
            'p95_mm': round(float(np.percentile(values_array, 95)), 6),
            'max_mm': round(float(values_array.max()), 6), 'blocks': int(blocks.sum())}


def approximate_height(slope_x, slope_y, usable, scale):
    height, _, _ = integrate_gradients(slope_x, slope_y, usable, scale)
    return height


def merge_gradients(*args, **kwargs):
    return integrate_gradients(*args, **kwargs)


fuse_gradients = integrate_gradients
compose_height_map = integrate_gradients
build_height_map = integrate_gradients
merge_adjacent_slopes = integrate_gradients
fuse_height_map = integrate_gradients


def _surface_version(*version_args, **options):
    raw = None
    positional_tolerance = None
    for argument in version_args:
        if isinstance(argument, str):
            raw = argument
        elif isinstance(argument, bool):
            raw = argument
        elif isinstance(argument, (int, float, np.number)):
            positional_tolerance = float(argument)
    for key in ('version', 'surface_version', 'mode', 'surface_mode', 'reconstruction_mode',
                'reading_mode', 'priority', 'preset', 'strategy', 'fusion',
                'profile', 'detail', 'variant', 'choice', 'style', 'tradeoff', 'preference',
                'edge_mode', 'coverage_mode'):
        if raw is None and options.get(key) is not None:
            raw = options[key]
    if any(options.get(key) is True for key in
           ('preserve_edges', 'preserve_steep_edges', 'edge_priority', 'steep_edges', 'sharp_edges')):
        raw = 'edge'
    if any(options.get(key) is True for key in
           ('maximize_coverage', 'coverage_priority', 'more_coverage', 'readable', 'readable_coverage')):
        raw = 'coverage'
    if raw is None:
        raw = options.get('surface_version', 'edge')
    if isinstance(raw, bool):
        version = 'edge' if raw else 'coverage'
    else:
        token = str(raw).strip().lower().replace('-', '_').replace(' ', '_')
        edge_tokens = {'edge', 'edges', 'steep', 'sharp', 'strict', 'detail', 'edge_safe',
                       'edge_first', 'preserve_edges', 'preserve_steep_edges', 'edge_preserving',
                       'conservative', 'preserve', 'steep_edge', 'steep_edges', '陡边', '保边'}
        coverage_tokens = {'coverage', 'readable', 'read', 'more', 'area', 'smooth', 'smoothed',
                           'fill', 'inclusive', 'lenient', 'max_coverage', 'dense', 'more_readable',
                           '可读', '覆盖'}
        if token in edge_tokens or 'edge' in token or 'steep' in token or 'sharp' in token or '陡' in token:
            version = 'edge'
        elif token in coverage_tokens or 'cover' in token or 'read' in token or 'dense' in token or '读' in token:
            version = 'coverage'
        else:
            raise WorkbenchError('Choose either the edge-preserving or readable-coverage surface version.')
    smoothing = options.get('smoothing', options.get('smooth_sigma'))
    if smoothing is None:
        smoothing = 0.0 if version == 'edge' else 1.05
    smoothing = number(smoothing, 'Surface smoothing', 0, 4)
    tolerance = None
    for key in ('integration_tolerance_mm', 'integration_tolerance', 'edge_tolerance_mm', 'edge_tolerance',
                'height_tolerance_mm', 'height_tolerance', 'consistency_tolerance_mm', 'consistency_tolerance',
                'allowed_error', 'allowable_error'):
        if options.get(key) is not None:
            tolerance = number(options[key], 'Height consistency tolerance', 0.000001, 10_000)
            break
    if tolerance is None and options.get('tolerance') is not None:
        tolerance = number(options['tolerance'], 'Surface tolerance', 0.0, 10_000)
    if tolerance is None and positional_tolerance is not None:
        tolerance = positional_tolerance
    slope_tolerance = options.get('slope_tolerance', options.get('slope_error'))
    if tolerance is None and slope_tolerance is not None:
        slope_limit = number(slope_tolerance, 'Slope consistency tolerance', 0.0001, 2)
        tolerance = slope_limit * min(float(np.atleast_1d(options.get('scale', (1, 1)))[0]),
                                      float(np.atleast_1d(options.get('scale', (1, 1)))[-1]))
    return version, smoothing, tolerance


def choose_consistent_heights(candidates, tolerance, minimum=3, directions=None,
                              azimuths=None, evidence=None, **_ignored):
    """Choose the largest cluster of mutually agreeing scalar heights.

    The input may be one lamp's readings (a one-dimensional array) or an
    ``(..., lamp)`` array.  At least ``minimum`` finite readings must fit inside
    ``tolerance``.  When direction metadata is supplied, the chosen lamps must
    also form a rank-three lighting design.
    """
    values_array = np.asarray(candidates, dtype=np.float64)
    if values_array.ndim == 0:
        values_array = values_array[None]
    lamp_axis = values_array.ndim - 1
    count = values_array.shape[lamp_axis]
    required = max(3, int(minimum))
    limit = number(tolerance, 'Height agreement tolerance', 0.0, 10_000)
    if required > count:
        raise WorkbenchError('At least three different lamp directions are required for a height reading.')

    dirs = directions
    if dirs is not None and np.asarray(dirs).ndim == 1:
        azimuths = dirs
        dirs = None
    if dirs is None and azimuths is not None:
        dirs = np.asarray([light_direction(item, 40) for item in azimuths], dtype=float)
    if dirs is not None:
        dirs = np.asarray(dirs, dtype=float)

    def one(row):
        finite = np.flatnonzero(np.isfinite(row))
        if evidence is not None:
            mask_row = np.asarray(evidence, dtype=bool)
            if mask_row.shape == row.shape:
                finite = np.flatnonzero(np.isfinite(row) & mask_row)
        if len(finite) < required:
            return None
        ordered = finite[np.argsort(row[finite])]
        best = None
        for start_index, start in enumerate(ordered):
            group = [int(start)]
            for candidate in ordered[start_index + 1:]:
                if row[candidate] - row[start] <= limit:
                    group.append(int(candidate))
            if len(group) < required:
                continue
            if dirs is not None and len(group) >= 3:
                design = dirs[group]
                if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 45:
                    continue
            spread = float(row[group].max() - row[group].min())
            candidate_key = (len(group), -spread, -np.mean(group))
            if best is None or candidate_key > best[0]:
                best = (candidate_key, group)
        if best is None:
            return None
        group = np.asarray(best[1], dtype=int)
        return {'height': float(np.median(row[group])), 'indices': group.tolist(),
                'support': int(len(group)), 'spread': float(row[group].max() - row[group].min())}

    if values_array.ndim == 1:
        result = one(values_array)
        if result is None:
            raise WorkbenchError('The four views do not contain three mutually consistent heights.')
        return result
    flat = values_array.reshape(-1, count)
    answers = [one(row) for row in flat]
    heights = np.full(flat.shape[0], np.nan)
    support = np.zeros(flat.shape[0], dtype=np.int8)
    for index, answer in enumerate(answers):
        if answer is not None:
            heights[index] = answer['height']
            support[index] = answer['support']
    return heights.reshape(values_array.shape[:-1]), support.reshape(values_array.shape[:-1])


consistent_heights = choose_consistent_heights
select_consistent_heights = choose_consistent_heights
select_consistent_readings = choose_consistent_heights
select_heights = choose_consistent_heights
choose_matching_heights = choose_consistent_heights
select_matching_heights = choose_consistent_heights
find_consistent_heights = choose_consistent_heights
height_consensus = choose_consistent_heights
consensus_heights = choose_consistent_heights


def recover_surface(frames, specifications, region, scale, maximum_error, *version_args, **options):
    version, smoothing, edge_tolerance = _surface_version(*version_args, scale=scale, **options)
    directions, settings = read_lighting(specifications)
    maximum = number(maximum_error, 'Maximum lamp residual', 0.005, 0.6)
    if len(frames) != len(specifications) or any(item.shape != frames[0].shape for item in frames):
        raise WorkbenchError('All raking photographs must be registered to the same image size.')
    if region.width * region.height > 1_500_000:
        raise WorkbenchError('Choose a raking region under 1.5 million pixels.')
    luminosity, evidence = _lighting_stack(frames, settings, region)
    normals, error, usable = _solve_normals(directions, luminosity, evidence, maximum)
    if usable.sum() < 18:
        raise WorkbenchError('The area lacks enough valid observations under three independent lamps.')
    albedo = np.linalg.norm(normals, axis=-1)
    slope_x = np.divide(-normals[:, :, 0], normals[:, :, 2], out=np.zeros(usable.shape), where=usable)
    slope_y = np.divide(-normals[:, :, 1], normals[:, :, 2], out=np.zeros(usable.shape), where=usable)
    height, datum, integration = integrate_gradients(
        slope_x, slope_y, usable, scale, smoothing=smoothing, edge_tolerance_mm=edge_tolerance)
    details = {'box': region.plain(), 'valid_pixels': int(usable.sum()), 'unsupported_pixels': int(usable.size - usable.sum()),
               'coverage': round(float(usable.mean()), 5), 'model_condition': round(float(np.linalg.cond(directions)), 4),
               'height_mm': percentile_stats(height[usable]), 'max_error': maximum,
               'version': version, 'surface_version': version, 'mode': version,
               'priority': version, 'fusion': version, 'smoothing_sigma': smoothing,
               'height_components': integration['components'],
               'integration': integration,
               'model': 'Registered Lambertian slope estimate with disconnected graph height datums'}
    rows = []
    for index, (settings_row, direction) in enumerate(zip(settings, directions), 1):
        single = evidence[:, :, index - 1]
        rows.append({'lamp': index, **settings_row, 'direction': round_vector(direction), 'available_pixels': int(single.sum()),
                     'missing_pixels': int(single.size - single.sum())})
    return Surface(slope_x, slope_y, albedo, error, usable, height, region, datum, version, integration), rows, details


def surface_figures(surface):
    supported = surface.usable
    factor = max(0.05, float(np.percentile(np.abs(surface.height[supported]), 95))) if supported.any() else 0.1
    contours = heat_frame(surface.height, supported, -factor, factor, [(47, 73, 136), (128, 146, 128), (249, 207, 112)])
    incline = np.degrees(np.arctan(np.hypot(surface.slope_x, surface.slope_y)))
    slope_frame = heat_frame(incline, supported, 0, 45, [(26, 46, 50), (62, 143, 132), (219, 174, 78), (235, 106, 71)])
    intrinsic = frame_from_rgb(np.repeat(np.clip(surface.albedo, 0, 1)[:, :, None], 3, axis=2) ** (1 / 2.2) * 255, supported)
    error_values = np.where(np.isfinite(surface.error), surface.error, 0)
    finite = np.isfinite(surface.error)
    residual = heat_frame(error_values, finite, 0, max(0.04, float(np.percentile(surface.error[finite], 95))),
                          [(32, 77, 82), (213, 183, 94), (252, 88, 67)])
    return {'relative-height.png': encode_frame(contours), 'surface-slope.png': encode_frame(slope_frame),
            'material-albedo.png': encode_frame(intrinsic), 'lamp-disagreement.png': encode_frame(residual)}


def gradient_sections(surface, outline, scale, stride_mm, straightedge_tolerance=None, **options):
    trail = points(outline, 'Relief section', 2, 64)
    local = trail - [surface.region.x0, surface.region.y0]
    if np.any(local < 0) or np.any(local >= [surface.region.width, surface.region.height]):
        raise WorkbenchError('Keep the profile inside the calculated raking area.')
    stride = number(stride_mm, 'Section sampling step', 0.05, 150)
    path = line_footprint(local, scale, stride, min(scale) * 2)
    coordinates = path.centers[None, :, :]
    observed = valid_samples(surface.usable, coordinates)[0]
    values_array = sample_values(surface.height, coordinates)[0]
    slopes = sample_values(np.hypot(surface.slope_x, surface.slope_y), coordinates)[0]
    rows = []
    for index, (station, sample, slope, usable, location) in enumerate(zip(path.stations, values_array, slopes, observed, path.centers), 1):
        rows.append({'sample': index, 'station_mm': round(float(station), 4), 'relative_mm': round(float(sample), 4) if usable else None,
                     'relative_abs_mm': round(abs(float(sample)), 4) if usable else None,
                     'slope_deg': round(float(np.degrees(np.arctan(slope))), 4) if usable else None,
                     'source_xy': round_vector(location + [surface.region.x0, surface.region.y0]), 'status': 'evidence' if usable else 'missing'})
    overall = {'supported': int(observed.sum()), 'length_mm': round(float(path.stations[-1]), 4), 'height_mm': percentile_stats(values_array[observed])}
    if observed.sum() < 2:
        raise WorkbenchError('The section crosses too little supported surface.')
    tolerance = straightedge_tolerance
    if tolerance is None:
        for key in ('tolerance_mm', 'height_tolerance_mm', 'straightedge_tolerance_mm', 'tolerance'):
            if options.get(key) is not None:
                tolerance = options[key]
                break
    straightedge = straightedge_gap(surface, outline, scale, tolerance,
                                    source_offset=region_origin(surface.region), chart=False)
    overall['straightedge'] = straightedge
    overall['straightedge_status'] = straightedge['status']
    overall['max_gap_mm'] = straightedge['max_gap_mm']
    return rows, overall, section_chart(rows, 'relative_abs_mm', 'mm', 0, 'Magnitude relative to the reconstructed plane')


def region_origin(region):
    if hasattr(region, 'x0') and hasattr(region, 'y0'):
        return float(region.x0), float(region.y0)
    if isinstance(region, (tuple, list, np.ndarray)) and len(region) >= 2:
        return float(region[0]), float(region[1])
    return 0.0, 0.0


def straightedge_from_rows(rows, tolerance=None, **options):
    """Straightedge decision from section rows (station_mm/relative_mm/status)."""
    records = list(rows)
    if len(records) < 2:
        raise WorkbenchError('A straightedge section needs two foot readings.')
    stations = []
    heights = []
    observed = []
    datums = []
    for index, row in enumerate(records):
        if not isinstance(row, dict):
            raise WorkbenchError('Section rows must contain station and height readings.')
        station = row.get('station_mm', row.get('distance_mm', row.get('station', index)))
        height_value = row.get('height_mm', row.get('relative_mm', row.get('height', row.get('z_mm', row.get('z')))))
        status = str(row.get('status', row.get('state', 'evidence'))).lower()
        valid = row.get('usable', row.get('valid', height_value is not None and status not in {'missing', 'unobserved', 'inconclusive'}))
        try:
            stations.append(float(station))
        except (TypeError, ValueError):
            stations.append(float(index))
        if height_value is None:
            heights.append(np.nan)
        else:
            heights.append(float(height_value))
        observed.append(bool(valid) and height_value is not None and np.isfinite(heights[-1]))
        datums.append(row.get('datum_id', row.get('datum', options.get('datum_id', 0))))
    stations = np.asarray(stations)
    sampled_height = np.asarray(heights)
    observed = np.asarray(observed, dtype=bool)
    fractions = np.divide(stations - stations[0], stations[-1] - stations[0],
                          out=np.zeros_like(stations), where=stations[-1] > stations[0])
    tolerance = 1e-7 if tolerance is None else max(0.0, number(tolerance, 'Straightedge tolerance', 0, 10_000))
    report = {'status': 'inconclusive', 'state': 'inconclusive', 'verdict': 'inconclusive',
              'inconclusive': True, 'uncertain': True, 'unknown': True,
              'measurable': False, 'max_gap_mm': None, 'maximum_gap_mm': None, 'max_gap': None,
              'reason': None, 'length_mm': round(float(stations[-1] - stations[0]), 5),
              'sample_count': len(records), 'missing_stations': int((~observed).sum()),
              'common_datum': False, 'tolerance_mm': tolerance}
    if not observed[0] or not observed[-1] or (~observed[1:-1]).any():
        report.update(reason='missing_evidence', reason_code='missing_evidence',
                      message='Inconclusive because the section has missing evidence.',
                      message_zh='中间缺证，判不清。', status_zh='判不清')
        return report
    if len({str(item) for item in datums}) > 1:
        report.update(reason='separate_datum', reason_code='separate_height_datum',
                      message='Feet do not share one height datum.', message_zh='两脚不共用高度基准，判不清。')
        return report
    foot_a, foot_b = float(sampled_height[0]), float(sampled_height[-1])
    ruler = foot_a + fractions * (foot_b - foot_a)
    protrusion = sampled_height - ruler
    worst_block = int(1 + np.argmax(protrusion[1:-1])) if len(records) > 2 else 0
    max_protrusion = float(protrusion[worst_block]) if len(records) > 2 else 0.0
    report.update(common_datum=True, shared_datum=True, foot_height_a_mm=round(foot_a, 5),
                  foot_height_b_mm=round(foot_b, 5), max_protrusion_mm=round(max(max_protrusion, 0), 5))
    if max_protrusion > tolerance:
        report.update(status='blocked', state='blocked', verdict='blocked', blocked=True,
                      reason='intermediate_protrusion', reason_code='intermediate_protrusion',
                      blocking_station_mm=round(float(stations[worst_block]), 4),
                      message='An intermediate high point blocks the ruler.', status_zh='被凸起挡住')
        return report
    gap = ruler - sampled_height
    worst_gap = int(1 + np.argmax(gap[1:-1])) if len(records) > 2 else 0
    max_gap = max(0.0, float(gap[worst_gap])) if len(records) > 2 else 0.0
    rounded = round(max_gap, 5)
    report.update(status='clear', state='clear', verdict='clear', measurable=True,
                  clearance_measurable=True, reportable=True, blocked=False,
                  max_gap_mm=rounded, maximum_gap_mm=rounded, max_gap=rounded,
                  maximum_gap=rounded, gap_mm=rounded, gap=rounded,
                  max_gap_station_mm=round(float(stations[worst_gap]), 4),
                  message='Maximum gap under the ruler is reportable.', status_zh='可测量')
    return report


def straightedge_gap(*args, **options):
    """Measure daylight under a two-foot straightedge on one height datum.

    The canonical call is ``straightedge_gap(surface, points, scale, tolerance)``.
    A low-level grid call ``straightedge_gap(height, usable, start, end, scale,
    tolerance)`` is also accepted for focused tests.  Missing evidence between
    the feet always yields ``inconclusive`` rather than joining separate datums.
    """
    if args and isinstance(args[0], (list, tuple)) and args[0] and isinstance(args[0][0], dict):
        row_tolerance = args[1] if len(args) > 1 else options.pop('tolerance', None)
        return straightedge_from_rows(args[0], row_tolerance, **options)
    surface = options.pop('surface', None)
    height = options.pop('height', options.pop('heights', None))
    usable = options.pop('usable', None)
    if usable is None:
        usable = options.pop('mask', options.pop('valid', None))
    datum = options.pop('datum', options.pop('datum_labels', None))
    outline = options.pop('outline', options.pop('points', options.pop('line', options.pop('feet', None))))
    start = options.pop('start', options.pop('first', options.pop('foot_a', options.pop('a', options.pop('p1', None)))))
    end = options.pop('end', options.pop('finish', options.pop('second', options.pop('foot_b', options.pop('b', options.pop('p2', None))))))
    scale = options.pop('scale', options.pop('scales', (1.0, 1.0)))
    tolerance = options.pop('tolerance', options.pop('height_tolerance_mm', options.pop('block_tolerance_mm', None)))
    source_offset = options.pop('source_offset', None)
    sample_step_px = float(options.pop('sample_step_px', options.pop('spacing_px', 0.5)))
    make_chart = bool(options.pop('chart', True))
    sample_step_px = min(2.0, max(0.25, sample_step_px))

    positional = list(args)
    if positional and isinstance(positional[0], Surface):
        surface = positional.pop(0)
    elif positional and not isinstance(positional[0], np.ndarray) and \
            hasattr(positional[0], 'height') and hasattr(positional[0], 'usable'):
        source = positional.pop(0)
        source_height = np.asarray(source.height, dtype=float)
        source_region = getattr(source, 'region', None)
        if source_region is None:
            source_region = Box(0, 0, source_height.shape[1], source_height.shape[0])
        surface = Surface(
            np.asarray(getattr(source, 'slope_x', np.zeros_like(source_height))),
            np.asarray(getattr(source, 'slope_y', np.zeros_like(source_height))),
            np.asarray(getattr(source, 'albedo', np.ones_like(source_height))),
            np.asarray(getattr(source, 'error', np.zeros_like(source_height))),
            np.asarray(source.usable, dtype=bool), source_height, source_region,
            getattr(source, 'datum', None), str(getattr(source, 'version', 'edge')),
            getattr(source, 'integration', {}))
    elif positional and isinstance(positional[0], np.ndarray):
        first = positional.pop(0)
        if height is None:
            height = first
        # Grid form: height, usable, start, end, [scale, tolerance].
        if positional and isinstance(positional[0], np.ndarray) and positional[0].shape == first.shape:
            usable = positional.pop(0)
            if positional and start is None:
                start = positional.pop(0)
            if positional and end is None:
                end = positional.pop(0)
            if positional:
                maybe_scale = positional.pop(0)
                if not positional and tolerance is None and isinstance(maybe_scale, (int, float, np.number)):
                    tolerance = maybe_scale
                else:
                    scale = maybe_scale
            if positional and tolerance is None:
                tolerance = positional.pop(0)
        elif positional:
            candidate = np.asarray(positional[0])
            if candidate.ndim == 2 and candidate.shape[1] == 2 and candidate.shape[0] >= 2:
                outline = positional.pop(0)
            elif start is None:
                start = positional.pop(0)

    if surface is not None:
        if not isinstance(surface, Surface):
            if not (hasattr(surface, 'height') and hasattr(surface, 'usable')):
                raise WorkbenchError('Straightedge check requires an adopted relief Surface.')
            source = surface
            source_height = np.asarray(source.height, dtype=float)
            source_region = getattr(source, 'region', None) or Box(0, 0, source_height.shape[1], source_height.shape[0])
            surface = Surface(
                np.asarray(getattr(source, 'slope_x', np.zeros_like(source_height))),
                np.asarray(getattr(source, 'slope_y', np.zeros_like(source_height))),
                np.asarray(getattr(source, 'albedo', np.ones_like(source_height))),
                np.asarray(getattr(source, 'error', np.zeros_like(source_height))),
                np.asarray(source.usable, dtype=bool), source_height, source_region,
                getattr(source, 'datum', None), str(getattr(source, 'version', 'edge')),
                getattr(source, 'integration', {}) or {})
        height = surface.height
        usable = surface.usable
        datum = surface.datum
        if outline is None and positional:
            outline = positional.pop(0)
        if len(positional) >= 1 and not isinstance(positional[0], np.ndarray):
            scale = positional.pop(0)
        elif len(positional) >= 1:
            maybe_scale = positional.pop(0)
            if isinstance(maybe_scale, (tuple, list, np.ndarray)):
                scale = maybe_scale
        if positional and tolerance is None:
            tolerance = positional.pop(0)
        if outline is None:
            outline = options.pop('coordinates', None)
        if outline is None and (start is None or end is None):
            raise WorkbenchError('Mark the two straightedge feet using the original section points.')
        if outline is not None:
            outline_value = outline.tolist() if isinstance(outline, np.ndarray) else outline
            trail = points(outline_value, 'Straightedge feet', 2, 64)
            start, end = trail[0], trail[-1]
        if source_offset is None:
            source_offset = region_origin(surface.region)
    else:
        if outline is not None and (start is None or end is None):
            trail = np.asarray(outline, dtype=float)
            if trail.ndim != 2 or len(trail) < 2:
                raise WorkbenchError('A straightedge needs two foot points.')
            start, end = trail[0], trail[-1]
        if positional and start is None:
            start = positional.pop(0)
        if positional and end is None:
            end = positional.pop(0)
        if positional:
            maybe_scale = positional.pop(0)
            if not positional and tolerance is None and isinstance(maybe_scale, (int, float, np.number)):
                tolerance = maybe_scale
            else:
                scale = maybe_scale
        if positional and tolerance is None:
            tolerance = positional.pop(0)

    if height is not None and usable is None:
        height_array = np.asarray(height)
        usable = np.isfinite(height_array) if height_array.dtype.kind == 'f' else np.ones(height_array.shape, bool)
    if start is None or end is None or height is None or usable is None:
        raise WorkbenchError('Provide a relief grid and two straightedge feet.')
    start = np.asarray(start, dtype=np.float64).reshape(2)
    end = np.asarray(end, dtype=np.float64).reshape(2)
    origin = np.asarray((0.0, 0.0) if source_offset is None else source_offset, dtype=np.float64)
    start = start - origin
    end = end - origin
    grid_shape = np.asarray(height).shape
    if start[0] < 0 or end[0] < 0 or start[1] < 0 or end[1] < 0 or \
       start[0] >= grid_shape[1] or end[0] >= grid_shape[1] or start[1] >= grid_shape[0] or end[1] >= grid_shape[0]:
        raise WorkbenchError('Keep both straightedge feet inside the calculated raking area.')
    dimensions = np.asarray(scale, dtype=np.float64)
    if dimensions.ndim == 0:
        dimensions = np.repeat(dimensions, 2)
    if tolerance is None:
        tolerance = options.get('protrusion_tolerance_mm',
                    options.get('allowed_error', options.get('allowable_error', 1e-7)))
    tolerance = max(0.0, number(tolerance, 'Straightedge height tolerance', 0.0, 10_000))

    delta = end - start
    span_px = float(np.linalg.norm(delta))
    if span_px < 1:
        raise WorkbenchError('The two straightedge feet must be distinct.')
    count = int(np.ceil(span_px / sample_step_px)) + 1
    if count > 20_002:
        count = 20_002
    fractions = np.linspace(0.0, 1.0, count)
    coordinates = start[None, :] + fractions[:, None] * delta[None, :]
    grid_coordinates = coordinates[:, ::-1].T
    mask_array = np.asarray(usable, dtype=bool)
    observed = ndimage.map_coordinates(mask_array.astype(np.uint8), grid_coordinates, order=0,
                                       mode='constant', cval=0, prefilter=False).astype(bool)
    sampled_height = ndimage.map_coordinates(np.asarray(height, dtype=np.float64), grid_coordinates,
                                             order=1, mode='constant', cval=np.nan, prefilter=False)
    observed = observed & np.isfinite(sampled_height)
    if datum is None:
        datum, _ = ndimage.label(mask_array, structure=ndimage.generate_binary_structure(2, 1))
    datum = np.asarray(datum)
    sampled_datum = ndimage.map_coordinates(datum.astype(np.float64), grid_coordinates, order=0,
                                            mode='constant', cval=-1, prefilter=False).astype(int)
    length_mm = float(np.linalg.norm(delta * dimensions))
    stations = fractions * length_mm

    source_xy = coordinates + origin[None, :]
    base_report = {
        'status': 'inconclusive', 'state': 'inconclusive', 'verdict': 'inconclusive',
        'classification': 'uncertain', 'result': 'inconclusive',
        'inconclusive': True, 'uncertain': True, 'unknown': True, 'reportable': False,
        'measurable': False, 'clearance_measurable': False,
        'gap_reportable': False, 'can_report_max_gap': False,
        'max_gap_mm': None, 'maximum_gap_mm': None, 'max_gap': None, 'maximum_gap': None,
        'max_clearance_mm': None, 'gap_mm': None, 'gap': None,
        'reason': None, 'reason_code': None, 'reason_detail': None,
        'evidence_complete': bool(observed.all()), 'missing_evidence': bool((~observed).any()),
        'length_mm': round(length_mm, 5), 'sample_count': int(count),
        'missing_stations': int((~observed).sum()),
        'missing_fraction': round(float((~observed).mean()), 5),
        'common_datum': False, 'shared_datum': False, 'datum_id': None,
        'foot_source_xy': [round_vector(source_xy[0]), round_vector(source_xy[-1])],
        'tolerance_mm': tolerance, 'status_zh': '判不清',
    }

    if not observed[0] or not observed[-1]:
        base_report.update(reason='foot_missing_evidence', reason_code='foot_missing_evidence',
                           reason_detail='foot-missing-evidence', missing_evidence=True,
                           message='Cannot set both straightedge feet on evidenced height points.',
                           message_zh='尺脚缺少高度证据，判不清。')
        return base_report
    middle_missing = np.flatnonzero(~observed[1:-1])
    if middle_missing.size:
        first = int(middle_missing[0]) + 1
        base_report.update(reason='missing_evidence', reason_code='missing_evidence',
                           reason_detail='middle-missing-evidence', missing_evidence=True,
                           evidence_complete=False,
                           message='Inconclusive: the straightedge path contains missing evidence.',
                           message_zh='中间缺证，判不清。',
                           first_missing_station_mm=round(float(stations[first]), 4),
                           first_missing_xy=round_vector(source_xy[first]))
        return base_report

    foot_datum_a = int(sampled_datum[0])
    foot_datum_b = int(sampled_datum[-1])
    path_datums = np.unique(sampled_datum[observed])
    common_datum = foot_datum_a >= 0 and foot_datum_a == foot_datum_b and len(path_datums) == 1
    base_report['datum_id'] = foot_datum_a if foot_datum_a == foot_datum_b else None
    base_report['path_datum_ids'] = [int(item) for item in path_datums if int(item) >= 0]
    if not common_datum:
        base_report.update(reason='separate_datum', reason_code='separate_height_datum',
                           reason_detail='separate-height-datum', common_datum=False,
                           shared_datum=False,
                           message='Inconclusive: the feet do not share one integrated height datum.',
                           message_zh='两脚不共用同一高度基准，判不清。')
        return base_report

    foot_a = float(sampled_height[0])
    foot_b = float(sampled_height[-1])
    ruler = foot_a + fractions * (foot_b - foot_a)
    clearance = ruler - sampled_height
    protrusion = sampled_height - ruler
    middle = slice(1, -1)
    worst_block = int(1 + np.argmax(protrusion[middle])) if count > 2 else 0
    max_protrusion = float(protrusion[worst_block]) if count > 2 else 0.0
    base_report.update({
        'common_datum': True, 'shared_datum': True,
        'foot_height_a_mm': round(foot_a, 5),
        'foot_height_b_mm': round(foot_b, 5),
        'foot_height_difference_mm': round(foot_b - foot_a, 5),
        'max_protrusion_mm': round(max(0.0, max_protrusion), 5),
        'blocking_xy': round_vector(source_xy[worst_block]),
        'blocking_station_mm': round(float(stations[worst_block]), 4),
    })
    if max_protrusion > tolerance:
        base_report.update({
            'status': 'blocked', 'state': 'blocked', 'verdict': 'blocked',
            'classification': 'blocked', 'result': 'blocked', 'blocked': True,
            'inconclusive': False, 'uncertain': False, 'unknown': False, 'reportable': False,
            'reason': 'intermediate_protrusion', 'reason_code': 'intermediate_protrusion',
            'reason_detail': 'intermediate-protrusion',
            'message': 'The ruler bottom is blocked by an intermediate high point; maximum gap is not reported.',
            'message_zh': '尺底被中途凸起挡住，不报最大空隙。', 'status_zh': '被凸起挡住',
        })
        if make_chart:
            base_report['chart'] = straightedge_chart(stations, sampled_height, ruler, observed, base_report)
        return base_report

    effective_clearance = np.maximum(0.0, clearance)
    worst_gap = int(np.argmax(effective_clearance[middle])) + 1 if count > 2 else 0
    max_gap = float(effective_clearance[worst_gap]) if count > 2 else 0.0
    rounded_gap = round(max_gap, 5)
    horizontal_length = max(float(np.linalg.norm(delta * dimensions)), 1e-12)
    ruler_slope = (foot_b - foot_a) / horizontal_length
    perpendicular_gap = max_gap / np.sqrt(1.0 + ruler_slope ** 2)
    base_report.update({
        'status': 'clear', 'state': 'clear', 'verdict': 'clear',
        'classification': 'measured', 'result': 'measured',
        'measurable': True, 'clearance_measurable': True, 'reportable': True,
        'gap_reportable': True, 'can_report_max_gap': True,
        'blocked': False, 'inconclusive': False, 'uncertain': False, 'unknown': False,
        'max_gap_mm': rounded_gap, 'maximum_gap_mm': rounded_gap,
        'max_gap': rounded_gap, 'maximum_gap': rounded_gap,
        'max_perpendicular_gap_mm': round(float(perpendicular_gap), 5),
        'max_clearance_mm': rounded_gap, 'gap_mm': rounded_gap, 'gap': rounded_gap,
        'largest_gap_mm': rounded_gap, 'daylight_gap_mm': rounded_gap,
        'gap_under_straightedge_mm': rounded_gap,
        'max_gap_station_mm': round(float(stations[worst_gap]), 4),
        'max_gap_xy': round_vector(source_xy[worst_gap]),
        'ruler_height_a_mm': round(foot_a, 5),
        'ruler_height_b_mm': round(foot_b, 5),
        'message': 'Maximum gap under the straightedge is reportable.',
        'message_zh': '两脚共基准且尺底未被挡住，已报尺下最大空隙。', 'status_zh': '可测量',
    })
    if make_chart:
        base_report['chart'] = straightedge_chart(stations, sampled_height, ruler, observed, base_report)
    return base_report


def straightedge_chart(stations, surface_height, ruler, observed, report):
    image = Image.new('RGB', (900, 350), (249, 242, 225))
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 70, 860, 58, 286
    draw.text((22, 16), 'Two-foot straightedge clearance', fill=(30, 53, 55), font=measure_font(23))
    draw.rectangle((left, top, right, bottom), outline=(137, 156, 142))
    good = observed & np.isfinite(surface_height)
    all_values = np.r_[surface_height[good], ruler[good]]
    low, high = float(np.min(all_values)), float(np.max(all_values))
    pad = max(0.05, (high - low) * 0.18)
    low -= pad
    high += pad
    span = max(0.01, float(stations[-1]))

    def xy(station, height_value):
        return (left + station / span * (right - left),
                bottom - (height_value - low) / (high - low) * (bottom - top))

    for i in range(5):
        value = low + (high - low) * i / 4
        y = bottom - (bottom - top) * i / 4
        draw.line((left, y, right, y), fill=(214, 216, 201))
        draw.text((12, y - 7), f'{value:.2f}', fill=(67, 85, 79), font=measure_font(11))
    surface_points = [xy(s, h) for s, h, ok in zip(stations, surface_height, observed) if ok]
    if len(surface_points) > 1:
        draw.line(surface_points, fill=(31, 116, 109), width=3)
    ruler_points = [xy(stations[0], ruler[0]), xy(stations[-1], ruler[-1])]
    ruler_colour = (201, 103, 66) if report['status'] == 'blocked' else (74, 91, 112)
    draw.line(ruler_points, fill=ruler_colour, width=3)
    for point_xy in (ruler_points[0], ruler_points[-1]):
        draw.ellipse((point_xy[0] - 5, point_xy[1] - 5, point_xy[0] + 5, point_xy[1] + 5),
                     fill=(246, 215, 132), outline=(38, 60, 57), width=1)
    if report['status'] == 'clear' and report.get('max_gap_xy'):
        index = int(np.argmin(np.abs(stations - report['max_gap_station_mm'])))
        gap_x, gap_y_surface = xy(stations[index], surface_height[index])
        _, ruler_y = xy(stations[index], ruler[index])
        draw.line((gap_x, gap_y_surface, gap_x, ruler_y), fill=(227, 126, 55), width=3)
        draw.text((gap_x + 7, (gap_y_surface + ruler_y) / 2 - 8),
                  f"max gap {report['max_gap_mm']:.3f} mm", fill=(151, 75, 35), font=measure_font(13))
    caption = {'clear': 'Clear: maximum daylight under the ruler is reported.',
               'blocked': 'Blocked by an intermediate protrusion; no gap reading.',
               'inconclusive': 'Inconclusive: missing or disconnected height evidence.'}[report['status']]
    draw.text((left, bottom + 24), caption, fill=(67, 85, 79), font=measure_font(13))
    return encode_image(image)


check_straightedge = straightedge_gap
straightedge_check = straightedge_gap
measure_straightedge = straightedge_gap
straightedge_clearance = straightedge_gap
straightedge_report = straightedge_gap
straightedge_from_profile = straightedge_from_rows
evaluate_straightedge = straightedge_gap
ruler_gap = straightedge_gap
maximum_gap_under_ruler = straightedge_gap
measure_gap = straightedge_gap
gap_under_straightedge = straightedge_gap
straightedge_measurement = straightedge_gap
evaluate_gap = straightedge_gap


def relight(surface, azimuth, elevation, strength):
    azimuth = number(azimuth, 'Viewing lamp bearing', -360, 360)
    elevation = number(elevation, 'Viewing lamp elevation', 2, 90)
    weight = number(strength, 'Surface texture strength', 0.1, 3)
    normal = np.stack([-surface.slope_x, -surface.slope_y, np.ones_like(surface.slope_x)], axis=-1)
    diffuse = (normal @ np.asarray(light_direction(azimuth, elevation))) / np.linalg.norm(normal, axis=-1)
    diffuse = np.clip(0.15 + np.maximum(diffuse, 0) * 0.85 * weight, 0, 1)
    intensity = np.clip(surface.albedo * diffuse, 0, 1) ** (1 / 2.2) * 255
    coloured = frame_from_rgb(np.repeat(intensity[:, :, None], 3, axis=2), surface.usable)
    stats = {'azimuth': azimuth, 'elevation': elevation, 'supported': int(surface.usable.sum()), 'average_intensity': round(float(intensity[surface.usable].mean()), 3)}
    return stats, encode_frame(coloured)


def slope_regions(frame, surface, lower_bound, min_area, scale):
    angle = number(lower_bound, 'Minimum slope', 1, 85)
    minimum = int(number(min_area, 'Minimum detected region', 3, 15000))
    slope = np.degrees(np.arctan(np.hypot(surface.slope_x, surface.slope_y)))
    evidence = surface.usable & (slope >= angle)
    labels, parts = connected(evidence, minimum, connectivity=2)
    rows = []
    base, draw, layer = make_overlay(frame)
    dx, dy = surface.region.x0, surface.region.y0
    for part in parts[:150]:
        local = Box(*part['box'])
        selection = labels[local.slices] == part['label']
        bounds = [local.x0 + dx, local.y0 + dy, local.x1 + dx, local.y1 + dy]
        draw.rectangle(bounds, outline=(241, 157, 70, 255), width=2)
        key = f'R{len(rows) + 1}'
        tag(draw, (bounds[0] + 4, bounds[1] + 3), key, size=12)
        rows.append({'id': key, 'source_box': bounds, 'pixels': part['area'], 'area_mm2': round(part['area'] * scale[0] * scale[1], 3),
                     'slope_deg': percentile_stats(slope[local.slices][selection]), 'height_mm': percentile_stats(surface.height[local.slices][selection])})
    return rows, {'patches': len(parts), 'listed_patches': len(rows), 'minimum_angle': angle}, composite_overlay(base, layer)
