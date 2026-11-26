from itertools import pairwise
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .appearance import delta_e
from .geometry import apply_homography, points_evidence, segment_support
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, lengths, make_overlay,
    number, percentile_stats, point, points, polygon_area, polygon_mask, rgb_lab, round_vector, sample_values,
    tag, valid_samples, validate_polygon, values,
)


def _mapped_outline(frame, geometry, expected, name):
    polygon = validate_polygon(points(geometry, name, 3, 70, frame.shape), name)
    if any(item['missing_samples'] for item in segment_support(frame, polygon, closed=True)):
        raise WorkbenchError(f'{name} vertices and edges need opaque original photo evidence.')
    return polygon if expected is None else apply_homography(expected, polygon)


def _change_overlay(frame, before_shape, after_shape, masks):
    base, draw, blank = make_overlay(frame)
    png = np.zeros((*frame.shape, 4), dtype=np.uint8)
    omitted, persistent, new, unknown = masks
    png[omitted] = [151, 151, 243, 130]
    png[persistent] = [83, 202, 175, 92]
    png[new] = [247, 142, 83, 147]
    png[unknown] = [240, 211, 133, 148]
    blank.alpha_composite(Image.fromarray(png))
    for shape, colour in ((before_shape, (167, 170, 247, 255)), (after_shape, (245, 168, 102, 255))):
        draw.polygon([tuple(item) for item in shape], outline=colour, width=2)
    return composite_overlay(base, blank)


def compare_traces(first, aligned, original, origin_a, origin_b, matrix, scale):
    before = _mapped_outline(first, origin_a, None, 'Before trace')
    backward = np.linalg.inv(matrix)
    after = _mapped_outline(original, origin_b, backward, 'After trace')
    mask_a = polygon_mask(first.shape, before)
    mask_b = polygon_mask(first.shape, after)
    evidence = first.valid & aligned.valid
    before_only = mask_a & ~mask_b & evidence
    both = mask_a & mask_b & evidence
    after_only = mask_b & ~mask_a & evidence
    unresolved = (mask_a | mask_b) & ~evidence
    union = mask_a | mask_b
    pixel_area = scale[0] * scale[1]
    groups = [('first-only', before_only), ('both', both), ('second-only', after_only), ('unresolved', unresolved)]
    rows = []
    for label, mask in groups:
        y, x = np.where(mask)
        rows.append({'class': label, 'pixels': int(mask.sum()), 'visible_area_mm2': round(float(mask.sum() * pixel_area), 4),
                     'bounds': None if len(x) == 0 else [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]})
    ratio = float((union & evidence).sum() / max(1, union.sum()))
    features = {'support_fraction': round(ratio, 6), 'new_area_mm2': rows[2]['visible_area_mm2'], 'absent_area_mm2': rows[0]['visible_area_mm2'],
                'unresolved_mm2': rows[3]['visible_area_mm2'], 'outline_after_in_first': round_vector(after, 5),
                'outline_area_before_mm2': round(abs(polygon_area(before * scale)), 4),
                'outline_area_after_mm2': round(abs(polygon_area(after * scale)), 4)}
    return rows, features, {'trace-change.png': _change_overlay(first, before, after, [item[1] for item in groups])}


def _look_at(frame, transformed, registration, location, radius):
    focus = point(location, 'Inspection focus', frame.shape)
    bounds = [max(0, int(focus[0] - radius)), max(0, int(focus[1] - radius)),
              min(frame.width, int(focus[0] + radius + 1)), min(frame.height, int(focus[1] + radius + 1))]
    region = Box(*bounds)
    local_first = Frame(frame.rgb[region.slices], frame.valid[region.slices])
    local_second = Frame(transformed.rgb[region.slices], transformed.valid[region.slices])
    witness = local_first.valid & local_second.valid
    side_y, side_x = np.indices(local_first.shape)
    disk = (side_x + region.x0 - focus[0]) ** 2 + (side_y + region.y0 - focus[1]) ** 2 <= radius ** 2
    source_points = apply_homography(registration, focus)
    return region, local_first, local_second, witness & disk, disk, focus, source_points


def witness_survey(first, second, transform, raw_sites, max_change):
    candidates = values(raw_sites, 'Witness samples', 1, 25)
    tolerance = number(max_change, 'Witness colour shift tolerance', 0.1, 65)
    base, draw, layer = make_overlay(first)
    rows = []
    for index, raw in enumerate(candidates, 1):
        if not isinstance(raw, dict):
            raise WorkbenchError('A witness needs a position and radius.')
        radius = number(raw.get('radius', 10), 'Witness radius', 2, 80)
        region, left, right, common, disk, xy, other_xy = _look_at(first, second, transform, raw.get('point'), radius)
        required = max(8, np.count_nonzero(disk) * .65)
        supported = common.sum()
        differences = delta_e(rgb_lab(left.rgb[common]), rgb_lab(right.rgb[common]))
        stats = percentile_stats(differences)
        passes = supported >= required and stats['p90'] <= tolerance
        status = 'stable' if passes else 'changed' if supported >= required else 'missing'
        colour = {'stable': (88, 211, 179, 247), 'changed': (244, 108, 72, 244), 'missing': (243, 182, 79, 244)}[status]
        draw.ellipse((xy[0] - radius, xy[1] - radius, xy[0] + radius, xy[1] + radius), outline=colour, width=2)
        tag(draw, xy + [radius + 3, -7], f'W{index}', size=12)
        rows.append({'witness': f'W{index}', 'first_source_xy': round_vector(xy), 'second_source_xy': round_vector(other_xy),
                     'bound': region.plain(), 'samples': int(supported), 'coverage': round(float(supported / disk.sum()), 5),
                     'delta_e': stats, 'status': status})
    return rows, {'stable': sum(item['status'] == 'stable' for item in rows), 'witnesses': len(rows), 'threshold': tolerance}, composite_overlay(base, layer)


def _grid_area(frame, region):
    y, x = np.mgrid[region.y0:region.y1, region.x0:region.x1]
    return np.stack([x, y], axis=-1).astype(float)


def jacobian_scale(matrix, sites):
    x, y = np.moveaxis(np.asarray(sites), -1, 0)
    denominator = matrix[2, 0] * x + matrix[2, 1] * y + matrix[2, 2]
    ruled = np.tile(np.linalg.det(matrix), denominator.shape)
    divisor = denominator ** 3
    return np.abs(np.divide(ruled, divisor, out=np.zeros_like(denominator), where=np.abs(divisor) > 1e-8))


def sampling_budget(first, original, transform, field, minimum, maximum, min_patch):
    region = box(field, first.shape, 6, 'Review field')
    minimum = number(minimum, 'Minimum source pixels per first pixel', 0.05, 1)
    maximum = number(maximum, 'Maximum source pixels per first pixel', 1, 20)
    cutoff = int(number(min_patch, 'Minimum reported patch', 4, 150_000))
    grid = _grid_area(first, region)
    remapped = apply_homography(transform, grid)
    source_supported = valid_samples(original.valid, remapped)
    support = first.valid[region.slices] & source_supported
    factor = jacobian_scale(transform, grid)
    few = support & (factor < minimum)
    ample = support & (factor > maximum)
    regular = support & ~few & ~ample
    colors = np.zeros((*support.shape, 3), dtype=np.uint8)
    colors[few] = (224, 125, 63)
    colors[ample] = (135, 148, 241)
    colors[regular] = (87, 163, 140)
    rows = []
    base, draw, layer = make_overlay(first)
    for designation, mask, tint in [('undersampled', few, (235, 151, 86, 245)), ('oversampled', ample, (144, 148, 232, 247))]:
        labels, components = connected(mask, cutoff, 2)
        for row in components[:100]:
            x0, y0, x1, y1 = row['box']
            local = Box(x0, y0, x1, y1)
            included = labels[local.slices] == row['label']
            output = [x0 + region.x0, y0 + region.y0, x1 + region.x0, y1 + region.y0]
            draw.rectangle(output, outline=tint, width=3)
            row_id = f'J{len(rows) + 1}'
            tag(draw, (output[0] + 4, output[1] + 4), row_id, size=11)
            rows.append({'patch': row_id, 'condition': designation, 'box': output, 'area_px': row['area'],
                         'sampling': percentile_stats(factor[local.slices][included])})
    details = {'total_pixels': support.size, 'supported': int(support.sum()), 'sampled_within_limits': int(regular.sum()),
               'undersampled': int(few.sum()), 'oversampled': int(ample.sum()), 'patches_listed': len(rows),
               'common_sampling_ratios': percentile_stats(factor[support]), 'source_box': region.plain()}
    return rows, details, {'sampling-ratio.png': encode_frame(Frame(colors, support)), 'sampling-patches.png': composite_overlay(base, layer)}


def connection_evidence(first, aligned, transform, trail, step_px):
    vertices = points(trail, 'Review line', 2, 35, first.shape)
    step = number(step_px, 'Review sample spacing', .4, 200)
    total_len = float(lengths(vertices).sum())
    if total_len / step > 1600:
        raise WorkbenchError('Use a coarser sampling step for this review line.')
    samples = []
    stations = []
    offset = 0
    for start, end in pairwise(vertices):
        distance = float(np.linalg.norm(end - start))
        if distance < 0.01:
            continue
        segment = np.linspace(start, end, max(2, ceil(distance / step) + 1))
        samples.extend(segment if len(samples) == 0 else segment[1:])
        progression = np.linspace(offset, offset + distance, len(segment))
        stations.extend(progression if len(stations) == 0 else progression[1:])
        offset += distance
    if not samples:
        raise WorkbenchError('Use two different positions on the review line.')
    samples = np.asarray(samples)
    a_valid, a_rgb = points_evidence(first, samples)
    b_valid, b_rgb = points_evidence(aligned, samples)
    yes = a_valid & b_valid
    one_sided = a_valid ^ b_valid
    distance = delta_e(rgb_lab(a_rgb), rgb_lab(b_rgb))
    related = apply_homography(transform, samples)
    rows = []
    base, draw, blank = make_overlay(first)
    draw.line([tuple(item) for item in vertices], fill=(229, 210, 159, 160), width=2)
    for i, (station, xy, compare, valid, single) in enumerate(zip(stations, samples, related, yes, one_sided), 1):
        hue = (99, 229, 188, 235) if valid else (233, 162, 82, 248) if single else (242, 84, 67, 249)
        x, y = xy
        if i % max(1, len(stations) // 175) == 0:
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=hue)
        rows.append({'station_px': round(float(station), 4), 'first_xy': round_vector(xy), 'compare_xy': round_vector(compare),
                     'first_supported': bool(a_valid[i - 1]), 'comparison_supported': bool(b_valid[i - 1]),
                     'difference': round(float(distance[i - 1]), 4) if valid else None})
    details = {'samples': len(rows), 'paired': int(yes.sum()), 'single_source': int(one_sided.sum()),
               'unsupported': int((~yes & ~one_sided).sum()), 'colour_difference': percentile_stats(distance[yes]), 'path_px': round(total_len, 5)}
    return rows, details, composite_overlay(base, blank)
