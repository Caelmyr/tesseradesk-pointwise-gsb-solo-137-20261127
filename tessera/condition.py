from dataclasses import dataclass
from itertools import pairwise
from math import ceil, hypot

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .geometry import points_evidence
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, heat_frame, integer,
    luma, make_overlay, mask_edges, masked_gaussian, measure_font, number, percentile_stats, points, polygon_mask,
    rgb_lab, round_vector, sample_values, tag, valid_samples, validate_polygon,
)


@dataclass(frozen=True)
class Transect:
    stations: np.ndarray
    centers: np.ndarray
    offsets: np.ndarray
    coordinates: np.ndarray
    scale: tuple[float, float]


def line_footprint(vertices, scale, stride_mm, reach_mm):
    coordinates_mm = vertices * np.asarray(scale)
    movement = np.diff(coordinates_mm, axis=0)
    segment_lengths = np.linalg.norm(movement, axis=1)
    if np.any(segment_lengths < 0.1):
        raise WorkbenchError('Consecutive centerline points need to be distinct.')
    cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
    intervals = ceil(cumulative[-1] / stride_mm)
    if intervals > 2000:
        raise WorkbenchError('Choose a wider step to keep the section review under 2,001 stations.')
    stations = np.linspace(0, cumulative[-1], intervals + 1)
    segments = np.minimum(np.searchsorted(cumulative, stations, side='right') - 1, len(segment_lengths) - 1)
    fraction = (stations - cumulative[segments]) / segment_lengths[segments]
    centers_mm = coordinates_mm[segments] + movement[segments] * fraction[:, None]
    tangents = movement[segments] / segment_lengths[segments, None]
    for index in range(1, len(vertices) - 1):
        exactly = np.isclose(stations, cumulative[index], atol=1e-7, rtol=0)
        blend = movement[index - 1] / segment_lengths[index - 1] + movement[index] / segment_lengths[index]
        magnitude = np.linalg.norm(blend)
        if magnitude >= 0.2:
            tangents[exactly] = blend / magnitude
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    spacing = max(min(scale) / 2, reach_mm / 180)
    offsets = np.linspace(-reach_mm, reach_mm, 2 * max(2, ceil(reach_mm / spacing)) + 1)
    footprints = (centers_mm[:, None] + normals[:, None] * offsets[None, :, None]) / np.asarray(scale)
    return Transect(stations, centers_mm / np.asarray(scale), offsets, footprints, tuple(scale))


def _band_locator(values, valid, midpoint, contrast, tone):
    if valid.sum() < len(valid) * 0.7 or not valid[midpoint]:
        return None, 'missing'
    margins = max(2, len(valid) // 5)
    left_flank = values[:margins][valid[:margins]]
    right_flank = values[-margins:][valid[-margins:]]
    if len(left_flank) < 2 or len(right_flank) < 2:
        return None, 'missing'
    baseline = (np.median(left_flank) + np.median(right_flank)) / 2
    response = baseline - values if tone == 'dark' else values - baseline
    candidates = valid & (response >= contrast)
    centers = np.flatnonzero(candidates & (np.abs(np.arange(len(values)) - midpoint) <= 2))
    if len(centers) == 0:
        return None, 'no-band'
    closest = int(centers[np.argmin(np.abs(centers - midpoint))])
    start = end = closest
    while start > 0 and candidates[start - 1]:
        start -= 1
    while end < len(values) - 1 and candidates[end + 1]:
        end += 1
    if start == 0 or end == len(values) - 1 or not valid[start - 1] or not valid[end + 1]:
        return None, 'open-edge'
    if end - start < 1:
        return None, 'narrow'
    left_fraction = (contrast - response[start - 1]) / max(response[start] - response[start - 1], 1e-7)
    right_fraction = (response[end] - contrast) / max(response[end] - response[end + 1], 1e-7)
    return (start - 1 + left_fraction, end + right_fraction, float(np.max(response[start:end + 1]))), 'measured'


def interval_summary(rows, amount):
    items = []
    index = 0
    for other in range(1, len(rows) + 1):
        if other == len(rows) or rows[index]['status'] != rows[other]['status']:
            first = rows[index]
            last = rows[other - 1]
            start = 0 if index == 0 else (rows[index - 1]['station_mm'] + first['station_mm']) / 2
            stop = amount if other == len(rows) else (rows[other]['station_mm'] + last['station_mm']) / 2
            items.append({'start_mm': round(start, 3), 'end_mm': round(stop, 3), 'status': first['status'], 'stations': other - index})
            index = other
    return items


def grout_transects(frame, nodes, scale, stride_mm, reach_mm, tone, contrast, target_width):
    vertices = points(nodes, 'Grout centerline', 2, 50, frame.shape)
    stride = number(stride_mm, 'Sampling step', 0.05, 300)
    reach = number(reach_mm, 'Half transect width', 0.1, 120)
    threshold = number(contrast, 'Evidence contrast', 1, 150)
    width_floor = number(target_width, 'Required clear width', 0.01, reach * 2)
    if tone not in ('dark', 'light'):
        raise WorkbenchError('Choose dark or light grout.')
    transect = line_footprint(vertices, scale, stride, reach)
    supported = valid_samples(frame.valid, transect.coordinates)
    observations = sample_values(luma(frame), transect.coordinates)
    midpoint = len(transect.offsets) // 2
    indices = np.arange(len(transect.offsets))
    rows = []
    landmarks = []
    for index, (station, offset, pixels, validity) in enumerate(zip(transect.stations, transect.centers, observations, supported), 1):
        markers, status = _band_locator(pixels, validity, midpoint, threshold, tone)
        record = {'station': index, 'station_mm': round(float(station), 4), 'center': round_vector(offset, 2),
                  'evidence': round(float(validity.mean()), 4), 'left_mm': None, 'right_mm': None, 'width_mm': None}
        if markers:
            left_index, right_index, peak = markers
            left, right = np.interp([left_index, right_index], indices, transect.offsets)
            width = float(right - left)
            status = 'clear' if width >= width_floor else 'too-narrow'
            record.update({'left_mm': round(float(left), 4), 'right_mm': round(float(right), 4), 'width_mm': round(width, 4), 'peak': round(peak, 2)})
            xy = transect.coordinates[index - 1]
            landmarks.append(np.column_stack([np.interp([left_index, right_index], indices, xy[:, dim]) for dim in (0, 1)]))
        else:
            landmarks.append(None)
        record['status'] = status
        rows.append(record)
    amount = float(transect.stations[-1])
    notes = interval_summary(rows, amount)
    details = {'length_mm': round(amount, 4), 'measured': sum(row['width_mm'] is not None for row in rows),
               'clear_length_mm': round(sum(item['end_mm'] - item['start_mm'] for item in notes if item['status'] == 'clear'), 3),
               'widths': percentile_stats([row['width_mm'] for row in rows if row['width_mm'] is not None]),
               'required_width_mm': width_floor, 'intervals': notes, 'centerline': vertices.tolist()}
    return rows, details, grout_overlay(frame, vertices, transect, rows, landmarks)


def grout_overlay(frame, vertices, transect, rows, landmarks):
    base, draw, blank = make_overlay(frame)
    draw.line([tuple(pair) for pair in vertices], fill=(251, 221, 162, 230), width=2, joint='curve')
    step = max(1, len(rows) // 140)
    for index, (center, row, limits) in enumerate(zip(transect.centers, rows, landmarks)):
        if index % step:
            continue
        state = row['status']
        if limits is None:
            x, y = center
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 153, 68, 245))
            continue
        colour = (66, 221, 177, 235) if state == 'clear' else (227, 74, 52, 252)
        draw.line([tuple(pair) for pair in limits], fill=colour, width=2)
    return composite_overlay(base, blank)


def section_chart(rows, metric, unit, reference, title):
    width = 900
    height = 350
    left, right, top, bottom = 62, 860, 60, 290
    image = Image.new('RGB', (width, height), (249, 242, 225))
    draw = ImageDraw.Draw(image)
    draw.text((22, 16), title, fill=(30, 53, 55), font=measure_font(23))
    draw.rectangle((left, top, right, bottom), outline=(137, 156, 142))
    upper = max(0.01, reference, max((item[metric] for item in rows if item.get(metric) is not None), default=0)) * 1.09
    rightmost = max(0.01, rows[-1]['station_mm'])
    for i in range(6):
        y = bottom - (bottom - top) * i / 5
        draw.line([(left, y), (right, y)], fill=(208, 210, 193))
        draw.text((10, y - 7), f'{upper * i / 5:.2f}', fill=(67, 85, 79), font=measure_font(12))
        x = left + (right - left) * i / 5
        draw.text((x - 13, bottom + 10), f'{rightmost * i / 5:.1f}', fill=(67, 85, 79), font=measure_font(12))
    ref_y = bottom - reference * (bottom - top) / upper
    draw.line([(left, ref_y), (right, ref_y)], fill=(201, 103, 66), width=2)
    previous = None
    for item in rows:
        sample = item.get(metric)
        x = left + item['station_mm'] / rightmost * (right - left)
        if sample is None:
            draw.line([(x, bottom - 9), (x, bottom)], fill=(208, 85, 52))
            previous = None
        else:
            spot = (x, bottom - sample * (bottom - top) / upper)
            if previous is not None:
                draw.line([previous, spot], fill=(31, 116, 109), width=2)
            else:
                draw.ellipse((spot[0] - 2, spot[1] - 2, spot[0] + 2, spot[1] + 2), fill=(31, 116, 109))
            previous = spot
    draw.text((left, bottom + 32), f'Distance along mark (mm)  |  Value ({unit})', fill=(67, 85, 79), font=measure_font(13))
    return encode_image(image)


def inspect_point(frame, coordinate, radius, source_coordinates=None):
    position = points([coordinate], 'Surface probe', 1, 1, frame.shape)[0]
    size = integer(radius, 'Probe radius', 0, 28)
    center_x, center_y = np.clip(np.rint(position).astype(int), [0, 0], [frame.width - 1, frame.height - 1])
    xs = np.arange(max(0, center_x - size), min(frame.width, center_x + size + 1))
    ys = np.arange(max(0, center_y - size), min(frame.height, center_y + size + 1))
    selected = (ys[:, None] - center_y) ** 2 + (xs[None, :] - center_x) ** 2 <= size ** 2
    valid = frame.valid[np.ix_(ys, xs)] & selected
    samples = frame.rgb[np.ix_(ys, xs)][valid]
    labs = rgb_lab(samples)
    row = {'xy': round_vector(position), 'sample_count': len(samples), 'valid_fraction': round(float(len(samples) / max(1, selected.sum())), 4),
           'rgb': np.rint(np.median(samples, axis=0)).astype(int).tolist() if len(samples) else None,
           'lab': round_vector(np.median(labs, axis=0)) if len(labs) else None}
    if source_coordinates is not None:
        row['source_xy'] = round_vector(source_coordinates)
    base, draw, blank = make_overlay(frame)
    x, y = position
    shown = max(4, size)
    draw.ellipse((x - shown, y - shown, x + shown, y + shown), outline=(241, 199, 106, 255), width=2)
    draw.line([(x - 7, y), (x + 7, y)], fill=(243, 225, 177, 255), width=1)
    draw.line([(x, y - 7), (x, y + 7)], fill=(243, 225, 177, 255), width=1)
    return row, composite_overlay(base, blank)


def study_polygon(frame, outline, scale):
    vertices = validate_polygon(points(outline, 'Condition outline', 3, 80, frame.shape))
    area_mask = polygon_mask(frame.shape, vertices)
    opaque = area_mask & frame.valid
    rgb = frame.rgb[opaque]
    labs = rgb_lab(rgb[::max(1, len(rgb) // 240_000)])
    midpoint = np.asarray(np.median(labs, axis=0)) if len(labs) else None
    sx, sy = scale
    details = {'pixels_in_outline': int(area_mask.sum()), 'opaque_pixels': int(opaque.sum()),
               'evidence': round(float(opaque.sum() / max(1, area_mask.sum())), 4), 'sampled_mm2': round(float(opaque.sum() * sx * sy), 3),
               'outline_mm2': round(float(area_mask.sum() * sx * sy), 3), 'typical_lab': round_vector(midpoint) if midpoint is not None else None,
               'lightness': percentile_stats(labs[:, 0]) if len(labs) else None}
    base, draw, layer = make_overlay(frame)
    draw.polygon([tuple(pair) for pair in vertices], fill=(80, 199, 184, 55), outline=(97, 236, 217, 255), width=3)
    tag(draw, tuple(vertices.mean(axis=0)), f'{details["sampled_mm2"]} mm2', size=15)
    return details, composite_overlay(base, layer)


def dark_response(frame, region, sigma):
    crop_luma = luma(Frame(frame.rgb[region.slices], frame.valid[region.slices]))
    opaque = frame.valid[region.slices]
    ambient = masked_gaussian(crop_luma, opaque, sigma)
    return ambient - crop_luma, opaque


def _offset_box(details, region):
    local = Box(*details['box'])
    return [local.x0 + region.x0, local.y0 + region.y0, local.x1 + region.x0, local.y1 + region.y0]


def _paint_product(frame, region, mask, tint, regions, prefix):
    base, draw, blank = make_overlay(frame)
    raw = np.zeros((*mask.shape, 4), dtype=np.uint8)
    raw[mask, :3] = tint
    raw[mask, 3] = 165
    blank.alpha_composite(Image.fromarray(raw), (region.x0, region.y0))
    for index, patch in enumerate(regions, 1):
        x0, y0, x1, y1 = patch['box']
        draw.rectangle((x0 - 2, y0 - 2, x1 + 1, y1 + 1), outline=(*tint, 234), width=2)
        tag(draw, (x0 + 2, max(0, y0 - 16)), f'{prefix}{index}', size=12)
    return composite_overlay(base, blank)


def stain_map(frame, area, scale, sigma, contrast, chroma_limit, minimum_area, kind):
    region = box(area, frame.shape, minimum=8)
    sigma = number(sigma, 'Background radius', 1.0, 40)
    threshold = number(contrast, 'Local contrast', 0.5, 95)
    limit = number(chroma_limit, 'Chroma ceiling', 0, 175)
    pixels_floor = integer(minimum_area, 'Smallest patch area', 3, 150_000)
    response, opaque = dark_response(frame, region, sigma)
    source = frame.rgb[region.slices]
    if kind == 'pale':
        response = -response
    elif kind != 'dark':
        raise WorkbenchError('Choose pale deposits or dark stains.')
    chroma = np.empty(opaque.shape, dtype=np.float64)
    for start in range(0, region.height, 180):
        stop = min(start + 180, region.height)
        lab = rgb_lab(source[start:stop])
        chroma[start:stop] = np.hypot(lab[:, :, 1], lab[:, :, 2])
    supported = opaque & (ndimage.uniform_filter(opaque.astype(float), size=5, mode='constant') >= 0.58)
    mask = supported & (response >= threshold) & (chroma <= limit)
    labels, components = connected(mask, minimum_area=pixels_floor, connectivity=2)
    labels_included = np.array([item['label'] for item in components], dtype=np.int64)
    accepted = np.isin(labels, labels_included)
    sx, sy = scale
    pixel_area = sx * sy
    rows = []
    for index, part in enumerate(components[:160], 1):
        local = Box(*part['box'])
        belongs = labels[local.slices] == part['label']
        rows.append({'id': f'S{index}', 'box': _offset_box(part, region), 'pixels': part['area'],
                     'area_mm2': round(part['area'] * pixel_area, 4), 'contrast': percentile_stats(response[local.slices][belongs]),
                     'median_chroma': round(float(np.median(chroma[local.slices][belongs])), 3)})
    total = int(accepted.sum())
    details = {'components': len(components), 'visible_components': len(rows), 'area_mm2': round(total * pixel_area, 4),
               'support_pixels': int(supported.sum()), 'unobserved_pixels': int(supported.size - supported.sum()),
               'covered_fraction': float(total / max(1, supported.sum())), 'source_box': region.plain(), 'kind': kind}
    palette = [(31, 48, 50), (52, 106, 110), (202, 168, 89), (244, 99, 62)]
    concentrations = heat_frame(response, supported, 0, threshold * 3, palette)
    return rows, details, {'deposit-map.png': _paint_product(frame, region, accepted, (226, 146, 82), rows, 'S'),
                           'local-response.png': encode_frame(concentrations)}


def skeletonize(mask):
    current = np.pad(mask, 1)
    limit = min(180, max(mask.shape))
    for _ in range(limit):
        altered = False
        for phase in range(2):
            n = current[:-2, 1:-1]
            ne = current[:-2, 2:]
            e = current[1:-1, 2:]
            se = current[2:, 2:]
            s = current[2:, 1:-1]
            sw = current[2:, :-2]
            w = current[1:-1, :-2]
            nw = current[:-2, :-2]
            around = (n, ne, e, se, s, sw, w, nw)
            counts = sum(neighbour.astype(np.uint8) for neighbour in around)
            transitions = sum((~first & last).astype(np.uint8) for first, last in zip(around, around[1:] + around[:1]))
            if phase == 0:
                blocks = (n & e & s) | (e & s & w)
            else:
                blocks = (n & e & w) | (n & s & w)
            middle = current[1:-1, 1:-1]
            cut = middle & (counts >= 2) & (counts <= 6) & (transitions == 1) & ~blocks
            if cut.any():
                middle[cut] = False
                altered = True
        if not altered:
            break
    return current[1:-1, 1:-1]


def skeleton_metrics(skeleton, scale):
    sx, sy = scale
    row_cardinal = int(np.count_nonzero(skeleton[1:] & skeleton[:-1]))
    column_cardinal = int(np.count_nonzero(skeleton[:, 1:] & skeleton[:, :-1]))
    corner_a = skeleton[1:, 1:] & skeleton[:-1, :-1] & ~skeleton[:-1, 1:] & ~skeleton[1:, :-1]
    corner_b = skeleton[1:, :-1] & skeleton[:-1, 1:] & ~skeleton[:-1, :-1] & ~skeleton[1:, 1:]
    diagonals = int(corner_a.sum() + corner_b.sum())
    counts = ndimage.convolve(skeleton.astype(np.int8), np.ones((3, 3), dtype=np.int8), mode='constant') - skeleton
    return {'length_mm': round(row_cardinal * sy + column_cardinal * sx + diagonals * hypot(sx, sy), 4),
            'tips': int((skeleton & (counts == 1)).sum()), 'branch_pixels': int((skeleton & (counts > 2)).sum())}


def crack_map(frame, area, scale, sigma, contrast, minimum_area, maximum_width, excluded_mask=None):
    region = box(area, frame.shape, minimum=8)
    sigma = number(sigma, 'Local background radius', 1.2, 35)
    threshold = number(contrast, 'Crack darkness', 1.0, 100)
    minimum = integer(minimum_area, 'Minimum crack component', 3, 30000)
    width_ceiling = number(maximum_width, 'Maximum crack width', 1.0, 50)
    response, opaque = dark_response(frame, region, sigma)
    support = opaque & (ndimage.uniform_filter(opaque.astype(float), size=3, mode='constant') >= 0.65)
    if excluded_mask is not None:
        support = support & ~excluded_mask[region.slices]
    candidate = support & (response >= threshold)
    labels, items = connected(candidate, minimum_area=minimum, connectivity=2)
    projections = np.zeros(candidate.shape, dtype=bool)
    centerlines = np.zeros(candidate.shape, dtype=bool)
    records = []
    for part in items[:450]:
        local = Box(*part['box'])
        patch = labels[local.slices] == part['label']
        padded = np.pad(patch, 1)
        center = skeletonize(patch)
        distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * 2 - 1
        if not center.any() or np.percentile(distance[center], 80) > width_ceiling:
            continue
        shape = skeleton_metrics(center, scale)
        if shape['length_mm'] <= 2 * min(scale):
            continue
        projections[local.slices] |= patch
        centerlines[local.slices] |= center
        records.append({'id': f'K{len(records) + 1}', 'box': _offset_box(part, region), 'pixels': part['area'],
                        'width_px': percentile_stats(distance[center]), **shape})
    diagnostics = heat_frame(response, support, 0, threshold * 2.5, [(33, 45, 46), (50, 122, 113), (238, 195, 96), (243, 103, 70)])
    display_lines = ndimage.binary_dilation(centerlines)
    overlay = _paint_product(frame, region, display_lines, (240, 130, 66), records[:90], 'K')
    details = {'components': len(records), 'total_length_mm': round(sum(item['length_mm'] for item in records), 4),
               'dark_pixels': int(projections.sum()), 'support_pixels': int(support.sum()),
               'source_box': region.plain(), 'grout_excluded': excluded_mask is not None}
    return records, details, {'crack-traces.png': overlay, 'dark-response.png': encode_frame(diagnostics)}
