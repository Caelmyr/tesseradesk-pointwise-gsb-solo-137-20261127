from itertools import pairwise
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal

from .appearance import delta_e
from .geometry import segment_support
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, frame_from_rgb, heat_frame, integer,
    luma, make_overlay, masked_gaussian, measure_font, number, percentile_stats, points, rgb_lab, round_vector, sample_values,
    tag, valid_samples, values,
)


def _field_cells(region, rows, columns):
    columns_edges = np.rint(np.linspace(region.x0, region.x1, columns + 1)).astype(int)
    rows_edges = np.rint(np.linspace(region.y0, region.y1, rows + 1)).astype(int)
    if np.min(np.diff(columns_edges)) < 8 or np.min(np.diff(rows_edges)) < 8:
        raise WorkbenchError('A capture-quality cell needs at least 8 × 8 photograph pixels.')
    for row, (y0, y1) in enumerate(pairwise(rows_edges), 1):
        for col, (x0, x1) in enumerate(pairwise(columns_edges), 1):
            yield row, col, Box(int(x0), int(y0), int(x1), int(y1))


def capture_focus(frame, area, columns, rows, minimum_gradient, required_support, max_clipping):
    region = box(area, frame.shape, 16, 'Capture area')
    cols = integer(columns, 'Capture columns', 1, 30)
    rows = integer(rows, 'Capture rows', 1, 30)
    minimum = number(minimum_gradient, 'Minimum focus response', 0.1, 45)
    support_floor = number(required_support, 'Required evidence fraction', 0.15, 1)
    clipped_ceiling = number(max_clipping, 'Clipped pixel limit', 0.001, 1)
    luminance = luma(frame)
    gauss = masked_gaussian(luminance, frame.valid, 0.65)
    gy, gx = np.gradient(gauss)
    magnitude = np.hypot(gx, gy)
    focus_usable = ndimage.binary_erosion(frame.valid, iterations=2)
    clipped = (frame.rgb.max(axis=-1) >= 251) | (frame.rgb.min(axis=-1) <= 5)
    report = []
    base, draw, overlay = make_overlay(frame)
    for row, col, cell in _field_cells(region, rows, cols):
        valid = focus_usable[cell.slices]
        amount = int(valid.sum())
        values_array = magnitude[cell.slices][valid]
        ratio = amount / valid.size
        sharpness = float(np.percentile(values_array, 90)) if amount else None
        cell_clipping = float(clipped[cell.slices][valid].mean()) if amount else None
        reason = []
        if ratio < support_floor:
            reason.append('missing evidence')
        if sharpness is not None and sharpness < minimum:
            reason.append('weak focus')
        if cell_clipping is not None and cell_clipping > clipped_ceiling:
            reason.append('exposure clipping')
        status = 'review' if reason else 'pass'
        border = (252, 144, 73, 252) if reason else (106, 209, 173, 225)
        fill = (221, 102, 73, 62) if reason else None
        draw.rectangle((cell.x0, cell.y0, cell.x1 - 1, cell.y1 - 1), fill=fill, outline=border, width=1)
        label = f'{row}.{col}'
        if min(cell.width, cell.height) > 30:
            tag(draw, (cell.x0 + 5, cell.y0 + 5), label, size=11)
        report.append({'cell': label, 'box': cell.plain(), 'evidence': round(ratio, 4),
                       'gradient_p90': None if sharpness is None else round(sharpness, 4), 'clipped_fraction': None if cell_clipping is None else round(cell_clipping, 4),
                       'status': status, 'issues': reason})
    total_pass = sum(item['status'] == 'pass' for item in report)
    result = {'cells': len(report), 'passed': total_pass, 'review': len(report) - total_pass, 'box': region.plain(),
              'minimum_gradient': minimum, 'clipping_limit': clipped_ceiling}
    local_m = magnitude[region.slices]
    local_v = focus_usable[region.slices]
    chart = heat_frame(local_m, local_v, 0, max(minimum * 2, 1), [(23, 51, 55), (63, 138, 127), (248, 218, 128)])
    return report, result, {'capture-review.png': composite_overlay(base, overlay), 'sharp-edges.png': encode_frame(chart)}


def glare_search(frame, selection, minimum_luma, maximum_chroma, minimum_area, local_contrast):
    region = box(selection, frame.shape, 10, 'Glare search')
    cutoff = number(minimum_luma, 'Minimum glare brightness', 50, 255)
    chroma_cap = number(maximum_chroma, 'Glare chroma limit', 0, 155)
    min_area = integer(minimum_area, 'Minimum bright group', 3, 30000)
    contrast = number(local_contrast, 'Local contrast', 0, 100)
    block = Frame(frame.rgb[region.slices], frame.valid[region.slices])
    lum = luma(block)
    baseline = masked_gaussian(lum, block.valid, 7)
    enough_support = ndimage.uniform_filter(block.valid.astype(float), size=5) >= 0.6
    extreme = block.valid & enough_support & (lum >= cutoff) & (lum - baseline >= contrast)
    labs = rgb_lab(block.rgb[extreme])
    result = np.zeros(block.shape, dtype=bool)
    result[extreme] = np.hypot(labs[:, 1], labs[:, 2]) <= chroma_cap
    labels, parts = connected(result, min_area, connectivity=2)
    details = []
    base, draw, layer = make_overlay(frame)
    rgba = np.zeros((*block.shape, 4), dtype=np.uint8)
    rgba[np.isin(labels, [item['label'] for item in parts])] = [237, 168, 75, 160]
    layer.alpha_composite(Image.fromarray(rgba), (region.x0, region.y0))
    for part in parts[:200]:
        x0, y0, x1, y1 = part['box']
        offset = [x0 + region.x0, y0 + region.y0, x1 + region.x0, y1 + region.y0]
        sample = lum[y0:y1, x0:x1][labels[y0:y1, x0:x1] == part['label']]
        tag(draw, (offset[0] + 3, max(0, offset[1] - 14)), str(len(details) + 1), size=13)
        draw.rectangle(offset, outline=(235, 188, 83, 220), width=2)
        details.append({'patch': len(details) + 1, 'box': offset, 'pixels': part['area'], 'brightness': percentile_stats(sample), 'clipped': bool(np.max(sample) > 247)})
    summary = {'components': len(parts), 'shown': len(details), 'highlight_pixels': sum(item['area'] for item in parts),
               'search_supported': int(block.valid.sum()), 'source_box': region.plain()}
    return details, summary, composite_overlay(base, layer)


def edge_trace(frame, trail, tone, minimum_separation, contrast):
    vertices = points(trail, 'Scale strip', 2, 2, frame.shape)
    support = segment_support(frame, vertices)[0]
    if support['evidence'] < 0.70:
        raise WorkbenchError('Follow the marked scale through at least 70 percent visible photographic evidence.')
    start, end = vertices
    line_length = float(np.linalg.norm(end - start))
    if line_length < 25:
        raise WorkbenchError('Use a scale trace at least 25 photograph pixels long.')
    step = max(0.25, line_length / 10_000)
    locations = np.linspace(start, end, ceil(line_length / step) + 1)
    visible = valid_samples(frame.valid, locations[None])[0]
    intensity = sample_values(luma(frame), locations[None])[0]
    profile = masked_gaussian(intensity, visible, 1.1)
    if tone not in ('dark', 'light'):
        raise WorkbenchError('Choose dark or light ruler marks.')
    signal_values = (np.median(profile[visible]) - profile) if tone == 'dark' else (profile - np.median(profile[visible]))
    minimum_spacing = number(minimum_separation, 'Scanned tick spacing', 1, line_length / 2)
    threshold = number(contrast, 'Minimum tick contrast', 1, 180)
    peaks, responses = signal.find_peaks(np.where(visible, signal_values, -50), distance=max(1, int(minimum_spacing / step)), prominence=threshold)
    rows = []
    witnesses = []
    for i, index in enumerate(peaks):
        if index < 2 or index + 2 >= len(visible) or not visible[index - 2:index + 3].all():
            continue
        prominence = responses['prominences'][i]
        witnesses.append(locations[index])
        rows.append({'tick': len(rows) + 1, 'source_xy': round_vector(locations[index]), 'distance_px': round(float(index * line_length / (len(locations) - 1)), 4),
                     'contrast': round(float(prominence), 4)})
    return vertices, locations, profile, visible, rows, witnesses


def _scale_strip_chart(profile, valid, ticks, physical_distance):
    image = Image.new('RGB', (900, 355), (249, 242, 222))
    draw = ImageDraw.Draw(image)
    draw.text((22, 19), 'Photographed scale strip', font=measure_font(23), fill=(35, 62, 63))
    baseline = 285
    scale_start = 62
    max_plot = 850
    draw.line([(scale_start, baseline), (max_plot, baseline)], fill=(134, 151, 148), width=2)
    line_data = []
    for index, (sample, visible) in enumerate(zip(profile, valid)):
        x = scale_start + index * (max_plot - scale_start) / (len(profile) - 1)
        y = baseline - sample / 255 * 208
        if visible:
            line_data.append((x, y))
        else:
            if len(line_data) > 1:
                draw.line(line_data, fill=(48, 105, 103), width=2)
            line_data.clear()
    if len(line_data) > 1:
        draw.line(line_data, fill=(48, 105, 103), width=2)
    for item in ticks:
        x = scale_start + item['distance_px'] * (max_plot - scale_start) / physical_distance
        draw.line([(x, 61), (x, baseline)], fill=(222, 153, 68), width=1)
        draw.text((x - 5, baseline + 7), str(item['tick']), font=measure_font(10), fill=(120, 95, 70))
    draw.text((scale_start, baseline + 35), 'Numbered peaks are supported ruler ticks', font=measure_font(14), fill=(80, 104, 95))
    return encode_image(image)


def ruler_quality(frame, trail, tone, minimum_separation, contrast, tick_length_mm):
    scale_mark = number(tick_length_mm, 'Known distance between ruler ticks', 0.1, 5000)
    vertices, locations, profile, visible, rows, witnesses = edge_trace(frame, trail, tone, minimum_separation, contrast)
    if len(rows) < 3:
        raise WorkbenchError('At least three isolated ticks are needed to examine scale consistency.')
    distances = [float(np.linalg.norm(second - first)) for first, second in pairwise(witnesses)]
    middle = float(np.median(distances))
    base, draw, blank = make_overlay(frame)
    draw.line([tuple(pair) for pair in vertices], fill=(119, 206, 176, 220), width=2)
    for index, (x, y) in enumerate(witnesses):
        if index:
            gap_px = distances[index - 1]
            rows[index]['previous_tick_px'] = round(gap_px, 4)
            rows[index]['mm_per_pixel'] = round(scale_mark / gap_px, 7)
            rows[index]['irregular'] = abs(gap_px - middle) > middle * 0.18
        color = (230, 112, 79, 255) if rows[index].get('irregular', False) else (246, 215, 132, 255)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=(38, 60, 57, 255))
        tag(draw, (x + 3, y - 14), str(index + 1), size=11)
    span = float(np.linalg.norm(vertices[1] - vertices[0]))
    details = {'tick_count': len(rows), 'nominal_mm_per_px': round(scale_mark / middle, 8), 'median_spacing_px': round(middle, 5),
               'spacing_p10_p90': percentile_stats(distances), 'irregular_gaps': sum(item.get('irregular', False) for item in rows),
               'trace_evidence': round(float(visible.mean()), 5), 'physical_spacing_mm': scale_mark}
    return rows, details, {'tick-review.png': composite_overlay(base, blank), 'strip-profile.png': _scale_strip_chart(profile, visible, rows, span)}


def inspect_samples(frame, requested, accept_difference):
    tolerance = number(accept_difference, 'Similarity limit', 0.2, 65)
    requests = values(requested, 'Quality-control patches', 2, 20)
    observations = []
    base, draw, blank = make_overlay(frame)
    for index, value in enumerate(requests, 1):
        area = box(value, frame.shape, 4, f'Patch {index}')
        visible = frame.valid[area.slices]
        data = frame.rgb[area.slices][visible]
        if len(data) < 9:
            raise WorkbenchError(f'Patch {index} contains too little valid evidence.')
        lab = rgb_lab(data[::max(1, len(data) // 80_000)])
        median = np.median(lab, axis=0)
        spread = percentile_stats(delta_e(lab, median))
        observations.append({'patch': index, 'box': area.plain(), 'lab': round_vector(median), 'spread_de00': spread, 'visible': round(float(visible.mean()), 4)})
    values_array = np.array([item['lab'] for item in observations])
    distances = delta_e(values_array, values_array[0])
    for item, difference in zip(observations, distances):
        item['delta_to_first'] = round(float(difference), 4)
        item['status'] = 'within-reference' if difference <= tolerance else 'review'
        colour = (93, 192, 166, 235) if difference <= tolerance else (235, 150, 76, 246)
        draw.rectangle(item['box'], outline=colour, width=3)
        tag(draw, (item['box'][0] + 3, max(0, item['box'][1] - 14)), str(item['patch']), size=12)
    detail = {'reference_patch': 1, 'count': len(observations), 'tolerance': tolerance, 'reviews': sum(item['status'] == 'review' for item in observations)}
    return observations, detail, composite_overlay(base, blank)
