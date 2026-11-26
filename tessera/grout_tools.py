from itertools import pairwise
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .condition import _band_locator, interval_summary, line_footprint, section_chart
from .imaging import (
    WorkbenchError, composite_overlay, encode_image, lengths, luma, make_overlay, measure_font, number, points,
    round_vector, sample_values, tag, valid_samples,
)


def evaluate_clearance(frame, geometry, scale, configuration):
    nodes = points(geometry, 'Planned strip path', 2, 52, frame.shape)
    width_mm = number(configuration.get('width', 4), 'Strip width', .1, 100)
    reach_mm = number(configuration.get('reach', 9), 'Half transect span', width_mm / 2 + .1, 160)
    stride_mm = number(configuration.get('step', 2), 'Section step', 0.1, 200)
    shift_mm = number(configuration.get('offset', 0), 'Fixed center offset', -reach_mm / 2, reach_mm / 2)
    max_joint = number(configuration.get('join_degrees', 45), 'Maximum strip turn', 0, 150)
    tone = configuration.get('tone', 'dark')
    if tone not in ('dark', 'light'):
        raise WorkbenchError('Choose dark or light grout evidence.')
    contrast = number(configuration.get('contrast', 12), 'Grout contrast', 1, 150)
    if abs(shift_mm) + width_mm / 2 >= reach_mm:
        raise WorkbenchError('Keep the strip and its fixed offset inside the transect.')
    footprint = line_footprint(nodes, scale, stride_mm, reach_mm)
    evidence = valid_samples(frame.valid, footprint.coordinates)
    colour = sample_values(luma(frame), footprint.coordinates)
    midpoint = np.argmin(np.abs(footprint.offsets))
    interpolator = np.arange(len(footprint.offsets))
    rows = []
    joins = []
    station_borders = np.r_[0, np.cumsum(lengths(nodes * scale))]
    directions = np.diff(nodes * scale, axis=0)
    for i, (incoming, leaving) in enumerate(pairwise(directions), 1):
        in_unit, out_unit = [vector / np.linalg.norm(vector) for vector in (incoming, leaving)]
        angle = float(np.degrees(np.arccos(np.clip(np.dot(in_unit, out_unit), -1, 1))))
        if angle > max_joint:
            joins.append({'corner': i + 1, 'position_mm': round(float(station_borders[i]), 4), 'angle_deg': round(angle, 4)})
    route_tint = {'clear': (109, 215, 179, 241), 'outside': (233, 99, 67, 244), 'unobserved': (244, 177, 70, 243)}
    base, draw, blank = make_overlay(frame)
    draw.line([tuple(item) for item in nodes], fill=(237, 221, 176, 233), width=1)
    near = shift_mm - width_mm / 2
    far = shift_mm + width_mm / 2
    strip_obs = (footprint.offsets >= near) & (footprint.offsets <= far)
    if not strip_obs.any():
        strip_obs[int(np.argmin(np.abs(footprint.offsets - shift_mm)))] = True
    for i, (station, support, observed, coordinates) in enumerate(zip(footprint.stations, evidence, colour, footprint.coordinates), 1):
        fit, raw_status = _band_locator(observed, support, midpoint, contrast, tone)
        left, right = (None, None)
        if fit:
            left, right = np.interp(fit[:2], interpolator, footprint.offsets)
        margin = None if fit is None else min(near - left, right - far)
        if not support[strip_obs].all() or raw_status in ('missing', 'open-edge'):
            status = 'unobserved'
        elif margin is None or margin < 0:
            status = 'outside'
        else:
            status = 'clear'
        bisect = np.column_stack([np.interp([near, far], footprint.offsets, coordinates[:, axis]) for axis in (0, 1)])
        if i % max(1, len(footprint.stations) // 170) == 0:
            draw.line([tuple(item) for item in bisect], fill=route_tint[status], width=2)
        rows.append({'section': i, 'station_mm': round(float(station), 4), 'center': round_vector(footprint.centers[i - 1]),
                     'supported': round(float(support[strip_obs].mean()), 4), 'wall_left_mm': None if left is None else round(float(left), 4),
                     'wall_right_mm': None if right is None else round(float(right), 4),
                     'remaining_room_mm': None if margin is None else round(float(margin), 4),
                     'open_width_mm': None if margin is None else round(float(right - left), 4), 'status': status,
                     'strip_footprint': round_vector(bisect, 4)})
    for join in joins:
        position = nodes[join['corner'] - 1]
        tag(draw, position + [5, 6], f'{join["angle_deg"]:.0f}° corner', size=11)
    length_mm = float(footprint.stations[-1])
    intervals = interval_summary(rows, length_mm)
    installable = all(item['status'] == 'clear' for item in rows) and not joins
    details = {'width_mm': width_mm, 'fixed_offset_mm': shift_mm, 'path_mm': round(length_mm, 4), 'sharp_corners': joins,
               'installable': installable, 'intervals': intervals, 'sampled_sections': len(rows), 'scale': list(scale),
               'points': nodes.tolist(), 'minimum_room_mm': min((item['remaining_room_mm'] for item in rows if item['remaining_room_mm'] is not None), default=None)}
    chart = section_chart(rows, 'open_width_mm', 'mm', width_mm, 'Dry fit: photographed opening and strip width')
    return rows, details, {'strip-dry-fit.png': composite_overlay(base, blank), 'strip-width-chart.png': chart}


def stripe_repair_plan(frame, clearance, maximum_length, relief_margin):
    design = clearance['details']
    if not design['installable']:
        raise WorkbenchError('A continuous dry-fit pass is required for a cutting list.')
    stock = number(maximum_length, 'Maximum available strip length', .1, 6000)
    relief = number(relief_margin, 'End allowance', 0, stock / 3)
    interval_span = stock - 2 * relief
    count = max(1, int(ceil(design['path_mm'] / interval_span)))
    if count > 100:
        raise WorkbenchError('Choose longer stock or make separate cutting lists of up to 100 pieces.')
    footprints = clearance['data_rows']
    sample_positions = [row['station_mm'] for row in footprints]
    station = np.linspace(0, design['path_mm'], count + 1)
    colors = [(235, 157, 75, 225), (103, 217, 184, 222), (159, 174, 240, 227)]
    center_line = np.asarray([row['center'] for row in footprints])
    base, draw, layer = make_overlay(frame)
    rows = []
    for index, (start, end) in enumerate(pairwise(station), 1):
        start_xy = [float(np.interp(start, sample_positions, center_line[:, axis])) for axis in (0, 1)]
        end_xy = [float(np.interp(end, sample_positions, center_line[:, axis])) for axis in (0, 1)]
        included = [footprint for footprint in footprints if start <= footprint['station_mm'] <= end]
        segments = [tuple(start_xy)] + [tuple(item['center']) for item in included] + [tuple(end_xy)]
        colour = colors[(index - 1) % len(colors)]
        draw.line(segments, fill=colour, width=3, joint='curve')
        tag(draw, tuple(segments[len(segments) // 2]), f'S{index} ({end - start:.1f} mm)', size=12)
        rows.append({'strip': index, 'starts_mm': round(float(start), 4), 'ends_mm': round(float(end), 4),
                     'install_mm': round(float(end - start), 4), 'cut_mm': round(float(end - start + 2 * relief), 4),
                     'start_source_xy': round_vector(start_xy, 4), 'end_source_xy': round_vector(end_xy, 4)})
    summary = {'manufacturing_lengths': count, 'join_count': count - 1, 'stock_max_mm': stock,
               'width_mm': design['width_mm'], 'end_allowance_mm': relief, 'using_fit': clearance['id']}
    return rows, summary, composite_overlay(base, layer)


def grout_colour_profile(frame, trace, scale, reach, step, expected):
    from .appearance import delta_e, rgb_hex
    from .imaging import color_tuple, rgb_lab
    vertices = points(trace, 'Mortar inspection path', 2, 45, frame.shape)
    strips = line_footprint(vertices, scale, number(step, 'Step', .1, 100), number(reach, 'Mortar band radius', .1, 70))
    rgba = sample_values(frame.rgb, strips.coordinates, order=1)
    usable = valid_samples(frame.valid, strips.coordinates)
    limit = rgb_lab(np.array(color_tuple(expected)))
    stats = []
    rows = []
    chart_source = rgba.copy()
    chart_source[~usable] = [30, 46, 47]
    for index, (station, rgb, visible, center) in enumerate(zip(strips.stations, rgba, usable, strips.centers), 1):
        if visible.sum() == 0:
            rows.append({'section': index, 'distance_mm': round(float(station), 4), 'xy': round_vector(center), 'evidence': 0.0,
                         'colour': None, 'difference': None})
            continue
        selected = rgb[visible]
        central = np.median(rgb_lab(selected), axis=0)
        difference = float(delta_e(central, limit))
        stats.append(difference)
        rows.append({'section': index, 'distance_mm': round(float(station), 4), 'xy': round_vector(center), 'evidence': round(float(visible.mean()), 4),
                     'colour': rgb_hex(np.rint(np.median(selected, axis=0))), 'difference': round(difference, 3)})
    source = Image.fromarray(chart_source.astype(np.uint8)).transpose(Image.Transpose.TRANSPOSE).resize((900, 120))
    panel = Image.new('RGB', (932, 211), (245, 239, 221))
    panel.paste(source, (16, 54))
    draw = ImageDraw.Draw(panel)
    draw.text((17, 14), 'Mortar colour across the photographed band', font=measure_font(22), fill=(37, 63, 62))
    draw.text((18, 182), '+0 mm', font=measure_font(14), fill=(66, 91, 89))
    draw.text((834, 182), f'{strips.stations[-1]:.1f} mm', font=measure_font(14), fill=(66, 91, 89))
    return rows, {'distance_mm': round(float(strips.stations[-1]), 4), 'samples': len(rows), 'compared': len(stats),
                  'median_de00': round(float(np.median(stats)), 4) if stats else None}, encode_image(panel)
