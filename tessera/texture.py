from itertools import pairwise
from math import atan2, degrees, hypot

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal

from .condition import line_footprint, section_chart
from .imaging import (
    Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, frame_from_rgb,
    heat_frame, integer, lengths, luma, make_overlay, masked_gaussian, measure_font, number, percentile_stats,
    points, polygon_mask, rgb_lab, round_vector, sample_values, tag, valid_samples, validate_polygon, values,
)


def _band_energy(frame, region, smoothing):
    gray = luma(Frame(frame.rgb[region.slices], frame.valid[region.slices]))
    evidence = frame.valid[region.slices]
    blur = masked_gaussian(gray, evidence, smoothing)
    hy, hx = np.gradient(blur)
    allowed = ndimage.binary_erosion(evidence, iterations=2)
    return gray, allowed, hx, hy


def _direction_stats(gx, gy):
    energy_x = float(np.mean(gx * gx))
    energy_y = float(np.mean(gy * gy))
    cross = float(np.mean(gx * gy))
    principal = 0.5 * np.degrees(np.arctan2(2 * cross, energy_x - energy_y))
    energy = energy_x + energy_y
    coherence = hypot(energy_x - energy_y, 2 * cross) / max(energy, 1e-9)
    return (principal + 90) % 180, coherence, np.sqrt(energy)


def texture_regions(frame, rectangles, smoothing, minimum_coherence):
    scale = number(smoothing, 'Texture detail radius', 0.45, 10)
    threshold = number(minimum_coherence, 'Minimum directional coherence', 0.03, 1)
    layers = values(rectangles, 'Texture samples', 1, 35)
    descriptors = []
    base, draw, blank = make_overlay(frame)
    for index, item in enumerate(layers, 1):
        area = box(item, frame.shape, minimum=15, name=f'Texture sample {index}')
        gray, allowed, gx, gy = _band_energy(frame, area, scale)
        if allowed.sum() < 16:
            raise WorkbenchError(f'Texture sample {index} needs at least sixteen supported pixels.')
        angle, coherent, strength = _direction_stats(gx[allowed], gy[allowed])
        luminance = percentile_stats(gray[allowed], 3)
        result = {'sample': f'T{index}', 'box': area.plain(), 'angle_deg': round(float(angle), 3) if coherent >= threshold else None,
                  'coherence': round(float(coherent), 4), 'gradient_strength': round(float(strength), 4), 'tone': luminance,
                  'valid_samples': int(allowed.sum()), 'status': 'directional' if coherent >= threshold else 'scattered'}
        descriptors.append(result)
        draw.rectangle(area.plain(), outline=(239, 221, 152, 218), width=2)
        center = np.array([(area.x0 + area.x1) / 2, (area.y0 + area.y1) / 2])
        if coherent >= threshold:
            bearing = np.radians(angle)
            vector = np.array([np.cos(bearing), np.sin(bearing)]) * (min(area.width, area.height) * 0.34)
            draw.line([tuple(center - vector), tuple(center + vector)], fill=(94, 221, 183, 236), width=3)
        tag(draw, (area.x0 + 5, area.y0 + 5), result['sample'], size=12)
    return descriptors, {'samples': len(descriptors), 'directional': sum(item['status'] == 'directional' for item in descriptors), 'minimum_coherence': threshold}, composite_overlay(base, blank)


EMBOSS_SLOT_OFFSET = 30.0
EMBOSS_HALF_TURN = 180.0


def _half_turn_difference(first, second):
    gap = abs((first - second) % EMBOSS_HALF_TURN)
    return min(gap, EMBOSS_HALF_TURN - gap)


def _shortest_arc_midpoint(angles):
    ordered = sorted(value % EMBOSS_HALF_TURN for value in angles)
    best_start, best_span = ordered[0], EMBOSS_HALF_TURN
    for start in ordered:
        span = max((value - start) % EMBOSS_HALF_TURN for value in ordered)
        if span < best_span - 1e-12:
            best_start, best_span = start, span
    return (best_start + best_span / 2) % EMBOSS_HALF_TURN, best_span


def _slot_plan(directions, slot_b):
    """Chassis bearing for one fixed slot pattern and its per-piece deviations.

    With the slot order held fixed, each B-slot original direction is reduced by
    the 30° clockwise extra turn. The midpoint of the shortest half-turn arc
    enclosing those reduced directions gives the least-deviation chassis setting.
    """
    reduced = [value - (EMBOSS_SLOT_OFFSET if slot_b[index] else 0)
               for index, value in enumerate(directions)]
    bearing, span = _shortest_arc_midpoint(reduced)
    deviations = [_half_turn_difference((bearing + (EMBOSS_SLOT_OFFSET if slot_b[index] else 0)) % EMBOSS_HALF_TURN, value)
                  for index, value in enumerate(directions)]
    return bearing, span, deviations


def _slot_switches(pattern):
    return sum(pattern[index] != pattern[index - 1] for index in range(1, len(pattern)))


def _candidate_plans(directions):
    """Every slot pattern reachable with at most one slot change, in sheet order."""
    plans = []
    for mask in range(1 << len(directions)):
        pattern = [bool(mask >> index & 1) for index in range(len(directions))]
        if _slot_switches(pattern) > 1:
            continue
        bearing, span, deviations = _slot_plan(directions, pattern)
        plans.append({'slots': ['B' if used else 'A' for used in pattern], 'slot_b': pattern, 'bearing': bearing, 'arc': span,
                      'deviations': deviations, 'maximum': max(deviations), 'switches': _slot_switches(pattern)})
    return plans


def _emboss_signature(plan, limit):
    """Lower is better: fewest slot changes, then smallest worst deviation, then tighter spread."""
    return (plan['switches'], round(plan['maximum'], 6) > limit, round(plan['maximum'], 6),
            round(sum(plan['deviations']), 6), plan['bearing'])


def emboss_schedule(frame, rectangles, smoothing, minimum_coherence, limit, tolerance):
    """Read four original glaze directions and sign the least-stop emboss trial sheet."""
    scale = number(smoothing, 'Texture detail radius', 0.45, 10)
    threshold = number(minimum_coherence, 'Minimum directional coherence', 0.03, 1)
    ceiling = number(limit, 'Maximum allowed deviation', 0.25, 90)
    recall_tolerance = number(tolerance, 'Verification tolerance', 0.25, 90)
    layers = values(rectangles, 'Original glaze boxes', 4, 4)
    readings, _, overlay = texture_regions(frame, layers, scale, threshold)
    rows = []
    unreliable = []
    for index, reading in enumerate(readings, 1):
        row = {'piece': index, 'sample': f'P{index}', 'box': reading['box'], 'original_angle_deg': reading['angle_deg'],
               'coherence': reading['coherence'], 'gradient_strength': reading['gradient_strength'],
               'reading': 'directional' if reading['angle_deg'] is not None else 'unreadable'}
        if reading['angle_deg'] is None:
            unreliable.append(f'P{index}')
        rows.append(row)
    details = {'pieces': len(rows), 'detail_radius': scale, 'minimum_direction_strength': threshold,
               'maximum_allowed_deviation': ceiling, 'verification_tolerance': recall_tolerance,
               'slot_offset_deg': EMBOSS_SLOT_OFFSET, 'half_turn_deg': EMBOSS_HALF_TURN,
               'unreadable_pieces': unreliable}
    artifacts = {'original-directions.png': overlay}
    if unreliable:
        details.update({'signed': False, 'verdict': 'unreadable', 'slot_order': None, 'slot_changes': None,
                        'chassis_bearing_deg': None, 'maximum_deviation_deg': None, 'last_piece_emboss_deg': None,
                        'shortest_arc_deg': None, 'acceptance': 'not signed'})
        for row in rows:
            row.update({'slot': None, 'emboss_deg': None, 'deviation_deg': None})
        title = 'Original glaze direction could not be read for ' + ', '.join(unreliable) + '.'
        artifacts['emboss-schedule.png'] = _emboss_sketch(rows, None, title)
        details['signed_sheet'] = title
        return rows, details, artifacts, title

    directions = [row['original_angle_deg'] for row in rows]
    plans = _candidate_plans(directions)
    passing = [plan for plan in plans if plan['maximum'] <= ceiling + 1e-9]
    if not passing:
        best = min(plans, key=lambda plan: _emboss_signature(plan, ceiling))
        details.update({'signed': False, 'verdict': 'over-limit', 'slot_order': best['slots'],
                        'slot_changes': best['switches'], 'chassis_bearing_deg': round(best['bearing'], 3),
                        'maximum_deviation_deg': round(best['maximum'], 3), 'last_piece_emboss_deg': None,
                        'shortest_arc_deg': round(best['arc'], 3), 'acceptance': 'not signed'})
        for row, slot, deviation in zip(rows, best['slots'], best['deviations']):
            row.update({'slot': slot, 'emboss_deg': round((best['bearing'] + (EMBOSS_SLOT_OFFSET if slot == 'B' else 0)) % EMBOSS_HALF_TURN, 3),
                        'deviation_deg': round(deviation, 3)})
        title = f'Every slot pattern exceeds the {ceiling:g}° deviation limit; best worst piece is {best["maximum"]:.2f}°.'
        artifacts['emboss-schedule.png'] = _emboss_sketch(rows, best, title)
        details['signed_sheet'] = title
        return rows, details, artifacts, title

    chosen = min(passing, key=lambda plan: _emboss_signature(plan, ceiling))
    alternatives = [{'slot_order': plan['slots'], 'slot_changes': plan['switches'],
                     'chassis_bearing_deg': round(plan['bearing'], 3), 'maximum_deviation_deg': round(plan['maximum'], 3)}
                    for plan in sorted(passing, key=lambda plan: _emboss_signature(plan, ceiling))]
    details.update({'signed': True, 'verdict': 'signed', 'slot_order': chosen['slots'], 'slot_changes': chosen['switches'],
                    'chassis_bearing_deg': round(chosen['bearing'], 3),
                    'maximum_deviation_deg': round(chosen['maximum'], 3),
                    'last_piece_emboss_deg': round((chosen['bearing'] + (EMBOSS_SLOT_OFFSET if chosen['slot_b'][-1] else 0)) % EMBOSS_HALF_TURN, 3),
                    'shortest_arc_deg': round(chosen['arc'], 3), 'acceptance': 'pending',
                    'alternative_sheets': alternatives})
    for row, slot, deviation in zip(rows, chosen['slots'], chosen['deviations']):
        row.update({'slot': slot, 'emboss_deg': round((chosen['bearing'] + (EMBOSS_SLOT_OFFSET if slot == 'B' else 0)) % EMBOSS_HALF_TURN, 3),
                    'deviation_deg': round(deviation, 3)})
    title = (f'{chosen["switches"]} slot change{"" if chosen["switches"] == 1 else "s"}; worst {chosen["maximum"]:.2f}° '
             f'within {ceiling:g}°; chassis {chosen["bearing"]:.2f}°.')
    artifacts['emboss-schedule.png'] = _emboss_sketch(rows, chosen, title)
    details['signed_sheet'] = title
    return rows, details, artifacts, title


def _emboss_sketch(rows, plan, caption):
    width, height = 980, 400
    paper = Image.new('RGB', (width, height), (248, 243, 226))
    draw = ImageDraw.Draw(paper)
    draw.text((28, 22), 'Four-piece glaze emboss trial', fill=(33, 55, 56), font=measure_font(28))
    draw.text((30, 62), caption, fill=(92, 92, 75), font=measure_font(17))
    left, top = 70, 118
    radius = 108
    draw.ellipse((left - radius, top - radius, left + radius, top + radius), outline=(150, 165, 152), width=3)
    draw.line((left - radius, top, left + radius, top), fill=(197, 205, 190), width=1)
    draw.line((left, top - radius, left, top + radius), fill=(197, 205, 190), width=1)
    draw.text((left + radius + 10, top - 10), '0°', fill=(120, 128, 112), font=measure_font(15))
    draw.text((left - 12, top - radius - 26), '90°', fill=(120, 128, 112), font=measure_font(15))
    colors = [(52, 121, 110), (219, 156, 71), (170, 86, 66), (75, 95, 133)]
    for index, row in enumerate(rows):
        if row.get('original_angle_deg') is None:
            continue
        bearing = np.radians(row['original_angle_deg'])
        tip = (left + radius * 0.72 * np.cos(bearing), top + radius * 0.72 * np.sin(bearing))
        draw.line(((left, top), tip), fill=(*colors[index % len(colors)],), width=3)
        draw.text((tip[0] + 4, tip[1] - 6), f'P{index + 1}', fill=(*colors[index % len(colors)],), font=measure_font(15))
    for index, row in enumerate(rows, 1):
        x = 320
        y = 108 + (index - 1) * 44
        draw.text((x, y), f'P{index}', fill=(38, 58, 58), font=measure_font(17))
        draw.text((x + 42, y), f'original {_fmt_angle(row.get("original_angle_deg"))}', fill=(60, 80, 76), font=measure_font(16))
        draw.text((x + 232, y), f'slot {row.get("slot") or "—"}', fill=(60, 80, 76), font=measure_font(16))
        draw.text((x + 330, y), f'press {_fmt_angle(row.get("emboss_deg"))}', fill=(60, 80, 76), font=measure_font(16))
        draw.text((x + 480, y), f'off {_fmt_angle(row.get("deviation_deg"))}', fill=(60, 80, 76), font=measure_font(16))
    if plan is not None:
        draw.text((320, 108 + len(rows) * 44 + 12), f'Chassis bearing {_fmt_angle(plan["bearing"])}',
                  fill=(33, 55, 56), font=measure_font(18))
        draw.text((320, 108 + len(rows) * 44 + 38), f'{plan["switches"]} slot change(s) · worst {plan["maximum"]:.2f}°',
                  fill=(92, 92, 75), font=measure_font(16))
    return encode_image(paper)


def _fmt_angle(value):
    return '—' if value is None else f'{value:.2f}°'


def _recall_boxes(frame):
    """The re-shoot is read across the whole frame, as the original reader's first line."""
    return [[0, 0, frame.width, frame.height]]


def emboss_recall(frame, smoothing, minimum_coherence, signed_angle, tolerance):
    """Read the re-shoot's first line and check the half-turn difference to the signed last-piece angle."""
    scale = number(smoothing, 'Texture detail radius', 0.45, 10)
    threshold = number(minimum_coherence, 'Minimum directional coherence', 0.03, 1)
    expected = number(signed_angle, 'Signed last piece angle', 0, 360) % EMBOSS_HALF_TURN
    slack = number(tolerance, 'Verification tolerance', 0.25, 90)
    readings = texture_regions(frame, _recall_boxes(frame), scale, threshold)[0]
    rows = []
    for reading in readings:
        observed = reading['angle_deg']
        difference = None if observed is None else _half_turn_difference(observed, expected)
        verified = difference is not None and difference <= slack + 1e-9
        rows.append({'line': reading['sample'], 'box': reading['box'], 'observed_angle_deg': observed,
                     'signed_edge_deg': round(expected, 3), 'difference_deg': None if difference is None else round(difference, 3),
                     'coherence': reading['coherence'], 'tolerance_deg': round(slack, 3),
                     'status': 'verified' if verified else 'unreadable' if observed is None else 'out-of-tolerance'})
    readable = next((row for row in rows if row['observed_angle_deg'] is not None), None)
    if readable is None:
        detail = 'The re-shoot has no readable glaze direction.'
    elif readable['status'] == 'verified':
        detail = f'Read {readable["observed_angle_deg"]:.2f}°; {readable["difference_deg"]:.2f}° from the signed edge, within {slack:g}°.'
    else:
        detail = (f'Read {readable["observed_angle_deg"]:.2f}°; {readable["difference_deg"]:.2f}° from the signed edge, '
                  f'exceeds {slack:g}°.')
    return rows, detail


def _roughness_blocks(frame, area, filter_radius, window):
    pixels, allowed, gx, gy = _band_energy(frame, area, filter_radius)
    magnitude = np.hypot(gx, gy)
    support = ndimage.uniform_filter(allowed.astype(float), size=window, mode='constant')
    average = ndimage.uniform_filter(np.where(allowed, magnitude, 0), size=window, mode='constant')
    mean_gradient = np.divide(average, support, out=np.zeros_like(average), where=support > 0.25)
    intensity = ndimage.uniform_filter(np.where(allowed, pixels, 0), size=window, mode='constant')
    means = np.divide(intensity, support, out=np.zeros_like(intensity), where=support > 0.25)
    squared = ndimage.uniform_filter(np.where(allowed, pixels ** 2, 0), size=window, mode='constant')
    moment = np.divide(squared, support, out=np.zeros_like(squared), where=support > 0.25)
    contrast = np.sqrt(np.maximum(moment - means ** 2, 0))
    return support, mean_gradient, contrast


def surface_texture_map(frame, rectangle, threshold, smoothing, window, minimum_area):
    area = box(rectangle, frame.shape, 14, 'Texture region')
    size = integer(window, 'Texture neighborhood', 3, 121)
    lam = number(smoothing, 'Texture detail radius', .45, 14)
    cut = number(threshold, 'Mean gradient limit', .1, 60)
    minimum_area = integer(minimum_area, 'Minimum texture group', 3, 50_000)
    evidence, gradient, contrast = _roughness_blocks(frame, area, lam, size)
    supported = (evidence >= 0.66) & frame.valid[area.slices]
    observed = supported & (gradient >= cut)
    labels, regions = connected(observed, minimum_area, 2)
    shade = heat_frame(gradient, supported, 0, max(1, cut * 2.5), [(29, 52, 56), (59, 139, 125), (231, 188, 99), (245, 109, 69)])
    base, draw, blank = make_overlay(frame)
    rows = []
    for item in regions[:175]:
        x0, y0, x1, y1 = item['box']
        bound = (slice(y0, y1), slice(x0, x1))
        mask = labels[bound] == item['label']
        rectangle = [x0 + area.x0, y0 + area.y0, x1 + area.x0, y1 + area.y0]
        tint = (240, 168, 98, 240)
        draw.rectangle(rectangle, outline=tint, width=2)
        label = f'T{len(rows) + 1}'
        tag(draw, [rectangle[0] + 5, rectangle[1] + 5], label, size=12)
        rows.append({'region': label, 'box': rectangle, 'area_px': item['area'], 'gradient': percentile_stats(gradient[bound][mask]),
                     'local_contrast': percentile_stats(contrast[bound][mask]), 'support': percentile_stats(evidence[bound][mask])})
    return rows, {'visible_pixels': int(supported.sum()), 'groups': len(regions), 'shown': len(rows), 'threshold': cut, 'window': size,
                  'selected_area': area.plain(), 'intensity_variation': percentile_stats(contrast[supported])}, {
        'texture-map.png': encode_frame(shade), 'textured-regions.png': composite_overlay(base, blank),
    }


def _signal_radial(gray, supported, window):
    if supported.mean() < .85:
        raise WorkbenchError('Texture frequency review needs at least 85 percent continuous image evidence.')
    if not 18 <= gray.shape[0] <= 870 or not 18 <= gray.shape[1] <= 870:
        raise WorkbenchError('Choose a texture frequency area between 18 and 870 pixels on either side.')
    correction = masked_gaussian(gray, supported, window)
    signal_values = np.where(supported, gray - correction, 0)
    centered = signal_values - signal_values[supported].mean()
    taper = np.hanning(gray.shape[0])[:, None] * np.hanning(gray.shape[1])[None, :]
    angular = np.fft.fftshift(np.fft.fft2(centered * taper))
    power = np.abs(angular) ** 2
    row = np.fft.fftshift(np.fft.fftfreq(gray.shape[0]))
    col = np.fft.fftshift(np.fft.fftfreq(gray.shape[1]))
    frequencies = np.hypot(row[:, None], col[None, :])
    return power, frequencies


def _freq_chart(plot_x, plot_y, peaks, caption):
    image = Image.new('RGB', (910, 338), (248, 242, 222))
    draw = ImageDraw.Draw(image)
    draw.text((22, 16), caption, fill=(34, 56, 57), font=measure_font(24))
    left, right, bottom, top = 48, 857, 278, 68
    draw.rectangle((left, top, right, bottom), outline=(136, 159, 146))
    normalize = np.maximum(plot_y, 1e-9)
    normalized = np.log10(normalize)
    zero = normalized.min()
    height = max(normalized.max() - zero, 1)
    position = [(float(left + x / max(plot_x) * (right - left)), float(bottom - (y - zero) / height * (bottom - top))) for x, y in zip(plot_x, normalized)]
    for index in peaks:
        x, y = position[index]
        draw.line([(x, bottom), (x, y)], fill=(235, 167, 85), width=2)
    if len(position) > 1:
        draw.line(position, fill=(50, 121, 110), width=2)
    draw.text((50, 301), 'Cycles per photograph pixel', font=measure_font(15), fill=(78, 99, 94))
    return encode_image(image)


def texture_frequency(frame, area_value, period_bounds, low_radius, max_results, mm_per_px):
    area = box(area_value, frame.shape, 18, 'Texture sample')
    window = number(low_radius, 'Background variation radius', 1, 90)
    minimum, maximum = values(period_bounds, 'Period range', 2, 2)
    lo = number(minimum, 'Shortest texture period', 2, 100)
    hi = number(maximum, 'Longest texture period', lo + 1, 220)
    count = integer(max_results, 'Texture periods to report', 1, 18)
    local = Frame(frame.rgb[area.slices], frame.valid[area.slices])
    power, radial = _signal_radial(luma(local), local.valid, window)
    bins = np.linspace(0, 0.5, 141)
    indices = np.digitize(radial, bins) - 1
    accept = (indices >= 0) & (indices < len(bins) - 1)
    weights = np.bincount(indices[accept], weights=power[accept], minlength=len(bins) - 1)
    populations = np.bincount(indices[accept], minlength=len(bins) - 1)
    reduced = np.divide(weights, populations, out=np.zeros_like(weights), where=populations > 0)
    centers = (bins[1:] + bins[:-1]) / 2
    allowed = (centers >= 1 / hi) & (centers <= 1 / lo)
    q = np.where(allowed, reduced, 0)
    limit = max(1e-5, np.percentile(q[allowed], 35) if allowed.any() else 0)
    peaks, _ = signal.find_peaks(q, prominence=limit)
    best = sorted(peaks, key=lambda index: -q[index])[:count]
    strength_ref = max(1, float(q.max()))
    rows = [{'peak': rank, 'frequency_per_px': round(float(centers[index]), 5), 'period_px': round(float(1 / centers[index]), 3),
             'period_mm': round(float(mm_per_px / centers[index]), 4), 'relative_energy': round(float(q[index] / strength_ref), 5)}
            for rank, index in enumerate(best, 1)]
    chart = _freq_chart(centers, q, best, 'Radial texture frequencies')
    preview = np.log1p(power)
    upper = max(1, float(np.percentile(preview, 98)))
    energy = heat_frame(preview, np.ones(power.shape, dtype=bool), 0, upper, [(25, 49, 55), (65, 128, 125), (241, 184, 84), (240, 123, 81)])
    return rows, {'peaks': len(rows), 'box': area.plain(), 'band_limits_px': [lo, hi], 'support': round(float(local.valid.mean()), 4)}, {
        'texture-frequency.png': chart, 'frequency-spectrum.png': encode_frame(energy),
    }


def chip_depth(frame, trace, scale, stride, reach, colour_tolerance, baseline_positions):
    from .appearance import delta_e
    source = points(trace, 'Original edge guide', 2, 55, frame.shape)
    step = number(stride, 'Edge sampling step', .1, 200)
    range_mm = number(reach, 'Edge sampling reach', .1, 160)
    tolerance = number(colour_tolerance, 'Glaze colour threshold', .1, 85)
    reference_nodes = points(baseline_positions, 'Intact glaze samples', 2, 26, frame.shape)
    sampled = sample_values(frame.rgb, reference_nodes[None, :, :])[0]
    if not valid_samples(frame.valid, reference_nodes[None, :, :]).all():
        raise WorkbenchError('Choose intact glaze on opaque image evidence.')
    original_color = np.median(rgb_lab(sampled), axis=0)
    stencil = line_footprint(source, scale, step, range_mm)
    raw = sample_values(frame.rgb, stencil.coordinates)
    evidence = valid_samples(frame.valid, stencil.coordinates)
    difference = delta_e(rgb_lab(raw), original_color)
    midpoint = int(np.argmin(np.abs(stencil.offsets)))
    base, draw, layer = make_overlay(frame)
    draw.line([tuple(pair) for pair in source], fill=(221, 228, 175, 215), width=2)
    states = []
    for i, (station, center, offsets, allowed, de) in enumerate(zip(stencil.stations, stencil.centers, stencil.coordinates, evidence, difference), 1):
        contiguous = np.logical_and.accumulate(allowed[midpoint:])
        right = np.where((de[midpoint:] <= tolerance) & contiguous)[0]
        if not allowed[midpoint]:
            state = 'unknown'
        elif not right.size and allowed[midpoint:].all():
            state = 'beyond review'
        elif not right.size:
            state = 'unknown'
        else:
            state = 'measured'
        nearest = int(right[0] + midpoint) if state == 'measured' else None
        edge_xy = offsets[nearest].tolist() if nearest is not None else None
        depth = float(stencil.offsets[nearest]) if nearest is not None else None
        if edge_xy and i % max(1, len(stencil.stations) // 170) == 0:
            display = [(float(center[0]), float(center[1])), tuple(edge_xy)]
            draw.line(display, fill=(244, 163, 78, 237) if depth > 0 else (105, 210, 172, 229), width=2)
        states.append({'station': i, 'station_mm': round(float(station), 4), 'reference_xy': round_vector(center, 4),
                       'glaze_xy': round_vector(edge_xy, 4) if edge_xy is not None else None, 'depth_mm': round(depth, 4) if depth is not None else None,
                       'reference_difference': round(float(de[nearest]), 4) if nearest is not None else None, 'status': state})
    stats = [row['depth_mm'] for row in states if row['depth_mm'] is not None]
    details = {'sections': len(states), 'measured': len(stats), 'depth_mm': percentile_stats(stats),
               'maximum_observed_depth': max(stats, default=None), 'distance_mm': round(float(stencil.stations[-1]), 4), 'tolerance': tolerance}
    plot = section_chart(states, 'depth_mm', 'mm', 0, 'Glaze loss from the original edge guide')
    return states, details, {'glaze-edge.png': composite_overlay(base, layer), 'chip-depth-chart.png': plot}
