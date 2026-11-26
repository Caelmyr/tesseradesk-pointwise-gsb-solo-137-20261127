from dataclasses import dataclass
from itertools import pairwise
from math import ceil, floor, hypot

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal

from .appearance import delta_e, read_material_palette, rgb_hex
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, encode_image, flatten_valid, frame_from_rgb,
    integer, lab_rgb, luma, make_overlay, masked_gaussian, measure_font, number, percentile_stats, rgb_lab,
    round_vector, tag, values,
)


@dataclass(frozen=True)
class Grid:
    vertical: tuple[int, ...]
    horizontal: tuple[int, ...]
    source: str
    region: Box

    def cells(self):
        for row, (y0, y1) in enumerate(pairwise(self.horizontal), 1):
            for column, (x0, x1) in enumerate(pairwise(self.vertical), 1):
                yield row, column, Box(x0, y0, x1, y1)

    def metadata(self):
        return {
            'vertical': list(self.vertical), 'horizontal': list(self.horizontal), 'source': self.source,
            'box': self.region.plain(), 'columns': len(self.vertical) - 1, 'rows': len(self.horizontal) - 1,
        }


def manual_grid(frame, vertical, horizontal):
    def supports(items, extent, name):
        anchors = [integer(item, name, 0, extent) for item in values(items, name, 2, 72)]
        if any(right - left < 4 for left, right in pairwise(anchors)):
            raise WorkbenchError(f'{name} must be ordered and at least four pixels apart.')
        return tuple(anchors)
    xs = supports(vertical, frame.width, 'Vertical grout lines')
    ys = supports(horizontal, frame.height, 'Horizontal grout lines')
    if (len(xs) - 1) * (len(ys) - 1) > 900:
        raise WorkbenchError('Limit the inventory to 900 cells per run.')
    return Grid(xs, ys, 'manual', Box(xs[0], ys[0], xs[-1], ys[-1]))


def axis_grout_profile(frame, region, axis, tone, sigma):
    view = frame.rgb[region.slices]
    valid = frame.valid[region.slices]
    lum = np.einsum('ijk,k->ij', view, [0.2126, 0.7152, 0.0722])
    local = masked_gaussian(lum, valid, sigma)
    residual = (local - lum) if tone == 'dark' else (lum - local)
    supported_count = valid.sum(axis=axis)
    sums = np.where(valid, np.clip(residual, 0, 60), 0).sum(axis=axis)
    response = np.divide(sums, supported_count, out=np.zeros_like(sums), where=supported_count > 0)
    ratio = supported_count / valid.shape[axis]
    return response, ratio


def _period_candidates(series, earliest, latest):
    centered = series - np.median(series)
    correlation = signal.correlate(centered, centered, mode='full', method='fft')[len(series) - 1:]
    energies = np.sqrt(np.cumsum(centered ** 2))
    right_energy = np.sqrt(np.cumsum((centered ** 2)[::-1]))[::-1]
    shifts = np.arange(1, len(series))
    correlation[1:] = np.divide(correlation[1:], energies[len(series) - 1 - shifts] * right_energy[shifts],
                                out=np.zeros_like(correlation[1:]), where=energies[len(series) - 1 - shifts] * right_energy[shifts] > 1e-8)
    high = min(latest, len(series) // 2)
    if high <= earliest:
        raise WorkbenchError('The area is too short to see two intervals at this spacing.')
    local = correlation[earliest:high + 1]
    peaks, _ = signal.find_peaks(np.r_[local[0] - 0.01, local, local[-1] - 0.01])
    candidates = np.array([index + earliest - 1 for index in peaks if 1 <= index <= len(local)], dtype=np.int64)
    if len(candidates) == 0:
        candidates = np.array([earliest + int(np.argmax(local))])
    return [(int(index), float(correlation[index])) for index in sorted(candidates, key=lambda index: (-correlation[index], index))[:9]]


def _period_lines(series, ratio, period, min_support):
    supported = (ratio >= min_support) & np.isfinite(series)
    filtered = np.where(supported, series, 0)
    folded_scores = []
    for phase in range(period):
        path = filtered[phase::period]
        ratio_hits = supported[phase::period]
        folded_scores.append(float(path.sum() / max(1, int(ratio_hits.sum()))))
    chosen_phase = int(np.argmax(folded_scores))
    radius = max(2, min(12, int(period * 0.18)))
    marks = []
    for nominal in range(chosen_phase, len(series), period):
        low = max(0, nominal - radius)
        high = min(len(series), nominal + radius + 1)
        subset = np.where(supported[low:high], series[low:high], -np.inf)
        maximum = int(np.argmax(subset))
        if np.isfinite(subset[maximum]):
            marks.append(low + maximum)
    scores = [float(series[index]) for index in marks]
    return marks, float(np.median(scores)) if scores else 0.0


def _infer_axis(series, ratio, min_period, max_period, min_support):
    centered = np.where(ratio >= min_support, series, np.median(series))
    if np.std(centered) < 0.25:
        raise WorkbenchError('There is too little regular light-dark evidence. Enter grout lines by hand.')
    proposals = _period_candidates(centered, min_period, max_period)
    ranked = []
    for period, correlation in proposals:
        markers, contrast = _period_lines(series, ratio, period, min_support)
        if len(markers) < 3:
            continue
        row_score = contrast * max(0.01, correlation) * np.sqrt(len(markers))
        ranked.append((float(row_score), period, markers, contrast, correlation))
    if not ranked or max(item[0] for item in ranked) < 0.2:
        raise WorkbenchError('No stable grout period was found. Narrow the area or use manual lines.')
    ranked.sort(reverse=True)
    best = ranked[0]
    return best[2], [{'period_px': item[1], 'contrast': round(item[3], 3), 'correlation': round(item[4], 3),
                      'proposed_lines': len(item[2])} for item in ranked]


def infer_grid(frame, region, min_period, max_period, tone, min_support):
    lower = integer(min_period, 'Shortest spacing', 6, 500)
    upper = integer(max_period, 'Longest spacing', lower + 2, 650)
    support = number(min_support, 'Evidence coverage', 0.15, 1)
    if tone not in ('dark', 'light'):
        raise WorkbenchError('Choose dark or light grout evidence.')
    xs, x_ratio = axis_grout_profile(frame, region, 0, tone, max(1.5, lower / 5))
    ys, y_ratio = axis_grout_profile(frame, region, 1, tone, max(1.5, lower / 5))
    vertical, x_rank = _infer_axis(xs, x_ratio, lower, upper, support)
    horizontal, y_rank = _infer_axis(ys, y_ratio, lower, upper, support)
    coords_x = [region.x0 + value for value in vertical]
    coords_y = [region.y0 + value for value in horizontal]
    grid = manual_grid(frame, coords_x, coords_y)
    rows = [{**item, 'axis': axis, 'rank': index} for axis, search in (('vertical', x_rank), ('horizontal', y_rank))
            for index, item in enumerate(search, 1)]
    return Grid(grid.vertical, grid.horizontal, 'photographic contrast', grid.region), rows, profile_plot(xs, ys, vertical, horizontal)


def profile_plot(xs, ys, vertical, horizontal):
    chart = Image.new('RGB', (850, 405), (245, 239, 222))
    draw = ImageDraw.Draw(chart)
    for index, (caption, samples, marks, color) in enumerate((('Vertical grout responses', xs, vertical, (21, 92, 91)),
                                                              ('Horizontal grout responses', ys, horizontal, (160, 76, 53)))):
        top = 12 + index * 194
        draw.text((14, top), caption, fill=(30, 50, 56), font=measure_font(18))
        low = top + 162
        high = top + 34
        draw.line([(16, low), (826, low)], fill=(116, 136, 132), width=1)
        dy = max(1, np.max(samples))
        positions = [(16 + i * 810 / max(1, len(samples) - 1), low - v * (low - high) / dy) for i, v in enumerate(samples)]
        for mark in marks:
            x = positions[mark][0]
            draw.line([(x, high), (x, low)], fill=(209, 181, 105), width=1)
        draw.line(positions, fill=color, width=2)
    return encode_image(chart)


def draw_grid(frame, grid, snapshots=None):
    base, draw, blank = make_overlay(frame)
    for x in grid.vertical:
        draw.line([(x, grid.horizontal[0]), (x, grid.horizontal[-1])], fill=(255, 211, 128, 225), width=2)
    for y in grid.horizontal:
        draw.line([(grid.vertical[0], y), (grid.vertical[-1], y)], fill=(255, 211, 128, 225), width=2)
    if snapshots is not None:
        for row in snapshots:
            x0, y0, x1, y1 = row['box']
            if row['status'] == 'uncertain':
                draw.rectangle((x0 + 2, y0 + 2, x1 - 2, y1 - 2), fill=(219, 79, 58, 85))
            elif row.get('material') and row['status'] == 'match':
                draw.ellipse((x1 - 11, y0 + 4, x1 - 4, y0 + 11), fill=(85, 213, 182, 255))
            if min(x1 - x0, y1 - y0) >= 24:
                tag(draw, (x0 + 6, y0 + 7), row['id'], size=10)
    return composite_overlay(base, blank)


def _inclusive_inner(area, inset):
    dx = min((area.width - 2) // 2, int(round(area.width * inset)))
    dy = min((area.height - 2) // 2, int(round(area.height * inset)))
    return Box(area.x0 + dx, area.y0 + dy, area.x1 - dx, area.y1 - dy)


def inventory_cells(frame, grid, inset, min_support, palette_value, tolerance, millimeter_x, millimeter_y):
    inner_padding = number(inset, 'Tile edge inset', 0, 0.42)
    min_cover = number(min_support, 'Tile evidence fraction', 0.05, 1)
    threshold = number(tolerance, 'Material acceptance ΔE00', 0.5, 60)
    palette = read_material_palette(palette_value) if palette_value else []
    labs = np.stack([item.lab for item in palette]) if palette else None
    rows = []
    aggregates = {}
    for row, column, tile in grid.cells():
        trim = _inclusive_inner(tile, inner_padding)
        tile_valid = frame.valid[trim.slices]
        cover_fraction = float(tile_valid.mean())
        tile_samples = flatten_valid(frame.rgb[trim.slices], tile_valid, limit=3500)
        tile_id = f'{row}.{column}'
        item = {'id': tile_id, 'row': row, 'column': column, 'box': tile.plain(), 'sample_box': trim.plain(),
                'evidence': round(cover_fraction, 4), 'width_mm': round(tile.width * millimeter_x, 3),
                'height_mm': round(tile.height * millimeter_y, 3), 'status': 'uncertain', 'material': None, 'delta_e': None}
        if cover_fraction >= min_cover and len(tile_samples) >= 6:
            sample_lab = rgb_lab(tile_samples)
            central = np.median(sample_lab, axis=0)
            item.update({'hex': rgb_hex(np.rint(lab_rgb(central))), 'lab': round_vector(central),
                         'colour_spread': round(float(np.median(delta_e(sample_lab, central))), 3), 'status': 'observed'})
            if labs is not None:
                distance = delta_e(labs, central)
                nearest = int(np.argmin(distance))
                item.update({'material': palette[nearest].name, 'delta_e': round(float(distance[nearest]), 3),
                             'status': 'match' if distance[nearest] <= threshold else 'review'})
        aggregates[item['status']] = aggregates.get(item['status'], 0) + 1
        rows.append(item)
    return rows, {'grid': grid.metadata(), 'counts': aggregates, 'tile_count': len(rows), 'minimum_evidence': min_cover}, draw_grid(frame, grid, rows)


def material_grid(rows, palette):
    count_by_material = {}
    observed = [item for item in rows if item['status'] in ('match', 'review')]
    for value in observed:
        if value['material'] not in count_by_material:
            count_by_material[value['material']] = [0, 0, [], 0.0]
        entry = count_by_material[value['material']]
        entry[0 if value['status'] == 'match' else 1] += 1
        entry[2].append(value['delta_e'])
        entry[3] += value['width_mm'] * value['height_mm']
    resolved = []
    for item in palette:
        accepted, review, distance, area = count_by_material.get(item.name, (0, 0, [], 0))
        resolved.append({'material': item.name, 'hex': rgb_hex(item.rgb), 'matched_tiles': accepted,
                         'review_tiles': review, 'apparent_area_mm2': round(area, 2), 'delta_e': percentile_stats(distance)})
    return resolved


def map_grout_mask(frame, grid, width):
    total_width = integer(width, 'Grout review band', 1, 60)
    width_before = total_width // 2
    width_after = total_width - width_before
    region = grid.region
    mask = np.zeros(frame.shape, dtype=bool)
    for x in grid.vertical:
        mask[region.y0:region.y1, max(0, x - width_before):min(frame.width, x + width_after)] = True
    for y in grid.horizontal:
        mask[max(0, y - width_before):min(frame.height, y + width_after), region.x0:region.x1] = True
    return mask & frame.valid


def classify_fill_evidence(frame, grid, width, colour, tolerance, evidence_fraction):
    colour_lab = rgb_lab(np.asarray(colour))
    tolerance = number(tolerance, 'Mortar colour tolerance', 0.5, 70)
    support = number(evidence_fraction, 'Min band evidence', 0.05, 1)
    width = integer(width, 'Band half-width', 1, 30)
    rows = []
    base, draw, blank = make_overlay(frame)
    for direction, marks, breaks in (('vertical', grid.vertical, grid.horizontal), ('horizontal', grid.horizontal, grid.vertical)):
        for mark_index, mark in enumerate(marks, 1):
            for start_index, (start, stop) in enumerate(pairwise(breaks), 1):
                low, high = start + min(width, 3), stop - min(width, 3)
                if high <= low:
                    continue
                if direction == 'vertical':
                    region = Box(max(0, mark - width), low, min(frame.width, mark + width + 1), high)
                    line = [(mark, low), (mark, high)]
                else:
                    region = Box(low, max(0, mark - width), high, min(frame.height, mark + width + 1))
                    line = [(low, mark), (high, mark)]
                valid = frame.valid[region.slices]
                fraction = float(valid.mean())
                samples = flatten_valid(frame.rgb[region.slices], valid)
                approved = float((delta_e(rgb_lab(samples), colour_lab) < tolerance).mean()) if len(samples) else None
                state = 'missing' if fraction < support else 'clear' if approved is not None and approved >= 0.45 else 'review'
                tint = {'clear': (87, 181, 145, 190), 'review': (244, 148, 78, 240), 'missing': (230, 83, 73, 245)}[state]
                draw.line(line, fill=tint, width=3)
                rows.append({'direction': direction, 'line': mark_index, 'section': start_index, 'box': region.plain(),
                             'evidence': round(fraction, 4), 'expected_grout_fraction': None if approved is None else round(approved, 4),
                             'status': state})
    return rows, {'sections': len(rows), 'review_sections': sum(item['status'] != 'clear' for item in rows)}, composite_overlay(base, blank)


def nearest_tile(rows, coordinate):
    x, y = coordinate
    for row in rows:
        x0, y0, x1, y1 = row['box']
        if x0 <= x < x1 and y0 <= y < y1:
            return row
    return None


def grid_completion_sheet(rows, width, height, title):
    side = 39
    margins = 38
    canvas = Image.new('RGB', (margins * 2 + width * side, margins * 2 + height * side), (250, 246, 233))
    draw = ImageDraw.Draw(canvas)
    draw.text((margins, 11), title, font=measure_font(18), fill=(34, 54, 53))
    for snapshot in rows:
        x = margins + (snapshot['column'] - 1) * side
        y = margins + (snapshot['row'] - 1) * side
        colour = snapshot.get('hex', '#aab0a4')
        draw.rectangle((x, y, x + side - 2, y + side - 2), fill=colour, outline=(79, 97, 91), width=1)
        if snapshot['status'] == 'uncertain':
            draw.line([(x + 5, y + 5), (x + side - 7, y + side - 7)], fill=(119, 53, 43), width=2)
            draw.line([(x + side - 7, y + 5), (x + 5, y + side - 7)], fill=(119, 53, 43), width=2)
        draw.text((x + 3, y + side - 14), snapshot['id'], font=measure_font(9), fill=(248, 243, 228), stroke_width=1, stroke_fill=(32, 46, 44))
    return encode_image(canvas)
