from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .imaging import (
    Box, Frame, WorkbenchError, composite_overlay, encode_frame, encode_image, frame_from_rgb, lengths, make_overlay,
    measure_font, number, points, polygon_area, polygon_clip_rect, polygon_mask, round_vector, string,
    tag, validate_polygon, values,
)


@dataclass(frozen=True)
class Zone:
    name: str
    vertices: np.ndarray
    box: Box
    footprint: np.ndarray
    evidence: np.ndarray


def mark_zones(frame, areas):
    recipes = values(areas, 'Repair zones', 1, 25)
    zones = []
    names = set()
    for index, row in enumerate(recipes, 1):
        if not isinstance(row, dict):
            raise WorkbenchError('Each zone needs a name and an outline.')
        label = string(row.get('name', f'Zone {index}'), 'Repair zone', 48)
        if label.casefold() in names:
            raise WorkbenchError('Give each repair zone a unique name.')
        names.add(label.casefold())
        coordinates = validate_polygon(points(row.get('polygon'), label, 3, 66, frame.shape), label)
        low = np.floor(coordinates.min(axis=0)).astype(int)
        high = np.ceil(coordinates.max(axis=0)).astype(int) + 1
        region = Box(int(low[0]), int(low[1]), min(frame.width, int(high[0])), min(frame.height, int(high[1])))
        shape = polygon_mask((region.height, region.width), coordinates - low)
        if shape.sum() < 5:
            raise WorkbenchError('Choose a repair zone of at least five pixels.')
        zones.append(Zone(label, coordinates, region, shape, shape & frame.valid[region.slices]))
    return zones


def _local_cut(zone, start, stop):
    box_a = zone.box
    xmin = max(box_a.x0, start[0])
    ymin = max(box_a.y0, start[1])
    xmax = min(box_a.x1, stop[0])
    ymax = min(box_a.y1, stop[1])
    if xmin >= xmax or ymin >= ymax:
        return None
    return Box(xmin, ymin, xmax, ymax)


def _point_coverage(vertices, positions):
    x, y = np.moveaxis(positions, -1, 0)
    inside = np.zeros(x.shape, dtype=bool)
    for (ax, ay), (bx, by) in pairwise(np.vstack([vertices, vertices[0]])):
        if abs(by - ay) < 1e-10:
            continue
        intercept = ax + (bx - ax) * (y - ay) / (by - ay)
        crossing = ((y < ay) != (y < by)) & (x < intercept)
        inside ^= crossing
    return inside


def _mark_assignment(zone, mark):
    geometry = mark['geometry']
    vertices = np.asarray(geometry['coordinates'])
    if geometry['kind'] == 'pin':
        return 1.0 if _point_coverage(zone.vertices, vertices)[0] else 0.0
    if geometry['kind'] == 'outline':
        region = _local_cut(zone, np.floor(vertices.min(axis=0)).astype(int), np.ceil(vertices.max(axis=0)).astype(int) + 1)
        if not region:
            return 0.0
        relative = [region.x0, region.y0]
        observed = polygon_mask((region.height, region.width), vertices - relative)
        box_z = zone.box
        ys = slice(region.y0 - box_z.y0, region.y1 - box_z.y0)
        xs = slice(region.x0 - box_z.x0, region.x1 - box_z.x0)
        overlap = observed & zone.footprint[ys, xs]
        # The uncut mask estimates total observed area for consistent boundary accounting.
        origin = np.floor(vertices.min(axis=0)).astype(int)
        width, height = np.ceil(vertices.max(axis=0) - origin).astype(int) + 1
        total = polygon_mask((height, width), vertices - origin).sum()
        return float(overlap.sum() / max(total, 1))
    overall = 0.0
    admitted = 0.0
    for start, end in pairwise(vertices):
        distance = float(np.linalg.norm(end - start))
        if distance == 0:
            continue
        samples = max(2, min(9000, int(ceil(distance * 2))))
        coords = start + (end - start) * ((np.arange(samples) + 0.5) / samples)[:, None]
        admitted += distance * _point_coverage(zone.vertices, coords).mean()
        overall += distance
    return float(admitted / max(overall, 1e-8))


def conditions_by_zone(frame, regions, marks, scale, coverage_limit):
    zones = mark_zones(frame, regions)
    threshold = number(coverage_limit, 'Zone evidence fraction', 0.05, 1)
    pixel_area = scale[0] * scale[1]
    base, draw, layer = make_overlay(frame)
    rows = []
    active_marks = [item for item in marks if item['status'] != 'closed']
    summaries = []
    for zone in zones:
        ratio = float(zone.evidence.sum() / zone.footprint.sum())
        owned = []
        for item in active_marks:
            bounded = _mark_assignment(zone, item)
            if bounded <= 0:
                continue
            owned.append(item)
            rows.append({'zone': zone.name, 'kind': item['category'], 'priority': item['priority'], 'state': item['status'],
                         'finding': item['label'], 'finding_id': item['id'], 'fraction_inside': round(bounded, 4)})
        state = 'needs-photo' if ratio < threshold else 'urgent' if any(item['priority'] == 'urgent' for item in owned) else 'monitor' if owned else 'clear'
        hue = {'needs-photo': (250, 191, 85, 248), 'urgent': (236, 112, 78, 245), 'monitor': (134, 178, 213, 245), 'clear': (104, 226, 182, 237)}[state]
        draw.polygon([tuple(item) for item in zone.vertices], fill=(*hue[:3], 32), outline=hue, width=3)
        tag(draw, zone.vertices.mean(axis=0), zone.name, fill=hue, size=13)
        histogram = Counter(item['category'] for item in owned)
        stage = {'zone': zone.name, 'geometry': zone.vertices.tolist(), 'evidence': round(ratio, 5), 'needs_photo': ratio < threshold,
                 'status': state, 'condition_count': len(owned), 'category_counts': dict(histogram),
                 'available_area_mm2': round(float(zone.evidence.sum() * pixel_area), 3),
                 'total_area_mm2': round(abs(polygon_area(zone.vertices * scale)), 3)}
        summaries.append(stage)
    details = {'zones': summaries, 'included_marks': len(active_marks), 'zone_count': len(zones),
               'requires_second_photo': sum(row['needs_photo'] for row in summaries), 'groups': dict(Counter(row['status'] for row in summaries))}
    return rows, details, composite_overlay(base, layer)


def _intersect_tile(zone, tile):
    lower_x, lower_y, upper_x, upper_y = tile['box']
    intersect = _local_cut(zone, [lower_x, lower_y], [upper_x, upper_y])
    if intersect is None:
        return None
    z = zone.box
    within = (slice(intersect.y0 - z.y0, intersect.y1 - z.y0), slice(intersect.x0 - z.x0, intersect.x1 - z.x0))
    covered = int(zone.footprint[within].sum())
    available = int(zone.evidence[within].sum())
    fraction = covered / ((upper_x - lower_x) * (upper_y - lower_y))
    return fraction, covered, available


def material_takeoff(frame, active_regions, tiles, scale, min_area, reserve):
    zones = mark_zones(frame, active_regions)
    area_floor = number(min_area, 'Minimum tile overlap', 0.01, 1)
    buffer = number(reserve, 'Stock allowance fraction', 0, 0.8)
    base, draw, layer = make_overlay(frame)
    counted = {}
    rows = []
    by_zone = []
    for index, zone in enumerate(zones, 1):
        accepted = 0
        needs_review = 0
        for tile in tiles:
            overlap = _intersect_tile(zone, tile)
            if overlap is None or overlap[0] < area_floor:
                continue
            fraction, nominal, actual = overlap
            code = tile['id']
            classified = bool(actual / nominal >= .65 and tile.get('material') and tile['status'] == 'match')
            status = 'prepare' if classified else 'sample first'
            if classified:
                accepted += 1
            else:
                needs_review += 1
            record = {'zone': zone.name, 'tile': code, 'material': tile['material'] if classified else None,
                      'overlap_fraction': round(fraction, 4), 'usable_fraction_inside': round(actual / nominal, 4),
                      'status': status, 'review_box': tile['box']}
            rows.append(record)
            earlier = counted.get(code)
            if earlier is None or earlier['usable_fraction_inside'] < record['usable_fraction_inside']:
                counted[code] = record
            tint = (103, 229, 176, 222) if classified else (243, 176, 91, 238)
            draw.rectangle(tile['box'], outline=tint, width=2)
        draw.polygon([tuple(item) for item in zone.vertices], outline=(250, 231, 167, 253), width=3)
        tag(draw, zone.vertices[0] + [7, 5], zone.name, size=12)
        by_zone.append({'zone': zone.name, 'tiles': accepted + needs_review, 'prepared': accepted, 'review': needs_review})
    by_material = Counter(item['material'] for item in counted.values() if item['material'])
    total = [{'material': material, 'needed_tiles': amount, 'including_allowance': ceil(amount * (1 + buffer))} for material, amount in sorted(by_material.items())]
    details = {'unique_tiles': len(counted), 'needs_sample': sum(item['status'] == 'sample first' for item in counted.values()),
               'zone_allocations': by_zone, 'materials': total, 'planning_allowance': buffer, 'minimum_overlap': area_floor,
               'area_measurement_mm2': round(sum(zone.evidence.sum() for zone in zones) * scale[0] * scale[1], 3)}
    return rows, details, {'repair-takeoff.png': composite_overlay(base, layer), 'takeoff-list.png': takeoff_sheet(total, by_zone)}


def takeoff_sheet(materials, zones):
    length = 182 + 44 * (len(materials) + len(zones))
    paper = Image.new('RGB', (850, length), (248, 242, 225))
    draw = ImageDraw.Draw(paper)
    draw.text((23, 18), 'Repair materials takeoff', fill=(44, 66, 64), font=measure_font(27))
    pen = (72, 95, 89)
    names = [('Material', 'Needed', 'With allowance')] + [(item['material'], str(item['needed_tiles']), str(item['including_allowance'])) for item in materials]
    names += [('Repair area', 'Estimated', 'Sample first')] + [(item['zone'], str(item['tiles']), str(item['review'])) for item in zones]
    for index, (caption, normal, padded) in enumerate(names):
        y = 78 + 43 * index
        heading = index == 0 or index == len(materials) + 1
        if heading:
            draw.rectangle((20, y - 5, 830, y + 31), fill=(220, 227, 204))
        for x, item in ((34, caption), (496, normal), (650, padded)):
            draw.text((x, y), item[:52], fill=pen, font=measure_font(17 if heading else 16))
        draw.line((20, y + 31, 830, y + 31), fill=(200, 204, 181), width=1)
    return encode_image(paper)


def photo_zone_proof(frame, region_data, scale, minimum_evidence, pad_value):
    zones = mark_zones(frame, region_data)
    support = number(minimum_evidence, 'Required zone evidence', .05, 1)
    padding = int(number(pad_value, 'Photo border (px)', 0, 120))
    figures = []
    rows = []
    for zone in zones:
        valid_fraction = zone.evidence.sum() / zone.footprint.sum()
        if valid_fraction < support:
            rows.append({'zone': zone.name, 'supported': round(float(valid_fraction), 4), 'status': 'more photo evidence needed', 'file': None})
            continue
        region = zone.box
        x0 = max(0, region.x0 - padding)
        y0 = max(0, region.y0 - padding)
        x1 = min(frame.width, region.x1 + padding)
        y1 = min(frame.height, region.y1 + padding)
        display = Frame(frame.rgb[y0:y1, x0:x1], frame.valid[y0:y1, x0:x1])
        base, draw, blank = make_overlay(display)
        shift = [x0, y0]
        relative = zone.vertices - shift
        draw.polygon([tuple(item) for item in relative], outline=(247, 203, 111, 255), width=2)
        dims = np.ptp(relative, axis=0) * scale
        tag(draw, (8, 8), f'{zone.name} | {dims[0]:.1f} × {dims[1]:.1f} mm', size=13)
        file_name = f'zone-{len(figures) + 1}.png'
        figures.append((file_name, composite_overlay(base, blank)))
        rows.append({'zone': zone.name, 'supported': round(float(valid_fraction), 4), 'status': 'ready', 'file': file_name,
                     'source_box': [x0, y0, x1, y1], 'width_mm': round(float(dims[0]), 4), 'height_mm': round(float(dims[1]), 4)})
    return rows, {'count': len(zones), 'proofs': len(figures), 'required_fraction': support}, dict(figures)
