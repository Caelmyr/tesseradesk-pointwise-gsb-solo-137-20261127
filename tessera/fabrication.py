from dataclasses import dataclass
from itertools import pairwise
from math import ceil, cos, floor, radians, sin

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, signal

from .geometry import segment_support
from .imaging import (
    Box, Frame, WorkbenchError, composite_overlay, encode_frame, encode_image, make_overlay, measure_font, number,
    points, polygon_area, polygon_mask, round_vector, string, tag, validate_polygon, values,
)


@dataclass(frozen=True)
class Template:
    title: str
    points_mm: np.ndarray
    origin_px: np.ndarray
    points_px: np.ndarray
    allowance: float
    photograph: str

    def metadata(self):
        return {
            'name': self.title, 'vertices_mm': round_vector(self.points_mm, 6), 'source_origin_px': round_vector(self.origin_px),
            'source_vertices_px': round_vector(self.points_px), 'allowance_mm': self.allowance,
            'photograph': self.photograph, 'area_mm2': round(abs(polygon_area(self.points_mm)), 3),
        }


@dataclass(frozen=True)
class Donor:
    title: str
    photograph: str
    outline_px: np.ndarray
    defects_px: list
    origin_px: np.ndarray
    mm_per_px: float

    def metadata(self):
        bounds = self.outline_px - self.origin_px
        return {'name': self.title, 'photograph': self.photograph, 'outline_px': round_vector(self.outline_px),
                'defects_px': [round_vector(rule) for rule in self.defects_px], 'origin_px': round_vector(self.origin_px),
                'mm_per_px': self.mm_per_px, 'width_mm': round(float(bounds[:, 0].max() * self.mm_per_px), 4),
                'height_mm': round(float(bounds[:, 1].max() * self.mm_per_px), 4),
                'gross_area_mm2': round(abs(polygon_area(bounds)) * self.mm_per_px ** 2, 4)}


def template_from_metadata(meta):
    return Template(meta['name'], np.asarray(meta['vertices_mm']), np.asarray(meta['source_origin_px']),
                    np.asarray(meta['source_vertices_px']), meta['allowance_mm'], meta['photograph'])


def donor_from_metadata(meta):
    return Donor(meta['name'], meta['photograph'], np.asarray(meta['outline_px']), [np.asarray(a) for a in meta['defects_px']],
                 np.asarray(meta['origin_px']), meta['mm_per_px'])


def template_fabrication(frame, label, vertices, scale, allowance, source_key):
    title = string(label, 'Template label', 75)
    px = validate_polygon(points(vertices, 'Template tracing', 3, 90, frame.shape), 'Template tracing')
    border = segment_support(frame, px, closed=True)
    if any(item['missing_samples'] > 0 for item in border):
        raise WorkbenchError('Trace along completely supported photographic edges.')
    allowance = number(allowance, 'Cutting allowance', 0, 25)
    minimum = px.min(axis=0)
    local = (px - minimum) * scale
    if max(np.ptp(local, axis=0)) > 1200 or min(np.ptp(local, axis=0)) < 1:
        raise WorkbenchError('Template must span 1–1200 mm in both directions.')
    shape = Template(title, local, minimum, px, allowance, source_key)
    base, draw, blank = make_overlay(frame)
    outline = [tuple(pair) for pair in px]
    draw.polygon(outline, fill=(241, 177, 81, 50), outline=(242, 195, 108, 255), width=3)
    rows = []
    for index, ((x, y), (u, v)) in enumerate(zip(px, local), 1):
        tag(draw, (x + 6, y + 5), str(index), size=11)
        rows.append({'vertex': index, 'source_x': round(float(x), 3), 'source_y': round(float(y), 3),
                     'template_x_mm': round(float(u), 3), 'template_y_mm': round(float(v), 3)})
    details = shape.metadata()
    details.update({'width_mm': round(float(np.ptp(local[:, 0])), 4), 'height_mm': round(float(np.ptp(local[:, 1])), 4)})
    return shape, rows, details, composite_overlay(base, blank)


def make_donor(frame, name, outline, exclusion_polygons, scale, image_key):
    label = string(name, 'Stock name', 75)
    face = validate_polygon(points(outline, 'Donor tracing', 3, 80, frame.shape), 'Donor tracing')
    raw_holes = values(exclusion_polygons, 'Marked unusable areas', 0, 25)
    holes = [validate_polygon(points(i, 'Donor flaw', 3, 55, frame.shape), 'Donor flaw') for i in raw_holes]
    mm_in_pixel = number(scale, 'Donor mm per pixel', 0.002, 100)
    origin = np.floor(face.min(axis=0))
    millimeters = np.ptp(face, axis=0) * mm_in_pixel
    if min(millimeters) < 1 or max(millimeters) > 1800:
        raise WorkbenchError('Choose donor stock from 1 through 1800 mm per side.')
    donor = Donor(label, image_key, face, holes, origin, mm_in_pixel)
    source_area = polygon_mask(frame.shape, face)
    defects = np.zeros(frame.shape, dtype=bool)
    for row in holes:
        defects |= polygon_mask(frame.shape, row)
    strict = source_area & frame.valid & ~defects
    if strict.sum() < 50:
        raise WorkbenchError('The outline has too little intact photographic stock.')
    details = donor.metadata()
    details.update({'supported_pixels': int(strict.sum()), 'excluded_pixels': int((defects & source_area).sum()),
                    'evidence_fraction': round(float(strict.sum() / source_area.sum()), 4)})
    return donor, details, donor_overlay(frame, donor)


def donor_overlay(frame, donor, placements=None):
    base, draw, blank = make_overlay(frame)
    draw.polygon([tuple(pair) for pair in donor.outline_px], outline=(114, 235, 197, 255), width=3)
    for value in donor.defects_px:
        draw.polygon([tuple(pair) for pair in value], fill=(229, 89, 81, 90), outline=(229, 89, 81, 240), width=2)
    for index, item in enumerate(placements or [], 1):
        polygon = np.asarray(item['donor_vertices_mm']) / donor.mm_per_px + donor.origin_px
        draw.polygon([tuple(pair) for pair in polygon], fill=(251, 185, 91, 100), outline=(255, 224, 159, 255), width=2)
        origin = polygon.mean(axis=0)
        tag(draw, origin, f'{index}: {item.get("template_name", "cut")[:18]}', size=11)
    return composite_overlay(base, blank)


def _rotate(points_array, angle):
    theta = radians(angle)
    rotation = np.array([[cos(theta), sin(theta)], [-sin(theta), cos(theta)]])
    rotated = points_array @ rotation
    return rotated - rotated.min(axis=0)


def _stock_grid(frame, donor, samples_per_mm):
    mm = (donor.outline_px - donor.origin_px) * donor.mm_per_px
    width = max(6, int(ceil(mm[:, 0].max() * samples_per_mm)) + 2)
    height = max(6, int(ceil(mm[:, 1].max() * samples_per_mm)) + 2)
    if width * height > 640_000 or max(width, height) > 1200:
        raise WorkbenchError('This donor is too large at the selected fitting resolution.')
    mask = polygon_mask((height, width), mm * samples_per_mm)
    for flaw in donor.defects_px:
        local = (flaw - donor.origin_px) * donor.mm_per_px
        mask &= ~polygon_mask((height, width), local * samples_per_mm)
    cols = np.rint(np.arange(width) / (samples_per_mm * donor.mm_per_px) + donor.origin_px[0]).astype(int)
    rows = np.rint(np.arange(height) / (samples_per_mm * donor.mm_per_px) + donor.origin_px[1]).astype(int)
    inside = ((rows[:, None] >= 0) & (rows[:, None] < frame.height) & (cols[None, :] >= 0) & (cols[None, :] < frame.width))
    supported = frame.valid[np.ix_(np.clip(rows, 0, frame.height - 1), np.clip(cols, 0, frame.width - 1))]
    return mask & inside & supported


def remaining_stock(frame, donor, issued, samples_per_mm):
    fraction = number(samples_per_mm, 'Fitting samples per mm', 0.25, 7)
    stock = _stock_grid(frame, donor, fraction)
    for item in issued:
        used = np.asarray(item['donor_vertices_mm']) * fraction
        thickness = float(item.get('allowance_mm', 0))
        mask = polygon_mask(stock.shape, used)
        if thickness > 0:
            distance = ndimage.distance_transform_edt(~mask)
            mask |= distance <= (thickness * fraction + 0.25)
        stock &= ~mask
    return stock


def _fit_mask(template, angle, sample_count):
    local = _rotate(template.points_mm, angle)
    integer_radius = int(ceil(template.allowance * sample_count))
    height = max(3, ceil(local[:, 1].max() * sample_count) + 1 + 2 * integer_radius)
    width = max(3, ceil(local[:, 0].max() * sample_count) + 1 + 2 * integer_radius)
    shifted = local * sample_count + integer_radius
    if max(width, height) > 1200 or width * height > 640_000:
        return None, local, integer_radius
    mask = polygon_mask((height, width), shifted)
    if integer_radius > 0:
        distance = ndimage.distance_transform_edt(~mask)
        mask |= distance <= template.allowance * sample_count + 0.25
    return mask, local, integer_radius


def _placement_choices(stock, mask, resolution, max_candidates):
    if np.any(np.asarray(mask.shape) > np.asarray(stock.shape)):
        return []
    target = float(mask.sum())
    covered = signal.correlate(stock.astype(float), mask.astype(float), mode='valid', method='fft')
    valid = np.rint(covered) == target
    if not valid.any():
        return []
    stock_padding = np.pad(stock, 1, constant_values=False)
    distance = ndimage.distance_transform_edt(stock_padding)[1:-1, 1:-1]
    positions = distance[mask.shape[0] // 2:mask.shape[0] // 2 + valid.shape[0], mask.shape[1] // 2:mask.shape[1] // 2 + valid.shape[1]]
    width = max(5, min(mask.shape) // 3)
    remaining = valid.copy()
    candidates = []
    for _ in range(max_candidates):
        if not remaining.any():
            break
        scores = np.where(remaining, positions, -1)
        top, left = np.unravel_index(np.argmax(scores), valid.shape)
        clearance = float(distance[top:top + mask.shape[0], left:left + mask.shape[1]][mask].min() / resolution)
        center_room = float(scores[top, left] / resolution)
        candidates.append((int(left), int(top), clearance, center_room))
        remaining[max(0, top - width):top + width + 1, max(0, left - width):left + width + 1] = False
    return candidates


def fitting_candidates(frame, template, donor, issued, angles, resolution, candidates=6):
    settings = values(angles, 'Fitting angles', 1, 16)
    angles = sorted(set(number(angle, 'Fitting angle', -180, 360) % 360 for angle in settings))
    resolution = number(resolution, 'Fitting samples per mm', 0.25, 7)
    stock = remaining_stock(frame, donor, issued, resolution)
    previews = []
    for angle in angles:
        mask, polygon, padding = _fit_mask(template, angle, resolution)
        if mask is None:
            continue
        anchors = _placement_choices(stock, mask, resolution, candidates)
        for left, top, clearance, central in anchors:
            x = (left + padding) / resolution
            y = (top + padding) / resolution
            previews.append({'angle_deg': angle, 'origin_mm': [round(x, 6), round(y, 6)], 'edge_room_mm': round(clearance, 4),
                             'center_room_mm': round(central, 4), 'donor_vertices_mm': round_vector(polygon + [x, y], 6),
                             'donor_pixels': round_vector((polygon + [x, y]) / donor.mm_per_px + donor.origin_px, 4),
                             'template_name': template.title, 'template_source': template.photograph, 'donor_source': donor.photograph,
                             'allowance_mm': template.allowance, 'evidence_cells': int(mask.sum())})
    previews.sort(key=lambda item: (-item['edge_room_mm'], -item['center_room_mm'], item['angle_deg'], item['origin_mm'][1], item['origin_mm'][0]))
    for i, option in enumerate(previews[:25], 1):
        option['index'] = i
    rows = previews[:25]
    shown = issued + rows[:1]
    details = {'options': len(rows), 'tested_angles': angles, 'free_area_mm2': round(float(stock.sum() / resolution ** 2), 3),
               'resolution': resolution, 'prior_cuts': len(issued), 'actual_cut_follows_sampled_stock_grid': True}
    return rows, details, donor_overlay(frame, donor, shown)


def verify_fit(frame, template, donor, already_issued, placement, density):
    stock = remaining_stock(frame, donor, already_issued, density)
    mask, polygon, padding = _fit_mask(template, placement['angle_deg'], density)
    if mask is None:
        raise WorkbenchError('The saved placement exceeds the donor fitting budget.')
    left, top = [int(round(item * density)) - padding for item in placement['origin_mm']]
    if min(left, top) < 0 or top + mask.shape[0] > stock.shape[0] or left + mask.shape[1] > stock.shape[1]:
        raise WorkbenchError('The placement extends beyond the stock.')
    sample = stock[top:top + mask.shape[0], left:left + mask.shape[1]]
    if not sample[mask].all():
        raise WorkbenchError('The saved cut crosses already committed or unsupported donor material. Run stock fitting again.')
    if not np.allclose(polygon + placement['origin_mm'], placement['donor_vertices_mm'], atol=0.002):
        raise WorkbenchError('The cut does not agree with the traced template.')
    return int(mask.sum())


def stock_remainder(frame, donor, issued, resolution):
    fraction = number(resolution, 'Remainder samples per mm', 0.25, 7)
    leftover = remaining_stock(frame, donor, issued, fraction)
    area = leftover.sum() / (fraction ** 2)
    distance = ndimage.distance_transform_edt(np.pad(leftover, 1))[1:-1, 1:-1]
    best = np.unravel_index(distance.argmax(), distance.shape)
    labels, count = ndimage.label(leftover)
    populations = np.bincount(labels.ravel())[1:]
    sizes = sorted((round(float(item / fraction ** 2), 2) for item in populations), reverse=True)
    rgb = np.zeros((*leftover.shape, 3), dtype=np.uint8)
    rgb[leftover] = [85, 172, 150]
    extent = max(1, int(min(leftover.shape) / 30))
    chart = Image.fromarray(rgb)
    draw = ImageDraw.Draw(chart)
    x, y = best[1], best[0]
    if leftover.any():
        draw.ellipse((x - extent, y - extent, x + extent, y + extent), outline=(246, 193, 99), width=2)
    data = {'cuts': len(issued), 'free_area_mm2': round(float(area), 4), 'separate_regions': int(count),
            'largest_areas_mm2': sizes[:10], 'widest_inscribed_diameter_mm': round(2 * float(distance[best] / fraction), 3)}
    return data, {'free-stock.png': encode_image(chart), 'issued-stock.png': donor_overlay(frame, donor, issued)}


def _print_layout(dimensions, paper, landscape, margin):
    sheets = {'a4': (210, 297), 'a3': (297, 420), 'letter': (215.9, 279.4)}
    if paper not in sheets:
        raise WorkbenchError('Choose A4, A3 or US Letter.')
    width, height = sheets[paper]
    if landscape:
        width, height = height, width
    margin = number(margin, 'Paper margin', 6, 38)
    inside = (width - 2 * margin, height - 2 * margin - 22)
    if any(actual > limit for actual, limit in zip(dimensions, inside)):
        raise WorkbenchError('The traced shape does not fit at full scale. Select larger paper or landscape.')
    return width, height, margin


def _paper_grid(draw, offset, size, density, step):
    origin_x, origin_y = offset
    width, height = size
    for x in np.arange(0, width + 1e-6, step):
        cx = (origin_x + x) * density
        draw.line([(cx, origin_y * density), (cx, (origin_y + height) * density)], fill=(222, 224, 215), width=1)
    for y in np.arange(0, height + 1e-6, step):
        cy = (origin_y + y) * density
        draw.line([(origin_x * density, cy), ((origin_x + width) * density, cy)], fill=(222, 224, 215), width=1)


def printable_template(template, title, paper, landscape, margin, grid_step):
    caption = string(title, 'Paper caption', 100)
    span = np.ptp(template.points_mm, axis=0)
    dimensions = span + 2 * template.allowance
    width, height, margin = _print_layout(dimensions, paper, landscape, margin)
    dpi = 150
    density = dpi / 25.4
    heig = int(round(height * density))
    widt = int(round(width * density))
    paper_image = Image.new('RGB', (widt, heig), (255, 255, 253))
    draw = ImageDraw.Draw(paper_image)
    origin = np.array([margin * density, (margin + 18) * density])
    edge = np.array([margin + template.allowance, margin + 18 + template.allowance])
    grid_step = number(grid_step, 'Grid square', 0, 50)
    if grid_step > 0:
        _paper_grid(draw, (margin, margin + 18), (max(50, dimensions[0]), max(10, dimensions[1])), density, max(1, grid_step))
    poly = [tuple(pair) for pair in (template.points_mm + edge) * density]
    draw.polygon(poly, outline=(36, 61, 61), width=2)
    stroke = round(2 * template.allowance * density)
    if stroke >= 2:
        shadow = Image.new('RGBA', paper_image.size)
        ImageDraw.Draw(shadow).line(poly + [poly[0]], fill=(198, 150, 89, 100), width=stroke, joint='curve')
        paper_image.paste(shadow, (0, 0), shadow)
        draw = ImageDraw.Draw(paper_image)
        draw.polygon(poly, outline=(35, 62, 61), width=2)
    draw.text((origin[0], (margin + 1) * density), caption, font=measure_font(30), fill=(32, 52, 53))
    draw.text((origin[0], (margin + 9) * density), f'{template.title} — print actual size / no scaling', font=measure_font(19), fill=(72, 92, 89))
    verify_y = (height - margin - 5) * density
    first_x, last_x = origin[0], origin[0] + 50 * density
    draw.line([(first_x, verify_y), (last_x, verify_y)], fill=(41, 62, 60), width=2)
    for index in range(6):
        x = first_x + index * 10 * density
        draw.line([(x, verify_y - 9), (x, verify_y + 9)], fill=(41, 62, 60), width=2)
    draw.text((last_x + 11, verify_y - 11), '50 mm verification line', font=measure_font(17), fill=(59, 79, 72))
    draw.text((origin[0], verify_y + 16), f'Cut allowance: {template.allowance:.2f} mm. Check bar before cutting.', font=measure_font(16), fill=(74, 87, 76))
    thumbnail = paper_image.copy()
    thumbnail.thumbnail((900, 1100), Image.Resampling.LANCZOS)
    details = {'paper': paper, 'millimeters': [width, height], 'proof_resolution': dpi, 'check_line_mm': 50,
               'trace_dimensions_mm': round_vector(span), 'allowance_mm': template.allowance, 'orientation': 'landscape' if landscape else 'portrait'}
    return details, {'template.pdf': encode_image(paper_image, 'PDF', resolution=dpi), 'paper-preview.png': encode_image(thumbnail)}


def tracing_transparency(frame, geometry, output_padding):
    polygon = validate_polygon(points(geometry, 'Tracing outline', 3, 75, frame.shape))
    padding = int(number(output_padding, 'Tracing border pixels', 0, 90))
    mask = polygon_mask(frame.shape, polygon) & frame.valid
    xmin, ymin = np.maximum(0, np.floor(polygon.min(axis=0)).astype(int) - padding)
    xmax, ymax = np.minimum([frame.width, frame.height], np.ceil(polygon.max(axis=0)).astype(int) + padding + 1)
    if xmax - xmin < 2 or ymax - ymin < 2:
        raise WorkbenchError('The tracing outline cuts out too little evidence.')
    cropped = Frame(frame.rgb[ymin:ymax, xmin:xmax], mask[ymin:ymax, xmin:xmax])
    base, draw, blank = make_overlay(frame)
    draw.polygon([tuple(item) for item in polygon], outline=(241, 199, 102, 255), width=3)
    details = {'source_bounds': [int(xmin), int(ymin), int(xmax), int(ymax)], 'width': cropped.width, 'height': cropped.height,
               'real_pixels': int(cropped.valid.sum()), 'outline_points': round_vector(polygon, 3)}
    return details, {'traced-object.png': encode_frame(cropped), 'source-outline.png': composite_overlay(base, blank)}
