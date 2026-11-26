from dataclasses import dataclass
from itertools import combinations
from math import ceil, floor, sqrt

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage, signal

from .geometry import apply_homography, sample_grid, warp
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, encode_frame, encode_image, integer, lab_rgb, luma,
    make_overlay, measure_font, number, points, polygon_mask, round_vector, tag, validate_polygon, values,
)


@dataclass(frozen=True)
class Pattern:
    luminance: np.ndarray
    valid: np.ndarray
    rotation: int
    scale: float


@dataclass(frozen=True)
class Variant:
    x: int
    y: int
    width: int
    height: int
    rotation: int
    scale: float
    strength: float
    coverage: float

    def bounds(self):
        return [self.x, self.y, self.x + self.width, self.y + self.height]

    def center(self):
        return [self.x + (self.width - 1) / 2, self.y + (self.height - 1) / 2]

    def row(self, index):
        return {'id': f'M{index}', 'box': self.bounds(), 'center': round_vector(self.center()), 'clockwise': self.rotation, 'scale': self.scale,
                'correlation': round(float(self.strength), 5), 'supported_template_fraction': round(float(self.coverage), 4)}


def motif_variants(frame, template_box, rotations, scales):
    cuts = values(rotations, 'Allowed rotations', 1, 4)
    ratios = values(scales, 'Allowed scales', 1, 5)
    photographic_crop = frame.rgb[template_box.slices]
    template_valid = frame.valid[template_box.slices]
    template = Image.fromarray(photographic_crop).convert('L')
    opaque = Image.fromarray(template_valid)
    allowed = sorted(set(integer(deg, 'Rotation', 0, 270) for deg in cuts))
    if any(deg not in (0, 90, 180, 270) for deg in allowed):
        raise WorkbenchError('Use right-angle rotations for the repeat search.')
    magnifications = sorted(set(number(ratio, 'Repeat scale', 0.3, 2.4) for ratio in ratios))
    prepared = []
    for rotation in allowed:
        base = template.rotate(-rotation, expand=True)
        validity = opaque.rotate(-rotation, expand=True)
        for ratio in magnifications:
            size = (max(6, int(round(base.width * ratio))), max(6, int(round(base.height * ratio))))
            if max(size) > 270 or min(size) < 8:
                continue
            image = np.array(base.resize(size, Image.Resampling.BICUBIC), dtype=np.float64)
            supported = np.array(validity.resize(size, Image.Resampling.NEAREST), dtype=bool)
            if supported.sum() < 20 or np.std(image[supported]) < 2:
                continue
            prepared.append(Pattern(image, supported, rotation, ratio))
    if not prepared:
        raise WorkbenchError('The motif needs recognisable, opaque photographic texture.')
    if len(prepared) > 14:
        raise WorkbenchError('Choose at most fourteen combinations of repeat scales and rotations.')
    return prepared


def _valid_correlation(image, evidence, template, minimum_support):
    source = np.where(evidence, image, 0.0)
    allowed = template.valid.astype(np.float64)
    kernel = np.where(template.valid, template.luminance, 0)
    observed = evidence.astype(np.float64)
    count = np.round(signal.correlate(observed, allowed, mode='valid', method='fft'))
    support = count / template.valid.sum()
    safe_count = np.maximum(count, 1)
    images = signal.correlate(source, allowed, mode='valid', method='fft')
    patterns = signal.correlate(observed, kernel, mode='valid', method='fft')
    cross_term = signal.correlate(source, kernel, mode='valid', method='fft') - images * patterns / safe_count
    source_energy = signal.correlate(source ** 2, allowed, mode='valid', method='fft') - images ** 2 / safe_count
    pattern_energy = signal.correlate(observed, kernel ** 2, mode='valid', method='fft') - patterns ** 2 / safe_count
    usable = (support >= minimum_support) & (source_energy > count * 4) & (pattern_energy > count * 4)
    normalization = np.sqrt(np.maximum(source_energy, 0) * np.maximum(pattern_energy, 0))
    correlation = np.divide(cross_term, normalization, out=np.full_like(cross_term, -2), where=usable)
    return np.clip(correlation, -2, 1), support


def _overlap_ratio(first, second):
    ax0, ay0, ax1, ay1 = first.bounds()
    bx0, by0, bx1, by1 = second.bounds()
    intersection = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return intersection / (first.width * first.height + second.width * second.height - intersection)


def search_repeats(frame, template_box, search_box, rotations, scales, threshold, minimum_support, result_limit):
    template_box = box(template_box, frame.shape, 10, 'Motif')
    search = box(search_box, frame.shape, 15, 'Search field')
    threshold = number(threshold, 'Minimum repeat similarity', 0.15, 1)
    support_cut = number(minimum_support, 'Required visible motif fraction', 0.3, 1)
    cap = integer(result_limit, 'Maximum hits', 1, 80)
    if search.width * search.height > 1_700_000:
        raise WorkbenchError('Choose a search field smaller than 1.7 million pixels.')
    template_set = motif_variants(frame, template_box, rotations, scales)
    view = Frame(frame.rgb[search.slices], frame.valid[search.slices])
    signal_image = luma(view)
    pool = []
    for template in template_set:
        height, width = template.valid.shape
        if height > search.height or width > search.width:
            continue
        response, coverage = _valid_correlation(signal_image, view.valid, template, support_cut)
        local_maximum = ndimage.maximum_filter(response, size=max(5, min(height, width) // 3), mode='constant', cval=-2)
        row, col = np.where((local_maximum == response) & (response >= threshold))
        votes = response[row, col]
        order = np.argsort(-votes, kind='stable')[:max(cap * 5, 40)]
        pool.extend(Variant(int(col[i] + search.x0), int(row[i] + search.y0), width, height, template.rotation, template.scale,
                            float(votes[i]), float(coverage[row[i], col[i]])) for i in order)
    selected = []
    pool.sort(key=lambda item: (-item.strength, -item.coverage, item.y, item.x, item.rotation, item.scale))
    for candidate in pool:
        if any(_overlap_ratio(candidate, earlier) >= 0.28 for earlier in selected):
            continue
        selected.append(candidate)
        if len(selected) == cap:
            break
    rows = [item.row(index) for index, item in enumerate(selected, 1)]
    details = {'hits': len(rows), 'threshold': threshold, 'support_cutoff': support_cut, 'evaluated_variants': len(template_set),
               'template_box': template_box.plain(), 'search_box': search.plain(), 'vote_candidates': len(pool)}
    return rows, details, {'motif-hits.png': mark_motifs(frame, rows, template_box, search),
                           'motif-contact.png': motif_contact_sheet(frame, rows)}


def mark_motifs(frame, rows, template, search):
    base, draw, blank = make_overlay(frame)
    draw.rectangle(search.plain(), outline=(116, 200, 172, 180), width=2)
    for row in rows:
        x0, y0, x1, y1 = row['box']
        tint = (237, 193, 101, 255) if row['clockwise'] == 0 else (96, 213, 201, 255)
        draw.rectangle((x0, y0, x1, y1), outline=tint, width=2)
        tag(draw, (x0 + 5, y0 + 6), f'{row["id"]} {row["clockwise"]}°', size=11)
    draw.rectangle(template.plain(), outline=(240, 107, 79, 255), width=3)
    return composite_overlay(base, blank)


def motif_contact_sheet(frame, repeats):
    amount = len(repeats)
    width = 214 * min(4, max(1, amount)) + 26
    height = 63 + max(1, ceil(amount / 4)) * 147
    sheet = Image.new('RGB', (width, height), (248, 242, 224))
    draw = ImageDraw.Draw(sheet)
    draw.text((13, 16), 'Photographic motif locations', font=measure_font(20), fill=(32, 49, 53))
    if not repeats:
        draw.text((13, 85), 'No supported motif matched the current settings.', font=measure_font(14), fill=(69, 95, 91))
    for index, row in enumerate(repeats):
        x = 13 + index % 4 * 214
        y = 56 + index // 4 * 147
        x0, y0, x1, y1 = row['box']
        piece = Image.fromarray(frame.rgb[y0:y1, x0:x1])
        piece = ImageOps.contain(piece, (197, 112), method=Image.Resampling.LANCZOS)
        sheet.paste(piece, (x, y))
        desc = f'{row["id"]} / {row["clockwise"]}° / {row["correlation"]:.3f}'
        draw.text((x, y + 117), desc, font=measure_font(13), fill=(38, 54, 57))
    return encode_image(sheet)


def repeat_spacing(frame, sightings, scale, limit):
    selected = points(sightings, 'Selected repeat centres', 2, 35, frame.shape)
    size = number(limit, 'Spacing family tolerance', 0.5, 180)
    positions = selected * np.asarray(scale)
    measurements = []
    for i, j in combinations(range(len(positions)), 2):
        diff = positions[j] - positions[i]
        dist = np.linalg.norm(diff)
        if dist < size:
            continue
        bearing = (np.degrees(np.arctan2(diff[1], diff[0])) + 180) % 180
        measurements.append({'i': i, 'j': j, 'length_mm': float(dist), 'bearing_deg': float(bearing)})
    measurements.sort(key=lambda row: (row['length_mm'], row['i'], row['j']))
    families = []
    for sample in measurements:
        near = [family for family in families if abs(family['seed_distance'] - sample['length_mm']) <= size and
                abs((family['seed_angle'] - sample['bearing_deg'] + 90) % 180 - 90) <= 12]
        if len(near) == 0:
            families.append({'seed_distance': sample['length_mm'], 'seed_angle': sample['bearing_deg'], 'members': [sample]})
        else:
            near[0]['members'].append(sample)
    families.sort(key=lambda group: (-len(group['members']), group['seed_distance']))
    rows = []
    base, draw, blank = make_overlay(frame)
    tints = [(246, 173, 90, 232), (98, 219, 186, 232), (231, 112, 110, 225), (164, 176, 242, 233)]
    for index, family in enumerate(families[:15], 1):
        lengths_array = np.array([item['length_mm'] for item in family['members']])
        angles = np.radians(np.array([item['bearing_deg'] for item in family['members']]) * 2)
        average_angle = float((np.degrees(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())) / 2) % 180)
        rows.append({'family': index, 'pairs': len(lengths_array), 'spacing_mm': round(float(np.median(lengths_array)), 4),
                     'span_mm': round(float(lengths_array.max() - lengths_array.min()), 4), 'bearing_deg': round(average_angle, 3)})
        if index <= len(tints):
            for item in family['members']:
                link = [tuple(selected[item[v]]) for v in ('i', 'j')]
                draw.line(link, fill=tints[index - 1], width=2)
    for index, (x, y) in enumerate(selected, 1):
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(253, 228, 151, 255))
        tag(draw, (x + 4, y + 4), str(index), size=12)
    return rows, {'observations': len(selected), 'pairs': len(measurements), 'spacing_families': len(families)}, composite_overlay(base, blank)


def _footprint(frame):
    return np.array([[0, 0], [frame.width - 1, 0], [frame.width - 1, frame.height - 1], [0, frame.height - 1]], dtype=np.float64)


def paired_canvas(reference, compare, mapping):
    mapped = apply_homography(np.linalg.inv(mapping), _footprint(compare))
    vertices = np.vstack([_footprint(reference), mapped])
    x0, y0 = np.floor(vertices.min(axis=0)).astype(int)
    x1, y1 = np.ceil(vertices.max(axis=0)).astype(int)
    width = x1 - x0 + 1
    height = y1 - y0 + 1
    if width < 8 or height < 8 or width * height > 3_500_000 or max(width, height) > 3000:
        raise WorkbenchError('The combined photo footprint exceeds the panel mosaic budget.')
    canvas_shift = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
    first = warp(reference, canvas_shift, (height, width))
    second = warp(compare, mapping @ canvas_shift, (height, width))
    return first, second, canvas_shift


def _source_selection(first, second, method, seam, feather):
    overlap = first.valid & second.valid
    if method == 'reference':
        weight = np.zeros(overlap.shape)
    elif method == 'comparison':
        weight = np.ones(overlap.shape)
    elif method == 'vertical seam':
        width = first.width
        center = number(seam, 'Seam position', 0, 1) * (width - 1)
        margin = number(feather, 'Feather width', 0, min(300, width))
        cols = np.arange(width)
        turns = cols >= center if margin == 0 else np.clip((cols - center + margin / 2) / margin, 0, 1)
        weight = np.broadcast_to(turns, overlap.shape).astype(float)
    else:
        raise WorkbenchError('Choose reference priority, comparison priority or a vertical seam.')
    return np.where(first.valid, np.where(second.valid, weight, 0), 1), overlap


def mosaic_pair(reference, compare, mapping, method, seam, feather):
    first, second, shift = paired_canvas(reference, compare, mapping)
    weight, overlap = _source_selection(first, second, method, seam, feather)
    union = first.valid | second.valid
    left = (weight == 0) & union
    right = (weight == 1) & union
    combined = np.rint(first.rgb * (1 - weight[:, :, None]) + second.rgb * weight[:, :, None]).astype(np.uint8)
    contribution = np.empty_like(combined)
    contribution[left] = [49, 161, 152]
    contribution[right] = [221, 131, 72]
    contribution[overlap & ~left & ~right] = [219, 195, 125]
    contribution[~union] = [0, 0, 0]
    information = {'width': first.width, 'height': first.height, 'method': method, 'seam_fraction': seam, 'feather_px': feather,
                   'reference_only': int(left.sum()), 'comparison_only': int(right.sum()), 'blended': int((overlap & ~left & ~right).sum()),
                   'both_supported': int(overlap.sum()), 'empty_pixels': int((~union).sum()), 'to_reference': shift.tolist(),
                   'to_comparison': (mapping @ shift).tolist()}
    rows = [{'source': name, 'valid_pixels': count} for name, count in (('Reference contribution', information['reference_only']),
                                                                       ('Comparison contribution', information['comparison_only']),
                                                                       ('Mixed overlap', information['blended']))]
    return rows, information, {'panel-mosaic.png': encode_frame(Frame(combined, union)),
                                'source-map.png': encode_frame(Frame(contribution, union))}
