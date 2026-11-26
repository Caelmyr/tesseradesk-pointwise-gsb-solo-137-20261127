from dataclasses import dataclass
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .geometry import registration_probe
from .imaging import (
    Box, Frame, WorkbenchError, box, color_tuple, composite_overlay, connected, encode_frame, encode_image,
    flatten_valid, frame_from_rgb, heat_frame, integer, lab_rgb, linear_srgb, make_overlay, number, percentile_stats,
    rgb_lab, round_vector, srgb_linear, string, tag, values,
)


@dataclass(frozen=True)
class Swatch:
    name: str
    rgb: np.ndarray
    lab: np.ndarray
    area: int
    ratio: float
    median_spread: float
    bounds: Box | None

    def row(self):
        return {
            'name': self.name, 'rgb': self.rgb.tolist(), 'hex': rgb_hex(self.rgb), 'lab': round_vector(self.lab),
            'samples': self.area, 'usable_ratio': round(self.ratio, 4), 'spread_de00': round(self.median_spread, 3),
            'box': self.bounds.plain() if self.bounds is not None else None,
        }


def rgb_hex(rgb):
    return '#' + ''.join(f'{int(channel):02x}' for channel in rgb)


def delta_e(left, right):
    l1, a1, b1 = np.moveaxis(np.asarray(left, dtype=np.float64), -1, 0)
    l2, a2, b2 = np.moveaxis(np.asarray(right, dtype=np.float64), -1, 0)
    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    c_avg = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(c_avg ** 7 / (c_avg ** 7 + 25.0 ** 7)))
    a1_prime = (1 + g) * a1
    a2_prime = (1 + g) * a2
    c1_prime = np.hypot(a1_prime, b1)
    c2_prime = np.hypot(a2_prime, b2)
    h1 = np.degrees(np.arctan2(b1, a1_prime)) % 360
    h2 = np.degrees(np.arctan2(b2, a2_prime)) % 360
    light = l2 - l1
    chroma = c2_prime - c1_prime
    difference = (h2 - h1 + 180) % 360 - 180
    hue = 2 * np.sqrt(c1_prime * c2_prime) * np.sin(np.radians(difference / 2))
    l_mean = (l1 + l2) / 2
    c_mean = (c1_prime + c2_prime) / 2
    h_mean = (h1 + difference / 2) % 360
    h_mean = np.where(c1_prime * c2_prime == 0, h1 + h2, h_mean)
    t = (1 - 0.17 * np.cos(np.radians(h_mean - 30)) + 0.24 * np.cos(np.radians(2 * h_mean))
         + 0.32 * np.cos(np.radians(3 * h_mean + 6)) - 0.20 * np.cos(np.radians(4 * h_mean - 63)))
    l_squared = (l_mean - 50) ** 2
    sl = 1 + 0.015 * l_squared / np.sqrt(20 + l_squared)
    sc = 1 + 0.045 * c_mean
    sh = 1 + 0.015 * c_mean * t
    rt = -2 * np.sqrt(c_mean ** 7 / (c_mean ** 7 + 25.0 ** 7))
    rt *= np.sin(np.radians(60 * np.exp(-((h_mean - 275) / 25) ** 2)))
    return np.sqrt(np.maximum((light / sl) ** 2 + (chroma / sc) ** 2 + (hue / sh) ** 2 + rt * chroma / sc * hue / sh, 0))


def sample_swatch(frame, region, label, trim=True):
    pixels = frame.rgb[region.slices]
    valid = frame.valid[region.slices].copy()
    if trim:
        valid &= (pixels.min(axis=-1) >= 6) & (pixels.max(axis=-1) <= 249)
    samples = flatten_valid(pixels, valid)
    if len(samples) < 9:
        raise WorkbenchError(f'{label} needs at least nine opaque, unclipped samples.')
    labs = rgb_lab(samples)
    middle = np.median(labs, axis=0)
    spread = float(np.median(delta_e(labs, middle)))
    count = int(valid.sum())
    return Swatch(label, np.rint(lab_rgb(middle)).astype(np.uint8), middle, count, count / pixels.shape[0] / pixels.shape[1], spread, region)


def take_swatches(frame, specifications):
    candidates = values(specifications, 'Photo swatches', 1, 30)
    result = []
    names = set()
    for item in candidates:
        if not isinstance(item, dict):
            raise WorkbenchError('Every swatch needs a name and a region.')
        name = string(item.get('name'), 'Swatch name', length=40)
        if name.casefold() in names:
            raise WorkbenchError('Swatch names must be unique.')
        names.add(name.casefold())
        region = box(item.get('box'), frame.shape, minimum=3, name=name)
        try:
            output = sample_swatch(frame, region, name)
        except WorkbenchError:
            if not item.get('allow_clipped', False):
                raise
            output = sample_swatch(frame, region, name, trim=False)
        result.append(output)
    return result


def swatch_board(swatches, caption='Photo swatches'):
    across = min(4, len(swatches))
    canvas = Image.new('RGB', (across * 185 + 28, 152 * ceil(len(swatches) / across) + 68), (249, 244, 231))
    draw = ImageDraw.Draw(canvas)
    from .imaging import measure_font
    draw.text((18, 16), caption, font=measure_font(22), fill=(34, 47, 49))
    for index, swatch in enumerate(swatches):
        x = 16 + (index % across) * 185
        y = 56 + (index // across) * 152
        draw.rounded_rectangle((x, y, x + 166, y + 88), radius=5, fill=tuple(swatch.rgb.tolist()), outline=(31, 44, 47))
        draw.text((x, y + 95), swatch.name[:21], font=measure_font(15), fill=(33, 49, 51))
        draw.text((x, y + 117), f'{rgb_hex(swatch.rgb)} / {swatch.area:,} px', font=measure_font(12), fill=(92, 102, 95))
    return encode_image(canvas)


def annotate_swatches(frame, swatches):
    base, draw, blank = make_overlay(frame)
    for index, swatch in enumerate(swatches, 1):
        bounds = swatch.bounds
        draw.rectangle(bounds.plain(), outline=(240, 212, 133, 255), width=2)
        draw.rectangle((bounds.x0 + 2, bounds.y0 + 2, bounds.x0 + 11, bounds.y0 + 11), fill=(*swatch.rgb.tolist(), 255))
        tag(draw, (bounds.x0 + 5, max(0, bounds.y0 - 13)), f'{index}. {swatch.name}', size=12)
    return composite_overlay(base, blank)


def neutral_reference(frame, reference, target):
    region = box(reference, frame.shape, minimum=5, name='Neutral card')
    target = number(target, 'Card expected sRGB level', 15, 240)
    pixels = frame.rgb[region.slices]
    valid = frame.valid[region.slices] & (pixels.min(axis=2) > 6) & (pixels.max(axis=2) < 250)
    samples = flatten_valid(pixels, valid)
    required = max(20, (region.width * region.height) // 5)
    if valid.sum() < required:
        raise WorkbenchError('The card region contains too little opaque, unclipped evidence.')
    observed = np.median(srgb_linear(samples), axis=0)
    target_linear = srgb_linear(target)
    gains = target_linear / observed
    if np.any(gains < 0.15) or np.any(gains > 7.0):
        raise WorkbenchError('The neutral card would require extreme exposure changes. Check the card box and target.')
    reference_swatch = sample_swatch(frame, region, 'Neutral card')
    return region, gains, reference_swatch


def apply_neutral(frame, gains):
    corrected = np.empty_like(frame.rgb)
    highlight = np.zeros(frame.shape, dtype=bool)
    for top in range(0, frame.height, 256):
        tile = frame.rgb[top:top + 256]
        adjusted = srgb_linear(tile) * gains
        corrected[top:top + len(tile)] = np.rint(linear_srgb(adjusted)).astype(np.uint8)
        highlight[top:top + len(tile)] = (adjusted.max(axis=-1) > 1) & frame.valid[top:top + len(tile)]
    return Frame(corrected, frame.valid.copy()), highlight


def profile_image(frame, reference, target):
    region, gains, reference_swatch = neutral_reference(frame, reference, target)
    adjusted, clipping = apply_neutral(frame, gains)
    afterward = sample_swatch(adjusted, region, 'Calibrated card', trim=False)
    base, draw, blank = make_overlay(adjusted)
    draw.rectangle(region.plain(), outline=(255, 209, 101, 255), width=2)
    tag(draw, (region.x0 + 6, max(0, region.y0 - 18)), 'Neutral reference', size=13)
    clipping_rgb = np.where(clipping[:, :, None], [242, 110, 76], adjusted.rgb).astype(np.uint8)
    clipping_frame = Frame(clipping_rgb, adjusted.valid)
    rows = [reference_swatch.row(), afterward.row()]
    details = {
        'gains': round_vector(gains, 6), 'target': target, 'card_box': region.plain(),
        'newly_clipped_pixels': int(clipping.sum()), 'clipped_fraction': round(float(clipping.sum() / frame.valid.sum()), 6),
    }
    artifacts = {'calibrated.png': encode_frame(adjusted), 'card.png': composite_overlay(base, blank),
                 'new-clipping.png': encode_frame(clipping_frame)}
    return rows, details, artifacts


def read_material_palette(value):
    entries = values(value, 'Material palette', 2, 24)
    palette = []
    known = set()
    for item in entries:
        if not isinstance(item, dict):
            raise WorkbenchError('A material sample needs a name and RGB colour.')
        key = string(item.get('name'), 'Material name', 36)
        if key.casefold() in known:
            raise WorkbenchError('Each material must have a unique label.')
        known.add(key.casefold())
        rgb = np.asarray(color_tuple(item.get('rgb')), dtype=np.uint8)
        palette.append(Swatch(key, rgb, rgb_lab(rgb), 0, 1.0, 0.0, None))
    return palette


def rank_materials(sample_lab, palette, tolerance):
    distance = delta_e(np.stack([item.lab for item in palette]), np.asarray(sample_lab))
    ranked = np.argsort(distance, kind='stable')
    rows = []
    for index in ranked:
        item = palette[index]
        rows.append({'material': item.name, 'hex': rgb_hex(item.rgb), 'delta_e': round(float(distance[index]), 3),
                     'within_tolerance': bool(distance[index] <= tolerance)})
    return rows


def compare_materials(frame, photo_regions, palette_values, tolerance):
    palette = read_material_palette(palette_values)
    swatches = take_swatches(frame, photo_regions)
    ceiling = number(tolerance, 'Colour difference tolerance', 0.01, 75)
    rows = []
    for sample in swatches:
        ranking = rank_materials(sample.lab, palette, ceiling)
        match = ranking[0]
        rows.append({
            'area': sample.name, 'photo_hex': rgb_hex(sample.rgb), 'closest_material': match['material'],
            'delta_e': match['delta_e'], 'status': 'match' if match['within_tolerance'] else 'review',
            'ranked': ranking, 'source_box': sample.bounds.plain(), 'usable_ratio': round(sample.ratio, 4),
        })
    return rows, {'standard': 'CIEDE2000', 'tolerance': ceiling, 'matching_regions': sum(r['status'] == 'match' for r in rows)}, {
        'materials.png': swatch_board(palette, 'Replacement materials'), 'source-areas.png': annotate_swatches(frame, swatches),
    }


def extract_palette(frame, region, max_colors, minimum_fraction):
    max_colors = integer(max_colors, 'Palette size', 2, 14)
    minimum_fraction = number(minimum_fraction, 'Minimum area fraction', 0.001, 0.45)
    rgb = frame.rgb[region.slices]
    opaque = frame.valid[region.slices]
    samples = flatten_valid(rgb, opaque, limit=35_000)
    if len(samples) < 24:
        raise WorkbenchError('Select a larger area with opaque tile colour.')
    histogram_samples = (samples.astype(np.int16) // 12) * 12 + 6
    _, first, counts = np.unique(histogram_samples, return_index=True, return_counts=True, axis=0)
    lab = rgb_lab(samples)
    seed_order = np.argsort(-counts, kind='stable')
    seeds = [lab[first[seed_order[0]]]]
    for index in seed_order[1:]:
        candidate = lab[first[index]]
        if np.min(np.linalg.norm(np.asarray(seeds) - candidate, axis=1)) >= 11:
            seeds.append(candidate)
        if len(seeds) == max_colors:
            break
    centers = np.asarray(seeds)
    for _ in range(14):
        assignment = np.argmin(np.sum((lab[:, None] - centers[None, :]) ** 2, axis=-1), axis=1)
        updated = []
        for index, center in enumerate(centers):
            assigned = lab[assignment == index]
            updated.append(assigned.mean(axis=0) if len(assigned) else center)
        if np.max(np.linalg.norm(np.asarray(updated) - centers, axis=1)) < 0.025:
            break
        centers = np.stack(updated)
    occurrences = np.bincount(assignment, minlength=len(centers))
    order = np.argsort(-occurrences, kind='stable')
    result = []
    for index in order:
        amount = occurrences[index]
        share = float(amount / len(lab))
        if share < minimum_fraction:
            continue
        center = centers[index]
        d = float(np.median(delta_e(lab[assignment == index], center)))
        name = f'Colour {len(result) + 1}'
        result.append(Swatch(name, np.rint(lab_rgb(center)).astype(np.uint8), center, int(amount), share, d, None))
    if not result:
        raise WorkbenchError('The fraction excludes every observed colour.')
    return result


def palette_map(frame, region, swatches, tolerance):
    threshold = number(tolerance, 'Colour map tolerance', 0.01, 80)
    rgb = frame.rgb[region.slices]
    opaque = frame.valid[region.slices]
    result = np.empty_like(rgb)
    rejections = np.zeros(opaque.shape, dtype=bool)
    assignments = np.zeros(opaque.shape, dtype=np.int16)
    for start in range(0, region.height, 90):
        stop = min(start + 90, region.height)
        lab = rgb_lab(rgb[start:stop])
        best = np.full(lab.shape[:2], np.inf)
        labels = np.zeros(lab.shape[:2], dtype=np.int16)
        for index, swatch in enumerate(swatches):
            distances = delta_e(lab, swatch.lab)
            better = distances < best
            labels[better] = index
            best[better] = distances[better]
        colours = np.stack([item.rgb for item in swatches])
        approved = best <= threshold
        result[start:stop] = np.where(approved[:, :, None], colours[labels], [48, 55, 54])
        rejections[start:stop] = ~approved & opaque[start:stop]
        assignments[start:stop] = labels
    popular = np.bincount(assignments[opaque & ~rejections], minlength=len(swatches))
    rows = []
    for swatch, amount in zip(swatches, popular):
        row = swatch.row()
        row.update({'mapped_pixels': int(amount), 'mapped_fraction': round(float(amount / opaque.sum()), 5)})
        rows.append(row)
    details = {'unmapped_pixels': int(rejections.sum()), 'opaque_pixels': int(opaque.sum()), 'region': region.plain(), 'tolerance': threshold}
    return rows, details, encode_frame(Frame(result, opaque))


def compare_colour_photos(first, second, region, minimum_difference):
    if first.shape != second.shape:
        raise WorkbenchError('Register the comparison photo first so the regions share a canvas.')
    first_slice = first.rgb[region.slices]
    second_slice = second.rgb[region.slices]
    valid = first.valid[region.slices] & second.valid[region.slices]
    if valid.sum() < 16:
        raise WorkbenchError('The selected area has fewer than sixteen comparable samples.')
    threshold = number(minimum_difference, 'Visible difference limit', 0.1, 65)
    distances = np.zeros(valid.shape, dtype=np.float64)
    lightness = np.zeros(valid.shape, dtype=np.float64)
    for start in range(0, region.height, 160):
        stop = min(start + 160, region.height)
        first_lab = rgb_lab(first_slice[start:stop])
        second_lab = rgb_lab(second_slice[start:stop])
        distances[start:stop] = delta_e(first_lab, second_lab)
        lightness[start:stop] = second_lab[:, :, 0] - first_lab[:, :, 0]
    changed = valid & (distances >= threshold)
    rows = [
        {'metric': 'Colour shift ΔE00', 'all': percentile_stats(distances[valid]), 'changed': percentile_stats(distances[changed])},
        {'metric': 'Lightness change ΔL*', 'all': percentile_stats(lightness[valid]), 'changed': percentile_stats(lightness[changed])},
    ]
    details = {
        'box': region.plain(), 'count': int(valid.sum()), 'missing_pixels': int(valid.size - valid.sum()),
        'changed_pixels': int(changed.sum()), 'changed_fraction': round(float(changed.sum() / valid.sum()), 5),
        'threshold_de00': threshold,
    }
    concentrations = heat_frame(distances, valid, 0, threshold * 2.5, [(30, 47, 54), (60, 133, 130), (222, 195, 120), (235, 101, 64)])
    lit = heat_frame(lightness, valid, -18, 18, [(60, 80, 159), (109, 128, 128), (239, 191, 100)])
    return rows, details, {'colour-difference.png': encode_frame(concentrations), 'lightness-change.png': encode_frame(lit)}


def compare_cleaning(first, second, treatment_regions, neutral, maximum_ref_loss, minimum_stain_reduction):
    if first.shape != second.shape:
        raise WorkbenchError('Use an aligned after-cleaning photo.')
    reference_box = box(neutral, first.shape, 4, name='Untreated control area')
    reference_first = sample_swatch(first, reference_box, 'Control before')
    reference_second = sample_swatch(second, reference_box, 'Control after')
    control_shift = float(delta_e(reference_first.lab, reference_second.lab))
    ceiling = number(maximum_ref_loss, 'Maximum control colour shift', 0.1, 50)
    floor = number(minimum_stain_reduction, 'Minimum lightness increase', 0.1, 50)
    samples = take_swatches(first, treatment_regions)
    after_samples = []
    rows = []
    for first_sample in samples:
        other_sample = sample_swatch(second, first_sample.bounds, first_sample.name)
        after_samples.append(other_sample)
        light_delta = float(other_sample.lab[0] - first_sample.lab[0] - (reference_second.lab[0] - reference_first.lab[0]))
        colour_delta = float(delta_e(first_sample.lab, other_sample.lab))
        valid = min(first_sample.ratio, other_sample.ratio) >= 0.6
        status = 'pass' if valid and control_shift <= ceiling and light_delta >= floor else 'review'
        rows.append({
            'area': first_sample.name, 'before': rgb_hex(first_sample.rgb), 'after': rgb_hex(other_sample.rgb),
            'delta_e': round(colour_delta, 3), 'control_adjusted_lightening': round(light_delta, 3), 'status': status,
            'samples_supported': valid, 'box': first_sample.bounds.plain(),
        })
    details = {'control_shift': round(control_shift, 3), 'control_ok': control_shift <= ceiling, 'min_lightening': floor,
               'processed_areas': len(rows), 'passed_areas': sum(r['status'] == 'pass' for r in rows)}
    artifacts = {'before-areas.png': annotate_swatches(first, samples + [reference_first]),
                 'after-areas.png': annotate_swatches(second, after_samples + [reference_second])}
    return rows, details, artifacts


def colour_hotspots(first, second, region, minimum_difference, min_area):
    if first.shape != second.shape:
        raise WorkbenchError('Use the registered comparison on the same image canvas.')
    threshold = number(minimum_difference, 'Colour-only threshold', 0.1, 70)
    minimum = integer(min_area, 'Minimum patch size', 3, 200000)
    valid = first.valid[region.slices] & second.valid[region.slices]
    rgb_a = first.rgb[region.slices]
    rgb_b = second.rgb[region.slices]
    changes = np.empty(valid.shape, dtype=np.float64)
    for start in range(0, region.height, 180):
        stop = min(start + 180, region.height)
        changes[start:stop] = delta_e(rgb_lab(rgb_a[start:stop]), rgb_lab(rgb_b[start:stop]))
    labels, components = connected(valid & (changes >= threshold), minimum_area=minimum, connectivity=2)
    base, draw, blank = make_overlay(first)
    rows = []
    for index, item in enumerate(components[:150], 1):
        local = Box(*item['box'])
        mask = labels[local.slices] == item['label']
        local_change = changes[local.slices][mask]
        xx = region.x0 + item['center'][0]
        yy = region.y0 + item['center'][1]
        bounds = [local.x0 + region.x0, local.y0 + region.y0, local.x1 + region.x0, local.y1 + region.y0]
        draw.rectangle(bounds, outline=(244, 174, 83, 255), width=2)
        tag(draw, (xx + 4, yy), f'C{index}', size=12)
        rows.append({'id': f'C{index}', 'box': bounds, 'center': [xx, yy], 'pixels': item['area'], 'delta_e': percentile_stats(local_change)})
    qualifying = int(sum(item['area'] for item in components))
    return rows, {'support_pixels': int(valid.sum()), 'qualifying_pixels': qualifying,
                  'patches': len(components), 'listed': len(rows)}, composite_overlay(base, blank)
