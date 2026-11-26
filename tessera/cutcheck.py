from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .fabrication import donor_overlay
from .geometry import segment_support
from .imaging import (
    Frame, WorkbenchError, composite_overlay, encode_frame, encode_image, make_overlay, measure_font, number,
    points, polygon_area, polygon_mask, round_vector, string, tag, validate_polygon,
)


@dataclass(frozen=True)
class FitComparison:
    actual_mm: np.ndarray
    ideal_mm: np.ndarray
    shape_errors: np.ndarray
    angle_deg: float
    shift_mm: np.ndarray


def _registered_actual(actual, reference, observed, expected):
    origin = observed.mean(axis=0)
    anchor = expected.mean(axis=0)
    design = (observed - origin).T @ (expected - anchor)
    left, singular, right = np.linalg.svd(design)
    if singular[0] < 1e-5:
        raise WorkbenchError('Check marks must be distributed around the cut piece.')
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        flip = np.diag([1, -1])
        rotation = left @ flip @ right
    transformed = (actual - origin) @ rotation + anchor
    shifts = (observed - origin) @ rotation + anchor - expected
    angle = np.degrees(np.arctan2(rotation[0, 1], rotation[0, 0]))
    return FitComparison(transformed, reference, np.linalg.norm(shifts, axis=1), float(angle), anchor - origin @ rotation)


def _comparison_grid(fitted, density):
    union = np.vstack([fitted.actual_mm, fitted.ideal_mm])
    low = union.min(axis=0) - 2
    high = union.max(axis=0) + 2
    width, height = np.maximum(8, np.ceil((high - low) * density).astype(int) + 1)
    if width * height > 1_500_000 or max(width, height) > 2000:
        raise WorkbenchError('Choose a smaller outline or a lower verification resolution.')
    actual_mask = polygon_mask((height, width), (fitted.actual_mm - low) * density)
    expected_mask = polygon_mask((height, width), (fitted.ideal_mm - low) * density)
    return actual_mask, expected_mask, low


def _shape_agreement(actual, expected, density):
    added = actual & ~expected
    missing = expected & ~actual
    if not actual.any() or not expected.any():
        raise WorkbenchError('Choose a finer inspection resolution for this piece.')
    excess_depth = ndimage.distance_transform_edt(~expected) / density
    missing_depth = ndimage.distance_transform_edt(~actual) / density
    extra_max = float(excess_depth[added].max()) if added.any() else 0.0
    missing_max = float(missing_depth[missing].max()) if missing.any() else 0.0
    shared = actual & expected
    return added, missing, shared, extra_max, missing_max


def _cut_overlay(frame, outline, observed):
    base, draw, layer = make_overlay(frame)
    draw.polygon([tuple(item) for item in outline], fill=(109, 209, 186, 67), outline=(117, 228, 183, 255), width=2)
    for i, xy in enumerate(observed, 1):
        x, y = xy
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(246, 188, 92, 255), outline=(26, 39, 38, 255))
        tag(draw, xy + [5, -9], str(i), size=12)
    return composite_overlay(base, layer)


def compare_cut_piece(frame, template, actual_outline, observation_marks, witness_marks, mm_per_px, density, material_loss, trim_excess, alignment_slack):
    raw_outline = validate_polygon(points(actual_outline, 'Cut piece outline', 3, 90, frame.shape), 'Cut piece outline')
    observed = points(observation_marks, 'Photo check marks', 2, 16, frame.shape)
    expected = points(witness_marks, 'Template check marks (mm)', 2, 16)
    if len(observed) != len(expected):
        raise WorkbenchError('Enter each check mark once per outline, in the same order.')
    if any(item['missing_samples'] for item in segment_support(frame, raw_outline, closed=True)):
        raise WorkbenchError('All cut outline edges must remain visible in the inspection photo.')
    nominal = number(mm_per_px, 'Cut inspection mm per pixel', .005, 100)
    resolution = number(density, 'Inspection samples per mm', .5, 12)
    inner_max = number(material_loss, 'Allowable material loss', .05, 500)
    trim_max = number(trim_excess, 'Allowable trim excess', .05, 500)
    alignment_max = number(alignment_slack, 'Allowed check mark residual', .04, 80)
    if np.linalg.norm(expected[1] - expected[0]) < .5 or np.linalg.norm(observed[1] - observed[0]) * nominal < .5:
        raise WorkbenchError('Choose check marks at least half a millimeter apart.')
    edges = template.points_mm
    fit = _registered_actual(raw_outline * nominal, edges, observed * nominal, expected)
    real_mask, exact_mask, anchor = _comparison_grid(fit, resolution)
    large, small, equal, extra, missing = _shape_agreement(real_mask, exact_mask, resolution)
    marker_valid = bool(fit.shape_errors.max() <= alignment_max)
    if not marker_valid:
        state = 'check alignment'
    elif missing > inner_max:
        state = 'recut'
    elif extra > trim_max:
        state = 'trim'
    else:
        state = 'fits template'
    rgb = np.zeros((*real_mask.shape, 3), dtype=np.uint8)
    rgb[large] = [231, 147, 70]
    rgb[small] = [220, 84, 73]
    rgb[equal] = [91, 179, 153]
    resulting_frame = Frame(rgb, real_mask | exact_mask)
    stats = {'status': state, 'marker_valid': marker_valid, 'reported_excess_mm': round(extra, 4), 'reported_loss_mm': round(missing, 4),
             'area_actual_mm2': round(abs(polygon_area(fit.actual_mm)), 4), 'area_expected_mm2': round(abs(polygon_area(edges)), 4),
             'shape_samples_per_mm': resolution, 'maximum_witness_error_mm': round(float(fit.shape_errors.max()), 5),
             'pose_rotation_deg': round(fit.angle_deg, 5), 'pose_shift_mm': round_vector(fit.shift_mm, 5), 'comparison_grid_origin_mm': round_vector(anchor, 5)}
    rows = []
    for index, (photo_point, template_point, error) in enumerate(zip(observed, expected, fit.shape_errors), 1):
        rows.append({'witness': index, 'source_photo': round_vector(photo_point), 'template_mm': round_vector(template_point),
                     'residual_mm': round(float(error), 5), 'within_tolerance': bool(error <= alignment_max)})
    return rows, stats, {'shape-comparison.png': encode_frame(resulting_frame), 'cut-photo-evidence.png': _cut_overlay(frame, raw_outline, observed)}


def _diagram(size, vertices, title):
    colors = ((239, 231, 212), (100, 149, 130), (49, 75, 71))
    canvas = Image.new('RGB', size, colors[0])
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 19), title, font=measure_font(30), fill=colors[2])
    coords = np.array(vertices, dtype=float)
    slack = coords.max(axis=0) - coords.min(axis=0)
    inset = np.array([23, 64])
    drawing = coords - coords.min(axis=0)
    factor = float(np.min((np.array(size) - inset - [25, 27]) / np.maximum(slack, 1)))
    outline = drawing * factor + inset
    draw.polygon([tuple(item) for item in outline], fill=colors[1], outline=colors[2], width=3)
    for index, xy in enumerate(outline, 1):
        tag(draw, xy + [2, 2], str(index), size=10)
    return canvas


def issue_ticket(frame, donor, template, saved_cut, note):
    raw = saved_cut['placement']
    caption = string(note, 'Stock issue note', 130, allow_empty=True)
    overview = Image.open(BytesIO(donor_overlay(frame, donor, [raw]))).convert('RGB')
    overview.thumbnail((810, 670), Image.Resampling.LANCZOS)
    report = Image.new('RGB', (895, 1110), (246, 239, 218))
    draw = ImageDraw.Draw(report)
    head = (35, 59, 59)
    accent = (76, 102, 92)
    draw.text((26, 22), f'Stock issue · {saved_cut["name"][:41]}', font=measure_font(34), fill=head)
    draw.text((29, 76), f'{donor.title} / {raw["angle_deg"]:.0f}° / {raw["allowance_mm"]:.2f} mm tooling allowance', font=measure_font(20), fill=accent)
    draw.text((29, 108), f'Ticket {saved_cut["id"]} · {saved_cut["issued_at"][:10]}', font=measure_font(17), fill=accent)
    draw.text((29, 135), caption[:130], font=measure_font(14), fill=accent)
    report.paste(overview, (28, 168))
    sketch = _diagram((420, 258), template.points_mm, 'Traced template')
    report.paste(sketch, (28, 820))
    for index, line in enumerate(('Check physical stock ID before cutting.', 'White marks are traced donor vertices.', 'Sampled clearance is a photo estimate.')):
        draw.text((477, 843 + index * 32), line, font=measure_font(16), fill=head)
    details = {'ticket': saved_cut['id'], 'donor': donor.title, 'template': template.title, 'cut_angle': raw['angle_deg'],
               'source_photo': donor.photograph, 'nominal_area_mm2': round(abs(polygon_area(template.points_mm)), 4), 'note': caption}
    return details, {'cut-ticket.pdf': encode_image(report, 'PDF', resolution=110), 'cut-ticket-preview.png': encode_image(report)}
