from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from math import ceil, hypot

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

from .fabrication import donor_from_metadata, stock_remainder, template_from_metadata, verify_fit
from .geometry import measure_path, points_evidence
from .imaging import (
    Frame, WorkbenchError, composite_overlay, encode_image, integer, lengths, make_overlay, measure_font, number,
    option, points, polygon_area, polygon_mask, round_vector, string, tag, validate_polygon, values,
)

CATEGORIES = ('crack', 'loose', 'missing', 'deposit', 'grout', 'glaze', 'other')
PRIORITIES = ('routine', 'soon', 'urgent')
STATES = ('open', 'monitor', 'treated', 'closed')
TRANSITIONS = {'open': {'monitor', 'treated'}, 'monitor': {'open', 'treated', 'closed'},
               'treated': {'open', 'monitor', 'closed'}, 'closed': {'open'}}
PRIORITY_TINT = {'routine': (101, 196, 174), 'soon': (234, 170, 76), 'urgent': (239, 103, 83)}


@dataclass(frozen=True)
class Mark:
    kind: str
    coordinates: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    area_px: float
    length_px: float

    def json(self):
        return {'kind': self.kind, 'coordinates': round_vector(self.coordinates, 3),
                'bounds': [*round_vector(self.minimum, 3), *round_vector(self.maximum, 3)],
                'area_px': round(self.area_px, 3), 'length_px': round(self.length_px, 3)}


def mark_geometry(frame, kind, coordinates):
    kind = option(kind, ('pin', 'line', 'outline'), 'Mark geometry')
    minimum, maximum = {'pin': (1, 1), 'line': (2, 90), 'outline': (3, 90)}[kind]
    vertices = points(coordinates, 'Condition mark', minimum, maximum, frame.shape)
    support, _ = points_evidence(frame, vertices)
    if not support.all():
        raise WorkbenchError('Place each mark anchor on visible evidence in the source photo.')
    if kind == 'outline':
        validate_polygon(vertices, 'Condition mark')
    length = float(lengths(vertices, closed=kind == 'outline').sum()) if kind != 'pin' else 0
    if kind == 'line' and length < 1:
        raise WorkbenchError('A line mark needs separate points.')
    area = abs(polygon_area(vertices)) if kind == 'outline' else 0
    return Mark(kind, vertices, vertices.min(axis=0), vertices.max(axis=0), area, length)


def register_mark(repo, board, payload):
    photo = payload.get('photo')
    frame = repo.photo_frame(board, photo)
    mark = mark_geometry(frame, payload.get('geometry_kind', 'pin'), payload.get('coordinates'))
    label = string(payload.get('label'), 'Condition label', 95)
    category = option(payload.get('category'), CATEGORIES, 'Condition category')
    priority = option(payload.get('priority', 'routine'), PRIORITIES, 'Priority')
    notes = string(payload.get('notes', ''), 'Field notes', 1400, allow_empty=True)
    evidence = payload.get('result') or None
    return repo.add_observation(board, photo, evidence, mark.json(), label, category, priority, notes)


def change_mark(repo, board, key, payload):
    revision = integer(payload.get('version'), 'Review version', 1, 999999)
    priority = option(payload.get('priority'), PRIORITIES, 'Priority')
    new_status = option(payload.get('status'), STATES, 'Condition status')
    notes = string(payload.get('notes', ''), 'Field notes', 1400, allow_empty=True)
    return repo.update_observation(board, key, revision, priority, new_status, notes, TRANSITIONS)


def cut_confirmation(repo, board, request):
    selected = integer(request.get('option'), 'Cut option', 1, 25)
    artifact = request.get('fit')
    label = string(request.get('label', ''), 'Cut ticket', 100, allow_empty=True)
    samples = {}

    def check(donor_op, template_op, past, selection, resolution):
        donor = donor_from_metadata(donor_op['details']['donor'])
        template = template_from_metadata(template_op['details']['template'])
        raw = samples.get(donor.photograph)
        if raw is None:
            raw = repo.photo_frame(board, donor.photograph)
            samples[donor.photograph] = raw
        verify_fit(raw, template, donor, past, selection, resolution)

    cut, created = repo.commit_cut(board, artifact, selected, label, check)
    return {'cut': cut, 'created': created}


def draw_condition_marks(frame, observations, selected=None):
    base, draw, blank = make_overlay(frame)
    for index, item in enumerate(observations, 1):
        geometry = item['geometry']
        vertices = [tuple(pair) for pair in geometry['coordinates']]
        color = PRIORITY_TINT[item['priority']]
        if item['status'] == 'closed':
            color = (173, 174, 160)
        prominence = 4 if selected == item['id'] else 2
        if geometry['kind'] == 'pin':
            x, y = vertices[0]
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(*color, 225), outline=(22, 45, 46, 255), width=prominence)
        elif geometry['kind'] == 'line':
            draw.line(vertices, fill=(*color, 245), width=prominence + 1, joint='curve')
        else:
            draw.polygon(vertices, fill=(*color, 36), outline=(*color, 249), width=prominence)
        x, y = vertices[0]
        tag(draw, (x + 9, max(1, y - 10)), f'{index}. {item["label"][:23]}', fill=(*color, 255), size=12)
    return composite_overlay(base, blank)


def mark_measurements(frame, observations, mm_scale):
    sx, sy = mm_scale
    rows = []
    for i, mark in enumerate(observations, 1):
        geometry = mark['geometry']
        positions = np.asarray(geometry['coordinates'], dtype=np.float64)
        extent = geometry['kind']
        support = None
        polygon_size = None
        span = None
        if extent == 'outline':
            mask = polygon_mask(frame.shape, positions)
            count = np.count_nonzero(mask)
            support = np.count_nonzero(frame.valid & mask) / max(1, count)
            polygon_size = abs(polygon_area(positions * [sx, sy]))
        if extent in ('line', 'outline'):
            span = lengths(positions * [sx, sy], extent == 'outline').sum()
        rows.append({'mark': i, 'id': mark['id'], 'label': mark['label'], 'geometry': extent, 'category': mark['category'],
                     'priority': mark['priority'], 'status': mark['status'], 'measured_mm': None if span is None else round(float(span), 4),
                     'area_mm2': None if polygon_size is None else round(float(polygon_size), 4),
                     'area_evidence': None if support is None else round(support, 4), 'bounds': geometry['bounds'], 'notes': mark['notes']})
    return rows


def condition_register(frame, observations, mm_scale, requested_states, requested_categories):
    states = [option(item, STATES, 'Condition status') for item in values(requested_states, 'Included states', 1, len(STATES))]
    categories = [option(item, CATEGORIES, 'Condition category') for item in values(requested_categories, 'Included categories', 1, len(CATEGORIES))]
    selected = [item for item in observations if item['status'] in states and item['category'] in categories]
    chosen = sorted(selected, key=lambda item: (-PRIORITIES.index(item['priority']), STATES.index(item['status']), item['label'].casefold()))
    overview = draw_condition_marks(frame, chosen)
    rows = mark_measurements(frame, chosen, mm_scale)
    summary = {'shown': len(chosen), 'photo_marks': len(observations), 'states': dict(Counter(item['status'] for item in chosen)),
               'priorities': dict(Counter(item['priority'] for item in chosen)), 'categories': dict(Counter(item['category'] for item in chosen))}
    return rows, summary, overview


def _wrapped(draw, text, width, font_size, max_lines):
    font = measure_font(font_size)
    lines = []
    for paragraph in text.splitlines() or ['']:
        current = ''
        for word in paragraph.split():
            maybe = f'{current} {word}'.strip()
            if draw.textlength(maybe, font=font) <= width:
                current = maybe
                continue
            if current:
                lines.append(current)
                current = ''
            if draw.textlength(word, font=font) > width:
                fitted = ''
                for char in word:
                    if draw.textlength(fitted + char, font=font) > width:
                        lines.append(fitted)
                        fitted = char
                    else:
                        fitted += char
                current = fitted
            else:
                current = word
        if current:
            lines.append(current)
    if len(lines) > max_lines:
        return lines[:max_lines - 1] + [lines[max_lines - 1][:32] + '…']
    return lines


def _tile_frame(frame, observation, margin):
    bounds = observation['geometry']['bounds']
    dx = max(margin, (bounds[2] - bounds[0]) * 0.25)
    dy = max(margin, (bounds[3] - bounds[1]) * 0.25)
    start_x = max(0, int(np.floor(bounds[0] - dx)))
    stop_x = min(frame.width, int(np.ceil(bounds[2] + dx + 1)))
    start_y = max(0, int(np.floor(bounds[1] - dy)))
    stop_y = min(frame.height, int(np.ceil(bounds[3] + dy + 1)))
    local = Frame(frame.rgb[start_y:stop_y, start_x:stop_x], frame.valid[start_y:stop_y, start_x:stop_x])
    base, draw, layer = make_overlay(local)
    coordinates = np.asarray(observation['geometry']['coordinates']) - [start_x, start_y]
    vertices = [tuple(item) for item in coordinates]
    tint = PRIORITY_TINT[observation['priority']]
    if len(vertices) == 1:
        x, y = vertices[0]
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(*tint, 255), width=2)
    elif observation['geometry']['kind'] == 'outline':
        draw.polygon(vertices, outline=(*tint, 255), width=2)
    else:
        draw.line(vertices, fill=(*tint, 255), width=2)
    return Image.alpha_composite(base, layer), [start_x, start_y, stop_x, stop_y]


def report_condition(frame, markers, label, notes, photo_name, max_pins):
    paper_title = string(label, 'Survey sheet caption', 100)
    paper_notes = string(notes, 'Survey sheet notes', 1600, allow_empty=True)
    cap = integer(max_pins, 'Maximum marks on the sheet', 1, 140)
    distinguished = sorted(markers, key=lambda mark: (-PRIORITIES.index(mark['priority']), STATES.index(mark['status']), mark['label'].casefold()))
    chosen = distinguished[:cap]
    printable = (1240, 1754)
    foreground = (33, 54, 55)
    background = (251, 247, 232)
    paper = Image.new('RGB', printable, background)
    draw = ImageDraw.Draw(paper)
    draw.text((56, 52), paper_title, fill=foreground, font=measure_font(46))
    draw.text((58, 122), photo_name, fill=(81, 106, 99), font=measure_font(25))
    draw.line((56, 174, 1184, 174), fill=(119, 156, 146), width=2)
    meta_start = 200
    for content in _wrapped(draw, paper_notes, 1100, 21, 5):
        draw.text((58, meta_start), content, fill=(81, 106, 99), font=measure_font(21))
        meta_start += 30
    overview = Image.open(BytesIO(draw_condition_marks(frame, chosen)))
    overview.thumbnail((1128, 898), Image.Resampling.LANCZOS)
    paper.paste((31, 48, 48), (56, meta_start + 12, 1184, meta_start + 12 + overview.height))
    paper.paste(overview, (56 + (1128 - overview.width) // 2, meta_start + 12), overview)
    key_height = meta_start + 42 + overview.height
    state_numbers = Counter(item['status'] for item in chosen)
    priority_numbers = Counter(item['priority'] for item in chosen)
    for i, priority in enumerate(PRIORITIES):
        x = 60 + i * 350
        draw.ellipse((x, key_height, x + 18, key_height + 18), fill=PRIORITY_TINT[priority])
        draw.text((x + 31, key_height - 5), f'{priority.capitalize()}: {priority_numbers[priority]}', fill=foreground, font=measure_font(23))
    counts = ' / '.join(f'{count} {state}' for state, count in state_numbers.items()) or 'No marked conditions'
    draw.text((58, key_height + 43), counts, fill=(81, 106, 99), font=measure_font(21))
    if len(chosen) < len(markers):
        draw.text((58, key_height + 84), f'{len(chosen)} of {len(markers)} marks included', fill=(141, 91, 64), font=measure_font(19))
    pages = [paper]
    rows = []
    for start in range(0, len(chosen), 10):
        page = Image.new('RGB', printable, background)
        brush = ImageDraw.Draw(page)
        brush.text((58, 56), f'{paper_title} | Details', fill=foreground, font=measure_font(29))
        brush.line((56, 111, 1184, 111), fill=(119, 156, 146), width=2)
        for offset, mark in enumerate(chosen[start:start + 10]):
            col = offset % 2
            vertical = offset // 2
            x = 58 + col * 565
            top = 133 + vertical * 315
            focus, box_value = _tile_frame(frame, mark, 25)
            focus.thumbnail((510, 145), Image.Resampling.LANCZOS)
            page.paste((37, 57, 55), (x, top, x + 518, top + 148))
            page.paste(focus, (x + (518 - focus.width) // 2, top + (148 - focus.height) // 2), focus)
            title = f'{start + offset + 1}. {mark["label"]}'
            for i, line in enumerate(_wrapped(brush, title, 512, 19, 2)):
                brush.text((x, top + 159 + i * 21), line, fill=foreground, font=measure_font(19))
            brush.text((x, top + 207), f'{mark["category"]} / {mark["priority"]} / {mark["status"]}', fill=foreground, font=measure_font(15))
            for i, line in enumerate(_wrapped(brush, mark['notes'], 512, 14, 3)):
                brush.text((x, top + 233 + i * 18), line, fill=(81, 106, 99), font=measure_font(14))
            rows.append({'rank': len(rows) + 1, 'mark': mark['id'], 'source_crop': box_value, 'page': len(pages) + 1})
        brush.text((58, 1690), str(len(pages) + 1), fill=(81, 106, 99), font=measure_font(16))
        pages.append(page)
    preview = paper.copy()
    preview.thumbnail((820, 1050), Image.Resampling.LANCZOS)
    files = {'condition-survey.pdf': encode_image(paper, 'PDF', resolution=150, save_all=True, append_images=pages[1:]),
             'survey-preview.png': encode_image(preview)}
    return rows, {'pages': len(pages), 'listed_marks': len(chosen), 'photo_marks': len(markers)}, files
