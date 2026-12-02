"""Reusable layered cleaning sheet for the ``cleaning`` workbench tool.

The conservation bench photographs a small stratigraphy card beside every
trial.  Reading the card from the outside inward yields the supported red and
blue stain layers and stops at the first gold original-glaze cell.  A single
gel colour is swept over the whole piece per round: a red gel only lifts the
current outermost red stain, a blue gel only the current outermost blue stain.
Mismatched gels pass empty, no layer may be skipped and the original glaze is
never counted as lifted soil.

The same module reads a separate return photograph of the contact papers.  Its
first rows are the real rounds: the gel actually swept and the layer that was
lifted at each trial area, which must agree round by round with the adopted
plan.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from PIL import Image, ImageDraw

from .appearance import delta_e, rgb_hex
from .imaging import (
    WorkbenchError, encode_image, measure_font, number, rgb_lab,
)

RED = 'R'
BLUE = 'B'
GOLD = 'G'
VOID = 'V'      # photographed empty / practical blank code
CLEAR = 'T'     # transparent: missing evidence
UNKNOWN = 'U'   # opaque colour that matches none of the supplied codes

COLOUR_NAME = {RED: 'red', BLUE: 'blue', GOLD: 'gold glaze', VOID: 'empty',
               CLEAR: 'transparent', UNKNOWN: 'unknown colour'}
GEL_NAME = {RED: 'red gel', BLUE: 'blue gel'}

# Defaults for the bundled training sheet: cards A and B use the same column,
# four outside-in rows, and the return sheet carries three rounds plus the gel.
DEFAULT_CODES = {
    RED: [171, 48, 56], BLUE: [46, 115, 202], GOLD: [210, 177, 63], VOID: [228, 225, 213],
}
DEFAULT_PROFILE_X = {'A': 542, 'B': 580}
DEFAULT_PROFILE_ROWS = [362, 374, 386, 398]
DEFAULT_RETURN_ROWS = [362, 374, 386]
DEFAULT_RETURN_GEL_X = 620
DEFAULT_WINDOW = 4
DEFAULT_TOLERANCE = 14.0
MAX_ROUNDS = 3
GEL_PACKS = {RED: 2, BLUE: 2}
LIFT_CODES = (RED, BLUE, VOID)


@dataclass
class CellReading:
    area: str
    position: int
    x: int
    y: int
    code: str
    rgb: list
    hex: str
    delta_e: float
    note: str

    def row(self, section):
        return {
            'section': section, 'area': self.area, 'position': self.position, 'x': self.x, 'y': self.y,
            'code': self.code, 'reading': COLOUR_NAME[self.code], 'rgb': self.rgb, 'hex': self.hex,
            'delta_e': self.delta_e, 'note': self.note,
        }


def _integer(value, name, minimum=0, maximum=100_000):
    return int(number(value, name, minimum, maximum))


def read_config(settings):
    """Validate the layer-sheet settings and normalise every coordinate."""
    raw_codes = settings.get('codes') or DEFAULT_CODES
    if not isinstance(raw_codes, dict):
        raise WorkbenchError('Layer colour codes must be an object of RGB triplets.')
    codes = {}
    for code, default in DEFAULT_CODES.items():
        triplet = raw_codes.get(code, default)
        if not isinstance(triplet, (list, tuple)) or len(triplet) != 3:
            raise WorkbenchError(f'The {COLOUR_NAME[code]} layer code needs three RGB channels.')
        codes[code] = tuple(_integer(channel, f'{code} colour channel', 0, 255) for channel in triplet)
    tolerance = number(settings.get('tolerance', DEFAULT_TOLERANCE), 'Layer colour tolerance', 0.5, 60)
    window = _integer(settings.get('window', DEFAULT_WINDOW), 'Sampling window radius', 0, 40)

    profile = settings.get('profile') or {}
    if not isinstance(profile, dict):
        raise WorkbenchError('Profile card positions must be supplied as an object.')
    columns = profile.get('columns') or DEFAULT_PROFILE_X
    rows = profile.get('rows') or DEFAULT_PROFILE_ROWS
    if not isinstance(columns, dict) or not set(columns) >= {'A', 'B'}:
        raise WorkbenchError('Give profile card centre X coordinates for both areas A and B.')
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 12:
        raise WorkbenchError('Give one to twelve outside-in profile card rows.')
    profile_cfg = {
        'columns': {area: _integer(columns[area], f'profile column {area}') for area in ('A', 'B')},
        'rows': [_integer(value, 'profile row') for value in rows],
    }

    contact = settings.get('return') or {}
    if not isinstance(contact, dict):
        raise WorkbenchError('Return contact positions must be supplied as an object.')
    contact_rows = contact.get('rows') or DEFAULT_RETURN_ROWS
    contact_columns = contact.get('columns') or DEFAULT_PROFILE_X
    gel_x = contact.get('gel_x', DEFAULT_RETURN_GEL_X)
    if not isinstance(contact_rows, (list, tuple)) or not 1 <= len(contact_rows) <= MAX_ROUNDS:
        raise WorkbenchError(f'The return sheet may contain one to {MAX_ROUNDS} real rounds.')
    if not isinstance(contact_columns, dict) or not set(contact_columns) >= {'A', 'B'}:
        raise WorkbenchError('Give return contact centre X coordinates for both areas A and B.')
    return_cfg = {
        'rows': [_integer(value, 'contact round row') for value in contact_rows],
        'columns': {area: _integer(contact_columns[area], f'contact column {area}') for area in ('A', 'B')},
        'gel_x': _integer(gel_x, 'contact gel column'),
    }
    return {'codes': codes, 'tolerance': tolerance, 'window': window,
            'profile': profile_cfg, 'return': return_cfg}


def _sample_cell(frame, x, y, radius, tolerance, codes):
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(frame.width, x + radius + 1), min(frame.height, y + radius + 1)
    if x0 >= frame.width or y0 >= frame.height or x1 <= 0 or y1 <= 0:
        return CellReading('', 0, x, y, CLEAR, None, None, None, 'position is outside the photograph')
    rgb_pixels = frame.rgb[y0:y1, x0:x1]
    valid = frame.valid[y0:y1, x0:x1]
    support = float(valid.mean())
    median = np.median(rgb_pixels[valid], axis=0) if valid.any() else np.zeros(3)
    rgb = [int(round(channel)) for channel in median]
    if support < 0.6:
        return CellReading('', 0, x, y, CLEAR, rgb, rgb_hex(np.asarray(rgb)), None,
                           f'only {support:.0%} opaque evidence (transparent is missing evidence)')
    reference_lab = rgb_lab(np.asarray([codes[code] for code in (RED, BLUE, GOLD, VOID)], dtype=float))
    distance = delta_e(rgb_lab(np.asarray([rgb], dtype=float)), reference_lab)
    ranked = sorted(zip((RED, BLUE, GOLD, VOID), distance), key=lambda item: item[1])
    code, best = ranked[0]
    if best > tolerance:
        return CellReading('', 0, x, y, UNKNOWN, rgb, rgb_hex(np.asarray(rgb)), round(best, 2),
                           f'closest code {COLOUR_NAME[code]} is ΔE00 {best:.1f}, beyond tolerance {tolerance:g}')
    return CellReading('', 0, x, y, code, rgb, rgb_hex(np.asarray(rgb)), round(best, 2),
                       f'{COLOUR_NAME[code]} code, ΔE00 {best:.1f}')


def read_profile(frame, config):
    """Read both stratigraphy cards outside-in and stop at the first gold."""
    readings = []
    stacks = {}
    hold_reasons = []
    for area in ('A', 'B'):
        stack = []
        gold_found = False
        for position, y in enumerate(config['profile']['rows'], start=1):
            cell = _sample_cell(frame, config['profile']['columns'][area], y,
                                config['window'], config['tolerance'], config['codes'])
            cell.area = area
            cell.position = position
            readings.append(cell)
            if cell.code == CLEAR:
                hold_reasons.append(f'area {area} profile cell {position} is transparent (missing evidence)')
                continue
            if cell.code == UNKNOWN:
                hold_reasons.append(f'area {area} profile cell {position} matches no supplied layer code')
                continue
            if cell.code == VOID:
                hold_reasons.append(f'area {area} profile cell {position} is an empty cell before the gold glaze')
                continue
            if cell.code == GOLD:
                gold_found = True
                break
            stack.append(cell.code)
        stacks[area] = stack
        if not gold_found:
            hold_reasons.append(f'area {area} profile card never reaches the gold original glaze')
    return readings, stacks, hold_reasons


def simulate(gel_sequence, stack):
    """Return the lifted layer per round and the layers left on the piece."""
    remaining = list(stack)
    lifts = []
    for gel in gel_sequence:
        if remaining and remaining[0] == gel:
            lifts.append(remaining.pop(0))
        else:
            lifts.append(VOID)
    return lifts, remaining


def candidate_sequences():
    """Every legal shared gel order: up to three rounds, two packs per gel."""
    sequences = []
    for length in range(1, MAX_ROUNDS + 1):
        for choices in product((RED, BLUE), repeat=length):
            if choices.count(RED) <= GEL_PACKS[RED] and choices.count(BLUE) <= GEL_PACKS[BLUE]:
                sequences.append(''.join(choices))
    # Shorter plans first, then red before blue, so the adopted plan is stable.
    return sorted(sequences, key=lambda item: (len(item), item))


def choose_plan(stacks, hold_reasons):
    """Pick one whole-piece gel order that protects both trial areas."""
    candidates = []
    for sequence in candidate_sequences():
        outcome = {}
        for area in ('A', 'B'):
            lifts, remaining = simulate(sequence, stacks[area])
            outcome[area] = {'lifts': lifts, 'remaining': remaining,
                             'delivered': not remaining, 'glaze_touched': False}
        delivered = [area for area in ('A', 'B') if outcome[area]['delivered']]
        candidates.append({'sequence': sequence, 'outcome': outcome,
                           'delivered_count': len(delivered), 'delivered': delivered})
    best = max(candidates, key=lambda item: (item['delivered_count'], -len(item['sequence'])))
    plan_hold = list(hold_reasons)
    if best['delivered_count'] == 0:
        plan_hold.append('no legal three-round gel order cleans either area to the gold glaze')
        return None, best, candidates, plan_hold
    if best['delivered_count'] < 2:
        blocked = next(area for area in ('A', 'B') if not best['outcome'][area]['delivered'])
        left = [COLOUR_NAME[code] for code in best['outcome'][blocked]['remaining']]
        plan_hold.append(
            f"no shared legal order fully cleans both areas; area {best['delivered'][0]} can be handed over, "
            f"area {blocked} still carries {', '.join(left)}")
        return None, best, candidates, plan_hold
    if plan_hold:
        # A sequence that cleans both exists, but the stratigraphy evidence is
        # incomplete or ambiguous: hold rather than issue a virtual order.
        return None, best, candidates, plan_hold
    return best, best, candidates, plan_hold


def read_contact(frame, config, gel_sequence, planned_lifts):
    """Read the return contact sheet and validate it against the adopted plan.

    ``planned_lifts[area]`` is the per-round lift expected at that area, where
    ``V`` is a planned empty pass.  Rows beyond the adopted plan are only
    accepted when blank: any extra gel or lifted soil rejects the return.
    """
    rows = []
    reasons = []
    blocked = False
    missing = False
    gel_codes = []
    plan_length = len(gel_sequence)
    for round_index, y in enumerate(config['return']['rows'], start=1):
        within_plan = round_index <= plan_length
        gel_cell = _sample_cell(frame, config['return']['gel_x'], y,
                                config['window'], config['tolerance'], config['codes'])
        gel_cell.area = 'gel'
        gel_cell.position = round_index
        gel_code = gel_cell.code
        if gel_code in (RED, BLUE):
            gel_codes.append(gel_code)
        rows.append({'section': 'contact-gel', 'round': round_index, 'area': 'whole piece',
                     'x': gel_cell.x, 'y': gel_cell.y, 'code': gel_code,
                     'reading': COLOUR_NAME[gel_code], 'hex': gel_cell.hex, 'delta_e': gel_cell.delta_e,
                     'note': gel_cell.note})
        if gel_code == CLEAR:
            if within_plan:
                missing = True
                reasons.append(f'round {round_index} gel cell is transparent: a required round was not photographed')
            continue
        if gel_code == UNKNOWN:
            missing = True
            reasons.append(f'round {round_index} gel cell matches no supplied code')
            continue
        if gel_code == GOLD:
            blocked = True
            reasons.append(f'round {round_index} gel cell records gold glaze instead of a red/blue gel')
            continue
        for area in ('A', 'B'):
            cell = _sample_cell(frame, config['return']['columns'][area], y,
                                config['window'], config['tolerance'], config['codes'])
            cell.area = area
            cell.position = round_index
            rows.append({'section': 'contact-lift', 'round': round_index, 'area': area,
                         'x': cell.x, 'y': cell.y, 'code': cell.code,
                         'reading': COLOUR_NAME[cell.code], 'hex': cell.hex, 'delta_e': cell.delta_e,
                         'note': cell.note})
            if cell.code == CLEAR:
                if within_plan:
                    missing = True
                    reasons.append(f'round {round_index} area {area} lift cell is transparent: a required round was not photographed')
                continue
            if cell.code == GOLD:
                blocked = True
                reasons.append(f'round {round_index} area {area} records gold glaze as lifted soil, which is never allowed')
                continue
            if cell.code == UNKNOWN:
                missing = True
                reasons.append(f'round {round_index} area {area} lift cell matches no supplied code')
                continue
            if not within_plan:
                if gel_code in (RED, BLUE):
                    blocked = True
                    reasons.append(f'round {round_index} sweeps {GEL_NAME[gel_code]} after the adopted plan had finished')
                if cell.code in (RED, BLUE):
                    blocked = True
                    reasons.append(f'round {round_index} area {area} lifts more soil after the adopted plan had finished')
                continue
            if cell.code not in LIFT_CODES:
                blocked = True
                reasons.append(f'round {round_index} area {area} contact code {cell.code} is not a lift record')
                continue
            expected_gel = gel_sequence[round_index - 1]
            expected_lift = planned_lifts[area][round_index - 1]
            if gel_code != expected_gel:
                blocked = True
                reasons.append(
                    f'round {round_index} used {GEL_NAME[gel_code]} but the adopted plan calls for {GEL_NAME[expected_gel]}')
            if cell.code in (RED, BLUE) and cell.code != gel_code:
                blocked = True
                reasons.append(
                    f'round {round_index} area {area} lifted {COLOUR_NAME[cell.code]} stain under a {GEL_NAME[gel_code]}: '
                    'a gel only lifts its own current outermost layer')
            if cell.code != expected_lift:
                if expected_lift == VOID:
                    blocked = True
                    reasons.append(
                        f'round {round_index} area {area} lifted {COLOUR_NAME[cell.code]} but the plan ends there on an empty '
                        'pass; the layer order does not match')
                elif cell.code == VOID:
                    blocked = True
                    reasons.append(
                        f'round {round_index} area {area} contact is empty but the plan expects a {COLOUR_NAME[expected_lift]} lift')
                else:
                    blocked = True
                    reasons.append(
                        f'round {round_index} area {area} lifted {COLOUR_NAME[cell.code]} out of order; the plan expects '
                        f'{COLOUR_NAME[expected_lift]} and layers cannot be skipped')

    if plan_length and len(config['return']['rows']) < plan_length:
        missing = True
        reasons.append(f'the adopted plan runs {plan_length} rounds but the return sheet only photographs '
                       f"{len(config['return']['rows'])} contact rows")
    status = 'reject' if blocked else 'hold' if missing else 'accept'
    if status == 'accept':
        reasons.append('every contact round matches the adopted gel order and the per-area lift sequence')
    return rows, {'status': status, 'reasons': reasons, 'gel_sequence': gel_codes,
                  'rounds_checked': len(config['return']['rows'])}

def _draw_card(draw, origin, readings, title, width=150, cell_h=46):
    x, y = origin
    font = measure_font(14)
    small = measure_font(11)
    draw.text((x, y), title, font=font, fill=(24, 42, 48))
    y += 22
    fill_map = {RED: (171, 48, 56), BLUE: (46, 115, 202), GOLD: (210, 177, 63),
                VOID: (228, 225, 213), CLEAR: (205, 205, 210), UNKNOWN: (96, 96, 102)}
    for cell in readings:
        draw.rectangle((x, y, x + width, y + cell_h), fill=fill_map[cell.code], outline=(31, 44, 47), width=2)
        caption = f"{cell.position}. {COLOUR_NAME[cell.code]}"
        ink = (255, 255, 255) if cell.code in (RED, BLUE, UNKNOWN) else (24, 42, 48)
        draw.text((x + 8, y + 8), caption, font=font, fill=ink)
        if cell.hex:
            draw.text((x + 8, y + 27), cell.hex, font=small, fill=ink)
        y += cell_h + 4
    return x + width, y


def profile_artifact(profile_rows, stacks, plan, hold_reasons):
    canvas = Image.new('RGB', (560, 360), (249, 244, 231))
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 14), 'Layered cleaning sheet - stratigraphy cards (outside -> in)',
              font=measure_font(18), fill=(34, 47, 49))
    a_cells = [row for row in profile_rows if row['area'] == 'A']
    b_cells = [row for row in profile_rows if row['area'] == 'B']
    _draw_card(draw, (28, 52), [type('R', (), row) for row in a_cells], 'Trial area A')
    _draw_card(draw, (310, 52), [type('R', (), row) for row in b_cells], 'Trial area B')
    y = 296
    if plan:
        order = ' -> '.join(GEL_NAME[code] for code in plan['sequence'])
        draw.text((28, y), f'Adopted shared gel order: {order}', font=measure_font(14), fill=(24, 80, 60))
        y += 22
    for reason in hold_reasons[:2]:
        draw.text((28, y), f'Hold: {reason}', font=measure_font(12), fill=(150, 60, 40))
        y += 18
    return encode_image(canvas)


def contact_artifact(contact_rows, verification, plan_sequence):
    canvas = Image.new('RGB', (620, 380), (249, 244, 231))
    draw = ImageDraw.Draw(canvas)
    draw.text((18, 14), 'Return contact sheet - round-by-round verification',
              font=measure_font(18), fill=(34, 47, 49))
    expected = ' -> '.join(GEL_NAME[code] for code in plan_sequence) if plan_sequence else 'no adopted plan (held)'
    draw.text((18, 40), f'Adopted gel order: {expected}', font=measure_font(13), fill=(70, 80, 78))
    fill_map = {RED: (171, 48, 56), BLUE: (46, 115, 202), GOLD: (210, 177, 63),
                VOID: (228, 225, 213), CLEAR: (205, 205, 210), UNKNOWN: (96, 96, 102)}
    columns = [('Round', 24), ('Gel swept', 96), ('A lift', 268), ('B lift', 442)]
    header_y = 74
    for caption, x in columns:
        draw.text((x, header_y), caption, font=measure_font(13), fill=(34, 47, 49))
    y = header_y + 24
    rounds = sorted({row['round'] for row in contact_rows})
    for round_index in rounds:
        draw.text((24, y + 12), str(round_index), font=measure_font(14), fill=(34, 47, 49))
        for area, x in (('gel', 96), ('A', 268), ('B', 442)):
            row = next((item for item in contact_rows
                        if item['round'] == round_index and
                        ((area == 'gel' and item['section'] == 'contact-gel') or
                         (area != 'gel' and item['section'] == 'contact-lift' and item['area'] == area))), None)
            if row is None:
                draw.rectangle((x, y, x + 150, y + 40), fill=(205, 205, 210), outline=(31, 44, 47), width=2)
                draw.text((x + 8, y + 12), 'not photographed', font=measure_font(13), fill=(24, 42, 48))
                continue
            draw.rectangle((x, y, x + 150, y + 40), fill=fill_map[row['code']], outline=(31, 44, 47), width=2)
            ink = (255, 255, 255) if row['code'] in (RED, BLUE, UNKNOWN) else (24, 42, 48)
            draw.text((x + 8, y + 12), COLOUR_NAME[row['code']], font=measure_font(13), fill=ink)
        y += 48
    status_colour = {'accept': (24, 110, 70), 'reject': (160, 45, 35), 'hold': (150, 100, 30)}[verification['status']]
    draw.rounded_rectangle((24, y + 8, 200, y + 40), radius=6, fill=status_colour)
    draw.text((38, y + 17), verification['status'].upper(), font=measure_font(15), fill=(255, 255, 255))
    note_y = y + 50
    for reason in verification['reasons'][:3]:
        draw.text((24, note_y), f'- {reason}', font=measure_font(11), fill=(60, 66, 64))
        note_y += 17
    return encode_image(canvas)


def build_layer_sheet(base_frame, return_frame, settings):
    """Plan the shared gel order and, when supplied, verify the return sheet."""
    config = read_config(settings)
    profile_readings, stacks, profile_holds = read_profile(base_frame, config)
    profile_rows = [cell.row('profile') for cell in profile_readings]
    plan, best, candidates, plan_hold_reasons = choose_plan(stacks, profile_holds)

    plan_status = 'adopted' if plan else 'hold'
    sequence = plan['sequence'] if plan else ''
    expected_rounds = list(sequence)
    outcome = best['outcome']
    details = {
        'layer_sheet': 'layered cleaning sheet',
        'layer_status': plan_status,
        'layer_hold_reasons': plan_hold_reasons,
        'profile_codes': {area: stacks[area] for area in ('A', 'B')},
        'profile_layers': {area: [COLOUR_NAME[code] for code in stacks[area]] for area in ('A', 'B')},
        'adopted_gel_order': sequence,
        'adopted_gel_rounds': [GEL_NAME[code] for code in sequence],
        'max_rounds': MAX_ROUNDS,
        'gel_packs': {GEL_NAME[RED]: GEL_PACKS[RED], GEL_NAME[BLUE]: GEL_PACKS[BLUE]},
        'area_outcomes': {
            area: {
                'delivered_to_glaze': outcome[area]['delivered'],
                'original_glaze_preserved': not outcome[area]['glaze_touched'],
                'planned_lifts': [code if code != VOID else 'empty pass' for code in outcome[area]['lifts']],
                'layers_remaining': [COLOUR_NAME[code] for code in outcome[area]['remaining']],
            } for area in ('A', 'B')
        },
        'legal_orders_considered': [item['sequence'] for item in candidates],
        'colour_codes': {code: config['codes'][code] for code in DEFAULT_CODES},
        'colour_tolerance_de00': config['tolerance'],
    }
    rows = list(profile_rows)
    for area in ('A', 'B'):
        for round_index, lift in enumerate(outcome[area]['lifts'], start=1):
            rows.append({'section': 'plan', 'round': round_index, 'area': area,
                         'gel': sequence[round_index - 1] if sequence else '',
                         'gel_name': GEL_NAME[sequence[round_index - 1]] if sequence else '',
                         'code': lift, 'reading': COLOUR_NAME[lift],
                         'note': 'planned lift' if lift != VOID else 'empty pass (gel colour mismatches outer layer)'})
        details['area_outcomes'][area]['handover'] = (
            f"area {area} handed over clean to the preserved gold glaze" if outcome[area]['delivered']
            else f"area {area} not handed over; remaining: {', '.join(COLOUR_NAME[c] for c in outcome[area]['remaining']) or 'evidence held'}")

    artifacts = {'layer-profile.png': profile_artifact(profile_rows, stacks, plan, plan_hold_reasons)}

    if return_frame is not None:
        planned_lifts = {area: outcome[area]['lifts'] for area in ('A', 'B')}
        contact_rows, verification = read_contact(return_frame, config, expected_rounds, planned_lifts)
        rows.extend(contact_rows)
        if plan_status == 'hold':
            verification = {**verification,
                            'status': 'hold' if verification['status'] == 'accept' else verification['status'],
                            'reasons': verification['reasons'] + ['the adopted plan itself is held for missing or incomplete evidence']}
        delivered = all(details['area_outcomes'][area]['delivered_to_glaze'] for area in ('A', 'B'))
        verification['handover_promised'] = delivered and verification['status'] == 'accept'
        details['return_verification'] = verification
        artifacts['contact-verification.png'] = contact_artifact(contact_rows, verification, expected_rounds)
    return rows, details, artifacts
