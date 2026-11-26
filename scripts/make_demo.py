from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parents[1] / 'examples'
RNG = np.random.default_rng(2718)
W, H = 720, 480
ROSETTE = [
    ['veil', 'night', 'water', 'sun', 'water', 'night'],
    ['night', 'water', 'sun', 'ember', 'sun', 'water'],
    ['water', 'sun', 'ember', 'veil', 'ember', 'sun'],
    ['sun', 'ember', 'veil', 'night', 'veil', 'ember'],
]
COLOURS = {'night': (38, 73, 81), 'water': (80, 138, 124), 'veil': (211, 196, 161), 'sun': (202, 141, 70), 'ember': (172, 89, 65)}


def panel():
    board = Image.new('RGB', (W, H), (49, 57, 55))
    draw = ImageDraw.Draw(board)
    draw.rectangle((36, 27, 684, 447), fill=(54, 48, 42), outline=(206, 172, 105), width=2)
    for r in range(8):
        for c in range(12):
            x, y = 48 + c * 52, 38 + r * 50
            paint = np.array(COLOURS[ROSETTE[r % 4][c % 6]]) + (c // 6 - r // 4) * 3
            shape = [(x + 3, y + 4), (x + 46 + (c % 2), y + 2), (x + 49, y + 43), (x + 43, y + 47), (x + 5, y + 48), (x + 2, y + 34)]
            draw.polygon(shape, fill=tuple(paint), outline=tuple(np.rint(paint * .87).astype(int)))
            sun = tuple(np.clip(paint + 29, 0, 255).astype('uint8'))
            shadow = tuple(np.clip(paint - 18, 0, 255).astype('uint8'))
            draw.line(shape[:2], fill=sun, width=1)
            draw.line(shape[2:5], fill=shadow, width=2)
            if (r + c) % 3 == 0:
                for i in (0, 4, 9):
                    draw.line((x + 13 + i, y + 19, x + 29 + i, y + 30), fill=tuple(paint + 7), width=1)
    draw.rectangle((51, 448, 91, 473), fill=(148, 145, 139), outline=(220, 214, 196), width=1)
    draw.rectangle((102, 448, 138, 473), fill=(224, 209, 186))
    draw.rectangle((151, 448, 600, 473), fill=(199, 192, 167), outline=(93, 93, 76), width=1)
    for i in range(1, 22):
        x = 155 + i * 20
        draw.line((x, 449, x, 467 if i % 5 == 0 else 463), fill=(44, 46, 42), width=2)
    for x, y in [(41, 34), (679, 34), (679, 443), (41, 443)]:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(226, 214, 164))
    draw.line([(386, 98), (394, 109), (401, 116), (398, 126), (405, 140), (407, 156), (417, 170)], fill=(33, 42, 42), width=2)
    draw.polygon([(315, 229), (330, 221), (339, 235), (337, 258), (318, 262), (312, 251)], fill=(103, 80, 66), outline=(185, 156, 112), width=2)
    draw.ellipse((534, 287, 561, 309), fill=(187, 180, 162))
    draw.ellipse((549, 300, 578, 315), fill=(190, 183, 170))
    draw.ellipse((468, 110, 483, 118), fill=(245, 239, 228))
    return board


def texture(image, strength=1.0):
    output = np.asarray(image, dtype=float)
    yy, xx = np.indices((image.height, image.width))
    light = 1.0 + .12 * (1 - xx / image.width) - .10 * yy / image.height
    variation = RNG.normal(0, 2.5 * strength, output.shape[:2]) + .7 * np.sin(xx / 2) + np.sin(yy) * .65
    return Image.fromarray(np.clip(np.rint(output * light[:, :, None] + variation[:, :, None]), 0, 255).astype('uint8'))


def donor():
    shot = Image.new('RGBA', (460, 320), (48, 58, 52, 255))
    draw = ImageDraw.Draw(shot)
    trace = [(29, 19), (426, 29), (438, 227), (397, 293), (60, 290), (26, 213)]
    draw.polygon(trace, fill=(76, 129, 117), outline=(167, 198, 170), width=3)
    draw.line([(360, 62), (365, 100), (378, 119), (391, 125), (416, 127)], fill=(40, 74, 70), width=3)
    draw.line([(43, 111), (61, 95), (86, 91), (110, 73)], fill=(97, 144, 125), width=2)
    draw.ellipse((198, 122, 247, 161), fill=(51, 86, 82), outline=(150, 168, 125), width=2)
    draw.polygon([(174, 279), (189, 252), (207, 266), (204, 290)], fill=(52, 59, 54))
    opaque = texture(shot.convert('RGB'), 1.2)
    return opaque


def with_change(base):
    copy = base.copy()
    draw = ImageDraw.Draw(copy)
    draw.line([(408, 153), (419, 174), (423, 195), (431, 208), (438, 230)], fill=(33, 42, 42), width=2)
    draw.polygon([(314, 230), (329, 221), (343, 234), (347, 255), (333, 269), (316, 263), (309, 249)], fill=(101, 79, 65), outline=(169, 138, 102), width=2)
    draw.ellipse((540, 293, 570, 315), fill=(169, 164, 145))
    changed = texture(copy).convert('RGBA')
    sheet = Image.new('RGBA', (W, H))
    sheet.paste(changed, (12, 8))
    ImageDraw.Draw(sheet).polygon([(621, 268), (671, 258), (688, 325), (631, 323)], fill=(0, 0, 0, 0))
    return sheet


def light_photos(new_base):
    gray = np.asarray(new_base.convert('L'), dtype=float) / 255
    y, x = np.indices((H, W), dtype=float)
    height = (.9 * np.exp(-((x - 319) ** 2 + (y - 221) ** 2) / 260) - .8 * np.exp(-((x - 405) ** 2 + (y - 160) ** 2) / 210)
              + .36 * np.sin(x * np.pi / 18) * np.sin(y * np.pi / 23))
    gy, gx = np.gradient(height / .5)
    normals = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    normal = normals / np.linalg.norm(normals, axis=-1)[:, :, None]
    albedo = .19 + .52 * gray
    for azimuth in (0, 90, 180, 270):
        angle = np.radians(azimuth)
        elevation = np.radians(40)
        direction = [np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation)]
        lin = np.maximum(0, normal @ np.array(direction)) * albedo
        display = np.where(lin < .0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - .055)
        display += RNG.normal(0, .0018, lin.shape)
        yield azimuth, Image.fromarray(np.rint(np.clip(display, 0, 1) * 255).astype('uint8')).convert('RGB')


def main():
    scene = panel()
    members = []

    def export(key, title, image):
        name = f'{key}.png'
        image.save(HERE / name, optimize=True)
        members.append({'key': key, 'title': title, 'file': name})

    export('panel', 'North landing · Reference', texture(scene))
    export('repeat', 'North landing · Repeat photo', with_change(scene))
    export('donor', 'Glazed donor slab · M-108', donor())
    for light, shot in light_photos(scene):
        export(f'rake-{light}', f'Raking light · {light}°', shot)
    description = {
        'title': 'North landing mosaic', 'notes': 'Synthetic conservation survey. Original references, a shifted repeat, a photographed donor slab and four registered raking directions.',
        'photos': members,
        'marks': [
            {'photo': 'panel', 'geometry_kind': 'line', 'coordinates': [[386, 98], [401, 116], [405, 140], [417, 170]],
             'label': 'Crack across turquoise', 'category': 'crack', 'priority': 'soon', 'notes': 'Check the lower tip at the next survey.'},
            {'photo': 'panel', 'geometry_kind': 'outline', 'coordinates': [[314, 230], [330, 221], [339, 236], [337, 258], [318, 262], [312, 251]],
             'label': 'Chipped tile 4.6', 'category': 'missing', 'priority': 'urgent', 'notes': 'Keep the surviving edge as the tracing perimeter.'},
            {'photo': 'panel', 'geometry_kind': 'pin', 'coordinates': [[558, 303]],
             'label': 'Pale surface deposit', 'category': 'deposit', 'priority': 'routine', 'notes': 'Observe under low-angle illumination.'},
        ],
    }
    (HERE / 'demo.json').write_text(json.dumps(description, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
