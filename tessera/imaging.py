from dataclasses import dataclass
from io import BytesIO
from math import isfinite

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from scipy import ndimage

MAX_PIXELS = 8_000_000
MAX_SIDE = 3800
MAX_UPLOAD = 22 * 1024 * 1024
MAX_GEOSIDE = 2200
D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)


class WorkbenchError(ValueError):
    """An error that can be presented next to a workbench control."""


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    valid: np.ndarray

    @property
    def width(self):
        return self.rgb.shape[1]

    @property
    def height(self):
        return self.rgb.shape[0]

    @property
    def shape(self):
        return self.valid.shape


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def slices(self):
        return np.s_[self.y0:self.y1, self.x0:self.x1]

    def plain(self):
        return [self.x0, self.y0, self.x1, self.y1]


def number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool):
        raise WorkbenchError(f'{name} must be a number.')
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise WorkbenchError(f'{name} must be a number.') from exc
    if not isfinite(result):
        raise WorkbenchError(f'{name} must be finite.')
    if minimum is not None and result < minimum or maximum is not None and result > maximum:
        if minimum is None:
            raise WorkbenchError(f'{name} must be at most {maximum}.')
        if maximum is None:
            raise WorkbenchError(f'{name} must be at least {minimum}.')
        raise WorkbenchError(f'{name} must be between {minimum} and {maximum}.')
    return result


def integer(value, name, minimum, maximum):
    as_number = number(value, name, minimum, maximum)
    if as_number != int(as_number):
        raise WorkbenchError(f'{name} must be a whole number.')
    return int(as_number)


def string(value, name, length=120, allow_empty=False):
    if not isinstance(value, str):
        raise WorkbenchError(f'{name} must be text.')
    stripped = value.strip()
    if len(stripped) > length or not stripped and not allow_empty:
        raise WorkbenchError(f'{name} must contain 1 to {length} characters.')
    return stripped


def option(value, choices, name):
    if value not in choices:
        raise WorkbenchError(f'{name} must be one of {", ".join(choices)}.')
    return value


def values(value, name, minimum=0, maximum=120):
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise WorkbenchError(f'{name} must contain {minimum} to {maximum} entries.')
    return value


def point(value, name='Point', shape=None):
    pair = values(value, name, 2, 2)
    x = number(pair[0], f'{name} X')
    y = number(pair[1], f'{name} Y')
    if shape is not None:
        if not (0 <= x < shape[1] and 0 <= y < shape[0]):
            raise WorkbenchError(f'{name} is outside the image.')
    return np.array([x, y], dtype=np.float64)


def points(value, name='Points', minimum=2, maximum=120, shape=None):
    items = values(value, name, minimum, maximum)
    validated = [point(item, f'{name} {index + 1}', shape) for index, item in enumerate(items)]
    return np.stack(validated)


def box(value, shape, minimum=2, name='Region'):
    items = values(value, name, 4, 4)
    dimensions = (shape[1], shape[0], shape[1], shape[0])
    coords = [integer(item, name, 0, dimension) for item, dimension in zip(items, dimensions)]
    result = Box(*coords)
    if result.width < minimum or result.height < minimum:
        raise WorkbenchError(f'{name} needs ordered corners and at least {minimum} pixels on each side.')
    return result


def checked_shape(width, height):
    if min(width, height) < 8:
        raise WorkbenchError('An image must be at least 8 pixels on each side.')
    if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
        raise WorkbenchError(f'Images may use at most {MAX_SIDE} px on one side and {MAX_PIXELS:,} pixels total.')


def read_image(data):
    if not data or len(data) > MAX_UPLOAD:
        raise WorkbenchError(f'Choose a nonempty PNG, JPEG or WebP below {MAX_UPLOAD // (1024 * 1024)} MB.')
    try:
        with Image.open(BytesIO(data)) as incoming:
            if incoming.format not in {'JPEG', 'PNG', 'WEBP'}:
                raise WorkbenchError('Choose a PNG, JPEG or WebP photograph.')
            if getattr(incoming, 'n_frames', 1) != 1:
                raise WorkbenchError('Choose a still image.')
            checked_shape(*incoming.size)
            incoming.load()
            corrected = ImageOps.exif_transpose(incoming)
            rgba = np.array(corrected.convert('RGBA'), dtype=np.uint8)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise WorkbenchError('This image could not be decoded.') from exc
    valid = rgba[:, :, 3] == 255
    if not valid.any():
        raise WorkbenchError('The image contains no opaque evidence.')
    return Frame(rgba[:, :, :3], valid)


def frame_from_rgb(rgb, valid=None):
    array = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    if valid is None:
        valid = np.ones(array.shape[:2], dtype=bool)
    return Frame(array, valid)


def frame_rgba(frame):
    return np.dstack((frame.rgb, np.where(frame.valid, 255, 0).astype(np.uint8)))


def encode_image(image, kind='PNG', **kwargs):
    stream = BytesIO()
    image.save(stream, format=kind, **kwargs)
    return stream.getvalue()


def encode_frame(frame):
    return encode_image(Image.fromarray(frame_rgba(frame)))


def preview_frame(frame, limit=1000):
    image = Image.fromarray(frame_rgba(frame))
    image.thumbnail((limit, limit), resample=Image.Resampling.LANCZOS)
    return encode_image(image)


def srgb_linear(colours):
    normalized = np.asarray(colours, dtype=np.float64) / 255.0
    return np.where(normalized <= 0.04045, normalized / 12.92, ((normalized + 0.055) / 1.055) ** 2.4)


def linear_srgb(colours):
    clipped = np.clip(np.asarray(colours, dtype=np.float64), 0, 1)
    corrected = np.where(clipped <= 0.0031308, clipped * 12.92, 1.055 * clipped ** (1 / 2.4) - 0.055)
    return corrected * 255.0


def rgb_lab(colours):
    tristimulus = srgb_linear(colours) @ RGB_TO_XYZ.T
    normalized = tristimulus / D65
    delta = 6 / 29
    perceptual = np.where(normalized > delta ** 3, np.cbrt(normalized), normalized / (3 * delta ** 2) + 4 / 29)
    x, y, z = np.moveaxis(perceptual, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def lab_rgb(colours):
    lightness, a, b = np.moveaxis(np.asarray(colours, dtype=np.float64), -1, 0)
    y = (lightness + 16) / 116
    perceptual = np.stack([y + a / 500, y, y - b / 200], axis=-1)
    delta = 6 / 29
    tristimulus = np.where(perceptual > delta, perceptual ** 3, 3 * delta ** 2 * (perceptual - 4 / 29)) * D65
    return linear_srgb(tristimulus @ XYZ_TO_RGB.T)


def luma(frame):
    return np.einsum('ijk,k->ij', frame.rgb, [0.2126, 0.7152, 0.0722])


def linear_luma(frame):
    return np.einsum('ijk,k->ij', srgb_linear(frame.rgb), [0.2126, 0.7152, 0.0722])


def polygon_area(vertices):
    x, y = vertices.T
    return float((x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def polygon_mask(shape, vertices):
    board = Image.new('1', (shape[1], shape[0]))
    ImageDraw.Draw(board).polygon([tuple(pair) for pair in vertices], fill=1)
    return np.array(board, dtype=bool)


def cross(first, second):
    return float(first[0] * second[1] - first[1] * second[0])


def _contains_collinear(a, b, c):
    return bool(np.all(c >= np.minimum(a, b) - 1e-8) and np.all(c <= np.maximum(a, b) + 1e-8))


def segments_intersect(a, b, c, d):
    side_c = cross(b - a, c - a)
    side_d = cross(b - a, d - a)
    side_a = cross(d - c, a - c)
    side_b = cross(d - c, b - c)
    if side_c * side_d < 0 and side_a * side_b < 0:
        return True
    return any(abs(side) < 1e-8 and _contains_collinear(start, end, candidate) for side, start, end, candidate in (
        (side_c, a, b, c), (side_d, a, b, d), (side_a, c, d, a), (side_b, c, d, b),
    ))


def validate_polygon(vertices, name='Outline'):
    if abs(polygon_area(vertices)) < 2:
        raise WorkbenchError(f'{name} must enclose at least two square pixels.')
    side_count = len(vertices)
    for index in range(side_count):
        a, b = vertices[index], vertices[(index + 1) % side_count]
        if np.linalg.norm(a - b) < 0.5:
            raise WorkbenchError(f'{name} has repeated or almost identical corners.')
        for other in range(index + 2, side_count):
            if index == 0 and other == side_count - 1:
                continue
            c, d = vertices[other], vertices[(other + 1) % side_count]
            if segments_intersect(a, b, c, d):
                raise WorkbenchError(f'{name} crosses itself.')
    return vertices


def polygon_clip_rect(vertices, bounds):
    contour = [np.array(item, dtype=np.float64) for item in vertices]
    for axis, edge, direction in ((0, bounds[0], 1), (0, bounds[2], -1), (1, bounds[1], 1), (1, bounds[3], -1)):
        if not contour:
            break
        result = []
        previous = contour[-1]
        was_inside = direction * (previous[axis] - edge) >= -1e-9
        for current in contour:
            inside = direction * (current[axis] - edge) >= -1e-9
            if inside != was_inside:
                ratio = (edge - previous[axis]) / (current[axis] - previous[axis])
                result.append(previous + ratio * (current - previous))
            if inside:
                result.append(current)
            previous, was_inside = current, inside
        contour = result
    return np.array(contour, dtype=np.float64).reshape(-1, 2)


def lengths(vertices, closed=False):
    chain = np.vstack([vertices, vertices[0]]) if closed else vertices
    return np.linalg.norm(np.diff(chain, axis=0), axis=1)


def sample_values(array, coordinates, order=1):
    positions = np.moveaxis(np.asarray(coordinates), -1, 0)[::-1]
    if array.ndim == 2:
        return ndimage.map_coordinates(array, positions, order=order, mode='constant', cval=0, prefilter=False)
    channels = [ndimage.map_coordinates(channel, positions, order=order, mode='constant', cval=0, prefilter=False)
                for channel in np.moveaxis(array, -1, 0)]
    return np.stack(channels, axis=-1)


def valid_samples(mask, coordinates, order=1):
    return sample_values(mask.astype(np.float32), coordinates, order=order) >= 0.99999


def sample_frame(frame, coordinates, order=1):
    return frame_from_rgb(sample_values(frame.rgb, coordinates, order), valid_samples(frame.valid, coordinates, order))


def masked_gaussian(array, mask, sigma):
    support = ndimage.gaussian_filter(mask.astype(np.float64), sigma, mode='constant')
    sums = ndimage.gaussian_filter(np.where(mask, array, 0), sigma, mode='constant')
    return np.divide(sums, support, out=np.zeros_like(sums), where=support > 1e-7)


def mask_edges(mask):
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(2, 1))


def connected(mask, minimum_area=1, connectivity=1):
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, connectivity))
    if count == 0:
        return labels, []
    area = np.bincount(labels.ravel())
    component_slices = ndimage.find_objects(labels)
    records = []
    for index in np.where(area[1:] >= minimum_area)[0] + 1:
        ys, xs = component_slices[index - 1]
        region = labels[ys, xs] == index
        rows, cols = np.nonzero(region)
        records.append({
            'label': int(index), 'area': int(area[index]),
            'box': [xs.start, ys.start, xs.stop, ys.stop],
            'center': [round(float(xs.start + cols.mean()), 2), round(float(ys.start + rows.mean()), 2)],
            'touches_border': xs.start == 0 or ys.start == 0 or xs.stop == mask.shape[1] or ys.stop == mask.shape[0],
        })
    records.sort(key=lambda item: (-item['area'], item['label']))
    return labels, records


def flatten_valid(data, valid, limit=250_000):
    subset = data[valid]
    if len(subset) > limit:
        subset = subset[::int(np.ceil(len(subset) / limit))]
    return subset


def percentile_stats(data, precision=2):
    if len(data) == 0:
        return None
    low, middle, high = np.percentile(data, [10, 50, 90])
    return {'p10': round(float(low), precision), 'median': round(float(middle), precision), 'p90': round(float(high), precision)}


def round_vector(values, digits=3):
    return np.round(np.asarray(values, dtype=np.float64), digits).tolist()


def color_tuple(value):
    rgb = values(value, 'Colour', 3, 3)
    return tuple(integer(channel, 'Colour channel', 0, 255) for channel in rgb)


def make_overlay(frame):
    base = Image.fromarray(frame_rgba(frame))
    blank = Image.new('RGBA', base.size)
    return base, ImageDraw.Draw(blank), blank


def measure_font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def tag(draw, xy, caption, fill=(252, 239, 211, 255), dark=(24, 42, 48, 232), size=14):
    x, y = (int(round(v)) for v in xy)
    font = measure_font(size)
    bounds = draw.textbbox((x, y), caption, font=font)
    draw.rounded_rectangle((bounds[0] - 4, bounds[1] - 3, bounds[2] + 4, bounds[3] + 3), radius=3, fill=dark)
    draw.text((x, y), caption, font=font, fill=fill)


def composite_overlay(base, blank):
    return encode_image(Image.alpha_composite(base, blank))


def heat_frame(values_array, valid, low, high, palette):
    if high <= low:
        high = low + 1e-8
    position = np.clip((values_array - low) / (high - low), 0, 1)
    levels = np.linspace(0, 1, len(palette))
    colours = np.stack([np.interp(position, levels, channel) for channel in np.asarray(palette).T], axis=-1)
    return frame_from_rgb(colours, valid)


