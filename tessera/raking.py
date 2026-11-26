from dataclasses import dataclass
from math import ceil

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .condition import line_footprint, section_chart
from .imaging import (
    Box, Frame, WorkbenchError, box, composite_overlay, connected, encode_frame, encode_image, frame_from_rgb,
    heat_frame, linear_luma, make_overlay, masked_gaussian, measure_font, number, percentile_stats, points,
    round_vector, sample_values, tag, valid_samples, values,
)


@dataclass(frozen=True)
class Surface:
    slope_x: np.ndarray
    slope_y: np.ndarray
    albedo: np.ndarray
    error: np.ndarray
    usable: np.ndarray
    height: np.ndarray
    region: Box


def light_direction(azimuth, elevation):
    theta = np.radians(azimuth)
    phi = np.radians(elevation)
    return [np.cos(theta) * np.cos(phi), np.sin(theta) * np.cos(phi), np.sin(phi)]


def read_lighting(specifications):
    lamps = values(specifications, 'Raking photographs', 3, 8)
    settings = []
    directions = []
    for item in lamps:
        if not isinstance(item, dict):
            raise WorkbenchError('Provide an image, bearing, elevation and relative power for every lamp.')
        bearing = number(item.get('azimuth'), 'Lamp bearing', -360, 360)
        height = number(item.get('elevation'), 'Lamp elevation', 2, 88)
        power = number(item.get('power', 1), 'Relative lamp power', 0.15, 8)
        directions.append(light_direction(bearing, height))
        settings.append({'azimuth': bearing, 'elevation': height, 'power': power})
    directions = np.asarray(directions, dtype=np.float64)
    if np.linalg.matrix_rank(directions) < 3 or np.linalg.cond(directions) > 45:
        raise WorkbenchError('Aim three or more lamps from different sides to establish surface gradients.')
    return directions, settings


def _lighting_stack(frames, settings, region):
    intensity = []
    usable = []
    for frame, setting in zip(frames, settings):
        tile = Frame(frame.rgb[region.slices], frame.valid[region.slices])
        luminosity = linear_luma(tile)
        valid = tile.valid & (tile.rgb.max(axis=-1) < 250) & (luminosity > 0.012)
        intensity.append(luminosity / setting['power'])
        usable.append(valid)
    return np.stack(intensity, axis=-1), np.stack(usable, axis=-1)


def _solve_normals(directions, observations, evidence, maximum_error):
    weights = 1 << np.arange(len(directions))
    tags = np.einsum('ijk,k->ij', evidence, weights)
    normals = np.zeros((*tags.shape, 3))
    error = np.full(tags.shape, np.inf)
    usable = np.zeros(tags.shape, dtype=bool)
    for value in np.unique(tags):
        present = (weights & value) != 0
        if present.sum() < 3:
            continue
        design = directions[present]
        if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > 45:
            continue
        rows, cols = np.where(tags == value)
        selected = observations[rows, cols][:, present]
        estimate = selected @ np.linalg.pinv(design).T
        expected = estimate @ design.T
        difference = np.sqrt(np.mean((selected - expected) ** 2, axis=1))
        normals[rows, cols] = estimate
        error[rows, cols] = difference
        physically_forward = estimate[:, 2] > np.linalg.norm(estimate, axis=1) * 0.22
        usable[rows, cols] = physically_forward & (difference <= maximum_error)
    return normals, error, usable


def approximate_height(slope_x, slope_y, usable, scale):
    side = max(1, slope_x.shape[0])
    x_smooth = masked_gaussian(slope_x, usable, 1.25) * scale[0]
    y_smooth = masked_gaussian(slope_y, usable, 1.25) * scale[1]
    window_x = np.hanning(max(3, slope_x.shape[1]))[:slope_x.shape[1]]
    window_y = np.hanning(max(3, side))[:side]
    window = np.sqrt(window_x[None, :] * window_y[:, None])
    x_smooth *= window
    y_smooth *= window
    row_freq = np.fft.fftfreq(slope_x.shape[0]) * 2 * np.pi
    col_freq = np.fft.fftfreq(slope_x.shape[1]) * 2 * np.pi
    fx, fy = np.meshgrid(col_freq, row_freq)
    target = fx ** 2 + fy ** 2
    vertical = -1j * fy * np.fft.fft2(y_smooth)
    horizontal = -1j * fx * np.fft.fft2(x_smooth)
    spectrum = np.divide(vertical + horizontal, target, out=np.zeros_like(vertical), where=target > 1e-8)
    inverted = np.fft.ifft2(spectrum).real
    if usable.any():
        inverted -= np.median(inverted[usable])
    return inverted


def recover_surface(frames, specifications, region, scale, maximum_error):
    directions, settings = read_lighting(specifications)
    maximum = number(maximum_error, 'Maximum lamp residual', 0.005, 0.6)
    if len(frames) != len(specifications) or any(item.shape != frames[0].shape for item in frames):
        raise WorkbenchError('All raking photographs must be registered to the same image size.')
    if region.width * region.height > 1_500_000:
        raise WorkbenchError('Choose a raking region under 1.5 million pixels.')
    luminosity, evidence = _lighting_stack(frames, settings, region)
    normals, error, usable = _solve_normals(directions, luminosity, evidence, maximum)
    if usable.sum() < 18:
        raise WorkbenchError('The area lacks enough valid observations under three independent lamps.')
    albedo = np.linalg.norm(normals, axis=-1)
    slope_x = np.divide(-normals[:, :, 0], normals[:, :, 2], out=np.zeros(usable.shape), where=usable)
    slope_y = np.divide(-normals[:, :, 1], normals[:, :, 2], out=np.zeros(usable.shape), where=usable)
    height = approximate_height(slope_x, slope_y, usable, scale)
    details = {'box': region.plain(), 'valid_pixels': int(usable.sum()), 'unsupported_pixels': int(usable.size - usable.sum()),
               'coverage': round(float(usable.mean()), 5), 'model_condition': round(float(np.linalg.cond(directions)), 4),
               'height_mm': percentile_stats(height[usable]), 'max_error': maximum,
               'model': 'Registered Lambertian slope estimate with a relative, windowed surface integral'}
    rows = []
    for index, (settings_row, direction) in enumerate(zip(settings, directions), 1):
        single = evidence[:, :, index - 1]
        rows.append({'lamp': index, **settings_row, 'direction': round_vector(direction), 'available_pixels': int(single.sum()),
                     'missing_pixels': int(single.size - single.sum())})
    return Surface(slope_x, slope_y, albedo, error, usable, height, region), rows, details


def surface_figures(surface):
    supported = surface.usable
    factor = max(0.05, float(np.percentile(np.abs(surface.height[supported]), 95))) if supported.any() else 0.1
    contours = heat_frame(surface.height, supported, -factor, factor, [(47, 73, 136), (128, 146, 128), (249, 207, 112)])
    incline = np.degrees(np.arctan(np.hypot(surface.slope_x, surface.slope_y)))
    slope_frame = heat_frame(incline, supported, 0, 45, [(26, 46, 50), (62, 143, 132), (219, 174, 78), (235, 106, 71)])
    intrinsic = frame_from_rgb(np.repeat(np.clip(surface.albedo, 0, 1)[:, :, None], 3, axis=2) ** (1 / 2.2) * 255, supported)
    error_values = np.where(np.isfinite(surface.error), surface.error, 0)
    finite = np.isfinite(surface.error)
    residual = heat_frame(error_values, finite, 0, max(0.04, float(np.percentile(surface.error[finite], 95))),
                          [(32, 77, 82), (213, 183, 94), (252, 88, 67)])
    return {'relative-height.png': encode_frame(contours), 'surface-slope.png': encode_frame(slope_frame),
            'material-albedo.png': encode_frame(intrinsic), 'lamp-disagreement.png': encode_frame(residual)}


def gradient_sections(surface, outline, scale, stride_mm):
    trail = points(outline, 'Relief section', 2, 64)
    local = trail - [surface.region.x0, surface.region.y0]
    if np.any(local < 0) or np.any(local >= [surface.region.width, surface.region.height]):
        raise WorkbenchError('Keep the profile inside the calculated raking area.')
    stride = number(stride_mm, 'Section sampling step', 0.05, 150)
    path = line_footprint(local, scale, stride, min(scale) * 2)
    coordinates = path.centers[None, :, :]
    observed = valid_samples(surface.usable, coordinates)[0]
    values_array = sample_values(surface.height, coordinates)[0]
    slopes = sample_values(np.hypot(surface.slope_x, surface.slope_y), coordinates)[0]
    rows = []
    for index, (station, sample, slope, usable, location) in enumerate(zip(path.stations, values_array, slopes, observed, path.centers), 1):
        rows.append({'sample': index, 'station_mm': round(float(station), 4), 'relative_mm': round(float(sample), 4) if usable else None,
                     'relative_abs_mm': round(abs(float(sample)), 4) if usable else None,
                     'slope_deg': round(float(np.degrees(np.arctan(slope))), 4) if usable else None,
                     'source_xy': round_vector(location + [surface.region.x0, surface.region.y0]), 'status': 'evidence' if usable else 'missing'})
    overall = {'supported': int(observed.sum()), 'length_mm': round(float(path.stations[-1]), 4), 'height_mm': percentile_stats(values_array[observed])}
    if observed.sum() < 2:
        raise WorkbenchError('The section crosses too little supported surface.')
    return rows, overall, section_chart(rows, 'relative_abs_mm', 'mm', 0, 'Magnitude relative to the reconstructed plane')


def relight(surface, azimuth, elevation, strength):
    azimuth = number(azimuth, 'Viewing lamp bearing', -360, 360)
    elevation = number(elevation, 'Viewing lamp elevation', 2, 90)
    weight = number(strength, 'Surface texture strength', 0.1, 3)
    normal = np.stack([-surface.slope_x, -surface.slope_y, np.ones_like(surface.slope_x)], axis=-1)
    diffuse = (normal @ np.asarray(light_direction(azimuth, elevation))) / np.linalg.norm(normal, axis=-1)
    diffuse = np.clip(0.15 + np.maximum(diffuse, 0) * 0.85 * weight, 0, 1)
    intensity = np.clip(surface.albedo * diffuse, 0, 1) ** (1 / 2.2) * 255
    coloured = frame_from_rgb(np.repeat(intensity[:, :, None], 3, axis=2), surface.usable)
    stats = {'azimuth': azimuth, 'elevation': elevation, 'supported': int(surface.usable.sum()), 'average_intensity': round(float(intensity[surface.usable].mean()), 3)}
    return stats, encode_frame(coloured)


def slope_regions(frame, surface, lower_bound, min_area, scale):
    angle = number(lower_bound, 'Minimum slope', 1, 85)
    minimum = int(number(min_area, 'Minimum detected region', 3, 15000))
    slope = np.degrees(np.arctan(np.hypot(surface.slope_x, surface.slope_y)))
    evidence = surface.usable & (slope >= angle)
    labels, parts = connected(evidence, minimum, connectivity=2)
    rows = []
    base, draw, layer = make_overlay(frame)
    dx, dy = surface.region.x0, surface.region.y0
    for part in parts[:150]:
        local = Box(*part['box'])
        selection = labels[local.slices] == part['label']
        bounds = [local.x0 + dx, local.y0 + dy, local.x1 + dx, local.y1 + dy]
        draw.rectangle(bounds, outline=(241, 157, 70, 255), width=2)
        key = f'R{len(rows) + 1}'
        tag(draw, (bounds[0] + 4, bounds[1] + 3), key, size=12)
        rows.append({'id': key, 'source_box': bounds, 'pixels': part['area'], 'area_mm2': round(part['area'] * scale[0] * scale[1], 3),
                     'slope_deg': percentile_stats(slope[local.slices][selection]), 'height_mm': percentile_stats(surface.height[local.slices][selection])})
    return rows, {'patches': len(parts), 'listed_patches': len(rows), 'minimum_angle': angle}, composite_overlay(base, layer)
