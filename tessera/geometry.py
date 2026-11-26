from dataclasses import dataclass
from math import atan2, ceil, degrees, hypot

import numpy as np
from PIL import Image, ImageDraw

from .imaging import (
    MAX_GEOSIDE, Frame, WorkbenchError, checked_shape, composite_overlay, encode_frame, encode_image,
    frame_from_rgb, lengths, make_overlay, number, point, points, polygon_area, sample_frame,
    tag, validate_polygon,
)


@dataclass(frozen=True)
class Plane:
    width: int
    height: int
    width_mm: float
    height_mm: float
    to_source: np.ndarray
    reprojection_px: float
    source_points: np.ndarray
    plane_points: np.ndarray

    @property
    def mm_x(self):
        return self.width_mm / (self.width - 1)

    @property
    def mm_y(self):
        return self.height_mm / (self.height - 1)

    def source_at(self, coordinates):
        return apply_homography(self.to_source, coordinates)

    def metadata(self):
        return {
            'width': self.width, 'height': self.height,
            'width_mm': round(self.width_mm, 4), 'height_mm': round(self.height_mm, 4),
            'mm_x': round(self.mm_x, 9), 'mm_y': round(self.mm_y, 9),
            'to_source': self.to_source.tolist(),
            'reprojection_px': round(self.reprojection_px, 5),
            'source_points': self.source_points.tolist(), 'plane_points': self.plane_points.tolist(),
        }


def plane_from_saved(value):
    return Plane(
        width=value['width'], height=value['height'], width_mm=value['width_mm'], height_mm=value['height_mm'],
        to_source=np.array(value['to_source'], dtype=np.float64), reprojection_px=value['reprojection_px'],
        source_points=np.array(value['source_points'], dtype=np.float64),
        plane_points=np.array(value['plane_points'], dtype=np.float64),
    )


def _normalization(coordinates):
    center = coordinates.mean(axis=0)
    distance = np.linalg.norm(coordinates - center, axis=1).mean()
    if distance < 1e-8:
        raise WorkbenchError('Control points collapse to one location.')
    scale = np.sqrt(2) / distance
    return np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]])


def apply_homography(matrix, coordinates):
    array = np.asarray(coordinates, dtype=np.float64)
    homogeneous = np.concatenate([array, np.ones((*array.shape[:-1], 1))], axis=-1)
    mapped = homogeneous @ matrix.T
    w = mapped[..., 2:]
    return np.divide(mapped[..., :2], w, out=np.full_like(mapped[..., :2], -1e9), where=np.abs(w) > 1e-12)


def fit_homography(origin, destination):
    norm_orig = _normalization(origin)
    norm_dest = _normalization(destination)
    origin_norm = apply_homography(norm_orig, origin)
    destination_norm = apply_homography(norm_dest, destination)
    design = []
    for (x, y), (u, v) in zip(origin_norm, destination_norm):
        design.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        design.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    try:
        _, singular, vectors = np.linalg.svd(np.asarray(design), full_matrices=len(design) == 8)
    except np.linalg.LinAlgError as exc:
        raise WorkbenchError('The perspective transform could not be determined.') from exc
    constraint = singular[-2] if len(singular) == 9 else singular[-1]
    if constraint < singular[0] * 1e-7:
        raise WorkbenchError('Use control points distributed across the face of the panel.')
    result = np.linalg.inv(norm_dest) @ vectors[-1].reshape(3, 3) @ norm_orig
    scale = result[2, 2]
    if abs(scale) < 1e-10 or abs(np.linalg.det(result)) < 1e-16:
        raise WorkbenchError('This perspective projects a corner onto the horizon.')
    return result / scale


def fit_affine(origin, destination):
    design = np.column_stack([origin, np.ones(len(origin))])
    try:
        coeff, _, rank, _ = np.linalg.lstsq(design, destination, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise WorkbenchError('The affine transform could not be determined.') from exc
    if rank != 3:
        raise WorkbenchError('At least three noncollinear control points are needed.')
    matrix = np.vstack([coeff.T, [0, 0, 1]])
    if abs(np.linalg.det(matrix)) < 1e-7:
        raise WorkbenchError('These control points would flatten the reference image.')
    return matrix


def fit_translation(origin, destination):
    shift = (destination - origin).mean(axis=0)
    return np.array([[1.0, 0.0, shift[0]], [0.0, 1.0, shift[1]], [0.0, 0.0, 1.0]])


def check_quad(quad, name):
    validate_polygon(quad, name)
    sides = np.roll(quad, -1, axis=0) - quad
    nxt = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * nxt[:, 1] - sides[:, 1] * nxt[:, 0]
    if np.any(turns < 0.1):
        raise WorkbenchError(f'{name} must run clockwise from top left around a convex quadrilateral.')
    if np.min(np.linalg.norm(sides, axis=1)) < 5:
        raise WorkbenchError(f'Each side of {name.lower()} must be at least 5 pixels.')
    return quad


def board_quad(width, height):
    return np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float64)


def build_plane(frame, corners, width_mm, height_mm, density, controls=None):
    source_quad = check_quad(points(corners, 'Panel corners', 4, 4, frame.shape), 'Panel corners')
    width_mm = number(width_mm, 'Panel width', 3, 40000)
    height_mm = number(height_mm, 'Panel height', 3, 40000)
    density = number(density, 'Pixels per millimeter', 0.01, 30)
    width = max(8, int(round(width_mm * density)) + 1)
    height = max(8, int(round(height_mm * density)) + 1)
    if max(width, height) > MAX_GEOSIDE or width * height > 3_500_000:
        raise WorkbenchError('This panel and density exceed the orthophoto budget. Use a lower photo density.')
    native = board_quad(width, height)
    source_points = source_quad
    plane_points = native
    if controls is not None:
        for row in controls:
            source_point = point(row['source'], 'Check mark in photo', frame.shape)
            mm = point(row['mm'], 'Check mark distances')
            if not (0 <= mm[0] <= width_mm and 0 <= mm[1] <= height_mm):
                raise WorkbenchError('Check mark distances must place the mark on the panel.')
            source_points = np.vstack([source_points, source_point])
            plane_points = np.vstack([plane_points, mm * [(width - 1) / width_mm, (height - 1) / height_mm]])
    to_source = fit_homography(plane_points, source_points)
    shifted = apply_homography(to_source, native)
    check_quad(shifted, 'Projected panel corners')
    errors = np.linalg.norm(apply_homography(to_source, plane_points) - source_points, axis=1)
    return Plane(width, height, width_mm, height_mm, to_source, float(np.sqrt(np.mean(errors ** 2))), source_points, plane_points)


def sample_grid(width, height, offset=(0, 0)):
    row, column = np.indices((height, width), dtype=np.float64)
    return np.dstack([column + offset[0], row + offset[1]])


def warp(frame, matrix, shape):
    height, width = shape
    checked_shape(width, height)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    valid = np.empty((height, width), dtype=bool)
    for start_row in range(0, height, 160):
        stop_row = min(start_row + 160, height)
        grid = sample_grid(width, stop_row - start_row, (0, start_row))
        block = sample_frame(frame, apply_homography(matrix, grid))
        rgb[start_row:stop_row] = block.rgb
        valid[start_row:stop_row] = block.valid
    return Frame(rgb, valid)


def orthophoto(frame, plane):
    return warp(frame, plane.to_source, (plane.height, plane.width))


def rectification_preview(frame, plane):
    base, draw, blank = make_overlay(frame)
    corners = [tuple(pair) for pair in plane.source_points[:4]]
    draw.polygon(corners, outline=(255, 201, 92, 255), width=3)
    projected = plane.source_at(plane.plane_points)
    for index, (source, estimate) in enumerate(zip(plane.source_points, projected), 1):
        x, y = source
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(102, 201, 197, 255), outline=(16, 24, 27, 255))
        draw.line([tuple(source), tuple(estimate)], fill=(255, 132, 94, 255), width=2)
        tag(draw, (x + 7, y - 10), str(index), size=12)
    return composite_overlay(base, blank)


def _distance_rows(points_px, scale):
    scaled = points_px * np.asarray(scale)
    distances = lengths(scaled)
    sums = np.r_[0.0, np.cumsum(distances)]
    entries = []
    for index, (location, mm, distance) in enumerate(zip(points_px, scaled, sums)):
        entries.append({
            'point': index + 1, 'x': round(float(location[0]), 2), 'y': round(float(location[1]), 2),
            'x_mm': round(float(mm[0]), 3), 'y_mm': round(float(mm[1]), 3), 'chain_mm': round(float(distance), 3),
        })
    return entries, scaled


def points_evidence(frame, coordinates):
    sampled = sample_frame(frame, coordinates[None, :, :])
    return sampled.valid[0], sampled.rgb[0]


def segment_support(frame, vertices, closed=False):
    path = np.vstack([vertices, vertices[0]]) if closed else vertices
    rows = []
    for i, (start, end) in enumerate(zip(path, path[1:]), 1):
        section = np.linspace(start, end, max(2, int(ceil(np.linalg.norm(end - start) * 2))))
        valid, _ = points_evidence(frame, section)
        rows.append({'segment': i, 'evidence': round(float(valid.mean()), 4), 'missing_samples': int((~valid).sum())})
    return rows


def draw_measurement(frame, nodes, closed, rows):
    base, draw, blank = make_overlay(frame)
    positions = [tuple(pair) for pair in nodes]
    if closed:
        draw.polygon(positions, fill=(76, 158, 154, 53))
        positions.append(positions[0])
    draw.line(positions, fill=(247, 194, 96, 255), width=3, joint='curve')
    for i, ((x, y), info) in enumerate(zip(nodes, rows), 1):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(16, 24, 27, 255), outline=(255, 231, 184, 255), width=2)
        tag(draw, (x + 9, y - 8), f'{i} | {info["chain_mm"]:.1f} mm', size=12)
    return composite_overlay(base, blank)


def measure_path(frame, vertices, plane=None, millimeter_per_pixel=1.0, closed=False):
    valid_points = points(vertices, 'Measure points', 3 if closed else 2, 80, frame.shape)
    scale = [plane.mm_x, plane.mm_y] if plane else [number(millimeter_per_pixel, 'Millimeters per pixel', 0.001, 300)] * 2
    if closed:
        validate_polygon(valid_points, 'Measurement outline')
    rows, coordinates_mm = _distance_rows(valid_points, scale)
    segment_rows = segment_support(frame, valid_points, closed)
    source_points = valid_points if plane is None else plane.source_at(valid_points)
    valid, rgb = points_evidence(frame, valid_points)
    for i, row in enumerate(rows):
        row.update({
            'source_x': round(float(source_points[i, 0]), 2), 'source_y': round(float(source_points[i, 1]), 2),
            'source_rgb': rgb[i].tolist() if valid[i] else None, 'sample_valid': bool(valid[i]),
        })
    changes_mm = np.diff(coordinates_mm, axis=0)
    headings = [round(degrees(atan2(dy, dx)), 2) for dx, dy in changes_mm]
    totals = {
        'length_mm': round(float(lengths(coordinates_mm, closed).sum()), 3),
        'area_mm2': round(abs(polygon_area(coordinates_mm)), 3) if closed else None,
        'closed': closed, 'heading_deg': headings, 'all_segments_supported': all(item['missing_samples'] == 0 for item in segment_rows),
        'segments': segment_rows,
    }
    return rows, totals, draw_measurement(frame, valid_points, closed, rows)


def reference_distance(frame, first, second, width_mm):
    mark_1 = point(first, 'First scale mark', frame.shape)
    mark_2 = point(second, 'Second scale mark', frame.shape)
    distance_px = float(np.linalg.norm(mark_2 - mark_1))
    if distance_px < 5:
        raise WorkbenchError('Scale marks must be at least 5 pixels apart.')
    length = number(width_mm, 'Measured mark distance', 0.05, 40000)
    rows, details, overlay = measure_path(frame, [first, second], millimeter_per_pixel=length / distance_px)
    details.update({'distance_px': round(distance_px, 3), 'mm_per_px': round(length / distance_px, 8)})
    return rows, details, overlay


def registration(first, second, first_marks, second_marks, method):
    minimum_by_method = {'translation': 1, 'affine': 3, 'perspective': 4}
    method_fn = {'translation': fit_translation, 'affine': fit_affine, 'perspective': fit_homography}
    if method not in method_fn:
        raise WorkbenchError('Choose translation, affine or perspective matching.')
    target_locations = points(first_marks, 'First photo marks', minimum_by_method[method], 24, first.shape)
    source_locations = points(second_marks, 'Comparison photo marks', minimum_by_method[method], 24, second.shape)
    if len(target_locations) != len(source_locations):
        raise WorkbenchError('Give both photos the same number of marks in the same order.')
    matrix = method_fn[method](target_locations, source_locations)
    target_quad = np.array([[0, 0], [first.width - 1, 0], [first.width - 1, first.height - 1], [0, first.height - 1]], dtype=np.float64)
    denominators = np.column_stack([target_quad, np.ones(4)]) @ matrix[2]
    if np.any(denominators <= 1e-7):
        raise WorkbenchError('These marks project the viewing surface across a perspective horizon.')
    mark_hits = apply_homography(matrix, target_locations)
    errors = np.linalg.norm(mark_hits - source_locations, axis=1)
    aligned = warp(second, matrix, first.shape)
    overlap = first.valid & aligned.valid
    if overlap.sum() < 25:
        raise WorkbenchError('The registered photos have too little overlapping image evidence.')
    rows = [{
        'mark': index, 'first_x': float(a[0]), 'first_y': float(a[1]),
        'second_x': float(b[0]), 'second_y': float(b[1]), 'error_px': round(float(e), 3),
    } for index, (a, b, e) in enumerate(zip(target_locations, source_locations, errors), 1)]
    details = {
        'matrix': matrix.tolist(), 'method': method, 'overlap_pixels': int(overlap.sum()),
        'overlap_ratio': round(float(overlap.sum() / first.valid.sum()), 5),
        'rms_px': round(float(np.sqrt(np.mean(errors ** 2))), 4),
        'max_error_px': round(float(errors.max()), 4),
    }
    return aligned, overlap, rows, details


def compare_registered(first, aligned, overlap, split=0.5, cell_size=28, opacity=0.5):
    if first.shape != aligned.shape:
        raise WorkbenchError('The aligned photo must use the first photo’s canvas.')
    interpolation = number(opacity, 'Blend opacity', 0, 1)
    fraction = number(split, 'Wipe position', 0, 1)
    cell = int(number(cell_size, 'Checker size', 4, 400))
    wipe_edge = int(round(fraction * first.width))
    union_valid = first.valid | aligned.valid
    blend = np.where(overlap[:, :, None], first.rgb * (1 - interpolation) + aligned.rgb * interpolation,
                     np.where(first.valid[:, :, None], first.rgb, aligned.rgb))
    row, col = np.ogrid[:first.height, :first.width]
    even = ((row // cell + col // cell) % 2) == 0
    checker = frame_from_rgb(np.where(even[:, :, None], first.rgb, aligned.rgb), overlap)
    wipe = frame_from_rgb(np.where((col < wipe_edge)[:, :, None], first.rgb, aligned.rgb),
                         np.where(col < wipe_edge, first.valid, aligned.valid))
    union = frame_from_rgb(blend, union_valid)
    return {'aligned.png': encode_frame(aligned), 'onion.png': encode_frame(union),
            'checker.png': encode_frame(checker), 'wipe.png': encode_frame(wipe)}


def registration_probe(reference, transformed, mapping, point_value):
    anchor = point(point_value, 'Comparison probe', reference.shape)
    old_position = apply_homography(mapping, anchor)
    reference_status, reference_sample = points_evidence(reference, anchor[None, :])
    origin_status, origin_sample = points_evidence(transformed, old_position[None, :])
    return {
        'reference_xy': anchor.tolist(), 'compare_xy': np.round(old_position, 3).tolist(),
        'reference_rgb': reference_sample[0].tolist() if reference_status[0] else None,
        'compare_rgb': origin_sample[0].tolist() if origin_status[0] else None,
        'overlap': bool(reference_status[0] and origin_status[0]),
    }
