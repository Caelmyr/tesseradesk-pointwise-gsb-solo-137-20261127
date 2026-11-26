from dataclasses import dataclass
from itertools import pairwise
from math import atan2, ceil, degrees

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .geometry import apply_homography, points_evidence, segment_support
from .imaging import (
    Box, WorkbenchError, box, composite_overlay, encode_image, lengths, luma, make_overlay, measure_font,
    number, percentile_stats, points, round_vector, sample_values, string, tag, valid_samples, values,
)


@dataclass(frozen=True)
class Ruler:
    name: str
    nodes: np.ndarray
    length_mm: float
    uncertainty_mm: float
    supported: float

    @property
    def measured_px(self):
        return float(np.linalg.norm(self.nodes[1] - self.nodes[0]))

    @property
    def scale(self):
        return self.length_mm / self.measured_px

    @property
    def direction(self):
        return (self.nodes[1] - self.nodes[0]) / self.measured_px

    @property
    def sigma(self):
        return np.hypot(self.uncertainty_mm, self.scale * 0.5) / self.measured_px


def prepare_rulers(frame, specifications):
    rows = []
    for index, raw in enumerate(values(specifications, 'Sampled rulers', 2, 26), 1):
        if not isinstance(raw, dict):
            raise WorkbenchError('Specify each ruler with two points and a physical spacing.')
        name = string(raw.get('name', f'Ruler {index}'), 'Ruler label', 45)
        coordinates = points(raw.get('points'), f'{name} marks', 2, 2, frame.shape)
        length = number(raw.get('length_mm'), f'{name} length', 0.5, 40_000)
        expected_error = number(raw.get('uncertainty_mm', 0.4), f'{name} length uncertainty', 0.01, length / 3)
        support = segment_support(frame, coordinates)[0]['evidence']
        ruler = Ruler(name, coordinates, length, expected_error, support)
        if ruler.measured_px < 6:
            raise WorkbenchError(f'{name} needs more distance between the sampled marks.')
        rows.append(ruler)
    return rows


def _linear_scale(rulers):
    ratio = np.array([row.scale for row in rulers])
    sigma = np.array([row.sigma for row in rulers])
    weight = np.divide(1, sigma ** 2)
    middle = np.average(ratio, weights=weight)
    base_error = np.sqrt(1 / weight.sum())
    return middle, base_error, np.array([middle, middle])


def _two_axis_scale(rulers):
    design = np.array([row.direction ** 2 for row in rulers])
    target = np.array([row.scale ** 2 for row in rulers])
    weights = np.array([0.50 / (row.scale * row.sigma) for row in rulers])
    from scipy.optimize import lsq_linear
    weighted = weights[:, None] * design
    if np.linalg.matrix_rank(weighted) < 2 or np.linalg.cond(weighted) > 45:
        raise WorkbenchError('Add rulers with distinctly different directions for separate horizontal and vertical scales.')
    result = lsq_linear(weighted, weights * target, bounds=(1e-10, np.inf), lsmr_tol='auto')
    if not result.success or np.min(result.x) < 1.1e-10:
        raise WorkbenchError('These rulers imply an inconsistent scale; check the physical distances and marks.')
    dimensions = np.sqrt(result.x)
    error = np.sqrt(np.diag(np.linalg.inv(weighted.T @ weighted))) / (2 * dimensions)
    return None, error.tolist(), dimensions


def combine_rulers(frame, specifications, model, minimum_evidence, acceptable_error):
    rulers = prepare_rulers(frame, specifications)
    coverage = number(minimum_evidence, 'Minimum ruler evidence', 0.15, 1)
    tolerance = number(acceptable_error, 'Ruler discrepancy tolerance', 0.001, 0.3)
    qualified = [item for item in rulers if item.supported >= coverage]
    if len(qualified) < 2:
        raise WorkbenchError('At least two photographed rulers must satisfy the evidence limit.')
    if model == 'uniform':
        estimate, error, dimensions = _linear_scale(qualified)
    elif model == 'two-axis':
        estimate, error, dimensions = _two_axis_scale(qualified)
    else:
        raise WorkbenchError('Choose a uniform scale or separate horizontal and vertical scales.')
    rows = []
    base, draw, layer = make_overlay(frame)
    for index, ruler in enumerate(rulers, 1):
        expected = float(np.linalg.norm((ruler.nodes[1] - ruler.nodes[0]) * dimensions))
        normalized = expected / ruler.length_mm - 1
        state = 'missing' if ruler.supported < coverage else 'review' if abs(normalized) > tolerance else 'agrees'
        color = {'missing': (129, 153, 165, 235), 'agrees': (102, 222, 182, 242), 'review': (244, 153, 77, 244)}[state]
        path = [tuple(item) for item in ruler.nodes]
        draw.line(path, fill=color, width=3)
        for x, y in path:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        tag(draw, ruler.nodes.mean(axis=0), f'{index}. {ruler.name}', size=12)
        rows.append({'ruler': ruler.name, 'length_mm': ruler.length_mm, 'observed_px': round(ruler.measured_px, 4),
                     'mm_per_px': round(ruler.scale, 7), 'modeled_mm': round(expected, 5), 'relative_error': round(normalized, 6),
                     'sigma_mm_per_px': round(float(ruler.sigma), 7), 'evidence': ruler.supported, 'status': state,
                     'source_marks': round_vector(ruler.nodes), 'heading_deg': round(degrees(atan2(ruler.direction[1], ruler.direction[0])), 3)})
    details = {'model': model, 'included_rulers': len(qualified), 'ruler_count': len(rulers), 'uniform_mm_per_px': None if estimate is None else round(float(estimate), 9),
               'dimension_mm_per_px': round_vector(dimensions, 9), 'standard_error': round_vector(error, 9),
               'acceptable_error': tolerance, 'missing_rulers': sum(item['status'] == 'missing' for item in rows),
               'disagreement': sum(item['status'] == 'review' for item in rows)}
    return rows, details, composite_overlay(base, layer)


def verify_line_dimensions(frame, geometry, scales, expected, tolerance):
    nodes = points(geometry, 'Length check', 2, 62, frame.shape)
    truth = number(expected, 'Expected length', .01, 100000)
    slack = number(tolerance, 'Length tolerance', .001, truth)
    lengths_mm = lengths(np.asarray(scales) * nodes)
    support = segment_support(frame, nodes)
    length_mm = float(lengths_mm.sum())
    error = length_mm - truth
    result = 'unobserved' if any(part['missing_samples'] for part in support) else 'pass' if abs(error) <= slack else 'fail'
    base, draw, layer = make_overlay(frame)
    tint = {'pass': (104, 223, 180, 247), 'fail': (242, 123, 85, 245), 'unobserved': (243, 178, 90, 244)}[result]
    rows = []
    for index, (vertices, line_length, evidence) in enumerate(zip(pairwise(nodes), lengths_mm, support), 1):
        left, right = vertices
        draw.line([tuple(left), tuple(right)], fill=tint, width=3)
        tag(draw, (left + right) / 2, f'{line_length:.1f} mm', size=11)
        rows.append({'segment': index, 'length_mm': round(float(line_length), 5), 'evidence': evidence['evidence'],
                     'start': round_vector(left), 'finish': round_vector(right), 'running_mm': round(float(lengths_mm[:index].sum()), 6)})
    details = {'length_mm': round(length_mm, 6), 'expected_mm': truth, 'tolerance_mm': slack, 'error_mm': round(error, 6),
               'status': result, 'dimensions_mm_per_px': round_vector(scales, 8)}
    return rows, details, composite_overlay(base, layer)


def edge_span(frame, line, scale, threshold):
    nodes = points(line, 'Edge inspection', 2, 2, frame.shape)
    span = float(np.linalg.norm(nodes[1] - nodes[0]))
    if span < 7:
        raise WorkbenchError('The marked edge is too short.')
    positions = np.linspace(nodes[0], nodes[1], min(9000, ceil(span * 2) + 1))
    observable = valid_samples(frame.valid, positions[None])[0]
    sample = sample_values(luma(frame), positions[None])[0]
    gap_count = ndimage.label(~observable)[1]
    if observable.sum() < 9:
        raise WorkbenchError('The edge line contains too little real photograph.')
    contrast = number(threshold, 'Minimum edge contrast', 0.1, 110)
    derivative = np.gradient(sample)
    derivative_support = ndimage.binary_erosion(observable, iterations=2)
    thresholds = (np.abs(derivative) >= contrast) & derivative_support
    labels, count = ndimage.label(thresholds)
    rows = []
    physical = float(np.linalg.norm((nodes[1] - nodes[0]) * np.asarray(scale)))
    base, draw, blank = make_overlay(frame)
    draw.line([tuple(item) for item in nodes], fill=(111, 213, 192, 232), width=2)
    for key in range(1, count + 1):
        interval = np.where(labels == key)[0]
        index = int(interval[np.argmax(np.abs(derivative[interval]))])
        x, y = positions[index]
        lab = f'E{len(rows) + 1}'
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(251, 191, 103, 255))
        tag(draw, (x + 5, y + 5), lab, size=11)
        rows.append({'label': lab, 'location': round_vector(positions[index]), 'station_mm': round(index * physical / (len(positions) - 1), 6),
                     'sign': 'lightward' if derivative[index] > 0 else 'darkward', 'edge_response': round(float(derivative[index]), 4)})
    result = {'edges': len(rows), 'path_mm': round(physical, 3), 'total_missing_segments': int(gap_count), 'evidence_fraction': round(float(observable.mean()), 5)}
    return rows, result, composite_overlay(base, blank)
