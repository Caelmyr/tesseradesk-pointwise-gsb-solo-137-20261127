"""Public straightedge helpers.

The relief implementation lives in :mod:`tessera.raking`; this module gives the
field-measurement vocabulary a stable, discoverable import path.
"""

from .raking import (
    check_straightedge,
    choose_consistent_heights,
    evaluate_gap,
    integrate_gradients,
    maximum_gap_under_ruler,
    measure_gap,
    measure_straightedge,
    straightedge_check,
    straightedge_clearance,
    straightedge_from_rows,
    straightedge_gap,
    straightedge_measurement,
    straightedge_report,
)

__all__ = [
    'check_straightedge',
    'choose_consistent_heights',
    'evaluate_gap',
    'integrate_gradients',
    'maximum_gap_under_ruler',
    'measure_gap',
    'measure_straightedge',
    'straightedge_check',
    'straightedge_clearance',
    'straightedge_from_rows',
    'straightedge_gap',
    'straightedge_measurement',
    'straightedge_report',
]
