"""tests/test_issue161_stagnation_monitor.py

Issue #161: while an optimization runs, the GUI shows the
number of generations since the last improvement (stagnation
counter) plus a live fitness-history chart.  The tracking logic
lives in ``gui.workflow.StagnationMonitor``.
"""

from __future__ import annotations

import math

from gui.workflow import StagnationMonitor


def test_counter_is_zero_on_improvement():
    monitor = StagnationMonitor()
    assert monitor.update(1, 2.0) == 0
    assert monitor.update(2, 1.5) == 0
    assert monitor.last_improvement_generation == 2
    assert monitor.best_score == 1.5


def test_counter_counts_generations_since_last_improvement():
    monitor = StagnationMonitor()
    monitor.update(1, 2.0)
    monitor.update(2, 1.0)  # improvement at generation 2
    assert monitor.update(3, 1.5) == 1
    assert monitor.update(4, 1.2) == 2
    assert monitor.update(5, 1.2) == 3  # no improvement
    assert monitor.update(6, 0.5) == 0  # new improvement
    assert monitor.update(7, 0.9) == 1


def test_history_records_every_generation():
    monitor = StagnationMonitor()
    for generation, score in (
        (1, 3.0),
        (2, 2.0),
        (3, 2.5),
    ):
        monitor.update(generation, score)
    assert monitor.history == (3.0, 2.0, 2.5)


def test_non_finite_scores_do_not_count_as_improvement():
    monitor = StagnationMonitor()
    # inf is never an improvement over the initial inf, so
    # the counter runs from the first generation
    assert monitor.update(1, float("inf")) == 1
    assert monitor.update(2, float("inf")) == 2
    assert monitor.update(3, 1.0) == 0
    assert math.isfinite(monitor.best_score)


def test_tiny_changes_below_tolerance_are_no_improvement():
    monitor = StagnationMonitor(tolerance=1e-9)
    monitor.update(1, 1.0)
    assert monitor.update(2, 1.0 - 1e-12) == 1
    assert monitor.update(3, 0.5) == 0
